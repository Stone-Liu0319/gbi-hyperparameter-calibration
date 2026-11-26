## load packages
library(rstan)
library(splines)

# stan_model <- stan_model("ssm_eta_b.stan")

### functions needed to set up the problem
# determine locations of observed and missing data
places<-function(X_int_pat=c(4,1,10),missing_locs=NA) {
  
  N=X_int_pat[2]+X_int_pat[3]*(X_int_pat[1]+X_int_pat[2])
  n=X_int_pat[2]+X_int_pat[3]*X_int_pat[2]
  m=X_int_pat[3]*X_int_pat[1]
  
  Oy=rep(TRUE,N)
  if (!is.na(missing_locs[1])) {Oy[missing_locs]<-FALSE}
  
  #ObsAt=which(ObsI)
  Ox=c(rep(TRUE,X_int_pat[2]),rep(c(rep(FALSE,X_int_pat[1]),rep(TRUE,X_int_pat[2])),X_int_pat[3]))
  
  return(list(N=N,n=n,m=m,Oy=Oy,Ox=Ox))  
}

# generate hidden states X based on an autoregressive process
generate_X_sy <- function(seed, N, theta_true, sigma_x_true){
  set.seed(seed)
  x <- numeric(N)
  x[1] <- rnorm(1, 0, (sigma_x_true^2/(1-theta_true^2))^0.5)
  for(i in 2:N){
    x[i] <- theta_true*x[i-1] + sigma_x_true*rnorm(1, 0, 1)
  }
  #y <- rnorm(N, x, sigma_y_true)
  
  return(list("x"=x))
}

# generate observed states Y based on hidden states X and observation conditions
generate_Y_sy <- function(seed, x, Oy, syA_true, syM_true){
  y <- numeric(length(x))
  set.seed(seed)
  for(i in 1:length(x)){
    if(Oy[i]){
      y[i] <- rnorm(1, x[i], syA_true)
    }
    else{
      y[i] <- rnorm(1, x[i], syM_true)
    }
  }
  return(list("y"=y))
}

# STAN sampling setting
main_iter <- 2000 # iteration number in the main chain
main_chain <- 4 # number of chains in the first stage
warmup <- 1000
thin <- 1

## sample \eta posterior given loss
update_eta_uniform <- function(main = 1000, T_main = 10, rw_eta = 0.1, model) {
  eta_values <- numeric(main / T_main + 1)
  eta <- eta_values[1] <- runif(1)
 
  for (i in 1:main) {
    eta_new <- rnorm(1, eta, rw_eta)
    if (eta_new >= 0 && eta_new <= 1) {
      r <- (predict(model, eta_new)$y) - (predict(model, eta)$y)
      if (log(runif(1)) < r) {
        eta <- eta_new
      }
    }
   
    if (i %% T_main == 0) {
      eta_values[i / T_main + 1] <- eta
    }
  }
  return(list("eta" = eta_values))
}

log_sum_exp <- function(x) {
  mx <- max(x)
  if (!is.finite(mx)) return(mx)     # all -Inf -> return -Inf
  mx + log(sum(exp(x - mx)))
}

# Define the pattern for the problem setup (number of missing states, known states, and blocks)
pattern <- c(4, 2, 20)  # 4 missing, 2 known anchors, 20 blocks

# Data structure setup
loc <- places(pattern)
loc <- places(pattern, missing_locs = which(!loc$Ox))  # Adjust for missing once structure is defined

# Extract the problem parameters based on the pattern
N <- loc$N - pattern[2]  # Total number of states 
n <- loc$n - pattern[2]  # Total number of known states 
m <- loc$m  # Total number of missing states (X_M)
Ox <- loc$Ox[(0.5 * pattern[2] + 1):(N + 0.5 * pattern[2])]  # location of hidden states. TRUE means X_A and FALSE means X_M.
Oy <- loc$Oy[(0.5 * pattern[2] + 1):(N + 0.5 * pattern[2])]  # location of observed states. TRUE means Y_A and FALSE means Y_M.
nx <- ny <- n  # Number of known hidden states (X_A) and known observations (Y_A)
mx <- my <- m  # Number of missing hidden states (X_M) and missing observations (Y_M)


theta <- theta_true <- 0.5
sigma_x <- sx_true <- 0.5^0.5
syA_true <- 1


# build structure for test data 
test_block <- 1000
pattern_test <- c(4, 2, test_block)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
loc_test <- places(pattern_test)
loc_test <- places(pattern_test, missing_locs=which(!loc_test$Ox)) #put in missing once have structure
N_test <- loc_test$N-pattern_test[2]
n_test <- loc_test$n-pattern_test[2]
m_test <- loc_test$m
Ox_test <- loc_test$Ox[(0.5*pattern_test[2]+1):(N_test+0.5*pattern_test[2])]; #true if x is observed
Oy_test <- loc_test$Oy[(0.5*pattern_test[2]+1):(N_test+0.5*pattern_test[2])]; #true if y is observed
nx_test <- ny_test <- n_test; mx_test <- my_test <- m_test


# assign the first ten blocks to be training data
t_block <- 10 
t_index <- 1:(t_block*pattern[2])
t_index_hidden <- 1:(pattern[1]*t_block)
c_block <- 10
c_index <- (1:n)[-t_index]
c_index_hidden <- (1:m)[-t_index_hidden]

# post_samples: posterior samples sigma2, numeric vector length T
# y: calibration data, numeric vector length J*m
# theta_y: hidden states for calibration data, numeric vector length J*m
# m: block length, positive integer (m=2 for product case; m=length(y) for pool case)
# loglik_fn: function(phi, y_block)

loglik_fn <- function(post_samples, y_block, theta_y_block) {
  # post_samples: numeric vector length T (variances)
  # y_block, theta_y_block: numeric vectors length m
  
  m <- length(y_block)
  T <- length(post_samples)
  
  # Expand to T x m matrices
  sd_mat     <- matrix(sqrt(post_samples), nrow = T, ncol = m)
  y_mat      <- matrix(y_block,            nrow = T, ncol = m, byrow = TRUE)
  theta_mat  <- matrix(theta_y_block,      nrow = T, ncol = m, byrow = TRUE)
  
  rowSums(dnorm(y_mat, mean = theta_mat, sd = sd_mat, log = TRUE))
}


log_pp <- function(post_samples, y, theta_y, m, loglik_fn) {
  
  n <- length(y)
  J <- n / m
  T <- length(post_samples)
  
  per_j <- numeric(J)
  for (j in seq_len(J)) {
    start <- (j-1)*m+1
    end <- j*m
    y_block <- y[start:end]
    theta_y_block <- theta_y[start:end]
    
    ell <- loglik_fn(post_samples, y_block, theta_y_block)
    per_j[j] <- log_sum_exp(ell) - log(T)
  }
  
  return (sum(per_j))
}