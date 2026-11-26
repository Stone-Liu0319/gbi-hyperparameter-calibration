source("setup_functions.R")
library(vioplot)

pattern <- c(4, 2, 60)  # 4 missing, 2 known anchors, 60 blocks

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

t_block <- 10 
t_index <- 1:(t_block*pattern[2])
t_index_hidden <- 1:(pattern[1]*t_block)
c_block <- 50
c_index <- (1:n)[-t_index]
c_index_hidden <- (1:m)[-t_index_hidden]

stan_model <- stan_model("ssm_eta_b.stan")

syM_true <- 1
num_data <- 100
eta_candidate <- seq(from=0, to=1, by=0.1)
eta_grid <- seq(from=0, to=1, by=0.01)

log_prod_pp <- log_pool_pp <- matrix(0, nrow=num_data, ncol=length(eta_candidate_positive))
log_prod_waic <- log_prod_waic_loo <- matrix(0, nr=num_data, nc=length(eta_candidate_positive))
for (i_data in seq_len(num_data)) {
  
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  XA_list <- (1:N)[Ox]
  XM_list <- (1:N)[!Ox]
  
  # build training data
  YA_t <- YA[t_index]
  YM_t <- YM[t_index_hidden]
  XA_t <- XA[t_index]
  XA_list_t <- XA_list[t_index]
  XM_list_t <- XM_list[t_index_hidden]
  
  # build calibration data
  YA_c <- YA[c_index]
  YM_c <- YM[c_index_hidden]
  XA_c <- XA[c_index]
  XA_list_c <- XA_list[c_index]-XA_list[c_index[1]]+1
  XM_list_c <- XM_list[c_index_hidden]-XA_list[c_index[1]]+1
  
  stan_data <- list(b=1, eta=1, N=length(XA_list_t)+length(XM_list_t), nx=length(XA_list_t), mx=length(XM_list_t), ny=length(XA_list_t), my=length(XM_list_t), theta=theta, sigma_x=sigma_x, YA=YA_t, YM=YM_t, XA=XA_t,
                    YA_list=XA_list_t, YM_list=XM_list_t, XA_list=XA_list_t, XM_list=XM_list_t)
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    T <- length(post_sy2)
    
    log_prod_pp[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, m=2, loglik_fn)
    log_pool_pp[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, m=length(YA_c), loglik_fn)
    
    log_llk_prod_mat <- matrix(0, nr=T, nc=J)
    for (j in seq_len(J)) {
      start <- (j-1)*m_block+1
      end <- j*m_block
      y_block <- YA_t[start:end]
      theta_y_block <- XA_t[start:end]
      log_llk_prod_mat[,j] <- loglik_fn(post_sy2, y_block, theta_y_block)
    }
    
    log_prod_waic[i_data, i_eta] <- loo::waic(log_llk_prod_mat)$estimates[3,1]
    log_prod_waic_loo[i_data, i_eta] <- loo(log_llk_prod_mat)$estimates[3,1]
  }
}

save(log_prod_pp, log_pool_pp, log_prod_waic_loo, file = "log_pp_syM1_positive_50calibration.RData")

load("log_pp_syM1_positive_50calibration.RData")
## get three eta estimates from posterior predictive, i.e., optimal, posterior mean and harmonic mean
update_eta_positive <- function(main = 1000, T_main = 10, rw_eta = 0.2, eta_max=5, model) {
  eta_values <- numeric(main / T_main + 1)
  eta <- eta_values[1] <- runif(1)
  
  for (i in 1:main) {
    eta_new <- rnorm(1, eta, rw_eta)
    if (eta_new >= 0 && eta_new <= eta_max) {
      r <- (predict(model, eta_new)$y) + dexp(eta_new, rate=1/3, log=TRUE) - (predict(model, eta)$y) - dexp(eta, rate=1/3, log=TRUE)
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

eta_est_prod_positive_syM1 <- eta_est_pool_positive_syM1 <- matrix(0, num_data, 4)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp[i_data, ], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_est_prod_positive_syM1[i_data, 1] <- eta_grid_positive[which.max(log_px)]
  eta_post_prod <- update_eta_positive(10000, 1, rw_eta=0.1, model=smooth_prod)$eta
  eta_est_prod_positive_syM1[i_data,2] <- mean(eta_post_prod)
  eta_est_prod_positive_syM1[i_data,3] <- 1/mean(1/eta_post_prod)
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp[i_data, ], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_est_pool_positive_syM1[i_data, 1] <- eta_grid_positive[which.max(log_px)]
  eta_post_pool <- update_eta_positive(10000, 1, rw_eta=0.1, model=smooth_pool)$eta
  eta_est_pool_positive_syM1[i_data,2] <- mean(eta_post_pool)
  eta_est_pool_positive_syM1[i_data,3] <- 1/mean(1/eta_post_pool)
  
  smooth_curve <- smooth.spline(eta_candidate_positive, log_prod_waic_loo[i_data, ], spar=0.3)
  log_px <- predict(smooth_curve, eta_grid_positive)$y
  eta_est_prod_positive_syM1[i_data, 4] <- eta_grid_positive[which.min(log_px)]
}

eta_est_prod_bounded_syM1 <- eta_est_pool_bounded_syM1 <- matrix(0, num_data, 4)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate, log_prod_pp[i_data, 1:11], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid)$y
  eta_est_prod_bounded_syM1[i_data, 1] <- eta_grid[which.max(log_px)]
  eta_post_prod <- update_eta_uniform(10000, 1, 0.1, smooth_prod)$eta
  eta_est_prod_bounded_syM1[i_data,2] <- mean(eta_post_prod)
  eta_est_prod_bounded_syM1[i_data,3] <- 1/mean(1/eta_post_prod)
  
  smooth_pool <- smooth.spline(eta_candidate, log_pool_pp[i_data, 1:11], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid)$y
  eta_est_pool_bounded_syM1[i_data, 1] <- eta_grid[which.max(log_px)]
  eta_post_pool <- update_eta_uniform(10000, 1, 0.1, smooth_pool)$eta
  eta_est_pool_bounded_syM1[i_data,2] <- mean(eta_post_pool)
  eta_est_pool_bounded_syM1[i_data,3] <- 1/mean(1/eta_post_pool)
  
  smooth_curve <- smooth.spline(eta_candidate, log_prod_waic_loo[i_data, 1:11], spar=0.3)
  log_px <- predict(smooth_curve, eta_grid)$y
  eta_est_prod_bounded_syM1[i_data, 4] <- eta_grid[which.min(log_px)]
}

save(eta_est_prod0.5, eta_est_pool0.5, file="eta_estimate_syM0.5_bounded.RData")



### ----- \eta \sim Exp(mean=3) -----
syM_true <- 1
num_data <- 100
# eta_candidate_positive <- c(seq(from=0, to=2, by=0.2), seq(from=2.5, to=10, by=0.5), seq(from=11, to=20, by=1))
eta_candidate_positive <- c(seq(from=0, to=1, by=0.1), seq(from=1.2, to=2, by=0.2), seq(from=3, to=5, by=0.5))
eta_grid_positive <- seq(from=0, to=5, by=0.01)

log_prod_pp_positive <- log_pool_pp_positive <- matrix(0, nrow=num_data, ncol=length(eta_candidate_positive))
for (i_data in seq_len(num_data)) {
  
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  XA_list <- (1:N)[Ox]
  XM_list <- (1:N)[!Ox]
  
  # build training data
  YA_t <- YA[t_index]
  YM_t <- YM[t_index_hidden]
  XA_t <- XA[t_index]
  XA_list_t <- XA_list[t_index]
  XM_list_t <- XM_list[t_index_hidden]
  
  # build calibration data
  YA_c <- YA[c_index]
  YM_c <- YM[c_index_hidden]
  XA_c <- XA[c_index]
  XA_list_c <- XA_list[c_index]-XA_list[c_index[1]]+1
  XM_list_c <- XM_list[c_index_hidden]-XA_list[c_index[1]]+1
  
  stan_data <- list(b=1, eta=eta_candidate[1], N=length(XA_list_t)+length(XM_list_t), nx=length(XA_list_t), mx=length(XM_list_t), ny=length(XA_list_t), my=length(XM_list_t), theta=theta, sigma_x=sigma_x, YA=YA_t, YM=YM_t, XA=XA_t,
                    YA_list=XA_list_t, YM_list=XM_list_t, XA_list=XA_list_t, XM_list=XM_list_t)
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    log_prod_pp_positive[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, m=2, loglik_fn)
    log_pool_pp_positive[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, m=length(YA_c), loglik_fn)
  }
}

save(log_prod_pp_positive, log_pool_pp_positive, file = "log_pp_syM1_positive.RData")




eta_est_prod_positive1 <- eta_est_pool_positive1 <- matrix(0, num_data, 3)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_positive[i_data, ], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_est_prod_positive1[i_data, 1] <- eta_grid_positive[which.max(log_px)]
  eta_post_prod <- update_eta_positive(main=10000, T_main=1, rw_eta=0.2, eta_max=20, smooth_prod)$eta
  eta_est_prod_positive1[i_data,2] <- mean(eta_post_prod)
  eta_est_prod_positive1[i_data,3] <- 1/mean(1/eta_post_prod)
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_positive[i_data, ], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_est_pool_positive1[i_data, 1] <- eta_grid_positive[which.max(log_px)]
  eta_post_pool <- update_eta_positive(main=10000, T_main=1, rw_eta=0.2, eta_max=20, smooth_pool)$eta
  eta_est_pool_positive1[i_data,2] <- mean(eta_post_pool)
  eta_est_pool_positive1[i_data,3] <- 1/mean(1/eta_post_pool)
}


syM_true <- 0.7
num_data <- 100
eta_candidate_positive <- c(seq(from=0, to=2, by=0.2), seq(from=2.5, to=10, by=0.5), seq(from=11, to=20, by=1))
eta_grid_positive <- seq(from=0, to=20, by=0.01)

log_prod_pp_positive0.7 <- log_pool_pp_positive0.7 <- matrix(0, nrow=num_data, ncol=length(eta_candidate_positive))
for (i_data in seq_len(num_data)) {
  
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  XA_list <- (1:N)[Ox]
  XM_list <- (1:N)[!Ox]
  
  # build training data
  YA_t <- YA[t_index]
  YM_t <- YM[t_index_hidden]
  XA_t <- XA[t_index]
  XA_list_t <- XA_list[t_index]
  XM_list_t <- XM_list[t_index_hidden]
  
  # build calibration data
  YA_c <- YA[c_index]
  YM_c <- YM[c_index_hidden]
  XA_c <- XA[c_index]
  XA_list_c <- XA_list[c_index]-XA_list[c_index[1]]+1
  XM_list_c <- XM_list[c_index_hidden]-XA_list[c_index[1]]+1
  
  stan_data <- list(b=1, eta=eta_candidate[1], N=length(XA_list_t)+length(XM_list_t), nx=length(XA_list_t), mx=length(XM_list_t), ny=length(XA_list_t), my=length(XM_list_t), theta=theta, sigma_x=sigma_x, YA=YA_t, YM=YM_t, XA=XA_t,
                    YA_list=XA_list_t, YM_list=XM_list_t, XA_list=XA_list_t, XM_list=XM_list_t)
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    log_prod_pp_positive0.7[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, m=2, loglik_fn)
    log_pool_pp_positive0.7[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, m=length(YA_c), loglik_fn)
  }
}

save(log_prod_pp_positive0.7, log_pool_pp_positive0.7, file = "log_pp_syM0.7_positive.RData")

load("log_pp_syM0.7_positive.RData")
eta_est_prod_positive0.7 <- eta_est_pool_positive0.7 <- matrix(0, num_data, 3)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_positive0.7[i_data, ], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_est_prod_positive0.7[i_data, 1] <- eta_grid_positive[which.max(log_px)]
  eta_post_prod <- update_eta_positive(main=10000, T_main=1, rw_eta=0.2, eta_max=20, smooth_prod)$eta
  eta_est_prod_positive0.7[i_data,2] <- mean(eta_post_prod)
  eta_est_prod_positive0.7[i_data,3] <- 1/mean(1/eta_post_prod)
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_positive0.7[i_data, ], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_est_pool_positive0.7[i_data, 1] <- eta_grid_positive[which.max(log_px)]
  eta_post_pool <- update_eta_positive(main=10000, T_main=1, rw_eta=0.2, eta_max=20, smooth_pool)$eta
  eta_est_pool_positive0.7[i_data,2] <- mean(eta_post_pool)
  eta_est_pool_positive0.7[i_data,3] <- 1/mean(1/eta_post_pool)
}


syM_true <- 0.5
num_data <- 100
eta_candidate_positive <- c(seq(from=0, to=2, by=0.2), seq(from=2.5, to=10, by=0.5), seq(from=11, to=20, by=1))
eta_grid_positive <- seq(from=0, to=20, by=0.01)

log_prod_pp_positive0.5 <- log_pool_pp_positive0.5 <- matrix(0, nrow=num_data, ncol=length(eta_candidate_positive))
for (i_data in seq_len(num_data)) {
  
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  XA_list <- (1:N)[Ox]
  XM_list <- (1:N)[!Ox]
  
  # build training data
  YA_t <- YA[t_index]
  YM_t <- YM[t_index_hidden]
  XA_t <- XA[t_index]
  XA_list_t <- XA_list[t_index]
  XM_list_t <- XM_list[t_index_hidden]
  
  # build calibration data
  YA_c <- YA[c_index]
  YM_c <- YM[c_index_hidden]
  XA_c <- XA[c_index]
  XA_list_c <- XA_list[c_index]-XA_list[c_index[1]]+1
  XM_list_c <- XM_list[c_index_hidden]-XA_list[c_index[1]]+1
  
  stan_data <- list(b=1, eta=eta_candidate[1], N=length(XA_list_t)+length(XM_list_t), nx=length(XA_list_t), mx=length(XM_list_t), ny=length(XA_list_t), my=length(XM_list_t), theta=theta, sigma_x=sigma_x, YA=YA_t, YM=YM_t, XA=XA_t,
                    YA_list=XA_list_t, YM_list=XM_list_t, XA_list=XA_list_t, XM_list=XM_list_t)
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    log_prod_pp_positive0.5[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, m=2, loglik_fn)
    log_pool_pp_positive0.5[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, m=length(YA_c), loglik_fn)
  }
}

save(log_prod_pp_positive0.5, log_pool_pp_positive0.5, file = "log_pp_syM0.5_positive.RData")

load("log_pp_syM0.5_positive.RData")
eta_est_prod_positive0.5 <- eta_est_pool_positive0.5 <- matrix(0, num_data, 3)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_positive0.5[i_data, ], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_est_prod_positive0.5[i_data, 1] <- eta_grid_positive[which.max(log_px)]
  eta_post_prod <- update_eta_positive(main=10000, T_main=1, rw_eta=0.2, eta_max=20, smooth_prod)$eta
  eta_est_prod_positive0.5[i_data,2] <- mean(eta_post_prod)
  eta_est_prod_positive0.5[i_data,3] <- 1/mean(1/eta_post_prod)
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_positive0.5[i_data, ], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_est_pool_positive0.5[i_data, 1] <- eta_grid_positive[which.max(log_px)]
  eta_post_pool <- update_eta_positive(main=10000, T_main=1, rw_eta=0.2, eta_max=20, smooth_pool)$eta
  eta_est_pool_positive0.5[i_data,2] <- mean(eta_post_pool)
  eta_est_pool_positive0.5[i_data,3] <- 1/mean(1/eta_post_pool)
}



#### get the truth (use only training data and get on test data)

syM_true <- 1
pattern <- c(4, 2, 60)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
loc <- places(pattern)
loc <-places(pattern, missing_locs=which(!loc$Ox)) #put in missing once have structure

N <- loc$N-pattern[2]
n <- loc$n-pattern[2]
m <- loc$m
Ox <- loc$Ox[(0.5*pattern[2]+1):(N+0.5*pattern[2])]; #true if x is observed
Oy <- loc$Oy[(0.5*pattern[2]+1):(N+0.5*pattern[2])]; #true if y is observed
nx <- ny <- n; mx <- my<- m

XA_list <- (1:N)[Ox]
XM_list <- (1:N)[!Ox]

t_block <- 10 # training blocks
t_index <- 1:(t_block*pattern[2])
t_index_hidden <- 1:(pattern[1]*t_block)
YA_t <- YA[t_index]
YM_t <- YM[t_index_hidden]
XA_t <- XA[t_index]
XA_list_t <- XA_list[t_index]
XM_list_t <- XM_list[t_index_hidden]

num_test <- 30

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

# get posterior using training data 
stan_data <- list(b=1, eta=eta_candidate[1], N=length(XA_list_t)+length(XM_list_t), nx=length(XA_list_t), mx=length(XM_list_t), ny=length(XA_list_t), my=length(XM_list_t), theta=theta, sigma_x=sigma_x, YA=YA_t, YM=YM_t, XA=XA_t,
                  YA_list=XA_list_t, YM_list=XM_list_t, XA_list=XA_list_t, XM_list=XM_list_t)

num_test <- 30
XA_test_all <- YA_test_all <- array(0, c(num_test, n_test, num_data))
for (i_data in seq_len(num_data)) {
  for (i_test in seq_len(num_test)) {
    x_test <- generate_X_sy(i_data+i_test+200, N_test, theta_true, sx_true)$x
    y_test <- generate_Y_sy(i_data+i_test+200, x_test, Oy_test, syA_true, syM_true)$y
    
    XA_test_all[i_test, , i_data] <- x_test[Ox_test]
    YA_test_all[i_test, , i_data] <- y_test[Oy_test]
  }
}

save(XA_test_all, YA_test_all, file="test_data_Fig5.RData")

log_prod_pp_test_eta <- log_pool_pp_test_eta <- array(0, c(length(eta_candidate_positive), num_test, num_data))

for (i_data in seq_len(num_data)) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  
  # build training data
  YA_t <- YA[t_index]
  YM_t <- YM[t_index_hidden]
  XA_t <- XA[t_index]
  
  stan_data$YA <- YA_t
  stan_data$YM <- YM_t
  stan_data$XA <- XA_t
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_pp_test_eta[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
      log_pool_pp_test_eta[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}

save(log_prod_pp_test_eta, log_pool_pp_test_eta, file="test_pp_syM1_positive_max5.RData")

load("test_pp_syM1_positive_max5.RData")
log_prod_pp_test_eta_avg <- apply(log_prod_pp_test_eta, c(1,3), mean)
log_pool_pp_test_eta_avg <- apply(log_pool_pp_test_eta, c(1,3), mean)

eta_truth_prod_positive_syM1 <- eta_truth_pool_positive_syM1 <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_test_eta_avg[, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_truth_prod_positive_syM1[i_data] <- eta_grid_positive[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_test_eta_avg[, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_truth_pool_positive_syM1[i_data] <- eta_grid_positive[which.max(log_px)]
}

eta_truth_prod_bounded_syM1 <- eta_truth_pool_bounded_syM1 <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive[1:11], log_prod_pp_test_eta_avg[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid)$y
  eta_truth_prod_bounded_syM1[i_data] <- eta_grid[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive[1:11], log_pool_pp_test_eta_avg[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid)$y
  eta_truth_pool_bounded_syM1[i_data] <- eta_grid[which.max(log_px)]
}

save(eta_truth_prod_bounded_syM1, eta_truth_prod_positive_syM1, eta_truth_pool_positive_syM1, eta_truth_pool_bounded_syM1, file="eta_truth_syM1_bounded_and_positive_1000test.RData")

# save(eta_est_prod1, eta_est_pool1, eta_truth_prod, eta_truth_pool, file="eta_est_syM1_bounded_1000test.RData")


syM_true <- 0.7
XA_test_all <- YA_test_all <- array(0, c(num_test, n_test, num_data))
for (i_data in seq_len(num_data)) {
  for (i_test in seq_len(num_test)) {
    x_test <- generate_X_sy(i_data+i_test+200, N_test, theta_true, sx_true)$x
    y_test <- generate_Y_sy(i_data+i_test+200, x_test, Oy_test, syA_true, syM_true)$y
    
    XA_test_all[i_test, , i_data] <- x_test[Ox_test]
    YA_test_all[i_test, , i_data] <- y_test[Oy_test]
  }
}

save(XA_test_all, YA_test_all, file="test_data_Fig5_syM0.7.RData")

log_prod_pp_test_eta0.7 <- log_pool_pp_test_eta0.7 <- array(0, c(length(eta_candidate_positive), num_test, num_data))

for (i_data in seq_len(num_data)) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  
  # build training data
  YA_t <- YA[t_index]
  YM_t <- YM[t_index_hidden]
  XA_t <- XA[t_index]
  
  stan_data$YA <- YA_t
  stan_data$YM <- YM_t
  stan_data$XA <- XA_t
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_pp_test_eta0.7[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
      log_pool_pp_test_eta0.7[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}


save(log_prod_pp_test_eta0.7, log_pool_pp_test_eta0.7, file="test_pp_syM0.7_positive_max5.RData")

load("test_pp_syM0.7_positive_max5.RData")
log_prod_pp_test_eta_avg0.7 <- apply(log_prod_pp_test_eta0.7, c(1,3), mean)
log_pool_pp_test_eta_avg0.7 <- apply(log_pool_pp_test_eta0.7, c(1,3), mean)

eta_truth_prod_positive_syM0.7 <- eta_truth_pool_positive_syM0.7 <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_test_eta_avg0.7[, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_truth_prod_positive_syM0.7[i_data] <- eta_grid_positive[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_test_eta_avg0.7[, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_truth_pool_positive_syM0.7[i_data] <- eta_grid_positive[which.max(log_px)]
}

eta_truth_prod_bounded_syM0.7 <- eta_truth_pool_bounded_syM0.7 <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive[1:11], log_prod_pp_test_eta_avg0.7[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid)$y
  eta_truth_prod_bounded_syM0.7[i_data] <- eta_grid[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive[1:11], log_pool_pp_test_eta_avg0.7[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid)$y
  eta_truth_pool_bounded_syM0.7[i_data] <- eta_grid[which.max(log_px)]
}

save(eta_truth_prod_bounded_syM0.7, eta_truth_prod_positive_syM0.7, eta_truth_pool_positive_syM0.7, eta_truth_pool_bounded_syM0.7, file="eta_truth_syM0.7_bounded_and_positive_1000test.RData")

save(eta_est_prod0.7, eta_est_pool0.7, eta_truth_prod0.7, eta_truth_pool0.7, file="eta_est_syM0.7_bounded_1000test.RData")

load("eta_est_syM0.7_positive_range_1000test.RData")
eta_truth_prod_positive0.7 <- eta_truth_prod0.7
eta_truth_pool_positive0.7 <- eta_truth_pool0.7


syM_true <- 0.5
XA_test_all <- YA_test_all <- array(0, c(num_test, n_test, num_data))
for (i_data in seq_len(num_data)) {
  for (i_test in seq_len(num_test)) {
    x_test <- generate_X_sy(i_data+i_test+200, N_test, theta_true, sx_true)$x
    y_test <- generate_Y_sy(i_data+i_test+200, x_test, Oy_test, syA_true, syM_true)$y
    
    XA_test_all[i_test, , i_data] <- x_test[Ox_test]
    YA_test_all[i_test, , i_data] <- y_test[Oy_test]
  }
}

save(XA_test_all, YA_test_all, file="test_data_Fig5_syM0.5.RData")

log_prod_pp_test_eta0.5 <- log_pool_pp_test_eta0.5 <- array(0, c(length(eta_candidate_positive), num_test, num_data))

for (i_data in seq_len(num_data)) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  
  # build training data
  YA_t <- YA[t_index]
  YM_t <- YM[t_index_hidden]
  XA_t <- XA[t_index]
  
  stan_data$YA <- YA_t
  stan_data$YM <- YM_t
  stan_data$XA <- XA_t
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_pp_test_eta0.5[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
      log_pool_pp_test_eta0.5[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}

save(log_prod_pp_test_eta0.5, log_pool_pp_test_eta0.5, file="test_pp_syM0.5_positive_max5.RData")

load("test_pp_syM0.5_positive_max5.RData")
log_prod_pp_test_eta_avg0.5 <- apply(log_prod_pp_test_eta0.5, c(1,3), mean)
log_pool_pp_test_eta_avg0.5 <- apply(log_pool_pp_test_eta0.5, c(1,3), mean)


eta_truth_prod_positive_syM0.5 <- eta_truth_pool_positive_syM0.5 <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_test_eta_avg0.5[, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_truth_prod_positive_syM0.5[i_data] <- eta_grid_positive[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_test_eta_avg0.5[, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_truth_pool_positive_syM0.5[i_data] <- eta_grid_positive[which.max(log_px)]
}

eta_truth_prod_bounded_syM0.5 <- eta_truth_pool_bounded_syM0.5 <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive[1:11], log_prod_pp_test_eta_avg0.5[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid)$y
  eta_truth_prod_bounded_syM0.5[i_data] <- eta_grid[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive[1:11], log_pool_pp_test_eta_avg0.5[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid)$y
  eta_truth_pool_bounded_syM0.5[i_data] <- eta_grid[which.max(log_px)]
}

save(eta_truth_prod_bounded_syM0.5, eta_truth_prod_positive_syM0.5, eta_truth_pool_positive_syM0.5, eta_truth_pool_bounded_syM0.5, file="eta_truth_syM0.5_bounded_and_positive_1000test.RData")

save(eta_est_prod0.5, eta_est_pool0.5, eta_truth_prod0.5, eta_truth_pool0.5, file="eta_est_syM0.5_bounded_1000test.RData")

load("eta_est_syM0.5_positive_range_1000test.RData")
eta_truth_prod_positive0.5 <- eta_truth_prod0.5
eta_truth_pool_positive0.5 <- eta_truth_pool0.5


group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"), each=100)
dev.new()
eta_prod_box <- c(eta_est_prod_positive_syM0.5[,1], eta_est_prod_positive_syM0.5[,2], eta_est_prod_positive_syM0.5[,3], eta_est_prod_positive_syM0.5[,4], eta_truth_prod_positive_syM0.5,
                  eta_est_prod_positive_syM0.7[,1], eta_est_prod_positive_syM0.7[,2], eta_est_prod_positive_syM0.7[,3], eta_est_prod_positive_syM0.7[,4], eta_truth_prod_positive_syM0.7,
                  eta_est_prod_positive_syM1[,1], eta_est_prod_positive_syM1[,2], eta_est_prod_positive_syM1[,3], eta_est_prod_positive_syM1[,4], eta_truth_prod_positive_syM1)
boxplot(eta_prod_box ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=5), cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:15, labels = FALSE)

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"), each=100)
eta_pool_box <- c(eta_est_pool_positive_syM0.5[,1], eta_est_pool_positive_syM0.5[,2], eta_est_pool_positive_syM0.5[,3], eta_truth_pool_positive_syM0.5,
                  eta_est_pool_positive_syM0.7[,1], eta_est_pool_positive_syM0.7[,2], eta_est_pool_positive_syM0.7[,3], eta_truth_pool_positive_syM0.7,
                  eta_est_pool_positive_syM1[,1], eta_est_pool_positive_syM1[,2], eta_est_pool_positive_syM1[,3], eta_truth_pool_positive_syM1)
boxplot(eta_pool_box ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=4), cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)


eta_prod_box <- c(eta_est_prod_bounded_syM0.5[,1], eta_est_prod_bounded_syM0.5[,2], eta_est_prod_bounded_syM0.5[,3], eta_est_prod_bounded_syM0.5[,4], eta_truth_prod_bounded_syM0.5,
                  eta_est_prod_bounded_syM0.7[,1], eta_est_prod_bounded_syM0.7[,2], eta_est_prod_bounded_syM0.7[,3], eta_est_prod_bounded_syM0.7[,4], eta_truth_prod_bounded_syM0.7,
                  eta_est_prod_bounded_syM1[,1], eta_est_prod_bounded_syM1[,2], eta_est_prod_bounded_syM1[,3], eta_est_prod_bounded_syM1[,4], eta_truth_prod_bounded_syM1)
boxplot(eta_prod_box ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=5), cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:15, labels = FALSE)

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"), each=100)
eta_pool_box <- c(eta_est_pool_bounded_syM0.5[,1], eta_est_pool_bounded_syM0.5[,2], eta_est_pool_bounded_syM0.5[,3], eta_truth_pool_bounded_syM0.5,
                  eta_est_pool_bounded_syM0.7[,1], eta_est_pool_bounded_syM0.7[,2], eta_est_pool_bounded_syM0.7[,3], eta_truth_pool_bounded_syM0.7,
                  eta_est_pool_bounded_syM1[,1], eta_est_pool_bounded_syM1[,2], eta_est_pool_bounded_syM1[,3], eta_truth_pool_bounded_syM1)
boxplot(eta_pool_box ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=4), cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)


## get differences: eta_estimator - truth
group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"), each=100)
eta_prod_diff <- c(eta_est_prod_positive_syM0.5[,1]-eta_truth_prod_positive_syM0.5, eta_est_prod_positive_syM0.5[,2]-eta_truth_prod_positive_syM0.5, eta_est_prod_positive_syM0.5[,3]-eta_truth_prod_positive_syM0.5, eta_est_prod_positive_syM0.5[,4]-eta_truth_prod_positive_syM0.5,
                   eta_est_prod_positive_syM0.7[,1]-eta_truth_prod_positive_syM0.7, eta_est_prod_positive_syM0.7[,2]-eta_truth_prod_positive_syM0.7, eta_est_prod_positive_syM0.7[,3]-eta_truth_prod_positive_syM0.7, eta_est_prod_positive_syM0.7[,4]-eta_truth_prod_positive_syM0.7,
                   eta_est_prod_positive_syM1[,1]-eta_truth_prod_positive_syM1, eta_est_prod_positive_syM1[,2]-eta_truth_prod_positive_syM1, eta_est_prod_positive_syM1[,3]-eta_truth_prod_positive_syM1, eta_est_prod_positive_syM1[,4]-eta_truth_prod_positive_syM1)

eta_prod_diff <- c(eta_est_prod_bounded_syM0.5[,1]-eta_truth_prod_bounded_syM0.5, eta_est_prod_bounded_syM0.5[,2]-eta_truth_prod_bounded_syM0.5, eta_est_prod_bounded_syM0.5[,3]-eta_truth_prod_bounded_syM0.5, eta_est_prod_bounded_syM0.5[,4]-eta_truth_prod_bounded_syM0.5,
                   eta_est_prod_bounded_syM0.7[,1]-eta_truth_prod_bounded_syM0.7, eta_est_prod_bounded_syM0.7[,2]-eta_truth_prod_bounded_syM0.7, eta_est_prod_bounded_syM0.7[,3]-eta_truth_prod_bounded_syM0.7, eta_est_prod_bounded_syM0.7[,4]-eta_truth_prod_bounded_syM0.7,
                   eta_est_prod_bounded_syM1[,1]-eta_truth_prod_bounded_syM1, eta_est_prod_bounded_syM1[,2]-eta_truth_prod_bounded_syM1, eta_est_prod_bounded_syM1[,3]-eta_truth_prod_bounded_syM1, eta_est_prod_bounded_syM1[,4]-eta_truth_prod_bounded_syM1)


boxplot(eta_prod_diff ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=4),cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)
abline(h=0, lty=2)

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I"), each=100)
eta_prod_diff <- c(eta_est_pool_positive_syM0.5[,1]-eta_truth_pool_positive_syM0.5, eta_est_pool_positive_syM0.5[,2]-eta_truth_pool_positive_syM0.5, eta_est_pool_positive_syM0.5[,3]-eta_truth_pool_positive_syM0.5, 
                   eta_est_pool_positive_syM0.7[,1]-eta_truth_pool_positive_syM0.7, eta_est_pool_positive_syM0.7[,2]-eta_truth_pool_positive_syM0.7, eta_est_pool_positive_syM0.7[,3]-eta_truth_pool_positive_syM0.7, 
                   eta_est_pool_positive_syM1[,1]-eta_truth_pool_positive_syM1, eta_est_pool_positive_syM1[,2]-eta_truth_pool_positive_syM1, eta_est_pool_positive_syM1[,3]-eta_truth_pool_positive_syM1)

eta_prod_diff <- c(eta_est_pool_bounded_syM0.5[,1]-eta_truth_pool_bounded_syM0.5, eta_est_pool_bounded_syM0.5[,2]-eta_truth_pool_bounded_syM0.5, eta_est_pool_bounded_syM0.5[,3]-eta_truth_pool_bounded_syM0.5, 
                   eta_est_pool_bounded_syM0.7[,1]-eta_truth_pool_bounded_syM0.7, eta_est_pool_bounded_syM0.7[,2]-eta_truth_pool_bounded_syM0.7, eta_est_pool_bounded_syM0.7[,3]-eta_truth_pool_bounded_syM0.7, 
                   eta_est_pool_bounded_syM1[,1]-eta_truth_pool_bounded_syM1, eta_est_pool_bounded_syM1[,2]-eta_truth_pool_bounded_syM1, eta_est_pool_bounded_syM1[,3]-eta_truth_pool_bounded_syM1)

boxplot(eta_pool_diff ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=3),cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:9, labels = FALSE)
abline(h=0, lty=2)


#### get truth condition on (x+y)

eta_candidate_positive <- c(seq(from=0, to=1, by=0.1), seq(from=1.2, to=2, by=0.2), seq(from=3, to=5, by=0.5))
eta_grid_positive <- seq(from=0, to=5, by=0.01)

syM_true <- 1
pattern <- c(4, 2, 60)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
loc <- places(pattern)
loc <-places(pattern, missing_locs=which(!loc$Ox)) #put in missing once have structure

N <- loc$N-pattern[2]
n <- loc$n-pattern[2]
m <- loc$m
Ox <- loc$Ox[(0.5*pattern[2]+1):(N+0.5*pattern[2])]; #true if x is observed
Oy <- loc$Oy[(0.5*pattern[2]+1):(N+0.5*pattern[2])]; #true if y is observed
nx <- ny <- n; mx <- my<- m

XA_list <- (1:N)[Ox]
XM_list <- (1:N)[!Ox]

# t_block <- 10 # training blocks
# t_index <- 1:(t_block*pattern[2])
# t_index_hidden <- 1:(pattern[1]*t_block)
# YA_t <- YA[t_index]
# YM_t <- YM[t_index_hidden]
# XA_t <- XA[t_index]
# XA_list_t <- XA_list[t_index]
# XM_list_t <- XM_list[t_index_hidden]

num_test <- 30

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

# get posterior using training + calibration

stan_data_tc <- list(b=1, eta=1, N=N, nx=n, mx=m, ny=n, my=m, theta=theta, sigma_x=sigma_x, YA=YA, YM=YM, XA=XA,
                     YA_list=XA_list, YM_list=XM_list, XA_list=XA_list, XM_list=XM_list)

load("test_data_Fig5.RData")

log_prod_pp_test_eta_syM1 <- log_pool_pp_test_eta_syM1 <- array(0, c(length(eta_candidate_positive), num_test, num_data))

for (i_data in seq_len(num_data)) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  
  stan_data_tc$YA <- YA
  stan_data_tc$YM <- YM
  stan_data_tc$XA <- XA
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data_tc$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_pp_test_eta_syM1[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
      log_pool_pp_test_eta_syM1[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}

save(log_prod_pp_test_eta_syM1, log_pool_pp_test_eta_syM1, file="log_pp_test_syM1_condition_on_xy.RData")

log_prod_pp_test_eta_avg <- apply(log_prod_pp_test_eta_syM1, c(1,3), mean)
log_pool_pp_test_eta_avg <- apply(log_pool_pp_test_eta_syM1, c(1,3), mean)

eta_truth_prod_positive_syM1_xy <- eta_truth_pool_positive_syM1_xy <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_test_eta_avg[, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_truth_prod_positive_syM1_xy[i_data] <- eta_grid_positive[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_test_eta_avg[, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_truth_pool_positive_syM1_xy[i_data] <- eta_grid_positive[which.max(log_px)]
}

eta_truth_prod_bounded_syM1_xy <- eta_truth_pool_bounded_syM1_xy <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive[1:11], log_prod_pp_test_eta_avg[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid)$y
  eta_truth_prod_bounded_syM1_xy[i_data] <- eta_grid[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive[1:11], log_pool_pp_test_eta_avg[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid)$y
  eta_truth_pool_bounded_syM1_xy[i_data] <- eta_grid[which.max(log_px)]
}

save(eta_truth_prod_bounded_syM1_xy, eta_truth_pool_bounded_syM1_xy, eta_truth_prod_positive_syM1_xy, eta_truth_pool_positive_syM1_xy, file="eta_truth_syM1_bounded_and_positive_1000test_xy.RData")

save(eta_est_prod1, eta_est_pool1, eta_truth_prod, eta_truth_pool, file="eta_est_syM1_bounded_1000test.RData")


syM_true <- 0.7
load("test_data_Fig5_syM0.7.RData")
log_prod_pp_test_eta_syM0.7 <- log_pool_pp_test_eta_syM0.7 <- array(0, c(length(eta_candidate_positive), num_test, num_data))

for (i_data in seq_len(num_data)) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  
  stan_data_tc$YA <- YA
  stan_data_tc$YM <- YM
  stan_data_tc$XA <- XA
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data_tc$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_pp_test_eta_syM0.7[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
      log_pool_pp_test_eta_syM0.7[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}

save(log_prod_pp_test_eta_syM0.7, log_pool_pp_test_eta_syM0.7, file="log_pp_test_syM0.7_condition_on_xy.RData")

log_prod_pp_test_eta_avg0.7 <- apply(log_prod_pp_test_eta_syM0.7, c(1,3), mean)
log_pool_pp_test_eta_avg0.7 <- apply(log_pool_pp_test_eta_syM0.7, c(1,3), mean)

eta_truth_prod_positive_syM0.7_xy <- eta_truth_pool_positive_syM0.7_xy <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_test_eta_avg0.7[, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_truth_prod_positive_syM0.7_xy[i_data] <- eta_grid_positive[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_test_eta_avg0.7[, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_truth_pool_positive_syM0.7_xy[i_data] <- eta_grid_positive[which.max(log_px)]
}

eta_truth_prod_bounded_syM0.7_xy <- eta_truth_pool_bounded_syM0.7_xy <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive[1:11], log_prod_pp_test_eta_avg0.7[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid)$y
  eta_truth_prod_bounded_syM0.7_xy[i_data] <- eta_grid[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive[1:11], log_pool_pp_test_eta_avg0.7[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid)$y
  eta_truth_pool_bounded_syM0.7_xy[i_data] <- eta_grid[which.max(log_px)]
}

save(eta_truth_prod_bounded_syM0.7_xy, eta_truth_pool_bounded_syM0.7_xy, eta_truth_prod_positive_syM0.7_xy, eta_truth_pool_positive_syM0.7_xy, file="eta_truth_syM0.7_bounded_and_positive_1000test_xy.RData")


syM_true <- 0.5
load("test_data_Fig5_syM0.5.RData")
log_prod_pp_test_eta_syM0.5 <- log_pool_pp_test_eta_syM0.5 <- array(0, c(length(eta_candidate_positive), num_test, num_data))

for (i_data in seq_len(num_data)) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  YM <- y[!Oy]
  YA <- y[Oy]
  XA <- x[Ox]
  
  stan_data_tc$YA <- YA
  stan_data_tc$YM <- YM
  stan_data_tc$XA <- XA
  
  for (i_eta in 1:length(eta_candidate_positive)) {
    
    stan_data_tc$eta <- eta_candidate_positive[i_eta]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_pp_test_eta_syM0.5[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
      log_pool_pp_test_eta_syM0.5[i_eta, i_test, i_data] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}

save(log_prod_pp_test_eta_syM0.5, log_pool_pp_test_eta_syM0.5, file="log_pp_test_syM0.5_condition_on_xy.RData")

log_prod_pp_test_eta_avg0.5 <- apply(log_prod_pp_test_eta_syM0.5, c(1,3), mean)
log_pool_pp_test_eta_avg0.5 <- apply(log_pool_pp_test_eta_syM0.5, c(1,3), mean)


eta_truth_prod_positive_syM0.5_xy <- eta_truth_pool_positive_syM0.5_xy <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive, log_prod_pp_test_eta_avg0.5[, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid_positive)$y
  eta_truth_prod_positive_syM0.5_xy[i_data] <- eta_grid_positive[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive, log_pool_pp_test_eta_avg0.5[, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid_positive)$y
  eta_truth_pool_positive_syM0.5_xy[i_data] <- eta_grid_positive[which.max(log_px)]
}

eta_truth_prod_bounded_syM0.5_xy <- eta_truth_pool_bounded_syM0.5_xy <- numeric(num_data)
for (i_data in seq_len(num_data)) {
  
  smooth_prod <- smooth.spline(eta_candidate_positive[1:11], log_prod_pp_test_eta_avg0.5[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_prod, eta_grid)$y
  eta_truth_prod_bounded_syM0.5_xy[i_data] <- eta_grid[which.max(log_px)]
  
  smooth_pool <- smooth.spline(eta_candidate_positive[1:11], log_pool_pp_test_eta_avg0.5[1:11, i_data], spar=0.3)
  log_px <- predict(smooth_pool, eta_grid)$y
  eta_truth_pool_bounded_syM0.5_xy[i_data] <- eta_grid[which.max(log_px)]
}


save(eta_truth_prod_bounded_syM0.5_xy, eta_truth_pool_bounded_syM0.5_xy, eta_truth_prod_positive_syM0.5_xy, eta_truth_pool_positive_syM0.5_xy, file="eta_truth_syM0.5_bounded_and_positive_1000test_xy.RData")

load("eta_truth_syM1_bounded_and_positive_1000test.RData")
load("eta_truth_syM0.7_bounded_and_positive_1000test.RData")
load("eta_truth_syM0.5_bounded_and_positive_1000test.RData")

load("eta_estimate_syM0.5_bounded.RData")
boxplot(eta_truth_prod_bounded_syM0.5_xy)
boxplot(eta_truth_pool_bounded_syM0.5_xy)

plot(eta_truth_prod_bounded_syM1, eta_truth_prod_bounded_syM1_xy, xlim=c(0,1), ylim=c(0,1), cex=0.5)
abline(a=0, b=1, lty=2)

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"), each=100)
eta_prod_box <- c(eta_est_prod_bounded_syM0.5[,1], eta_est_prod_bounded_syM0.5[,2], eta_est_prod_bounded_syM0.5[,3], eta_est_prod_bounded_syM0.5[,4], eta_truth_prod_bounded_syM0.5, 
                  eta_est_prod_bounded_syM0.7[,1], eta_est_prod_bounded_syM0.7[,2], eta_est_prod_bounded_syM0.7[,3], eta_est_prod_bounded_syM0.7[,4], eta_truth_prod_bounded_syM0.7, 
                  eta_est_prod_bounded_syM1[,1], eta_est_prod_bounded_syM1[,2], eta_est_prod_bounded_syM1[,3], eta_est_prod_bounded_syM1[,4], eta_truth_prod_bounded_syM1)
boxplot(eta_prod_box ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=5), cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:15, labels = FALSE)

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"), each=100)
eta_pool_box <- c(eta_est_pool_bounded_syM0.5[,1], eta_est_pool_bounded_syM0.5[,2], eta_est_pool_bounded_syM0.5[,3], eta_truth_pool_bounded_syM0.5, 
                  eta_est_pool_bounded_syM0.7[,1], eta_est_pool_bounded_syM0.7[,2], eta_est_pool_bounded_syM0.7[,3], eta_truth_pool_bounded_syM0.7, 
                  eta_est_pool_bounded_syM1[,1], eta_est_pool_bounded_syM1[,2], eta_est_pool_bounded_syM1[,3], eta_truth_pool_bounded_syM1)
boxplot(eta_pool_box ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=4), cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)

eta_prod_box_positive <- c(eta_est_prod_positive_syM0.5[,1], eta_est_prod_positive_syM0.5[,2], eta_est_prod_positive_syM0.5[,3], eta_est_prod_positive_syM0.5[,4], eta_truth_prod_positive_syM0.5, 
                  eta_est_prod_positive_syM0.7[,1], eta_est_prod_positive_syM0.7[,2], eta_est_prod_positive_syM0.7[,3], eta_est_prod_positive_syM0.7[,4], eta_truth_prod_positive_syM0.7, 
                  eta_est_prod_positive_syM1[,1], eta_est_prod_positive_syM1[,2], eta_est_prod_positive_syM1[,3], eta_est_prod_positive_syM1[,4], eta_truth_prod_positive_syM1)
boxplot(eta_prod_box_positive ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=5), cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:15, labels = FALSE)

eta_pool_box_positive <- c(eta_est_pool_positive_syM0.5[,1], eta_est_pool_positive_syM0.5[,2], eta_est_pool_positive_syM0.5[,3], eta_truth_pool_positive_syM0.5, 
                  eta_est_pool_positive_syM0.7[,1], eta_est_pool_positive_syM0.7[,2], eta_est_pool_positive_syM0.7[,3], eta_truth_pool_positive_syM0.7, 
                  eta_est_pool_positive_syM1[,1], eta_est_pool_positive_syM1[,2], eta_est_pool_positive_syM1[,3], eta_truth_pool_positive_syM1)
boxplot(eta_pool_box_positive ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=4), cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)

## get differences: eta_estimator - truth_{xy}
group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"), each=100)
eta_prod_diff <- c(eta_est_prod_bounded_syM0.5[,1]-eta_truth_prod_bounded_syM0.5_xy, eta_est_prod_bounded_syM0.5[,2]-eta_truth_prod_bounded_syM0.5_xy, eta_est_prod_bounded_syM0.5[,3]-eta_truth_prod_bounded_syM0.5_xy, eta_est_prod_bounded_syM0.5[,4]-eta_truth_prod_bounded_syM0.5_xy, eta_truth_prod_bounded_syM0.5-eta_truth_prod_bounded_syM0.5_xy,                   
                   eta_est_prod_bounded_syM0.7[,1]-eta_truth_prod_bounded_syM0.7_xy, eta_est_prod_bounded_syM0.7[,2]-eta_truth_prod_bounded_syM0.7_xy, eta_est_prod_bounded_syM0.7[,3]-eta_truth_prod_bounded_syM0.7_xy, eta_est_prod_bounded_syM0.7[,4]-eta_truth_prod_bounded_syM0.7_xy, eta_truth_prod_bounded_syM0.7-eta_truth_prod_bounded_syM0.7_xy, 
                   eta_est_prod_bounded_syM1[,1]-eta_truth_prod_bounded_syM1_xy, eta_est_prod_bounded_syM1[,2]-eta_truth_prod_bounded_syM1_xy, eta_est_prod_bounded_syM1[,3]-eta_truth_prod_bounded_syM1_xy, eta_est_prod_bounded_syM1[,4]-eta_truth_prod_bounded_syM1_xy, eta_truth_prod_bounded_syM1-eta_truth_prod_bounded_syM1_xy)


boxplot(eta_prod_diff ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=5),cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:15, labels = FALSE)
abline(h=0, lty=2)

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"), each=100)
eta_pool_diff <- c(eta_est_pool_bounded_syM0.5[,1]-eta_truth_pool_bounded_syM0.5_xy, eta_est_pool_bounded_syM0.5[,2]-eta_truth_pool_bounded_syM0.5_xy, eta_est_pool_bounded_syM0.5[,3]-eta_truth_pool_bounded_syM0.5_xy, eta_truth_pool_bounded_syM0.5-eta_truth_pool_bounded_syM0.5_xy,
                   eta_est_pool_bounded_syM0.7[,1]-eta_truth_pool_bounded_syM0.7_xy, eta_est_pool_bounded_syM0.7[,2]-eta_truth_pool_bounded_syM0.7_xy, eta_est_pool_bounded_syM0.7[,3]-eta_truth_pool_bounded_syM0.7_xy, eta_truth_pool_bounded_syM0.7-eta_truth_pool_bounded_syM0.7_xy,
                   eta_est_pool_bounded_syM1[,1]-eta_truth_pool_bounded_syM1_xy, eta_est_pool_bounded_syM1[,2]-eta_truth_pool_bounded_syM1_xy, eta_est_pool_bounded_syM1[,3]-eta_truth_pool_bounded_syM1_xy, eta_truth_pool_bounded_syM1-eta_truth_pool_bounded_syM1_xy)

boxplot(eta_pool_diff ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=4),cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)
abline(h=0, lty=2)