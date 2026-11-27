# Settings shared by eta_est_code.R and Fig5_ratio.R
library(rstan)

syM_values <- c(0.5, 0.7, 1)
num_data <- 100
num_test <- 30
t_block <- 10
c_block <- 50
test_block <- 100

# Six consecutive states in a block: A, M, M, M, M, A.
# The AR(1) process is continuous across blocks, as in the original code.
pattern <- c(4, 2, t_block + c_block)
Ox <- Oy <- rep(c(TRUE, rep(FALSE, 4), TRUE), pattern[3])
N <- length(Ox)
n <- sum(Ox)
m <- sum(!Ox)
XA_list <- which(Ox)
XM_list <- which(!Ox)

t_index <- seq_len(2 * t_block)
t_index_hidden <- seq_len(4 * t_block)
c_index <- (1:n)[-t_index]
c_index_hidden <- (1:m)[-t_index_hidden]

Ox_test <- Oy_test <- rep(c(TRUE, rep(FALSE, 4), TRUE), test_block)
N_test <- length(Ox_test)
n_test <- sum(Ox_test)

theta <- theta_true <- 0.5
sigma_x <- sx_true <- sqrt(0.5)
syA_true <- 1

eta_candidate <- seq(0, 1, by = 0.1)
eta_grid <- seq(0, 1, by = 0.01)
m_block <- 2
main_iter <- 2000
main_chain <- 4
warmup <- 1000
thin <- 1

# Generate the latent AR(1) process.
generate_X_sy <- function(seed, N, theta_true, sigma_x_true) {
  set.seed(seed)
  x <- numeric(N)
  x[1] <- rnorm(1, 0, sqrt(sigma_x_true^2 / (1 - theta_true^2)))
  for (i in 2:N) {
    x[i] <- theta_true * x[i-1] + sigma_x_true * rnorm(1)
  }
  list(x = x)
}

# Generate observations. Always use a different seed from the X generator.
generate_Y_sy <- function(seed, x, Oy, syA_true, syM_true) {
  set.seed(seed)
  y <- numeric(length(x))
  for (i in seq_along(x)) {
    if (Oy[i]) {
      y[i] <- rnorm(1, x[i], syA_true)
    } else {
      y[i] <- rnorm(1, x[i], syM_true)
    }
  }
  list(y = y)
}

# Original random-walk MH algorithm for eta ~ Uniform(0,1).
update_eta_uniform <- function(main = 1000, T_main = 10, rw_eta = 0.1, model) {
  eta_values <- numeric(main / T_main + 1)
  eta <- eta_values[1] <- runif(1)
  for (i in seq_len(main)) {
    eta_new <- rnorm(1, eta, rw_eta)
    if (eta_new >= 0 && eta_new <= 1) {
      r <- predict(model, eta_new)$y - predict(model, eta)$y
      if (log(runif(1)) < r) eta <- eta_new
    }
    if (i %% T_main == 0) eta_values[i / T_main + 1] <- eta
  }
  list(eta = eta_values)
}

log_sum_exp <- function(x) {
  mx <- max(x)
  if (!is.finite(mx)) return(mx)
  mx + log(sum(exp(x - mx)))
}

# One log likelihood per posterior draw (sigma2_y is a variance).
# Equivalent to the original rowSums(dnorm(..., log=TRUE)).
loglik_fn <- function(post_samples, y_block, theta_y_block) {
  stopifnot(length(y_block) == length(theta_y_block))
  ss <- sum((y_block - theta_y_block)^2)
  -0.5 * (length(y_block) * log(2 * pi * post_samples) +
            ss / post_samples)
}

# Product: m=2. Pooled: m=length(y).
# Average likelihoods over posterior draws, take logs, sum over blocks.
log_pp <- function(post_samples, y, theta_y, m, loglik_fn) {
  stopifnot(length(y) == length(theta_y), m > 0,
            length(y) %% m == 0, length(post_samples) > 0,
            all(is.finite(post_samples)), all(post_samples > 0))
  J <- length(y) / m
  T <- length(post_samples)
  per_j <- numeric(J)
  for (j in seq_len(J)) {
    start <- (j-1) * m + 1
    end <- j * m
    ell <- loglik_fn(post_samples, y[start:end], theta_y[start:end])
    per_j[j] <- log_sum_exp(ell) - log(T)
  }
  sum(per_j)
}
