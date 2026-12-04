# Appendix Figure F9: Normal mixture example
# One R script. Put biased_b_eta.stan in the same working directory.
# Requires: install.packages("rstan") and a working RStan toolchain.

library(rstan)
stan_model <- rstan::stan_model("biased_b_eta.stan")

# ----- 1. Settings -----
n <- 30
m <- 60
phi_true <- 0
theta_true <- 6
sigma_z <- 4
sigma_y <- 1
sigma_theta <- 0.33
rho <- 0.9

num_data <- 100                 # Try 2 first to check the script
num_test <- 30
train_prop <- c(0.2, 0.4, 0.6, 0.8)
b_candidate <- seq(0, 3, by=0.2)
b_grid <- seq(0, 3, by=0.01)

main_iter <- 2000
main_chain <- 4
warmup <- 1000
thin <- 1

# ----- 2. Functions -----
generate_Z <- function(seed, n, phi, sigma) {
  set.seed(seed)
  rnorm(n, mean=phi, sd=sigma)
}

generate_Y <- function(seed, m, rho, phi, theta, sigma) {
  set.seed(seed)
  component <- rbinom(m, size=1, prob=rho)
  mu <- ifelse(component == 1, phi, theta)
  rnorm(m, mean=mu, sd=sigma)
}

log_sum_exp <- function(x) {
  mx <- max(x)
  if (!is.finite(mx)) return(mx)
  mx + log(sum(exp(x - mx)))
}

# Each entry is the joint log likelihood of a block at one posterior phi draw.
loglik_fn <- function(post_samples, Z_block, sigma_z) {
  q <- length(Z_block)
  -q * log(sigma_z * sqrt(2*pi)) -
    (sum(Z_block^2) - 2*post_samples*sum(Z_block) +
       q*post_samples^2) / (2*sigma_z^2)
}

log_pp <- function(post_samples, Z_calib, sigma_z, m_block, loglik_fn) {
  n_obs <- length(Z_calib)
  stopifnot(n_obs %% m_block == 0)
  J <- n_obs / m_block
  T <- length(post_samples)

  per_j <- numeric(J)
  for (j in seq_len(J)) {
    start <- (j-1)*m_block + 1
    end <- j*m_block
    ell <- loglik_fn(post_samples, Z_calib[start:end], sigma_z)
    per_j[j] <- log_sum_exp(ell) - log(T)
  }
  sum(per_j)
}

# Random-walk MH for the hyperposterior with b ~ Uniform(0,3).
# As in the original workflow, the log calibration score is spline-smoothed.
update_b <- function(main=100000, T_main=10, rw_b=0.1, model) {
  stopifnot(main %% T_main == 0)
  b_values <- numeric(main / T_main)
  b <- runif(1, 0, 3)
  logp <- predict(model, b)$y

  for (i in seq_len(main)) {
    b_new <- rnorm(1, b, rw_b)
    if (b_new >= 0 && b_new <= 3) {
      logp_new <- predict(model, b_new)$y
      if (log(runif(1)) < logp_new - logp) {
        b <- b_new
        logp <- logp_new
      }
    }
    if (i %% T_main == 0) b_values[i/T_main] <- b
  }
  list(b=b_values)
}

# ----- 3. Calibration: split Z, fit on training Z + all Y -----
log_prod_pp_split <- log_pool_pp_split <-
  array(NA_real_, c(length(b_candidate), num_data, length(train_prop)))

for (i_data in seq_len(num_data)) {
  cat("Calibration:", i_data, "\n")
  Z <- generate_Z(i_data, n, phi_true, sigma_z)
  Y <- generate_Y(10000 + i_data, m, rho, phi_true, theta_true, sigma_y)

  for (i_k in seq_along(train_prop)) {
    n_train <- as.integer(round(n * train_prop[i_k]))
    Z_train <- Z[1:n_train]
    Z_calib <- Z[(n_train+1):n]

    stan_data_train <- list(b=1, eta=1, n=n_train, m=m,
                            Z=Z_train, Y=Y, sigma_z=sigma_z,
                            sigma_y=sigma_y, sigma_theta=sigma_theta)

    for (i_b in seq_along(b_candidate)) {
      stan_data_train$b <- b_candidate[i_b]
      fit <- sampling(stan_model, data=stan_data_train,
                      iter=main_iter, chains=main_chain,
                      warmup=warmup, thin=thin, refresh=0,
                      seed=100000 + i_data*1000 + i_k*100 + i_b)
      varphi <- rstan::extract(fit)$phi

      log_prod_pp_split[i_b, i_data, i_k] <-
        log_pp(varphi, Z_calib, sigma_z, m_block=1, loglik_fn)
      log_pool_pp_split[i_b, i_data, i_k] <-
        log_pp(varphi, Z_calib, sigma_z,
               m_block=length(Z_calib), loglik_fn)
    }
  }
}

save(log_prod_pp_split, log_pool_pp_split, file="FigE9_calibration.RData")

# ----- 4. Estimate b (maximiser and hyperposterior mean) -----
b_opt_prod <- b_opt_pool <- b_pm_prod <- b_pm_pool <-
  matrix(NA_real_, nrow=num_data, ncol=length(train_prop))

for (i_data in seq_len(num_data)) {
  for (i_k in seq_along(train_prop)) {
    smooth_prod <- smooth.spline(b_candidate,
                                log_prod_pp_split[, i_data, i_k], spar=0.3)
    log_px <- predict(smooth_prod, b_grid)$y
    b_opt_prod[i_data, i_k] <- b_grid[which.max(log_px)]
    set.seed(200000 + i_data*10 + i_k)
    b_pm_prod[i_data, i_k] <- mean(update_b(100000, 10, 0.1, smooth_prod)$b)

    smooth_pool <- smooth.spline(b_candidate,
                                log_pool_pp_split[, i_data, i_k], spar=0.3)
    log_px <- predict(smooth_pool, b_grid)$y
    b_opt_pool[i_data, i_k] <- b_grid[which.max(log_px)]
    set.seed(300000 + i_data*10 + i_k)
    b_pm_pool[i_data, i_k] <- mean(update_b(100000, 10, 0.1, smooth_pool)$b)
  }
}

save(b_opt_prod, b_pm_prod, b_opt_pool, b_pm_pool,
     file="FigE9_b_estimates.RData")

# ----- 5. Independent test datasets (same tests for all methods) -----
Z_test <- array(NA_real_, c(n, num_test, num_data))
for (i_data in seq_len(num_data)) {
  for (i_test in seq_len(num_test)) {
    test_seed <- 20000 + (i_data-1)*num_test + i_test
    Z_test[, i_test, i_data] <-
      generate_Z(test_seed, n, phi_true, sigma_z)
  }
}

# ----- 6. Refit using ALL Z and Y; calculate product/pooled test scores -----
# Methods: 1 product maximiser; 2 product posterior mean;
#          3 pooled maximiser;  4 pooled posterior mean.
log_split_test <- array(NA_real_, c(4, length(train_prop), num_test, num_data))
log_split_bayes <- log_split_cut <- array(NA_real_, c(2, num_test, num_data))

for (i_data in seq_len(num_data)) {
  cat("Refitting:", i_data, "\n")
  Z <- generate_Z(i_data, n, phi_true, sigma_z)
  Y <- generate_Y(10000 + i_data, m, rho, phi_true, theta_true, sigma_y)

  stan_data_tc <- list(b=1, eta=1, n=n, m=m, Z=Z, Y=Y,
                       sigma_z=sigma_z, sigma_y=sigma_y,
                       sigma_theta=sigma_theta)

  for (i_k in seq_along(train_prop)) {
    b_methods <- c(b_opt_prod[i_data,i_k], b_pm_prod[i_data,i_k],
                   b_opt_pool[i_data,i_k], b_pm_pool[i_data,i_k])

    for (method in 1:4) {
      stan_data_tc$b <- b_methods[method]
      stan_data_tc$eta <- 1
      fit <- sampling(stan_model, data=stan_data_tc,
                      iter=main_iter, chains=main_chain,
                      warmup=warmup, thin=thin, refresh=0,
                      seed=500000 + i_data*100 + i_k*10 + method)
      varphi <- rstan::extract(fit)$phi

      block_size <- if (method <= 2) 1 else n
      for (i_test in seq_len(num_test)) {
        log_split_test[method,i_k,i_test,i_data] <-
          log_pp(varphi, Z_test[,i_test,i_data], sigma_z,
                 m_block=block_size, loglik_fn)
      }
    }
  }

  # Bayes and Cut do NOT depend on training proportion after refitting.
  # Fit each once per dataset, rather than once per split.
  for (reference in 1:2) {
    stan_data_tc$b <- 1
    stan_data_tc$eta <- if (reference == 1) 1 else 0
    fit <- sampling(stan_model, data=stan_data_tc,
                    iter=main_iter, chains=main_chain,
                    warmup=warmup, thin=thin, refresh=0,
                    seed=700000 + i_data*10 + reference)
    varphi <- rstan::extract(fit)$phi

    for (i_test in seq_len(num_test)) {
      score_prod <- log_pp(varphi, Z_test[,i_test,i_data], sigma_z,
                           m_block=1, loglik_fn)
      score_pool <- log_pp(varphi, Z_test[,i_test,i_data], sigma_z,
                           m_block=n, loglik_fn)
      if (reference == 1) {
        log_split_bayes[,i_test,i_data] <- c(score_prod, score_pool)
      } else {
        log_split_cut[,i_test,i_data] <- c(score_prod, score_pool)
      }
    }
  }
}

save(log_split_test, log_split_bayes, log_split_cut,
     file="FigE9_test_scores.RData")

# ----- 7. Expected LOG predictive-density differences -----
# Average across the 30 test datasets BEFORE subtracting the reference.
log_test_avg <- apply(log_split_test, c(1,2,4), mean)
log_bayes_avg <- apply(log_split_bayes, c(1,3), mean)
log_cut_avg <- apply(log_split_cut, c(1,3), mean)

method_names <- c("opt_prod", "pm_prod", "opt_pool", "pm_pool")
delta_bayes <- delta_cut <- vector("list", 4)
names(delta_bayes) <- names(delta_cut) <- method_names

for (method in 1:4) {
  delta_bayes[[method]] <- delta_cut[[method]] <-
    matrix(NA_real_, nrow=num_data, ncol=length(train_prop))
  ref_row <- if (method <= 2) 1 else 2
  for (i_k in seq_along(train_prop)) {
    delta_bayes[[method]][,i_k] <- log_test_avg[method,i_k,] -
      log_bayes_avg[ref_row,]
    delta_cut[[method]][,i_k] <- log_test_avg[method,i_k,] -
      log_cut_avg[ref_row,]
  }
  colnames(delta_bayes[[method]]) <- train_prop
  colnames(delta_cut[[method]]) <- train_prop
}

save(delta_bayes, delta_cut, file="FigE9_logscore_differences.RData")

# ----- 8. Figure E9: 2 x 2 expected-log-score panels -----
# Hyperposterior MEAN plug-in: same style as the original final plot.
pdf("FigE9_logscore_mean.pdf", width=10, height=7)
par(mfrow=c(2,2), mar=c(4,4,3,1))
for (method in c(2,4)) {
  for (reference in c("Bayes", "Cut")) {
    xx <- if (reference == "Bayes") delta_bayes[[method]] else delta_cut[[method]]
    title <- paste(if (method == 2) "Product" else "Pooled", "vs", reference)
    boxplot(xx, names=train_prop, main=title,
            xlab="Training proportion", ylab="Expected log-score difference")
    abline(h=0, lty=2)
  }
}
dev.off()

# Calibration maximiser plug-in: analogous figure.
pdf("FigE9_logscore_mode.pdf", width=10, height=7)
par(mfrow=c(2,2), mar=c(4,4,3,1))
for (method in c(1,3)) {
  for (reference in c("Bayes", "Cut")) {
    xx <- if (reference == "Bayes") delta_bayes[[method]] else delta_cut[[method]]
    title <- paste(if (method == 1) "Product" else "Pooled", "vs", reference)
    boxplot(xx, names=train_prop, main=title,
            xlab="Training proportion", ylab="Expected log-score difference")
    abline(h=0, lty=2)
  }
}
dev.off()

# For the old exponential display, use for example:
# boxplot(exp(delta_bayes$pm_prod), log="y", names=train_prop)
# abline(h=1, lty=2)
