# Figure 2: product and pooled calibration of b (eta = 1)

library(rstan)
library(matrixStats)

# 1. Data and settings --------------------------------------------------------

# Set this to the directory containing your original RData files.
data_dir <- "."
stan_model <- rstan::stan_model("biased_b_eta.stan")

load(file.path(data_dir, "normal_training_high.RData"))
Z_train_mod <- d0$Z
Y_train_mod <- d0$Y

load(file.path(data_dir, "normal_calibration_high.RData"))
Z_calib_mod <- d1$Z
Y_calib_mod <- d1$Y

n <- 30; m <- 60
phi_true <- 0; theta_true <- 6
sigma_z <- 4; sigma_y <- 1; sigma_theta <- 0.33

b_candidate <- seq(from = 0, to = 3, by = 0.2)
b_grid <- seq(from = 0, to = 3, by = 0.01)
calib_size <- c(10, 100, 1000, 10000)

main_iter <- 2000
main_chain <- 4
warmup <- 1000
thin <- 1
epsilon <- 1e-8

# The parameter KL estimator is not used in the final plots.
# Set TRUE if you also want to compute the earlier estimator.
run_parameter_KL <- FALSE

# No original MCMC seed is recorded in the supplied script.
# set.seed(your_original_seed)

stopifnot(length(Z_train_mod) == n, length(Y_train_mod) == m,
          length(Z_calib_mod) >= max(calib_size))

# Data generators (not used to replace the original saved datasets).
generate_Z <- function(seed, n, phi, sigma) {
  set.seed(seed)
  return(rnorm(n, mean = phi, sd = sigma))
}

generate_Y <- function(seed, m, rho, phi, theta, sigma) {
  set.seed(seed)
  component <- rbinom(m, size = 1, prob = rho)
  mu <- ifelse(component == 1, phi, theta)
  return(rnorm(m, mean = mu, sd = sigma))
}

stan_data_train <- list(b = 1, eta = 1, n = n, m = m,
                        Z = Z_train_mod, Y = Y_train_mod,
                        sigma_z = sigma_z, sigma_y = sigma_y,
                        sigma_theta = sigma_theta)


# 2. Log posterior predictive densities --------------------------------------

log_sum_exp <- function(x) {
  mx <- max(x)
  if (!is.finite(mx)) return(mx)
  mx + log(sum(exp(x - mx)))
}

loglik_fn <- function(post_samples, Z_calib_block, sigma_z) {
  m_block <- length(Z_calib_block)
  T <- length(post_samples)

  # Rows: posterior samples; columns: observations in a calibration block.
  mean_mat <- matrix(post_samples, nrow = T, ncol = m_block)
  Z_mat <- matrix(Z_calib_block, nrow = T, ncol = m_block, byrow = TRUE)

  rowSums(dnorm(Z_mat, mean = mean_mat, sd = sigma_z, log = TRUE))
}

log_pp <- function(post_samples, Z_calib, sigma_z, m_block, loglik_fn) {
  n <- length(Z_calib)
  J <- n / m_block
  T <- length(post_samples)

  stopifnot(n %% m_block == 0)
  per_j <- numeric(J)
  for (j in seq_len(J)) {
    start <- (j - 1) * m_block + 1
    end <- j * m_block
    Z_calib_block <- Z_calib[start:end]

    ell <- loglik_fn(post_samples, Z_calib_block, sigma_z)
    per_j[j] <- log_sum_exp(ell) - log(T)
  }

  return(sum(per_j))
}

# Rows: b candidates; columns: calibration sample sizes.
log_prod_pp <- log_pool_pp <- matrix(0, length(b_candidate), length(calib_size))

for (i_b in seq_along(b_candidate)) {
  cat("Calibration: i_b =", i_b, "\n")
  stan_data_train$b <- b_candidate[i_b]

  fit <- sampling(stan_model, data = stan_data_train,
                  iter = main_iter, chains = main_chain,
                  warmup = warmup, thin = thin, refresh = 0)
  varphi <- extract(fit)$phi

  for (i_calib in seq_along(calib_size)) {
    Z_calib <- Z_calib_mod[seq_len(calib_size[i_calib])]

    log_prod_pp[i_b, i_calib] <- log_pp(varphi, Z_calib, sigma_z,
                                      m_block = 1, loglik_fn = loglik_fn)
    log_pool_pp[i_b, i_calib] <- log_pp(varphi, Z_calib, sigma_z,
                                      m_block = length(Z_calib), loglik_fn = loglik_fn)
  }
}

# For the high case, use a new filename rather than overwrite the old low file.
save(log_prod_pp, log_pool_pp, file = "normal_m1_b_log_pp_high.RData")
# To reuse these results, skip the loop above and load this RData file.


# 3. Hyperposterior densities -------------------------------------------------

normalise <- function(log_px, b_grid) {
  px <- exp(log_px - max(log_px))
  return(px / (sum(px) * (b_grid[2] - b_grid[1])))
}

smooth_prod <- smooth_pool <- vector("list", length(calib_size))
normal_prod <- normal_pool <- matrix(0, length(b_grid), length(calib_size))

for (i_calib in seq_along(calib_size)) {
  smooth_prod[[i_calib]] <- smooth.spline(b_candidate, log_prod_pp[, i_calib], spar = 0.3)
  smooth_pool[[i_calib]] <- smooth.spline(b_candidate, log_pool_pp[, i_calib], spar = 0.3)

  log_px <- predict(smooth_prod[[i_calib]], b_grid)$y
  normal_prod[, i_calib] <- normalise(log_px, b_grid)

  log_px <- predict(smooth_pool[[i_calib]], b_grid)$y
  normal_pool[, i_calib] <- normalise(log_px, b_grid)
}

# For example, inspect the product spline for J = 10:
# plot(b_candidate, log_prod_pp[, 1], type = "l")
# lines(b_grid, predict(smooth_prod[[1]], b_grid)$y, col = "blue")


# 4. Product limiting target -------------------------------------------------

# Product: approximate the population objective using 10^6 observations.
log_prod_J6 <- numeric(length(b_candidate))
Z_J6 <- generate_Z(1234, 10^6, phi_true, sigma_z)

for (i_b in seq_along(b_candidate)) {
  cat("Product limit: i_b =", i_b, "\n")
  stan_data_train$b <- b_candidate[i_b]

  fit <- sampling(stan_model, data = stan_data_train,
                  iter = main_iter, chains = main_chain,
                  warmup = warmup, thin = thin, refresh = 0)
  varphi <- extract(fit)$phi

  log_prod_J6[i_b] <- log_pp(varphi, Z_J6, sigma_z,
                           m_block = 1, loglik_fn = loglik_fn)
}

save(log_prod_J6, file = "log_prod_J6_high.RData")

smooth_prod_J6 <- smooth.spline(b_candidate, log_prod_J6, spar = 0.3)
log_px <- predict(smooth_prod_J6, b_grid)$y
normal_prod_J6 <- normalise(log_px, b_grid)
tilde_s_inf_1 <- b_grid[which.max(normal_prod_J6)]


# 5. Posterior means of b -----------------------------------------------------

# Original random-walk Metropolis-Hastings sampler.
update_b <- function(main = 1000, T_main = 10, rw = 0.1, model) {
  b_pos <- numeric(main / T_main + 1)
  b <- b_pos[1] <- runif(1)

  for (i in seq_len(main)) {
    b_new <- rnorm(1, b, rw)
    if (b_new >= 0 && b_new <= 3) {
      r <- predict(model, b_new)$y - predict(model, b)$y
      if (log(runif(1)) < r) {
        b <- b_new
      }
    }
    if (i %% T_main == 0) {
      b_pos[i / T_main + 1] <- b
    }
  }
  return(list(b = b_pos))
}

b_prod_post <- b_pool_post <- vector("list", length(calib_size))
b_prod_pm <- b_pool_pm <- numeric(length(calib_size))

for (i_calib in seq_along(calib_size)) {
  b_prod_post[[i_calib]] <- update_b(100000, 10, 0.1, smooth_prod[[i_calib]])$b
  b_prod_pm[i_calib] <- mean(b_prod_post[[i_calib]])
}

for (i_calib in seq_along(calib_size)) {
  b_pool_post[[i_calib]] <- update_b(100000, 10, 0.1, smooth_pool[[i_calib]])$b
  b_pool_pm[i_calib] <- mean(b_pool_post[[i_calib]])
}


# 6. Pooled limiting target --------------------------------------------------

# Maximise the training posterior density at phi_true.
# This is a separate training-posterior fit, as in the original code.
phi_tilde <- phi_true
density_at_phi_tilde <- numeric(length(b_candidate))

for (i_b in seq_along(b_candidate)) {
  cat("Pooled limit: i_b =", i_b, "\n")
  stan_data_train$b <- b_candidate[i_b]

  fit <- sampling(stan_model, data = stan_data_train,
                  iter = main_iter, chains = main_chain,
                  warmup = warmup, thin = thin, refresh = 0)
  varphi <- extract(fit)$phi

  kde <- density(varphi)
  density_b <- approx(kde$x, kde$y, xout = phi_tilde)$y
  if (is.na(density_b) || density_b <= 0) density_b <- epsilon
  density_at_phi_tilde[i_b] <- density_b
}

density_smooth <- smooth.spline(b_candidate, density_at_phi_tilde, spar = 0.3)
# Keep the final choice in the original script: maximise over b_candidate.
tilde_s_1_inf <- b_candidate[which.max(density_at_phi_tilde)]
# The alternative smoothed maximiser is:
# b_grid[which.max(predict(density_smooth, b_grid)$y)]


# 7. KL estimators ------------------------------------------------------------

T_samples <- 400
J_samples <- 1000
# Same 400 hyperposterior draws as in the original code.
post_index <- 20 * (101:500)

get_phi_posterior_samples <- function(J, s, c_size) {
  stan_data_tc <- list(b = s, eta = 1, n = n + c_size, m = m,
                       Z = c(Z_train_mod, Z_calib_mod[seq_len(c_size)]),
                       Y = Y_train_mod, sigma_z = sigma_z, sigma_y = sigma_y,
                       sigma_theta = sigma_theta)

  fit <- sampling(stan_model, data = stan_data_tc,
                  iter = 2 * J, chains = 1, warmup = J,
                  thin = thin, refresh = 0)
  return(extract(fit)$phi)
}

# Earlier KL estimator on parameter posteriors (Appendix C.1 in original code).
estimate_KL <- function(stan_data, b_post, post_phi_base, epsilon = 1e-8) {
  KL_est <- matrix(0, nrow = length(b_candidate), ncol = length(b_post))

  for (t in seq_along(b_post)) {
    if (t %% 10 == 0) cat("Parameter KL: t =", t, "\n")
    stan_data$b <- b_post[t]
    fit <- sampling(stan_model, data = stan_data,
                    iter = 2000, chains = 1, warmup = 1000,
                    thin = 1, refresh = 0)
    varphi_J <- extract(fit)$phi

    kde <- density(varphi_J)
    density_b_t <- approx(kde$x, kde$y, xout = varphi_J)$y
    density_b_t[density_b_t <= 0 | is.na(density_b_t)] <- epsilon

    for (i_b in seq_along(b_candidate)) {
      kde_base <- density(post_phi_base[i_b, ])
      density_b1 <- approx(kde_base$x, kde_base$y, xout = varphi_J)$y
      density_b1[density_b1 <= 0 | is.na(density_b1)] <- epsilon

      KL_est[i_b, t] <- mean(log(density_b_t / density_b1))
    }
  }
  return(rowMeans(KL_est))
}

# New KL estimator on posterior predictive distributions.
# Returns the expected log predictive density for each candidate b.
get_z_samples <- function(phi) {
  rnorm(1, mean = phi, sd = sigma_z)
}

estimate_KL_predictive <- function(s_t_samples, c_size, post_phi_base) {
  z_samples_list <- vector("list", length(s_t_samples))

  # Simulate from the posterior predictive mixture over b.
  for (t in seq_along(s_t_samples)) {
    if (t %% 10 == 0) cat("Predictive KL: t =", t, "\n")
    current_s <- s_t_samples[t]
    phi_samples <- get_phi_posterior_samples(J_samples, s = current_s, c_size = c_size)
    z_samples_list[[t]] <- sapply(phi_samples, get_z_samples)
  }

  z_samples_all <- unlist(z_samples_list)
  w_i <- numeric(length(b_candidate))

  for (i_b in seq_along(b_candidate)) {
    cat("Predictive KL: i_b =", i_b, "\n")
    phis_for_this_b <- post_phi_base[i_b, ]
    log_pred_densities <- numeric(length(z_samples_all))

    # Same calculation as the original outer() call, in small batches
    # to avoid allocating a 1000 x 400000 matrix (about 3.2 GB).
    for (start in seq(1, length(z_samples_all), by = 1000)) {
      end <- min(start + 999, length(z_samples_all))
      index <- start:end

      log_lik_mat <- outer(phis_for_this_b, z_samples_all[index],
                          function(phi, z) dnorm(z, mean = phi, sd = sigma_z, log = TRUE))
      log_pred_densities[index] <- colLogSumExps(log_lik_mat) - log(nrow(log_lik_mat))
    }
    w_i[i_b] <- mean(log_pred_densities)
  }

  return(w_i)
}


# 8. Compute the KL plug-in estimates for each calibration size ---------------

w_prod <- w_pool <- matrix(0, length(b_candidate), length(calib_size))
b_KL_new_prod <- b_KL_new_pool <- numeric(length(calib_size))

if (run_parameter_KL) {
  KL_estimate_prod <- KL_estimate_pool <- matrix(0, length(b_candidate), length(calib_size))
  b_KL_prod <- b_KL_pool <- numeric(length(calib_size))
  # Preserve the smoothing parameters used in the original script.
  spar_prod <- c(0.2, 0.3, 0.2, 0.2)
  spar_pool <- c(0.2, 0.2, 0.3, 0.2)
}

for (i_calib in seq_along(calib_size)) {
  c_size <- calib_size[i_calib]
  cat("Calibration size:", c_size, "\n")

  # All fits for this comparison use the same training + calibration data.
  stan_data_tc <- list(b = 1, eta = 1, n = n + c_size, m = m,
                       Z = c(Z_train_mod, Z_calib_mod[seq_len(c_size)]),
                       Y = Y_train_mod, sigma_z = sigma_z, sigma_y = sigma_y,
                       sigma_theta = sigma_theta)

  post_phi_base <- matrix(0, nrow = length(b_candidate), ncol = J_samples)
  for (i_b in seq_along(b_candidate)) {
    stan_data_tc$b <- b_candidate[i_b]
    fit <- sampling(stan_model, data = stan_data_tc,
                    iter = 2 * J_samples, chains = 1,
                    warmup = J_samples, thin = thin, refresh = 0)
    post_phi_base[i_b, ] <- extract(fit)$phi
  }

  b_prod_post_T <- b_prod_post[[i_calib]][post_index]
  b_pool_post_T <- b_pool_post[[i_calib]][post_index]
  stopifnot(length(b_prod_post_T) == T_samples, length(b_pool_post_T) == T_samples,
            all(is.finite(b_prod_post_T)), all(is.finite(b_pool_post_T)))

  # Parameter KL (optional; not plotted in Figure 2).
  # Use the computed minimisers, not the manually overwritten values in the original.
  if (run_parameter_KL) {
    KL_estimate_prod[, i_calib] <- estimate_KL(stan_data_tc, b_prod_post_T, post_phi_base)
    smooth_KL <- smooth.spline(b_candidate, KL_estimate_prod[, i_calib], spar = spar_prod[i_calib])
    b_KL_prod[i_calib] <- b_grid[which.min(predict(smooth_KL, b_grid)$y)]

    KL_estimate_pool[, i_calib] <- estimate_KL(stan_data_tc, b_pool_post_T, post_phi_base)
    smooth_KL <- smooth.spline(b_candidate, KL_estimate_pool[, i_calib], spar = spar_pool[i_calib])
    b_KL_pool[i_calib] <- b_grid[which.min(predict(smooth_KL, b_grid)$y)]
  }

  # Predictive KL: maximise the expected log predictive density.
  w_prod[, i_calib] <- estimate_KL_predictive(b_prod_post_T, c_size, post_phi_base)
  w_pool[, i_calib] <- estimate_KL_predictive(b_pool_post_T, c_size, post_phi_base)

  # Use the discrete candidate maximiser, as in b_KL_new_prod1 in the original.
  b_KL_new_prod[i_calib] <- b_candidate[which.max(w_prod[, i_calib])]
  b_KL_new_pool[i_calib] <- b_candidate[which.max(w_pool[, i_calib])]
}

# Save the results needed to reproduce the plots without rerunning Stan.
save(b_grid, b_candidate, calib_size, normal_prod, normal_pool,
     b_prod_pm, b_pool_pm, b_KL_new_prod, b_KL_new_pool,
     tilde_s_inf_1, tilde_s_1_inf, w_prod, w_pool,
     b_prod_post, b_pool_post, file = "Fig2_results_high.RData")

if (run_parameter_KL) {
  save(KL_estimate_prod, KL_estimate_pool, b_KL_prod, b_KL_pool,
       file = "Fig2_parameter_KL_high.RData")
}


# 9. Figure 2 ----------------------------------------------------------------

# To regenerate the plots only:
# load("Fig2_results_high.RData")

# Product
cols_prod <- c("black", "red", "green", "deepskyblue")
k <- length(calib_size)

plot(b_grid, normal_prod[, k], type = "l", lwd = 2, xlab = "", ylab = "",
     cex.axis = 1.5, cex.lab = 1.5, col = cols_prod[k],
     ylim = c(0, max(normal_prod)))
for (i_calib in rev(seq_len(k - 1))) {
  lines(b_grid, normal_prod[, i_calib], col = cols_prod[i_calib], lwd = 2)
}
abline(v = tilde_s_inf_1, lty = 2)

for (i_calib in seq_along(calib_size)) {
  # Interpolate the density at the actual b value (avoids grid indexing errors).
  y_pm <- approx(b_grid, normal_prod[, i_calib], xout = b_prod_pm[i_calib])$y
  y_KL <- approx(b_grid, normal_prod[, i_calib], xout = b_KL_new_prod[i_calib])$y
  points(b_prod_pm[i_calib], y_pm, pch = 6, cex = 2, lwd = 2, col = cols_prod[i_calib])
  points(b_KL_new_prod[i_calib], y_KL, pch = 4, cex = 2, lwd = 2, col = cols_prod[i_calib])
}
legend("topright", calib_size, col = cols_prod, pch = 16, cex = 1.5)

# Pooled
cols_pool <- c("black", "brown2", "chartreuse2", "deepskyblue")

plot(b_grid, normal_pool[, k], type = "l", lwd = 2, xlab = "", ylab = "",
     cex.axis = 1.5, cex.lab = 1.5, col = cols_pool[k],
     ylim = c(0, max(normal_pool)))
for (i_calib in rev(seq_len(k - 1))) {
  lines(b_grid, normal_pool[, i_calib], col = cols_pool[i_calib], lwd = 2)
}
abline(v = tilde_s_1_inf, lty = 2)

for (i_calib in seq_along(calib_size)) {
  y_pm <- approx(b_grid, normal_pool[, i_calib], xout = b_pool_pm[i_calib])$y
  y_KL <- approx(b_grid, normal_pool[, i_calib], xout = b_KL_new_pool[i_calib])$y
  points(b_pool_pm[i_calib], y_pm, pch = 6, cex = 2, lwd = 2, col = cols_pool[i_calib])
  points(b_KL_new_pool[i_calib], y_KL, pch = 4, cex = 2, lwd = 2, col = cols_pool[i_calib])
}
legend("topright", calib_size, col = cols_pool, pch = 16, cex = 1.5)
