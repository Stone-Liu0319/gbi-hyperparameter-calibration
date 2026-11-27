source("setup_functions.R")

# 1. Refit on training + calibration data and score independent test data.
# If the simple_log_test files already exist, skip this section.
stan_model <- rstan::stan_model("ssm_eta_b.stan")

for (syM_true in syM_values) {
  load(paste0("simple_eta_est_syM", syM_true, ".RData"))
  eta_est_prod_all <- cbind(eta_est_prod, Bayes = 1, Cut = 0)
  eta_est_pool_all <- cbind(eta_est_pool, Bayes = 1, Cut = 0)
  stopifnot(nrow(eta_est_prod_all) == num_data, nrow(eta_est_pool_all) == num_data,
            all(is.finite(eta_est_prod_all)), all(is.finite(eta_est_pool_all)))

  # Product: mode, mean, HM_MC, LOOIC, Bayes, Cut (6 columns).
  # Pooled:  mode, mean, HM_MC, Bayes, Cut (5 columns).
  log_prod_test <- array(NA_real_, c(num_data, num_test, 6),
                         dimnames = list(NULL, NULL, colnames(eta_est_prod_all)))
  log_pool_test <- array(NA_real_, c(num_data, num_test, 5),
                         dimnames = list(NULL, NULL, colnames(eta_est_pool_all)))

  for (i_data in seq_len(num_data)) {
    print(paste("Refit: syM =", syM_true, "data =", i_data))

    # Regenerate exactly the same fitting data used in eta_est_code.R.
    x <- generate_X_sy(10000 + i_data, N, theta_true, sx_true)$x
    y <- generate_Y_sy(20000 + i_data, x, Oy, syA_true, syM_true)$y

    stan_data_tc <- list(b = 1, eta = 1, N = N,
                         nx = n, mx = m, ny = n, my = m,
                         theta = theta, sigma_x = sigma_x,
                         YA = y[Oy], YM = y[!Oy], XA = x[Ox],
                         YA_list = XA_list, YM_list = XM_list,
                         XA_list = XA_list, XM_list = XM_list)

    # 30 test datasets, each with 100 blocks (200 anchors).
    # Unique seed within each scenario, separate X and Y seed ranges.
    XA_test <- YA_test <- matrix(NA_real_, num_test, n_test)
    for (i_test in seq_len(num_test)) {
      seed_id <- (i_data - 1) * num_test + i_test
      x_test <- generate_X_sy(30000 + seed_id, N_test, theta_true, sx_true)$x
      y_test <- generate_Y_sy(40000 + seed_id, x_test, Oy_test, syA_true, syM_true)$y
      XA_test[i_test,] <- x_test[Ox_test]
      YA_test[i_test,] <- y_test[Oy_test]
    }

    # Product evaluation (original separate fitting loop).
    for (i in 1:6) {
      stan_data_tc$eta <- eta_est_prod_all[i_data, i]
      fit_eta <- sampling(stan_model, data = stan_data_tc,
                          iter = main_iter, chains = main_chain,
                          warmup = warmup, thin = thin, refresh = 0,
                          seed = 200000 + (i_data-1)*6 + i)
      post_sy2 <- rstan::extract(fit_eta)$sigma2_y
      for (i_test in seq_len(num_test)) {
        log_prod_test[i_data, i_test, i] <-
          log_pp(post_sy2, YA_test[i_test,], XA_test[i_test,], 2, loglik_fn)
      }
    }

    # Pooled evaluation (same test datasets, joint log predictive density).
    for (i in 1:5) {
      stan_data_tc$eta <- eta_est_pool_all[i_data, i]
      fit_eta <- sampling(stan_model, data = stan_data_tc,
                          iter = main_iter, chains = main_chain,
                          warmup = warmup, thin = thin, refresh = 0,
                          seed = 300000 + (i_data-1)*5 + i)
      post_sy2 <- rstan::extract(fit_eta)$sigma2_y
      for (i_test in seq_len(num_test)) {
        log_pool_test[i_data, i_test, i] <-
          log_pp(post_sy2, YA_test[i_test,], XA_test[i_test,], n_test, loglik_fn)
      }
    }
  }
  save(log_prod_test, log_pool_test, file = paste0("simple_log_test_syM", syM_true, ".RData"))
}

# 2. Expected log-score differences and boxplots.
# You can run this section separately after sourcing setup_functions.R.
# Each column below contains num_data paired differences.
prod_bayes_box <- prod_cut_box <- pool_bayes_box <- pool_cut_box <- NULL

for (syM_true in syM_values) {
  load(paste0("simple_log_test_syM", syM_true, ".RData"))
  stopifnot(all(is.finite(log_prod_test)), all(is.finite(log_pool_test)))

  # Average over the 30 TEST DATASETS, not over individual observations.
  log_prod_test_avg <- apply(log_prod_test, c(1,3), mean)
  log_pool_test_avg <- apply(log_pool_test, c(1,3), mean)

  # Correct comparisons: all bounded methods vs Bayes or Cut.
  delta_prod_bayes <- log_prod_test_avg[,1:4] - log_prod_test_avg[,"Bayes"]
  delta_prod_cut   <- log_prod_test_avg[,1:4] - log_prod_test_avg[,"Cut"]
  delta_pool_bayes <- log_pool_test_avg[,1:3] - log_pool_test_avg[,"Bayes"]
  delta_pool_cut   <- log_pool_test_avg[,1:3] - log_pool_test_avg[,"Cut"]

  save(delta_prod_bayes, delta_prod_cut, delta_pool_bayes, delta_pool_cut,
       file = paste0("simple_delta_syM", syM_true, ".RData"))

  prod_bayes_box <- cbind(prod_bayes_box, delta_prod_bayes)
  prod_cut_box   <- cbind(prod_cut_box, delta_prod_cut)
  pool_bayes_box <- cbind(pool_bayes_box, delta_pool_bayes)
  pool_cut_box   <- cbind(pool_cut_box, delta_pool_cut)
}

# 3. Plot all four comparisons, with the original colours.
# FALSE: plot Delta, linear axis, reference 0.
# TRUE:  plot exp(Delta), logarithmic axis, reference 1.
plot_exp <- FALSE
boxes <- list(prod_bayes_box, prod_cut_box, pool_bayes_box, pool_cut_box)
titles <- c("Product vs Bayes", "Product vs Cut", "Pooled vs Bayes", "Pooled vs Cut")
scenario_cols <- c("0.5" = "red", "0.7" = "green", "1" = "blue")[as.character(syM_values)]

pdf(if (plot_exp) "Fig5_exp_delta.pdf" else "Fig5_delta.pdf", width = 10, height = 7)
par(mfrow = c(2,2), mar = c(5,4,3,1))
for (i in 1:4) {
  values <- boxes[[i]]
  if (plot_exp) {
    values <- exp(values)
    stopifnot(all(is.finite(values)), all(values > 0))
  }
  boxplot(values, main = titles[i],
          col = rep(scenario_cols, each = if (i <= 2) 4 else 3),
          las = 2, cex.axis = 0.8, cex = 0.3,
          log = if (plot_exp) "y" else "",
          ylab = if (plot_exp) "exp(Delta)" else "Expected log-score difference")
  abline(h = if (plot_exp) 1 else 0, lty = 2)
  if (i == 1) legend("topright", legend = syM_values, fill = scenario_cols,
                    title = "True sigma_M", cex = 0.8)
}
dev.off()
