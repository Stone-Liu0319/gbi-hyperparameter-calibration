source("setup_functions.R")
stan_model <- rstan::stan_model("ssm_eta_b.stan")

# 1. Fit on training data and evaluate calibration log predictives.
#    Bounded eta only: eta ~ Uniform(0,1).
for (syM_true in syM_values) {
  log_prod_pp <- log_pool_pp <- log_prod_looic <-
    matrix(NA_real_, nrow = num_data, ncol = length(eta_candidate))

  for (i_data in seq_len(num_data)) {
    print(paste("Calibration: syM =", syM_true, "data =", i_data))

    # Separate seeds for X and Y; reuse the SAME fitting data in Fig5_ratio.R.
    x <- generate_X_sy(10000 + i_data, N, theta_true, sx_true)$x
    y <- generate_Y_sy(20000 + i_data, x, Oy, syA_true, syM_true)$y
    XA <- x[Ox]
    YA <- y[Oy]
    YM <- y[!Oy]

    # Training data (10 blocks)
    XA_t <- XA[t_index]
    YA_t <- YA[t_index]
    YM_t <- YM[t_index_hidden]
    XA_list_t <- XA_list[t_index]
    XM_list_t <- XM_list[t_index_hidden]

    # Calibration anchors (50 blocks)
    XA_c <- XA[c_index]
    YA_c <- YA[c_index]

    stan_data <- list(b = 1, eta = 1, N = 6 * t_block,
                      nx = length(XA_t), mx = length(YM_t),
                      ny = length(YA_t), my = length(YM_t),
                      theta = theta, sigma_x = sigma_x,
                      YA = YA_t, YM = YM_t, XA = XA_t,
                      YA_list = XA_list_t, YM_list = XM_list_t,
                      XA_list = XA_list_t, XM_list = XM_list_t)

    for (i_eta in seq_along(eta_candidate)) {
      stan_data$eta <- eta_candidate[i_eta]
      fit_eta <- sampling(stan_model, data = stan_data,
                          iter = main_iter, chains = main_chain,
                          warmup = warmup, thin = thin, refresh = 0,
                          seed = 100000 + (i_data-1)*length(eta_candidate) + i_eta)
      post_sy2 <- rstan::extract(fit_eta)$sigma2_y

      log_prod_pp[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, 2, loglik_fn)
      log_pool_pp[i_data, i_eta] <- log_pp(post_sy2, YA_c, XA_c, length(YA_c), loglik_fn)

      # LOOIC benchmark, using the 10 training blocks (not calibration data).
      log_llk_prod_mat <- matrix(NA_real_, nrow = length(post_sy2), ncol = t_block)
      for (j in seq_len(t_block)) {
        idx <- ((j-1)*m_block+1):(j*m_block)
        log_llk_prod_mat[,j] <- loglik_fn(post_sy2, YA_t[idx], XA_t[idx])
      }
      log_prod_looic[i_data, i_eta] <- loo::loo(log_llk_prod_mat)$estimates["looic", "Estimate"]
      # To use WAIC instead, change the above to:
      # log_prod_looic[i_data, i_eta] <- loo::waic(log_llk_prod_mat)$estimates["waic", "Estimate"]
    }
  }
  save(log_prod_pp, log_pool_pp, log_prod_looic, eta_candidate,
       file = paste0("simple_calibration_syM", syM_true, ".RData"))
}

# 2. Smooth calibration log scores and obtain eta estimates.
#    Same spline and finite MH summaries as the original code.
for (syM_true in syM_values) {
  load(paste0("simple_calibration_syM", syM_true, ".RData"))
  stopifnot(all(is.finite(log_prod_pp)), all(is.finite(log_pool_pp)),
            all(is.finite(log_prod_looic)))

  eta_est_prod <- matrix(NA_real_, num_data, 4,
                         dimnames = list(NULL, c("Mode", "Mean", "HM_MC", "LOOIC")))
  eta_est_pool <- matrix(NA_real_, num_data, 3,
                         dimnames = list(NULL, c("Mode", "Mean", "HM_MC")))

  for (i_data in seq_len(num_data)) {
    set.seed(50000 + i_data)
    smooth_prod <- smooth.spline(eta_candidate, log_prod_pp[i_data,], spar = 0.3)
    log_px <- predict(smooth_prod, eta_grid)$y
    eta_est_prod[i_data, "Mode"] <- eta_grid[which.max(log_px)]
    eta_post_prod <- update_eta_uniform(10000, 1, 0.1, smooth_prod)$eta
    eta_est_prod[i_data, "Mean"] <- mean(eta_post_prod)
    eta_est_prod[i_data, "HM_MC"] <- 1 / mean(1 / eta_post_prod)

    smooth_pool <- smooth.spline(eta_candidate, log_pool_pp[i_data,], spar = 0.3)
    log_px <- predict(smooth_pool, eta_grid)$y
    eta_est_pool[i_data, "Mode"] <- eta_grid[which.max(log_px)]
    eta_post_pool <- update_eta_uniform(10000, 1, 0.1, smooth_pool)$eta
    eta_est_pool[i_data, "Mean"] <- mean(eta_post_pool)
    eta_est_pool[i_data, "HM_MC"] <- 1 / mean(1 / eta_post_pool)

    smooth_curve <- smooth.spline(eta_candidate, log_prod_looic[i_data,], spar = 0.3)
    eta_est_prod[i_data, "LOOIC"] <- eta_grid[which.min(predict(smooth_curve, eta_grid)$y)]
  }
  # HM_MC is the original finite-MH statistic. For a density positive at zero,
  # E[1/eta] is infinite; do not interpret HM_MC as a stable nonzero limit.
  save(eta_est_prod, eta_est_pool,
       file = paste0("simple_eta_est_syM", syM_true, ".RData"))
}
