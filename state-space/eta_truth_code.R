# Approximate population-optimal eta by averaging TEST log predictive scores.
# This is an optional companion to setup_functions.R, in the same plain R style.
source("setup_functions.R")
stan_model <- rstan::stan_model("ssm_eta_b.stan")

# "training": eta*(x), using the first 10 blocks for posterior fitting.
# "full":     eta*(x,y), using all 60 blocks for posterior fitting.
oracle_fit <- "training"
truth_test_block <- 1000
truth_num_test <- 30

Ox_truth <- rep(c(TRUE, rep(FALSE, 4), TRUE), truth_test_block)
Oy_truth <- Ox_truth
N_truth <- length(Ox_truth)
n_truth <- sum(Ox_truth)

for (syM_true in syM_values) {

  log_prod_truth <- log_pool_truth <-
    array(NA_real_, c(length(eta_candidate), truth_num_test, num_data))

  for (i_data in seq_len(num_data)) {
    print(paste("Truth:", oracle_fit, "syM =", syM_true, "data =", i_data))

    # Same training-calibration datasets as in the simplified Figure 5 code.
    x <- generate_X_sy(10000 + i_data, N, theta_true, sx_true)$x
    y <- generate_Y_sy(20000 + i_data, x, Oy, syA_true, syM_true)$y

    if (oracle_fit == "training") {
      XA_used <- x[Ox][t_index]
      YA_used <- y[Oy][t_index]
      YM_used <- y[!Oy][t_index_hidden]
      XA_list_used <- XA_list[t_index]
      XM_list_used <- XM_list[t_index_hidden]
    } else if (oracle_fit == "full") {
      XA_used <- x[Ox]
      YA_used <- y[Oy]
      YM_used <- y[!Oy]
      XA_list_used <- XA_list
      XM_list_used <- XM_list
    } else {
      stop("oracle_fit must be 'training' or 'full'")
    }

    stan_data <- list(b = 1, eta = 1,
                      N = length(XA_used) + length(XM_list_used),
                      nx = length(XA_used), mx = length(XM_list_used),
                      ny = length(YA_used), my = length(YM_used),
                      theta = theta, sigma_x = sigma_x,
                      YA = YA_used, YM = YM_used, XA = XA_used,
                      YA_list = XA_list_used, YM_list = XM_list_used,
                      XA_list = XA_list_used, XM_list = XM_list_used)

    # The SAME test datasets are evaluated at every candidate eta.
    XA_test <- YA_test <- matrix(NA_real_, truth_num_test, n_truth)
    for (i_test in seq_len(truth_num_test)) {
      seed_id <- (i_data - 1)*truth_num_test + i_test
      x_test <- generate_X_sy(500000 + seed_id, N_truth, theta_true, sx_true)$x
      y_test <- generate_Y_sy(600000 + seed_id, x_test,
                              Oy_truth, syA_true, syM_true)$y
      XA_test[i_test, ] <- x_test[Ox_truth]
      YA_test[i_test, ] <- y_test[Oy_truth]
    }

    for (i_eta in seq_along(eta_candidate)) {
      stan_data$eta <- eta_candidate[i_eta]
      fit_eta <- sampling(stan_model, data = stan_data,
                          iter = main_iter, chains = main_chain,
                          warmup = warmup, thin = thin, refresh = 0,
                          seed = 700000 + (i_data - 1)*length(eta_candidate) + i_eta)
      post_sy2 <- rstan::extract(fit_eta)$sigma2_y

      for (i_test in seq_len(truth_num_test)) {
        log_prod_truth[i_eta, i_test, i_data] <-
          log_pp(post_sy2, YA_test[i_test, ], XA_test[i_test, ], 2, loglik_fn)
        log_pool_truth[i_eta, i_test, i_data] <-
          log_pp(post_sy2, YA_test[i_test, ], XA_test[i_test, ], n_truth, loglik_fn)
      }
    }
  }

  # Expected log predictive scores for each fixed fitting dataset.
  prod_avg <- apply(log_prod_truth, c(1,3), mean)
  pool_avg <- apply(log_pool_truth, c(1,3), mean)

  eta_truth_prod <- eta_truth_pool <- numeric(num_data)
  for (i_data in seq_len(num_data)) {
    smooth_prod <- smooth.spline(eta_candidate, prod_avg[, i_data], spar = 0.3)
    smooth_pool <- smooth.spline(eta_candidate, pool_avg[, i_data], spar = 0.3)
    eta_truth_prod[i_data] <- eta_grid[which.max(predict(smooth_prod, eta_grid)$y)]
    eta_truth_pool[i_data] <- eta_grid[which.max(predict(smooth_pool, eta_grid)$y)]
  }

  save(eta_truth_prod, eta_truth_pool, prod_avg, pool_avg,
       file = paste0("simple_eta_truth_", oracle_fit, "_syM", syM_true, ".RData"))
}
