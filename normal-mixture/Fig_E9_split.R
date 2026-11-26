# Fig.E9

J <- 30
rho <- 0.9
train_prop <- c(0.2, 0.4, 0.6, 0.8)
log_prod_pp_split <- log_pool_pp_split <- array(0, c(length(b_candidate), num_data, length(train_prop)))

stan_data_train <- list(b=1, eta=1, n=n, m=m, Z=Z, Y=Y, sigma_z=sigma_z, sigma_y=sigma_y, sigma_theta=sigma_theta)

for (i_data in seq_len(num_data)) {
  print(paste("data_num is", i_data))
  
  Z <- generate_Z(i_data, n, phi_true, sigma_z)
  Y <- generate_Y(i_data, m, rho, phi_true, theta_true, sigma_y)
  stan_data_train$Y <- Y
  
  for (i_k in 1:length(train_prop)) {
    k <- train_prop[i_k]
    stan_data_train$n <- n*k
    stan_data_train$Z <- Z[1:(n*k)]
    
    for (i_b in 1:length(b_candidate)) {
      stan_data_train$b <- b_candidate[i_b]
      fit <- sampling(stan_model, data=stan_data_train, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
      varphi <- extract(fit)$phi
      
      Z_calib <- Z[(n*k+1):n]
      log_prod_pp_split[i_b, i_data, i_k] <- log_pp(varphi, Z_calib, sigma_z, m_block=1, loglik_fn)
      log_pool_pp_split[i_b, i_data, i_k] <- log_pp(varphi, Z_calib, sigma_z, m_block=length(Z_calib), loglik_fn)
    }
  }
  
}

save(log_prod_pp_split, log_pool_pp_split, file="FigE9_log_pp_split.RData")

# --- get b estimator ---
b_opt_prod <- b_opt_pool <- b_pm_prod <- b_pm_pool <- matrix(0, nr=num_data, nc=length(train_prop))
for (i_data in seq_len(num_data)) {
  for (i_k in 1:length(train_prop)) {
    smooth_prod <- smooth.spline(b_candidate, log_prod_pp_split[, i_data, i_k], spar=0.3)
    log_px <- predict(smooth_prod, b_grid)$y
    b_opt_prod[i_data, i_k] <- b_grid[which.max(log_px)]
    b_pm_prod[i_data, i_k] <- mean(update_b(100000, 10, 0.1, smooth_prod)$b)
    
    plot(b_candidate, log_prod_pp_split[, i_data, i_k], type="l")
    lines(b_grid, log_px, col="blue")
    
    smooth_pool <- smooth.spline(b_candidate, log_pool_pp_split[, i_data, i_k], spar=0.3)
    log_px <- predict(smooth_pool, b_grid)$y
    b_opt_pool[i_data, i_k] <- b_grid[which.max(log_px)]
    b_pm_pool[i_data, i_k] <- mean(update_b(100000, 10, 0.1, smooth_pool)$b)
    
    plot(b_candidate, log_pool_pp_split[, i_data, i_k], type="l")
    lines(b_grid, log_px, col="blue")
    
  }
}


num_test <- 30
Z_test <- array(0, c(n, num_test, num_data))
for (i_data in seq_len(num_data)) {
  for (i_test in seq_len(num_test)) {
    Z_test[, i_test, i_data] <- generate_Z(i_data+i_test+200, n, phi_true, sigma_z)
  }
}

stan_data_tc <- list(b=1, eta=1, n=n, m=m, Z=Z, Y=Y, sigma_z=sigma_z, sigma_y=sigma_y, sigma_theta=sigma_theta)

log_split_test <- array(0, c(4, length(train_prop), num_test, num_data))
for (i_data in seq_len(num_data)) {
  print(paste("data_num is", i_data))
  
  Z <- generate_Z(i_data, n, phi_true, sigma_z)
  Y <- generate_Y(i_data, m, rho, phi_true, theta_true, sigma_y)
  stan_data_tc$Z <- Z
  stan_data_tc$Y <- Y
  
  # prod opt
  for (i_k in 1:length(train_prop)) {
    stan_data_tc$b <- b_opt_prod[i_data, i_k]
    fit <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    varphi <- extract(fit)$phi
    
    for (i_test in seq_len(num_test)) {
      log_split_test[1, i_k, i_test, i_data] <- log_pp(varphi, Z_test[, i_test, i_data], sigma_z, m_block=1, loglik_fn)
    }
  }
  
  # prod pm
  for (i_k in 1:length(train_prop)) {
    stan_data_tc$b <- b_pm_prod[i_data, i_k]
    fit <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    varphi <- extract(fit)$phi
    
    for (i_test in seq_len(num_test)) {
      log_split_test[2, i_k, i_test, i_data] <- log_pp(varphi, Z_test[, i_test, i_data], sigma_z, m_block=1, loglik_fn)
    }
  }
  
  # pool opt
  for (i_k in 1:length(train_prop)) {
    stan_data_tc$b <- b_opt_pool[i_data, i_k]
    fit <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    varphi <- extract(fit)$phi
    
    for (i_test in seq_len(num_test)) {
      log_split_test[3, i_k, i_test, i_data] <- log_pp(varphi, Z_test[, i_test, i_data], sigma_z, m_block=length(Z_test[, i_test, i_data]), loglik_fn)
    }
  }
  
  # pool pm
  for (i_k in 1:length(train_prop)) {
    stan_data_tc$b <- b_pm_pool[i_data, i_k]
    fit <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    varphi <- extract(fit)$phi
    
    for (i_test in seq_len(num_test)) {
      log_split_test[4, i_k, i_test, i_data] <- log_pp(varphi, Z_test[, i_test, i_data], sigma_z, m_block=length(Z_test[, i_test, i_data]), loglik_fn)
    }
  }
}

save(log_split_test, file="log_split_test.RData")
log_split_test_avg <- apply(log_split_test, c(1,2,4), mean)

log_split_bayes <- log_split_cut <- array(0, c(2, length(train_prop), num_test, num_data))
for (i_data in seq_len(num_data)) {
  print(paste("data_num is", i_data))
  
  Z <- generate_Z(i_data, n, phi_true, sigma_z)
  Y <- generate_Y(i_data, m, rho, phi_true, theta_true, sigma_y)
  stan_data_tc$Z <- Z
  stan_data_tc$Y <- Y
  
  # bayes
  for (i_k in 1:length(train_prop)) {
    stan_data_tc$b <- 1
    stan_data_tc$eta <- 1
    fit <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    varphi <- extract(fit)$phi
    
    for (i_test in seq_len(num_test)) {
      log_split_bayes[1, i_k, i_test, i_data] <- log_pp(varphi, Z_test[, i_test, i_data], sigma_z, m_block=1, loglik_fn)
      log_split_bayes[2, i_k, i_test, i_data] <- log_pp(varphi, Z_test[, i_test, i_data], sigma_z, m_block=length(Z_test[, i_test, i_data]), loglik_fn)
    }
  }
  
  # cut
  for (i_k in 1:length(train_prop)) {
    stan_data_tc$b <- 1
    stan_data_tc$eta <- 0
    fit <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    varphi <- extract(fit)$phi
    
    for (i_test in seq_len(num_test)) {
      log_split_cut[1, i_k, i_test, i_data] <- log_pp(varphi, Z_test[, i_test, i_data], sigma_z, m_block=1, loglik_fn)
      log_split_cut[2, i_k, i_test, i_data] <- log_pp(varphi, Z_test[, i_test, i_data], sigma_z, m_block=length(Z_test[, i_test, i_data]), loglik_fn)
    }
  }
}

log_split_bayes_avg <- apply(log_split_bayes, c(1,2,4), mean)
log_split_cut_avg <- apply(log_split_cut, c(1,2,4), mean)

ratio_opt_prod_bayes <- c(exp(log_split_test_avg[1,1,] - log_split_bayes_avg[1,1,]), exp(log_split_test_avg[1,2,] - log_split_bayes_avg[1,2,]),
                    exp(log_split_test_avg[1,3,] - log_split_bayes_avg[1,3,]), exp(log_split_test_avg[1,4,] - log_split_bayes_avg[1,4,]))

ratio_pm_prod_bayes <- c(exp(log_split_test_avg[2,1,] - log_split_bayes_avg[1,1,]), exp(log_split_test_avg[2,2,] - log_split_bayes_avg[1,2,]),
                    exp(log_split_test_avg[2,3,] - log_split_bayes_avg[1,3,]), exp(log_split_test_avg[2,4,] - log_split_bayes_avg[1,4,]))

ratio_opt_prod_cut <- c(exp(log_split_test_avg[1,1,] - log_split_cut_avg[1,1,]), exp(log_split_test_avg[1,2,] - log_split_cut_avg[1,2,]),
                    exp(log_split_test_avg[1,3,] - log_split_cut_avg[1,3,]), exp(log_split_test_avg[1,4,] - log_split_cut_avg[1,4,]))

ratio_pm_prod_cut <- c(exp(log_split_test_avg[2,1,] - log_split_cut_avg[1,1,]), exp(log_split_test_avg[2,2,] - log_split_cut_avg[1,2,]),
                        exp(log_split_test_avg[2,3,] - log_split_cut_avg[1,3,]), exp(log_split_test_avg[2,4,] - log_split_cut_avg[1,4,]))

group_all <- rep(c("A", "B", "C", "D"), each=100)
boxplot(ratio_pm_prod_bayes ~ group_all, xlab="", ylab="", xaxt="n" ,cex.lab=1.5, cex.axis=1.5,cex=0.2)
abline(h=1, lty=2)
axis(1, at=1:4, labels = c(0.2, 0.4, 0.6, 0.8))