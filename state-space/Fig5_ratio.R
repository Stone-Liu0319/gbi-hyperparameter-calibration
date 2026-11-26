## Fig5: expected ratio
syM_true <- 1
load("eta_est_syM1_bounded_1000test.RData")

test_block <- 100
pattern_test <- c(4, 2, test_block)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
loc_test <- places(pattern_test)
loc_test <- places(pattern_test, missing_locs=which(!loc_test$Ox)) #put in missing once have structure
N_test <- loc_test$N-pattern_test[2]
n_test <- loc_test$n-pattern_test[2]
m_test <- loc_test$m
Ox_test <- loc_test$Ox[(0.5*pattern_test[2]+1):(N_test+0.5*pattern_test[2])]; #true if x is observed
Oy_test <- loc_test$Oy[(0.5*pattern_test[2]+1):(N_test+0.5*pattern_test[2])]; #true if y is observed
nx_test <- ny_test <- n_test; mx_test <- my_test <- m_test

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


eta_est_prod_all <- cbind(eta_est_prod_positive_syM1, eta_est_prod_bounded_syM1, rep(1, num_data), rep(0, num_data))
eta_est_pool_all <- cbind(eta_est_pool_positive_syM1[,1:3], eta_est_pool_bounded_syM1[,1:3], rep(1, num_data), rep(0, num_data))

stan_data_tc <- list(b=1, eta=1, N=N, nx=n, mx=m, ny=n, my=m, theta=theta, sigma_x=sigma_x, YA=YA, YM=YM, XA=XA,
                  YA_list=XA_list, YM_list=XM_list, XA_list=XA_list, XM_list=XM_list)

# train on x+y and estimate on test data
# the 6 columns stores for prod: (mode, pm, hm, waic, bayes, cut)
# the 5 columns stores for pool: (mode, pm, hm, bayes, cut)

log_prod_test <- array(0, c(num_data, num_test, 10))
log_pool_test <- array(0, c(num_data, num_test, 8))

for (i_data in seq_len(num_data)) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  stan_data_tc$YA <- y[Oy]
  stan_data_tc$YM <- y[!Oy]
  stan_data_tc$XA <- x[Ox]
  
  # product
  for (i in 1:10) {
    stan_data_tc$eta <- eta_est_prod_all[i_data, i]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_test[i_data, i_test, i] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
    }
  }
  
  # pool
  for (i in 1:8) {
    stan_data_tc$eta <- eta_est_pool_all[i_data, i]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_pool_test[i_data, i_test, i] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}

save(log_prod_test, log_pool_test, file="log_pp_test_syM1_bounded_and_positive_calib50_test100.RData")

load("log_pp_test_syM1_bounded_and_positive_calib50_test100.RData")
log_prod_test_avg <- apply(log_prod_test, c(1,3), mean)
log_pool_test_avg <- apply(log_pool_test, c(1,3), mean)

ratio_prod_bayes_syM1 <- cbind(exp(log_prod_test_avg[,1]-log_prod_test_avg[,5]), exp(log_prod_test_avg[,2]-log_prod_test_avg[,5]), exp(log_prod_test_avg[,3]-log_prod_test_avg[,5]), exp(log_prod_test_avg[,4]-log_prod_test_avg[,5]))
ratio_prod_cut_syM1 <- cbind(exp(log_prod_test_avg[,1]-log_prod_test_avg[,6]), exp(log_prod_test_avg[,2]-log_prod_test_avg[,6]), exp(log_prod_test_avg[,3]-log_prod_test_avg[,6]), exp(log_prod_test_avg[,4]-log_prod_test_avg[,6]))

ratio_pool_bayes_syM1 <- cbind(exp(log_pool_test_avg[,1]-log_pool_test_avg[,4]), exp(log_pool_test_avg[,2]-log_pool_test_avg[,4]), exp(log_pool_test_avg[,3]-log_pool_test_avg[,4]))
ratio_pool_cut_syM1 <- cbind(exp(log_pool_test_avg[,1]-log_pool_test_avg[,5]), exp(log_pool_test_avg[,2]-log_pool_test_avg[,5]), exp(log_pool_test_avg[,3]-log_pool_test_avg[,5]))

save(ratio_prod_bayes_syM1, ratio_prod_cut_syM1, ratio_pool_bayes_syM1, ratio_pool_cut_syM1, file="ratio_syM1_positive.RData")

apply(ratio_pool_cut_syM1, 2, median)

## ---------------
syM_true <- 0.7
load("eta_est_syM0.7_bounded_1000test.RData")

XA_test_all <- YA_test_all <- array(0, c(num_test, n_test, num_data))
for (i_data in seq_len(num_data)) {
  for (i_test in seq_len(num_test)) {
    x_test <- generate_X_sy(i_data+i_test+200, N_test, theta_true, sx_true)$x
    y_test <- generate_Y_sy(i_data+i_test+200, x_test, Oy_test, syA_true, syM_true)$y
    
    XA_test_all[i_test, , i_data] <- x_test[Ox_test]
    YA_test_all[i_test, , i_data] <- y_test[Oy_test]
  }
}

eta_est_prod_all <- cbind(eta_est_prod_positive_syM0.7, eta_est_prod_bounded_syM0.7, rep(1, num_data), rep(0, num_data))
eta_est_pool_all <- cbind(eta_est_pool_positive_syM0.7[,1:3], eta_est_pool_bounded_syM0.7[,1:3], rep(1, num_data), rep(0, num_data))

# train on x+y and estimate on test data
# the 6 columns stores for prod: (mode, pm, hm, waic, bayes, cut)
# the 5 columns stores for pool: (mode, pm, hm, bayes, cut)

log_prod_test0.7 <- array(0, c(num_data, num_test, 10))
log_pool_test0.7 <- array(0, c(num_data, num_test, 8))

for (i_data in seq_len(num_data)) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  stan_data_tc$YA <- y[Oy]
  stan_data_tc$YM <- y[!Oy]
  stan_data_tc$XA <- x[Ox]
  
  # product
  for (i in 1:10) {
    stan_data_tc$eta <- eta_est_prod_all[i_data, i]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_test0.7[i_data, i_test, i] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
    }
  }
  
  # pool
  for (i in 1:8) {
    stan_data_tc$eta <- eta_est_pool_all[i_data, i]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_pool_test0.7[i_data, i_test, i] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}

save(log_prod_test0.7, log_pool_test0.7, file="log_pp_test_syM0.7_bounded_and_positive_calib50_test100.RData")

load("log_pp_test_syM0.7_bounded_and_positive_calib50_test100.RData")
log_prod_test_avg0.7 <- apply(log_prod_test0.7, c(1,3), mean)
log_pool_test_avg0.7 <- apply(log_pool_test0.7, c(1,3), mean)


# load("ratio_syM0.7.RData")
ratio_prod_bayes_syM0.7 <- cbind(exp(log_prod_test_avg0.7[,1]-log_prod_test_avg0.7[,5]), exp(log_prod_test_avg0.7[,2]-log_prod_test_avg0.7[,5]), exp(log_prod_test_avg0.7[,3]-log_prod_test_avg0.7[,5]), exp(log_prod_test_avg0.7[,4]-log_prod_test_avg0.7[,5]))
ratio_prod_cut_syM0.7 <- cbind(exp(log_prod_test_avg0.7[,1]-log_prod_test_avg0.7[,6]), exp(log_prod_test_avg0.7[,2]-log_prod_test_avg0.7[,6]), exp(log_prod_test_avg0.7[,3]-log_prod_test_avg0.7[,6]), exp(log_prod_test_avg0.7[,4]-log_prod_test_avg0.7[,6]))

ratio_pool_bayes_syM0.7 <- cbind(exp(log_pool_test_avg0.7[,1]-log_pool_test_avg0.7[,4]), exp(log_pool_test_avg0.7[,2]-log_pool_test_avg0.7[,4]), exp(log_pool_test_avg0.7[,3]-log_pool_test_avg0.7[,4]))
ratio_pool_cut_syM0.7 <- cbind(exp(log_pool_test_avg0.7[,1]-log_pool_test_avg0.7[,5]), exp(log_pool_test_avg0.7[,2]-log_pool_test_avg0.7[,5]), exp(log_pool_test_avg0.7[,3]-log_pool_test_avg0.7[,5]))

save(ratio_prod_bayes_syM0.7, ratio_prod_cut_syM0.7, ratio_pool_bayes_syM0.7, ratio_pool_cut_syM0.7, file="ratio_syM0.7_positive.RData")

apply(ratio_pool_cut_syM0.7, 2, median)


## ---------------
syM_true <- 0.5
load("eta_est_syM0.5_bounded_1000test.RData")

XA_test_all <- YA_test_all <- array(0, c(num_test, n_test, num_data))
for (i_data in seq_len(num_data)) {
  for (i_test in seq_len(num_test)) {
    x_test <- generate_X_sy(i_data+i_test+200, N_test, theta_true, sx_true)$x
    y_test <- generate_Y_sy(i_data+i_test+200, x_test, Oy_test, syA_true, syM_true)$y
    
    XA_test_all[i_test, , i_data] <- x_test[Ox_test]
    YA_test_all[i_test, , i_data] <- y_test[Oy_test]
  }
}

eta_est_prod_all <- cbind(eta_est_prod_positive_syM0.5, eta_est_prod_bounded_syM0.5, rep(1, num_data), rep(0, num_data))
eta_est_pool_all <- cbind(eta_est_pool_positive_syM0.5[,1:3], eta_est_pool_bounded_syM0.5[,1:3], rep(1, num_data), rep(0, num_data))


# train on x+y and estimate on test data
# the 6 columns stores for prod: (mode, pm, hm, waic, bayes, cut)
# the 5 columns stores for pool: (mode, pm, hm, bayes, cut)

log_prod_test0.5 <- array(0, c(num_data, num_test, 10))
log_pool_test0.5 <- array(0, c(num_data, num_test, 8))

for (i_data in 57:100) {
  print(paste("i_data is:", i_data))
  
  # generate data
  x <- generate_X_sy(i_data, N, theta_true, sx_true)$x
  y <- generate_Y_sy(i_data+1, x, Oy, syA_true, syM_true)$y
  stan_data_tc$YA <- y[Oy]
  stan_data_tc$YM <- y[!Oy]
  stan_data_tc$XA <- x[Ox]
  
  # product
  for (i in 1:10) {
    stan_data_tc$eta <- eta_est_prod_all[i_data, i]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_prod_test0.5[i_data, i_test, i] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=2, loglik_fn)
    }
  }
  
  # pool
  for (i in 1:8) {
    stan_data_tc$eta <- eta_est_pool_all[i_data, i]
    fit_eta <- sampling(stan_model, data=stan_data_tc, iter=main_iter, chains=main_chain, warmup=warmup, thin=thin, refresh=0)
    post_sy2 <- rstan::extract(fit_eta)$sigma2_y
    
    for (i_test in seq_len(num_test)) {
      log_pool_test0.5[i_data, i_test, i] <- log_pp(post_sy2, YA_test_all[i_test, , i_data], XA_test_all[i_test, , i_data], m=length(YA_test_all[i_test, , i_data]), loglik_fn)
    }
  }
}

save(log_prod_test0.5, log_pool_test0.5, file="log_pp_test_syM0.5_bounded_and_positive_calib50_test100.RData")

load("log_pp_test_syM0.5_bounded_and_positive_calib50_test100.RData")
log_prod_test_avg0.5 <- apply(log_prod_test0.5, c(1,3), mean)
log_pool_test_avg0.5 <- apply(log_pool_test0.5, c(1,3), mean)


# load("ratio_syM0.5.RData")
ratio_prod_bayes_syM0.5 <- cbind(exp(log_prod_test_avg0.5[,1]-log_prod_test_avg0.5[,5]), exp(log_prod_test_avg0.5[,2]-log_prod_test_avg0.5[,5]), exp(log_prod_test_avg0.5[,3]-log_prod_test_avg0.5[,5]), exp(log_prod_test_avg0.5[,4]-log_prod_test_avg0.5[,5]))
ratio_prod_cut_syM0.5 <- cbind(exp(log_prod_test_avg0.5[,1]-log_prod_test_avg0.5[,6]), exp(log_prod_test_avg0.5[,2]-log_prod_test_avg0.5[,6]), exp(log_prod_test_avg0.5[,3]-log_prod_test_avg0.5[,6]), exp(log_prod_test_avg0.5[,4]-log_prod_test_avg0.5[,6]))

ratio_pool_bayes_syM0.5 <- cbind(exp(log_pool_test_avg0.5[,1]-log_pool_test_avg0.5[,4]), exp(log_pool_test_avg0.5[,2]-log_pool_test_avg0.5[,4]), exp(log_pool_test_avg0.5[,3]-log_pool_test_avg0.5[,4]))
ratio_pool_cut_syM0.5 <- cbind(exp(log_pool_test_avg0.5[,1]-log_pool_test_avg0.5[,5]), exp(log_pool_test_avg0.5[,2]-log_pool_test_avg0.5[,5]), exp(log_pool_test_avg0.5[,3]-log_pool_test_avg0.5[,5]))

save(ratio_prod_bayes_syM0.5, ratio_prod_cut_syM0.5, ratio_pool_bayes_syM0.5, ratio_pool_cut_syM0.5, file="ratio_syM0.5_positive.RData")

apply(ratio_pool_cut_syM0.5, 2, median)

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"), each=100)
dev.new()
ratio_prod_bayes_box <- c(ratio_prod_bayes_syM0.5[,1], ratio_prod_bayes_syM0.5[,2], ratio_prod_bayes_syM0.5[,3], ratio_prod_bayes_syM0.5[,4],
                          ratio_prod_bayes_syM0.7[,1], ratio_prod_bayes_syM0.7[,2], ratio_prod_bayes_syM0.7[,3], ratio_prod_bayes_syM0.7[,4],
                          ratio_prod_bayes_syM1[,1], ratio_prod_bayes_syM1[,2], ratio_prod_bayes_syM1[,3], ratio_prod_bayes_syM1[,4])
eps <- 1e-300
ratio_prod_bayes_box_adj <- ifelse(is.finite(ratio_prod_bayes_box), ratio_prod_bayes_box + eps, NA)
boxplot(ratio_prod_bayes_box ~ group_all, xlab="", ylab="", xaxt="n", log="y", col=rep(c("red","green","blue"), each=4),cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)
abline(h=1, lty=2, lwd=1)
legend("topright",
       legend = c(expression(varphi[M] == 0.5),
                  expression(varphi[M] == 0.7),
                  expression(varphi[M] == 1)),
       fill = c("red", "green", "blue"), cex=1.3)

ratio_prod_cut_box <- c(ratio_prod_cut_syM0.5[,1], ratio_prod_cut_syM0.5[,2], ratio_prod_cut_syM0.5[,3], ratio_prod_cut_syM0.5[,4],
                          ratio_prod_cut_syM0.7[,1], ratio_prod_cut_syM0.7[,2], ratio_prod_cut_syM0.7[,3], ratio_prod_cut_syM0.7[,4],
                          ratio_prod_cut_syM1[,1], ratio_prod_cut_syM1[,2], ratio_prod_cut_syM1[,3], ratio_prod_cut_syM1[,4])
ratio_prod_cut_box_adj <- ifelse(is.finite(ratio_prod_cut_box), ratio_prod_cut_box + eps, NA)
boxplot(ratio_prod_cut_box ~ group_all, xlab="", ylab="", xaxt="n", log="y", col=rep(c("red","green","blue"), each=4),cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)
abline(h=1, lty=2, lwd=1)


# group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I"), each=100)
# ratio_prod_bayes_box_without_waic <- c(ratio_prod_bayes_syM0.5[,1], ratio_prod_bayes_syM0.5[,2], ratio_prod_bayes_syM0.5[,3],
#                           ratio_prod_bayes_syM0.7[,1], ratio_prod_bayes_syM0.7[,2], ratio_prod_bayes_syM0.7[,3],
#                           ratio_prod_bayes_syM1[,1], ratio_prod_bayes_syM1[,2], ratio_prod_bayes_syM1[,3])
# boxplot(ratio_prod_bayes_box_without_waic ~ group_all, xlab="", ylab="", xaxt="n", log="y", col=rep(c("red","green","blue"), each=3),cex.lab=1.5, cex.axis=1.5,cex=0.2)
# axis(1, at=1:12, labels = FALSE)
# abline(h=1, lty=2, lwd=1)
# 
# ratio_prod_cut_box_without_waic <- c(ratio_prod_cut_syM0.5[,1], ratio_prod_cut_syM0.5[,2], ratio_prod_cut_syM0.5[,3], 
#                         ratio_prod_cut_syM0.7[,1], ratio_prod_cut_syM0.7[,2], ratio_prod_cut_syM0.7[,3], 
#                         ratio_prod_cut_syM1[,1], ratio_prod_cut_syM1[,2], ratio_prod_cut_syM1[,3])
# boxplot(ratio_prod_cut_box_without_waic ~ group_all, xlab="", ylab="", xaxt="n", log="y", col=rep(c("red","green","blue"), each=3),cex.lab=1.5, cex.axis=1.5,cex=0.2)
# axis(1, at=1:12, labels = FALSE)
# abline(h=1, lty=2, lwd=1)

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I"), each=100)
ratio_pool_bayes_box <- c(ratio_pool_bayes_syM0.5[,1], ratio_pool_bayes_syM0.5[,2], ratio_pool_bayes_syM0.5[,3],
                          ratio_pool_bayes_syM0.7[,1], ratio_pool_bayes_syM0.7[,2], ratio_pool_bayes_syM0.7[,3],
                          ratio_pool_bayes_syM1[,1], ratio_pool_bayes_syM1[,2], ratio_pool_bayes_syM1[,3])
boxplot(ratio_pool_bayes_box ~ group_all, xlab="", ylab="", xaxt="n", log="y", col=rep(c("red","green","blue"), each=3),cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)
abline(h=1, lty=2, lwd=1)

ratio_pool_cut_box <- c(ratio_pool_cut_syM0.5[,1], ratio_pool_cut_syM0.5[,2], ratio_pool_cut_syM0.5[,3],
                        ratio_pool_cut_syM0.7[,1], ratio_pool_cut_syM0.7[,2], ratio_pool_cut_syM0.7[,3],
                        ratio_pool_cut_syM1[,1], ratio_pool_cut_syM1[,2], ratio_pool_cut_syM1[,3])
boxplot(ratio_pool_cut_box ~ group_all, xlab="", ylab="", xaxt="n", log="y", col=rep(c("red","green","blue"), each=3),cex.lab=1.5, cex.axis=1.5,cex=0.2)
axis(1, at=1:12, labels = FALSE)
abline(h=1, lty=2, lwd=1)


### --- ratio ---
load("log_pp_test_syM1_bounded_and_positive_calib50_test100.RData")

log_prod_test_avg <- apply(log_prod_test, c(1,3), mean)
log_pool_test_avg <- apply(log_pool_test, c(1,3), mean)

ratio_prod_positive_bayes_syM1 <- cbind(exp(log_prod_test_avg[,1]-log_prod_test_avg[,9]), exp(log_prod_test_avg[,2]-log_prod_test_avg[,9]), exp(log_prod_test_avg[,3]-log_prod_test_avg[,9]), exp(log_prod_test_avg[,4]-log_prod_test_avg[,9]))
ratio_prod_positive_cut_syM1 <- cbind(exp(log_prod_test_avg[,1]-log_prod_test_avg[,10]), exp(log_prod_test_avg[,2]-log_prod_test_avg[,10]), exp(log_prod_test_avg[,3]-log_prod_test_avg[,10]), exp(log_prod_test_avg[,4]-log_prod_test_avg[,10]))

ratio_pool_positive_bayes_syM1 <- cbind(exp(log_pool_test_avg[,1]-log_pool_test_avg[,7]), exp(log_pool_test_avg[,2]-log_pool_test_avg[,7]), exp(log_pool_test_avg[,3]-log_pool_test_avg[,7]))
ratio_pool_positive_cut_syM1 <- cbind(exp(log_pool_test_avg[,1]-log_pool_test_avg[,8]), exp(log_pool_test_avg[,2]-log_pool_test_avg[,8]), exp(log_pool_test_avg[,3]-log_pool_test_avg[,8]))


ratio_prod_bounded_bayes_syM1 <- cbind(exp(log_prod_test_avg[,5]-log_prod_test_avg[,9]), exp(log_prod_test_avg[,6]-log_prod_test_avg[,9]), exp(log_prod_test_avg[,7]-log_prod_test_avg[,9]), exp(log_prod_test_avg[,8]-log_prod_test_avg[,9]))
ratio_prod_bounded_cut_syM1 <- cbind(exp(log_prod_test_avg[,5]-log_prod_test_avg[,10]), exp(log_prod_test_avg[,6]-log_prod_test_avg[,10]), exp(log_prod_test_avg[,7]-log_prod_test_avg[,10]), exp(log_prod_test_avg[,8]-log_prod_test_avg[,10]))

ratio_pool_bounded_bayes_syM1 <- cbind(exp(log_pool_test_avg[,4]-log_pool_test_avg[,7]), exp(log_pool_test_avg[,5]-log_pool_test_avg[,7]), exp(log_pool_test_avg[,6]-log_pool_test_avg[,7]))
ratio_pool_bounded_cut_syM1 <- cbind(exp(log_pool_test_avg[,4]-log_pool_test_avg[,8]), exp(log_pool_test_avg[,5]-log_pool_test_avg[,8]), exp(log_pool_test_avg[,6]-log_pool_test_avg[,8]))

boxplot(log(ratio_prod_bounded_bayes_syM1))


load("log_pp_test_syM0.7_bounded_and_positive_calib50_test100.RData")

log_prod_test0.7_avg <- apply(log_prod_test0.7, c(1,3), mean)
log_pool_test0.7_avg <- apply(log_pool_test0.7, c(1,3), mean)

ratio_prod_positive_bayes_syM0.7 <- cbind(exp(log_prod_test0.7_avg[,1]-log_prod_test0.7_avg[,9]), exp(log_prod_test0.7_avg[,2]-log_prod_test0.7_avg[,9]), exp(log_prod_test0.7_avg[,3]-log_prod_test0.7_avg[,9]), exp(log_prod_test0.7_avg[,4]-log_prod_test0.7_avg[,9]))
ratio_prod_positive_cut_syM0.7 <- cbind(exp(log_prod_test0.7_avg[,1]-log_prod_test0.7_avg[,10]), exp(log_prod_test0.7_avg[,2]-log_prod_test0.7_avg[,10]), exp(log_prod_test0.7_avg[,3]-log_prod_test0.7_avg[,10]), exp(log_prod_test0.7_avg[,4]-log_prod_test0.7_avg[,10]))

ratio_pool_positive_bayes_syM0.7 <- cbind(exp(log_pool_test0.7_avg[,1]-log_pool_test0.7_avg[,7]), exp(log_pool_test0.7_avg[,2]-log_pool_test0.7_avg[,7]), exp(log_pool_test0.7_avg[,3]-log_pool_test0.7_avg[,7]))
ratio_pool_positive_cut_syM0.7 <- cbind(exp(log_pool_test0.7_avg[,1]-log_pool_test0.7_avg[,8]), exp(log_pool_test0.7_avg[,2]-log_pool_test0.7_avg[,8]), exp(log_pool_test0.7_avg[,3]-log_pool_test0.7_avg[,8]))

ratio_prod_bounded_bayes_syM0.7 <- cbind(exp(log_prod_test0.7_avg[,5]-log_prod_test0.7_avg[,9]), exp(log_prod_test0.7_avg[,6]-log_prod_test0.7_avg[,9]), exp(log_prod_test0.7_avg[,7]-log_prod_test0.7_avg[,9]), exp(log_prod_test0.7_avg[,8]-log_prod_test0.7_avg[,9]))
ratio_prod_bounded_cut_syM0.7 <- cbind(exp(log_prod_test0.7_avg[,5]-log_prod_test0.7_avg[,10]), exp(log_prod_test0.7_avg[,6]-log_prod_test0.7_avg[,10]), exp(log_prod_test0.7_avg[,7]-log_prod_test0.7_avg[,10]), exp(log_prod_test0.7_avg[,8]-log_prod_test0.7_avg[,10]))

ratio_pool_bounded_bayes_syM0.7 <- cbind(exp(log_pool_test0.7_avg[,4]-log_pool_test0.7_avg[,7]), exp(log_pool_test0.7_avg[,5]-log_pool_test0.7_avg[,7]), exp(log_pool_test0.7_avg[,6]-log_pool_test0.7_avg[,7]))
ratio_pool_bounded_cut_syM0.7 <- cbind(exp(log_pool_test0.7_avg[,4]-log_pool_test0.7_avg[,8]), exp(log_pool_test0.7_avg[,5]-log_pool_test0.7_avg[,8]), exp(log_pool_test0.7_avg[,6]-log_pool_test0.7_avg[,8]))


boxplot(log10(ratio_prod_positive_bayes_syM0.7))


load("log_pp_test_syM0.5_bounded_and_positive_calib50_test100.RData")

log_prod_test0.5_avg <- apply(log_prod_test0.5, c(1,3), mean)
log_pool_test0.5_avg <- apply(log_pool_test0.5, c(1,3), mean)

ratio_prod_positive_bayes_syM0.5 <- cbind(exp(log_prod_test0.5_avg[,1]-log_prod_test0.5_avg[,9]), exp(log_prod_test0.5_avg[,2]-log_prod_test0.5_avg[,9]), exp(log_prod_test0.5_avg[,3]-log_prod_test0.5_avg[,9]), exp(log_prod_test0.5_avg[,4]-log_prod_test0.5_avg[,9]))
ratio_prod_positive_cut_syM0.5 <- cbind(exp(log_prod_test0.5_avg[,1]-log_prod_test0.5_avg[,10]), exp(log_prod_test0.5_avg[,2]-log_prod_test0.5_avg[,10]), exp(log_prod_test0.5_avg[,3]-log_prod_test0.5_avg[,10]), exp(log_prod_test0.5_avg[,4]-log_prod_test0.5_avg[,10]))

ratio_pool_positive_bayes_syM0.5 <- cbind(exp(log_pool_test0.5_avg[,1]-log_pool_test0.5_avg[,7]), exp(log_pool_test0.5_avg[,2]-log_pool_test0.5_avg[,7]), exp(log_pool_test0.5_avg[,3]-log_pool_test0.5_avg[,7]))
ratio_pool_positive_cut_syM0.5 <- cbind(exp(log_pool_test0.5_avg[,1]-log_pool_test0.5_avg[,8]), exp(log_pool_test0.5_avg[,2]-log_pool_test0.5_avg[,8]), exp(log_pool_test0.5_avg[,3]-log_pool_test0.5_avg[,8]))

ratio_prod_bounded_bayes_syM0.5 <- cbind(exp(log_prod_test0.5_avg[,5]-log_prod_test0.5_avg[,9]), exp(log_prod_test0.5_avg[,6]-log_prod_test0.5_avg[,9]), exp(log_prod_test0.5_avg[,7]-log_prod_test0.5_avg[,9]), exp(log_prod_test0.5_avg[,8]-log_prod_test0.5_avg[,9]))
ratio_prod_bounded_cut_syM0.5 <- cbind(exp(log_prod_test0.5_avg[,5]-log_prod_test0.5_avg[,10]), exp(log_prod_test0.5_avg[,6]-log_prod_test0.5_avg[,10]), exp(log_prod_test0.5_avg[,7]-log_prod_test0.5_avg[,10]), exp(log_prod_test0.5_avg[,8]-log_prod_test0.5_avg[,10]))

ratio_pool_bounded_bayes_syM0.5 <- cbind(exp(log_pool_test0.5_avg[,4]-log_pool_test0.5_avg[,7]), exp(log_pool_test0.5_avg[,5]-log_pool_test0.5_avg[,7]), exp(log_pool_test0.5_avg[,6]-log_pool_test0.5_avg[,7]))
ratio_pool_bounded_cut_syM0.5 <- cbind(exp(log_pool_test0.5_avg[,4]-log_pool_test0.5_avg[,8]), exp(log_pool_test0.5_avg[,5]-log_pool_test0.5_avg[,8]), exp(log_pool_test0.5_avg[,6]-log_pool_test0.5_avg[,8]))


ratio_prod_positive_bayes_box <- c(ratio_prod_positive_bayes_syM0.5[,1], ratio_prod_positive_bayes_syM0.5[,2], ratio_prod_positive_bayes_syM0.5[,3], ratio_prod_positive_bayes_syM0.5[,4],
                                   ratio_prod_positive_bayes_syM0.7[,1], ratio_prod_positive_bayes_syM0.7[,2], ratio_prod_positive_bayes_syM0.7[,3], ratio_prod_positive_bayes_syM0.7[,4],
                                   ratio_prod_positive_bayes_syM1[,1], ratio_prod_positive_bayes_syM1[,2], ratio_prod_positive_bayes_syM1[,3], ratio_prod_positive_bayes_syM1[,4])

ratio_prod_positive_cut_box <- c(ratio_prod_positive_cut_syM0.5[,1], ratio_prod_positive_cut_syM0.5[,2], ratio_prod_positive_cut_syM0.5[,3], ratio_prod_positive_cut_syM0.5[,4],
                                 ratio_prod_positive_cut_syM0.7[,1], ratio_prod_positive_cut_syM0.7[,2], ratio_prod_positive_cut_syM0.7[,3], ratio_prod_positive_cut_syM0.7[,4],
                                 ratio_prod_positive_cut_syM1[,1], ratio_prod_positive_cut_syM1[,2], ratio_prod_positive_cut_syM1[,3], ratio_prod_positive_cut_syM1[,4])

ratio_pool_positive_bayes_box <- c(ratio_pool_positive_bayes_syM0.5[,1], ratio_pool_positive_bayes_syM0.5[,2], ratio_pool_positive_bayes_syM0.5[,3],
                                   ratio_pool_positive_bayes_syM0.7[,1], ratio_pool_positive_bayes_syM0.7[,2], ratio_pool_positive_bayes_syM0.7[,3],
                                   ratio_pool_positive_bayes_syM1[,1], ratio_pool_positive_bayes_syM1[,2], ratio_pool_positive_bayes_syM1[,3])

ratio_pool_positive_cut_box <- c(ratio_pool_positive_cut_syM0.5[,1], ratio_pool_positive_cut_syM0.5[,2], ratio_pool_positive_cut_syM0.5[,3],
                                 ratio_pool_positive_cut_syM0.7[,1], ratio_pool_positive_cut_syM0.7[,2], ratio_pool_positive_cut_syM0.7[,3],
                                 ratio_pool_positive_cut_syM1[,1], ratio_pool_positive_cut_syM1[,2], ratio_pool_positive_cut_syM1[,3])

ratio_prod_bounded_bayes_box <- c(ratio_prod_bounded_bayes_syM0.5[,1], ratio_prod_bounded_bayes_syM0.5[,2], ratio_prod_bounded_bayes_syM0.5[,3], ratio_prod_bounded_bayes_syM0.5[,4],
                                  ratio_prod_bounded_bayes_syM0.7[,1], ratio_prod_bounded_bayes_syM0.7[,2], ratio_prod_bounded_bayes_syM0.7[,3], ratio_prod_bounded_bayes_syM0.7[,4],
                                  ratio_prod_bounded_bayes_syM1[,1], ratio_prod_bounded_bayes_syM1[,2], ratio_prod_bounded_bayes_syM1[,3], ratio_prod_bounded_bayes_syM1[,4])

ratio_prod_bounded_cut_box <- c(ratio_prod_bounded_cut_syM0.5[,1], ratio_prod_bounded_cut_syM0.5[,2], ratio_prod_bounded_cut_syM0.5[,3], ratio_prod_bounded_cut_syM0.5[,4],
                                ratio_prod_bounded_cut_syM0.7[,1], ratio_prod_bounded_cut_syM0.7[,2], ratio_prod_bounded_cut_syM0.7[,3], ratio_prod_bounded_cut_syM0.7[,4],
                                ratio_prod_bounded_cut_syM1[,1], ratio_prod_bounded_cut_syM1[,2], ratio_prod_bounded_cut_syM1[,3], ratio_prod_bounded_cut_syM1[,4])

ratio_pool_bounded_bayes_box <- c(ratio_pool_bounded_bayes_syM0.5[,1], ratio_pool_bounded_bayes_syM0.5[,2], ratio_pool_bounded_bayes_syM0.5[,3], 
                                  ratio_pool_bounded_bayes_syM0.7[,1], ratio_pool_bounded_bayes_syM0.7[,2], ratio_pool_bounded_bayes_syM0.7[,3], 
                                  ratio_pool_bounded_bayes_syM1[,1], ratio_pool_bounded_bayes_syM1[,2], ratio_pool_bounded_bayes_syM1[,3])

ratio_pool_bounded_cut_box <- c(ratio_pool_bounded_cut_syM0.5[,1], ratio_pool_bounded_cut_syM0.5[,2], ratio_pool_bounded_cut_syM0.5[,3],
                                ratio_pool_bounded_cut_syM0.7[,1], ratio_pool_bounded_cut_syM0.7[,2], ratio_pool_bounded_cut_syM0.7[,3],
                                ratio_pool_bounded_cut_syM1[,1], ratio_pool_bounded_cut_syM1[,2], ratio_pool_bounded_cut_syM1[,3])

group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"), each=100)
group_all <- rep(c("A", "B", "C", "D", "E", "F", "G", "H", "I"), each=100)

boxplot(ratio_pool_bounded_bayes_box ~ group_all, xlab="", ylab="", xaxt="n", log="y", col=rep(c("red","green","blue"), each=3),cex.lab=1.5, cex.axis=1.5,cex=0.2)
boxplot(log(ratio_pool_positive_cut_box) ~ group_all, xlab="", ylab="", xaxt="n", col=rep(c("red","green","blue"), each=4),cex.lab=1.5, cex.axis=1.5,cex=0.2)

axis(1, at=1:9, labels = FALSE)
abline(h=1, lty=2, lwd=1)
legend("topright",
       legend = c(expression(varphi[M] == 0.5),
                  expression(varphi[M] == 0.7),
                  expression(varphi[M] == 1)),
       fill = c("red", "green", "blue"), cex=1.3)

save(ratio_prod_positive_bayes_box, ratio_prod_positive_cut_box, ratio_pool_positive_bayes_box, ratio_pool_positive_cut_box,
     ratio_prod_bounded_bayes_box, ratio_prod_bounded_cut_box, ratio_pool_bounded_bayes_box, ratio_pool_bounded_cut_box,
     file="ratio_50calib_100test.RData")


# --- 1. Define the Zoom Limits ---
# Since you are plotting log() values, your limits must also be in log scale.
# Adjust '0.05' and '5' below to tighten or widen the view.
lower_limit_raw <- 0.01
upper_limit_raw <- 10^7

y_min <- (lower_limit_raw)
y_max <- (upper_limit_raw)

# --- 2. Generate the Rescaled Boxplot ---
boxplot((ratio_prod_positive_bayes_box) ~ group_all, 
        xlab="", ylab="", xaxt="n", 
        # Note: I changed 'each=4' to 'each=3' to match the 9 boxes in your image
        col=rep(c("red","green","blue"), each=4), 
        cex.lab=1.5, cex.axis=1.5, cex=0.2,
        ylim=c(y_min, y_max), log="y") # <--- This rescales the axis

abline(h=1, lty=2) # Optional: adds the reference line at 10^0 (log 0)
axis(1, at=1:12, labels = FALSE)
# --- 3. Calculate the Percentage for Your Report ---
# We count how many raw values are outside the [lower_limit_raw, upper_limit_raw] range
total_n <- length(ratio_prod_positive_bayes_box)
outliers <- sum(ratio_prod_positive_bayes_box < lower_limit_raw | 
                  ratio_prod_positive_bayes_box > upper_limit_raw, na.rm=TRUE)

percent_removed <- (outliers / total_n) * 100

# Print the exact sentence for your report
cat(sprintf("We may note that only %.1f%% of risk estimates are beyond the range.", percent_removed))