
## Load data from the HPV.csv file
rm(list=ls())
################ data preparation ######################################################

HPV = read.csv(file = 'HPV.csv', header = T)
HPV_Poi = data.frame(Time=c(1:13),HPV[,1:2])
Time=nhpv=NULL 
for(i in 1:13){
  Time = c(Time,rep(i,HPV$Npart[i]))
  nhpv = c(nhpv,rep(1,HPV$nhpv[i]),rep(0,HPV$Npart[i]-HPV$nhpv[i]))
}
HPV_Binom = data.frame(Time=Time, nhpv=nhpv)
split.T = c(1,3,4,7,9) 
id.split.training = id.split.test = id.split.calibration = NULL

#######################################################################################################

library(rstan)
library(dplyr)

## Set up Monte Carlo parameters
out_file_rda=NULL
n_cores=1 

#setwd("~/SeqLoss/hpv")

## Create models in stan
hpv_model_whole_stan_path <- "hpv_eta_model.stan"
hpv_model_whole_stan <- stan_model(file = hpv_model_whole_stan_path, verbose = TRUE)
hpv_model_bayes_path <- "hpv_bayes.stan" # conventional posterior.
hpv_model_bayes_stan <- stan_model(file = hpv_model_bayes_path, verbose = TRUE)
hpv_model_binom_path <- "hpv_binom.stan" # cut posterior.
hpv_model_binom_stan <- stan_model(file = hpv_model_binom_path, verbose = TRUE)

###############################################
################ phi posterior  ##################
###############################################
v.gamma=seq(from=0,to=1,length.out=11)
loss.eta=rep(0,length(v.gamma))
## Set up data list for stan 
## with eta = 1 for both Poisson and binomial modules.
n_iter = 10000# main chain
n_warmup = 1000
J=100 #no of replicates
eta_est = data.frame(mean=rep(0,J),min=rep(0,J)); 
pred_est = data.frame(cut=rep(0,J),bayes=rep(0,J),mean=rep(0,J),min=rep(0,J))

for(j in 1:J){ print(j)
  
  id.split.training = id.split.test = id.split.calibration = NULL
  
  for(i in split.T){ 
    j.all = sample(which(i==HPV_Binom$Time),floor(HPV$Npart[i]*0.5))
    j.sub = sample(j.all,floor(HPV$Npart[i]*0.25))
    id.split.training = c(id.split.training,setdiff(which(i==HPV_Binom$Time),j.all))
    id.split.test = c(id.split.test,j.sub)
    id.split.calibration = c(id.split.calibration,setdiff(j.all,j.sub))
  }
  HPV_Binom_Test0 = HPV_Binom[id.split.test,];
  HPV_Binom_Calibration0 = HPV_Binom[id.split.calibration,]; 
  HPV_Binom_Training0 = HPV_Binom[id.split.training,]; 
  
  HPV_Binom_Training=data.frame(Time=c(1:13),HPV[,3:4])
  HPV_Binom_Training[split.T,] = as.data.frame(HPV_Binom_Training0 %>% group_by(Time) %>% summarize(nhpv = sum(nhpv), Npart = n()))
  HPV_Binom_Calibration = as.data.frame(HPV_Binom_Calibration0 %>% group_by(Time) %>% summarize(nhpv = sum(nhpv), Npart = n()))
  HPV_Binom_Test = as.data.frame(HPV_Binom_Test0 %>% group_by(Time) %>% summarize(nhpv = sum(nhpv), Npart = n()))
  
  
  for(k in 2:10){
    ################ SMI posterior ####################
      HPV_bayes_data_stan <- list( n_obs=nrow(HPV_Binom_Training),
                                   nhpv = HPV_Binom_Training$nhpv,
                                   Npart = HPV_Binom_Training$Npart,
                                   ncases = HPV_Poi$ncases,
                                   Npop = HPV_Poi$Npop,
                                   eta_pois= v.gamma[k],
                                   pr_theta = c(0,1e3))
      
      hpv_bayes_fit = sampling( hpv_model_whole_stan,
                                data = HPV_bayes_data_stan,
                                iter = n_iter+n_warmup,
                                warmup = n_warmup,
                                chains = 1,
                                cores = n_cores,
                                show_messages = FALSE )
      
      ## Extract the posteriors of full Bayes estimates
      hpv_bayes_param = rstan::extract(hpv_bayes_fit)
      phiMat = hpv_bayes_param$phi
      ################################################
      w=rep(0,length(split.T))
      for(i in 1:length(split.T)){w[i]=mean(dbinom(HPV_Binom_Calibration$nhpv[i], HPV_Binom_Calibration$Npart[i], phiMat[,split.T[i]])) }
      loss.eta[k]=sum(log(w))
  }
  
  ################ cut posterior ####################
  HPV_cut_data_stan <- list( n_obs=nrow(HPV_Binom_Training),
                             nhpv = HPV_Binom_Training$nhpv,
                             Npart = HPV_Binom_Training$Npart)
  
  hpv_cut_fit = sampling( hpv_model_binom_stan,
                          data = HPV_cut_data_stan,
                          iter = n_iter+n_warmup,
                          warmup = n_warmup,
                          chains = 1,
                          cores = n_cores,
                          show_messages = FALSE )
  
  hpv_cut_param = rstan::extract(hpv_cut_fit)
  phiMat = hpv_cut_param$phi
  for(i in 1:length(split.T)){w[i]=mean(dbinom(HPV_Binom_Calibration$nhpv[i], HPV_Binom_Calibration$Npart[i], phiMat[,split.T[i]])) }
  loss.eta[1]=sum(log(w))
  
  ################ conventional posterior ####################
  
  HPV_conventional_data_stan <- list( n_obs=nrow(HPV_Binom_Training),
                                      nhpv = HPV_Binom_Training$nhpv,
                                      Npart = HPV_Binom_Training$Npart,
                                      ncases = HPV_Poi$ncases,
                                      Npop = HPV_Poi$Npop,
                                      pr_theta = c(0,1e3))
  
  hpv_bayes_fit = sampling( hpv_model_bayes_stan,
                            data = HPV_conventional_data_stan,
                            iter = n_iter+n_warmup,
                            warmup = n_warmup,
                            chains = 1,
                            cores = n_cores,
                            show_messages = FALSE )
  
  hpv_bayes_param = rstan::extract(hpv_bayes_fit)
  phiMat = hpv_bayes_param$phi
  for(i in 1:length(split.T)){w[i]=mean(dbinom(HPV_Binom_Calibration$nhpv[i], HPV_Binom_Calibration$Npart[i], phiMat[,split.T[i]])) }
  loss.eta[11]=sum(log(w))
  
  eta_est$mean[j] = sum(v.gamma*exp(loss.eta)/sum(exp(loss.eta)))
  eta_est$min[j] = v.gamma[which.max(loss.eta)]
  
  ############################validation with test data #################################
  
  HPV_TraingCalibration = HPV_Binom_Training
  HPV_TraingCalibration[split.T,-1] = HPV_Binom_Training[split.T,-1]+HPV_Binom_Calibration[,-1]
  
  ## conventional posterior prediction
  HPV_conventional_data_stan <- list( n_obs=nrow(HPV_TraingCalibration),
                                      nhpv = HPV_TraingCalibration$nhpv,
                                      Npart = HPV_TraingCalibration$Npart,
                                      ncases = HPV_Poi$ncases,
                                      Npop = HPV_Poi$Npop,
                                      pr_theta = c(0,1e3))
  
  hpv_bayes_fit = sampling( hpv_model_bayes_stan,
                            data = HPV_conventional_data_stan,
                            iter = n_iter+n_warmup,
                            warmup = n_warmup,
                            chains = 1,
                            cores = n_cores,
                            show_messages = FALSE )
  hpv_bayes_param = rstan::extract(hpv_bayes_fit)
  phiMat = hpv_bayes_param$phi
  w=rep(0,length(split.T))
  for(i in 1:length(split.T)){w[i]=mean(dbinom(HPV_Binom_Test$nhpv[i], HPV_Binom_Test$Npart[i], phiMat[,split.T[i]]))}
  pred_est$bayes[j] = sum(log(w))
  
  ## SMI posterior prediction - mean
  HPV_bayes_data_stan <- list( n_obs=nrow(HPV_TraingCalibration),
                               nhpv = HPV_TraingCalibration$nhpv,
                               Npart = HPV_TraingCalibration$Npart,
                               ncases = HPV_Poi$ncases,
                               Npop = HPV_Poi$Npop,
                               eta_pois= round(eta_est$mean[j],digits=2),
                               pr_theta = c(0,1e3))
  
  ## Obtain estimates of full Bayes model via stan
  hpv_bayes_fit = sampling( hpv_model_whole_stan,
                            data = HPV_bayes_data_stan,
                            iter = n_iter+n_warmup,
                            warmup = n_warmup,
                            chains = 1,
                            cores = n_cores,
                            show_messages = FALSE )
  
  ## Extract the posteriors of full Bayes estimates
  hpv_bayes_param = rstan::extract(hpv_bayes_fit)
  phiMat = hpv_bayes_param$phi
  
  w=rep(0,length(split.T))
  for(i in 1:length(split.T)){ w[i]=mean(dbinom(HPV_Binom_Test$nhpv[i], HPV_Binom_Test$Npart[i], phiMat[,split.T[i]])) }
  pred_est$mean[j] = sum(log(w))
  
  
  ## cut posterior prediction
  HPV_cut_data_stan <- list( n_obs=nrow(HPV_TraingCalibration),
                             nhpv = HPV_TraingCalibration$nhpv,
                             Npart = HPV_TraingCalibration$Npart)
  
  hpv_cut_fit = sampling( hpv_model_binom_stan,
                          data = HPV_cut_data_stan,
                          iter = n_iter+n_warmup,
                          warmup = n_warmup,
                          chains = 1,
                          cores = n_cores,
                          show_messages = FALSE )
  hpv_cut_param = rstan::extract(hpv_cut_fit)
  phiMat = hpv_cut_param$phi
  w=rep(0,length(split.T))
  for(i in 1:length(split.T)){ w[i]= mean(dbinom(HPV_Binom_Test$nhpv[i], HPV_Binom_Test$Npart[i], phiMat[,split.T[i]])) }
  pred_est$cut[j] = sum(log(w))
  
  if(which.max(loss.eta)==1){pred_est$min[j]= pred_est$cut[j]}
  if(which.max(loss.eta)==11){pred_est$min[j]= pred_est$bayes[j]}
  if(which.max(loss.eta)>1 & which.max(loss.eta)<11){ 
    HPV_bayes_data_stan$eta_pois=round(eta_est$min[j],digits=2) 
    hpv_bayes_fit = sampling( hpv_model_whole_stan,
                              data = HPV_bayes_data_stan,
                              iter = n_iter+n_warmup,
                              warmup = n_warmup,
                              chains = 1,
                              cores = n_cores,
                              show_messages = FALSE )
    
    ## Extract the posteriors of full Bayes estimates
    hpv_bayes_param = rstan::extract(hpv_bayes_fit)
    phiMat = hpv_bayes_param$phi
    
    w=rep(0,length(split.T))
    for(i in 1:length(split.T)){ w[i]=mean(dbinom(HPV_Binom_Test$nhpv[i], HPV_Binom_Test$Npart[i], phiMat[,split.T[i]])) }
    pred_est$min[j] = sum(log(w))
  }
}

save(list = ls(all.names = TRUE),file='hpv_rep.RData')

#boxplot(cbind((pred_est$mean-pred_est$cut),mean(pred_est$mean-pred_est$bayes))); abline(h=0)
