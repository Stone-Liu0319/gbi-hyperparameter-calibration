
// saved as plummer_hpv.stan

data {
  int<lower=0> n_obs; // number of observations
  array[n_obs] int<lower=0> nhpv;
  array[n_obs] int<lower=0> Npart;
  array[n_obs] int<lower=0> ncases;
  array[n_obs] real<lower=0> Npop;
  array[2] real pr_theta;
  real<lower=0,upper=1> eta_pois;
}

parameters {
  real theta1;
  real theta2;
  array[n_obs] real<lower=0,upper=1> phi;
}

transformed parameters {
  array[n_obs] real<lower=0> mu;
  for (i in 1:n_obs) {
    mu[i] = (Npop[i]/1000)* exp( theta1 + phi[i] * theta2);
  }
}

model {
  // The likelihood
  for (i in 1:n_obs) {
    target += binomial_lpmf( nhpv[i] | Npart[i], phi[i]) + eta_pois * poisson_lpmf( ncases[i] | mu[i] );
  }
  target += normal_lpdf(theta1|pr_theta[1],pr_theta[2]) + normal_lpdf(theta2|pr_theta[1],pr_theta[2]);
}
