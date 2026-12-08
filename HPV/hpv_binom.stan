// saved as plummer_hpv.stan

data {
  int<lower=0> n_obs; // number of observations
  array[n_obs] int<lower=0> nhpv;
  array[n_obs] int<lower=0> Npart;
}

parameters {
  vector<lower=0, upper=1>[n_obs] phi;
}

model {
  // The likelihood
  for (i in 1:n_obs) {
    target += binomial_lpmf( nhpv[i] | Npart[i], phi[i]);
  }
}

