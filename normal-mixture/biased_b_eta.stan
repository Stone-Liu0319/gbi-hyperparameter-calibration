data {
  real<lower=0> b;
  real<lower=0> eta;
  int<lower=0> n;
  int<lower=0> m;
  real Z[n];
  real Y[m];
  real<lower=0> sigma_z;
  real<lower=0> sigma_y;
  real<lower=0> sigma_theta;
}

parameters {
  real phi;
  real theta;
}

transformed parameters{
  real y_loss;
  y_loss = 0;
  
  if ((b != 0) && (b != 1)) {
    for(i in 1:m){
    y_loss = y_loss - (exp(-0.5*(Y[i]-theta-phi)^2/(sigma_y^2))/((2*pi())^0.5*sigma_y))^(1/b-1)/(1/b-1) 
    + (1/b)^(-1.5)*(2*pi())^(-0.5/b+0.5)*sigma_y^(-1/b+1);
    }
  }
  
  if (b == 0) {
    y_loss = 0;
  }
}

model {
  target += normal_lpdf(theta | 0, sigma_theta);
  target += normal_lpdf(Z | phi, sigma_z);
  if (b != 1){
    target += -eta*y_loss;
  }
  if (b == 1) {
    target += eta*normal_lpdf(Y | phi+theta, sigma_y);
  }
}

