# State-space experiment

This directory contains the code for the state-space experiment in Section 5.3.1. The experiment compares product and pooled calibration of the learning rate $\eta$ across three levels of model misspecification. The first two columns of Figure 5 compare the calibrated models with Bayes ($\eta = 1$) and cut ($\eta = 0$) on independent test data.

## Files

- `ssm_eta_b.stan` defines the AR(1) state-space model and samples the unobserved states and observation variance for fixed values of $\eta$ and $b = 1/\beta$. The Figure 5 experiment uses $b = 1$.
- `setup_functions.R` defines the simulation settings, data generators, and functions for computing product and pooled log predictive scores.
- `eta_est_code.R` fits the model on the training data, constructs the product and pooled hyperposteriors for $\eta$ using calibration data, and saves the point estimates. The product comparison uses LOOIC by default. The script also includes the WAIC alternative used in the paper.
- `Fig5_ratio.R` refits the models on the combined training and calibration data and plots paired differences in expected log predictive score against Bayes and cut.
- `eta_truth_code.R` approximates the optimal $\eta$ for each simulated fitting dataset by maximising the mean log predictive score over independent test datasets. It computes separate reference values for the product and pooled criteria.

## Running the experiment

With the R packages `rstan` and `loo` installed and a working RStan toolchain, run the following from the repository root:

```sh
cd state-space
Rscript eta_est_code.R
Rscript Fig5_ratio.R
```

The scripts simulate their own data. By default, `Fig5_ratio.R` saves the predictive comparisons to `Fig5_delta.pdf`. Positive values indicate better predictive performance than the corresponding Bayes or cut reference.

To compute the optional reference estimates of $\eta$, run `Rscript eta_truth_code.R` from the same directory.
