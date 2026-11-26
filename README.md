# Bayesian estimation of inference hyperparameters in generalised Bayesian inference

Research code associated with the paper **Bayesian estimation of inference hyperparameters in generalised Bayesian inference**.

This repository currently contains the **original R scripts provided for the experiments**. Files have been organised into folders without changing their statistical calculations. This is an initial code release, **not yet a complete reproducibility package**.

## Code organisation

| Directory | Description |
| --- | --- |
| `state-space/` | State-space simulation, learning-rate calibration and predictive comparison (Figure 5) |
| `normal-mixture/` | Normal-mixture training/calibration split and predictive comparison (Appendix Figure E9) |
| `edisc/` | Placeholder for EDiSC experiments (code not yet added) |

## Requirements

- R and a working RStan installation.
- The original code also uses packages including `loo` and `vioplot` in some experiments.
- Corresponding Stan model files and any additional experiment-specific helper functions.

## What is still needed

The scripts in this initial repository reflect the original research workspace and are **not all standalone**:

- `state-space/ssm_eta_b.stan` has not yet been supplied.
- `normal-mixture/biased_b_eta.stan` and original helper definitions (for example, `generate_Y`, `update_b`, `log_pp` and `loglik_fn`) have not yet been supplied as a complete source file.
- The EDiSC scripts and any required data-access instructions have not yet been supplied.
- The original scripts contain exploratory/duplicated sections; please identify the precise sections used for each published figure before marking results as reproducible.

## Predictive performance convention

For the predictive comparison, the scripts first average **log** predictive scores over test datasets and then, in some plots, exponentiate the difference:

\[
\widehat{\Delta}=\frac1T\sum_{t=1}^T \left[\log q_{\hat s}(Z^{(t)})-\log q_{s_0}(Z^{(t)})\right],\qquad
G=\exp(\widehat{\Delta}).
\]

Thus the exponentiated quantity is a **geometric mean predictive-density ratio**, not the arithmetic expectation of a density ratio. If plotting \(\widehat{\Delta}\) directly, the neutral reference is 0; if plotting \(G\), the neutral reference is 1.

## Data and outputs

Large Monte Carlo outputs, temporary posterior draws and local `.RData`/`.rds` files are intentionally excluded from version control using `.gitignore`. Small, shareable synthetic datasets or reproducibility summaries can be added separately when ready.

## Citation and licence

Please cite the accompanying paper when using this research code. A formal citation file and software licence can be added after finalising the bibliographic details and confirming coauthor/institutional permissions.