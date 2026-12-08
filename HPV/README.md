This example calibrates the learning rate $\eta$ for HPV prevalence in 13 populations. The binomial likelihood for HPV counts has weight 1. The Poisson log likelihood for cervical cancer counts has weight $\eta$. See Appendix F.6 of the accompanying paper. [Paper](https://arxiv.org/abs/2506.12532)

| File | Purpose |
| --- | --- |
| [`HPV.csv`](HPV.csv) | HPV-positive counts and sample sizes, plus cancer case counts and population exposure. |
| [`smi_eta.R`](smi_eta.R) | Splits the data, calibrates $\eta$, and compares held-out predictions. |
| [`hpv_eta_model.stan`](hpv_eta_model.stan) | Fits the model with a weighted cancer likelihood. |
| [`hpv_binom.stan`](hpv_binom.stan) | Fits the cut baseline ($\eta=0$). |
| [`hpv_bayes.stan`](hpv_bayes.stan) | Fits the full Bayes baseline ($\eta=1$). |
| [`hpv_poisson.stan`](hpv_poisson.stan) | Fits the cancer model conditional on supplied prevalence values. |

## Run

Requires R, a C++ compiler, `rstan` (2.26 or later), `dplyr`, and `BH`. Run from the repository root.

```sh
cd HPV
Rscript smi_eta.R
```

Across 100 random splits, the script fits on training counts, selects $\eta$ using calibration counts, and refits on the combined data before scoring the held-out test counts. Scores sum the log marginal predictive probabilities across populations.

The script saves `hpv_rep.RData`. `eta_est` contains the posterior-mean and best-grid learning rates. `pred_est` contains the test log scores. For Figure F.19-style comparisons, use `pred_est$mean - pred_est$cut` and `pred_est$mean - pred_est$bayes`. Zero denotes a tie.
