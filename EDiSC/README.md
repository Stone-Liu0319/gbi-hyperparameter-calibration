# EDiSC

This directory contains the code for the EDiSC experiment in Section 5.4.
We fit the model over a grid of learning rates η, evaluate the product and
pooled posterior predictive scores on calibration snippets, and assess
word-sense clustering using the multiclass Brier score.

The model and data come from Zafar and Nicholls (2024),
[*Exploring Learning Rate Selection in Generalised Bayesian Inference using Posterior Predictive Checks*](https://github.com/schyanzafar/GBI).

## Files

- `EDiSC_powerlik_cmd.stan` defines the EDiSC model with the training likelihood raised to the power η.
- `EDiSC_calibration.R` splits the snippets into training and calibration sets, fits the model at each η, and saves the product and pooled log predictive scores.
- `sort_draws_and_brier_clean.R` aligns sense labels across posterior draws and computes the Brier score against the annotated snippet labels.

## Run the calibration

The default example uses the target word `chair` with two fitted senses.
Place `snippets.RData` and `embeddings.RData` from the data repository in
`EDiSC/chair/`. You will need CmdStan and the R packages `cmdstanr`,
`posterior`, and `matrixStats`.

From the repository root, run:

```sh
cd EDiSC
Rscript EDiSC_calibration.R
```

The script holds out one third of the snippets at evenly spaced positions,
keeping the first and last snippets in training. It evaluates η from 0 to 1
in steps of 0.1 and saves the scores for the full calibration set and an
evenly spaced half of that set to `chair_predictive_scores_seed100.RData`.

## Compute the Brier score

Use posterior draws from the fit at the η you want to evaluate. The example
at the top of `sort_draws_and_brier_clean.R` shows how to extract the draws,
align the fitted senses, inspect their top words, and map them to the
annotated `sense.id` values before scoring. This step requires the posterior
draws; the calibration output file contains only the predictive scores and η grid.
