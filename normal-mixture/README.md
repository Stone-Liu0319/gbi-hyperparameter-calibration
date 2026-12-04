# Normal mixture experiment

This directory contains the Stan model and R scripts for the left column of Figure 2 and the top row of Appendix Figure F.9. The experiment compares product and pooled calibration of the robustness parameter $b = 1/\beta$, with the learning rate fixed at $\eta = 1$.

## Files

- `biased_b_eta.stan` defines the two-module normal model and samples the parameters $\phi$ and $\theta$ for fixed values of $b$ and $\eta$.
- `Fig2_code.R` plots the product and pooled posterior densities of $b$ for different calibration sample sizes (Figure 2, left column).
- `Fig_F9_split.R` varies the proportion of data used for training and compares calibrated predictions with the Bayes and cut models. It reports differences in expected log predictive density across four training proportions (Appendix Figure F.9, top row).

