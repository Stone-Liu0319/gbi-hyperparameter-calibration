# Normal mixture experiment

- `Fig_E9_split.R`: original script provided for the training/calibration split experiment (Appendix Figure E9).
- Requires the original `biased_b_eta.stan` model plus helper functions and configuration from the original research workspace; these are not included yet.
- The original script uses `exp(mean log predictive score difference)` for plots, not an arithmetic mean density ratio.
