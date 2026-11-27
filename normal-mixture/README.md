# Normal mixture experiment
- `biased_eta_b.stan`: stan code for sampling from (\eta,\beta) generalized posterior.
- `Fig_E9_split.R`: Generate Appendix Fig E9. Expected risk ratio with different training proportions.
- Requires the original `biased_b_eta.stan` model plus helper functions and configuration from the original research workspace; these are not included yet.
- The original script uses `exp(mean log predictive score difference)` for plots, not an arithmetic mean density ratio.
