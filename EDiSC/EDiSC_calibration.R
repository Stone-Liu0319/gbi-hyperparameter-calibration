# Run from EDiSC/, with EDiSC_powerlik_cmd.stan here and the two RData files in chair/.
library(cmdstanr)
library(matrixStats)

target_word <- "chair"
num.senses <- 2
eta_candidate <- seq(0, 1, by = 0.1)
seed <- 100

load(file.path(target_word, "snippets.RData"))
load(file.path(target_word, "embeddings.RData"))

# 1. Hold out one third of the snippets at evenly spaced interior positions.
evenly_spaced <- function(index, n) {
  if (n == 1) return(index[ceiling(length(index) / 2)])
  index[round(seq(1, length(index), length.out = n))]
}

n <- nrow(snippets)
cal_idx <- evenly_spaced(2:(n - 1), n %/% 3)
train_idx <- setdiff(seq_len(n), cal_idx)
half_cols <- evenly_spaced(seq_along(cal_idx), length(cal_idx) %/% 2)

word_matrix <- as.matrix(snippets[, seq_len(snippet.length), drop = FALSE])
words <- lapply(seq_len(n), function(d) {
  ids <- word_matrix[d, ]
  ids[!is.na(ids) & ids != 0L]
})

# Stan takes a zero-padded matrix and the number of observed words in each row.
train_words <- matrix(0L, nrow = length(train_idx), ncol = snippet.length)
for (i in seq_along(train_idx)) {
  ids <- words[[train_idx[i]]]
  train_words[i, seq_along(ids)] <- ids
}

median_dist_sq <- median(dist(rho)^2)
stan_data <- list(
  V = num.words, K = num.senses, G = num.genres, T = num.periods,
  D = length(train_idx), L = snippet.length, M = embedding.dim,
  snippets = train_words, lengths = lengths(words)[train_idx],
  times = snippets$Time[train_idx], genres = snippets$genre[train_idx], rho = rho,
  alpha_phi = 0.9, alpha_theta = 0.9, kappa_phi = 0.25, kappa_sigma = 0.25,
  kappa_theta = 0.5 / median_dist_sq, kappa_chi = 2.5 / median_dist_sq
)
model <- cmdstan_model("EDiSC_powerlik_cmd.stan")

# 2. Fit the training model at eta and score each held-out snippet at each draw.
snippet_log_probs <- function(eta) {
  stan_data$lambda <- eta
  fit <- model$sample(
    data = stan_data, seed = seed, chains = 4, parallel_chains = 2,
    iter_warmup = 500, iter_sampling = 4000, adapt_delta = 0.6, max_treedepth = 10
  )
  draws <- fit$draws(c("phi_tilde", "psi_tilde"), format = "draws_rvars")
  phi <- posterior::draws_of(draws$phi_tilde)  # draw, genre, time, sense
  psi <- posterior::draws_of(draws$psi_tilde)  # draw, sense, time, word

  n_draws <- dim(phi)[1]
  log_p <- matrix(0, n_draws, length(cal_idx))
  for (j in seq_along(cal_idx)) {
    d <- cal_idx[j]
    g <- snippets$genre[d]
    t <- snippets$Time[d]
    ids <- words[[d]]
    log_by_sense <- matrix(0, n_draws, num.senses)
    for (k in seq_len(num.senses)) {
      log_by_sense[, k] <- log(phi[, g, t, k]) +
        rowSums(log(psi[, k, t, ids, drop = FALSE]))
    }
    log_p[, j] <- rowLogSumExps(log_by_sense)  # sum over the snippet's latent sense
  }
  log_p
}

# 3. Use the same draws for the full calibration set and its evenly spaced half.
predictive_scores <- function(log_p) {
  log_n <- log(nrow(log_p))
  c(product = sum(colLogSumExps(log_p) - log_n),  # average draws for each snippet
    pool = logSumExp(rowSums(log_p)) - log_n)     # average draws for the joint likelihood
}

log_pp_prod <- log_pp_pool <- numeric(length(eta_candidate))
log_pp_prod_newcal_half <- log_pp_pool_newcal_half <- numeric(length(eta_candidate))
for (i in seq_along(eta_candidate)) {
  log_p <- snippet_log_probs(eta_candidate[i])
  full <- predictive_scores(log_p)
  half <- predictive_scores(log_p[, half_cols, drop = FALSE])
  log_pp_prod[i] <- full["product"]
  log_pp_pool[i] <- full["pool"]
  log_pp_prod_newcal_half[i] <- half["product"]
  log_pp_pool_newcal_half[i] <- half["pool"]
}

save(eta_candidate, log_pp_prod, log_pp_pool, log_pp_prod_newcal_half,
     log_pp_pool_newcal_half,
     file = sprintf("%s_predictive_scores_seed%d.RData", target_word, seed))
