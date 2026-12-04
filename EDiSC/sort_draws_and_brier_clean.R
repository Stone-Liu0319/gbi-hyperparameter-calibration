# EDiSC sense relabelling and Brier score at a fixed learning rate.
# Inputs: the saved arrays tilde_psi_samples and tilde_phi_samples,
# and the snippets data frame and snippet.length from snippets.RData.
#
# Example after sourcing this file and loading the data and draws:
#   sorted <- sort_sense_draws(tilde_psi_samples, tilde_phi_samples)
#   top_sense_words(sorted$tilde_psi_samples, words.used)
#   # Mouse example from the original. Replace A and B with the real sense.id
#   # values and check the fitted-sense numbers against the sorted top words.
#   groups <- list(A = 3L, B = c(1L, 2L))
#   result <- compute_brier_from_relabelled_samples(sorted$tilde_psi_samples,
#                 sorted$tilde_phi_samples, snippets, snippet.length, groups)
#   result$brier_score
#
# Starting from a CmdStanR fit instead of saved arrays:
#   draws <- fit$draws(c("psi_tilde", "phi_tilde"), format = "draws_rvars")
#   tilde_psi_samples <- aperm(posterior::draws_of(draws$psi_tilde), c(1, 4, 2, 3))
#   tilde_phi_samples <- aperm(posterior::draws_of(draws$phi_tilde), c(1, 4, 2, 3))

# Arrays use the saved-draw layout: psi[draw, word, sense, time], phi[draw, sense, genre, time].
sense_permutations <- function(senses) {
  if (length(senses) == 1L) return(matrix(senses, nrow = 1))
  do.call(rbind, lapply(senses, function(k) {
    cbind(k, sense_permutations(setdiff(senses, k)))
  }))
}

sense_profiles <- function(psi, method, top_n) {
  lapply(seq_len(dim(psi)[2]), function(k) {
    word_by_time <- matrix(psi[, k, ], nrow = dim(psi)[1])
    if (method == "jsd_time") return(word_by_time)
    mean_prob <- rowMeans(word_by_time)
    if (method == "jsd_mean") return(as.matrix(mean_prob))
    head(order(mean_prob, decreasing = TRUE), top_n)
  })
}

profile_similarity <- function(a, b, method) {
  if (method == "jaccard") return(length(intersect(a, b)) / length(union(a, b)))
  # Higher similarity means smaller Jensen-Shannon divergence.
  jsd <- vapply(seq_len(ncol(a)), function(t) {
    p <- a[, t] + 1e-12
    q <- b[, t] + 1e-12
    p <- p / sum(p)
    q <- q / sum(q)
    m <- (p + q) / 2
    (sum(p * log(p / m)) + sum(q * log(q / m))) / 2
  }, numeric(1))
  -mean(jsd)
}

# By default match each draw to draw 1 using overlap of its top 50 words.
# With consensus = TRUE, rematch to the mean after a first alignment.
# For multiple starts, supply candidate indices in ref_draws. An external
# reference is a word x sense x time array in the desired sense order.
sort_sense_draws <- function(tilde_psi_samples, tilde_phi_samples = NULL,
                             method = c("jaccard", "jsd_mean", "jsd_time"),
                             top_n = 50L, ref_draws = 1L, consensus = FALSE,
                             reference = NULL) {
  method <- match.arg(method)
  shape <- dim(tilde_psi_samples)
  S <- shape[1]
  K <- shape[3]
  if (!is.null(tilde_phi_samples) && !identical(dim(tilde_phi_samples)[c(1, 2, 4)], shape[c(1, 3, 4)]))
    stop("The psi and phi draws must have matching draw, sense and time dimensions.")
  if (K > 8L) stop("This permutation search supports at most eight senses.")
  if (!is.null(reference) && !identical(dim(reference), shape[-1]))
    stop("The reference must have matching word, sense and time dimensions.")
  perms <- sense_permutations(seq_len(K))
  draw_psi <- function(s, sense_order = seq_len(K)) {
    array(tilde_psi_samples[s, , sense_order, , drop = FALSE], dim = shape[-1])
  }
  profile <- function(s) sense_profiles(draw_psi(s), method, top_n)
  # Cache short profiles only. Full time-dependent distributions are already in psi.
  profiles <- if (method != "jsd_time") lapply(seq_len(S), profile)
  align <- function(ref) {
    perm <- matrix(0L, S, K)
    score <- numeric(S)
    for (s in seq_len(S)) {
      current <- if (is.null(profiles)) profile(s) else profiles[[s]]
      similarity <- matrix(0, K, K)
      for (i in seq_len(K)) {
        for (j in seq_len(K)) similarity[i, j] <- profile_similarity(current[[i]], ref[[j]], method)
      }
      totals <- apply(perms, 1, function(p) sum(similarity[cbind(p, seq_len(K))]))
      best <- which.max(totals)
      perm[s, ] <- perms[best, ]
      score[s] <- totals[best] / K
    }
    list(perm = perm, score = score)
  }

  if (is.null(reference)) {
    if (!length(ref_draws) || any(!ref_draws %in% seq_len(S))) stop("Choose reference draws from 1 to S.")
    best_score <- -Inf
    for (r in ref_draws) {
      candidate <- align(profile(r))
      if (consensus) {
        ref_mean <- array(0, shape[-1])
        for (s in seq_len(S)) ref_mean <- ref_mean + draw_psi(s, candidate$perm[s, ])
        candidate <- align(sense_profiles(ref_mean / S, method, top_n))
      }
      if (mean(candidate$score) > best_score) {
        result <- candidate
        best_score <- mean(result$score)
        result$ref_draw <- r
      }
    }
  } else {
    result <- align(sense_profiles(reference, method, top_n))
  }

  psi <- tilde_psi_samples
  phi <- tilde_phi_samples
  for (s in seq_len(S)) {
    p <- result$perm[s, ]
    psi[s, , , ] <- draw_psi(s, p)
    if (!is.null(phi)) phi[s, , , ] <- tilde_phi_samples[s, p, , , drop = FALSE]
  }
  # perm[s, j] is the original label assigned to reference sense j.
  list(tilde_psi_samples = psi, tilde_phi_samples = phi, perm = result$perm,
       similarity = result$score, ref_draw = result$ref_draw)
}

# All eta fits must use the same word IDs, model senses and time periods.
# anchor_eta is a name in fits_by_eta. Match every fit to the same anchor.
sort_across_eta <- function(fits_by_eta, anchor_eta, top_n = 10L, ref_draws = NULL) {
  anchor <- fits_by_eta[[as.character(anchor_eta)]]
  if (is.null(anchor)) stop("anchor_eta must name a fit in fits_by_eta.")
  if (is.null(ref_draws)) {
    S <- dim(anchor$tilde_psi_samples)[1]
    set.seed(123)
    ref_draws <- sample.int(S, min(10L, S))
  }
  sorted <- sort_sense_draws(anchor$tilde_psi_samples, top_n = top_n,
                             ref_draws = ref_draws, consensus = TRUE)
  reference <- apply(sorted$tilde_psi_samples, 2:4, mean)
  lapply(fits_by_eta, function(fit) {
    sort_sense_draws(fit$tilde_psi_samples, fit$tilde_phi_samples,
                     top_n = top_n, reference = reference)
  })
}

# Inspect fitted senses before matching them to the annotated sense IDs.
top_sense_words <- function(tilde_psi_samples, words.used = NULL, top_n = 10L) {
  mean_psi <- apply(tilde_psi_samples, c(2, 3), mean)  # average over draws and time
  ranked <- lapply(seq_len(ncol(mean_psi)), function(k) {
    ids <- head(order(mean_psi[, k], decreasing = TRUE), top_n)
    if (is.null(words.used)) ids else words.used[ids]
  })
  names(ranked) <- paste0("Sense", seq_along(ranked))
  do.call(cbind, ranked)
}

# Each list entry contains the fitted senses assigned to one annotated sense.
# Name entries with the observed truth IDs. Unnamed groups use IDs 1, 2, ...
# Score the supplied rows with known truth; subset snippets first for a test-only score.
compute_brier_from_relabelled_samples <- function(tilde_psi_samples, tilde_phi_samples,
                                                  snippets, snippet_length, desired.labelling,
                                                  truth_vector = snippets$sense.id) {
  S <- dim(tilde_psi_samples)[1]
  K <- dim(tilde_psi_samples)[3]
  if (!identical(dim(tilde_phi_samples)[c(1, 2, 4)], dim(tilde_psi_samples)[c(1, 3, 4)]))
    stop("The psi and phi draws must have matching draw, sense and time dimensions.")

  groups <- desired.labelling
  fitted_senses <- unlist(groups, use.names = FALSE)
  if (!is.numeric(fitted_senses) || length(fitted_senses) != K ||
      !isTRUE(all(sort(fitted_senses, na.last = TRUE) == seq_len(K))))
    stop("Assign each fitted sense to exactly one annotated sense.")
  labels <- names(groups)
  if (is.null(labels)) labels <- as.character(seq_along(groups))
  if (anyNA(labels) || any(!nzchar(labels)) || anyDuplicated(labels))
    stop("Each group needs a distinct sense ID.")

  if (length(truth_vector) != nrow(snippets)) stop("Supply one truth label per snippet.")
  idx <- which(!is.na(truth_vector))
  truth <- match(as.character(truth_vector[idx]), labels)
  if (!length(idx) || anyNA(truth))
    stop("Check the group names against the observed truth IDs, or subset the rows to score.")

  tokens <- as.matrix(snippets[, seq_len(snippet_length), drop = FALSE])
  prob_mat <- matrix(0, length(idx), length(groups), dimnames = list(idx, labels))
  for (i in seq_along(idx)) {
    d <- idx[i]
    t <- as.integer(snippets$Time[d])
    g <- as.integer(snippets$genre[d])
    words <- tokens[d, ]
    words <- words[!is.na(words) & words != 0]

    # One row per draw, one column per fitted sense. Repeated words contribute repeatedly.
    log_weight <- log(matrix(tilde_phi_samples[, , g, t], S, K))
    for (w in words) {
      log_weight <- log_weight + log(matrix(tilde_psi_samples[, w, , t], S, K))
    }
    weight <- exp(log_weight - apply(log_weight, 1, max))
    p_model <- colMeans(weight / rowSums(weight))  # normalize each draw, then average
    for (k in seq_along(groups)) prob_mat[i, k] <- sum(p_model[groups[[k]]])
  }

  observed <- matrix(0, nrow(prob_mat), ncol(prob_mat))
  observed[cbind(seq_along(idx), truth)] <- 1
  brier_score <- mean(rowSums((prob_mat - observed)^2))  # Eq. (26)
  list(brier_score = brier_score, prob_mat = prob_mat, idx = idx, truth_vector = truth)
}
