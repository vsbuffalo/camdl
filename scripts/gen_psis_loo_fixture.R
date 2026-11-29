#!/usr/bin/env Rscript
# Generate the external oracle for camdl's port of Pareto-smoothed importance
# sampling (PSIS) and of the relative efficiency it uses: `loo::psis()`,
# `loo::relative_eff()` and `posterior::ess_mean()`, the reference
# implementations maintained by the authors of Vehtari, Simpson, Gelman, Yao
# and Gabry (2024), "Pareto smoothed importance sampling", JMLR 25(72).
#
# This script writes both halves of the fixture: the log importance ratios
# (generated here with fixed seeds, so camdl and loo see identical numbers)
# and loo's answers on them. It is not run by CI; the TSV is committed so the
# Rust test needs no R. Regenerate only when deliberately re-pinning against
# newer loo and posterior releases, and record the versions it prints.
#
# Run from anywhere inside the repository, with loo and posterior installed
# in a library R can find (for example a private one named by R_LIBS_USER):
#
#   R_LIBS_USER=<library> Rscript scripts/gen_psis_loo_fixture.R
#
# The relative efficiency is camdl's: that of the ratios exp(log_ratios),
# where loo's documentation of psis() asks for that of the reciprocal ratios
# (rust/crates/score/src/psis.rs, `relative_eff`, gives the reason). Where it
# is NA, camdl takes the tail length ceiling(0.2 n) for n smoothed draws,
# where loo's psis() would substitute r_eff = 1. So the smoothing is computed
# by loo's per-observation function `do_psis_i` with camdl's tail length, and
# checked to be identical to loo::psis() wherever r_eff is not NA and more
# than one draw is smoothed.
#
# Columns of the output (one row per case; vectors are comma-separated, in
# draw order, printed with %.17g so they round-trip through IEEE-754):
#
# A ratio of zero (log ratio -Inf) is held out of the smoothing at weight 0,
# and loo's smoothing runs on the n_smoothed = S+ draws of positive ratio:
# the reference is loo::psis(log_ratios[log_ratios > -Inf], r_eff = r_eff).
# Rows with smoothed_over = "all" instead record loo::psis() on every draw,
# zeros included; at 161 to 169 zeros of the S = 200 vector it gives draws of
# ratio zero positive weight, which is why camdl partitions them out.
#
# Columns of the output (one row per case; vectors are comma-separated, in
# draw order, printed with %.17g so they round-trip through IEEE-754):
#
#   case               name of the case
#   smoothed_over      "positive" (camdl's reference) or "all" (loo::psis()
#                      on every draw, recorded to show what camdl does not do)
#   s                  number of draws S
#   n_zero_ratio       number of draws whose log ratio is -Inf
#   n_smoothed         number of draws smoothed: S+ = S - n_zero_ratio for
#                      "positive", S for "all"
#   n_chains           number of chains the draws are arranged in
#   chain_id           per draw, loo's 1-based chain_id
#   log_ratios         per draw, the log importance ratio
#   ess_mean           posterior::ess_mean of the ratios over the largest,
#                      exp(log_ratios - max(log_ratios)), over all S draws
#                      arranged iterations x chains, a ratio of zero entering
#                      as 0; NA where posterior returns NA
#   ess_path           which path of posterior's .ess gave ess_mean (ess_path()
#                      below): estimate; too_few_iterations or
#                      not_finite_or_constant (NA); short_split_chains,
#                      negative_lag_one_pair or capped (a value fixed by the
#                      draw count, not by the values)
#   r_eff              ess_mean / S, checked to equal loo::relative_eff of the
#                      same values; NA unless ess_path is estimate
#   tail_len           loo:::n_pareto(r_eff, n_smoothed) = ceiling(min(0.2 n,
#                      3 sqrt(n / r_eff))), or ceiling(0.2 n) where r_eff is NA
#   pareto_k           k-hat of do_psis_i on the smoothed draws with that tail
#                      length (Inf where not estimable)
#   khat_threshold     loo:::ps_khat_threshold(n_smoothed)
#   kish_ess           1 / sum(weights^2)
#   psis_ess           kish_ess * r_eff, as loo's psis_n_eff computes it; NA
#                      where r_eff is NA
#   zero_ratio_weight  the total weight of the draws whose ratio is zero
#   log_weights        per draw, the smoothed, truncated, unnormalised log
#                      weight; -Inf for a draw held out
#   weights            per draw, the log weights of the smoothed draws
#                      normalised as loo's weights() does it,
#                      exp(log_weights - colLogSumExps(log_weights)); 0 for a
#                      draw held out

for (pkg in c("loo", "posterior")) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop("install ", pkg, " first: install.packages('", pkg, "')")
  }
}

loo_version <- as.character(utils::packageVersion("loo"))
posterior_version <- as.character(utils::packageVersion("posterior"))
matrixstats_version <- as.character(utils::packageVersion("matrixStats"))
r_version <- paste(R.version$major, R.version$minor, sep = ".")

repo_root <- tryCatch(
  system2("git", c("rev-parse", "--show-toplevel"), stdout = TRUE),
  error = function(e) stop("run inside the camdl git repository")
)
out_path <- file.path(repo_root, "rust", "crates", "score", "tests",
                      "fixtures", "psis_loo_ref.tsv")
dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)

g17 <- function(x) vapply(x, function(v) sprintf("%.17g", v), character(1))
join17 <- function(x) paste(g17(x), collapse = ",")

# The draws of one chain, in iteration order, become one column.
as_iter_by_chain <- function(x, chain_id) {
  n_chain <- length(unique(chain_id))
  sapply(seq_len(n_chain), function(c) x[chain_id == c])
}

# posterior:::.ess (R/convergence.R, lines 744-807 of posterior 1.8.1) with
# the path it took recorded; its value is checked identical to posterior's.
# Paths, in order of precedence:
#   too_few_iterations      line 748, niterations < 3: NA
#   not_finite_or_constant  line 748, should_return_NA: NA
#   short_split_chains      line 766, t < NROW(acov) - 5 false at t = 0
#                           (3 to 5 iterations): tau = 2
#   negative_lag_one_pair   line 767, rho_hat_even + rho_hat_odd > 0 false
#                           (or NaN) at t = 0: tau = 2
#   capped                  line 798, tau_hat < 1 / log10(ess): tau set to it
#   estimate                otherwise
ess_path <- function(x) {
  x <- as.matrix(x)
  nchains <- NCOL(x)
  niterations <- NROW(x)
  if (niterations < 3L) return(list(ess = NA_real_, path = "too_few_iterations"))
  if (posterior:::should_return_NA(x)) return(list(ess = NA_real_, path = "not_finite_or_constant"))
  acov <- apply(x, 2, posterior:::autocovariance)
  acov_means <- matrixStats::rowMeans2(acov)
  mean_var <- acov_means[1] * niterations / (niterations - 1)
  var_plus <- mean_var * (niterations - 1) / niterations
  if (nchains > 1) var_plus <- var_plus + var(matrixStats::colMeans2(x))
  rho_hat_t <- rep.int(0, niterations)
  t <- 0
  rho_hat_even <- 1
  rho_hat_t[t + 1] <- rho_hat_even
  rho_hat_odd <- 1 - (mean_var - acov_means[t + 2]) / var_plus
  rho_hat_t[t + 2] <- rho_hat_odd
  short <- !(t < NROW(acov) - 5)
  lag_one <- !short && !(!is.nan(rho_hat_even + rho_hat_odd) &&
                           (rho_hat_even + rho_hat_odd > 0))
  while (t < NROW(acov) - 5 && !is.nan(rho_hat_even + rho_hat_odd) &&
         (rho_hat_even + rho_hat_odd > 0)) {
    t <- t + 2
    rho_hat_even <- 1 - (mean_var - acov_means[t + 1]) / var_plus
    rho_hat_odd <- 1 - (mean_var - acov_means[t + 2]) / var_plus
    if ((rho_hat_even + rho_hat_odd) >= 0) {
      rho_hat_t[t + 1] <- rho_hat_even
      rho_hat_t[t + 2] <- rho_hat_odd
    }
  }
  max_t <- t
  if (rho_hat_even > 0) rho_hat_t[max_t + 1] <- rho_hat_even
  t <- 0
  while (t <= max_t - 4) {
    t <- t + 2
    if (rho_hat_t[t + 1] + rho_hat_t[t + 2] > rho_hat_t[t - 1] + rho_hat_t[t]) {
      rho_hat_t[t + 1] <- (rho_hat_t[t - 1] + rho_hat_t[t]) / 2
      rho_hat_t[t + 2] <- rho_hat_t[t + 1]
    }
  }
  ess <- nchains * niterations
  tau_hat <- -1 + 2 * sum(rho_hat_t[1:max_t]) + rho_hat_t[max_t + 1]
  capped <- tau_hat < 1 / log10(ess)
  if (capped) tau_hat <- 1 / log10(ess)
  path <- if (short) "short_split_chains" else if (lag_one) "negative_lag_one_pair" else
    if (capped) "capped" else "estimate"
  list(ess = ess / tau_hat, path = path)
}

# loo's smoothing of one vector with a given tail length (`do_psis_i`, the
# function psis() calls for each observation), with the weights normalised
# as loo's weights() normalises them.
psis_letter <- function(log_ratios, tail_len) {
  fit <- suppressWarnings(loo:::do_psis_i(log_ratios, tail_len))
  lw <- fit$log_weights
  list(log_weights = lw, pareto_k = fit$pareto_k,
       weights = exp(lw - matrixStats::colLogSumExps(matrix(lw))))
}

# One row of the fixture. `smoothed_over = "positive"` is camdl's reference:
# the draws of ratio zero are held out at weight 0 and loo's smoothing runs on
# the others. `smoothed_over = "all"` is loo::psis() on every draw, zeros
# included, as loo's psis() is written; it is kept only to record what the
# partition prevents, and is not what camdl computes.
ref_row <- function(case, log_ratios, chain_id = rep(1L, length(log_ratios)),
                    smoothed_over = "positive") {
  s <- length(log_ratios)
  stopifnot(length(chain_id) == s, smoothed_over %in% c("positive", "all"))

  # Over every draw: a ratio of zero enters the ESS as the value 0.
  ratios <- exp(log_ratios - max(log_ratios))
  ess <- posterior::ess_mean(as_iter_by_chain(ratios, chain_id))
  r_eff <- ess / s
  r_eff_loo <- loo::relative_eff(ratios, chain_id = chain_id)
  stopifnot(isTRUE(all.equal(r_eff, r_eff_loo)) ||
              (is.na(r_eff) && is.na(r_eff_loo)))
  # camdl reports r_eff only where posterior's ESS is an estimate, not NA
  # and not one of the values .ess fixes by the draw count alone.
  path <- ess_path(posterior:::.split_chains(as_iter_by_chain(ratios, chain_id)))
  stopifnot(identical(path$ess, ess))
  if (path$path != "estimate") r_eff <- NA_real_

  smoothed <- if (smoothed_over == "positive") log_ratios > -Inf else rep(TRUE, s)
  lr <- log_ratios[smoothed]
  n_smoothed <- length(lr)
  tail_len <- if (is.na(r_eff)) ceiling(0.2 * n_smoothed) else loo:::n_pareto(r_eff, n_smoothed)

  fit <- psis_letter(lr, tail_len)
  # loo::psis() refuses a single draw (its vector method makes no matrix of
  # one element); do_psis_i takes it.
  if (!is.na(r_eff) && n_smoothed > 1) {
    via_psis <- suppressWarnings(loo::psis(lr, r_eff = r_eff))
    stopifnot(attr(via_psis, "tail_len") == tail_len,
              identical(as.vector(via_psis$log_weights), fit$log_weights),
              identical(via_psis$diagnostics$pareto_k, fit$pareto_k))
  }
  log_weights <- rep(-Inf, s)
  log_weights[smoothed] <- fit$log_weights
  weights <- rep(0, s)
  weights[smoothed] <- fit$weights
  kish <- 1 / sum(weights^2)
  data.frame(
    case = case, smoothed_over = smoothed_over, s = s,
    n_zero_ratio = sum(log_ratios == -Inf), n_smoothed = n_smoothed,
    n_chains = length(unique(chain_id)),
    chain_id = paste(chain_id, collapse = ","),
    log_ratios = join17(log_ratios),
    ess_mean = g17(ess), ess_path = path$path, r_eff = g17(r_eff), tail_len = tail_len,
    pareto_k = g17(fit$pareto_k),
    khat_threshold = g17(loo:::ps_khat_threshold(n_smoothed)),
    kish_ess = g17(kish), psis_ess = g17(kish * r_eff),
    zero_ratio_weight = g17(sum(weights[log_ratios == -Inf])),
    log_weights = join17(log_weights),
    weights = join17(weights),
    stringsAsFactors = FALSE
  )
}

# AR(1) series of length n, started at its stationary distribution.
ar1 <- function(n, phi, sd = 1) {
  x <- numeric(n)
  x[1] <- rnorm(1, 0, sd / sqrt(1 - phi^2))
  for (i in seq_len(n - 1) + 1) x[i] <- phi * x[i - 1] + rnorm(1, 0, sd)
  x
}

# n_chain chains of n_iter draws each, chain after chain.
chains_ar1 <- function(n_chain, n_iter, phi, sd = 1) {
  unlist(lapply(seq_len(n_chain), function(c) ar1(n_iter, phi, sd)))
}

set.seed(20261128)
cases <- list(
  # Ordinary ratios at each draw count the proposal names.
  ref_row("ordinary_s5", rnorm(5)),
  ref_row("ordinary_s10", rnorm(10)),
  ref_row("ordinary_s100", rnorm(100)),
  ref_row("ordinary_s1000", rnorm(1000)),
  # A tail of exactly five, where gpdfit's first quartile is the minimum.
  ref_row("ordinary_s25", rnorm(25)),
  ref_row("ordinary_s200_sd2", rnorm(200, sd = 2)),
  # Every ratio equal.
  ref_row("constant_s100", rep(-3.25, 100)),
  ref_row("constant_s1000", rep(12.5, 1000)),
  # A constant tail under a varying body.
  ref_row("constant_tail_s100", c(rnorm(70), rep(4, 30))),
  # One ratio far above the rest.
  ref_row("dominant_s100", c(rnorm(99), 50)),
  ref_row("dominant_s1000", c(rnorm(999), 30)),
  # Ratios of -Inf among finite ones.
  ref_row("neg_inf_s100", c(rnorm(95), rep(-Inf, 5))),
  ref_row("neg_inf_s1000", sample(c(rnorm(900, sd = 3), rep(-Inf, 100)))),
  # Very large spreads, and log-likelihood-sized ratios whose reciprocal
  # overflows exp().
  ref_row("spread_sd50_s200", rnorm(200, sd = 50)),
  ref_row("spread_sd300_s1000", rnorm(1000, sd = 300)),
  ref_row("loglik_sized_s200", -800 + rnorm(200, sd = 40)),
  # Pareto-tailed ratios: log of a Pareto(alpha) ratio is Exponential(alpha),
  # so the tail shape is k = 1/alpha.
  ref_row("pareto_k0.3_s1000", rexp(1000, rate = 1 / 0.3)),
  ref_row("pareto_k0.8_s1000", rexp(1000, rate = 1 / 0.8)),
  ref_row("pareto_k1.5_s200", rexp(200, rate = 1 / 1.5)),
  # Ratios arranged by chain, autocorrelated within each chain.
  ref_row("ar1_phi0.9_4x250", chains_ar1(4, 250, 0.9),
          rep(1:4, each = 250)),
  ref_row("ar1_phi0.5_4x50", chains_ar1(4, 50, 0.5),
          rep(1:4, each = 50)),
  ref_row("ar1_phi0.95_2x500_sd3", chains_ar1(2, 500, 0.95, sd = 3),
          rep(1:2, each = 500)),
  ref_row("ar1_phi-0.6_1x200", chains_ar1(1, 200, -0.6)),
  ref_row("ar1_phi0.7_2x5", chains_ar1(2, 5, 0.7), rep(1:2, each = 5)),
  ref_row("ar1_phi0.8_3x7_odd", chains_ar1(3, 7, 0.8), rep(1:3, each = 7)),
  # The same kind of draws, with the chains interleaved draw by draw.
  ref_row("ar1_phi0.9_interleaved_4x50", chains_ar1(4, 50, 0.9),
          rep(1:4, times = 50))
)

# Ratios of zero. Each ratio is the likelihood of new rows under a draw theta
# of an AR(1) chain, exp(-20 - 3 (theta - 0.7)^2), and the n0 draws of lowest
# likelihood are set to zero, as a particle filter whose particles all miss a
# row sets a draw's likelihood estimate to zero.
likelihood_chains <- function(n_chain, n_iter, rho = 0.8, scale = 3) {
  theta <- unlist(lapply(seq_len(n_chain), function(c) {
    x <- numeric(n_iter)
    x[1] <- rnorm(1)
    for (t in 2:n_iter) x[t] <- rho * x[t - 1] + sqrt(1 - rho^2) * rnorm(1)
    x
  }))
  -20 - scale * (theta - 0.7)^2
}
with_zeros <- function(log_ratios, n0) {
  log_ratios[order(log_ratios)[seq_len(n0)]] <- -Inf
  log_ratios
}

set.seed(20261128)
lr200 <- likelihood_chains(4, 50)
lr20 <- likelihood_chains(4, 5)
lr40 <- likelihood_chains(4, 10)
id200 <- rep(1:4, each = 50)
id20 <- rep(1:4, each = 5)
id40 <- rep(1:4, each = 10)

# S = 200 with M = 40: loo::psis() on all draws gives zeros weight between
# 161 and 169 zeros, where the 40-draw tail reaches into them and is fitted.
zero_cases <- lapply(c(0, 10, 100, 150, 160, 161, 165, 169, 170, 190), function(n0)
  ref_row(sprintf("zeros_s200_n0_%d", n0), with_zeros(lr200, n0), id200))
# S = 20: chains of five draws, too short for an ESS, so r_eff is NA.
zero_cases <- c(zero_cases, lapply(c(2, 10, 18), function(n0)
  ref_row(sprintf("zeros_s20_n0_%d", n0), with_zeros(lr20, n0), id20)))
# S = 40 with 1 to 30 draws of positive ratio: across ten draws, the first
# tail of five (21 to 25 draws, never fitted) and the first fitted tail (26).
zero_cases <- c(zero_cases, lapply(39:10, function(n0)
  ref_row(sprintf("zeros_s40_n0_%d", n0), with_zeros(lr40, n0), id40)))
# loo::psis() on all draws at the edges of the window and inside it.
leak_cases <- lapply(c(160, 161, 165, 169, 170), function(n0)
  ref_row(sprintf("zeros_s200_n0_%d_loo_all", n0), with_zeros(lr200, n0), id200,
          smoothed_over = "all"))

# The paths of .ess that give a value fixed by the draw count. Alternating
# ratios make the first lag-one pair estimate -1 or below. White-noise ratios
# in split chains of 6 to 11 iterations sometimes have an autocorrelation
# time below 1 / log10(N), which .ess caps: the first such draw under the
# seed is kept for each length.
set.seed(20261129)
path_of <- function(log_ratios, chain_id) {
  r <- exp(log_ratios - max(log_ratios))
  ess_path(posterior:::.split_chains(as_iter_by_chain(r, chain_id)))$path
}
alternating <- rep(c(0, -1), length.out = 96) + seq(0, 0.01, length.out = 96)
stopifnot(path_of(alternating, rep(1:4, each = 24)) == "negative_lag_one_pair")
path_cases <- list(ref_row("alternating_4x24", alternating, rep(1:4, each = 24)))
for (split_len in 6:11) {
  id <- rep(1:4, each = 2 * split_len)
  for (try in 1:10000) {
    lr <- 0.1 * rnorm(length(id))
    if (path_of(lr, id) == "capped") break
  }
  stopifnot(path_of(lr, id) == "capped")
  path_cases <- c(path_cases, list(ref_row(sprintf("capped_white_4x%d", 2 * split_len), lr, id)))
}

ref <- do.call(rbind, c(cases, zero_cases, leak_cases, path_cases))

con <- file(out_path, "w")
writeLines(c(
  "# Pareto-smoothed importance sampling and its relative efficiency, the",
  "# reference for score::psis.",
  sprintf("# Oracle: loo %s (psis, do_psis_i, relative_eff), posterior %s",
          loo_version, posterior_version),
  sprintf("# (gpdfit, ess_mean), matrixStats %s, under R %s.",
          matrixstats_version, r_version),
  sprintf("# Generated %s by: R_LIBS_USER=<library> Rscript scripts/gen_psis_loo_fixture.R",
          format(Sys.Date())),
  "# The script documents every column. Values are printed at %.17g so they",
  "# round-trip through IEEE-754 exactly; NA is printed as NA.",
  paste(names(ref), collapse = "\t")
), con)
write.table(ref, con, sep = "\t", quote = FALSE, row.names = FALSE,
            col.names = FALSE)
close(con)

cat(sprintf("wrote %d rows to %s\n", nrow(ref), out_path))
cat(sprintf("loo %s, posterior %s, matrixStats %s, R %s\n",
            loo_version, posterior_version, matrixstats_version, r_version))
print(ref[, c("case", "s", "n_smoothed", "r_eff", "tail_len", "pareto_k",
              "kish_ess", "psis_ess", "zero_ratio_weight")], row.names = FALSE)

# The leak, for the record: loo::psis() on all 200 draws, with loo's default
# r_eff = 1 and with camdl's r_eff, against the number of zeros.
cat("\nloo::psis() on all draws of zeros_s200: weight given to ratios of zero\n")
cat(" n0  tail_len  pareto_k(r_eff=1)  n_zero_weighted  zero_weight  | r_eff  tail_len  zero_weight\n")
for (n0 in 150:190) {
  lr <- with_zeros(lr200, n0)
  zero <- lr == -Inf
  fit1 <- suppressWarnings(loo::psis(lr))
  w1 <- weights(fit1, log = FALSE)[, 1]
  r_eff <- loo::relative_eff(exp(lr - max(lr)), chain_id = id200)
  fit2 <- suppressWarnings(loo::psis(lr, r_eff = r_eff))
  w2 <- weights(fit2, log = FALSE)[, 1]
  cat(sprintf("%3d  %8d  %17.6g  %15d  %11.4g  | %5.3f  %8d  %11.4g\n", n0,
              attr(fit1, "tail_len"), fit1$diagnostics$pareto_k, sum(w1[zero] > 0),
              sum(w1[zero]), r_eff, attr(fit2, "tail_len"), sum(w2[zero])))
}
