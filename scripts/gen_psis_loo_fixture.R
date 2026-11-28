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
# Columns of the output (one row per case; vectors are comma-separated, in
# draw order, printed with %.17g so they round-trip through IEEE-754):
#
#   case            name of the case
#   s               number of draws S
#   n_chains        number of chains the draws are arranged in
#   chain_id        per draw, loo's 1-based chain_id
#   log_ratios      per draw, the log importance ratio
#   ess_mean        posterior::ess_mean of the reciprocal ratios
#                   exp(-(log_ratios - min(log_ratios))), arranged
#                   iterations x chains; NA where posterior returns NA
#   r_eff_direct    loo::relative_eff(exp(-log_ratios), chain_id), as loo's
#                   documentation writes it; NA where exp overflows or
#                   posterior returns NA
#   r_eff_shifted   the same on exp(-(log_ratios - min(log_ratios))), the
#                   reciprocal ratios divided by their largest value; ESS is
#                   invariant to that scaling, and the division keeps exp
#                   from overflowing
#   r_eff_used      the r_eff passed to psis(): r_eff_shifted, or 1 where it
#                   is NA, the substitution loo's prepare_psis_r_eff makes
#   tail_len        attr(psis, "tail_len")
#   pareto_k        psis$diagnostics$pareto_k (Inf where not estimable)
#   khat_threshold  loo:::ps_khat_threshold(S)
#   n_eff           psis$diagnostics$n_eff (loo's PSIS ESS)
#   log_weights     psis$log_weights: smoothed, truncated, unnormalised
#   weights         weights(psis, log = FALSE): normalised to sum to 1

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

ref_row <- function(case, log_ratios, chain_id = rep(1L, length(log_ratios))) {
  s <- length(log_ratios)
  stopifnot(length(chain_id) == s)
  finite <- all(is.finite(log_ratios))

  r_eff_direct <- suppressWarnings(
    loo::relative_eff(exp(-log_ratios), chain_id = chain_id))
  if (finite) {
    recip <- exp(-(log_ratios - min(log_ratios)))
    r_eff_shifted <- loo::relative_eff(recip, chain_id = chain_id)
    ess <- posterior::ess_mean(as_iter_by_chain(recip, chain_id))
    stopifnot(isTRUE(all.equal(ess / s, r_eff_shifted)) ||
                (is.na(ess) && is.na(r_eff_shifted)))
  } else {
    r_eff_shifted <- NA_real_
    ess <- NA_real_
  }
  r_eff_used <- if (is.na(r_eff_shifted)) 1 else r_eff_shifted

  fit <- suppressWarnings(loo::psis(log_ratios, r_eff = r_eff_used))
  data.frame(
    case = case, s = s, n_chains = length(unique(chain_id)),
    chain_id = paste(chain_id, collapse = ","),
    log_ratios = join17(log_ratios),
    ess_mean = g17(ess), r_eff_direct = g17(r_eff_direct),
    r_eff_shifted = g17(r_eff_shifted), r_eff_used = g17(r_eff_used),
    tail_len = attr(fit, "tail_len"),
    pareto_k = g17(fit$diagnostics$pareto_k),
    khat_threshold = g17(loo:::ps_khat_threshold(s)),
    n_eff = g17(fit$diagnostics$n_eff),
    log_weights = join17(as.vector(fit$log_weights)),
    weights = join17(as.vector(weights(fit, log = FALSE))),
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
ref <- do.call(rbind, cases)

con <- file(out_path, "w")
writeLines(c(
  "# Pareto-smoothed importance sampling and its relative efficiency, the",
  "# reference for score::psis.",
  sprintf("# Oracle: loo %s (psis, relative_eff, weights), posterior %s",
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
print(ref[, c("case", "s", "r_eff_direct", "r_eff_shifted", "tail_len",
              "pareto_k", "n_eff")], row.names = FALSE)
