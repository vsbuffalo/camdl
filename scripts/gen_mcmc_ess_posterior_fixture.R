#!/usr/bin/env Rscript
# Generate the external oracle for camdl's per-chain effective sample size,
# `sim::inference::pmmh::mcmc_ess` (gh#1361).
#
# The oracle is `posterior::ess_basic(x, split = FALSE)` on a one-column
# matrix: the R `posterior` package's effective sample size of a single chain
# on the raw scale, with no splitting and no rank normalization. That call
# reaches `posterior:::.ess`, the same routine `ess_bulk` and `ess_tail` use,
# which pairs the autocorrelations as (lag 0 + lag 1), (lag 2 + lag 3), ...,
# applies Geyer's initial monotone sequence correction, and bounds the result
# above at n * log10(n).
#
# This script writes both halves of the fixture:
#   * the draws themselves, so camdl and posterior score identical numbers;
#   * posterior's effective sample size on those draws, and whether posterior
#     reported that its upper bound applied.
#
# CI does not run it. Both TSVs are committed, so the Rust test needs no R.
# Regenerate only when deliberately re-pinning against a newer `posterior`.
#
# Run from the repository root:
#   Rscript scripts/gen_mcmc_ess_posterior_fixture.R

if (!requireNamespace("posterior", quietly = TRUE)) {
  stop("install posterior first: install.packages('posterior')")
}
suppressPackageStartupMessages(library(posterior))

pkg_version <- as.character(utils::packageVersion("posterior"))
r_version <- paste(R.version$major, R.version$minor, sep = ".")

set.seed(20261128)

# A first-order autoregressive chain x[t] = phi * x[t-1] + e[t], started from
# its stationary distribution. Its lag-k autocorrelation is phi^k and its
# effective sample size is n * (1 - phi) / (1 + phi) in the limit.
ar1 <- function(n, phi) {
  x <- numeric(n)
  x[1] <- rnorm(1, 0, 1 / sqrt(1 - phi^2))
  for (i in seq_len(n - 1) + 1) x[i] <- phi * x[i - 1] + rnorm(1)
  x
}

# A random-walk Metropolis chain on a N(0,1) target. A rejected proposal
# repeats the previous state exactly, the tie structure a PMMH chain has.
rwm <- function(n, prop_sd) {
  x <- numeric(n)
  cur <- rnorm(1)
  for (i in seq_len(n)) {
    prop <- cur + rnorm(1, 0, prop_sd)
    if (log(runif(1)) < dnorm(prop, log = TRUE) - dnorm(cur, log = TRUE)) {
      cur <- prop
    }
    x[i] <- cur
  }
  x
}

cases <- list()

# Positive autocorrelation: the ordinary case. Limit value 1000 * 0.3 / 1.7.
cases$ar1_positive <- ar1(1000, 0.7)

# Strong positive autocorrelation: the sum runs over many lags.
cases$ar1_slow <- ar1(1000, 0.95)

# Independent draws: effective sample size near the draw count.
cases$iid <- rnorm(1000)

# Mild negative autocorrelation. The effective sample size exceeds the draw
# count (limit value 1000 * 1.3 / 0.7 = 1857) and stays under the upper bound
# 1000 * log10(1000) = 3000.
cases$ar1_negative <- ar1(1000, -0.3)

# Strong negative autocorrelation. The limit value 1000 * 1.7 / 0.3 = 5667 is
# above the upper bound, so posterior reports 3000 and warns.
cases$ar1_strongly_negative <- ar1(1000, -0.7)

# Exact repeats from rejected proposals.
cases$rwm_ties <- rwm(1000, 6)

# An odd draw count. The initial monotone sequence correction changes this
# chain's value (211.5 without it, 216.6 with it).
cases$odd_draws <- ar1(501, 0.4)

# Draw counts at the edge of the pairing loop, which runs only while the lag
# is below n - 5.
cases$seven_draws <- ar1(7, 0.3)
cases$four_draws <- ar1(4, 0.3)

# Five and three draws, generated after the cases above so that their draws
# stay as committed. With five or fewer draws the pairing loop takes no step,
# the estimated autocorrelation time is 2 whatever the draws are, and the
# value is n / 2; at three draws the upper bound 3 * log10(3) = 1.43 is below
# 3 / 2 and applies. Three is the fewest draws posterior scores.
cases$five_draws <- ar1(5, 0.3)
cases$three_draws <- ar1(3, 0.3)

# posterior's value, and whether it warned that the upper bound applied.
score <- function(x) {
  capped <- FALSE
  ess <- withCallingHandlers(
    ess_basic(matrix(x, ncol = 1), split = FALSE),
    warning = function(w) {
      if (grepl("capped", conditionMessage(w))) capped <<- TRUE
      invokeRestart("muffleWarning")
    }
  )
  c(n_draws = length(x), ess = ess, capped = as.numeric(capped))
}

g17 <- function(v) ifelse(is.na(v), "NA", sprintf("%.17g", v))

chains_path <- "rust/crates/sim/tests/fixtures/mcmc_ess_chains.tsv"
ref_path <- "rust/crates/sim/tests/fixtures/mcmc_ess_posterior_ref.tsv"

header <- function(what) c(
  sprintf("# %s", what),
  sprintf("# Oracle: R package `posterior` %s under R %s,", pkg_version, r_version),
  "# `ess_basic(matrix(x, ncol = 1), split = FALSE)`.",
  "# Regenerate with: Rscript scripts/gen_mcmc_ess_posterior_fixture.R",
  "# Values are printed at %.17g so they round-trip through IEEE-754 exactly."
)

con <- file(chains_path, "w")
writeLines(c(
  header("Single chains scored by both posterior and camdl's mcmc_ess (gh#1361)."),
  "# The draw index is 0-based.",
  "case\tdraw\tvalue"
), con)
for (nm in names(cases)) {
  x <- cases[[nm]]
  writeLines(sprintf("%s\t%d\t%s", nm, seq_along(x) - 1L, g17(x)), con)
}
close(con)

con <- file(ref_path, "w")
writeLines(c(
  header("posterior's effective sample size of each chain in mcmc_ess_chains.tsv (gh#1361)."),
  "# `capped` is 1 where posterior warned that its upper bound n * log10(n) applied.",
  "case\tstatistic\tvalue"
), con)
for (nm in names(cases)) {
  s <- score(cases[[nm]])
  writeLines(sprintf("%s\t%s\t%s", nm, names(s), g17(s)), con)
  cat(sprintf("%-24s n = %5d  ess = %12.4f  capped = %d\n", nm, s[["n_draws"]],
              s[["ess"]], s[["capped"]]))
}
close(con)

cat(sprintf("wrote %d cases to %s and %s\n", length(cases), chains_path, ref_path))
