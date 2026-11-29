"""The reweighting measurement: estimators E0 to E4 against the oracle.

The question, and the estimators, are those of "The reweighting
measurement" in docs/dev/proposals/2026-11-28-prediction-requests.md. Each
replicate draws S = 200 values of beta from the exact training posterior
p(beta | y_{1:6}) on the oracle's grid, so no MCMC error enters. At origin w
(predicting week w after weeks 1..w-1, w = 7..12) an estimator gives a
predictive distribution P^_w over the 21 counts. E0 to E3z are mixtures

    P^_w(y) = sum_m v_m p(y_w = y | y_{1:w-1}, beta_m)

of the draws' exact predictives (gen/oracle.py), and differ only in the draw
weights v:

- E0: equal weights, 1/S.
- E1: the exact importance ratios p(y_{7:w-1} | y_{1:6}, beta_m), from the
  oracle's log-likelihood increments, normalised without smoothing
  (camdl's `score::psis::normalised_weights`).
- E2: the same ratios Pareto-smoothed by camdl's port of loo's psis()
  (`score::importance::ImportanceWeights`).
- E3z: the weights of camdl's one-step prediction (E4 below): each draw's
  ratio estimated by its own filter at N particles, zero from a week the
  filter gives zero likelihood, Pareto-smoothed. E3 is E3z where no draw's
  ratio is zero at any origin.

E4 and E4_0 are camdl's one-step predictions themselves, from the harness
in rust/crates/cli/src/fit/predict/reweighting_harness.rs, which hands the
draws to the components `camdl predict` calls: E4 under
--parameter-update reweight, with E3z's weights and each draw's predictive
from its filter's particles; E4_0 under fixed, equal weights and the
particles' predictive. P^_w(y) is the density of camdl's mixture of the
particles' observation densities at each count.

At origin 7 no week after the training weeks has been assimilated, every
estimator has equal weights, and E0 to E3z coincide.

The error of P^_w is KL(P*_w || P^_w) over the 21 counts, P*_w the exact
updated predictive; beside it is the expected log-score loss
E_{y ~ P*_w}[-log P^_w(y)], which exceeds the KL by the entropy of P*_w, the
same for every estimator. A replicate's error is its mean over the origins
after the first (weeks 8..12).

camdl's weights of exact ratios and its weighted quantiles are computed by
the Rust example `reweighting_bridge` of the score crate, so the measured
PSIS is camdl's code, not a reimplementation; this script sends it requests
on standard input and reads its answers (`--bridge`).

Subcommands, each run by a make target from the repository root:

- `jobs` and `collect` (make reweighting-measure-runs): the harness's
  jobs file, then, from its results, measured/runs_*.tsv.
- `score` (make reweighting-measure): every other file of measured/,
  offline, from the oracle, ref/, data/ and measured/runs_*.tsv.

Seeds are fixed (see `draw_rng`, `base_seed`, `band_rng`), so every target
reproduces its files byte for byte.

    uv run --quiet --with numpy==2.5.4 --with scipy==1.18.1 python gen/measure.py score --bridge <path>
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402

ROOT = oracle.ROOT
RESULTS = ROOT / "measured"
MODEL = ROOT / "models" / "sir20.camdl"
FIXED = ROOT / "params" / "fixed.toml"
DATA = ROOT / "data" / "cases.tsv"

#: Draws per replicate.
S_DRAWS = 200
#: The committed data set, and its replicates.
COMMITTED_SEED = 33
R_COMMITTED = 50
#: Particle counts of E3 on the committed data set.
PARTICLES = (50, 200, 500, 2000, 5000)
#: Replicates per data set in the measurement across the usable data sets.
R_DATASETS = 10
#: The origins: the predicted weeks.
ORIGINS = tuple(range(oracle.TRAINING_WEEKS + 1, oracle.WEEKS + 1))
#: The origins a replicate's error averages over: every origin after the first.
SCORED_ORIGINS = ORIGINS[1:]
#: Quantile levels of the band widths: the 50% and 90% central intervals.
LEVELS = (0.05, 0.25, 0.75, 0.95)
#: Predictive samples per draw in the band widths, the default particle count.
BAND_SAMPLES_PER_DRAW = 500
#: The E3 particle count whose weights the band widths use.
BAND_PARTICLES = 500


def draw_rng(dataset: int, replicate: int) -> np.random.Generator:
    """The generator of replicate `replicate`'s draws of beta on data set
    `dataset` (its simulation seed)."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([dataset, replicate, 0])))


def band_rng(dataset: int, replicate: int) -> np.random.Generator:
    """The generator of the predictive samples of the band widths; shared by
    the estimators of one replicate, which differ only in their weights."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([dataset, replicate, 2])))


def beta_draws(o: oracle.Oracle, rng: np.random.Generator) -> np.ndarray:
    """S grid indices (0-based) drawn from p(beta | y_{1:6})."""
    return rng.choice(oracle.GRID_SIZE, size=S_DRAWS, replace=True, p=o.posterior(oracle.TRAINING_WEEKS))


def exact_log_ratios(o: oracle.Oracle, draws: np.ndarray, week: int) -> np.ndarray:
    """log p(y_{7:week-1} | y_{1:6}, beta_m) for each draw."""
    return o.log_inc[draws, oracle.TRAINING_WEEKS : week - 1].sum(axis=1)


# ── the bridge to camdl's Rust code ───────────────────────────────────────


@dataclass
class Smoothed:
    khat: float  # NaN where not estimated
    threshold: float
    kish_ess: float
    r_eff: float
    psis_ess: float
    reliability: str
    raw: np.ndarray  # E1's weights
    smoothed: np.ndarray  # E2's or E3's weights


def csv_floats(values) -> str:
    return ",".join(repr(float(v)) for v in values)


def run_bridge(bridge: Path, requests: list[str]) -> list[list[str]]:
    r = subprocess.run([str(bridge)], input="\n".join(requests) + "\n", capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"reweighting_bridge failed: {r.stderr.strip()}")
    lines = r.stdout.splitlines()
    if len(lines) != len(requests):
        raise SystemExit(f"reweighting_bridge answered {len(lines)} of {len(requests)} requests")
    return [ln.split("\t") for ln in lines]


def smooth_all(bridge: Path, log_ratios: dict[tuple, np.ndarray]) -> dict[tuple, Smoothed]:
    """camdl's weights of each vector of log ratios, one chain of S draws."""
    keys = list(log_ratios)
    answers = run_bridge(bridge, [f"weights\t{i}\t{csv_floats(log_ratios[k])}" for i, k in enumerate(keys)])
    out = {}
    for i, (k, a) in enumerate(zip(keys, answers)):
        if a[0] != str(i):
            raise SystemExit(f"reweighting_bridge answered request {a[0]} in place of {i}")
        out[k] = Smoothed(
            khat=math.nan if a[1] == "NA" else float(a[1]),
            threshold=float(a[2]),
            kish_ess=float(a[3]),
            r_eff=float(a[4]),
            psis_ess=float(a[5]),
            reliability=a[6],
            raw=np.array([float(x) for x in a[7].split(",")]),
            smoothed=np.array([float(x) for x in a[8].split(",")]),
        )
    return out


# ── errors ────────────────────────────────────────────────────────────────


def kl(p: np.ndarray, q: np.ndarray) -> float:
    m = p > 0.0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


def crps_excess(p: np.ndarray, q: np.ndarray) -> float:
    """E_{y ~ p}[CRPS(q, y)] - E_{y ~ p}[CRPS(p, y)] for distributions on the
    counts 0, 1, ...: CRPS(F, y) = sum_k (F(k) - 1{y <= k})^2 for an
    integer-valued y, whose expectation under p is sum_k (F(k) - P(k))^2 +
    sum_k P(k)(1 - P(k)), P and F the distribution functions of p and q, so
    the excess is sum_k (F(k) - P(k))^2. It is finite where q gives a count
    p reaches probability zero."""
    return float(np.sum((np.cumsum(q) - np.cumsum(p)) ** 2))


def log_score_loss(p: np.ndarray, q: np.ndarray) -> float:
    m = p > 0.0
    return float(-np.sum(p[m] * np.log(q[m])))


@dataclass
class ErrorRow:
    dataset: int
    estimator: str
    particles: int | None
    replicate: int
    week: int
    kl: float
    log_score_loss: float
    kish_ess: float
    khat: float
    r_eff: float
    psis_ess: float
    reliability: str


ERROR_COLUMNS = ["dataset", "estimator", "particles", "replicate", "week", "conditioning_weeks", "kl", "log_score_loss", "kish_ess", "khat", "r_eff", "psis_ess", "reliability"]


def error_cells(r: ErrorRow) -> list:
    na = lambda x: "NA" if (x is None or (isinstance(x, float) and math.isnan(x))) else x  # noqa: E731
    return [r.dataset, r.estimator, na(r.particles), r.replicate, r.week, r.week - 1 - oracle.TRAINING_WEEKS, r.kl, r.log_score_loss, r.kish_ess, na(r.khat), na(r.r_eff), na(r.psis_ess), r.reliability]


def fmt6(x: float) -> str:
    if isinstance(x, str):
        return x
    if math.isnan(x):
        return "NA"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x == 0.0:
        return "0"
    return format(x, ".6g")


def write_table(path: Path, header: list[str], columns: list[str], rows: list[list]) -> None:
    lines = [f"# {h}" for h in header]
    lines.append("\t".join(columns))
    for r in rows:
        lines.append("\t".join(v if isinstance(v, str) else (str(v) if isinstance(v, (int, np.integer)) else fmt6(float(v))) for v in r))
    path.write_text("\n".join(lines) + "\n")


def provenance(what: str, extra: list[str] | None = None) -> list[str]:
    return [
        what,
        "Written by gen/measure.py score from the oracle (gen/oracle.py), data/, ref/ and measured/runs_*.tsv.",
        f"S = {S_DRAWS} draws of beta from the exact p(beta | y_1:6) per replicate; weights by camdl's score crate (examples/reweighting_bridge.rs).",
        "kl: KL(P*_week || P^_week) in nats over the 21 counts; log_score_loss: E_{y ~ P*_week}[-log P^_week(y)] in nats.",
        *(extra or []),
        "Regenerate: make reweighting-measure (from the repository root).",
    ]


def estimator_rows(dataset: int, o: oracle.Oracle, upd: dict[int, np.ndarray], replicate: int, draws: np.ndarray,
                   exact: dict[int, Smoothed], filtered: list[tuple[str, int, dict[int, Smoothed | None]]]) -> list[ErrorRow]:
    """The error rows of one replicate: E0, E1, E2, and each filter
    estimator of `filtered`, (name, particle count, its weights by origin,
    None where it is not defined)."""
    rows = []
    eq = np.full(S_DRAWS, 1.0 / S_DRAWS)
    nan = math.nan
    for w in ORIGINS:
        pred = o.pred[draws, w - 1, :]  # [draw, y]
        p_star = upd[w]

        def row(est: str, n: int | None, v: np.ndarray, sm: Smoothed | None, reliability: str) -> ErrorRow:
            q = v @ pred
            kish = 1.0 / float(np.sum(v * v))
            if sm is None:
                return ErrorRow(dataset, est, n, replicate, w, kl(p_star, q), log_score_loss(p_star, q), kish, nan, nan, nan, reliability)
            return ErrorRow(dataset, est, n, replicate, w, kl(p_star, q), log_score_loss(p_star, q), sm.kish_ess, sm.khat, sm.r_eff, sm.psis_ess, sm.reliability)

        rows.append(row("E0", None, eq, None, "equal"))
        if w == ORIGINS[0]:
            rows.append(row("E1", None, eq, None, "equal"))
            rows.append(row("E2", None, eq, None, "equal"))
            for est, n, _ in filtered:
                rows.append(row(est, n, eq, None, "equal"))
            continue
        sm = exact[w]
        rows.append(row("E1", None, sm.raw, None, "unsmoothed"))
        rows.append(row("E2", None, sm.smoothed, sm, ""))
        for est, n, by_week in filtered:
            if by_week.get(w) is not None:
                rows.append(row(est, n, by_week[w].smoothed, by_week[w], ""))
    return rows


# ── quantile rules ────────────────────────────────────────────────────────


def hazen_quantile(values: np.ndarray, weights: np.ndarray, p: float) -> float:
    """A weighted plotting-position quantile, the harness's comparison rule.

    The weights of equal values are first added together, so the result does
    not depend on their order. With the distinct values x_1 < ... < x_k, their
    weights u_j and cumulative weights C_j, x_j is placed at the plotting
    position p_j = C_{j-1} + u_j / 2, and the quantile at p is the linear
    interpolation between neighbouring (p_j, x_j), x_1 below p_1 and x_k above
    p_k. At equal weights and distinct values p_j = (j - 1/2)/n, Hazen's rule
    (Hyndman and Fan 1996, definition 5)."""
    keep = weights > 0.0
    xs, inv = np.unique(values[keep], return_inverse=True)
    u = np.bincount(inv, weights=weights[keep])
    u = u / u.sum()
    c = np.cumsum(u)
    pos = c - u / 2.0
    return float(np.interp(p, pos, xs))


def inverse_cdf_quantile(pmf: np.ndarray, p: float) -> int:
    """The smallest count whose cumulative probability reaches p."""
    return int(np.searchsorted(np.cumsum(pmf), p - 1e-12))


# ── score ─────────────────────────────────────────────────────────────────


@dataclass
class Interval:
    """Mean, standard error and the 95% Student-t interval of independent
    values. Where a value is infinite the mean is that infinity and the rest
    are not defined (NaN)."""
    n: int
    mean: float
    se: float
    lo: float
    hi: float


def interval(x) -> Interval:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return Interval(0, math.nan, math.nan, math.nan, math.nan)
    if not np.isfinite(x).all():
        return Interval(n, float(x.mean()), math.nan, math.nan, math.nan)
    m = float(x.mean())
    if n < 2:
        return Interval(n, m, math.nan, math.nan, math.nan)
    se = float(x.std(ddof=1) / math.sqrt(n))
    h = float(scipy.stats.t.ppf(0.975, n - 1)) * se
    return Interval(n, m, se, m - h, m + h)


def mean_se(x: np.ndarray) -> tuple[float, float]:
    i = interval(x)
    return i.mean, i.se


def replicate_error(rows: list[ErrorRow], attr: str = "kl") -> float:
    return float(np.mean([getattr(r, attr) for r in rows if r.week in SCORED_ORIGINS]))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"))


@dataclass
class Runs:
    """measured/runs_*.tsv, keyed by (dataset, estimator, particles, replicate)."""
    available: dict[tuple[int, str, int, int], bool]
    errors: dict[tuple[int, str, int, int], dict[int, dict[str, str]]]
    collapses: list[dict[str, str]]
    bands: list[dict[str, str]]

    def reps(self, dataset: int, est: str, n: int, replicates: range) -> list[int]:
        return [r for r in replicates if self.available[(dataset, est, n, r)]]

    def error(self, dataset: int, est: str, n: int, rep: int, col: str = "kl") -> float:
        by_week = self.errors[(dataset, est, n, rep)]
        return float(np.mean([float(by_week[w][col]) for w in SCORED_ORIGINS]))


def read_runs() -> Runs:
    available = {(int(r["dataset"]), r["estimator"], int(r["particles"]), int(r["replicate"])): r["available"] == "true"
                 for r in read_rows(RESULTS / "runs_status.tsv")}
    errors: dict = {}
    for r in read_rows(RESULTS / "runs_errors.tsv"):
        errors.setdefault((int(r["dataset"]), r["estimator"], int(r["particles"]), int(r["replicate"])), {})[int(r["week"])] = r
    return Runs(available, errors, read_rows(RESULTS / "runs_collapses.tsv"), read_rows(RESULTS / "runs_bands.tsv"))


#: The estimators of the harness runs, in the order the tables list them.
RUN_ESTIMATORS = ("E3", "E3z", "E4", "E4_0")


def write_crps_excess(runs: "Runs", oracles: dict, seeds: list[int], o: oracle.Oracle, draws_of: dict) -> None:
    """measured/crps_excess.tsv: the comparisons of criteria 2 and 4 with the
    expected CRPS excess (`crps_excess`) in place of the KL divergence. It is
    a measure chosen after the results were seen, and no criterion reads it."""
    def e0(od: oracle.Oracle, draws: np.ndarray) -> float:
        return float(np.mean([crps_excess(od.mixture(od.posterior(w - 1), w), od.pred[draws, w - 1, :].mean(axis=0)) for w in SCORED_ORIGINS]))

    def est(dataset: int, name: str, n: int, rep: int) -> float:
        return runs.error(dataset, name, n, rep, "crps_excess")

    rows = []
    e0_c = {rep: e0(o, d) for rep, d in draws_of.items()}
    for n in PARTICLES:
        for name in ("E3z", "E4", "E4_0"):
            ok = runs.reps(COMMITTED_SEED, name, n, range(R_COMMITTED))
            d = interval([est(COMMITTED_SEED, name, n, k) - e0_c[k] for k in ok])
            mean_est = float(np.mean([est(COMMITTED_SEED, name, n, k) for k in ok])) if ok else math.nan
            mean_e0 = float(np.mean([e0_c[k] for k in ok])) if ok else math.nan
            rows.append(["committed", f"{name} - E0", n, len(ok), mean_est, mean_e0, d.mean, d.se, d.lo, d.hi, "NA",
                         "true" if ok and mean_est < mean_e0 and np.isfinite(d.hi) and d.hi < 0 else "false"])
    n_d = BAND_PARTICLES
    e0_d = {(s, k): e0(oracles[s], beta_draws(oracles[s], draw_rng(s, k))) for s in seeds for k in range(R_DATASETS)}
    e0_mean = float(np.mean([np.mean([e0_d[(s, k)] for k in range(R_DATASETS)]) for s in seeds]))
    bound = 0.1 * e0_mean
    for name in ("E3z", "E4", "E4_0", "E4-E4_0"):
        per = []
        for s in seeds:
            if name == "E4-E4_0":
                ok = [k for k in range(R_DATASETS) if runs.available[(s, "E4", n_d, k)] and runs.available[(s, "E4_0", n_d, k)]]
                diffs = [est(s, "E4", n_d, k) - est(s, "E4_0", n_d, k) for k in ok]
            else:
                ok = runs.reps(s, name, n_d, range(R_DATASETS))
                diffs = [est(s, name, n_d, k) - e0_d[(s, k)] for k in ok]
            if ok:
                per.append(float(np.mean(diffs)))
        i = interval(per)
        label = name if name == "E4-E4_0" else f"{name} - E0"
        rows.append(["datasets", label, n_d, i.n, "NA", e0_mean, i.mean, i.se, i.lo, i.hi, bound,
                     "true" if np.isfinite(i.hi) and i.hi < bound else "false"])
    write_table(
        RESULTS / "crps_excess.tsv",
        provenance("The comparisons of criteria 2 and 4 with the expected CRPS excess E_{y ~ P*}[CRPS(P^, y)] - E_{y ~ P*}[CRPS(P*, y)] = sum_k (F^(k) - F*(k))^2 in place of the KL divergence.",
                   ["A measure chosen after the results were seen: no criterion reads it and criteria.tsv does not use it. A replicate's value is its mean over weeks 8-12.",
                    "scope committed: paired over the committed data set's replicates in which the estimator is available, interval across replicates; estimator_mean, E0_mean over them.",
                    f"scope datasets: N = {n_d}, per data set the mean over its available replicates, interval across data sets; E0_mean is the mean over data sets of E0's value",
                    "(over all its replicates) and bound 10% of it. Intervals: 95% Student-t. meets_bar: criterion 2's bar (estimator below E0, interval below 0) for committed rows,",
                    "criterion 4's (upper end below the bound) for datasets rows; for E3z, E4_0 and E4-E4_0 it is the same arithmetic, not a criterion."]),
        ["scope", "difference", "particles", "replicates_or_datasets", "estimator_mean", "E0_mean", "mean", "se", "lo95", "hi95", "bound", "meets_bar"],
        rows,
    )


def score(bridge: Path, with_crps: bool = False) -> None:
    fx = oracle.read_fixed()
    RESULTS.mkdir(exist_ok=True)
    runs = read_runs()
    reps_c = range(R_COMMITTED)

    # The committed data set: E0, E1 and E2 on exact predictives.
    o = oracle.compute(fx, oracle.read_cases(DATA))
    upd = {w: o.mixture(o.posterior(w - 1), w) for w in ORIGINS}
    frozen = {w: o.mixture(o.posterior(oracle.TRAINING_WEEKS), w) for w in ORIGINS}
    f_error = float(np.mean([kl(upd[w], frozen[w]) for w in SCORED_ORIGINS]))
    draws_of = {rep: beta_draws(o, draw_rng(COMMITTED_SEED, rep)) for rep in reps_c}
    sm = smooth_all(bridge, {(rep, w): exact_log_ratios(o, draws_of[rep], w) for rep in reps_c for w in SCORED_ORIGINS})
    committed: list[ErrorRow] = []
    for rep, draws in draws_of.items():
        committed.extend(estimator_rows(COMMITTED_SEED, o, upd, rep, draws, {w: sm[(rep, w)] for w in SCORED_ORIGINS}, []))
    write_table(
        RESULTS / "committed_errors.tsv",
        provenance(f"Error of E0, E1 and E2 at each origin and replicate, committed data set (seed {COMMITTED_SEED}), {R_COMMITTED} replicates.",
                   ["kish_ess: 1 / sum of squared draw weights. khat, r_eff, psis_ess, reliability: camdl's PSIS diagnostics of E2's weights.",
                    "E3, E3z, E4 and E4_0 are in runs_errors.tsv."]),
        ERROR_COLUMNS, [error_cells(r) for r in committed],
    )
    exact_rep = {(est, rep): replicate_error([r for r in committed if r.estimator == est and r.replicate == rep]) for est in ("E0", "E1", "E2") for rep in reps_c}
    exact_loss = {(est, rep): replicate_error([r for r in committed if r.estimator == est and r.replicate == rep], "log_score_loss") for est in ("E0", "E1", "E2") for rep in reps_c}

    def rep_error(est: str, n: int | None, rep: int, col: str = "kl") -> float:
        if est in ("E0", "E1", "E2"):
            return (exact_rep if col == "kl" else exact_loss)[(est, rep)]
        return runs.error(COMMITTED_SEED, est, n, rep, col)

    def available(est: str, n: int | None) -> list[int]:
        return list(reps_c) if est in ("E0", "E1", "E2") else runs.reps(COMMITTED_SEED, est, n, reps_c)

    variants = [("E0", None), ("E1", None), ("E2", None)] + [(e, n) for n in PARTICLES for e in RUN_ESTIMATORS]
    summary = []
    for est, n in variants:
        keys = available(est, n)
        if not keys:
            summary.append([est, n or "NA", 0, 0, *["NA"] * 8])
            continue
        err = np.array([rep_error(est, n, k) for k in keys])
        loss = interval([rep_error(est, n, k, "log_score_loss") for k in keys])
        d0 = interval(err - np.array([exact_rep[("E0", k)] for k in keys]))
        d2 = interval(err - np.array([exact_rep[("E2", k)] for k in keys]))
        e = interval(err)
        summary.append([est, n or "NA", len(keys), int(np.isfinite(err).sum()), e.mean, e.se, loss.mean, loss.se, d0.mean, d0.se, d2.mean, d2.se])
    write_table(
        RESULTS / "committed_summary.tsv",
        provenance(f"Each estimator's error on the committed data set (seed {COMMITTED_SEED}): a replicate's mean over weeks {SCORED_ORIGINS[0]}-{SCORED_ORIGINS[-1]}, "
                   "then mean and standard error over the replicates in which the estimator is available (conditional on success).",
                   [f"replicates: available, of {R_COMMITTED}; finite: those whose error is finite. A mean over an infinite error is inf, with no standard error.",
                    f"minus_E0, minus_E2: the paired difference of the replicate's error from E0's or E2's. F, the exact frozen predictive, has error {fmt6(f_error)}."]),
        ["estimator", "particles", "replicates", "replicates_finite", "kl_mean", "kl_se", "log_score_loss_mean", "log_score_loss_se", "minus_E0_mean", "minus_E0_se", "minus_E2_mean", "minus_E2_se"],
        summary,
    )
    by_origin = []
    for est, n in variants:
        keys = available(est, n)
        for w in ORIGINS:
            if est in ("E0", "E1", "E2"):
                x = [r.kl for r in committed if r.estimator == est and r.week == w]
            else:
                x = [float(runs.errors[(COMMITTED_SEED, est, n, k)][w]["kl"]) for k in keys]
            i = interval(x)
            by_origin.append([est, n or "NA", w, i.n, int(np.isfinite(x).sum()), i.mean, i.se, kl(upd[w], frozen[w])])
    write_table(
        RESULTS / "committed_by_origin.tsv",
        provenance(f"Each estimator's error at each origin on the committed data set (seed {COMMITTED_SEED}), mean and standard error over the replicates in which it is available.",
                   ["kl_frozen_exact: KL(P* || the exact frozen predictive F), the limit of E0 as S grows."]),
        ["estimator", "particles", "week", "replicates", "replicates_finite", "kl_mean", "kl_se", "kl_frozen_exact"],
        by_origin,
    )

    # Availability, and the draws whose filter gave a week zero likelihood.
    avail_rows = []
    for n in PARTICLES:
        for est in RUN_ESTIMATORS:
            k = len(runs.reps(COMMITTED_SEED, est, n, reps_c))
            avail_rows.append([n, est, k, R_COMMITTED, k / R_COMMITTED])
    write_table(
        RESULTS / "committed_availability.tsv",
        provenance(f"How many of the {R_COMMITTED} replicates of the committed data set each estimator produced a prediction in (runs_status.tsv).",
                   ["E4 fails when camdl's prediction under reweight is refused; E4_0 when it is refused under fixed; E3z with E4; E3 also where some draw's ratio is zero."]),
        ["particles", "estimator", "replicates_available", "replicates", "fraction"], avail_rows)
    collapse_rows = []
    for n in PARTICLES:
        ok = runs.reps(COMMITTED_SEED, "E4", n, reps_c)
        mine = [c for c in runs.collapses if int(c["dataset"]) == COMMITTED_SEED and int(c["particles"]) == n]
        total = len(ok) * S_DRAWS
        for week in sorted({int(c["week"]) for c in mine}):
            d = sum(int(c["draws"]) for c in mine if int(c["week"]) == week)
            collapse_rows.append([n, week, len(ok), d, d / total, sum(1 for c in mine if int(c["week"]) == week)])
        d = sum(int(c["draws"]) for c in mine)
        collapse_rows.append([n, "any", len(ok), d, d / total if total else math.nan, len({int(c["replicate"]) for c in mine})])
    write_table(
        RESULTS / "committed_collapses.tsv",
        provenance("Draws whose filter gave a week zero likelihood (every live particle scored the observed count -inf), committed data set, over the replicates in which E4 succeeded.",
                   ["week: the week, or any. replicates_seen: replicates in which E4 succeeded, whose draws are counted; draws, fraction_of_draws: of their 200 draws each;",
                    "replicates: how many of them hold such a draw. A replicate in which E4 failed records no draw."]),
        ["particles", "week", "replicates_seen", "draws", "fraction_of_draws", "replicates"], collapse_rows)

    # Diagnostics of the weights: E2's from the bridge, E4's (which E3z shares) from the runs.
    diag = []
    def diag_row(name, n, rows):
        kh = np.array([num(r["khat"]) for r in rows])
        return [name, n or "NA", len(rows),
                float(np.nanmedian(kh)) if np.isfinite(kh).any() else math.nan,
                float(np.mean(np.isnan(kh))),
                float(np.mean(["above" in r["reliability"].lower() for r in rows])),
                float(np.mean([r["reliability"] == "reliable" for r in rows])),
                *np.quantile([float(r["kish_ess"]) for r in rows], [0.1, 0.5, 0.9]),
                float(np.nanmedian([num(r["r_eff"]) for r in rows])),
                float(np.nanmedian([num(r["psis_ess"]) for r in rows]))]
    e2 = [{"khat": str(r.khat), "reliability": r.reliability or sm[(r.replicate, r.week)].reliability, "kish_ess": str(r.kish_ess), "r_eff": str(r.r_eff), "psis_ess": str(r.psis_ess)}
          for r in committed if r.estimator == "E2" and r.week in SCORED_ORIGINS]
    diag.append(diag_row("E2", None, e2))
    for n in PARTICLES:
        rows = [runs.errors[(COMMITTED_SEED, "E4", n, k)][w] for k in runs.reps(COMMITTED_SEED, "E4", n, reps_c) for w in SCORED_ORIGINS]
        if rows:
            diag.append(diag_row("E4_E3z", n, rows))
    write_table(
        RESULTS / "committed_diagnostics.tsv",
        provenance(f"camdl's PSIS diagnostics of E2's weights and of E4's (which E3z uses) on the committed data set, over replicates and weeks {SCORED_ORIGINS[0]}-{SCORED_ORIGINS[-1]}.",
                   ["The threshold depends on the number of draws of positive ratio. kish_ess_q10/q50/q90: quantiles of 1 / sum of squared weights. NaN diagnostics are left out of the medians."]),
        ["estimator", "particles", "weight_sets", "khat_median", "khat_not_estimable_fraction", "khat_above_threshold_fraction", "reliable_fraction", "kish_ess_q10", "kish_ess_q50", "kish_ess_q90", "r_eff_median", "psis_ess_median"],
        diag,
    )

    # The particles' predictive and the counts it cannot produce.
    supp = []
    for n in PARTICLES:
        for est in ("E4", "E4_0"):
            rows = [runs.errors[(COMMITTED_SEED, est, n, k)][w] for k in runs.reps(COMMITTED_SEED, est, n, reps_c) for w in SCORED_ORIGINS]
            if not rows:
                supp.append([n, est, 0, *["NA"] * 6])
                continue
            mass = np.array([float(r["pstar_mass_unreached"]) for r in rows])
            omitted = interval([float(r["kl_unreached_omitted"]) for r in rows])
            supp.append([n, est, len(rows), float(np.mean(mass > 0)), float(np.mean(mass)), float(np.median(mass)), float(mass.max()), omitted.mean])
    write_table(
        RESULTS / "committed_unreached.tsv",
        provenance(f"Where camdl's predictive gives probability 0 to a count the exact P* gives positive probability, so that KL(P* || P^) is infinite: committed data set, weeks {SCORED_ORIGINS[0]}-{SCORED_ORIGINS[-1]}.",
                   ["rows: (replicate, week) rows of replicates in which the estimator is available. unreached_fraction: the share of rows with such a count;",
                    "pstar_mass_unreached: P*'s probability of those counts (0 in a row without one), mean, median and maximum over rows. kl_unreached_omitted_mean: the mean of the KL terms over the other counts alone,",
                    "which is not a divergence and which no criterion reads."]),
        ["particles", "estimator", "rows", "unreached_fraction", "pstar_mass_unreached_mean", "pstar_mass_unreached_median", "pstar_mass_unreached_max", "kl_unreached_omitted_mean"], supp)

    # Band widths: E0-E2 from sampled exact predictives; E4 and E4_0 camdl's own bands.
    band_requests, band_keys, band_rows = [], [], []
    for rep, draws in draws_of.items():
        rng = band_rng(COMMITTED_SEED, rep)
        for w in ORIGINS:
            pred = o.pred[draws, w - 1, :]
            counts = np.array([rng.multinomial(BAND_SAMPLES_PER_DRAW, p / p.sum()) for p in pred])
            groups = ";".join(",".join(f"{y}:{c}" for y, c in enumerate(row) if c > 0) for row in counts)
            eq = np.full(S_DRAWS, 1.0 / S_DRAWS)
            ests = [("E0", eq), ("E1", eq if w == ORIGINS[0] else sm[(rep, w)].raw), ("E2", eq if w == ORIGINS[0] else sm[(rep, w)].smoothed)]
            for est, v in ests:
                band_keys.append((rep, w, est, v, counts))
                band_requests.append(f"quantiles\t{len(band_requests)}\t{csv_floats(LEVELS)}\t{csv_floats(v)}\t{groups}")
    answers = run_bridge(bridge, band_requests)
    values = np.arange(fx.n0 + 1)
    widths: dict[tuple[str, str, int], list[tuple[float, float]]] = {}
    for (rep, w, est, v, counts), a in zip(band_keys, answers):
        q7 = [float(x) for x in a[1].split(",")]
        cw = (v[:, None] * counts / BAND_SAMPLES_PER_DRAW).sum(axis=0)
        qh = [hazen_quantile(values, cw, p) for p in LEVELS]
        for rule, q in (("type7_weighted", q7), ("plotting_position", qh)):
            widths.setdefault((est, rule, w), []).append((q[3] - q[0], q[2] - q[1]))
    for est in ("E4", "E4_0"):
        for b in runs.bands:
            if int(b["dataset"]) == COMMITTED_SEED and int(b["particles"]) == BAND_PARTICLES and b["estimator"] == est:
                q = [float(b[c]) for c in ("q05", "q25", "q75", "q95")]
                widths.setdefault((est, "camdl_band", int(b["week"])), []).append((q[3] - q[0], q[2] - q[1]))
    for (est, rule, w), ws in sorted(widths.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        a = np.array(ws)
        m90, s90 = mean_se(a[:, 0])
        m50, s50 = mean_se(a[:, 1])
        p_star = upd[w]
        ref90 = inverse_cdf_quantile(p_star, 0.95) - inverse_cdf_quantile(p_star, 0.05)
        ref50 = inverse_cdf_quantile(p_star, 0.75) - inverse_cdf_quantile(p_star, 0.25)
        hz = [hazen_quantile(values, p_star, p) for p in LEVELS]
        band_rows.append([est, rule, w, len(ws), m90, s90, m50, s50, ref90, hz[3] - hz[0], ref50, hz[2] - hz[1]])
    write_table(
        RESULTS / "committed_bands.tsv",
        provenance(f"Widths of the 90% and 50% central predictive intervals on the committed data set (seed {COMMITTED_SEED}), mean and standard error across replicates.",
                   [f"E0-E2: each draw represented by {BAND_SAMPLES_PER_DRAW} samples from its exact predictive, each of weight v_m / {BAND_SAMPLES_PER_DRAW};",
                    "rule type7_weighted: camdl's weighted type-7 quantile (score::weighted::WeightedSample::quantile); plotting_position: gen/measure.py hazen_quantile.",
                    f"E4, E4_0 (rule camdl_band): the q05, q25, q75 and q95 camdl writes for the row (runs_bands.tsv), at N = {BAND_PARTICLES}, over the replicates in which each is available.",
                    "exact_*_inverse_cdf: the interval of P* by its inverse distribution function; exact_*_plotting_position: hazen_quantile applied to P* itself."]),
        ["estimator", "rule", "week", "replicates", "width90_mean", "width90_se", "width50_mean", "width50_se", "exact_width90_inverse_cdf", "exact_width90_plotting_position", "exact_width50_inverse_cdf", "exact_width50_plotting_position"],
        band_rows,
    )

    # The filter's contribution: the excess of E3z over E2 at each particle count.
    excess_rows = []
    excess = {n: {k: runs.error(COMMITTED_SEED, "E3z", n, k) - exact_rep[("E2", k)] for k in runs.reps(COMMITTED_SEED, "E3z", n, reps_c)} for n in PARTICLES}
    for n in PARTICLES:
        i = interval(list(excess[n].values()))
        excess_rows.append([n, i.n, i.mean, i.se, i.lo, i.hi])
    write_table(
        RESULTS / "committed_excess.tsv",
        provenance("The excess of E3z's error over E2's on the same draws, committed data set: the filter's estimation of the ratios, by particle count.",
                   ["replicates: those in which E3z is available at that count; lo95, hi95: the 95% Student-t interval of the mean."]),
        ["particles", "replicates", "excess_mean", "excess_se", "excess_lo95", "excess_hi95"], excess_rows)

    # The usable data sets: E0 to E2 exact, and the runs at N = 500.
    scan = oracle.read_scan()
    seeds = oracle.usable_seeds(scan)
    reps_d = range(R_DATASETS)
    oracles = {seed: (o if seed == COMMITTED_SEED else oracle.compute(fx, scan[seed])) for seed in seeds}
    sm_d = smooth_all(bridge, {(seed, rep, w): exact_log_ratios(oracles[seed], beta_draws(oracles[seed], draw_rng(seed, rep)), w)
                               for seed in seeds for rep in reps_d for w in SCORED_ORIGINS})
    ds_rows: list[ErrorRow] = []
    for seed in seeds:
        od = oracles[seed]
        upd_d = {w: od.mixture(od.posterior(w - 1), w) for w in ORIGINS}
        for rep in reps_d:
            draws = beta_draws(od, draw_rng(seed, rep))
            ds_rows.extend(estimator_rows(seed, od, upd_d, rep, draws, {w: sm_d[(seed, rep, w)] for w in SCORED_ORIGINS}, []))
    write_table(
        RESULTS / "datasets_errors.tsv",
        provenance(f"Error of E0, E1 and E2 at each origin and replicate, for each of the {len(seeds)} usable scanned data sets, {R_DATASETS} replicates each.",
                   ["dataset: the data set's simulation seed (data/scan_cases.tsv). E3, E3z, E4 and E4_0 at N = 500 are in runs_errors.tsv."]),
        ERROR_COLUMNS, [error_cells(r) for r in ds_rows],
    )
    ds_rep = {(r.dataset, r.estimator, r.replicate): None for r in ds_rows}
    for key in ds_rep:
        ds_rep[key] = replicate_error([r for r in ds_rows if (r.dataset, r.estimator, r.replicate) == key])
    n_d = BAND_PARTICLES

    def ds_err(seed: int, est: str, rep: int) -> float:
        return ds_rep[(seed, est, rep)] if est in ("E0", "E1", "E2") else runs.error(seed, est, n_d, rep)

    info = {int(r["seed"]): r for r in read_rows(ROOT / "ref" / "datasets_summary.tsv")}
    by_seed, per = [], {}
    for s in seeds:
        e0 = float(np.mean([ds_rep[(s, "E0", k)] for k in reps_d]))
        row = [s, float(info[s]["mean_kl_updated_frozen_after_first"]), float(info[s]["kish_fraction_week12"]), e0,
               *(float(np.mean([ds_rep[(s, e, k)] for k in reps_d])) for e in ("E1", "E2"))]
        for est in ("E3z", "E4", "E4_0"):
            ok = runs.reps(s, est, n_d, reps_d)
            per[(est, s)] = float(np.mean([ds_err(s, est, k) - ds_rep[(s, "E0", k)] for k in ok])) if ok else math.nan
            row += [len(ok), float(np.mean([ds_err(s, est, k) for k in ok])) if ok else math.nan, per[(est, s)]]
        both = [k for k in reps_d if runs.available[(s, "E4", n_d, k)] and runs.available[(s, "E4_0", n_d, k)]]
        per[("E4-E4_0", s)] = float(np.mean([ds_err(s, "E4", k) - ds_err(s, "E4_0", k) for k in both])) if both else math.nan
        row += [len(both), per[("E4-E4_0", s)]]
        by_seed.append(row)
    write_table(
        RESULTS / "datasets_by_seed.tsv",
        provenance(f"Each usable data set's error: E0, E1, E2 the mean over its {R_DATASETS} replicates and weeks 8-12; E3z, E4, E4_0 at N = {n_d}, "
                   "the mean over the replicates in which each is available (conditional on success), with their count and the mean paired difference from E0 over them.",
                   ["kl_updated_frozen: the exact frozen predictive's error (ref/datasets_summary.tsv). E4_minus_E4_0: over the replicates in which both are available."]),
        ["dataset", "kl_updated_frozen", "kish_fraction_week12", "E0", "E1", "E2",
         "E3z_replicates", "E3z", "E3z_minus_E0", "E4_replicates", "E4", "E4_minus_E0", "E4_0_replicates", "E4_0", "E4_0_minus_E0",
         "E4_and_E4_0_replicates", "E4_minus_E4_0"],
        by_seed,
    )
    e0_mean = float(np.mean([r[3] for r in by_seed]))
    # Per data set: how many replicates enter each difference.
    used = {(est, r[0]): r[i] for r in by_seed for est, i in (("E3z", 6), ("E4", 9), ("E4_0", 12), ("E4-E4_0", 15))}
    ds_summary = []
    for est in ("E1", "E2", "E3z", "E4", "E4_0", "E4-E4_0"):
        if est in ("E1", "E2"):
            d = [float(np.mean([ds_rep[(s, est, k)] - ds_rep[(s, "E0", k)] for k in reps_d])) for s in seeds]
            with_reps = len(seeds)
        else:
            with_reps = sum(used[(est, s)] > 0 for s in seeds)
            d = [per[(est, s)] for s in seeds if not math.isnan(per[(est, s)])]
        i = interval(d)
        ds_summary.append([est, with_reps, with_reps - i.n, i.n, i.mean, i.se, i.lo, i.hi, float(np.mean(np.array(d) < 0)) if d else math.nan])
    write_table(
        RESULTS / "datasets_summary.tsv",
        provenance(f"Paired differences from E0 across the {len(seeds)} usable data sets: per data set the mean over its replicates (for E3z, E4, E4_0, the available ones),",
                   ["then mean, standard error and 95% Student-t interval across data sets, the independent units.",
                    "datasets_with_replicates: data sets with a replicate in which the estimators are available; datasets_undefined: of those, the ones whose difference is",
                    "not defined (both errors infinite, inf - inf); datasets: the rest, which the mean is over. A mean over an infinite difference is inf.",
                    f"E4-E4_0: E4 minus E4_0 over the replicates in which both are available. The mean over data sets of E0's error is {fmt6(e0_mean)}."]),
        ["difference", "datasets_with_replicates", "datasets_undefined", "datasets", "mean", "se", "lo95", "hi95", "fraction_below_zero"],
        ds_summary,
    )
    unreached = []
    for est in ("E4", "E4_0"):
        rows = [runs.errors[(s, est, n_d, k)][w] for s in seeds for k in runs.reps(s, est, n_d, reps_d) for w in SCORED_ORIGINS]
        reps_finite = sum(np.isfinite(runs.error(s, est, n_d, k)) for s in seeds for k in runs.reps(s, est, n_d, reps_d))
        mass = np.array([float(r["pstar_mass_unreached"]) for r in rows])
        unreached.append([est, len(rows) // len(SCORED_ORIGINS), reps_finite, len(rows), float(np.mean(mass > 0)), float(np.mean(mass)), float(np.median(mass)), float(mass.max()),
                          float(np.mean([float(r["kl_unreached_omitted"]) for r in rows]))])
    write_table(
        RESULTS / "datasets_unreached.tsv",
        provenance(f"Where camdl's predictive gives probability 0 to a count P* gives positive probability, across the {len(seeds)} usable data sets at N = {n_d}, weeks 8-12.",
                   ["replicates: available ones, over all data sets; replicates_finite: those whose error is finite. Other columns as in committed_unreached.tsv."]),
        ["estimator", "replicates", "replicates_finite", "rows", "unreached_fraction", "pstar_mass_unreached_mean", "pstar_mass_unreached_median", "pstar_mass_unreached_max", "kl_unreached_omitted_mean"],
        unreached)

    if with_crps:
        write_crps_excess(runs, oracles, seeds, o, draws_of)

    # The acceptance criteria, as the proposal fixed them.
    crit = []
    k1 = len(runs.reps(COMMITTED_SEED, "E4", n_d, reps_c))
    crit.append(["1a", "E4 availability, committed data set, N = 500", f"{k1} of {R_COMMITTED}", k1 / R_COMMITTED, ">= 0.95", "pass" if k1 / R_COMMITTED >= 0.95 else "fail"])
    pooled = sum(len(runs.reps(s, "E4", n_d, reps_d)) for s in seeds)
    total = len(seeds) * R_DATASETS
    crit.append(["1b", f"E4 availability, {len(seeds)} data sets x {R_DATASETS} replicates, N = 500", f"{pooled} of {total}", pooled / total, ">= 0.95", "pass" if pooled / total >= 0.95 else "fail"])
    ok = runs.reps(COMMITTED_SEED, "E4", n_d, reps_c)
    e4 = np.array([runs.error(COMMITTED_SEED, "E4", n_d, k) for k in ok])
    e0 = np.array([exact_rep[("E0", k)] for k in ok])
    d = interval(e4 - e0)
    passed = bool(len(ok)) and float(np.mean(e4)) < float(np.mean(e0)) and np.isfinite(d.hi) and d.hi < 0
    crit.append(["2", f"E4 - E0, committed data set, N = 500, over the {len(ok)} replicates where E4 succeeded",
                 f"E4 {fmt6(float(np.mean(e4)) if len(ok) else math.nan)}, E0 {fmt6(float(np.mean(e0)) if len(ok) else math.nan)}, F {fmt6(f_error)}; "
                 f"difference {fmt6(d.mean)}, 95% interval [{fmt6(d.lo)}, {fmt6(d.hi)}]", d.mean, "E4 < E0 and interval below 0", "pass" if passed else "fail"])
    both = sorted(set(excess[50]) & set(excess[5000]))
    d3 = interval([excess[50][k] - excess[5000][k] for k in both])
    crit.append(["3", f"excess(E3z - E2) at N = 50 minus at N = 5000, committed data set, {len(both)} replicates defined at both",
                 f"{fmt6(d3.mean)}, 95% interval [{fmt6(d3.lo)}, {fmt6(d3.hi)}]", d3.mean, "interval above 0",
                 "pass" if np.isfinite(d3.lo) and d3.lo > 0 else "fail"])
    d4 = [per[("E4", s)] for s in seeds if not math.isnan(per[("E4", s)])]
    i4 = interval(d4)
    bound = 0.1 * e0_mean
    crit.append(["4", f"E4 - E0 across data sets, N = 500, {i4.n} of {len(seeds)} data sets with a successful replicate",
                 f"mean {fmt6(i4.mean)}, 95% interval [{fmt6(i4.lo)}, {fmt6(i4.hi)}]; bound 10% of E0's mean error {fmt6(e0_mean)} = {fmt6(bound)}",
                 i4.hi, f"upper end < {fmt6(bound)}", "pass" if np.isfinite(i4.hi) and i4.hi < bound else "fail"])
    d3z = interval([per[("E3z", s)] for s in seeds if not math.isnan(per[("E3z", s)])])
    crit.append(["4, beside", "E3z - E0 across data sets, N = 500", f"mean {fmt6(d3z.mean)}, 95% interval [{fmt6(d3z.lo)}, {fmt6(d3z.hi)}]",
                 d3z.hi, "reported, no bar", "NA"])
    sec = interval([per[("E4-E4_0", s)] for s in seeds if not math.isnan(per[("E4-E4_0", s)])])
    both_ds = sum(used[("E4-E4_0", s)] > 0 for s in seeds)
    crit.append(["secondary", "E4 - E4_0 across data sets, N = 500, conditional on both succeeding",
                 f"{both_ds} data sets with a replicate where both succeed, {both_ds - sec.n} of them undefined (both errors infinite); over the other {sec.n}: mean {fmt6(sec.mean)}, 95% interval [{fmt6(sec.lo)}, {fmt6(sec.hi)}]", sec.mean, "reported, no bar", "NA"])
    write_table(
        RESULTS / "criteria.tsv",
        provenance("The acceptance criteria of the proposal's reweighting measurement, as fixed on 2026-11-29, evaluated on the tables of this directory.",
                   ["Accuracy is conditional on the estimator's success. Intervals: 95% Student-t. An infinite error makes a mean infinite and its interval undefined (nan)."]),
        ["criterion", "what", "result", "statistic", "bar", "verdict"], crit)


# ── camdl's one-step prediction (E3, E3z, E4, E4_0) ───────────────────────


def base_seed(dataset: int, replicate: int) -> int:
    """`camdl predict --seed` of one replicate, below 2^63: each draw's filter
    is seeded from it and the draw's place, as `camdl predict` seeds it. The
    same at every particle count, so the counts are compared on common seeds."""
    state = np.random.SeedSequence([dataset, replicate, 3]).generate_state(1, np.uint64)[0]
    return int(state >> np.uint64(1))


def job_name(dataset: int, replicate: int, particles: int) -> str:
    return f"d{dataset}_r{replicate}_N{particles}"


def write_jobs(out: Path) -> None:
    """The runs of the harness: the committed data set's replicates at every
    particle count and each usable data set's at the default count, one line
    each (job, data file, particles, base seed, the draws' beta), into
    out/jobs.tsv, with each data set's file beside it. A run on the committed
    data set at the default count is also its run among the usable data sets."""
    fx = oracle.read_fixed()
    out.mkdir(parents=True, exist_ok=True)
    scan = oracle.read_scan()
    seeds = oracle.usable_seeds(scan)
    plan = [(COMMITTED_SEED, rep, n) for rep in range(R_COMMITTED) for n in PARTICLES]
    plan += [(seed, rep, BAND_PARTICLES) for seed in seeds for rep in range(R_DATASETS)]
    # The harness reads the training extent (the end of week 6, in days) and the number of counts.
    lines = [f"# harness\t{oracle.TRAINING_WEEKS * oracle.STEPS_PER_WEEK}\t{fx.n0 + 1}", "job\tdata\tparticles\tbase_seed\tvalues"]
    seen = set()
    oracles: dict[int, oracle.Oracle] = {}
    for dataset, rep, n in plan:
        name = job_name(dataset, rep, n)
        if name in seen:
            continue
        seen.add(name)
        if dataset == COMMITTED_SEED:
            data, y = DATA.resolve(), oracle.read_cases(DATA)
        else:
            data, y = (out / f"cases_seed{dataset}.tsv").resolve(), scan[dataset]
            data.write_text("time\tcases\n" + "".join(f"{oracle.STEPS_PER_WEEK * (w + 1)}\t{c}\n" for w, c in enumerate(y)))
        if dataset not in oracles:
            oracles[dataset] = oracle.compute(fx, y)
        draws = beta_draws(oracles[dataset], draw_rng(dataset, rep))
        lines.append(f"{name}\t{data}\t{n}\t{base_seed(dataset, rep)}\t{csv_floats(oracle.BETA_GRID[draws])}")
    (out / "jobs.tsv").write_text("\n".join(lines) + "\n")


@dataclass
class RunStop:
    week: int
    kind: str  # equal, reweighted or fixed
    khat: float
    threshold: float
    kish_ess: float
    r_eff: float
    psis_ess: float
    reliability: str
    n_zero: int
    observed_log_score: float
    surviving_mass: float
    n_live: int
    band: np.ndarray
    log_predictive: np.ndarray
    weights: np.ndarray | None


@dataclass
class PolicyRun:
    ok: bool
    message: str
    zero_week: list[int | None]  # per draw
    stops: dict[int, RunStop]


def num(x: str) -> float:
    return math.nan if x == "NA" else float(x)


def read_run(path: Path) -> dict[str, PolicyRun]:
    """One harness file (reweighting_harness.rs, `run_text`), by policy."""
    out: dict[str, PolicyRun] = {}
    for line in path.read_text().splitlines()[1:]:
        f = line.split("\t")
        name = f[0]
        if f[1] == "failed":
            out[name] = PolicyRun(False, f[2], [], {})
        elif f[1] == "ok":
            out[name] = PolicyRun(True, "", [], {})
        elif f[1] == "draw":
            out[name].zero_week.append(None if f[3] == "NA" else round(float(f[3]) / oracle.STEPS_PER_WEEK))
        elif f[1] == "stop":
            week = round(float(f[2]) / oracle.STEPS_PER_WEEK)
            out[name].stops[week] = RunStop(
                week, f[3], num(f[4]), num(f[5]), num(f[6]), num(f[7]), num(f[8]), f[9], int(f[10]), float(f[11]), float(f[12]), int(f[13]),
                np.array([float(x) for x in f[14].split(",")]), np.array([float(x) for x in f[15].split(",")]),
                None if f[16] == "NA" else np.array([float(x) for x in f[16].split(",")]),
            )
    return out


RUN_STATUS_COLUMNS = ["dataset", "replicate", "particles", "estimator", "available", "reason"]
RUN_COLLAPSE_COLUMNS = ["dataset", "replicate", "particles", "week", "draws"]
RUN_BAND_COLUMNS = ["dataset", "replicate", "particles", "estimator", "week", "surviving_mass", "n_live", "q05", "q25", "q50", "q75", "q95"]


def collect(runs: Path) -> None:
    """measured/runs_*.tsv from the harness's files in `runs`: each
    replicate's availability per estimator, the errors of E3, E3z, E4 and
    E4_0 at each origin, the draws whose filter gave a week zero likelihood,
    and camdl's bands. E3z takes camdl's weights (the E4 run's) and each
    draw's exact predictive; E3 is E3z where no draw has a zero ratio at any
    origin; both are available where the E4 run produced weights."""
    fx = oracle.read_fixed()
    scan = oracle.read_scan()
    jobs = [ln.split("\t") for ln in (runs / "jobs.tsv").read_text().splitlines() if not ln.startswith(("#", "job\t"))]
    oracles: dict[int, oracle.Oracle] = {}
    status, errors, collapses, bands = [], [], [], []
    for job, *_ in jobs:
        m = re.fullmatch(r"d(\d+)_r(\d+)_N(\d+)", job)
        dataset, rep, n = (int(g) for g in m.groups())
        path = runs / f"{job}.tsv"
        if not path.exists():
            raise SystemExit(f"{path}: missing; rerun make reweighting-measure-runs")
        run = read_run(path)
        if dataset not in oracles:
            oracles[dataset] = oracle.compute(fx, oracle.read_cases(DATA) if dataset == COMMITTED_SEED else scan[dataset])
        o = oracles[dataset]
        draws = beta_draws(o, draw_rng(dataset, rep))
        upd = {w: o.mixture(o.posterior(w - 1), w) for w in ORIGINS}
        e4 = run["E4"]
        any_zero = e4.ok and any(z is not None and z < SCORED_ORIGINS[-1] for z in e4.zero_week)
        avail = {
            "E4": (e4.ok, e4.message),
            "E4_0": (run["E4_0"].ok, run["E4_0"].message),
            "E3z": (e4.ok, e4.message),
            "E3": (e4.ok and not any_zero, e4.message if not e4.ok else ("a draw's ratio is zero at some origin" if any_zero else "")),
        }
        for est in ("E3", "E3z", "E4", "E4_0"):
            ok, why = avail[est]
            status.append([dataset, rep, n, est, "true" if ok else "false", why or "NA"])
        if e4.ok:
            for week in sorted({z for z in e4.zero_week if z is not None}):
                collapses.append([dataset, rep, n, week, sum(z == week for z in e4.zero_week)])
        for est in ("E4", "E4_0", "E3z", "E3"):
            if not avail[est][0]:
                continue
            pr = e4 if est in ("E3z", "E3") else run[est]
            for w in ORIGINS:
                s = pr.stops[w]
                if est in ("E3z", "E3"):
                    v = s.weights if s.weights is not None else np.full(S_DRAWS, 1.0 / S_DRAWS)
                    q = v @ o.pred[draws, w - 1, :]
                else:
                    q = np.exp(s.log_predictive)
                    if abs(q.sum() - 1.0) > 1e-9:
                        raise SystemExit(f"{job} {est} week {w}: the predictive sums to {q.sum()!r}")
                    bands.append([dataset, rep, n, est, w, s.surviving_mass, s.n_live, *s.band])
                p_star = upd[w]
                unreached = (q == 0.0) & (p_star > 0.0)
                errors.append([dataset, est, n, rep, w, w - 1 - oracle.TRAINING_WEEKS, kl(p_star, q), log_score_loss(p_star, q),
                               s.kish_ess if s.kind == "reweighted" else S_DRAWS, s.khat, s.r_eff, s.psis_ess,
                               s.reliability if s.kind == "reweighted" else s.kind, s.n_zero,
                               float(p_star[unreached].sum()), kl(np.where(unreached, 0.0, p_star), q), crps_excess(p_star, q)])
    head = "Written by gen/measure.py collect from the harness runs of make reweighting-measure-runs (rust/crates/cli/src/fit/predict/reweighting_harness.rs)."
    regen = "Regenerate: make reweighting-measure-runs (from the repository root)."
    write_table(RESULTS / "runs_status.tsv", [
        "Whether each estimator produced a prediction in each replicate: dataset (its simulation seed), replicate, particles (N).",
        "E4: camdl's prediction under --parameter-update reweight; E4_0: under fixed; E3z: E4's weights on the exact per-draw predictives;",
        "E3: E3z where no draw's ratio is zero at any origin. reason: camdl's refusal, or why E3 is not defined.", head, regen],
        RUN_STATUS_COLUMNS, status)
    write_table(RESULTS / "runs_errors.tsv", [
        "Error of E3, E3z, E4 and E4_0 at each origin of each replicate in which the estimator is available.",
        "kl: KL(P*_week || P^_week) in nats over the 21 counts; log_score_loss: E_{y ~ P*_week}[-log P^_week(y)].",
        "kish_ess, khat, r_eff, psis_ess, reliability, n_zero: camdl's diagnostics of the weights (reliability is equal or fixed where the weights are not importance weights).",
        "pstar_mass_unreached: P*'s probability of the counts to which P^ gives probability 0, where kl is infinite;",
        "kl_unreached_omitted: the terms of kl over the other counts alone (not a divergence; no criterion reads it).",
        "crps_excess: E_{y ~ P*}[CRPS(P^, y)] - E_{y ~ P*}[CRPS(P*, y)] (crps_excess in gen/measure.py; no criterion reads it).",
        head, regen], ERROR_COLUMNS + ["n_zero", "pstar_mass_unreached", "kl_unreached_omitted", "crps_excess"], errors)
    write_table(RESULTS / "runs_collapses.tsv", [
        "Per replicate in which the E4 prediction succeeded: the number of draws whose filter gave the week zero likelihood.", head, regen],
        RUN_COLLAPSE_COLUMNS, collapses)
    write_table(RESULTS / "runs_bands.tsv", [
        "camdl's one-step band (the quantiles it writes) of each origin under E4 and E4_0, with the row's surviving mass and live particles.", head, regen],
        RUN_BAND_COLUMNS, bands)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="write every other file of measured/")
    s.add_argument("--bridge", type=Path, required=True, help="the reweighting_bridge example binary")
    s.add_argument("--crps-excess", action="store_true", help="also write measured/crps_excess.tsv")
    j = sub.add_parser("jobs", help="write the harness's jobs file and data files")
    j.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("collect", help="write measured/runs_*.tsv from the harness's files")
    c.add_argument("--runs", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "jobs":
        write_jobs(args.out)
    elif args.cmd == "collect":
        collect(args.runs)
    else:
        score(args.bridge, args.crps_excess)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
