"""The reweighting measurement: estimators E0 to E3 against the oracle.

The question, and the estimators, are those of "The reweighting
measurement" in docs/dev/proposals/2026-11-28-prediction-requests.md. Each
replicate draws S = 200 values of beta from the exact training posterior
p(beta | y_{1:6}) on the oracle's grid, so no MCMC error enters. At origin w
(predicting week w after weeks 1..w-1, w = 7..12) an estimator gives the
predictive distribution

    P^_w(y) = sum_m v_m p(y_w = y | y_{1:w-1}, beta_m),

a mixture of the draws' exact predictives (gen/oracle.py) with draw weights
v_m. The estimators differ only in v:

- E0: equal weights, 1/S.
- E1: the exact importance ratios p(y_{7:w-1} | y_{1:6}, beta_m), from the
  oracle's log-likelihood increments, normalised without smoothing
  (camdl's `score::psis::normalised_weights`).
- E2: the same ratios Pareto-smoothed by camdl's port of loo's psis()
  (`score::importance::ImportanceWeights`).
- E3: the ratios estimated by `camdl pfilter` at beta_m with N particles,
  the sum of its log-likelihood increments at the stops of weeks 7..w-1,
  Pareto-smoothed as in E2.

A draw's filter can collapse: every particle scores -inf at some week, so
its likelihood estimate is 0, although the exact likelihood is positive at
every grid value. The proposal makes such a prediction fail, so E3 is
defined at an origin only where no draw's filter collapsed before it. E3z
is E3 with a collapsed draw given weight zero from the week of its
collapse on, the realised value of the unbiased estimate, smoothed by
camdl's psis() at r_eff = 1 (the bridge's `zeros` request); where nothing
collapsed it equals E3. Neither is defined in a replicate in which some
draw's filter collapsed on the training weeks, whose ratio is 0/0.

At origin 7 no week after the training weeks has been assimilated, every
estimator has equal weights, and all coincide.

The error of P^_w is KL(P*_w || P^_w) over the 21 counts, P*_w the exact
updated predictive; beside it is the expected log-score loss
E_{y ~ P*_w}[-log P^_w(y)], which exceeds the KL by the entropy of P*_w, the
same for every estimator. A replicate's error is its mean over the origins
after the first (weeks 8..12).

camdl's weights and weighted quantiles are computed by the Rust example
`reweighting_bridge` of the score crate, so the measured PSIS is camdl's
code, not a reimplementation; this script sends it requests on standard
input and reads its answers (`--bridge`).

Subcommands, each run by a make target from the repository root:

- `filter-runs` (make reweighting-measure-filter-runs): runs `camdl
  pfilter` once per draw, replicate and particle count on data/cases.tsv
  and writes measured/filter_increments.tsv. Needs `CAMDL`.
- `score` (make reweighting-measure): everything else, offline, from the
  oracle, ref/, data/ and measured/filter_increments.tsv.

Seeds are fixed (see `draw_rng`, `filter_seed`, `band_rng`), so both
reproduce their files byte for byte.

    uv run --quiet --with numpy==2.5.4 python gen/measure.py score --bridge <path>
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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


def filter_seed(dataset: int, replicate: int, draw: int) -> int:
    """The `camdl pfilter --seed` of one draw's filter, below 2^63. The same at
    every particle count, so the counts are compared on common seeds."""
    state = np.random.SeedSequence([dataset, replicate, draw, 1]).generate_state(1, np.uint64)[0]
    return int(state >> np.uint64(1))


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
    """camdl's weights of each vector of log ratios. A vector with a ratio
    of zero (log -inf) is refused by `ImportanceWeights`, so it goes to the
    bridge's `zeros` request, which smooths it with camdl's psis() at
    r_eff = 1."""
    keys = list(log_ratios)
    kind = lambda x: "zeros" if np.isneginf(x).any() else "weights"  # noqa: E731
    answers = run_bridge(bridge, [f"{kind(log_ratios[k])}\t{i}\t{csv_floats(log_ratios[k])}" for i, k in enumerate(keys)])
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
        "Written by gen/measure.py score from the oracle (gen/oracle.py), data/, ref/ and measured/filter_increments.tsv.",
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


# ── camdl pfilter ─────────────────────────────────────────────────────────

INCREMENT_COLUMNS = ["particles", "replicate", "draw", "beta_index", "seed", "collapse_week", *[f"inc_week{w}" for w in range(1, oracle.WEEKS + 1)], "message"]

#: A failed filter's message names the 0-based stop where every particle
#: scored -inf ("at observation 8") or the swarm degenerated ("at obs_window 4").
COLLAPSE_AT = re.compile(r"at (?:observation|obs_window) (\d+)")


def run_pfilter(camdl: str, beta: float, particles: int, seed: int, data: Path, work: Path) -> tuple[list[str] | None, str]:
    """One filter at `beta` on `data`: (the ll_increment column of its
    --trace as written, "") or (None, camdl's error line)."""
    trace = work / f"trace_{particles}_{seed}_{data.stem}.tsv"
    r = subprocess.run([
        camdl, "pfilter", str(MODEL), "--params", str(FIXED), "--param", f"beta={beta!r}",
        "--data", str(data), "--particles", str(particles), "--seed", str(seed),
        "--trace", str(trace), "--no-store", "--progress", "none",
    ], capture_output=True, text=True)
    if r.returncode != 0:
        return None, next((ln for ln in r.stderr.splitlines() if "error:" in ln or "error " in ln[:16]), f"status {r.returncode}").replace("\t", " ")
    with trace.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    trace.unlink()
    return [x["ll_increment"] for x in rows], ""


def truncated_data(work: Path, weeks: int) -> Path:
    """data/cases.tsv cut after `weeks` weeks."""
    path = work / f"cases_through_week{weeks}.tsv"
    if not path.exists():
        lines = DATA.read_text().splitlines()
        path.write_text("\n".join(lines[: weeks + 1]) + "\n")
    return path


def filter_draw(camdl: str, beta: float, particles: int, seed: int, work: Path) -> tuple[int | None, list[str], str]:
    """The increments of one draw's filter on data/cases.tsv: (None, the 12
    increments, "") when it completes. When it fails, camdl writes no trace,
    so the filter is rerun with the same seed on the first j weeks, which it
    steps through with the same random numbers (checked by `prefix_check`),
    for j decreasing from the stop camdl names until a run completes. Its
    collapse week is k = j + 1, the first week no run through which
    completes; the result is (k, the increments of weeks 1..k-1, then "-inf",
    then "NA", camdl's message for the full run).

    camdl names the stop in two ways: "every live particle scored -inf at
    observation i" (0-based), or "degeneracy (EssCollapsed …) at obs_window
    i", which is raised a window after the swarm's estimate became 0, so the
    stop it names is only where the search starts."""
    full, message = run_pfilter(camdl, beta, particles, seed, DATA, work)
    if full is not None:
        if len(full) != oracle.WEEKS:
            raise SystemExit(f"pfilter --trace at beta = {beta}: {len(full)} stops")
        return None, full, ""
    m = COLLAPSE_AT.search(message)
    if m is None:
        raise SystemExit(f"pfilter at beta = {beta}, N = {particles}, seed {seed} failed without naming a stop: {message}")
    j = min(int(m.group(1)), oracle.WEEKS - 1)
    while j > 0:
        before, _ = run_pfilter(camdl, beta, particles, seed, truncated_data(work, j), work)
        if before is not None:
            if len(before) != j:
                raise SystemExit(f"pfilter at beta = {beta}, N = {particles}, seed {seed}: {len(before)} stops through week {j}")
            break
        j -= 1
    else:
        before = []
    k = j + 1
    return k, [*before, "-inf", *["NA"] * (oracle.WEEKS - k)], message


def prefix_check(camdl: str, o: oracle.Oracle, work: Path, n_draws: int = 20) -> None:
    """The rerun of `filter_draw` is the same filter: on draws whose filter
    completes, the increments of weeks 1..8 equal those of a run on weeks
    1..8 alone, to every digit written."""
    draws = beta_draws(o, draw_rng(COMMITTED_SEED, 0))
    checked = 0
    for m, b in enumerate(draws):
        seed = filter_seed(COMMITTED_SEED, 0, m)
        full, _ = run_pfilter(camdl, float(oracle.BETA_GRID[b]), 500, seed, DATA, work)
        if full is None:
            continue
        cut, msg = run_pfilter(camdl, float(oracle.BETA_GRID[b]), 500, seed, truncated_data(work, 8), work)
        if cut != full[:8]:
            raise SystemExit(f"prefix check: beta = {oracle.BETA_GRID[b]}, seed {seed}: {full[:8]} against {cut} {msg}")
        checked += 1
        if checked == n_draws:
            return
    raise SystemExit(f"prefix check: only {checked} of the draws completed")


def filter_runs(camdl: str, jobs: int) -> None:
    fx = oracle.read_fixed()
    o = oracle.compute(fx, oracle.read_cases(DATA))
    tasks = []
    for rep in range(R_COMMITTED):
        draws = beta_draws(o, draw_rng(COMMITTED_SEED, rep))
        for n in PARTICLES:
            for m, b in enumerate(draws):
                tasks.append((n, rep, m, int(b), filter_seed(COMMITTED_SEED, rep, m)))
    # Each finished (particle count, replicate) is kept in a cache directory,
    # so an interrupted run resumes where it stopped; the cache is deleted
    # once the table is written.
    cache = RESULTS / "filter_runs.partial"
    cache.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[int, int], list] = {}
    for t in tasks:
        groups.setdefault((t[0], t[1]), []).append(t)

    def cached(key: tuple[int, int]) -> Path:
        return cache / f"N{key[0]}_r{key[1]}.tsv"

    with tempfile.TemporaryDirectory(prefix="reweighting-measure-") as tmp:
        work = Path(tmp)
        prefix_check(camdl, o, work)

        def one(t):
            n, rep, m, b, seed = t
            k, incs, msg = filter_draw(camdl, float(oracle.BETA_GRID[b]), n, seed, work)
            return [n, rep, m, b + 1, seed, "NA" if k is None else k, *incs, msg or "NA"]

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for key, group in groups.items():
                if cached(key).exists():
                    continue
                rows_of_group = list(pool.map(one, group))
                part = cached(key).with_suffix(".tmp")
                part.write_text("".join("\t".join(str(c) for c in r) + "\n" for r in rows_of_group))
                part.rename(cached(key))
    rows = [ln.split("\t") for key in groups for ln in cached(key).read_text().splitlines()]
    header = [
        "Per draw: camdl pfilter's log-likelihood increment at each weekly stop, as its --trace writes it (4 decimals).",
        f"Written by gen/measure.py filter-runs: data/cases.tsv (seed {COMMITTED_SEED}), {R_COMMITTED} replicates x {S_DRAWS} draws of beta from the exact p(beta | y_1:6),",
        f"particle counts {', '.join(map(str, PARTICLES))}; draw m of replicate r is filtered with the same seed at every count.",
        "beta_index: j of beta = 0.0015 j. collapse_week: NA, or the week at which every particle scored -inf (the filter's estimate is 0);",
        "its increment is -inf and later ones NA; the earlier ones are from a rerun on the weeks before it with the same seed. message: camdl's error line.",
        "Regenerate: make reweighting-measure-filter-runs (from the repository root).",
    ]
    lines = [f"# {h}" for h in header] + ["\t".join(INCREMENT_COLUMNS)]
    lines += ["\t".join(str(c) for c in r) for r in rows]
    (RESULTS / "filter_increments.tsv").write_text("\n".join(lines) + "\n")
    for key in groups:
        cached(key).unlink()
    cache.rmdir()


@dataclass
class FilteredDraw:
    beta_index: int  # 1-based
    collapse_week: int | None
    increments: np.ndarray  # [week 1..12]; -inf at the collapse week, NaN after


def read_increments(path: Path) -> dict[tuple[int, int], list[FilteredDraw]]:
    """By (particles, replicate): the draws in order."""
    with path.open() as f:
        rows = list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"))
    out: dict[tuple[int, int], list] = {}
    for r in rows:
        incs = np.array([math.nan if r[f"inc_week{w}"] == "NA" else float(r[f"inc_week{w}"]) for w in range(1, oracle.WEEKS + 1)])
        k = None if r["collapse_week"] == "NA" else int(r["collapse_week"])
        out.setdefault((int(r["particles"]), int(r["replicate"])), []).append((int(r["draw"]), FilteredDraw(int(r["beta_index"]), k, incs)))
    return {key: [d for _, d in sorted(v, key=lambda x: x[0])] for key, v in out.items()}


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


def mean_se(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else math.nan


def replicate_error(rows: list[ErrorRow], attr: str = "kl") -> float:
    return float(np.mean([getattr(r, attr) for r in rows if r.week in SCORED_ORIGINS]))


def score(bridge: Path) -> None:
    fx = oracle.read_fixed()
    RESULTS.mkdir(exist_ok=True)

    # The committed data set: E0 to E3.
    o = oracle.compute(fx, oracle.read_cases(DATA))
    upd = {w: o.mixture(o.posterior(w - 1), w) for w in ORIGINS}
    incs = read_increments(RESULTS / "filter_increments.tsv")
    draws_of = {rep: beta_draws(o, draw_rng(COMMITTED_SEED, rep)) for rep in range(R_COMMITTED)}
    lr: dict[tuple, np.ndarray] = {}
    for rep, draws in draws_of.items():
        for w in SCORED_ORIGINS:
            lr[("exact", rep, w)] = exact_log_ratios(o, draws, w)
        for n in PARTICLES:
            per_draw = incs[(n, rep)]
            if [d.beta_index - 1 for d in per_draw] != list(draws):
                raise SystemExit(f"measured/filter_increments.tsv: replicate {rep}, N = {n}: draws differ from draw_rng's")
            if any(d.collapse_week is not None and d.collapse_week <= oracle.TRAINING_WEEKS for d in per_draw):
                continue  # a filter that collapsed on the training weeks defines no ratio
            inc = np.array([d.increments for d in per_draw])
            inc = np.where(np.isnan(inc), 0.0, inc)  # the weeks after a collapse add nothing to its -inf
            for w in SCORED_ORIGINS:
                x = inc[:, oracle.TRAINING_WEEKS : w - 1].sum(axis=1)  # -inf for a draw collapsed before week w
                lr[("filter", n, rep, w)] = x
    sm = smooth_all(bridge, lr)
    committed: list[ErrorRow] = []
    for rep, draws in draws_of.items():
        exact = {w: sm[("exact", rep, w)] for w in SCORED_ORIGINS}
        filtered = []
        for n in PARTICLES:
            z = {w: sm.get(("filter", n, rep, w)) for w in SCORED_ORIGINS}
            strict = {w: (s if s is not None and not s.reliability.startswith("with_zero_weights") else None) for w, s in z.items()}
            filtered += [("E3", n, strict), ("E3z", n, z)]
        committed.extend(estimator_rows(COMMITTED_SEED, o, upd, rep, draws, exact, filtered))
    write_table(
        RESULTS / "committed_errors.tsv",
        provenance(f"Error of each estimator at each origin and replicate, committed data set (seed {COMMITTED_SEED}), {R_COMMITTED} replicates.",
                   ["particles: the filter's particle count (E3, E3z), NA otherwise. kish_ess: 1 / sum of squared draw weights. khat, r_eff, psis_ess, reliability: camdl's PSIS diagnostics.",
                    "E3: defined at an origin only if no draw's filter collapsed before it, as the proposal requires. E3z: a collapsed draw gets weight zero there (camdl's psis() at r_eff = 1).",
                    "Neither is defined in a replicate where some draw's filter collapsed on the training weeks."]),
        ERROR_COLUMNS, [error_cells(r) for r in committed],
    )
    collapse_rows = []
    for n in PARTICLES:
        all_draws = [d for rep in range(R_COMMITTED) for d in incs[(n, rep)]]
        weeks = sorted({d.collapse_week for d in all_draws if d.collapse_week is not None})
        for k in weeks:
            c = sum(d.collapse_week == k for d in all_draws)
            reps = sum(any(d.collapse_week == k for d in incs[(n, rep)]) for rep in range(R_COMMITTED))
            collapse_rows.append([n, k, c, c / len(all_draws), reps])
        any_reps = sum(any(d.collapse_week is not None for d in incs[(n, rep)]) for rep in range(R_COMMITTED))
        collapse_rows.append([n, "any", sum(d.collapse_week is not None for d in all_draws), float(np.mean([d.collapse_week is not None for d in all_draws])), any_reps])
    write_table(
        RESULTS / "committed_collapses.tsv",
        provenance(f"Draws whose camdl pfilter collapsed (every particle scored -inf, so the likelihood estimate is 0), committed data set, {R_COMMITTED} replicates x {S_DRAWS} draws per particle count.",
                   ["collapse_week: the week it collapsed at, or any. draws, fraction: how many draws, of all replicates' draws. replicates: how many replicates have at least one such draw."]),
        ["particles", "collapse_week", "draws", "fraction_of_draws", "replicates"],
        collapse_rows,
    )

    # Summaries of the committed data set.
    def by(est: str, n: int | None) -> dict[int, list[ErrorRow]]:
        out: dict[int, list[ErrorRow]] = {}
        for r in committed:
            if r.estimator == est and r.particles == n:
                out.setdefault(r.replicate, []).append(r)
        return out

    variants = [("E0", None), ("E1", None), ("E2", None)] + [(e, n) for n in PARTICLES for e in ("E3", "E3z")]
    per_rep = {v: by(*v) for v in variants}
    summary = []
    for est, n in variants:
        # A replicate counts only where the estimator is defined at every scored origin.
        reps = {k: v for k, v in per_rep[(est, n)].items() if {r.week for r in v} >= set(SCORED_ORIGINS)}
        keys = sorted(reps)
        if not keys:
            summary.append([est, "NA" if n is None else n, 0, *["NA"] * 8])
            continue
        err = np.array([replicate_error(reps[k]) for k in keys])
        loss = np.array([replicate_error(reps[k], "log_score_loss") for k in keys])
        d0 = err - np.array([replicate_error(per_rep[("E0", None)][k]) for k in keys])
        d2 = err - np.array([replicate_error(per_rep[("E2", None)][k]) for k in keys])
        m, s = mean_se(err)
        lm, ls = mean_se(loss)
        a, b = mean_se(d0)
        c, d = mean_se(d2)
        summary.append([est, "NA" if n is None else n, len(keys), m, s, lm, ls, a, b, c, d])
    exact_kl = float(np.mean([kl(upd[w], o.mixture(o.posterior(oracle.TRAINING_WEEKS), w)) for w in SCORED_ORIGINS]))
    write_table(
        RESULTS / "committed_summary.tsv",
        provenance(f"Each estimator's error on the committed data set (seed {COMMITTED_SEED}): a replicate's mean over weeks {SCORED_ORIGINS[0]}-{SCORED_ORIGINS[-1]}, then mean and standard error across replicates.",
                   [f"minus_E0, minus_E2: the paired difference of the replicate's error from E0's or E2's, mean and standard error. The exact frozen predictive's error is {fmt6(exact_kl)} nats."]),
        ["estimator", "particles", "replicates", "kl_mean", "kl_se", "log_score_loss_mean", "log_score_loss_se", "minus_E0_mean", "minus_E0_se", "minus_E2_mean", "minus_E2_se"],
        summary,
    )
    by_origin = []
    for est, n in variants:
        reps = per_rep[(est, n)]
        for w in ORIGINS:
            x = np.array([r.kl for k in sorted(reps) for r in reps[k] if r.week == w])
            m, s = mean_se(x)
            by_origin.append([est, "NA" if n is None else n, w, len(x), m, s, kl(upd[w], o.mixture(o.posterior(oracle.TRAINING_WEEKS), w))])
    write_table(
        RESULTS / "committed_by_origin.tsv",
        provenance(f"Each estimator's error at each origin on the committed data set (seed {COMMITTED_SEED}), mean and standard error across replicates.",
                   ["kl_frozen_exact: KL(P* || the exact frozen predictive), the limit of E0 as S grows."]),
        ["estimator", "particles", "week", "replicates", "kl_mean", "kl_se", "kl_frozen_exact"],
        by_origin,
    )
    diag = []
    for est, n in variants[2:]:
        rows = [r for k in per_rep[(est, n)].values() for r in k if r.week in SCORED_ORIGINS]
        if not rows:
            diag.append([est, "NA" if n is None else n, 0, *["NA"] * 9])
            continue
        kh = np.array([r.khat for r in rows])
        diag.append([
            est, "NA" if n is None else n, len(rows),
            float(np.nanmedian(kh)) if np.isfinite(kh).any() else math.nan,
            float(np.mean(np.isnan(kh))),
            float(np.mean([r.reliability.find("khat_above_threshold") >= 0 for r in rows])),
            float(np.mean([r.reliability == "reliable" for r in rows])),
            *np.quantile([r.kish_ess for r in rows], [0.1, 0.5, 0.9]),
            float(np.median([r.r_eff for r in rows])),
            float(np.median([r.psis_ess for r in rows])),
        ])
    write_table(
        RESULTS / "committed_diagnostics.tsv",
        provenance(f"camdl's PSIS diagnostics of E2, E3 and E3z on the committed data set, over replicates and weeks {SCORED_ORIGINS[0]}-{SCORED_ORIGINS[-1]}.",
                   ["threshold at S = 200: 1 - 1/log10(200) = 0.5654. kish_ess_q10/q50/q90: quantiles of 1 / sum of squared weights."]),
        ["estimator", "particles", "weight_sets", "khat_median", "khat_not_estimable_fraction", "khat_above_threshold_fraction", "reliable_fraction", "kish_ess_q10", "kish_ess_q50", "kish_ess_q90", "r_eff_median", "psis_ess_median"],
        diag,
    )

    # Band widths on the committed data set.
    band_requests, band_keys, band_rows = [], [], []
    for rep, draws in draws_of.items():
        rng = band_rng(COMMITTED_SEED, rep)
        for w in ORIGINS:
            pred = o.pred[draws, w - 1, :]
            counts = np.array([rng.multinomial(BAND_SAMPLES_PER_DRAW, p / p.sum()) for p in pred])
            groups = ";".join(",".join(f"{y}:{c}" for y, c in enumerate(row) if c > 0) for row in counts)
            eq = np.full(S_DRAWS, 1.0 / S_DRAWS)
            ests = [("E0", eq), ("E1", eq if w == ORIGINS[0] else sm[("exact", rep, w)].raw), ("E2", eq if w == ORIGINS[0] else sm[("exact", rep, w)].smoothed)]
            z = sm.get(("filter", BAND_PARTICLES, rep, w))
            if w == ORIGINS[0] or z is not None:
                ests.append(("E3z", eq if w == ORIGINS[0] else z.smoothed))
            for est, v in ests:
                band_keys.append((rep, w, est, v, counts))
                band_requests.append(f"quantiles\t{len(band_requests)}\t{csv_floats(LEVELS)}\t{csv_floats(v)}\t{groups}")
    answers = run_bridge(bridge, band_requests)
    values = np.arange(fx.n0 + 1)
    widths: dict[tuple[str, str, int], list[tuple[float, float]]] = {}
    for (rep, w, est, v, counts), a in zip(band_keys, answers):
        q7 = [float(x) for x in a[1].split(",")]
        # The plotting-position rule on the same weighted samples: each count's
        # weight is the sum over draws of v_m times its share of the draw's samples.
        cw = (v[:, None] * counts / BAND_SAMPLES_PER_DRAW).sum(axis=0)
        qh = [hazen_quantile(values, cw, p) for p in LEVELS]
        for rule, q in (("type7_weighted", q7), ("plotting_position", qh)):
            widths.setdefault((est, rule, w), []).append((q[3] - q[0], q[2] - q[1]))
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
                   [f"Each draw is represented by {BAND_SAMPLES_PER_DRAW} samples from its exact predictive, each of weight v_m / {BAND_SAMPLES_PER_DRAW}; E3z at N = {BAND_PARTICLES}.",
                    "rule type7_weighted: camdl's weighted type-7 quantile (score::weighted::WeightedSample::quantile); plotting_position: gen/measure.py hazen_quantile.",
                    "exact_*_inverse_cdf: the interval of P* by its inverse distribution function; exact_*_plotting_position: hazen_quantile applied to P* itself."]),
        ["estimator", "rule", "week", "replicates", "width90_mean", "width90_se", "width50_mean", "width50_se", "exact_width90_inverse_cdf", "exact_width90_plotting_position", "exact_width50_inverse_cdf", "exact_width50_plotting_position"],
        band_rows,
    )

    # The usable data sets: E0 to E2.
    scan = oracle.read_scan()
    seeds = oracle.usable_seeds(scan)
    lr = {}
    oracles = {}
    for seed in seeds:
        od = oracle.compute(fx, scan[seed])
        oracles[seed] = od
        for rep in range(R_DATASETS):
            draws = beta_draws(od, draw_rng(seed, rep))
            for w in SCORED_ORIGINS:
                lr[(seed, rep, w)] = exact_log_ratios(od, draws, w)
    sm_d = smooth_all(bridge, lr)
    ds_rows: list[ErrorRow] = []
    for seed in seeds:
        od = oracles[seed]
        upd_d = {w: od.mixture(od.posterior(w - 1), w) for w in ORIGINS}
        for rep in range(R_DATASETS):
            draws = beta_draws(od, draw_rng(seed, rep))
            ds_rows.extend(estimator_rows(seed, od, upd_d, rep, draws, {w: sm_d[(seed, rep, w)] for w in SCORED_ORIGINS}, {}))
    write_table(
        RESULTS / "datasets_errors.tsv",
        provenance(f"Error of E0, E1 and E2 at each origin and replicate, for each of the {len(seeds)} usable scanned data sets, {R_DATASETS} replicates each.",
                   ["dataset: the data set's simulation seed (data/scan_cases.tsv)."]),
        ERROR_COLUMNS, [error_cells(r) for r in ds_rows],
    )
    per_ds: dict[tuple[str, int], float] = {}
    for est in ("E0", "E1", "E2"):
        for seed in seeds:
            rows = [r for r in ds_rows if r.dataset == seed and r.estimator == est]
            per_ds[(est, seed)] = float(np.mean([replicate_error([r for r in rows if r.replicate == k]) for k in range(R_DATASETS)]))
    info = {}
    for r in csv.DictReader((ln for ln in (ROOT / "ref" / "datasets_summary.tsv").open() if not ln.startswith("#")), delimiter="\t"):
        info[int(r["seed"])] = r
    write_table(
        RESULTS / "datasets_by_seed.tsv",
        provenance("Each usable data set's error under E0, E1 and E2: the mean over replicates and weeks 8-12.",
                   ["kl_updated_frozen: the exact frozen predictive's error, the mean over weeks 8-12 of KL(updated || frozen) (ref/datasets_summary.tsv)."]),
        ["dataset", "kl_updated_frozen", "kish_fraction_week12", "E0", "E1", "E2", "E1_minus_E0", "E2_minus_E0", "E2_minus_E1"],
        [[s, float(info[s]["mean_kl_updated_frozen_after_first"]), float(info[s]["kish_fraction_week12"]), per_ds[("E0", s)], per_ds[("E1", s)], per_ds[("E2", s)],
          per_ds[("E1", s)] - per_ds[("E0", s)], per_ds[("E2", s)] - per_ds[("E0", s)], per_ds[("E2", s)] - per_ds[("E1", s)]] for s in seeds],
    )
    ds_summary = []
    e0 = np.array([per_ds[("E0", s)] for s in seeds])
    for est in ("E0", "E1", "E2"):
        e = np.array([per_ds[(est, s)] for s in seeds])
        m, se = mean_se(e)
        dm, dse = mean_se(e - e0)
        ds_summary.append([est, len(seeds), m, se, dm, dse, dm - 1.96 * dse, dm + 1.96 * dse, float(np.mean(e - e0 < 0))])
    write_table(
        RESULTS / "datasets_summary.tsv",
        provenance(f"E0, E1 and E2 across the {len(seeds)} usable data sets: each data set's error (datasets_by_seed.tsv), mean and standard error across data sets.",
                   ["minus_E0: the paired difference from E0, with its 95% interval (mean +/- 1.96 se); fraction_below_E0: the share of data sets where the estimator's error is below E0's."]),
        ["estimator", "datasets", "kl_mean", "kl_se", "minus_E0_mean", "minus_E0_se", "minus_E0_lo95", "minus_E0_hi95", "fraction_below_E0"],
        ds_summary,
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("filter-runs", help="run camdl pfilter for E3 and write measured/filter_increments.tsv")
    f.add_argument("--jobs", type=int, default=int(os.environ.get("RW_JOBS", "6")), help="concurrent pfilter processes")
    s = sub.add_parser("score", help="write every other file of measured/")
    s.add_argument("--bridge", type=Path, required=True, help="the reweighting_bridge example binary")
    args = ap.parse_args(argv)
    if args.cmd == "filter-runs":
        filter_runs(os.environ.get("CAMDL", "camdl"), args.jobs)
    else:
        score(args.bridge)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
