"""The PGAS state-source measurement: forecasts from a PGAS fit's stored
states against the exact oracle of the 20-person SIR model.

The question and the criteria are those of
docs/dev/notes/2026-11-29-pgas-state-source-measurement.md. A forecast from
day 42 predicts the weekly reports of weeks 7-12 with nothing assimilated
after day 42. Its estimators are

- G_fit(M, R): camdl's forecast from a PGAS fit's stored states, M posterior
  draws and R forward replicates of each draw's state;
- G_filter: camdl's forecast from the same fit's draws, a bootstrap filter of
  N particles per draw through the training weeks (today's method);
- G_exact(M, R): M pairs (beta, S_42, I_42) drawn independently from the
  exact terminal posterior, run through the same restart driver with R
  replicates each: the error a correct joint sample of size M makes.

The exact answers come from the forward algorithm of gen/oracle.py: the
terminal posterior p(beta, S_42, I_42 | y_{1:6}) and the forecast predictive
P*_w(y) = sum p(beta, x_42 | y_{1:6}) p(y_w = y | x_42, beta), propagated with
no assimilation after day 42. PGAS samples beta under the model's continuous
uniform prior; the oracle integrates it on a midpoint grid of FINE_GRID
cells, and also reports the 200-point grid of gen/oracle.py so the size of
the discretization is measured.

Subcommands, each run by a make target from the repository root:

- `oracle` (make state-source-oracle): ref/state_source_oracle.tsv, the
  functionals, and ref/state_source_predictive.tsv, P*_w on both grids, for
  the committed data set (seed 33) and scanned seed 73.
- `jobs` (make state-source-measure-runs): the runs directory: each data
  set's training rows, its fit configurations, the exact pairs, and the
  harness's jobs file.
- `fits` (same target): `camdl fit run` for every fit the jobs name, each in
  its own store; a completed fit is not run again.
- `score` (make state-source-measure): measured/state_source_*.tsv from the
  harness's results and the oracle, offline.

Seeds are fixed, so every target reproduces its files byte for byte.
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402

ROOT = oracle.ROOT
REPO = ROOT.parents[2]
RESULTS = ROOT / "measured"
MODEL = ROOT / "models" / "sir20.camdl"

#: The midpoint grid of the continuous uniform prior on [0.0015, 0.3].
FINE_GRID = 2000
BETA_LO, BETA_HI = 0.0015, 0.3
FINE_BETA = BETA_LO + (np.arange(FINE_GRID) + 0.5) * (BETA_HI - BETA_LO) / FINE_GRID

#: The forecast: origin day 42 (end of week 6), weeks 7..12.
ORIGIN = 42
TARGET_WEEKS = list(range(oracle.TRAINING_WEEKS + 1, oracle.WEEKS + 1))
SUPPORT = 21

#: The data sets: the committed one, the collapsing one, and every usable one.
HEALTHY, COLLAPSING = 33, 73
#: Independent fits per data set for C3, C4, C6.
FITS_HEALTHY, FITS_COLLAPSING = 20, 10

#: The allocations (M, R) of D3, by total budget M R.
ALLOCATIONS = [
    (200, 500), (1000, 100), (2000, 50), (4000, 25),
    (200, 50), (1000, 10), (2000, 5),
    (200, 10), (1000, 2), (2000, 1),
]
#: The allocation the functionals of C3 read the predictive from, and the one
#: C4 and C5 compare at (today's draws and particles).
C3_ALLOCATION = (1000, 100)
C4_ALLOCATION = (200, 500)
FILTER_PARTICLES = [500, 5000]

#: The PGAS fit: 4 chains of 1000 retained sweeps each.
FIT_TOML = """\
# The PGAS fit of one data set of the state-source measurement
# (tests/external/reweighting_oracle/gen/state_source.py).
[model]
camdl = "{model}"

[data.observations]
cases = "{data}"

[estimate.beta]
bounds = [0.0015, 0.3]
start  = 0.1
prior  = {{ uniform = {{ lower = 0.0015, upper = 0.3 }} }}

[fixed]
gamma = 0.035
rho   = 0.9
N0    = 20
I0    = 1

[method]
algorithm = "pgas"
backend   = "chain_binomial"
chains    = 4
particles = 50
sweeps    = 1500
burn_in   = 500
thin      = 1

[config]
dt = 1.0
"""


def fmt(x: float) -> str:
    return oracle.fmt(float(x))


# ── The oracle ────────────────────────────────────────────────────────────────


def terminal(fx: oracle.Fixed, y: list[int], betas: np.ndarray, prior: np.ndarray):
    """The joint p(beta_j, x_42 | y_{1:6}) on `betas` with prior weights
    `prior`, as an array [beta, state], and P*_w for each target week."""
    sp = oracle.StateSpace(fx.n0)
    b = oracle.obs_matrix(fx.rho, fx.n0)
    joint = np.zeros((len(betas), len(sp)))
    pred = np.zeros((len(betas), len(TARGET_WEEKS), fx.n0 + 1))
    log_lik = np.zeros(len(betas))
    for j, beta in enumerate(betas):
        k = np.linalg.matrix_power(oracle.step_kernel(float(beta), fx, sp), oracle.STEPS_PER_WEEK)
        alpha = oracle.initial_distribution(fx, sp)
        ll = 0.0
        for w in range(oracle.TRAINING_WEEKS):
            jc = oracle.incidence_given_start(alpha, k, sp)
            post = jc @ b[:, y[w]]
            z = post.sum()
            ll += math.log(z)
            alpha = post / z
        log_lik[j] = ll
        joint[j] = alpha
        a = alpha
        for i, _w in enumerate(TARGET_WEEKS):
            jc = oracle.incidence_given_start(a, k, sp)
            pred[j, i] = jc.sum(axis=0) @ b
            a = jc.sum(axis=1)
    lw = np.log(prior) + log_lik
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return sp, joint * w[:, None], np.einsum("j,jwy->wy", w, pred)


def functionals_exact(sp, betas: np.ndarray, joint: np.ndarray) -> dict[str, float]:
    """The C3 functionals of the terminal posterior `joint` [beta, state]."""
    pb = joint.sum(axis=1)
    px = joint.sum(axis=0)
    s, i = sp.s.astype(float), sp.i.astype(float)
    eb, es, ei = pb @ betas, px @ s, px @ i
    vb, vs, vi = pb @ (betas - eb) ** 2, px @ (s - es) ** 2, px @ (i - ei) ** 2
    cbi = np.sum(joint * np.outer(betas - eb, i - ei))
    csi = px @ ((s - es) * (i - ei))
    return {
        "mean_beta": eb, "sd_beta": math.sqrt(vb), "mean_S": es, "mean_I": ei,
        "p_I_zero": float(px[sp.i == 0].sum()),
        "corr_beta_I": cbi / math.sqrt(vb * vi), "corr_S_I": csi / math.sqrt(vs * vi),
    }


def predictive_functionals(p: np.ndarray) -> dict[str, float]:
    """Each target week's predictive mean and P(y = 0), from P[w, y]."""
    out = {}
    ys = np.arange(p.shape[1])
    for i, w in enumerate(TARGET_WEEKS):
        out[f"mean_week{w}"] = float(p[i] @ ys)
        out[f"p0_week{w}"] = float(p[i, 0])
    return out


@functools.lru_cache(maxsize=None)
def oracle_of(seed: int, grid: str):
    fx = oracle.read_fixed()
    y = oracle.read_cases() if seed == HEALTHY else oracle.read_scan()[seed]
    if grid == "fine":
        betas, prior = FINE_BETA, np.full(FINE_GRID, 1.0 / FINE_GRID)
    else:
        betas, prior = oracle.BETA_GRID, np.full(oracle.GRID_SIZE, 1.0 / oracle.GRID_SIZE)
    sp, joint, pstar = terminal(fx, y, betas, prior)
    return sp, betas, joint, pstar


def write_oracle() -> None:
    frows, prows = [], []
    for seed in (HEALTHY, COLLAPSING):
        for grid in ("fine", "grid200"):
            sp, betas, joint, pstar = oracle_of(seed, grid)
            f = functionals_exact(sp, betas, joint) | predictive_functionals(pstar)
            frows.extend([seed, grid, k, v] for k, v in f.items())
            for i, w in enumerate(TARGET_WEEKS):
                prows.extend([seed, grid, w, yy, pstar[i, yy]] for yy in range(SUPPORT))
    head = [
        "Written by gen/state_source.py oracle from data/ and params/fixed.toml; exact, not estimated.",
        f"grid: `fine`, the midpoint rule on {FINE_GRID} cells of the continuous uniform prior on [{BETA_LO}, {BETA_HI}]",
        "(the prior PGAS samples under); `grid200`, the 200-point grid of gen/oracle.py.",
        "Forecast origin day 42; nothing assimilated after it.",
        "Regenerate: make state-source-oracle (from the repository root).",
    ]
    oracle.write_tsv(ROOT / "ref" / "state_source_oracle.tsv",
        ["The C3 functionals of p(beta, S_42, I_42 | y_{1:6}) and of the forecast predictive.", *head],
        ["seed", "grid", "functional", "value"], frows)
    oracle.write_tsv(ROOT / "ref" / "state_source_predictive.tsv",
        ["The forecast predictive P*_week(cases) from day 42.", *head],
        ["seed", "grid", "week", "cases", "probability"], prows)


# ── The runs ──────────────────────────────────────────────────────────────────


def datasets() -> list[int]:
    scan = oracle.read_scan()
    return sorted(oracle.usable_seeds(scan))


def fit_list() -> list[tuple[str, int, int]]:
    """Every fit: (name, data set seed, fit seed)."""
    fits = [(f"d{HEALTHY}_f{s}", HEALTHY, s) for s in range(1, FITS_HEALTHY + 1)]
    fits += [(f"d{COLLAPSING}_f{s}", COLLAPSING, s) for s in range(1, FITS_COLLAPSING + 1)]
    fits += [(f"d{d}_f1", d, 1) for d in datasets() if d not in (HEALTHY, COLLAPSING)]
    return fits


def write_jobs(runs: Path) -> None:
    runs.mkdir(parents=True, exist_ok=True)
    scan = oracle.read_scan()
    for d in {d for _, d, _ in fit_list()}:
        y = oracle.read_cases() if d == HEALTHY else scan[d]
        rows = "".join(f"{oracle.STEPS_PER_WEEK * (w + 1)}\t{y[w]}\n" for w in range(oracle.TRAINING_WEEKS))
        (runs / f"train_{d}.tsv").write_text("time\tcases\n" + rows)
        (runs / f"fit_{d}.toml").write_text(FIT_TOML.format(model=MODEL, data=runs / f"train_{d}.tsv"))
    # The exact pairs: for each replicate r of G_exact, 4000 iid draws of
    # (beta, S, I), beta uniform within its fine-grid cell.
    h = (BETA_HI - BETA_LO) / FINE_GRID
    for seed in (HEALTHY, COLLAPSING):
        sp, betas, joint, _ = oracle_of(seed, "fine")
        flat = joint.ravel() / joint.sum()
        for r in range(1, FITS_HEALTHY + 1):
            rng = np.random.default_rng(1000 * seed + r)
            cells = rng.choice(len(flat), size=4000, p=flat)
            j, x = np.divmod(cells, len(sp))
            beta = betas[j] - h / 2 + h * rng.random(4000)
            lines = "".join(f"{float(b)!r}\t{sp.s[k]}\t{sp.i[k]}\n" for b, k in zip(beta, x))
            (runs / f"exact_{seed}_r{r}.tsv").write_text("beta\tS\tI\n" + lines)
    jobs = []
    for name, d, s in fit_list():
        train = runs / f"train_{d}.tsv"
        run = runs / "stores" / name
        if d == HEALTHY:
            for m, r in ALLOCATIONS:
                jobs.append([f"{name}_fit_{m}x{r}", "fit", train, run, m, r, s])
            jobs.append([f"{name}_filter_200x500", "filter", train, run, 200, 500, s])
        elif d == COLLAPSING:
            jobs.append([f"{name}_fit_{C3_ALLOCATION[0]}x{C3_ALLOCATION[1]}", "fit", train, run, *C3_ALLOCATION, s])
            jobs.append([f"{name}_fit_200x500", "fit", train, run, 200, 500, s])
            jobs.append([f"{name}_filter_200x500", "filter", train, run, 200, 500, s])
        else:
            jobs.append([f"{name}_fit_200x500", "fit", train, run, 200, 500, s])
            for n in FILTER_PARTICLES:
                jobs.append([f"{name}_filter_200x{n}", "filter", train, run, 200, n, s])
    for seed in (HEALTHY, COLLAPSING):
        train = runs / f"train_{seed}.tsv"
        n_rep = FITS_HEALTHY if seed == HEALTHY else FITS_COLLAPSING
        allocs = ALLOCATIONS if seed == HEALTHY else [C3_ALLOCATION]
        for r in range(1, n_rep + 1):
            for m, rr in allocs:
                jobs.append([f"exact{seed}_r{r}_{m}x{rr}", "exact", train, runs / f"exact_{seed}_r{r}.tsv", m, rr, r])
    with (runs / "jobs.tsv").open("w") as f:
        f.write(f"# harness\t{ORIGIN}\t{SUPPORT}\t{oracle.WEEKS * oracle.STEPS_PER_WEEK - ORIGIN}\n")
        f.write("job\tkind\ttraining\tsource\tdraws\tper_draw\tseed\n")
        for j in jobs:
            f.write("\t".join(str(v) for v in j) + "\n")


def run_fits(runs: Path, camdl: str, shards: int) -> None:
    """`camdl fit run` for every fit not yet complete, `shards` at a time."""
    todo = []
    for name, d, s in fit_list():
        store = runs / "stores" / name
        if (store / "done").exists():
            continue
        todo.append((name, d, s, store))
    procs: list[tuple[subprocess.Popen, Path]] = []
    env = dict(os.environ, RAYON_NUM_THREADS="2")
    while todo or procs:
        while todo and len(procs) < shards:
            name, d, s, store = todo.pop(0)
            store.mkdir(parents=True, exist_ok=True)
            log = (store / "fit.log").open("w")
            p = subprocess.Popen(["nice", "-n", "10", camdl, "fit", "run", str(runs / f"fit_{d}.toml"), "--seed", str(s),
                                  "--store", str(store / "store"), "--progress", "none"], stdout=log, stderr=log, env=env)
            procs.append((p, store))
        p, store = procs.pop(0)
        if p.wait() != 0:
            sys.exit(f"the fit in {store} failed: see {store / 'fit.log'}")
        (store / "done").write_text("")


# ── The score ─────────────────────────────────────────────────────────────────


def read_results(runs: Path) -> dict[str, dict]:
    """Every finished job: its status, wall seconds and per-week counts."""
    out = {}
    for p in sorted(runs.glob("results/*.tsv")):
        rec: dict = {"weeks": {}}
        for line in p.read_text().splitlines():
            cells = line.split("\t")
            if cells[0] == "job":
                rec["job"] = cells[1]
            elif cells[0] == "status":
                rec["status"], rec["why"] = cells[1], cells[2] if len(cells) > 2 else ""
            elif cells[0] == "seconds":
                rec["seconds"] = float(cells[1])
            elif cells[0] == "week":
                rec["weeks"][int(cells[1])] = np.array([int(c) for c in cells[2].split(",")], dtype=float)
        out[rec["job"]] = rec
    return out


def crps_excess(counts: dict[int, np.ndarray], pstar: np.ndarray) -> float:
    """Mean over target weeks of sum_k (F^_w(k) - F*_w(k))^2."""
    e = []
    for i, w in enumerate(TARGET_WEEKS):
        c = counts[w]
        fh = np.cumsum(c) / c.sum()
        fs = np.cumsum(pstar[i])
        e.append(float(np.sum((fh - fs) ** 2)))
    return float(np.mean(e))


def fit_states(runs: Path, name: str) -> np.ndarray:
    """Every retained draw's (beta, S_42, I_42) from the fit's restart states."""
    rows = []
    for p in sorted((runs / "stores" / name / "store").rglob("restart_states.tsv")):
        lines = [ln for ln in p.read_text().splitlines() if not ln.startswith("#")]
        head = lines[0].split("\t")
        ib, i_s, ii = head.index("beta"), head.index("S"), head.index("I")
        for ln in lines[1:]:
            c = ln.split("\t")
            rows.append((float(c[ib]), int(c[i_s]), int(c[ii])))
    return np.array(rows)


def functionals_sample(states: np.ndarray) -> dict[str, float]:
    b, s, i = states[:, 0], states[:, 1], states[:, 2]
    return {
        "mean_beta": b.mean(), "sd_beta": b.std(ddof=1), "mean_S": s.mean(), "mean_I": i.mean(),
        "p_I_zero": float(np.mean(i == 0)),
        "corr_beta_I": float(np.corrcoef(b, i)[0, 1]), "corr_S_I": float(np.corrcoef(s, i)[0, 1]),
    }


def predictive_functionals_sample(counts: dict[int, np.ndarray]) -> dict[str, float]:
    out = {}
    ys = np.arange(SUPPORT)
    for w in TARGET_WEEKS:
        c = counts[w] / counts[w].sum()
        out[f"mean_week{w}"] = float(c @ ys)
        out[f"p0_week{w}"] = float(c[0])
    return out


def tv_joint(states: np.ndarray, sp, joint200: np.ndarray) -> float:
    """Total variation between the draws' (beta cell, S, I) and the oracle's,
    on the 200 cells of gen/oracle.py's grid (each grid value the centre of
    a cell of width 0.0015)."""
    j = np.clip(np.rint(states[:, 0] / oracle.GRID_STEP).astype(int) - 1, 0, oracle.GRID_SIZE - 1)
    k = np.array([sp.index[(int(s), int(i))] for s, i in zip(states[:, 1], states[:, 2])])
    emp = np.zeros_like(joint200)
    np.add.at(emp, (j, k), 1.0 / len(states))
    return 0.5 * float(np.abs(emp - joint200 / joint200.sum()).sum())


def score(runs: Path) -> None:
    res = read_results(runs)
    RESULTS.mkdir(exist_ok=True)
    pstar = {s: oracle_of(s, "fine")[3] for s in (HEALTHY, COLLAPSING)}
    rows_err = []
    for job, r in sorted(res.items()):
        if r["status"] != "ok" or not r["weeks"]:
            continue
        seed = HEALTHY if job.startswith(("d33_", "exact33")) else COLLAPSING if job.startswith(("d73_", "exact73")) else None
        if seed is None:
            continue
        rows_err.append([job, crps_excess(r["weeks"], pstar[seed]), r["seconds"]])
    err = {j: e for j, e, _ in rows_err}
    secs = {j: s for j, _, s in rows_err}
    oracle.write_tsv(RESULTS / "state_source_errors.tsv", [
        "Each forecast's error against the oracle: the mean over weeks 7-12 of sum_k (F^_w(k) - F*_w(k))^2 (CRPS excess),",
        "F* from the fine grid, and the forecast driver's wall-clock seconds. Written by gen/state_source.py score."],
        ["job", "crps_excess", "seconds"], rows_err)

    criteria = []
    # C3: functionals across independent fits, per data set.
    c3_rows = []
    for seed, n_fits in ((HEALTHY, FITS_HEALTHY), (COLLAPSING, FITS_COLLAPSING)):
        sp, betas, joint, ps = oracle_of(seed, "fine")
        exact = functionals_exact(sp, betas, joint) | predictive_functionals(ps)
        sp2, b2, j2, ps2 = oracle_of(seed, "grid200")
        coarse = functionals_exact(sp2, b2, j2) | predictive_functionals(ps2)
        per_fit: dict[str, list[float]] = {k: [] for k in exact}
        tvs = []
        m, rr = C3_ALLOCATION
        for f in range(1, n_fits + 1):
            name = f"d{seed}_f{f}"
            st = fit_states(runs, name)
            job = f"{name}_fit_{m}x{rr}"
            if job not in res or res[job]["status"] != "ok":
                continue
            fs = functionals_sample(st) | predictive_functionals_sample(res[job]["weeks"])
            for k, v in fs.items():
                per_fit[k].append(v)
            tvs.append(tv_joint(st, sp2, j2))
        n = len(per_fit["mean_beta"])
        k_tests = len(exact)
        tcrit = scipy.stats.t.ppf(1 - 0.05 / (2 * k_tests), n - 1) if n > 1 else math.inf
        worst = 0.0
        passed = n == n_fits
        for k in exact:
            v = np.array(per_fit[k])
            mean, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(n))
            z = (mean - exact[k]) / se if se > 0 else (0.0 if mean == exact[k] else math.inf)
            ok = abs(z) <= tcrit
            passed &= ok
            worst = max(worst, abs(z))
            c3_rows.append([seed, k, exact[k], coarse[k], mean, se, z, tcrit, "pass" if ok else "fail"])
        c3_rows.append([seed, "joint_tv_mean", "NA", "NA", float(np.mean(tvs)), float(np.std(tvs, ddof=1) / math.sqrt(len(tvs))), "NA", "NA", "reported"])
        criteria.append([f"C3_{seed}", "pass" if passed else "fail",
            f"{n} of {n_fits} fits; max |z| {worst:.2f} against the Bonferroni t bound {tcrit:.2f} over {k_tests} functionals"])
    oracle.write_tsv(RESULTS / "state_source_functionals.tsv", [
        "C3: each functional's oracle value (fine grid; grid200 beside it), the mean over independent fits and its standard error,",
        "z = (mean - exact) / se and the bound t_{1-0.05/(2K), n-1}. joint_tv_mean: total variation of the draws' (beta cell, S, I)",
        "against the oracle on the 200-cell grid, descriptive. Written by gen/state_source.py score."],
        ["seed", "functional", "exact", "exact_grid200", "mean_over_fits", "se", "z", "bound", "verdict"], c3_rows)

    # C4: paired fit - filter at 200 x 500 on the healthy data set.
    d = []
    for f in range(1, FITS_HEALTHY + 1):
        a, b = f"d{HEALTHY}_f{f}_fit_200x500", f"d{HEALTHY}_f{f}_filter_200x500"
        if a in err and b in err:
            d.append((err[a], err[b]))
    if len(d) == FITS_HEALTHY:
        diff = np.array([x - y for x, y in d])
        mf = float(np.mean([y for _, y in d]))
        hi = float(diff.mean() + scipy.stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / math.sqrt(len(diff)))
        criteria.append(["C4", "pass" if hi < 0.1 * mf else "fail",
            f"mean paired difference {diff.mean():.3g}, 95% upper bound {hi:.3g}, against 10% of the filter's mean error {mf:.3g} = {0.1 * mf:.3g}"])
    else:
        criteria.append(["C4", "fail", f"{len(d)} of {FITS_HEALTHY} paired forecasts available"])

    # C5: availability over every usable data set.
    avail = []
    for name, dset, _s in fit_list():
        if not name.endswith("_f1"):
            continue
        row = [dset]
        fj = f"{name}_fit_200x500"
        row.append(res.get(fj, {}).get("status", "missing"))
        for n in FILTER_PARTICLES:
            j = f"{name}_filter_200x{n}"
            rec = res.get(j)
            if rec is None:
                row += ["not_run", ""]
            else:
                row += [rec["status"], classify(rec.get("why", ""))]
        avail.append(row)
    oracle.write_tsv(RESULTS / "state_source_availability.tsv", [
        "C5: whether each usable data set's first fit gives a forecast from its stored states (200 x 500) and from a filter per",
        "draw at 500 and 5000 particles, with each filter refusal's class. Written by gen/state_source.py score."],
        ["seed", "fit_200x500", "filter_500", "filter_500_cause", "filter_5000", "filter_5000_cause"], avail)
    n_ok = sum(1 for r in avail if r[1] == "ok")
    criteria.append(["C5", "pass" if n_ok == len(avail) else "fail", f"the fit source forecasts from {n_ok} of {len(avail)} fits"])

    # C6: availability on the collapsing data set.
    ok73 = [f for f in range(1, FITS_COLLAPSING + 1) if res.get(f"d{COLLAPSING}_f{f}_fit_200x500", {}).get("status") == "ok"]
    filt73 = [f for f in range(1, FITS_COLLAPSING + 1) if res.get(f"d{COLLAPSING}_f{f}_filter_200x500", {}).get("status") == "ok"]
    criteria.append(["C6", "pass" if len(ok73) == FITS_COLLAPSING and any(c[0] == f"C3_{COLLAPSING}" and c[1] == "pass" for c in criteria) else "fail",
        f"the fit source forecasts from {len(ok73)} of {FITS_COLLAPSING} fits of seed {COLLAPSING} (the filter from {len(filt73)}); accuracy by C3_{COLLAPSING}"])

    # The allocation table and the default rule.
    alloc_rows = []
    by_alloc = {}
    for m, r in ALLOCATIONS:
        e_fit = [err.get(f"d{HEALTHY}_f{f}_fit_{m}x{r}") for f in range(1, FITS_HEALTHY + 1)]
        s_fit = [secs.get(f"d{HEALTHY}_f{f}_fit_{m}x{r}") for f in range(1, FITS_HEALTHY + 1)]
        e_ex = [err.get(f"exact{HEALTHY}_r{f}_{m}x{r}") for f in range(1, FITS_HEALTHY + 1)]
        if any(v is None for v in e_fit + e_ex):
            continue
        by_alloc[(m, r)] = (np.array(e_fit), float(np.mean(s_fit)))
        alloc_rows.append([m, r, m * r, float(np.mean(e_fit)), float(np.std(e_fit, ddof=1) / math.sqrt(len(e_fit))),
            float(np.mean(e_ex)), float(np.std(e_ex, ddof=1) / math.sqrt(len(e_ex))), float(np.mean(s_fit))])
    filt = [err.get(f"d{HEALTHY}_f{f}_filter_200x500") for f in range(1, FITS_HEALTHY + 1)]
    fsec = [secs.get(f"d{HEALTHY}_f{f}_filter_200x500") for f in range(1, FITS_HEALTHY + 1)]
    if all(v is not None for v in filt):
        alloc_rows.append(["filter_200", "500_particles", 100000, float(np.mean(filt)), float(np.std(filt, ddof=1) / math.sqrt(len(filt))), "NA", "NA", float(np.mean(fsec))])
    oracle.write_tsv(RESULTS / "state_source_allocation.tsv", [
        "D3: the fit source's error (CRPS excess) at each allocation of M draws x R replicates, over the 20 fits of seed 33, beside",
        "G_exact (M iid exact pairs, R replicates each, 20 replicates) and the filter source at 200 draws x 500 particles;",
        "seconds is the mean wall-clock of the forecast driver. Written by gen/state_source.py score."],
        ["draws", "per_draw", "budget", "fit_error", "fit_se", "exact_error", "exact_se", "seconds"], alloc_rows)
    if by_alloc:
        best = min(by_alloc, key=lambda a: by_alloc[a][0].mean())
        eb = by_alloc[best][0]
        admissible = []
        for a, (e, s) in by_alloc.items():
            dd = e - eb
            hi = dd.mean() + scipy.stats.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / math.sqrt(len(dd)) if a != best else 0.0
            if hi < 0.1 * eb.mean():
                admissible.append((s, -a[0], a))
        choice = min(admissible)[2]
        criteria.append(["default", f"{choice[0]}x{choice[1]}",
            f"the cheapest allocation whose paired error excess over the best ({best[0]}x{best[1]}, {eb.mean():.3g}) has a 95% upper bound below 10% of it"])
    oracle.write_tsv(RESULTS / "state_source_criteria.tsv", [
        "The verdict of each criterion of docs/dev/notes/2026-11-29-pgas-state-source-measurement.md, and the default allocation",
        "its rule selects. Written by gen/state_source.py score."],
        ["criterion", "verdict", "detail"], criteria)


def classify(why: str) -> str:
    """A filter refusal's class, as gh#1428 classifies them."""
    if not why:
        return ""
    if "scored -inf" in why or "collapsed" in why:
        return "zero_likelihood"
    if "particles" in why or "degenerate" in why.lower():
        return "particles_lost"
    return "other"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("oracle")
    j = sub.add_parser("jobs")
    j.add_argument("--runs", type=Path, required=True)
    f = sub.add_parser("fits")
    f.add_argument("--runs", type=Path, required=True)
    f.add_argument("--camdl", required=True)
    f.add_argument("--shards", type=int, default=4)
    s = sub.add_parser("score")
    s.add_argument("--runs", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "oracle":
        write_oracle()
    elif a.cmd == "jobs":
        write_jobs(a.runs)
    elif a.cmd == "fits":
        run_fits(a.runs, a.camdl, a.shards)
    else:
        score(a.runs)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
