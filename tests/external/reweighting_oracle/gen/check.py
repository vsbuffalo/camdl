"""Check that gen/oracle.py steps and observes as camdl does.

The oracle is only exact for camdl's model if its one-step kernel, its
weekly accumulation of incidence and its observation density are the ones
camdl runs. This script compares them against camdl itself, at fixed beta,
in four ways:

1. Simulation, state. `camdl simulate --replicates R` at beta = 0.1; the
   empirical distribution of (S, I) after k steps, for k = 1, 3, 7, 8, 14
   and 28 (7 and 14 are week boundaries; 8 is one step after one), against
   the oracle's exact distribution delta M^k, by a chi-squared test.
2. Simulation, weekly accumulation. From the same runs, the joint
   distribution of (S, I, C) at day 10, where C is the sum of the
   `flow_infection` column over days 8..10 (the infections accumulated
   since the week began), against the oracle's.
3. Simulation, observation layer. From the same runs' `--obs-dir`, the
   marginal distributions of the reports of weeks 1, 2 and 3, and the joint
   distribution of the reports of weeks 1 and 2.
4. Inference path. `camdl pfilter --save-filtering` on the committed data:
   (a) the particles at day 7, before the first resampling, are independent
   draws from the 7-step distribution, tested as in 1 at beta = 0.1 and
   beta = 0.25; (b) each particle's log weight equals the oracle's
   log Bin(y_1; C, rho) with C = S_0 - S_7; (c) over `--replicates R`
   independent filters, the mean of the likelihood estimates divided by the
   exact likelihood p(y_{1:12} | beta) is 1 within its standard error, since
   a bootstrap filter's likelihood estimate is unbiased.

Chi-squared tests pool every cell whose expected count is below 5 into one
cell (merged with the next-smallest cell if the pool is still below 5), and
have (cells - 1) degrees of freedom: no parameter is estimated from the
samples. A draw that lands in a cell the oracle gives probability zero fails
the check outright. Each test passes at p >= 0.001; the seeds are fixed, so
every number printed is reproducible.

    CAMDL=<path to camdl> uv run --quiet --with numpy==2.5.4 --with scipy==1.18.1 python gen/check.py
    # from tests/external/reweighting_oracle/, or `make check-reweighting-oracle` from the repository root
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402

ROOT = oracle.ROOT
ALPHA = 1e-3
MODEL = ROOT / "models" / "sir20.camdl"
FIXED = ROOT / "params" / "fixed.toml"
DATA = ROOT / "data" / "cases.tsv"

failures: list[str] = []


def camdl(args: list[str]) -> None:
    exe = os.environ.get("CAMDL", "camdl")
    r = subprocess.run([exe, *args], capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise SystemExit(f"camdl {' '.join(args[:1])} failed with status {r.returncode}")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def chi2_test(label: str, expected_p: dict, observed: Counter, n: int) -> None:
    """Pooled chi-squared test of `observed` counts against probabilities."""
    stray = [k for k in observed if expected_p.get(k, 0.0) <= 0.0]
    if stray:
        msg = f"{label}: {sum(observed[k] for k in stray)} draws in cells of probability zero, e.g. {stray[:3]}"
        print(f"  FAIL {msg}")
        failures.append(msg)
        return
    cells = sorted(((p * n, observed.get(k, 0)) for k, p in expected_p.items() if p > 0.0), key=lambda c: c[0])
    pooled_e, pooled_o, kept = 0.0, 0, []
    for e, o in cells:
        if e < 5.0:
            pooled_e += e
            pooled_o += o
        else:
            kept.append((e, o))
    if pooled_e > 0.0:
        if pooled_e < 5.0 and kept:
            e, o = kept.pop(0)
            pooled_e += e
            pooled_o += o
        kept.append((pooled_e, pooled_o))
    e = np.array([c[0] for c in kept])
    o = np.array([c[1] for c in kept])
    stat = float(np.sum((o - e) ** 2 / e))
    df = len(kept) - 1
    p = float(stats.chi2.sf(stat, df)) if df > 0 else 1.0
    ok = p >= ALPHA
    print(f"  {'pass' if ok else 'FAIL'} {label}: n = {n}, cells = {len(kept)}, df = {df}, chi2 = {stat:.2f}, p = {p:.4f}")
    if not ok:
        failures.append(f"{label}: p = {p:.2e}")


def state_dist(p: np.ndarray, sp: oracle.StateSpace) -> dict:
    return {sp.states[j]: float(p[j]) for j in range(len(sp)) if p[j] > 0.0}


def simulation_checks(fx: oracle.Fixed, beta: float, reps: int, seed: int, work: Path) -> None:
    sp = oracle.StateSpace(fx.n0)
    m = oracle.step_kernel(beta, fx, sp)
    b = oracle.obs_matrix(fx.rho, fx.n0)
    traj, obs_dir = work / "traj.tsv", work / "obs"
    camdl([
        "simulate", str(MODEL), "--params", str(FIXED), "--param", f"beta={beta}",
        "--replicates", str(reps), "--seed", str(seed), "--store", str(work / "store"),
        "-o", str(traj), "--obs-dir", str(obs_dir), "--progress", "none", "--parallel", "0",
    ])
    rows = read_tsv(traj)
    by_rep: dict[str, dict[int, dict[str, str]]] = {}
    for r in rows:
        by_rep.setdefault(r["replicate"], {})[int(float(r["time"]))] = r
    if len(by_rep) != reps:
        raise SystemExit(f"expected {reps} replicates in {traj}, found {len(by_rep)}")

    print(f"1. simulate, state after k steps (beta = {beta}, {reps} replicates, seed {seed})")
    p0 = oracle.initial_distribution(fx, sp)
    for k in (1, 3, 7, 8, 14, 28):
        pk = p0 @ np.linalg.matrix_power(m, k)
        obs = Counter((int(r[k]["S"]), int(r[k]["I"])) for r in by_rep.values())
        chi2_test(f"k = {k:2d}, (S, I)", state_dist(pk, sp), obs, reps)

    print("2. simulate, (S, I, C) at day 10, C = infections over days 8..10")
    p7 = p0 @ np.linalg.matrix_power(m, 7)
    joint = p7[:, None] * np.linalg.matrix_power(m, 3)
    exp_p: dict = {}
    for j, l in zip(*np.nonzero(joint)):
        key = (int(sp.s[l]), int(sp.i[l]), int(sp.s[j] - sp.s[l]))
        exp_p[key] = exp_p.get(key, 0.0) + float(joint[j, l])
    obs = Counter(
        (int(r[10]["S"]), int(r[10]["I"]), sum(int(r[d]["flow_infection"]) for d in (8, 9, 10)))
        for r in by_rep.values()
    )
    chi2_test("day 10, (S, I, C)", exp_p, obs, reps)

    print("3. simulate, weekly reports")
    k7 = np.linalg.matrix_power(m, oracle.STEPS_PER_WEEK)
    orows = read_tsv(obs_dir / "cases.tsv")
    y_by_rep: dict[str, dict[int, int]] = {}
    for r in orows:
        y_by_rep.setdefault(r["replicate"], {})[int(float(r["time"]))] = int(r["cases"])
    a = p0
    first_week_joint = None
    for w in (1, 2, 3):
        jw = oracle.incidence_given_start(a, k7, sp)
        py = jw.sum(axis=0) @ b
        obs = Counter(y[7 * w] for y in y_by_rep.values())
        chi2_test(f"week {w} report", {y: float(py[y]) for y in range(fx.n0 + 1)}, obs, reps)
        if w == 1:
            first_week_joint = jw
        a = jw.sum(axis=1)
    exp_p = {}
    for y1 in range(fx.n0 + 1):
        after = first_week_joint @ b[:, y1]
        py2 = oracle.incidence_given_start(after, k7, sp).sum(axis=0) @ b
        for y2 in range(fx.n0 + 1):
            exp_p[(y1, y2)] = float(py2[y2])
    obs = Counter((y[7], y[14]) for y in y_by_rep.values())
    chi2_test("weeks 1 and 2 reports, joint", exp_p, obs, reps)


def filter_checks(fx: oracle.Fixed, betas: list[float], particles: int, lik_particles: int, lik_reps: int, seed: int, work: Path) -> None:
    sp = oracle.StateSpace(fx.n0)
    b = oracle.obs_matrix(fx.rho, fx.n0)
    y = oracle.read_cases(DATA)
    print(f"4. pfilter on data/cases.tsv (seed {seed})")
    for beta in betas:
        m = oracle.step_kernel(beta, fx, sp)
        filt = work / f"filt_{beta}.tsv"
        camdl([
            "pfilter", str(MODEL), "--params", str(FIXED), "--param", f"beta={beta}",
            "--data", str(DATA), "--particles", str(particles), "--seed", str(seed),
            "--save-filtering", str(filt), "--no-store", "--progress", "none",
        ])
        day7 = [r for r in read_tsv(filt) if int(float(r["time"])) == 7]
        p7 = oracle.initial_distribution(fx, sp) @ np.linalg.matrix_power(m, 7)
        obs = Counter((int(r["S"]), int(r["I"])) for r in day7)
        chi2_test(f"(a) beta = {beta}, (S, I) at day 7 before resampling", state_dist(p7, sp), obs, len(day7))
        worst = 0.0
        for r in day7:
            c = fx.n0 - fx.i0 - int(r["S"])
            exact = math.log(b[c, y[0]]) if b[c, y[0]] > 0.0 else -math.inf
            got = float(r["log_weight"])
            if math.isinf(exact) or math.isinf(got):
                if exact != got:
                    worst = math.inf
            else:
                worst = max(worst, abs(got - exact))
        ok = worst < 1e-5
        print(f"  {'pass' if ok else 'FAIL'} (b) beta = {beta}, day-7 log weights against log Bin(y_1; C, rho): max |difference| = {worst:.2e} over {len(day7)} particles")
        if not ok:
            failures.append(f"log weights at beta = {beta}: max difference {worst}")

        out = work / f"ll_{beta}.tsv"
        camdl([
            "pfilter", str(MODEL), "--params", str(FIXED), "--param", f"beta={beta}",
            "--data", str(DATA), "--particles", str(lik_particles), "--seed", str(seed),
            "--replicates", str(lik_reps), "-o", str(out), "--no-store", "--progress", "none",
        ])
        lls = read_loglik(out)
        exact = float(np.sum(oracle.forward(beta, fx, sp, b, y).log_increment))
        ratio = np.exp(np.array(lls) - exact)
        mean, se = float(ratio.mean()), float(ratio.std(ddof=1) / math.sqrt(len(ratio)))
        z = (mean - 1.0) / se
        p = float(2 * stats.norm.sf(abs(z)))
        ok = p >= ALPHA
        print(f"  {'pass' if ok else 'FAIL'} (c) beta = {beta}, exact log p(y_1:12) = {exact:.4f}; {len(lls)} filters of {lik_particles} particles: mean likelihood ratio = {mean:.4f} (se {se:.4f}), z = {z:.2f}, p = {p:.4f}")
        if not ok:
            failures.append(f"likelihood ratio at beta = {beta}: p = {p:.2e}")


def read_loglik(path: Path) -> list[float]:
    vals = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        try:
            vals.append(float(fields[-1]))
        except ValueError:
            continue  # a header row
    return vals


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replicates", type=int, default=4000, help="camdl simulate replicates (check 1-3)")
    ap.add_argument("--particles", type=int, default=100000, help="particles for check 4(a)-(b)")
    ap.add_argument("--lik-particles", type=int, default=1000, help="particles per filter for check 4(c)")
    ap.add_argument("--lik-replicates", type=int, default=400, help="filters for check 4(c)")
    args = ap.parse_args(argv)
    fx = oracle.read_fixed()
    with tempfile.TemporaryDirectory(prefix="reweighting-oracle-") as tmp:
        work = Path(tmp)
        simulation_checks(fx, 0.1, args.replicates, 20261128, work)
        filter_checks(fx, [0.1, 0.25], args.particles, args.lik_particles, args.lik_replicates, 20261128, work)
    if failures:
        print(f"\n{len(failures)} check(s) failed:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("\nall checks pass")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
