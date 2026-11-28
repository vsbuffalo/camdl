"""Exact posterior and predictive distributions of the reweighting oracle.

The model is ../models/sir20.camdl: a closed chain-binomial SIR epidemic in a
population of N = 20, one-day steps, weekly binomial reports of the week's
infections at a known reporting probability rho, and one unknown parameter,
the transmission rate beta, under a uniform prior on a grid of 200 values.
Everything here is computed from ../params/fixed.toml, ../data/cases.tsv and
the grid below, with nothing from camdl but the data, by the forward
algorithm over the model's finite state space.

How camdl steps, and how this script copies it
----------------------------------------------
camdl's chain-binomial backend advances the integer state by one step of
length dt in `step_one` (rust/crates/sim/src/chain_binomial.rs). For this
model one step from (S, I) is:

1. Both transitions' rates are evaluated from the state at the start of the
   step: infection beta * S * I / N with N = S + I + R = 20, recovery
   gamma * I.
2. Transitions are grouped by source compartment. Each source here has one
   exit, so each group's draw is Binomial(n_src, p) with per-capita rate
   h = rate / n_src and p = 1 - exp(-h * dt) (computed as -expm1(-h * dt)).
   With a single exit the competing-risk split that follows gives the whole
   draw to that exit. A source with count 0, or a rate at or below 1e-15
   (I = 0), draws nothing.
3. The two draws are independent given the start-of-step state, and both are
   applied to it at once: S' = S - a, I' = I + a - r, where a is the number
   of infections and r the number of recoveries. An individual infected in a
   step cannot recover in the same step.

So the one-step kernel is

    M[(S, I) -> (S - a, I + a - r)] = Bin(a; S, p_inf(S, I)) Bin(r; I, p_rec)

with p_inf = 1 - exp(-(beta * S * I / N) / S * dt) and
p_rec = 1 - exp(-gamma * dt). There are 231 states (S + I <= 20).

Weekly incidence is an accumulated flow
---------------------------------------
The observation at day 7w is Binomial(C_w, rho), where C_w is the number of
infections over the seven steps that close at day 7w (`covers =
closing_at(time, 7 'days)`, `projected = incidence(infection)`). C_w is not
a function of the state at day 7w: it is a sum of the step flows over the
week. A forward algorithm whose state is (S, I) at week boundaries cannot
score it; within a week the state it carries has to be the augmented
(S, I, C), with C the infections accumulated since the week began, reset to
0 after each observation.

In this model infection is the only flow into or out of S, so within a week
C = S_0 - S, where S_0 is the week's starting count. The augmented state
(S, I, C) is therefore in one-to-one correspondence with (S_0, S, I), and the
week's joint law of start state and end state carries C exactly. This script
uses that: it forms the seven-step kernel K = M^7 over (S, I), and scores the
pair (S_0, I_0) -> (S, I) with Bin(y_w; S_0 - S, rho). The forward recursion
over weeks is

    alpha_w(S, I) = sum_{S_0, I_0} alpha_{w-1}(S_0, I_0) K[(S_0, I_0) -> (S, I)]
                    Bin(y_w; S_0 - S, rho),

normalised at each week; its normaliser is p(y_w | y_{1:w-1}, beta). A model
with a second flow into or out of S would need C carried explicitly.

Outputs (all under ../ref/, each with a provenance header of `#` lines)
---------------------------------------------------------------------
- loglik.tsv: p(y_w | y_{1:w-1}, beta) and p(y_{1:w} | beta) on the log
  scale, for every grid value and week.
- posterior.tsv: p(beta | y_{1:w}) for every week w = 0..12 (w = 0 is the
  prior).
- predictive_by_beta.tsv: p(y_w = y | y_{1:w-1}, beta) over y = 0..20, for
  every grid value and week.
- updated_predictive.tsv: at each origin w = 7..12 (predicting week w after
  weeks 1..w-1), the exact updated predictive
  P*_w(y) = sum_beta p(beta | y_{1:w-1}) p(y_w = y | y_{1:w-1}, beta), and the
  frozen predictive, which weights each beta by the training posterior
  p(beta | y_{1:6}) instead.
- informativeness.tsv: how far the conditioning weeks move the posterior at
  each origin.

Deterministic: rerunning reproduces every file byte for byte. Values are
written to 12 significant digits, so a last-bit difference in a matrix
product between machines does not change a file.

    uv run --quiet --with numpy==2.5.4 python gen/oracle.py   # from tests/external/reweighting_oracle/
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

#: The beta grid: 0.0015 * j for j = 1..200, so 0.0015..0.3 per day. The
#: prior is uniform over these 200 values, the discrete counterpart of the
#: model's `uniform(lower = 0.0015, upper = 0.3)`.
GRID_STEP = 0.0015
GRID_SIZE = 200
BETA_GRID = np.array([GRID_STEP * j for j in range(1, GRID_SIZE + 1)])

#: Weeks 1..6 are the training weeks, 7..12 the conditioning weeks.
TRAINING_WEEKS = 6
WEEKS = 12
STEPS_PER_WEEK = 7
DT = 1.0

#: camdl's rate floor: a rate at or below it draws nothing
#: (`RATE_EPSILON`, rust/crates/sim/src/chain_binomial.rs).
RATE_EPSILON = 1e-15


@dataclass(frozen=True)
class Fixed:
    """The parameters other than beta, read from ../params/fixed.toml."""

    gamma: float
    rho: float
    n0: int
    i0: int


def read_fixed(path: Path = ROOT / "params" / "fixed.toml") -> Fixed:
    d = tomllib.loads(path.read_text())
    return Fixed(gamma=float(d["gamma"]), rho=float(d["rho"]), n0=int(d["N0"]), i0=int(d["I0"]))


def read_cases(path: Path = ROOT / "data" / "cases.tsv") -> list[int]:
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    times = [int(r["time"]) for r in rows]
    if times != [STEPS_PER_WEEK * w for w in range(1, WEEKS + 1)]:
        raise ValueError(f"{path}: expected times 7, 14, ..., 84, found {times}")
    return [int(r["cases"]) for r in rows]


class StateSpace:
    """The (S, I) pairs with S + I <= n, indexed in a fixed order."""

    def __init__(self, n: int):
        self.n = n
        self.states = [(s, i) for s in range(n + 1) for i in range(n + 1 - s)]
        self.index = {x: j for j, x in enumerate(self.states)}
        self.s = np.array([s for s, _ in self.states])
        self.i = np.array([i for _, i in self.states])

    def __len__(self) -> int:
        return len(self.states)


def binom_pmf(n: int, p: float, q: float) -> np.ndarray:
    """Bin(k; n, p) for k = 0..n, with q = 1 - p passed in separately."""
    k = np.arange(n + 1)
    c = np.array([math.comb(n, j) for j in range(n + 1)], dtype=float)
    return c * np.power(p, k) * np.power(q, n - k)


def exit_probability(per_capita: float, dt: float) -> tuple[float, float]:
    """(p, q) = (1 - exp(-h dt), exp(-h dt)), as `prob_q_from_rate_dt`."""
    x = -per_capita * dt
    return -math.expm1(x), math.exp(x)


def step_kernel(beta: float, fx: Fixed, sp: StateSpace, dt: float = DT) -> np.ndarray:
    """The one-step transition matrix M[from, to] over (S, I)."""
    n_total = fx.n0
    m = np.zeros((len(sp), len(sp)))
    p_rec, q_rec = exit_probability(fx.gamma, dt)
    for j, (s, i) in enumerate(sp.states):
        inf_rate = beta * s * i / n_total
        if s > 0 and inf_rate > RATE_EPSILON:
            p, q = exit_probability(inf_rate / s, dt)
            pa = binom_pmf(s, p, q)
        else:
            pa = np.array([1.0])
        rec_rate = fx.gamma * i
        if i > 0 and rec_rate > RATE_EPSILON:
            pr = binom_pmf(i, p_rec, q_rec)
        else:
            pr = np.array([1.0])
        for a, wa in enumerate(pa):
            if wa == 0.0:
                continue
            for r, wr in enumerate(pr):
                m[j, sp.index[(s - a, i + a - r)]] += wa * wr
    return m


def initial_distribution(fx: Fixed, sp: StateSpace) -> np.ndarray:
    a = np.zeros(len(sp))
    a[sp.index[(fx.n0 - fx.i0, fx.i0)]] = 1.0
    return a


def obs_matrix(rho: float, n: int) -> np.ndarray:
    """B[c, y] = Bin(y; c, rho) for c, y = 0..n."""
    b = np.zeros((n + 1, n + 1))
    for c in range(n + 1):
        b[c, : c + 1] = binom_pmf(c, rho, 1.0 - rho)
    return b


def incidence_given_start(alpha: np.ndarray, k: np.ndarray, sp: StateSpace) -> np.ndarray:
    """The joint weight of (end state, week incidence C), as an array
    [state, C], from a start distribution `alpha` and a week kernel `k`.

    The weight of start j and end l goes to C = S_j - S_l."""
    joint = alpha[:, None] * k  # [start, end]
    c = sp.s[:, None] - sp.s[None, :]  # infections over the week
    out = np.zeros((len(sp), sp.n + 1))
    nz = joint > 0.0
    starts, ends = np.nonzero(nz)
    np.add.at(out, (ends, c[starts, ends]), joint[starts, ends])
    return out


@dataclass
class ForwardResult:
    """The forward algorithm's output for one beta."""

    log_increment: np.ndarray  # [week]: log p(y_w | y_{1:w-1}, beta)
    predictive: np.ndarray  # [week, y]: p(y_w = y | y_{1:w-1}, beta)


def forward(beta: float, fx: Fixed, sp: StateSpace, b: np.ndarray, y: list[int]) -> ForwardResult:
    k = np.linalg.matrix_power(step_kernel(beta, fx, sp), STEPS_PER_WEEK)
    alpha = initial_distribution(fx, sp)
    log_inc = np.zeros(len(y))
    pred = np.zeros((len(y), sp.n + 1))
    for w, yw in enumerate(y):
        joint = incidence_given_start(alpha, k, sp)  # [end state, C]
        pred[w] = joint.sum(axis=0) @ b  # sum over C of p(C) Bin(y; C, rho)
        post = joint @ b[:, yw]  # [end state]: weight of (end, y_w)
        z = post.sum()
        if not z > 0.0:
            # Every grid value is positive, so every report count up to the
            # population has positive probability; a zero is an error here.
            raise ValueError(f"beta = {beta}: week {w + 1}'s report has probability {z}")
        log_inc[w] = math.log(z)
        alpha = post / z
    return ForwardResult(log_increment=log_inc, predictive=pred)


def normalise_log(lp: np.ndarray) -> np.ndarray:
    w = np.exp(lp - lp.max())
    return w / w.sum()


def fmt(x: float) -> str:
    if math.isinf(x):
        return "-inf" if x < 0 else "inf"
    if math.isnan(x):
        return "NA"
    if x == 0.0:
        return "0"
    return format(x, ".12g")


def write_tsv(path: Path, header_lines: list[str], columns: list[str], rows: list[list]) -> None:
    lines = [f"# {h}" if h else "#" for h in header_lines]
    lines.append("\t".join(columns))
    for r in rows:
        lines.append("\t".join(v if isinstance(v, str) else (str(v) if isinstance(v, (int, np.integer)) else fmt(float(v))) for v in r))
    path.write_text("\n".join(lines) + "\n")


def provenance(what: str, fx: Fixed) -> list[str]:
    return [
        what,
        "Written by gen/oracle.py from data/cases.tsv and params/fixed.toml; exact, not estimated.",
        "Model: models/sir20.camdl, chain-binomial, dt = 1 day, 7 steps per week.",
        f"Fixed: gamma = {fx.gamma}, rho = {fx.rho}, N0 = {fx.n0}, I0 = {fx.i0}.",
        f"Grid: beta = {GRID_STEP} * j, j = 1..{GRID_SIZE}, uniform prior.",
        "Regenerate: make reweighting-oracle (from the repository root).",
    ]


@dataclass
class Oracle:
    fx: Fixed
    y: list[int]
    log_inc: np.ndarray  # [beta, week]
    pred: np.ndarray  # [beta, week, y]

    @property
    def log_cum(self) -> np.ndarray:
        return np.cumsum(self.log_inc, axis=1)

    def posterior(self, w: int) -> np.ndarray:
        """p(beta | y_{1:w}) on the grid; w = 0 is the prior."""
        if w == 0:
            return np.full(GRID_SIZE, 1.0 / GRID_SIZE)
        return normalise_log(self.log_cum[:, w - 1])

    def mixture(self, weights: np.ndarray, w: int) -> np.ndarray:
        """sum_beta weights(beta) p(y_w = . | y_{1:w-1}, beta), w 1-based."""
        return weights @ self.pred[:, w - 1, :]


def compute(fx: Fixed, y: list[int]) -> Oracle:
    sp = StateSpace(fx.n0)
    b = obs_matrix(fx.rho, fx.n0)
    log_inc = np.zeros((GRID_SIZE, len(y)))
    pred = np.zeros((GRID_SIZE, len(y), fx.n0 + 1))
    for j, beta in enumerate(BETA_GRID):
        r = forward(float(beta), fx, sp, b, y)
        log_inc[j] = r.log_increment
        pred[j] = r.predictive
    return Oracle(fx=fx, y=y, log_inc=log_inc, pred=pred)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    m = p > 0.0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


def kish_fraction(target: np.ndarray, proposal: np.ndarray) -> float:
    """The population Kish effective sample size of importance weights from
    `proposal` to `target`, as a fraction of the number of draws:
    1 / E_proposal[(target/proposal)^2]."""
    m = target > 0.0
    return float(1.0 / np.sum(target[m] ** 2 / proposal[m]))


def informativeness_rows(o: Oracle) -> list[list]:
    p_train = o.posterior(TRAINING_WEEKS)
    frozen_mean = float(p_train @ BETA_GRID)
    rows = []
    for w in range(TRAINING_WEEKS + 1, WEEKS + 1):
        p_upd = o.posterior(w - 1)
        upd = o.mixture(p_upd, w)
        frz = o.mixture(p_train, w)
        mean = float(p_upd @ BETA_GRID)
        sd = math.sqrt(float(p_upd @ (BETA_GRID - mean) ** 2))
        rows.append([w, w - 1 - TRAINING_WEEKS, mean, sd, frozen_mean, kish_fraction(p_upd, p_train), kl(upd, frz), o.y[w - 1], float(np.log(upd[o.y[w - 1]])), float(np.log(frz[o.y[w - 1]]))])
    return rows


def write_all(o: Oracle, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fx, y = o.fx, o.y
    rows = []
    for j, beta in enumerate(BETA_GRID):
        cum = 0.0
        for w in range(WEEKS):
            cum += o.log_inc[j, w]
            rows.append([j + 1, beta, w + 1, STEPS_PER_WEEK * (w + 1), y[w], o.log_inc[j, w], cum])
    write_tsv(
        out / "loglik.tsv",
        provenance("Exact log-likelihood of each week's report, for every grid value of beta.", fx),
        ["beta_index", "beta", "week", "time", "cases", "log_increment", "log_cumulative"],
        rows,
    )

    rows = []
    for w in range(WEEKS + 1):
        post = o.posterior(w)
        for j, beta in enumerate(BETA_GRID):
            rows.append([w, j + 1, beta, post[j]])
    write_tsv(
        out / "posterior.tsv",
        provenance("Exact posterior p(beta | y_{1:week}) on the grid; week 0 is the prior.", fx),
        ["week", "beta_index", "beta", "posterior"],
        rows,
    )

    rows = []
    for j, beta in enumerate(BETA_GRID):
        for w in range(WEEKS):
            for yy in range(fx.n0 + 1):
                rows.append([j + 1, beta, w + 1, yy, o.pred[j, w, yy]])
    write_tsv(
        out / "predictive_by_beta.tsv",
        provenance("Exact one-week predictive p(y_week = cases | y_{1:week-1}, beta) for every grid value.", fx),
        ["beta_index", "beta", "week", "cases", "probability"],
        rows,
    )

    rows = []
    p_train = o.posterior(TRAINING_WEEKS)
    for w in range(TRAINING_WEEKS + 1, WEEKS + 1):
        upd = o.mixture(o.posterior(w - 1), w)
        frz = o.mixture(p_train, w)
        for yy in range(fx.n0 + 1):
            rows.append([w, w - 1 - TRAINING_WEEKS, yy, upd[yy], frz[yy]])
    write_tsv(
        out / "updated_predictive.tsv",
        provenance("Exact updated predictive P*_week and the frozen predictive at each origin.", fx),
        ["week", "conditioning_weeks", "cases", "updated", "frozen"],
        rows,
    )

    write_tsv(
        out / "informativeness.tsv",
        provenance("How far the conditioning weeks move the posterior of beta at each origin.", fx),
        ["week", "conditioning_weeks", "posterior_mean", "posterior_sd", "training_mean", "kish_fraction", "kl_updated_frozen", "cases", "log_score_updated", "log_score_frozen"],
        informativeness_rows(o),
    )


def scan(path: Path, fx: Fixed) -> None:
    """Print, for each seed of a multi-seed `camdl simulate --obs-only-dir`
    cases.tsv, the data and how informative its conditioning weeks are."""
    by_seed: dict[int, list[tuple[int, int]]] = {}
    with path.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            by_seed.setdefault(int(r["seed"]), []).append((int(r["time"]), int(r["cases"])))
    print("seed\ttraining_cases\tconditioning_cases\tkish_fraction_week12\tmean_kl_updated_frozen\tcases")
    for seed in sorted(by_seed):
        y = [c for _, c in sorted(by_seed[seed])]
        o = compute(fx, y)
        info = informativeness_rows(o)
        kish12 = kish_fraction(o.posterior(WEEKS), o.posterior(TRAINING_WEEKS))
        mean_kl = float(np.mean([r[6] for r in info]))
        print(f"{seed}\t{sum(y[:TRAINING_WEEKS])}\t{sum(y[TRAINING_WEEKS:])}\t{kish12:.3f}\t{mean_kl:.5f}\t{','.join(map(str, y))}", flush=True)


#: A scanned data set is used by the measurement across data sets when its
#: training weeks report at least this many cases in total...
USABLE_MIN_TRAINING_CASES = 3
#: ...and its conditioning weeks at least this many.
USABLE_MIN_CONDITIONING_CASES = 5

SCAN_DATA = ROOT / "data" / "scan_cases.tsv"


def read_scan(path: Path = SCAN_DATA) -> dict[int, list[int]]:
    """The weekly reports of every seed of data/scan_cases.tsv, by seed."""
    with path.open() as f:
        rows = list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"))
    by_seed: dict[int, list[tuple[int, int]]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), []).append((int(r["time"]), int(r["cases"])))
    out = {}
    for seed, tc in sorted(by_seed.items()):
        times = [t for t, _ in sorted(tc)]
        if times != [STEPS_PER_WEEK * w for w in range(1, WEEKS + 1)]:
            raise ValueError(f"{path}: seed {seed}: expected times 7, 14, ..., 84, found {times}")
        out[seed] = [c for _, c in sorted(tc)]
    return out


def is_usable(y: list[int]) -> bool:
    return sum(y[:TRAINING_WEEKS]) >= USABLE_MIN_TRAINING_CASES and sum(y[TRAINING_WEEKS:]) >= USABLE_MIN_CONDITIONING_CASES


def usable_seeds(scan: dict[int, list[int]]) -> list[int]:
    return [s for s, y in scan.items() if is_usable(y)]


def write_scan_data(src: Path, dst: Path = SCAN_DATA) -> None:
    """Write the `seed`, `time` and `cases` columns of a multi-seed
    `camdl simulate --seeds 1:192 --obs-only-dir` cases.tsv as
    data/scan_cases.tsv."""
    with src.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    rows.sort(key=lambda r: (int(r["seed"]), float(r["time"])))
    seeds = sorted({int(r["seed"]) for r in rows})
    header = [
        f"# The weekly reports of {len(seeds)} data sets simulated at params/truth.toml, seeds {seeds[0]}..{seeds[-1]}.",
        "# Written by gen/oracle.py --scan-data-from from `camdl simulate --seeds`; weeks 1-6 train, 7-12 condition.",
        "# Regenerate: make reweighting-oracle-scan-data (from the repository root).",
    ]
    body = "".join(f"{int(r['seed'])}\t{int(float(r['time']))}\t{int(r['cases'])}\n" for r in rows)
    dst.write_text("\n".join(header) + "\nseed\ttime\tcases\n" + body)


def write_datasets(fx: Fixed, out: Path) -> None:
    """The exact answers for every usable data set of data/scan_cases.tsv,
    in long format with a `seed` column, and the scan's summary."""
    scan = read_scan()
    usable = usable_seeds(scan)
    summary, info_rows, pred_rows = [], [], []
    for seed, y in scan.items():
        tr, co = sum(y[:TRAINING_WEEKS]), sum(y[TRAINING_WEEKS:])
        if seed not in usable:
            summary.append([seed, tr, co, "false", "NA", "NA", "NA", ",".join(map(str, y))])
            continue
        o = compute(fx, y)
        info = informativeness_rows(o)
        info_rows.extend([seed, *r] for r in info)
        p_train = o.posterior(TRAINING_WEEKS)
        for w in range(TRAINING_WEEKS + 1, WEEKS + 1):
            upd = o.mixture(o.posterior(w - 1), w)
            frz = o.mixture(p_train, w)
            pred_rows.extend([seed, w, w - 1 - TRAINING_WEEKS, yy, upd[yy], frz[yy]] for yy in range(fx.n0 + 1))
        kish12 = kish_fraction(o.posterior(WEEKS), p_train)
        mean_kl_all = float(np.mean([r[6] for r in info]))
        mean_kl_after_first = float(np.mean([r[6] for r in info[1:]]))
        summary.append([seed, tr, co, "true", kish12, mean_kl_all, mean_kl_after_first, ",".join(map(str, y))])

    def prov(what: str) -> list[str]:
        p = provenance(what, fx)
        p[1] = "Written by gen/oracle.py --datasets from data/scan_cases.tsv and params/fixed.toml; exact, not estimated."
        p[-1] = "Regenerate: make reweighting-oracle-datasets (from the repository root)."
        return p

    rule = f"Usable: at least {USABLE_MIN_TRAINING_CASES} cases in weeks 1-6 and at least {USABLE_MIN_CONDITIONING_CASES} in weeks 7-12; {len(usable)} of {len(scan)} seeds."
    write_tsv(
        out / "datasets_summary.tsv",
        [*prov("Every scanned data set: its case counts, whether it is usable, and how far its conditioning weeks move the prediction."), rule],
        ["seed", "training_cases", "conditioning_cases", "usable", "kish_fraction_week12", "mean_kl_updated_frozen", "mean_kl_updated_frozen_after_first", "cases"],
        summary,
    )
    write_tsv(
        out / "datasets_informativeness.tsv",
        [*prov("How far the conditioning weeks move the posterior of beta at each origin, for each usable data set."), rule],
        ["seed", "week", "conditioning_weeks", "posterior_mean", "posterior_sd", "training_mean", "kish_fraction", "kl_updated_frozen", "cases", "log_score_updated", "log_score_frozen"],
        info_rows,
    )
    write_tsv(
        out / "datasets_updated_predictive.tsv",
        [*prov("Exact updated predictive P*_week and the frozen predictive at each origin, for each usable data set."), rule],
        ["seed", "week", "conditioning_weeks", "cases", "updated", "frozen"],
        pred_rows,
    )


def write_data(src: Path, dst: Path = ROOT / "data" / "cases.tsv") -> None:
    """Write the `time` and `cases` columns of a single-seed
    `camdl simulate --obs-only-dir` cases.tsv as the data file."""
    with src.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len({r["seed"] for r in rows}) != 1:
        raise ValueError(f"{src}: expected one seed")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("time\tcases\n" + "".join(f"{int(float(r['time']))}\t{int(r['cases'])}\n" for r in rows))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scan", type=Path, help="a multi-seed cases.tsv to summarise instead of writing ref/")
    ap.add_argument("--data-from", type=Path, help="a single-seed cases.tsv to write as data/cases.tsv instead of writing ref/")
    ap.add_argument("--scan-data-from", type=Path, help="a multi-seed cases.tsv to write as data/scan_cases.tsv instead of writing ref/")
    ap.add_argument("--datasets", action="store_true", help="write ref/datasets_*.tsv for the usable data sets of data/scan_cases.tsv instead of ref/")
    args = ap.parse_args(argv)
    fx = read_fixed()
    if args.scan:
        scan(args.scan, fx)
        return 0
    if args.data_from:
        write_data(args.data_from)
        return 0
    if args.scan_data_from:
        write_scan_data(args.scan_data_from)
        return 0
    if args.datasets:
        write_datasets(fx, ROOT / "ref")
        return 0
    write_all(compute(fx, read_cases()), ROOT / "ref")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
