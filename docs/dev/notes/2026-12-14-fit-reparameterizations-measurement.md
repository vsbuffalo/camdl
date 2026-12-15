# Fit reparameterizations: paired measurement across inference methods

- Date: 2026-12-15
- Proposal:
  [`docs/dev/proposals/2026-12-14-fit-parameterizations.md`](../proposals/2026-12-14-fit-parameterizations.md)
- Committed fixture:
  [`rust/crates/cli/tests/fixtures/reparameterization/`](../../../rust/crates/cli/tests/fixtures/reparameterization/)

## Scope

This note measures paired canonical (`--no-reparameterizations`) vs.
reparameterized (`--reparameterization generation_time`) runs on the committed
4-stage SEIR fixture (`model.camdl`, `cases.tsv`, `fit.toml`) across all wired
inference families: PMMH, ODE MH, NLopt (`nl-lbfgs`, `nl-sbplx`, `nl-bobyqa`),
IF2, and PGAS (NUTS parameter step).

All runs used the release binaries built by `make build`
(`rust/target/release/camdl` and `ocaml/_build/default/bin/camdlc.exe`).

## 1. Converged multi-seed comparison on the `(d_E, d_I)` ridge

To isolate the `(d_E, d_I)` generation-interval ridge (`d_E + 0.625 * d_I`)
without confounding from the separate `(R0, d_I)` ridge, `R0 = 4.0` and
`rho = 0.5` are held fixed (`N0 = 100000`) while `d_E` and `d_I` are estimated
using the fixture's `[estimate]` priors and proposal scales (`d_E = 0.08`,
`d_I = 0.08`; `generation_time.G = 0.03`, `generation_time.f = 0.25`) across
three independent seeds (`42`, `43`, `44`).

### 1a. PMMH (`chain_binomial`, 4 chains × 1,500 iters, 300 burn-in, 200 particles)

The fit file, `fit_2p_pmmh.toml`, placed beside the fixture's `model.camdl` and
`cases.tsv`:

```toml
store = "results"

[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
d_E = { start = 8.0, prior = { log_normal = { mu = 2.14, sigma = 0.18 } } }
d_I = { start = 5.0, prior = { log_normal = { mu = 1.61, sigma = 0.30 } } }

[fixed]
N0 = 100000
R0 = 4.0
rho = 0.5

[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 4
particles = 200
iterations = 1500
burn_in = 300
starts = "single"

[method.proposal]
d_E = 0.08
d_I = 0.08

[method.proposal.generation_time]
G = 0.03
f = 0.25
```

Commands:

```bash
camdl fit run fit_2p_pmmh.toml --no-reparameterizations --seed <42|43|44>
camdl fit run fit_2p_pmmh.toml --reparameterization generation_time --seed <42|43|44>
```

| Selection                  | Seed |  Wall (s) |  R̂ (`d_E`) |  R̂ (`d_I`) | ESS (`d_E`) | ESS (`d_I`) | MAP log-lik |
| -------------------------- | ---: | --------: | ---------: | ---------: | ----------: | ----------: | ----------: |
| canonical                  |   42 |     11.98 |     1.0366 |     1.0345 |        90.2 |        93.3 |     -90.422 |
| canonical                  |   43 |     12.94 |     1.0662 |     1.0649 |        60.5 |        58.6 |     -90.273 |
| canonical                  |   44 |     12.23 |     1.0358 |     1.0548 |       105.7 |        92.0 |     -90.310 |
| **canonical mean**         |    — | **12.38** | **1.0462** | **1.0514** |    **85.5** |    **81.3** | **-90.335** |
| `generation_time`          |   42 |     11.68 |     1.0098 |     1.0279 |       195.6 |       167.5 |     -90.496 |
| `generation_time`          |   43 |     11.67 |     1.0205 |     1.0276 |       225.0 |       167.2 |     -90.293 |
| `generation_time`          |   44 |     11.70 |     1.0042 |     1.0169 |       224.5 |       169.3 |     -90.475 |
| **`generation_time` mean** |    — | **11.68** | **1.0115** | **1.0241** |   **215.0** |   **168.0** | **-90.421** |

On every seed `generation_time` has the larger bulk ESS and the smaller `R̂`
(`R̂ ≤ 1.028` vs. `1.035–1.066` canonical). The mean bulk ESS is 2.5 times the
canonical value for `d_E` (`85.5 → 215.0`) and 2.1 times for `d_I`
(`81.3 → 168.0`), at the same wall time (`11.68 s` vs. `12.38 s`). The canonical
runs have `R̂` above 1.01 and about 60 to 100 effective draws from 4,800 kept
iterations, so their ESS estimates are themselves imprecise; the ratio is best
read as roughly 2, with the direction consistent across the three seeds.

### 1b. ODE MH (`ode`, 4 chains × 4,000 iters, 1,000 burn-in)

The fit file, `fit_2p_mh.toml`, is the file of §1a with its `algorithm`,
`backend`, `chains`, `particles`, `iterations` and `burn_in` lines replaced by:

```toml
algorithm = "mh"
backend = "ode"
chains = 4
iterations = 4000
burn_in = 1000
```

Commands:

```bash
camdl fit run fit_2p_mh.toml --no-reparameterizations --seed <42|43|44>
camdl fit run fit_2p_mh.toml --reparameterization generation_time --seed <42|43|44>
```

| Selection         | Seed | Wall (s) | R̂ (`d_E`) | R̂ (`d_I`) | ESS (`d_E`) | ESS (`d_I`) | MAP log-lik |
| ----------------- | ---: | -------: | --------: | --------: | ----------: | ----------: | ----------: |
| canonical         |   42 |     0.79 |    1.0030 |    1.0024 |     1,009.8 |     1,082.8 |    -149.870 |
| canonical         |   43 |     0.77 |    1.0011 |    1.0003 |     1,025.9 |     1,100.1 |    -149.871 |
| canonical         |   44 |     0.67 |    1.0028 |    1.0017 |       970.8 |     1,062.0 |    -149.871 |
| `generation_time` |   42 |     0.98 |    1.0011 |    1.0013 |       989.2 |       971.4 |    -149.871 |
| `generation_time` |   43 |     0.98 |    1.0035 |    1.0026 |     1,060.6 |     1,063.4 |    -149.872 |
| `generation_time` |   44 |     0.76 |    1.0020 |    1.0020 |     1,125.2 |     1,152.5 |    -149.871 |

Both parameterizations converge (`R̂ ≤ 1.0035`, `ESS ≈ 1,000`) to the same mode
(`-149.871`) on all three seeds, and their ESS values do not differ beyond the
seed-to-seed spread. The deterministic likelihood already mixes well in the
canonical parameters at these proposal scales, so this table shows that the map
leaves the ODE posterior's mode and sampling efficiency unchanged; it is not
evidence of a mixing gain.

## 2. ODE likelihood optimization (4-parameter fixture, 2 chains, `max_evals = 200`, single start)

Same `[estimate]` / `[fixed]` as
`rust/crates/cli/tests/fixtures/reparameterization/fit.toml`, with
`[method] algorithm = "<nl-lbfgs|nl-sbplx|nl-bobyqa>"`, `backend = "ode"`,
`chains = 2`, `max_evals = 200`, `starts = "single"`.

Commands:

```bash
camdl fit run fit_<algo>.toml --no-reparameterizations
camdl fit run fit_<algo>.toml --reparameterization generation_time
```

| Algorithm   | Selection         | Wall (s) |     Best log-lik | Notes                             |
| ----------- | ----------------- | -------: | ---------------: | --------------------------------- |
| `nl-lbfgs`  | canonical         |     0.72 | -88.448401501566 | Exact MLE                         |
| `nl-lbfgs`  | `generation_time` |     0.69 | -88.448401501588 | Agrees to `2.2e-11`               |
| `nl-sbplx`  | canonical         |     0.70 |          -164.74 | Budget-limited at 200 evals       |
| `nl-sbplx`  | `generation_time` |     0.68 |          -148.46 | +16.28 log-lik within same budget |
| `nl-bobyqa` | canonical         |     0.69 |          -111.93 | Budget-limited at 200 evals       |
| `nl-bobyqa` | `generation_time` |     0.70 |           -98.37 | +13.57 log-lik within same budget |

Gradient-based `nl-lbfgs` recovers the exact same MLE to 12 significant digits
(`|Δ| = 2.2e-11`), confirming the likelihood-only Jacobian pullback
(`∇_z ℓ = C'(z) ⊙ (J^T ∇_θ ℓ)`, no determinant penalty).

## 3. Short smoke runs on the full 4-parameter fixture (unconverged — not mixing claims)

On the full 4-parameter fixture (`d_E`, `d_I`, `R0`, `rho` all free), the strong
`(R0, d_I)` coupling dominates short runs; a 2-coordinate `(d_E, d_I)` map alone
does not decouple `R0`. These single-seed smoke runs (`seed = 42`) verify
end-to-end execution and overhead only; their mixing metrics are unconverged and
inconclusive:

- **PMMH** (`chains = 4`, `iterations = 1500`, `burn_in = 300`,
  `particles = 200`): canonical `10.71 s` vs. `generation_time` `10.99 s` (~2.6%
  overhead; `R̂` `1.07–2.76` across all parameters, unconverged).
- **IF2** (`chains = 2`, `particles = 200`, `iterations = 25`, `cooling = 0.5`):
  `generation_time` with `[method.perturbation.generation_time]` (`G = 0.04`,
  `f = 0.15`) runs end-to-end and converges to finite log-likelihood (`-115.54`
  with `R0 = rho = 0.08`; `-138.37` with `R0 = rho = 0.04`). Because canonical
  and reparameterized perturbation SDs live in different coordinates, these runs
  verify wiring and step-table selection rather than isolating map mixing.
- **PGAS/NUTS** (`chains = 2`, `particles = 64`, `sweeps = 300`,
  `burn_in = 100`): canonical `4.08 s` vs. `generation_time` `4.10 s`
  (negligible overhead; `R̂` `1.03–2.08`, unconverged at 300 sweeps).

## 4. Automated correctness, fault-propagation, and regression evidence

1. **Change-of-variables oracles**
   (`rust/crates/sim/tests/reparameterization_pmmh_oracles.rs`): three seeded
   PMMH tests verify prior-only draws, exact posterior recovery, and exact
   out-of-box rejection against analytical targets. Zeroing the log-determinant
   fails all three oracles.
2. **Jacobian, second-derivative, and gradient pullback oracles**
   (`ocaml/test/test_reparam.ml`,
   `rust/crates/sim/tests/reparameterization_jacobians.rs`,
   `rust/crates/sim/tests/reparameterization_gradients.rs`): closed-form and
   central finite-difference checks agree to `≤ 1e-9` on Jacobians and second
   derivatives, including the 3-coordinate `(G, f, R0/G)` map
   (`det J = -G² / c`), nonlinear dependent-output DAG chains, and full Bayesian
   pullback
   (`∇_z log π_z = C'(z) ⊙ (J^T ∇_θ log π_θ + r_det) + ∇_z log |C'(z)|`).
3. **Runtime fault injection**
   (`rust/crates/sim/tests/reparameterization_gradients.rs`): an unboxed map
   (`affine_shift`, `beta = 10 - u`) that passes startup validation under
   production capabilities (`allow_boxed_targets = false`,
   `require_second_derivs = true`) leaves the positive kind domain during
   sampling and perturbation; PGAS/NUTS, PGAS/MH, and IF2 all halt with errors
   naming the kind-domain fault. Removing `structural_failure` latching in
   `pgas.rs` fails this test.
4. **No-map preservation**
   (`rust/crates/cli/src/fit_command/tests.rs::each_method_computes_what_it_computed_before_the_move`):
   all pinned output files (`fit_state.toml`, `draws.tsv`, `diagnostics.json`,
   `pmmh_summary.json`, `mh_summary.json`, `pgas_summary.json`, `summary.json`,
   traces, MLEs) across all 7 methods remain bit-identical to `origin/main` when
   no map is selected.
