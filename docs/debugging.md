# Debugging and Inspection

Tools for inspecting what the simulator computes without guessing.

---

## `camdl eval` — Evaluate Names on a Time Grid

Evaluate a model's time-dependent terms without running a simulation: no
compartment state, no RNG, no trajectories. Each name is evaluated at every time
of the grid, with the parameter values given. Useful for inspecting forcing
curves, covariates, and terms such as a seasonal transmission factor, read from
the model itself.

### Usage

```bash
# Forcing function over one year
camdl eval model.camdl --params p.toml --expr "school" --from 0 --to 365 --every 1

# Several names: forcings, parameters and lets
camdl eval model.camdl --params p.toml --expr "school,seas,R0" --from 0 --to 730 --every 7

# Specific time points
camdl eval model.camdl --params p.toml --expr "school" --at 0,100,200,300,365

# Parameter override
camdl eval model.camdl --params p.toml --expr "seas" --from 0 --to 365 --every 1 --param amplitude=0.8
```

### Output

TSV to stdout. The first column is `t`; the others are the requested names, in
the order given, each value written as the shortest decimal that reads back as
the same number:

```
t       school
0       0
7       0
14      1
21      1
...
```

### What's evaluable

Anything whose value at a time depends only on `t`, parameters, forcings, tables
and constants:

- **Forcing functions**: `school`, `seasonal`, `pop_trend`, by the bare name
  (`seasonal`, not `seasonal(t)`).
- **Parameters**: `R0`, `gamma`, `sigma_se`.
- **`let` bindings** that read none of the things below, directly or through
  other lets:
  `let seas = if in_term > 0.5 then 1.0 + amplitude else 1.0 - amplitude`. The
  compiler lowers each let on its own, with every let it reads inlined, and
  `eval` evaluates that expression, which equals the let's value inside the
  transitions that use it. A cell of an indexed let is named as the compiler
  names its cells: `N_young` for `let N[a in age] = …`; asking for `N` lists
  them.
- **Series quantities** in `quantities { }` that read no compartment:
  `season = 1.0 + amp * seasonal(t)`. A stratified quantity gives one column per
  cell, `per_age[young]`, `per_age[old]`. Declaring a curve as a quantity keeps
  it in the model file next to the transitions it summarises.

### What's not evaluable

A name whose value needs a running simulation or a run's data is refused, with
what it reads:

- a compartment, or a let or quantity that reads one, directly or through
  another let;
- a let or quantity that reads `dt` (the integrator's step), `projected`, an
  observation data column or an observation anchor;
- an indexed let whose body reads an index that only the transition using it
  binds, such as `b` in `let w[a in age] = beta * C_age[a, b]`;
- a shaped let, which is a table of values, and a table;
- a scalar quantity (`max(I)`, `final(R)`, `value_at(…)`), a quantity over a
  simulated observation stream, and arithmetic over scalar quantities: each has
  a value only over a simulation's output.

```bash
camdl eval model.camdl --params p.toml --expr "N"
# error: 'N' reads compartment 'S', which only a running simulation supplies.
#   Run 'camdl simulate <model> -o traj.tsv' for compartment and flow_* columns,
#   or declare the curve in `quantities { }` and read it with 'camdl simulate --quantities-out'.
```

A let that the model never uses and whose body does not resolve (an undeclared
name, say) compiles, as it always has; `eval` reports the compiler's error when
it is asked for that let.

### Expressions the model does not name: `--define`

`--define 'NAME = EXPR'` (repeatable) evaluates an expression the model does not
name, written as the body of a `let` and read in the model's scope: its
parameters, forcings, tables, constants and lets, `t` and unit literals. Each
definition is a column after the `--expr` columns:

```bash
camdl eval model.camdl --params p.toml --define 'sf = 1 - summer_red * summer_hol(t)' --from 0 --to 365
```

A definition is checked as a `let` of the model would be: an undeclared name, or
a sum of a rate and a duration, is refused with the compiler's diagnostic, a
kind written in it (`'f : rate = beta * seasonal(t)'`) must match, and one that
reads a compartment is refused as such a let is. Its name must not be one the
model declares, and it reads the model's names, not other definitions. It needs
the model's source, a `.camdl` file.

A definition kept in a Makefile is checked against the model at each run, so a
renamed parameter fails loudly, but it does not follow a change to the
expression the model uses. A curve that should track the model belongs in the
model, as a `let` or a quantity, evaluated by name.

### Workflow: Comparing Covariates

To validate that camdl's cubic spline matches pomp's `smooth.spline()`:

```bash
# Dump camdl's interpolated population at weekly points
camdl eval model.camdl --params p.toml --expr "pop" --from 0 --to 7665 --every 7 > camdl_pop.tsv

# Compare against pomp output in R/Python
```

---

## `--trace` — Named Quantities During Simulation _(planned)_

A planned `--trace` flag would emit forcing function values and let binding
evaluations as additional TSV columns alongside trajectory output. Useful for
debugging unexpected dynamics by seeing what the simulator computed at each
step.

A normal simulation already writes the cumulative `flow_*` columns next to the
compartment columns; pass `-o` to mirror the trajectory to a file:

```bash
camdl simulate model.ir.json --params p.toml --backend chain-binomial --dt 1 --seed 42 -o traj.tsv
```

```
time  t_start  t_stop  S       E     I     R     flow_infection  flow_progression  flow_recovery
0     0        0       73151   127   127   2.4M  0               0                 0
1     0        1       73080   198   127   2.4M  71              0                 0
```

`t_start`/`t_stop` is the period each row's `flow_*` columns were accumulated
over; the compartment columns are read at `t`.

The planned `--trace` flag would add the remaining traced columns (forcing
functions and let bindings, e.g. `school`, `beta_base`). It is **not yet
implemented**. Until then, use `camdl eval` for terms that read no state,
`quantities { }` with `simulate --quantities-out` for state-dependent ones, and
post-hoc trajectory analysis for the rest.

## A model that is slow to compile: `CAMDL_TIME_PASSES`

`CAMDL_TIME_PASSES=1` makes the compiler print how long each pass took, to
stderr, at the end of a compile:

```
$ CAMDL_TIME_PASSES=1 camdlc model.camdl -o /dev/null --no-state-grad
[camdl pass timing]  (processor seconds, CAMDL_TIME_PASSES)
  expand           1.131 s   31.6%
  autodiff         0.374 s   10.5%
  ...
  serialize        1.990 s   55.6%
  TOTAL            3.578 s  100.0%
```

Compare a compile with and without `--no-state-grad`. Without it, `camdlc` also
builds the state Jacobian (`rate_state_grad`, each rate's derivative with
respect to each compartment). Only a gradient fit on the ODE backend
(`nl-lbfgs`) reads it, and its cost grows with transitions × compartments, so on
a large stratified model it can take minutes where everything else takes
seconds. `camdl simulate` and `fit` with every other method compile without it,
and so does `camdl check`.
