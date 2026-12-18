# Fitting one camdl model in several parameterizations

**Design proposal · 14 December 2026 · Status: Implemented (IR 0.55)**

Supersedes _A prior on a derived quantity: declared change of variables_ (2
September 2026). This design is implemented in camdl (IR 0.55) across PMMH, ODE
MH, IF2, NLopt (`nl-sbplx`, `nl-bobyqa`, `nl-lbfgs`), and PGAS. Recorded
deviations from the initial draft are noted in §4 and §9; paired measurements
are recorded in
[`docs/dev/notes/2026-12-14-fit-reparameterizations-measurement.md`](../notes/2026-12-14-fit-reparameterizations-measurement.md).
The source references in §9 identify the baseline commit before implementation.

## 1. Why a modeler needs this

Suppose we follow patients and learn how long two successive stages of illness
last. We have good reasons to put a prior on the mean duration of each stage.
Now suppose we fit a model to weekly counts of people leaving the second stage.
Those observations may tell us quite precisely how long the two stages take
together, and very little about how the time is divided between them.

Consider three candidate pairs of mean durations, in days.

| First stage | Second stage | Total | First stage's share |
| ----------: | -----------: | ----: | ------------------: |
|           7 |            6 |    13 |               0.538 |
|           8 |            5 |    13 |               0.615 |
|           9 |            4 |    13 |               0.692 |

If the data tightly constrain the total, a sampler that proposes changing either
duration alone will often leave the region supported by the observations. A
sampler that changes the share can move between these three points while holding
the total fixed. A separate step can adjust the total. Whether this helps
depends on the data, priors and sampler. It is a hypothesis we would like to
test cheaply.

There are two questions here. **What do we know about the durations?** We
elicited that knowledge in days for each stage. **How should the computer
explore the possibilities?** We might prefer to move in total and share. A user
should be able to answer each question independently.

### Why rewriting the model can change the answer

Call the durations $x$ and $y$, the total $s=x+y$, and the share $f=x/s$.
Rewriting every occurrence of $x$ as $sf$ and $y$ as $s(1-f)$ preserves the
dynamics. Giving $s$ and $f$ convenient independent priors generally changes the
distribution of $(x,y)$. Even fitting both marginal distributions perfectly can
lose dependence between them.

A small example shows exactly where the problem arises. Start with two
independent exponential priors of rate one, in fixed time units. Their joint
density is $\exp[-(x+y)]$. Substitution alone gives $\exp(-s)$. But the sum of
two independent exponential variables has density $s\exp(-s)$. Omitting the
factor changes the prior mean of the total from 2 to 1. Both answers look
plausible and both densities integrate to one on the total-and-share domain. A
normalization check alone will miss the mistake.

The factor is the area of a small rectangle after mapping it from $(s,f)$ into
$(x,y)$, relative to its original area. At larger totals, the same change in
share transfers more days between the stages. The derivative matrix, or
**Jacobian**, measures that stretching.

$$
R(s,f)=(sf,s(1-f)),\qquad
D R=\begin{pmatrix}f&s\\1-f&-s\end{pmatrix},
\qquad |\det D R|=s.
$$

The absolute value handles a reversal of orientation. For any joint prior
density $p$, the density in the new variables is $p(sf,s(1-f))s$. camdl should
compute the adjustment from the equations the author already wrote.

### The promise to users

Take a fit, change only its parameterization, and run it again. With exact
arithmetic and adequate sampling, both fits must give the same distribution for
every quantity expressed in the original model. The chains, acceptance rates and
cost per effective draw may differ. An unidentifiable quantity can become easier
to see and report. The transformation cannot supply missing information.

A useful review question is whether deleting every optional map leaves a
complete model that can still simulate, draw from its existing priors and
evaluate its likelihood. If it does not, the feature has acquired a scientific
role beyond this proposal.

## 2. What the author writes

### A model with two ways to fit it

The following fragment puts log-normal priors on mean latent and infectious
durations, with medians of 8.5 and 5 days. A unit literal inside a prior
argument is converted to the model's `time_unit` (language spec §2.2.3), so the
priors mean the same thing in a model that counts time in weeks. These numbers
illustrate an API. They are not recommendations for a particular fit.

```camdl
parameters {
  d_E : duration ~ log_normal(mu = log(8.5 'days), sigma = 0.18)
  d_I : duration ~ log_normal(mu = log(5 'days), sigma = 0.30)
}

reparameterizations {
  #' Sample the two durations as their sum and the latent stage's share of it.
  total_and_share {
    replaces = [d_E, d_I]

    coordinates {
      total : duration
      share : probability
    }

    to_model {
      d_E = total * share
      d_I = total * (1 - share)
    }

    from_model {
      total = d_E + d_I
      share = d_E / (d_E + d_I)
    }
  }
}
```

`reparameterizations { }` is a top-level block of named entries, in the form
`scenarios { }` and `observations { }` already take (language spec §17, §12).
Like those blocks it may be written more than once in a file, and its entries
are joined (§24.1).

The model continues to use `d_E` and `d_I` in its equations. Parameter files,
priors, starts, fixed values, profiles and posterior exports use those same
names. The two coordinate names exist only within the named entry and in
explicitly requested fit diagnostics, where they are written
`total_and_share.total`, as a simulated stream is written `observations.cases`
in `quantities { }` (§16.4).

The fit file selects a map. This is a fragment of an otherwise ordinary fit
file; §7 gives a complete one.

```toml
[estimate]
d_E = { start = 8.0 }
d_I = { start = 5.0 }

[method]
algorithm = "pmmh"
reparameterizations = ["total_and_share"]
```

The key is a setting of `[method]`. A fit file has two halves
(`docs/fit-toml.md`): everything above `[method]` is the problem, which
`pfilter --fit`, `profile --fit` and `simulate --draws prior --fit` also read,
and `[method]` is how `fit run` fits it. A selected map changes how the problem
is fitted and leaves the problem as it was, so the commands that read only the
problem never see it. Omitting the key or writing `[]` selects the existing
behavior. The user can therefore compare fits by changing one line. On the
command line the same selection is
`camdl fit run fit.toml --reparameterization total_and_share`, repeated for
several maps, so that a comparison does not require a second fit file (§7,
"Precedence").

The fit file has one other entry that changes the coordinates a method moves in.
`[[simplex_groups]]` (`docs/fit-toml.md`) lists estimated parameters that sum to
one, and IF2 perturbs them jointly in log-ratio coordinates. A selected map
whose targets include a member of a simplex group is refused, because two joint
transforms would claim one parameter. The estimate partition stays in model
names. The compiler sees a typed expression tree for each mapping, while the fit
file holds a selection of names.

At the stated start, `from_model` gives $(13,8/13)$. camdl converts these to
unconstrained values $(\log 13,\log(8/5))$. If a proposal returns a total of 13
and a share of $9/13$, `to_model` supplies $(9,4)$ to the ordinary prior and
likelihood evaluators. Neither evaluator needs to know how the point was
proposed.

### Why these names and both directions?

- `reparameterizations` is a plural noun, as every block that holds named
  entries is (`scenarios`, `observations`, `interventions`). An entry is a
  reusable object. Declaring one changes nothing until a fit selects it.
- `replaces = [...]` lists the model parameters the entry covers, as a list
  literal in square brackets, the form `enable = [sia]` takes in a scenario.
  This fixes row order, permits overlap checks and states the effect of an entry
  in its first line.
- `coordinates { }` declares the alternative variables, each as `name : kind`,
  the notation of a parameter declaration (§4). A coordinate takes the range its
  kind carries: `[0, ∞)` for `duration` and `positive`, `[0, 1]` for
  `probability`. The block is not named `parameters` because its members are not
  parameters: they take no prior, no `in [lo, hi]` bounds and no value, and they
  are not in the model's parameter namespace. A `dim` clause is allowed on a
  `positive` or `real` coordinate, as on a parameter (§4.1.1).
- `to_model` answers “what values should the simulator receive?” It defines the
  map used to evaluate the target and the Jacobian.
- `from_model` answers “where should the sampler start from this saved point?”
  It also gives us a way to check the author's algebra. Differentiating an
  expression and solving it for its inputs are different problems. The first
  release requires both maps.

### A second map for the same model

For a latent period followed by constant infectiousness until recovery, assume
independent latent and infectious durations, no competing removal and a fully
susceptible population. With infectious duration $D$, transmission opportunities
weight a case in proportion to $D$. The mean age of transmission after
infectiousness begins is therefore $E[D^2]/(2E[D])$. For an Erlang infectious
duration of mean $d_I$ and shape $k_I$, the mean intrinsic generation interval
is

$$
G=d_E+c\,d_I,\qquad c=(1+1/k_I)/2.
$$

With one stage, the total above equals $G$. With four stages, $c=0.625$. We can
offer a second choice on a four-stage model.

```camdl
reparameterizations {
  #' Sample the mean generation interval and the latent stage's share of it.
  generation_time {
    replaces = [d_E, d_I]

    coordinates {
      #' mean intrinsic generation interval
      G : duration
      f : probability
    }

    to_model {
      d_E = G * f
      d_I = G * (1 - f) / 0.625
    }

    from_model {
      G = d_E + 0.625 * d_I
      f = d_E / G
    }
  }
}
```

The last line reads `G`, which the line above it assigns. Entries of `to_model`
and `from_model` are evaluated in dependency order, as the entries of `init { }`
are (§15.4). The order in which they are written has no effect: the block above
means the same thing with its two `from_model` lines exchanged.

For $(8.5,5)$ the alternative values are $(11.625,68/93)$. The absolute
determinant is $G/0.625=18.6$. The user never needs to enter that number. In a
time-discretized simulator the formula can still be a useful coordinate even if
the simulated mean differs from its continuous-time value.

**Changing the stage count changes the model. Selecting a map within a fixed
stage count changes the fit procedure.** That distinction lets us compare two
sampling strategies for each scientific variant. Giving $G$ its own prior common
to all stage counts would be a separate scientific decision.

### A map outside epidemiology

Suppose an instrument model has positive gain `gain` and positive exposure
`exposure`. Calibration data inform them separately, while an experiment mainly
measures their product. If both are dimensionless positive multipliers, this
block lets a sampler move along a constant product.

```camdl
reparameterizations {
  response {
    replaces = [gain, exposure]

    coordinates {
      product : positive
      ratio   : positive
    }

    to_model {
      gain     = sqrt(product * ratio)
      exposure = sqrt(product / ratio)
    }

    from_model {
      product = gain * exposure
      ratio   = gain / exposure
    }
  }
}
```

Here $|\det D R|=1/(2\,\mathrm{ratio})$. This is a useful second example because
the determinant depends on a different coordinate and the map is nonlinear in
both arguments.

## 3. The contract between model, fit and sampler

Use four spaces. The distinction between the last two matters whenever a fit
holds parameters fixed.

| Symbol   | Contents                                                                       | Owner            |
| -------- | ------------------------------------------------------------------------------ | ---------------- |
| $z$      | Unconstrained real vector used for proposals                                   | Inference method |
| $q$      | Alternative variables on their declared domains, plus unchanged free variables | Selected maps    |
| $\theta$ | Free model parameters in their original units                                  | Fit partition    |
| $m$      | Full model vector, including fixed values                                      | Simulator        |

$$
z \xrightarrow{C} q \xrightarrow{R} \theta \xrightarrow{\kappa} m.
$$

$C$ is the existing family of scalar constraint maps applied to the **active**
variables. $R$ assembles the selected `to_model` blocks and identity entries.
$\kappa$ inserts fixed values. The reverse path extracts the free entries,
applies `from_model` and unconstrains the result. The last insertion is
rectangular and carries no determinant. We define the density on the free
parameters throughout.

Let $\ell(\theta)$ be the log likelihood with the fixed values inserted and
$b(\theta)$ the log prior density with respect to the original free parameters.
For Bayesian sampling the log target is

$$
h(z)=\ell(\theta)+b(\theta)
    +\log|\det D R(q)|+\sum_i \log|C_i'(z_i)|.
$$

PMMH uses the log of the particle filter's likelihood estimate in place of
$\ell$ and retains the current estimate on rejection. Each correction is
evaluated once. There is no further scalar correction for a model variable
already covered by $R$.

For the weighted duration example, $C(u,v)=(e^u,\operatorname{logistic}(v))$.
The two corrections together are

$$
\log(G/c)+\log G+\log f+\log(1-f)=\log d_E+\log d_I.
$$

The right side is the familiar log correction for two independently
log-transformed positive durations. This identity is a useful implementation
test. It relies on these specific domains and cannot be assumed for a finite
box.

| Operation                                               | Quantity to use                             |
| ------------------------------------------------------- | ------------------------------------------- |
| Simulate at a parameter point                           | Full model vector $m$                       |
| Draw a prior predictive replicate                       | Original prior draw mechanism and simulator |
| Evaluate or compare likelihoods                         | $\ell$ in model parameters                  |
| Report a log prior or rank points for a model-scale MAP | $b$ or $\ell+b$                             |
| Sample a posterior in $z$                               | $h$, including both corrections             |
| Optimize likelihood, including IF2 when supported       | Same likelihood objective as before         |

A posterior density's mode depends on the reference measure. A program that
reports the maximum of $h$ as the model-scale MAP would violate the contract.
Similarly, a likelihood optimizer may explore different points after
reparameterization without changing the objective at any shared point.

## 4. Valid maps, scopes and bounds

A block of size $k$ supplies a smooth one-to-one correspondence between the
interiors of the relevant supports, up to explicitly handled measure-zero
boundaries. The initial supported class requires a smooth inverse and
nonsingular derivative throughout the interior. This stricter rule simplifies
gradient evaluation. Equality constraints, dimension reduction and maps with
several inverse branches need other semantics.

### Grammar

In the notation of the file-level grammar (language spec §24.1), which gains one
declaration:

```camdl
declaration :=
  | ...
  | reparameterizations_block        # reparameterizations { ... }

reparameterizations_block :=
  'reparameterizations' '{' map_entry* '}'

map_entry :=
  IDENT '{'
    'replaces' '=' '[' IDENT (',' IDENT)* ']'
    'coordinates' '{' coordinate+ '}'
    'to_model'    '{' assignment+ '}'
    'from_model'  '{' assignment+ '}'
  '}'

coordinate := IDENT ':' kind dim_clause?     # kind and dim_clause as in §4
assignment := IDENT '=' expr                 # expr as in §9.7
```

A `#'` doc comment attaches to a map entry and to a coordinate, as it does to a
`parameters` member (§1.1), and is shown in the fit summary's legend when the
map is selected.

The lexer has one keyword table for the whole language, so
`reparameterizations`, `replaces`, `coordinates`, `to_model` and `from_model`
become keywords everywhere, as `columns`, `covers` and `emit_schedule` are. A
model that uses one of them as a name stops compiling. The compiler must reject
that name with a diagnostic that says the word is now a keyword, and the change
gets an entry in `docs/language-changes.md` (`.claude/rules/dsl-surface.md`,
"Breaking language changes must signpost the migration"). `to` and `from` are
existing keywords; `to_model` and `from_model` are single tokens and do not
collide with them.

Each check below needs its own diagnostic code and an entry in
`docs/dev/warning-catalog.md`.

1. Resolve targets against real-valued scalar model parameters. An indexed
   family such as `d_E[age]` is refused in the first release, with a message
   that says so. Require unique entry names, distinct targets and the same
   number of coordinates. An entry's name must not be the name of a parameter,
   since both appear as keys of a method's step-size table (§7). A coordinate
   that has the name of a parameter, compartment, `let`, forcing, table or noise
   driver is refused, extending the one-namespace rule (E278, §9.7). A model may
   declare alternative maps covering the same targets.
2. Resolve each right-hand side in its input scope. `to_model` reads
   coordinates, and `from_model` reads the replaced parameters. Either may also
   read another output of its own block, whether that output is written before
   or after it. The compiler builds the dependency graph of each block, sorts it
   topologically and evaluates in that order, as in `init { }` (§15.4), so two
   blocks that differ only in the order of their lines compile to the same map.
   A cycle is an error that names every entry in it. Both can use literals and
   model constants (a typed `let` with a constant body, §8.4). Each output must
   be defined exactly once. The Jacobian is the total derivative with respect to
   the coordinates: an output that reads another output is differentiated
   through it, which is the derivative of the block after every such reference
   is substituted (§6, "Outputs that read other outputs").
3. Reuse dimensional checking, including unit conversion, before
   differentiation. The output must match its destination. Evaluate all
   derivatives in canonical numerical units. Log determinants refer to densities
   in those units. A change of reporting units must not change posterior
   probabilities.
4. Initially admit smooth arithmetic and elementary functions with implemented
   derivatives on their valid domains. Reject dependencies on observations,
   states, time, randomness or unlisted fitted parameters. The latter
   restriction permits disjoint maps to compose independently.
5. Resolve the fit's free/fixed partition, effective bounds and prior overrides
   first. Every target of a selected block must be free. A fit whose `[fixed]`
   fixes `d_E` cannot continue to use a two-dimensional map of `d_E,d_I`; report
   the conflict and require a compatible selection (never drop a block
   silently). `camdl profile --fit`, which reads only the problem half (§2),
   ignores `[method] reparameterizations` and prints one line stating that it
   optimizes in canonical parameters.
6. Reject overlap among selected blocks. Apply untouched parameters' current
   scalar maps unchanged. Use model declaration order for blocks by earliest
   target, the `replaces` order for rows and coordinate declaration order for
   columns. Preserve explicit gather/scatter indices for nonadjacent targets.

### Support is a two-way obligation

If $d_E\in(6,12)$ and $d_I\in(3,9)$, total and share must satisfy

$$
9<s<21,\qquad
\max(6/s,1-9/s)<f<\min(12/s,1-3/s).
$$

At $s=13$ the valid share lies between $6/13$ and $10/13$. A proposal with
$f=0.9$ is illegal even though it is a valid probability. Conversely, adding an
arbitrary restriction $f<0.7$ silently removes legal model points. Rejecting
invalid proposals catches only the first error.

The first release fixes the two sides of a map as follows. Every coordinate
takes the full range of its kind (`[0, ∞)` for `duration`, `rate` and
`positive`, `[0, 1]` for `probability`, §4.1), and the author asserts that the
map carries the interior of that range one-to-one onto the interior of the full
range of each target's kind. This is the **full-kind assertion**, and it is what
the checks of "Runtime validation" below test. A target may still have a box
narrower than its kind: an `in [lo, hi]` range in the model, or `bounds` in the
fit file. Keep bounds on untouched variables, and never remove a bound to make a
map fit.

**A boxed target under PMMH and MH: exact rejection.** Under the full-kind
assertion every model point in a target's box has exactly one coordinate point,
so the box has a well-defined preimage in coordinate space, although that
preimage is not a box. PMMH and MH decode each proposal and test every mapped
target against its box. A decoded point outside any box is rejected before the
prior and the likelihood are evaluated; no particle filter runs for it. The
chain then targets

$$
\pi(R(q))\,|\det DR(q)|\,\mathbf 1[R(q)\in B],
$$

where $\pi$ is the unnormalised posterior density in model parameters and $B$
the product of the boxes. This is the density, in coordinates, of the posterior
restricted to $B$, which is the distribution the same fit targets without a map:
there the scalar transforms confine each parameter to its box and the prior is
not renormalised to it (`docs/fit-toml.md`, "How `fit.toml` relates to the
model"). The two fits therefore have the same posterior, and the rejection is
exact, not an approximation. Three conditions make it so, and fit resolution
checks each: the full-kind assertion holds, so that no model point of $B$ lacks
a coordinate point; every chain starts inside $B$, which holds because starts
are drawn or written in model parameters and then encoded; and the method
accepts or rejects against a density, which is true of PMMH and MH. A rejected
proposal consumes no filter seed. The filter seed of step $n$ is a function of
the chain seed and $n$ alone
([`pmmh.rs`](https://github.com/vsbuffalo/camdl/blob/f34f8bd53c67ac749335572c6d2656aa5303a769/rust/crates/sim/src/inference/pmmh.rs#L721)),
so skipping one evaluation leaves every later seed as it was.

Each chain counts its out-of-box rejections, and the fit summary reports the
count beside the acceptance rate. A large count means the box cuts into the
region the chain explores; the remedy is a wider box or no map, and the count
makes that visible.

Exact rejection does not extend to the other methods. A gradient sampler needs a
target that is differentiable where it moves, and an indicator is not; IF2
perturbs every particle and has no accept step. Under those methods a selected
map with a boxed target is refused until support equivalence is established by a
rule that constructs the preimage. A prior whose density vanishes outside an
interval is a different thing from a box: the prior evaluator returns zero
density there and the proposal is rejected in the ordinary way.

**The London measles model.** The model intended for the first evaluation (§8)
declares the two rates the data inform jointly as plain numbers per year with
boxes in the model source, `sigma : positive in [14.45, 205]` and
`gamma : positive in [8, 1120]`, and its basic reproduction number as
`R0 : positive in [10, 189]`. A rule that refused every boxed target would
refuse this fit; exact rejection admits it. The map is written on the model's
own quantities, with the total in days:

```camdl
reparameterizations {
  #' Sample the latent and infectious rates as the sum of the two mean
  #' periods, in days, and the latent period's share of it.
  total_and_share {
    replaces = [sigma, gamma]

    coordinates {
      total : positive
      share : probability
    }

    to_model {
      sigma = 365.25 / (total * share)
      gamma = 365.25 / (total * (1 - share))
    }

    from_model {
      total = 365.25 / sigma + 365.25 / gamma
      share = (365.25 / sigma) / total
    }
  }
}
```

Here $|\det DR|=\text{total}\,\sigma^2\gamma^2/365.25^2$. The boxes are mean
latent periods between 1.8 and 25.3 days and mean infectious periods between
0.33 and 45.7 days. The lower box on `sigma` is not remote: in the PMMH pilot of
§8 one chain's draws of `sigma` reach 14.45, the bound. Out-of-box rejections
will therefore occur in this fit, and their count is part of what the evaluation
reports.

For custom expressions, the author asserts global equivalence. The first release
has no recognized maps, so every selected map is reported as **user asserted,
numerically checked** in inspection and provenance. Checks at points cannot
establish global coverage. For instance, $x=q^2$ on the entire real line has two
branches. The same expression on positive inputs has a valid positive inverse.

### Runtime validation

Every fit that selects a map validates it, and there is no setting that turns
the validation off. The checks use no random numbers, so two runs of one fit
check the same points and reach the same verdict.

**At fit resolution, before any chain starts.** Each selected map of $k$
coordinates is checked at two sets of points.

- _Coordinate side._ In the unconstrained values $z$ of the coordinates: the
  origin, the $4k$ axis points with one entry $\pm1$ or $\pm3$ and the rest
  zero, and, for $k\le6$, the $2^k$ corners with every entry $\pm2$. For the
  duration maps this spans totals from $e^{-3}$ to $e^{3}$ time units and shares
  from 0.047 to 0.953.
- _Model side._ The same design in the unconstrained values of the targets under
  their existing scalar transforms, so that every point lies inside the targets'
  boxes, together with every chain's start.

At each coordinate-side point the fit evaluates `to_model`, then `from_model` on
the result; at each model-side point, `from_model`, then `to_model`. Six
conditions must hold.

1. Every value is finite.
2. `to_model` returns a point strictly inside each target's kind.
3. `from_model` returns a point strictly inside each coordinate's kind. A
   `from_model` that is valid on half of the model's support fails here or at 4
   from a model-side point.
4. The round trip returns to where it started: $$
   |z'-z|\le\tau_{\text{rt}}\,(1+|z|)
   +64\,\varepsilon_{\text{f64}}\,\frac{1+|c|}{|C'(z)|}
   $$
   in every component, with both sides compared in unconstrained values, where a
   difference is a relative error in a positive quantity and an error in
   log-odds for a probability. The second term accounts for float64 rounding in
   the constrained coordinate $c=C(z)$ pulled back through $1/|C'(z)|$: it is
   negligible ($\ll 10^{-9}$) on interior points and prevents spurious halts at
   extreme bounded coordinates (such as a probability coordinate at $|z|\ge 20$,
   where $1-\operatorname{logistic}(z)$ loses mantissa bits), while remaining
   orders of magnitude below an $O(1)$ wrong-branch error. The $1$ in $1+|c|$ is
   an absolute rounding scale, for maps that add or subtract values of order
   one. It costs resolution for a positive coordinate below about $10^{-6}$: at
   $c=10^{-12}$ the check admits a relative error of about 1.4%.
5. The compiled Jacobian agrees with central differences. The differences are
   taken in the unconstrained values, where every step is a legal point: a step
   in a coordinate's own value could leave its domain near an end, and a step in
   $z$ cannot. With $T_i$ the scalar map of target $i$ onto the full range of
   its kind and $w=T^{-1}(\theta)$ the targets' unconstrained values, the matrix
   compared is

   $$
   S_{ij}=\frac{\partial w_i}{\partial z_j}=\frac{J_{ij}\,C_j'(z_j)}{T_i'(w_i)},
   $$

   computed on one side from the compiled $J$ and on the other from central
   differences of $w(z)$ with step $h=\eta\,(1+|z_j|)$. Each entry must agree to
   within $\tau_{\text{fd}}\,(1+|S_{ij}|)$.
6. The determinant of $J$ is nonzero and has the same sign at every point
   checked; the coordinate domain is connected, so a continuous nonsingular
   derivative cannot change sign on it. Conditioning is judged on $S$, not on
   $J$: the reciprocal condition number of $S$ must exceed $\tau_{\text{cond}}$.
   For positive quantities an entry of $S$ is a derivative of a logarithm with
   respect to a logarithm, so $S$ has no units, and the verdict is the same
   whether the model counts time in days or in years. The condition number of
   $J$ itself changes with the unit of every row and column, and a map between a
   rate per year and a duration in days would fail or pass on the choice of unit
   alone.

The constants are $\tau_{\text{rt}}=10^{-9}$, $\eta=10^{-6}$,
$\tau_{\text{fd}}=10^{-6}$ and $\tau_{\text{cond}}=10^{-12}$. Each is one named
constant in the module that owns the plan. They decide whether a run starts and
do not change what a run computes, so they are not part of a fit's identity, as
`prior_only` is not (`docs/fit-toml.md`).

**During the run.** Every decode checks conditions 1 and 2. If the scalar
constraint map $C(z)$ itself saturates a float64 endpoint before `to_model`
evaluates (for instance $\operatorname{logistic}(40)=1.0$ or $\exp(-800)=0.0$),
that outcome (`CoordinateOverflow`) is not a map fault: samplers reject the
extreme proposal as zero density and IF2 marks only that particle dead. At each
accepted point (and at the final NLopt optimum), the fit also applies
`from_model` to the decoded model point and checks condition 4 against the
proposal. A map with two coordinate points for one model point passes at fit
resolution when the design happens to lie on one branch; when the chain reaches
the other branch, `from_model` returns the first branch's point and the round
trip fails. The cost is two evaluations of a few scalar expressions per accepted
step, against a particle filter per step. A resumed chain checks its restored
point the same way.

**On failure** the fit stops. It does not reject the proposal and continue,
because a map that fails a check does not define the posterior the fit reports.
The message names the map, the condition, the point on both sides, the size of
the disagreement and the tolerance, and for condition 5 the output, the
coordinate and the two derivative values. A run's record (`run_inputs.json`, and
`pmmh_summary.json` / `mh_summary.json` when maps are selected) holds
`reparameterization_validation`, listing per selected map the number of points
checked (`points_checked`) and the largest unconstrained round-trip error seen
(`max_round_trip_err`).

## 5. Compiler and runtime architecture

Keep the model evaluator in its existing parameter space. Compile maps into a
typed catalog alongside the model. At fit resolution, construct a plan for the
selected blocks. This makes two kinds of error distinguishable. A malformed map
is a source error. A valid map selected for a fit with one target fixed is a fit
configuration error.

### Compiler output

These are proposed type sketches. They reuse expression and domain types
conceptually. Concrete names and serialization need review against the IR
schema.

```ocaml
type map_var = {
  local_id : int;
  name : string;
  domain : scalar_domain;
  dimension : dimension;
}

type derivative = Zero | Expr of expr

type parameter_map = {
  name : string;
  targets : param_id array;
  coordinates : map_var array;
  to_model : expr array;
  from_model : expr array;
  jacobian : derivative array array;
  provenance : source_span;
}
```

Lower coordinate references to scoped identifiers. No coordinate is appended to
the simulator's global parameter array. Store one expression per output in
canonical order. Preserve source spans for each assignment and derivative error.
A structural zero must be distinguishable from an unavailable derivative. Reject
unsupported first derivatives for this feature before emitting an executable
map.

Validate arity, dimensions, expression scopes and matrix shapes in both compiler
and IR reader. A malformed serialized map must never index arbitrary model
slots. The catalog is a required field of the IR, an empty list for a model that
declares no map. Adding it changes the schema, so `ir/VERSION` goes from 0.54 to
0.55 in one change with the OCaml and Rust IR types and every regenerated golden
(`.claude/rules/ir-schema.md`). There is no fallback for IR written before the
bump: the runtime refuses it, as it refuses any IR of another version.

### Resolved fit plan

```rust
struct ParameterPlan {
    free_to_model: Vec<ModelSlot>,
    active: Vec<ActiveVariable>,   // one scalar constraint map per z
    blocks: Vec<BlockPlan>,        // includes pass-through entries
}

enum BlockPlan {
    Scalar { active: ActiveSlot, model: ModelSlot },
    Joint {
        map: MapId,
        input: Vec<ActiveSlot>,
        output: Vec<ModelSlot>,
    },
}

struct MappedPoint {
    model: Vec<f64>,               // includes fixed entries
    log_det_constraint: f64,
    log_det_joint: f64,
}
```

Use distinct slot types. Never infer correspondence by zipping model parameters
with the active proposal vector. Make the plan immutable and use per-chain
scratch space for expressions, matrices and gradients. The model vector above
describes ownership logically. An implementation may reuse buffers.

The plan needs three operations.

| Operation                          | Responsibility                                                                           |
| ---------------------------------- | ---------------------------------------------------------------------------------------- |
| `encode(model) → z`                | Check fixed values, gather targets, evaluate `from_model` and invert scalar maps         |
| `decode(z) → MappedPoint`          | Constrain, evaluate maps, scatter model values, check domains and accumulate corrections |
| `pullback(z, grad_model) → grad_z` | Apply the chain rule and both determinant gradients for a Bayesian target                |

The likelihood and prior paths continue to consume the model vector. The current
scalar `prior_point(z)` can use exact log distances to bounds. For mapped
variables its old scalar $z$ is no longer available directly. Build a canonical
prior point from the model value and any stable log values available from the
map. Do not feed the logit of a share into a duration prior. Guard against
rounding a legal interior point to an endpoint. Prefer stable log expressions
such as $\log d_E=\log G+\log f$ when available.

### One PMMH iteration

```text
propose z_new using the covariance in active coordinates
decode z_new, retaining both log determinants
reject a point with a mapped target outside its box, and count it
evaluate the original joint prior at the full model point
reject a point of zero prior density before running the filter
estimate likelihood using the existing particle filter
form log target from likelihood, prior and both corrections
accept or retain the entire current state, including likelihood estimate
on acceptance, check the round trip of the accepted point
update adaptation in z and record draws in model parameters
```

Initial points, warm starts, retained points and resumed checkpoints must go
through the same plan. Preserve the existing seed schedule when a filter
evaluation is skipped. A failed map evaluation inside its asserted domain is a
diagnostic error. Do not silently turn an arithmetic failure into a
zero-probability proposal.

## 6. Differentiation and numerical evaluation

### Compute the matrix symbolically

Extend the OCaml IR differentiator with a target for scoped map inputs, or lower
them into an isolated parameter environment. Reuse its expression rules and
simplification. For each output $R_i$ and coordinate $q_j$, emit

$$
J_{ij}=\partial R_i/\partial q_j.
$$

For the weighted duration block this yields

$$
J=\begin{pmatrix}f&G\\(1-f)/c&-G/c\end{pmatrix},
\qquad \det J=-G/c.
$$

The negative sign is valid. The sampler uses $\log G-\log c$. The inverse exists
for initialization and validation. Differentiating it and adding its determinant
to the same target would cancel the required correction.

### A three-coordinate fixture with a closed form

The acceptance suite needs one map larger than two by two whose Jacobian,
determinant and determinant gradient are known exactly. Add the basic
reproduction number to the weighted duration block and sample it as its ratio to
the generation interval:

```camdl
reparameterizations {
  #' Sample the generation interval, the latent share of it, and R0 per unit
  #' of generation interval.
  generation_time_and_growth {
    replaces = [d_E, d_I, R0]

    coordinates {
      G : duration
      f : probability
      r : rate
    }

    to_model {
      d_E = G * f
      d_I = G * (1 - f) / 0.625
      R0  = r * G
    }

    from_model {
      G = d_E + 0.625 * d_I
      f = d_E / G
      r = R0 / G
    }
  }
}
```

With $c=0.625$,

$$
J=\begin{pmatrix}f&G&0\\(1-f)/c&-G/c&0\\r&0&G\end{pmatrix},
\qquad \det J=-G^2/c,
\qquad r_{\det}=\nabla_q\log|\det J|=(2/G,\,0,\,0).
$$

With $G=e^u$, $f=\operatorname{logistic}(v)$ and $r=e^w$, the two corrections
together are $\log d_E+\log d_I+\log R_0$, the correction for three
independently log-transformed positive parameters, as in the two-coordinate
case. At $d_E=8.5$, $d_I=5$, $R_0=15$: $G=11.625$, $f=68/93$, $r=15/11.625$,
$\log|\det J|=\log(216.225)$ and the combined correction is $\log(637.5)$. The
fixture checks the compiled Jacobian entry by entry against the matrix above,
the determinant and its sign, and the combined correction, at these values and
at the validation points of §4. It has a structural zero in each of two columns,
so it also tests that a zero entry is stored as a zero and not as an unavailable
derivative.

### Outputs that read other outputs

The weighted duration block can be written with one output reading the other,
and with the dependent line first:

```camdl
to_model {
  d_I = (G - d_E) / 0.625
  d_E = G * f
}
```

This is the same map, and it must compile to the same Jacobian. Write the
dependent output as $\theta_2=g(\theta_1,q)$. Its row of the Jacobian is the
total derivative

$$
\frac{\partial\theta_2}{\partial q_j}
=\frac{\partial g}{\partial q_j}
+\frac{\partial g}{\partial\theta_1}\frac{\partial\theta_1}{\partial q_j},
$$

which gives $((1-f)/c,\,-G/c)$ as before. A compiler that differentiates $g$
with `d_E` held constant drops the second term and emits the row $(1/c,\,0)$.

That error cannot be found by checking the determinant. Dropping the term
subtracts a multiple of the first row from the second, and a row operation of
that kind leaves a determinant unchanged: both matrices have $\det J=-G/c$. The
same holds for any number of outputs, because the dependency graph is acyclic
and each dropped term is a multiple of a row earlier in the topological order. A
sampler that uses only the value of the log determinant, as PMMH and MH do,
would therefore return the correct posterior from the wrong Jacobian, and the
first method to fail would be a gradient sampler, through the pulled-back
gradient $J^\mathsf{T}a$. The acceptance test for this case compares Jacobians
entry by entry: the block above and the block of §2 must give equal matrices at
every validation point, and the central-difference check of §4 (condition 5),
which compares entries, must fail on the row $(1/c,\,0)$.

### Evaluate the determinant numerically

For a scalar block use $\log|R'|$. For a dense block evaluate the derivative
entries, factor $PJ=LU$ with partial pivoting, and sum $\log|U_{ii}|$. Track the
sign from the pivot parity and signs of the diagonal. Never multiply the pivots
before taking a logarithm. Reuse the factorization for gradient calculations.
The cost per dense block is cubic in its dimension, apart from expression
evaluation.

An exact zero pivot, a nonfinite entry, and an ill-conditioned matrix are
different events. Under the initial smooth-inverse contract, a confirmed
singularity in the interior violates the map declaration. Report the block,
point and offending computation. For poor conditioning, report an estimate of
reciprocal condition number and the numerical units used. Recheck suspected sign
reversals away from roundoff. A confirmed sign reversal on a connected interior
contradicts the required nonsingular continuous derivative. A constant sign
alone does not prove injectivity.

### Differentiate the full target

Let $a=\nabla_\theta(\ell+b)$, $J=D R(q)$ and $C'$ denote the vector of scalar
derivatives. For one block the sampler needs

$$
\nabla_z h=C'\odot(J^\mathsf{T}a+r)
             +\nabla_z\sum_i\log|C_i'|,
\qquad
r_j=\operatorname{tr}\left(J^{-1}\frac{\partial J}{\partial q_j}\right).
$$

Here $\odot$ is elementwise multiplication. The first term pulls every
likelihood and prior derivative back through the joint map. The second
derivative of $R$ enters through $r$. A correct determinant value with a missing
determinant gradient is insufficient for gradient-based inference.

For the weighted duration example, $r=(1/G,0)$. A useful closed-form oracle with
$a=(a_E,a_I)$ is

$$
\frac{\partial h}{\partial u}=d_Ea_E+d_Ia_I+2,\qquad
\frac{\partial h}{\partial v}=Gf(1-f)(a_E-a_I/c)+1-2f.
$$

For dense blocks, obtain $W=J^{-\mathsf T}$ once by solving $J^\mathsf{T}W=I$
using the factorization. Contract $W$ with each derivative matrix,
$r_j=\sum_{i,l}W_{il}\partial_j J_{il}$. This costs $O(k^3)$ arithmetic for all
components after evaluating the derivatives. Solving a separate full matrix
system per component would cost $O(k^4)$. Generate second derivatives only when
needed, exploit structural zeros and shared subexpressions, and benchmark
compile time before setting a size limit.

For gradient methods, obtain derivatives of the **model-scale** objective before
applying the plan. A routine that already returns a scalar-transformed gradient
cannot be reused unchanged. Include all dependencies of hierarchical priors.
Refuse a selected map when its required gradient path is incomplete.

### Should users be able to supply a Jacobian?

The default and initial implementation derive it automatically. An optional
later declaration could serve as a check or a stable specialization, for example
in a model using days as its canonical time unit.

```camdl
# Optional future assertion within the weighted duration block
check_log_abs_det_to_model = log(G / (1 'days)) - log(0.625)
```

This compares against the joint correction alone in the stated numerical units.
It contributes no density. The day conversion matters because logarithms need
dimensionless arguments. If canonical units change, re-express the assertion in
those units.

A true override would let an author change the posterior while claiming to
change only the sampler. Defer that capability. A future optimization can
substitute an expression whose equivalence the compiler establishes. Numerical
agreement at a few points provides a test, not a proof. General custom density
terms and priors on derived quantities are distinct proposals.

## 7. Operation, inspection and reproducibility

A user should be able to ask both which map was selected and what it did at a
point. Proposed inspection commands are

```bash
camdl inspect model.camdl --reparameterization generation_time
camdl eval model.camdl --params start.toml --reparameterization generation_time
```

The first follows `camdl inspect --let NAME` and `--transition NAME`. `inspect`
passes its arguments to the compiler, which holds no parameter values, so it
prints what the source determines: input and output kinds, the derivative
expressions, both map directions and the methods that support the map. The
second is a report at a point, and belongs to `camdl eval`, the command that
evaluates a model's expressions at supplied parameter values without simulating
(language spec §21.3). It prints the two representations, both round-trip
errors, determinant sign, log absolute determinant and individual scalar
corrections. Label the reference measure for every reported density. Inspection
of a resolved fit should also show effective bounds and any support assumptions.

For a four-stage example at $d_E=8.5$, $d_I=5$, an expected report in day units
includes

| Field                             | Expected          |
| --------------------------------- | ----------------- |
| `G`, `f`                          | $11.625$, $68/93$ |
| Sign of joint determinant         | $-1$              |
| Joint log absolute determinant    | $\log(18.6)$      |
| Combined log absolute determinant | $\log(42.5)$      |
| Reported model parameters         | $8.5$, $5$        |

### A complete PMMH fit

The file below is a complete fit with a map selected. It is a fixture of the
command-line tests,
`rust/crates/cli/tests/fixtures/reparameterization/fit.toml`, with its model and
data beside it. The model is a small SEIR model that declares `d_E` and `d_I` as
in §2, `R0 : positive in [1, 20]` and a reporting probability `rho`, and
declares the maps `total_and_share` and `generation_time`; the data are one
simulated series. One test loads the file and runs a short fit under each of the
three selections (the file's, `--reparameterization generation_time` and
`--no-reparameterizations`), and a documentation test checks that the text below
is that file, so the example cannot drift from what the program accepts.

```toml
store = "results"

[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

# The problem: partition, starts, bounds and priors, all in model names.
[estimate]
d_E = { start = 8.0, prior = { log_normal = { mu = 2.14, sigma = 0.18 } } }
d_I = { start = 5.0, prior = { log_normal = { mu = 1.61, sigma = 0.30 } } }
R0 = { start = 4.0, prior = { log_uniform = { lower = 1.0, upper = 20.0 } } }
rho = { start = 0.5, prior = { beta = { alpha = 5.0, beta = 5.0 } } }

[fixed]
N0 = 100000

# The inference.
[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
particles = 200
iterations = 400
burn_in = 100
starts = "single"
reparameterizations = ["total_and_share"]

# Proposal SDs, in the unconstrained value of each active variable.
[method.proposal]
R0 = 0.1
rho = 0.1
d_E = 0.08            # read when no selected map replaces d_E
d_I = 0.08            # read when no selected map replaces d_I

[method.proposal.total_and_share]
total = 0.03          # log total: about 3% per step
share = 0.25          # logit share

[method.proposal.generation_time]
G = 0.03
f = 0.25
```

An inline table is written on one line, as TOML requires. `R0` is boxed in the
model, and no map in this file replaces it; the three-coordinate map of §6
would, and exact rejection would then apply to it.

With the map selected, the active vector is
`(total_and_share.total, total_and_share.share, R0, rho)`: a map's coordinates
stand where its earliest target stood, and untouched parameters keep their
places. The launch table prints this order with each variable's step and whether
the step was written or a default.

**Proposal scales.** A `[method.proposal]` entry is a proposal SD in the
unconstrained value of one active variable (`docs/fit-toml.md`, "Step sizes"). A
coordinate's entry is written in a sub-table named for its map,
`[method.proposal.total_and_share]`, and a coordinate left out takes the default
of its kind's scalar map, 0.25, as a parameter does. The same sub-table form
applies to `[method.perturbation]` when IF2 supports maps.

A scale is read only for a variable that is active under the selection in force.
The file above carries scales for `d_E` and `d_I` and for the coordinates of
both maps, and each selection reads its own. An entry for a replaced parameter
or for the coordinates of a declared map that is not selected is left unread,
and the launch table lists it as unused under this selection. This is the one
place where a `[method]` entry with nothing to do is not refused at load: the
entry has a use under another selection of the same file, and refusing it would
make a comparison from the command line require a second file. An entry that no
selection could read is still refused: a map the model does not declare, a
coordinate its map does not declare, or a map whose targets are not all
estimated. A scale is never carried from a parameter to a coordinate or back,
since a step in log duration and a step in logit share are different quantities.

**Precedence.** The selection is resolved in this order, and the first source
that applies decides.

1. `--no-reparameterizations` on `fit run` selects none, whatever the file says.
2. `--reparameterization NAME`, given once or more, replaces the file's list.
   The two lists are not merged: `--reparameterization generation_time` beside a
   file that selects `total_and_share` fits with `generation_time` alone. The
   two flags are mutually exclusive: the argument parser refuses a command line
   that gives both, before any file is read.
3. `[method] reparameterizations = [...]` in the fit file.
4. With none of these, no map is selected.

This is the rule every `[method]` flag follows: a flag overrides one key of
`[method]`, and a flag the method does not read is refused, so
`--reparameterization` under a method that does not support maps stops the run.
The resolved selection, whichever source it came from, is what the run's
identity and its record hold, so a selection made on the command line and the
same selection written in the file are one run. There are no command-line flags
for proposal SDs, for parameters or for coordinates; they are written in the
file.

**Method settings.** Starts and bounds stay in model names. Proposal scales and
covariance belong to the active vector. Use qualified names such as
`generation_time.G` for coordinates in the launch table and in optional
diagnostic columns. Report the active ordering even when default scales are
used.

**Identity.** A fit has two identities and they stay separate. The scientific
model's identity covers the dynamics, the observation model, the priors, the
data and the free/fixed partition; a declared map, selected or not, is not part
of it. The inference plan's identity covers the method, its settings and the
resolved selection of maps. Two fits that differ only in their selection have
the same model identity and different run identities, which is what lets a
comparison state that the two runs fitted one model. Keep a source digest for
the entire file. Separately identify the scientific model and the resolved
inference plan. The latter includes selected declarations, constants, ordering,
transforms, tuning and the relevant compiler/runtime semantics version. Adding
an unused map should leave scientific equivalence intact. Selecting a different
map must change the fit key. An older cache that cannot represent this
distinction must conservatively miss. Derived expressions can be omitted from
semantic hashes only if their generating inputs and algorithm version are
captured. Review the actual cache migration separately from the IR version bump.

**Restarts.** Store the plan fingerprint, active values and order, canonical
point, current likelihood estimate, adaptation and random state. Exact resume
requires a matching plan. A different selection can use a canonical point as a
fresh start with fresh adaptation. It cannot inherit the previous sampler state.
Default posterior diagnostics compare canonical quantities. Optional alternative
columns make a poorly identified direction visible without changing the
parameter file format.

**Errors should identify a remedy.** For example, “Map `generation_time`
requires all of [d_E, d_I] free, but `d_E` is fixed in this fit. Remove the map
from this fit or select a compatible one.” A derivative failure should identify
the output, input and unsupported subexpression.

## 8. Implementation and acceptance

Start with an internal plan reproducing existing scalar transforms. Keep the
no-selection path compatible, including seeded behavior where the same operation
order is retained. Add compilation and inspection next. Enable one complete
inference path, PMMH, before extending coverage. The first version supports
disjoint scalar blocks of fixed size. Explicit ordered composition, arrays and
automatic inversion can follow demonstrated needs.

| Stage | Deliverable                                         | Acceptance condition                                                                                            |
| ----- | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| 1     | Scalar plan, typed maps, fit resolution, inspection | No-map regressions pass. Invalid scopes, bounds and selections fail with a clear explanation.                   |
| 2     | PMMH, then ordinary MH                              | Density oracles, prior-only sampling, joint posterior tests, warm starts and resume pass for each enabled path. |
| 3     | Likelihood optimization and IF2                     | Pointwise likelihood invariance, defined perturbation scales and no accidental penalty from either determinant. |
| 4     | Gradient samplers                                   | Full target gradient agrees with independent numerical and analytic derivatives for every enabled backend.      |

A method that cannot honor a selected map must stop before running. An unused
declaration does not disable any backend.

### Tests that can detect a changed scientific model

1. **Exact prior oracle.** Use the two independent unit exponentials of §1 with
   a constant likelihood. The selected fit must recover
   $s\sim\mathrm{Gamma}(2,\mathrm{rate}=1)$ and $f\sim\mathrm{Uniform}(0,1)$
   independently. Omitting the joint correction gives mean total 1. Counting it
   twice gives 3. Both mutations must fail.
2. **A posterior with data.** Add $n$ Poisson observations of mean $s$ with
   total count $K$. Then $s\mid y\sim\mathrm{Gamma}(2+K,\mathrm{rate}=1+n)$ and
   $f$ remains independent uniform. With counts 3, 5 and 6 the posterior mean
   total is 4. Verify canonical means of 2 each and covariance $-7/6$ using the
   conditional uniform share. This tests likelihood wiring as well as prior
   transport.
3. **Pointwise identity.** For both duration maps and the gain example, compare
   the decoded model, log prior, likelihood and each correction against an
   independent implementation. Include nonadjacent targets, one untouched
   bounded scalar, two simultaneous blocks and reordered declarations. Compare
   densities in a common measure.
4. **Inverse and derivative checks.** Exercise both round trips, Jacobian
   products and finite differences at deterministic interior and near-boundary
   points. Use one-sided or domain-aware steps where needed. Compare the full
   gradient with the closed forms above. An incorrect inverse, a transposed
   derivative matrix and a missing determinant gradient must each trigger a
   failure. Include the three-coordinate fixture of §6, checked against its
   closed forms, and the block of §6 whose `d_I` reads `d_E`, written in both
   line orders: its Jacobian must equal that of the direct form entry by entry,
   and a differentiator that holds `d_E` constant must fail the entry comparison
   although its determinant is correct.
5. **Support and errors.** Test partial profiles, conflicting selections,
   unsupported expressions, narrowed bounds, singular maps, an omitted inverse
   branch and a mapping that covers too little of the model domain. Test each
   condition of the runtime validation with a map built to fail it alone,
   including a `from_model` valid on half the support and a two-branch map that
   passes at fit resolution and fails at an accepted point. For exact rejection,
   repeat the prior oracle of test 1 with both targets boxed to $(0.5, 3)$: the
   selected fit and the no-map fit must agree with the exponentials truncated to
   the box, whose mean is $1.2764$ for each target, and a fit that accepts
   out-of-box points must fail. No numerical fixture is a general proof of
   global validity.
6. **Reproducibility.** Check that changing only the selection separates fit
   identities and that interrupted runs resume consistently. Run identity is
   tested on four edits of one model and fit: adding a map that no fit selects,
   and editing an equation of an unselected map, must each leave the run id of a
   no-map fit and of a fit that selects a different map unchanged; editing an
   equation of the selected map must change the run id; and editing only a map's
   `#'` doc comment must change neither. Verify that changing the map refuses
   exact resume while a canonical warm start succeeds.

### The first scientific evaluation

The evaluation uses the current London measles research repository
(`london-measles`), not the earlier standalone port of He et al.'s model, which
fits 1,096 weeks from 1944 and has a PGAS configuration only.

- **Model.** `models/he2010_reff.camdl`: He, Ionides and King's (2010)
  stochastic SEIR model with the initial state written through the effective
  reproduction number at the start. It has one latent and one infectious stage.
- **Data and window.** The weekly notifications for London, fitted over the
  training years, 1 January 1950 to 1 January 1961 (`config/periods.tsv`): 574
  weeks. The years 1961 to 1964 are held out and are not used here.
- **Fit.** `models/fits/he2010_reff_pmmh_pilot.toml`: PMMH with 12 estimated
  parameters, 8 chains, 10,000 particles and 3,000 iterations, with `mu` and
  `iota` fixed.

That pilot has been run without a map, and it is the baseline. Its chains did
not agree: $\widehat R$ was 2.08 for `sigma` and 2.36 for `gamma`, with bulk
effective sample sizes of 11 and 10 from 1,600 kept draws, and 3.73 for
`amplitude`. The latent and infectious rates are therefore among the
worst-mixing parameters of the fit this proposal is meant to help, though not
the worst, and a map on them alone cannot be expected to repair `amplitude` or
`cohort`.

Compare that fit with the same fit under `total_and_share` (§4). For this model
the generation-time map and total-and-share coincide ($c=1$); the
generation-time comparison needs a model with staged infectious periods, which
is a second scientific model and is written as one.

**Likelihood variance.** PMMH depends on the variance of the particle filter's
log-likelihood estimate. Measured over the training window with 32 independent
filter runs at each of three of the pilot's starting points:

| Particles | Start 1 | Start 4 | Start 8 |
| --------: | ------: | ------: | ------: |
|     1,000 |    2.24 |    3.83 |    2.67 |
|     2,000 |    1.27 |    1.83 |    2.44 |
|     5,000 |    1.06 |    1.68 |    1.16 |
|    10,000 |    0.85 |    1.12 |    0.70 |
|    20,000 |    0.58 |    1.10 |    0.56 |

Each entry is the standard deviation of the 32 log-likelihood estimates, and
with 32 runs it is itself uncertain by about one part in eight. The runs used
camdl at `fca740e24` and a single base seed. At 10,000 particles, the count the
pilot fit uses, the standard deviation is between 0.70 and 1.12 at all three
points, inside the range of about 1 to 1.5 in which PMMH is usually run. At
2,000 particles it is above 1.5 at two of the three points. The comparison
therefore keeps 10,000 particles; the measurement gives no reason to pay for
20,000, which improved one point of three.

Check posterior agreement in $d_E,d_I,G$ and other model parameters before
interpreting speed. Report Monte Carlo uncertainty, rank-normalized split
$\widehat R$, bulk and tail effective sample sizes per hour, and movement
between modes. If chains disagree, investigate convergence, particle noise and
support before attributing a difference to the model. Equal posterior
distributions are the correctness criterion. Better mixing is an empirical
result to be measured.

## 9. Implementation references and shipped deviations

The implementation baseline before this feature is
[camdl at f34f8bd5](https://github.com/vsbuffalo/camdl/tree/f34f8bd53c67ac749335572c6d2656aa5303a769).
The following links are pinned to that baseline for historical comparison.

- [Language specification](https://github.com/vsbuffalo/camdl/blob/f34f8bd53c67ac749335572c6d2656aa5303a769/docs/camdl-language-spec.md)
  — parameter declarations, units and prior semantics. The table in §20.4
  previously said of reparameterization "not supported as a separate input; a
  different parameterization is written in the model"; §20.5 now documents the
  implemented `reparameterizations { }` block.
- [Fit specification](https://github.com/vsbuffalo/camdl/blob/f34f8bd53c67ac749335572c6d2656aa5303a769/docs/camdl-inference-spec.md)
  — fit structure, bounds and free/fixed partition in §3.
- [Symbolic differentiation interface](https://github.com/vsbuffalo/camdl/blob/f34f8bd53c67ac749335572c6d2656aa5303a769/ocaml/lib/ir/autodiff.mli)
  — derivative and simplification entry points.
- [Scalar transforms and prior points](https://github.com/vsbuffalo/camdl/blob/f34f8bd53c67ac749335572c6d2656aa5303a769/rust/crates/sim/src/inference/types.rs#L296)
  — constraint corrections and stable log distances.
- [PMMH](https://github.com/vsbuffalo/camdl/blob/f34f8bd53c67ac749335572c6d2656aa5303a769/rust/crates/sim/src/inference/pmmh.rs#L607)
  — initialization, proposal decoding, prior evaluation, Jacobian summation and
  acceptance.

**Recorded deviations from the original draft.**

1. **All four stages landed together.** Rather than landing PMMH/MH first and
   deferring IF2, NLopt, and PGAS/NUTS to later PRs, all four stages of §8
   landed in one split commit series (IR 0.55, runtime core, PMMH/MH + CLI,
   IF2/NLopt, PGAS/NUTS) with paired measurements in
   [`docs/dev/notes/2026-12-14-fit-reparameterizations-measurement.md`](../notes/2026-12-14-fit-reparameterizations-measurement.md).
2. **Coordinate float64 saturation (`CoordinateOverflow`).** Proposals where
   $C(z)$ saturates a float64 boundary before `to_model` executes are treated as
   zero-density rejections (or dead particles in IF2) rather than fatal map
   faults (§4).
3. **Round-trip precision floor.** Condition 4 adds the float64 rounding term
   $64\,\varepsilon_{\text{f64}}(1+|c|)/|C'(z)|$ so extreme probability
   coordinates ($|z|\ge 20$) do not spuriously halt a chain while order-1 branch
   errors still fail (§4).
4. **Active-variable ordering.** Each selected joint block sits at the position
   of its earliest target in the model's free-parameter order rather than
   listing all mapped coordinates before untouched scalars (§7).
5. **Continuous kinds only.** `count` and `instant` are refused as coordinate or
   target kinds in both the OCaml compiler and Rust IR validator.
6. **DAG sharing in IR.** Dependent outputs in `to_model` / `from_model` share
   intermediate nodes via `to_model_shared` / `from_model_shared` (`MShared` /
   `MapExpr::Shared`) with chain-rule differentiation and explicit node caps,
   avoiding exponential IR blowup on chained dependent outputs.
