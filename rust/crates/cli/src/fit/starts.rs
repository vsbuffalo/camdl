//! Where a method's chains begin: the `starts` key of `[method]`.
//!
//! The top-level split is the fact a reader of `fit summary` needs: are the
//! starts a *distribution* (one independent draw per chain) or a *point*
//! (every chain at one vector)? R̂ compares between-chain disagreement to
//! within-chain variance, so chains that begin at one point begin in perfect
//! agreement and an R̂ near 1 is guaranteed by construction (Gelman, Vehtari,
//! McElreath et al. 2026, §30.5). The type makes that fact a variant rather
//! than a property one has to know per rule, so every consumer that reports a
//! between-chain statistic can ask one question of it.
//!
//! Wire form — a bare string for the parameterless rules, a one-key inline
//! table for the sourced ones:
//!
//! ```toml
//! starts = "from_prior"                   # one draw per chain from the priors
//! starts = { from_posterior = "@base" }   # one posterior row of @base per chain
//! starts = { from_posterior = "@base", chains = [0, 2] }  # rows of chains 0 and 2 only
//! starts = { from_table = "starts.tsv" }  # row i of starts.tsv for chain i
//! starts = { from_mle = "@mle" }          # every chain at @mle's estimate
//! starts = { from_params = "theta.toml" } # every chain at a hand-written point
//! ```
//!
//! The CLI spells the same rules as `--starts from_prior` and
//! `--starts from_posterior=@base` — a name, or a name and a source — and the
//! chain subset as `--starts-chains 0,2`.
//!
//! When the key is absent the rule is resolved against the problem: `from_prior`
//! when every estimated parameter declares a prior, `uniform_unconstrained`
//! otherwise ([`crate::fit::config_v2::Method::resolve_starts`]).

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::chain_selection::{ChainSelection, Polarity};

/// A fit reference or a file, as written: `@label`, a fit-id hash prefix, a
/// run directory, a `fit.toml` path, or — for `from_posterior` — a draws TSV.
/// Resolved where it is consumed (`crate::fit::chain_starts`), never here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Handle(pub String);

/// Non-negative finite float with canonical bit equality (`-0.0` normalized to
/// `+0.0`), used for `from_fit`'s `jitter` standard deviation so [`Spread`] and
/// [`ChainStarts`] keep `Eq`.
#[derive(Debug, Clone, Copy)]
pub struct NonNegFinite(f64);

impl NonNegFinite {
    pub fn new(v: f64) -> Result<Self, String> {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("expected a finite non-negative number, got {v}"));
        }
        Ok(Self(if v == 0.0 { 0.0 } else { v }))
    }

    pub fn value(self) -> f64 {
        self.0
    }

    pub fn is_zero(self) -> bool {
        self.0 == 0.0
    }
}

impl PartialEq for NonNegFinite {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for NonNegFinite {}

impl std::fmt::Display for NonNegFinite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Serialize for NonNegFinite {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_f64(self.0)
    }
}

/// Start-independence ancestry carried across multi-stage `from_fit` runs.
///
/// Prevents a point-start fit (`single`, `from_mle`, `from_params`) from
/// acquiring apparent independent multi-start evidence by fanning out through
/// `from_fit`, and keeps external-table starts (`from_table`) distinct from
/// verified independent draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StartAncestry {
    /// Chains descend from distinct, independently drawn starts
    /// (`uniform`, `uniform_unconstrained`, `lhs`, `from_prior`,
    /// `from_posterior`).
    Independent,
    /// Every chain descends from one shared starting point (`single`,
    /// `from_mle`, `from_params`, or a `from_fit` run whose source ancestry
    /// was `PointShared`).
    PointShared,
    /// Chains descend from an analyst-supplied `from_table` whose row-to-row
    /// independence camdl cannot verify.
    UnknownExternal,
}

impl StartAncestry {
    pub fn as_str(self) -> &'static str {
        match self {
            StartAncestry::Independent => "independent",
            StartAncestry::PointShared => "point_shared",
            StartAncestry::UnknownExternal => "unknown_external",
        }
    }

    /// The intrinsic ancestry of a non-`from_fit` rule (for `from_fit`,
    /// ancestry is inherited from the source fit's provenance).
    pub fn of_rule(rule: &ChainStarts) -> Self {
        match rule {
            ChainStarts::Point(_) => StartAncestry::PointShared,
            ChainStarts::Spread(Spread::FromTable { .. }) => StartAncestry::UnknownExternal,
            ChainStarts::Spread(_) => StartAncestry::Independent,
        }
    }
}

/// Parse `--starts-top N`: positive integer (`>= 1`).
pub fn parse_starts_top(s: &str) -> Result<usize, String> {
    let n: usize = s.trim().parse().map_err(|_| {
        format!("--starts-top expects a positive integer (>= 1), got `{s}`")
    })?;
    if n == 0 {
        return Err("--starts-top must be at least 1, got 0".to_string());
    }
    Ok(n)
}

/// Parse `--starts-jitter SIGMA`: finite non-negative float.
pub fn parse_starts_jitter(s: &str) -> Result<NonNegFinite, String> {
    let v: f64 = s.trim().parse().map_err(|_| {
        format!("--starts-jitter expects a finite non-negative number, got `{s}`")
    })?;
    NonNegFinite::new(v).map_err(|e| format!("--starts-jitter: {e}"))
}

/// Apply `--starts-top`, `--starts-jitter`, and `--starts-distinct-origins` to
/// the starts rule in force; only `from_fit` and `from_profile` accept them.
pub fn apply_from_fit_options(
    rule: Option<ChainStarts>,
    top: Option<usize>,
    jitter: Option<NonNegFinite>,
    distinct_origins: bool,
    run: &str,
) -> Result<Option<ChainStarts>, String> {
    if top.is_none() && jitter.is_none() && !distinct_origins {
        return Ok(rule);
    }
    let mut flags = Vec::new();
    if top.is_some() { flags.push("--starts-top"); }
    if jitter.is_some() { flags.push("--starts-jitter"); }
    if distinct_origins { flags.push("--starts-distinct-origins"); }
    let flags_str = flags.join(", ");
    let rule = rule.ok_or_else(|| format!(
        "{flags_str} qualifies a `from_fit` or `from_profile` rule, and this {run} names no \
         starts rule; add `--starts from_fit=@handle` or `--starts from_profile=@handle`"
    ))?;
    rule.with_from_fit_options(top, jitter, distinct_origins)
        .map(Some)
        .map_err(|e| format!("{flags_str}: {e}"))
}

/// The CLI spelling of a `from_posterior` chain subset, `--starts-chains
/// 0,1,2,4`: a [`ChainSelection`] that keeps the named chains.
///
/// The reason to name chains is a source diagnosed as multimodal: some chains
/// sit in a mode with negligible posterior weight, and the next run should
/// start from the ones that agree. The subset is judged by its own R̂ when the
/// source is resolved (`crate::fit::chain_starts::resolve_starts`).
pub fn parse_starts_chains(s: &str) -> Result<ChainSelection, String> {
    ChainSelection::parse(s, Polarity::Keep, "--starts-chains")
}

/// Apply `--starts-chains` to the starts rule in force, `rule` (from
/// `--starts`, or a fit config's `starts`): only a `from_posterior` rule takes
/// a chain subset. `run` names what has no rule when `rule` is absent
/// (`"fit"`, `"profile"`). `fit run` and `profile` both qualify their rule
/// here, so the flag means one thing on both.
pub fn apply_starts_chains(
    rule: Option<ChainStarts>,
    subset: &ChainSelection,
    run: &str,
) -> Result<ChainStarts, String> {
    let rule = rule.ok_or_else(|| format!(
        "--starts-chains {} restricts a `from_posterior` rule, and this {run} names no \
         starts rule; add `--starts from_posterior=@handle`",
        subset.ids_csv()))?;
    rule.with_chains(subset.clone()).map_err(|e| format!("--starts-chains: {e}"))
}

impl std::fmt::Display for Handle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Where a method's chains begin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChainStarts {
    /// One independent draw per chain. The between-chain comparison R̂ makes
    /// is a comparison.
    Spread(Spread),
    /// Every chain at one vector. R̂ is not assessable; `fit summary` says so.
    Point(Point),
}

/// The spread rules: each chain gets its own point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Spread {
    /// Stan's initialization: an i.i.d. draw on the unconstrained scale
    /// (radius 2), mapped into the bounds. Boundary-avoiding and
    /// scale-invariant; the default when a parameter lacks a prior.
    UniformUnconstrained,
    /// Latin-hypercube stratified within the bounds, transform-aware.
    Lhs,
    /// Chain 0..N uniform within the bounds.
    Uniform,
    /// One draw per chain from each parameter's prior. The default when every
    /// estimated parameter declares one.
    FromPrior,
    /// One row per chain from a posterior cloud, a fit handle whose leaf
    /// wrote `draws.tsv` or a draws TSV: the rows are put in a seeded random
    /// order and drawn without replacement, reusing rows only when there are
    /// fewer rows than chains.
    /// `chains` restricts the cloud to those source chains' rows.
    FromPosterior { source: Handle, chains: Option<ChainSelection> },
    /// Top-k chain end points of a stored optimizer or IF2 fit (`if2`, `nl-*`),
    /// fanned out across chains `0..n_chains`: chains `0..k` are bit-exact
    /// copies, chains `k..n_chains` are jittered on each parameter's canonical
    /// unconstrained scale.
    FromFit {
        source: Handle,
        top: Option<usize>,
        jitter: Option<NonNegFinite>,
        distinct_origins: bool,
    },
    /// Top-k per-cell end points of a stored `camdl profile` invocation (label
    /// or output manifest), matched by focal parameter values and fanned out
    /// across starts `0..n_starts`: starts `0..k` are bit-exact copies, starts
    /// `k..n_starts` are jittered on each parameter's canonical unconstrained
    /// scale. Applies to `camdl profile` only.
    FromProfile {
        source: Handle,
        top: Option<usize>,
        jitter: Option<NonNegFinite>,
        distinct_origins: bool,
    },
    /// One row per chain from an analyst-supplied TSV of start points:
    /// chain `i` starts at row `i` (0-based, no shuffle and no redraw).
    /// The file must have at least as many rows as chains and one column
    /// per estimated parameter.
    FromTable { path: PathBuf },
}

/// The point rules: every chain at one vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Point {
    /// `[estimate].start`, else the model's declared value. Wire `"single"`.
    Declared,
    /// The point estimate of a stored fit, read from its `fit_state.toml`.
    FromMle { source: Handle },
    /// A hand-written flat params TOML (top-level `name = value` lines).
    FromParams { path: PathBuf },
}

/// The two-way fact `fit_state.toml` records beside the rule's tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChainStartsKind {
    Spread,
    Point,
}

impl ChainStartsKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ChainStartsKind::Spread => "spread",
            ChainStartsKind::Point => "point",
        }
    }
}

/// The bare spellings, for error messages.
pub const BARE_RULES: &str = "uniform_unconstrained, lhs, uniform, from_prior, single";
/// The sourced spellings, for error messages.
pub const SOURCED_RULES: &str =
    "{ from_posterior = \"@handle\" } (optionally with `chains = [..]`), \
     { from_fit = \"@handle\" } (optionally with `top`, `jitter`, `distinct_origins`), \
     { from_profile = \"@handle\" } (optionally with `top`, `jitter`, `distinct_origins`), \
     { from_table = \"starts.tsv\" }, { from_mle = \"@handle\" }, \
     { from_params = \"params.toml\" }";

impl ChainStarts {
    /// The default when the problem gives no reason to prefer the prior.
    pub fn uniform_unconstrained() -> Self {
        ChainStarts::Spread(Spread::UniformUnconstrained)
    }

    pub fn from_prior() -> Self {
        ChainStarts::Spread(Spread::FromPrior)
    }

    pub fn kind(&self) -> ChainStartsKind {
        match self {
            ChainStarts::Spread(_) => ChainStartsKind::Spread,
            ChainStarts::Point(_) => ChainStartsKind::Point,
        }
    }

    /// Does this rule put every chain at the same point?
    pub fn is_point(&self) -> bool {
        matches!(self, ChainStarts::Point(_))
    }

    /// Does this rule draw from a starts RNG (so `[method] starts_seed` affects
    /// the generated starts)?
    pub fn uses_starts_seed(&self) -> bool {
        match self {
            ChainStarts::Spread(
                Spread::UniformUnconstrained
                | Spread::Lhs
                | Spread::Uniform
                | Spread::FromPrior
                | Spread::FromPosterior { .. },
            ) => true,
            ChainStarts::Spread(
                Spread::FromFit { jitter, .. } | Spread::FromProfile { jitter, .. },
            ) => jitter.is_some_and(|j| !j.is_zero()),
            ChainStarts::Point(_) | ChainStarts::Spread(Spread::FromTable { .. }) => false,
        }
    }

    /// The rule's tag: the bare spelling, or the sourced rule's key. One
    /// spelling per rule across `fit_state.toml`, `chain_starts.tsv` and
    /// `run.json`.
    pub fn tag(&self) -> &'static str {
        match self {
            ChainStarts::Spread(Spread::UniformUnconstrained) => "uniform_unconstrained",
            ChainStarts::Spread(Spread::Lhs) => "lhs",
            ChainStarts::Spread(Spread::Uniform) => "uniform",
            ChainStarts::Spread(Spread::FromPrior) => "from_prior",
            ChainStarts::Spread(Spread::FromPosterior { .. }) => "from_posterior",
            ChainStarts::Spread(Spread::FromFit { .. }) => "from_fit",
            ChainStarts::Spread(Spread::FromProfile { .. }) => "from_profile",
            ChainStarts::Spread(Spread::FromTable { .. }) => "from_table",
            ChainStarts::Point(Point::Declared) => "single",
            ChainStarts::Point(Point::FromMle { .. }) => "from_mle",
            ChainStarts::Point(Point::FromParams { .. }) => "from_params",
        }
    }

    /// The rule as a run's identity hashes it. A sourced rule is its kind
    /// alone (`"from_mle"`): the source it read is identity through the run's
    /// `deps` — the source run's id and the consumed file's digest — so
    /// `@scout`, the scout's leaf directory and a prefix of its run id key one
    /// run. The handle as typed is recorded, unhashed, as `starts_source` in
    /// the run's `run_inputs.json`. A parameterless rule hashes as it
    /// serializes.
    ///
    /// A chain subset is not carried by the deps — the dep is the whole
    /// `draws.tsv`'s digest — so it is hashed here: `from_posterior` with
    /// `chains` keys as `{"from_posterior": {"chains": [..]}}`, distinct from
    /// the whole-cloud rule and from every other subset. Without `chains` the
    /// value is the bare tag, the same value as a rule that never had a
    /// subset. The list
    /// is the kept chain ids as plain integers, built here rather than
    /// serialized from the selection, so a change to [`ChainSelection`]'s
    /// representation cannot re-key a run.
    pub fn identity_value(&self) -> serde_json::Value {
        if let Some(chains) = self.chains() {
            return serde_json::json!({ self.tag(): { "chains": kept_ids(chains) } });
        }
        if let ChainStarts::Spread(
            Spread::FromFit { top, jitter, distinct_origins, .. }
            | Spread::FromProfile { top, jitter, distinct_origins, .. },
        ) = self
        {
            let jitter = jitter.filter(|j| !j.is_zero());
            if top.is_none() && jitter.is_none() && !*distinct_origins {
                return serde_json::Value::String(self.tag().to_string());
            }
            let mut opts = serde_json::Map::new();
            if let Some(t) = *top {
                opts.insert("top".into(), serde_json::json!(t));
            }
            if let Some(j) = jitter {
                opts.insert("jitter".into(), serde_json::json!(j.value()));
            }
            if *distinct_origins {
                opts.insert("distinct_origins".into(), serde_json::json!(true));
            }
            return serde_json::json!({ self.tag(): opts });
        }
        match self.source() {
            Some(_) => serde_json::Value::String(self.tag().to_string()),
            None => serde_json::to_value(self).unwrap_or(serde_json::Value::Null),
        }
    }

    /// Apply fan-out qualifiers (`top`, `jitter`, `distinct_origins`).
    /// Only `from_fit` and `from_profile` accept these options; any other rule is refused.
    pub fn with_from_fit_options(
        self,
        top: Option<usize>,
        jitter: Option<NonNegFinite>,
        distinct_origins: bool,
    ) -> Result<Self, String> {
        if let Some(0) = top {
            return Err("`top` must be at least 1, got 0".to_string());
        }
        match self {
            ChainStarts::Spread(Spread::FromFit {
                source,
                top: cur_top,
                jitter: cur_jitter,
                distinct_origins: cur_distinct,
            }) => Ok(ChainStarts::Spread(Spread::FromFit {
                source,
                top: top.or(cur_top),
                jitter: jitter.or(cur_jitter),
                distinct_origins: cur_distinct || distinct_origins,
            })),
            ChainStarts::Spread(Spread::FromProfile {
                source,
                top: cur_top,
                jitter: cur_jitter,
                distinct_origins: cur_distinct,
            }) => Ok(ChainStarts::Spread(Spread::FromProfile {
                source,
                top: top.or(cur_top),
                jitter: jitter.or(cur_jitter),
                distinct_origins: cur_distinct || distinct_origins,
            })),
            other => Err(format!(
                "rule is `{}`; `top`, `jitter`, and `distinct_origins` apply only to `from_fit` \
                 or `from_profile`. Write `starts = {{ from_fit = \"@handle\", ... }}` or \
                 `--starts from_fit=@handle` (or `from_profile=@handle` on `camdl profile`)",
                other.tag()
            )),
        }
    }

    /// The source chains a `from_posterior` rule is restricted to, if any.
    pub fn chains(&self) -> Option<&ChainSelection> {
        match self {
            ChainStarts::Spread(Spread::FromPosterior { chains, .. }) => chains.as_ref(),
            _ => None,
        }
    }

    /// Restrict the rule to `chains` of its source: the `--starts-chains`
    /// flag. Only `from_posterior` draws per-chain rows, so any other rule
    /// refuses, naming what it is. The selection names the chains to start
    /// from, so it must keep them.
    pub fn with_chains(self, chains: ChainSelection) -> Result<Self, String> {
        if chains.polarity() != Polarity::Keep {
            return Err(format!(
                "a starts chain subset names the chains to start from; got a selection \
                 that drops chains {}", chains.ids_csv()));
        }
        match self {
            ChainStarts::Spread(Spread::FromPosterior { source, .. }) => {
                Ok(ChainStarts::Spread(Spread::FromPosterior { source, chains: Some(chains) }))
            }
            other => Err(format!(
                "chain subset `{}` given, but the starts rule is `{}`: only `from_posterior` \
                 draws rows from a source's chains. Write `--starts from_posterior=@handle` \
                 (or `starts = {{ from_posterior = \"@handle\", chains = [..] }}`)",
                chains.ids_csv(), other.tag()
            )),
        }
    }

    /// The handle or path a sourced rule reads, as written; `None` for the
    /// parameterless rules.
    pub fn source(&self) -> Option<String> {
        match self {
            ChainStarts::Spread(Spread::FromPosterior { source, .. })
            | ChainStarts::Spread(Spread::FromFit { source, .. })
            | ChainStarts::Spread(Spread::FromProfile { source, .. })
            | ChainStarts::Point(Point::FromMle { source }) => Some(source.0.clone()),
            ChainStarts::Spread(Spread::FromTable { path })
            | ChainStarts::Point(Point::FromParams { path }) => {
                Some(path.to_string_lossy().into_owned())
            }
            _ => None,
        }
    }

    /// The rule as a reader of `fit.toml` would write it: the tag, then the
    /// source when there is one (`from_mle @mle`).
    pub fn spelled(&self) -> String {
        if let ChainStarts::Spread(
            Spread::FromFit { source, top, jitter, distinct_origins }
            | Spread::FromProfile { source, top, jitter, distinct_origins },
        ) = self
        {
            let mut s = format!("{} {}", self.tag(), source.0);
            if let Some(t) = top {
                s.push_str(&format!(" top {t}"));
            }
            if let Some(j) = jitter.filter(|j| !j.is_zero()) {
                s.push_str(&format!(" jitter {}", j.value()));
            }
            if *distinct_origins {
                s.push_str(" distinct_origins");
            }
            return s;
        }
        match (self.source(), self.chains()) {
            (Some(src), Some(ch)) => format!("{} {} chains {}", self.tag(), src, ch.ids_csv()),
            (Some(src), None) => format!("{} {}", self.tag(), src),
            (None, _) => self.tag().to_string(),
        }
    }

    /// One clause for `fit summary`'s header, saying which of the two things
    /// the chains were given.
    pub fn describe(&self) -> String {
        match self.kind() {
            ChainStartsKind::Spread => {
                format!("{} (one independent draw per chain)", self.spelled())
            }
            ChainStartsKind::Point => format!("{} (every chain at one point)", self.spelled()),
        }
    }

    /// Parse one wire spelling: a bare rule name, or a sourced rule with its
    /// source. Shared by the TOML deserializer (bare string / one-key table)
    /// and the CLI (`name` / `name=source`).
    fn from_parts(name: &str, source: Option<&str>) -> Result<Self, String> {
        let bare = |rule: ChainStarts| match source {
            None => Ok(rule),
            Some(src) => Err(format!(
                "`{name}` takes no source (got `{src}`); write `starts = \"{name}\"`"
            )),
        };
        let sourced = |what: &str| -> Result<String, String> {
            match source {
                Some(src) if !src.trim().is_empty() => Ok(src.trim().to_string()),
                _ => Err(format!(
                    "`{name}` needs {what}: write `starts = {{ {name} = \"…\" }}` in \
                     fit.toml or `--starts {name}=…` on the command line"
                )),
            }
        };
        match name {
            "uniform_unconstrained" | "uniform-unconstrained" => {
                bare(ChainStarts::Spread(Spread::UniformUnconstrained))
            }
            "lhs" => bare(ChainStarts::Spread(Spread::Lhs)),
            "uniform" => bare(ChainStarts::Spread(Spread::Uniform)),
            "from_prior" | "from-prior" => bare(ChainStarts::Spread(Spread::FromPrior)),
            "single" => bare(ChainStarts::Point(Point::Declared)),
            "from_posterior" | "from-posterior" => {
                let src = sourced("a fit handle or a draws TSV")?;
                Ok(ChainStarts::Spread(Spread::FromPosterior { source: Handle(src), chains: None }))
            }
            "from_fit" | "from-fit" => {
                let src = sourced("a stored optimizer/IF2 fit handle")?;
                Ok(ChainStarts::Spread(Spread::FromFit {
                    source: Handle(src),
                    top: None,
                    jitter: None,
                    distinct_origins: false,
                }))
            }
            "from_profile" | "from-profile" => {
                let src = sourced("a stored profile label (@label) or output manifest path")?;
                Ok(ChainStarts::Spread(Spread::FromProfile {
                    source: Handle(src),
                    top: None,
                    jitter: None,
                    distinct_origins: false,
                }))
            }
            "from_table" | "from-table" => {
                let src = sourced("a start-points TSV path")?;
                if src.starts_with('@') {
                    return Err(format!(
                        "`from_table` reads a TSV file of start points, not a fit handle (`{src}`); \
                         use `starts = {{ from_posterior = \"{src}\" }}` to start from a stored fit's posterior"
                    ));
                }
                Ok(ChainStarts::Spread(Spread::FromTable { path: PathBuf::from(src) }))
            }
            "from_mle" | "from-mle" => {
                let src = sourced("a fit handle")?;
                Ok(ChainStarts::Point(Point::FromMle { source: Handle(src) }))
            }
            "from_params" | "from-params" => {
                let src = sourced("a flat params TOML path")?;
                Ok(ChainStarts::Point(Point::FromParams { path: PathBuf::from(src) }))
            }
            "survey_top_k" => Err(
                "`survey_top_k` was removed with the command that wrote its input. Run a \
                 short fit and start from its cloud with `starts = { from_posterior = \
                 \"@handle\" }`, or use `from_prior`."
                    .to_string(),
            ),
            // A bare number is most likely meant as a count of starts. Say
            // which flag carries the count rather than listing rules at
            // someone who meant a number.
            other if other.parse::<u32>().is_ok() => Err(format!(
                "`starts` is the rule the chains begin from, not how many there are, \
                 and `{other}` is a number. On `camdl profile` the count of \
                 independent starts per grid point is `--n-starts {other}`; on \
                 `camdl fit run` the number of chains is `[method] chains`. The rules \
                 are {BARE_RULES}, or a sourced rule {SOURCED_RULES}."
            )),
            other => Err(format!(
                "unknown starts rule `{other}`; expected one of {BARE_RULES}, or a sourced \
                 rule {SOURCED_RULES}"
            )),
        }
    }
}

impl std::fmt::Display for ChainStarts {
    /// The tag alone — what `chain_starts.tsv`'s `source` column and
    /// `fit_state.toml`'s `chain_init_source` carry.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.tag())
    }
}

impl std::str::FromStr for ChainStarts {
    type Err = String;

    /// The CLI grammar: `name`, or `name=source`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        match s.split_once('=') {
            Some((name, source)) => ChainStarts::from_parts(name.trim(), Some(source)),
            None => ChainStarts::from_parts(s, None),
        }
    }
}

/// The two shapes the key takes on the wire.
#[derive(Deserialize)]
#[serde(untagged)]
enum Wire {
    Bare(String),
    Table(BTreeMap<String, WireValue>),
}

/// A table entry: a rule's source (string), `from_posterior`'s `chains` (list
/// of chain ids), or `from_fit`'s `top` (int), `jitter` (number), and
/// `distinct_origins` (bool).
#[derive(Deserialize)]
#[serde(untagged)]
enum WireValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Source(String),
    Chains(Vec<i64>),
}

impl<'de> Deserialize<'de> for ChainStarts {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        match Wire::deserialize(de).map_err(|_| {
            D::Error::custom(format!(
                "`starts` is a bare rule name ({BARE_RULES}) or a one-key table \
                 ({SOURCED_RULES})"
            ))
        })? {
            Wire::Bare(name) => ChainStarts::from_parts(&name, None).map_err(D::Error::custom),
            Wire::Table(mut map) => {
                // Qualifiers: `chains` (`from_posterior`); `top`, `jitter`,
                // `distinct_origins` (`from_fit`). Every other key names a rule.
                let chains = map.remove("chains");
                let top_raw = map.remove("top");
                let jitter_raw = map.remove("jitter");
                let distinct_raw = map.remove("distinct_origins");
                if map.len() != 1 {
                    return Err(D::Error::custom(format!(
                        "`starts` names one sourced rule, got {} keys ({}); expected one of \
                         {SOURCED_RULES}",
                        map.len(),
                        map.keys().cloned().collect::<Vec<_>>().join(", ")
                    )));
                }
                let (name, source) = map.into_iter().next().expect("one entry");
                let source = match source {
                    WireValue::Source(s) => s,
                    _ => return Err(D::Error::custom(format!(
                        "`starts.{name}` is a source (a fit handle or a file path), not a list or scalar"
                    ))),
                };
                let mut rule = ChainStarts::from_parts(&name, Some(&source)).map_err(D::Error::custom)?;
                if let Some(ch_val) = chains {
                    rule = match ch_val {
                        WireValue::Chains(ids) => {
                            let ids = ids
                                .into_iter()
                                .map(|i| usize::try_from(i).map_err(|_| format!(
                                    "`chains` lists {i}: chain ids are counted from 0")))
                                .collect::<Result<Vec<_>, _>>()
                                .map_err(D::Error::custom)?;
                            let subset = ChainSelection::from_ids(ids, Polarity::Keep, "`chains`")
                                .map_err(D::Error::custom)?;
                            rule.with_chains(subset).map_err(D::Error::custom)?
                        }
                        WireValue::Source(s) => return Err(D::Error::custom(format!(
                            "`chains` is a list of chain ids (`chains = [0, 1]`), got the string `{s}`"
                        ))),
                        _ => return Err(D::Error::custom(
                            "`chains` must be a list of chain ids (`chains = [0, 1]`)"
                        )),
                    };
                }
                let top = match top_raw {
                    None => None,
                    Some(WireValue::Int(n)) if n >= 1 => Some(usize::try_from(n).map_err(|_| {
                        D::Error::custom(format!("`top` value {n} is out of range"))
                    })?),
                    Some(WireValue::Int(n)) => return Err(D::Error::custom(format!(
                        "`top` must be a positive integer (>= 1), got {n}"
                    ))),
                    Some(_) => return Err(D::Error::custom(
                        "`top` must be a positive integer (`top = 8`)"
                    )),
                };
                let jitter = match jitter_raw {
                    None => None,
                    Some(WireValue::Float(x)) => Some(
                        NonNegFinite::new(x).map_err(|e| D::Error::custom(format!("`jitter`: {e}")))?
                    ),
                    Some(WireValue::Int(n)) => Some(
                        NonNegFinite::new(n as f64).map_err(|e| D::Error::custom(format!("`jitter`: {e}")))?
                    ),
                    Some(_) => return Err(D::Error::custom(
                        "`jitter` must be a finite non-negative number (`jitter = 0.05`)"
                    )),
                };
                let distinct_origins = match distinct_raw {
                    None => false,
                    Some(WireValue::Bool(b)) => b,
                    Some(_) => return Err(D::Error::custom(
                        "`distinct_origins` must be a boolean (`distinct_origins = true`)"
                    )),
                };
                if top.is_some() || jitter.is_some() || distinct_raw.is_some() {
                    rule = rule
                        .with_from_fit_options(top, jitter, distinct_origins)
                        .map_err(D::Error::custom)?;
                }
                Ok(rule)
            }
        }
    }
}

impl Serialize for ChainStarts {
    /// The same shape a user writes, so the identity payload's bytes match a
    /// hand-written equivalent: a bare string, or a one-key map.
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        match self {
            ChainStarts::Spread(
                Spread::FromFit { source, top, jitter, distinct_origins }
                | Spread::FromProfile { source, top, jitter, distinct_origins },
            ) => {
                use serde::ser::SerializeMap;
                let n = 1
                    + usize::from(top.is_some())
                    + usize::from(jitter.is_some())
                    + usize::from(*distinct_origins);
                let mut m = ser.serialize_map(Some(n))?;
                m.serialize_entry(self.tag(), &source.0)?;
                if let Some(t) = top {
                    m.serialize_entry("top", t)?;
                }
                if let Some(j) = jitter {
                    m.serialize_entry("jitter", j)?;
                }
                if *distinct_origins {
                    m.serialize_entry("distinct_origins", &true)?;
                }
                m.end()
            }
            _ => match self.source() {
                None => ser.serialize_str(self.tag()),
                Some(src) => {
                    use serde::ser::SerializeMap;
                    let chains = self.chains();
                    let mut m = ser.serialize_map(Some(1 + usize::from(chains.is_some())))?;
                    m.serialize_entry(self.tag(), &src)?;
                    if let Some(ch) = chains {
                        m.serialize_entry("chains", &kept_ids(ch))?;
                    }
                    m.end()
                }
            },
        }
    }
}

/// The chain ids a start-side selection keeps, as plain integers: the shape
/// `fit.toml` spells and the identity value hashes.
pub fn kept_ids(chains: &ChainSelection) -> Vec<usize> {
    chains.ids().iter().map(|c| c.0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keep(ids: Vec<usize>) -> ChainSelection {
        ChainSelection::from_ids(ids, Polarity::Keep, "`chains`").unwrap()
    }

    #[derive(Deserialize, Serialize)]
    struct Doc {
        starts: ChainStarts,
    }

    fn parse(s: &str) -> Result<ChainStarts, String> {
        toml::from_str::<Doc>(s).map(|d| d.starts).map_err(|e| e.to_string())
    }

    #[test]
    fn bare_rules_parse_to_their_variant() {
        assert_eq!(
            parse("starts = \"uniform_unconstrained\"").unwrap(),
            ChainStarts::Spread(Spread::UniformUnconstrained)
        );
        assert_eq!(parse("starts = \"lhs\"").unwrap(), ChainStarts::Spread(Spread::Lhs));
        assert_eq!(parse("starts = \"uniform\"").unwrap(), ChainStarts::Spread(Spread::Uniform));
        assert_eq!(parse("starts = \"from_prior\"").unwrap(), ChainStarts::Spread(Spread::FromPrior));
        assert_eq!(parse("starts = \"single\"").unwrap(), ChainStarts::Point(Point::Declared));
    }

    #[test]
    fn sourced_rules_parse_from_a_one_key_table() {
        assert_eq!(
            parse("starts = { from_posterior = \"@base\" }").unwrap(),
            ChainStarts::Spread(Spread::FromPosterior { source: Handle("@base".into()), chains: None })
        );
        assert_eq!(
            parse("starts = { from_table = \"starts.tsv\" }").unwrap(),
            ChainStarts::Spread(Spread::FromTable { path: PathBuf::from("starts.tsv") })
        );
        assert_eq!(
            parse("starts = { from_mle = \"@mle\" }").unwrap(),
            ChainStarts::Point(Point::FromMle { source: Handle("@mle".into()) })
        );
        assert_eq!(
            parse("starts = { from_params = \"theta.toml\" }").unwrap(),
            ChainStarts::Point(Point::FromParams { path: PathBuf::from("theta.toml") })
        );
        let err = parse("starts = { from_table = \"@base\" }").unwrap_err();
        assert!(err.contains("not a fit handle") && err.contains("from_posterior"), "{err}");
        let err = parse("starts = { from_table = \"starts.tsv\", chains = [0] }").unwrap_err();
        assert!(err.contains("only `from_posterior`"), "{err}");
    }

    #[test]
    fn a_sourced_rule_written_bare_says_what_it_needs() {
        let err = parse("starts = \"from_mle\"").unwrap_err();
        assert!(err.contains("needs a fit handle"), "{err}");
        assert!(err.contains("{ from_mle = "), "{err}");
    }

    #[test]
    fn a_bare_rule_with_a_source_is_refused() {
        let err = parse("starts = { lhs = \"x\" }").unwrap_err();
        assert!(err.contains("takes no source"), "{err}");
    }

    #[test]
    fn survey_top_k_is_named_as_removed() {
        let err = parse("starts = \"survey_top_k\"").unwrap_err();
        assert!(err.contains("removed"), "{err}");
        assert!(err.contains("from_posterior"), "{err}");
    }

    #[test]
    fn an_unknown_rule_lists_the_spellings() {
        let err = parse("starts = \"lhss\"").unwrap_err();
        assert!(err.contains("unknown starts rule `lhss`"), "{err}");
        assert!(err.contains("uniform_unconstrained"), "{err}");
        assert!(err.contains("from_params"), "{err}");
    }

    #[test]
    fn a_two_key_table_is_refused() {
        let err = parse("starts = { from_mle = \"@a\", from_posterior = \"@b\" }").unwrap_err();
        assert!(err.contains("one sourced rule"), "{err}");
    }

    /// gh#1056: `chains` qualifies `from_posterior`, is normalized to sorted
    /// order, and round-trips through the wire form a user writes.
    #[test]
    fn from_posterior_takes_a_chain_subset() {
        let r = parse("starts = { from_posterior = \"@base\", chains = [4, 0, 2] }").unwrap();
        assert_eq!(r, ChainStarts::Spread(Spread::FromPosterior {
            source: Handle("@base".into()),
            chains: Some(keep(vec![0, 2, 4])),
        }));
        assert_eq!(kept_ids(r.chains().unwrap()), vec![0, 2, 4]);
        assert_eq!(r.spelled(), "from_posterior @base chains 0,2,4");
        let back = toml::to_string(&Doc { starts: r.clone() }).unwrap();
        assert_eq!(parse(&back).unwrap(), r, "{back}");
    }

    #[test]
    fn a_chain_subset_is_refused_where_it_cannot_apply() {
        for (toml, want) in [
            ("starts = { from_mle = \"@m\", chains = [0] }", "only `from_posterior`"),
            ("starts = { from_posterior = \"@b\", chains = [] }", "names no chain"),
            ("starts = { from_posterior = \"@b\", chains = [1, 1] }", "chain 1 twice"),
            ("starts = { from_posterior = \"@b\", chains = [-1] }", "counted from 0"),
            ("starts = { from_posterior = \"@b\", chains = \"0,1\" }", "list of chain ids"),
            ("starts = { chains = [0, 1] }", "one sourced rule"),
        ] {
            let err = parse(toml).expect_err(toml);
            assert!(err.contains(want), "{toml}: {err}");
        }
    }

    #[test]
    fn the_cli_chain_list_parses_and_with_chains_refuses_other_rules() {
        assert_eq!(kept_ids(&parse_starts_chains("0, 2,1").unwrap()), vec![0, 1, 2]);
        assert!(parse_starts_chains("0,x").unwrap_err().contains("not a chain id"));
        assert!(parse_starts_chains("").unwrap_err().contains("names no chain"));
        // An empty token is refused, as `--exclude-chains` refuses it.
        let e = parse_starts_chains("0,,1").unwrap_err();
        assert!(e.contains("--starts-chains") && e.contains("empty chain id"), "{e}");
        assert!(parse_starts_chains("1,1").unwrap_err().contains("chain 1 twice"));
        let sub = keep(vec![0]);
        let err = ChainStarts::from_prior().with_chains(sub.clone()).unwrap_err();
        assert!(err.contains("from_prior") && err.contains("only `from_posterior`"), "{err}");
        let post = "from_posterior=@b".parse::<ChainStarts>().unwrap().with_chains(sub).unwrap();
        assert_eq!(kept_ids(post.chains().unwrap()), vec![0]);
        // A dropping selection cannot qualify a start rule.
        let drop = ChainSelection::parse_exclude("0").unwrap();
        let err = "from_posterior=@b".parse::<ChainStarts>().unwrap().with_chains(drop).unwrap_err();
        assert!(err.contains("drops chains 0"), "{err}");
    }

    /// The subset is identity (the dep is the whole `draws.tsv`, so nothing
    /// else would key it); the whole-cloud rule's value is the bare tag.
    #[test]
    fn a_chain_subset_enters_the_identity_value_and_only_then() {
        let whole = "from_posterior=@b".parse::<ChainStarts>().unwrap();
        assert_eq!(whole.identity_value(), serde_json::json!("from_posterior"));
        let a = whole.clone().with_chains(keep(vec![2, 0])).unwrap();
        let b = whole.clone().with_chains(keep(vec![0, 2])).unwrap();
        let c = whole.clone().with_chains(keep(vec![0, 1])).unwrap();
        assert_eq!(a.identity_value(), serde_json::json!({"from_posterior": {"chains": [0, 2]}}));
        assert_eq!(a.identity_value(), b.identity_value(), "order is not meaningful");
        assert_ne!(a.identity_value(), c.identity_value());
        assert_ne!(a.identity_value(), whole.identity_value());
    }

    #[test]
    fn the_cli_grammar_is_name_or_name_equals_source() {
        assert_eq!("from_prior".parse::<ChainStarts>().unwrap(), ChainStarts::from_prior());
        assert_eq!(
            "from_posterior=@base".parse::<ChainStarts>().unwrap(),
            ChainStarts::Spread(Spread::FromPosterior { source: Handle("@base".into()), chains: None })
        );
        assert_eq!(
            "from_mle=results/fits/x-1234/pgas-abcd/seed_1-ef01".parse::<ChainStarts>().unwrap(),
            ChainStarts::Point(Point::FromMle {
                source: Handle("results/fits/x-1234/pgas-abcd/seed_1-ef01".into())
            })
        );
        let err = "from_mle".parse::<ChainStarts>().unwrap_err();
        assert!(err.contains("--starts from_mle=…"), "{err}");
    }

    #[test]
    fn serialization_round_trips_in_the_written_shape() {
        for src in [
            "starts = \"lhs\"",
            "starts = \"from_prior\"",
            "starts = { from_posterior = \"@base\" }",
            "starts = { from_table = \"starts.tsv\" }",
            "starts = { from_mle = \"@mle\" }",
            "starts = { from_params = \"p.toml\" }",
        ] {
            let parsed = parse(src).unwrap();
            let json = serde_json::to_value(&parsed).unwrap();
            let back: ChainStarts = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(back, parsed, "{src} -> {json}");
        }
        assert_eq!(
            serde_json::to_value(ChainStarts::from_prior()).unwrap(),
            serde_json::json!("from_prior")
        );
        assert_eq!(
            serde_json::to_value(ChainStarts::Point(Point::FromMle {
                source: Handle("@mle".into())
            }))
            .unwrap(),
            serde_json::json!({ "from_mle": "@mle" })
        );
    }

    #[test]
    fn point_and_spread_are_told_apart() {
        assert!(ChainStarts::Point(Point::Declared).is_point());
        assert!(ChainStarts::Point(Point::FromParams { path: "p".into() }).is_point());
        assert!(!ChainStarts::Spread(Spread::Uniform).is_point());
        assert!(!ChainStarts::Spread(Spread::FromPosterior { source: Handle("@a".into()), chains: None }).is_point());
        assert!(!ChainStarts::Spread(Spread::FromTable { path: "s.tsv".into() }).is_point());
        assert_eq!(ChainStarts::from_prior().kind().as_str(), "spread");
        assert_eq!(ChainStarts::Point(Point::Declared).kind().as_str(), "point");
    }

    #[test]
    fn the_tag_is_one_spelling_per_rule_and_has_no_hyphen() {
        for rule in [
            ChainStarts::Spread(Spread::UniformUnconstrained),
            ChainStarts::Spread(Spread::Lhs),
            ChainStarts::Spread(Spread::Uniform),
            ChainStarts::Spread(Spread::FromPrior),
            ChainStarts::Spread(Spread::FromPosterior { source: Handle("@a".into()), chains: None }),
            ChainStarts::Spread(Spread::FromFit {
                source: Handle("@a".into()),
                top: None,
                jitter: None,
                distinct_origins: false,
            }),
            ChainStarts::Spread(Spread::FromProfile {
                source: Handle("@a".into()),
                top: None,
                jitter: None,
                distinct_origins: false,
            }),
            ChainStarts::Spread(Spread::FromTable { path: "s.tsv".into() }),
            ChainStarts::Point(Point::Declared),
            ChainStarts::Point(Point::FromMle { source: Handle("@a".into()) }),
            ChainStarts::Point(Point::FromParams { path: "p".into() }),
        ] {
            let tag = rule.tag();
            assert!(!tag.contains('-'), "{tag}");
            assert_eq!(rule.to_string(), tag);
            // The bare tag parses back to the rule's shape (with a dummy
            // source for the sourced ones).
            let back = ChainStarts::from_parts(tag, rule.source().as_deref()).unwrap();
            assert_eq!(back.tag(), tag);
        }
    }

    #[test]
    fn describe_says_spread_or_point() {
        assert_eq!(
            ChainStarts::from_prior().describe(),
            "from_prior (one independent draw per chain)"
        );
        assert_eq!(
            ChainStarts::Point(Point::FromMle { source: Handle("@mle".into()) }).describe(),
            "from_mle @mle (every chain at one point)"
        );
    }

    #[test]
    fn from_fit_parses_options_round_trips_and_keys_identity() {
        let plain = parse("starts = { from_fit = \"@scout\" }").unwrap();
        assert_eq!(plain.identity_value(), serde_json::json!("from_fit"));
        let zero_jitter = parse("starts = { from_fit = \"@scout\", jitter = 0, distinct_origins = false }").unwrap();
        assert_eq!(zero_jitter.identity_value(), plain.identity_value());

        let full = parse("starts = { from_fit = \"@scout\", top = 8, jitter = 0.05, distinct_origins = true }").unwrap();
        assert_eq!(
            full,
            ChainStarts::Spread(Spread::FromFit {
                source: Handle("@scout".into()),
                top: Some(8),
                jitter: Some(NonNegFinite::new(0.05).unwrap()),
                distinct_origins: true,
            })
        );
        assert_eq!(full.spelled(), "from_fit @scout top 8 jitter 0.05 distinct_origins");
        assert_eq!(
            full.identity_value(),
            serde_json::json!({"from_fit": {"top": 8, "jitter": 0.05, "distinct_origins": true}})
        );
        let back = toml::to_string(&Doc { starts: full.clone() }).unwrap();
        assert_eq!(parse(&back).unwrap(), full, "{back}");

        for (toml, want) in [
            ("starts = { from_fit = \"@s\", top = 0 }", ">= 1"),
            ("starts = { from_fit = \"@s\", top = -2 }", ">= 1"),
            ("starts = { from_fit = \"@s\", jitter = -0.1 }", "non-negative"),
            ("starts = { from_fit = \"@s\", distinct_origins = \"yes\" }", "boolean"),
            ("starts = { from_mle = \"@s\", top = 4 }", "only to `from_fit`"),
            ("starts = { from_fit = \"@s\", chains = [0] }", "only `from_posterior`"),
            ("starts = { from_fit = \"@s\", bogus = 1 }", "one sourced rule"),
        ] {
            let err = parse(toml).expect_err(toml);
            assert!(err.contains(want), "{toml}: {err}");
        }

        let prof = parse("starts = { from_profile = \"@stage1\", top = 10, jitter = 0.05, distinct_origins = true }").unwrap();
        assert_eq!(
            prof,
            ChainStarts::Spread(Spread::FromProfile {
                source: Handle("@stage1".into()),
                top: Some(10),
                jitter: Some(NonNegFinite::new(0.05).unwrap()),
                distinct_origins: true,
            })
        );
        assert_eq!(prof.spelled(), "from_profile @stage1 top 10 jitter 0.05 distinct_origins");
        assert_eq!(
            prof.identity_value(),
            serde_json::json!({"from_profile": {"top": 10, "jitter": 0.05, "distinct_origins": true}})
        );
        let back_prof = toml::to_string(&Doc { starts: prof.clone() }).unwrap();
        assert_eq!(parse(&back_prof).unwrap(), prof, "{back_prof}");
    }
}
