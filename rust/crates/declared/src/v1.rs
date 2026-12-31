//! Reads a declared-model document of schema version 1.
//!
//! Version 1 differs from the current version in how it records a `where`
//! guard. It has a form for each kind of comparison (two names equal, two names
//! different, a table cell against a number or a name) and holds every name in
//! them as a plain string. This module rewrites each guard as a
//! [`Guard::Cmp`](crate::Guard::Cmp), whose names carry what they refer to, and
//! reads the result as a document of the current version. The rest of the
//! document is read as it stands.
//!
//! What a name in a guard refers to is recoverable from the document. The
//! compiler accepts only an index variable or a level name there, and resolves
//! an index variable first, so a name bound by the declaration or by an
//! enclosing `sum` is an index variable and any other name in the document's
//! dimensions is a level. The table of a cell comparison is a table. A name
//! that is none of these is recorded as [`NameKind::Unresolved`], which a diff
//! reports as a dependency it cannot follow.
//!
//! The rewriting is done on the generic JSON value, before the typed read: a
//! guard sits in transitions, interventions and any `sum` of any expression,
//! and the typed document has no place for the version 1 forms. A guard that is
//! not one of those forms, a `cmp` included, makes the document malformed. The
//! `order_by` of a dimension, a `level(D)` table and an `advance(D)` action
//! have one spelling in every version, so a document labelled 1 that holds one
//! is read with it.

use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{malformed, DeclaredError, DeclaredModel, ExprTree, IndexBinding, IndexItem, NameKind, NameRef, RelOp};

pub(crate) const SCHEMA_VERSION: u32 = 1;

/// A version 1 guard, as written.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Guard {
    /// `a == b`.
    Eq { lhs: String, rhs: String },
    /// `a != b`.
    Neq { lhs: String, rhs: String },
    /// `table[i, j] < 50`.
    Table { table: String, indices: Vec<String>, op: RelOp, operand: Operand },
    And { lhs: Box<Guard>, rhs: Box<Guard> },
    Or { lhs: Box<Guard>, rhs: Box<Guard> },
}

/// The right-hand side of a version 1 table-cell comparison.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Operand {
    Num { value: f64 },
    Name { name: String },
}

/// Reads the text of a document whose `schema_version` is 1.
pub(crate) fn read(text: &str) -> Result<DeclaredModel, DeclaredError> {
    let mut members: Map<String, Value> = serde_json::from_str(text).map_err(malformed)?;
    members.insert("schema_version".to_string(), Value::from(crate::SCHEMA_VERSION));
    let mut document = Value::Object(members);
    let mut names = Names { levels: levels_of(&document), index_vars: Vec::new() };
    names.rewrite_guards(&mut document).map_err(malformed)?;
    serde_json::from_value(document).map_err(malformed)
}

/// Every level of every dimension the document declares.
fn levels_of(document: &Value) -> BTreeSet<String> {
    let entries = |v: &Value, key: &str| v[key].as_array().cloned().unwrap_or_default();
    entries(document, "dimensions")
        .iter()
        .flat_map(|dimension| entries(dimension, "levels"))
        .filter_map(|level| level.as_str().map(str::to_string))
        .collect()
}

/// The index variables an object binds for its own members: a declaration's
/// `indices` or `bindings`, or the variable of a `sum`.
fn bound_by(members: &Map<String, Value>) -> Vec<String> {
    let mut bound = Vec::new();
    for key in ["indices", "bindings"] {
        for item in members.get(key).and_then(Value::as_array).into_iter().flatten() {
            // The `indices` of a reference such as `S[a]` are index items, not
            // binders, and bind nothing.
            match IndexBinding::deserialize(item) {
                Ok(IndexBinding::In { var, .. } | IndexBinding::Compartments { var }) => bound.push(var),
                Ok(IndexBinding::Consecutive { var, var_next, .. }) => bound.extend([var, var_next]),
                Err(_) => {}
            }
        }
    }
    if members.contains_key("body") {
        bound.extend(members.get("var").and_then(Value::as_str).map(str::to_string));
    }
    bound
}

/// What the names of a guard can refer to at one place in the document.
struct Names {
    levels: BTreeSet<String>,
    /// The index variables in scope, outermost first.
    index_vars: Vec<String>,
}

impl Names {
    /// Rewrites every guard under `value` and returns whether there was one.
    /// The names an expression reads include those of its guards, so the
    /// `reads` list of each expression that holds one is computed again.
    fn rewrite_guards(&mut self, value: &mut Value) -> Result<bool, serde_json::Error> {
        let mut rewritten = false;
        match value {
            Value::Array(items) => {
                for item in items {
                    rewritten |= self.rewrite_guards(item)?;
                }
            }
            Value::Object(members) => {
                let outer = self.index_vars.len();
                self.index_vars.extend(bound_by(members));
                for (key, member) in members.iter_mut() {
                    if key != "guard" {
                        rewritten |= self.rewrite_guards(member)?;
                    } else if !member.is_null() {
                        *member = serde_json::to_value(self.guard(Guard::deserialize(&*member)?))?;
                        rewritten = true;
                    }
                }
                self.index_vars.truncate(outer);
                if rewritten && members.contains_key("reads") {
                    if let Some(tree) = members.get("tree") {
                        let reads = ExprTree::deserialize(tree)?.names_read();
                        members.insert("reads".to_string(), serde_json::to_value(reads)?);
                    }
                }
            }
            _ => {}
        }
        Ok(rewritten)
    }

    fn guard(&self, guard: Guard) -> crate::Guard {
        let compare = |lhs, op, rhs| crate::Guard::Cmp { lhs: Box::new(lhs), op, rhs: Box::new(rhs) };
        match guard {
            Guard::Eq { lhs, rhs } => compare(self.name(lhs), RelOp::Eq, self.name(rhs)),
            Guard::Neq { lhs, rhs } => compare(self.name(lhs), RelOp::Ne, self.name(rhs)),
            Guard::Table { table, indices, op, operand } => {
                let cell = ExprTree::Index {
                    name: NameRef { name: table, kind: NameKind::Table },
                    indices: indices
                        .into_iter()
                        .map(|index| IndexItem::Positional { value: self.name(index) })
                        .collect(),
                };
                let operand = match operand {
                    Operand::Num { value } => ExprTree::Const { value },
                    Operand::Name { name } => self.name(name),
                };
                compare(cell, op, operand)
            }
            Guard::And { lhs, rhs } => {
                crate::Guard::And { lhs: Box::new(self.guard(*lhs)), rhs: Box::new(self.guard(*rhs)) }
            }
            Guard::Or { lhs, rhs } => {
                crate::Guard::Or { lhs: Box::new(self.guard(*lhs)), rhs: Box::new(self.guard(*rhs)) }
            }
        }
    }

    fn name(&self, name: String) -> ExprTree {
        let kind = if self.index_vars.contains(&name) {
            NameKind::IndexVar
        } else if self.levels.contains(&name) {
            NameKind::Level
        } else {
            NameKind::Unresolved
        };
        ExprTree::Ident { name: NameRef { name, kind } }
    }
}
