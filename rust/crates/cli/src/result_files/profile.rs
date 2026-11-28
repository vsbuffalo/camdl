//! The files of a profile point.

use super::{find, Files, Format, ParseFile, ResultFile, Role};
use crate::profile_store::{ProfilePoint, MLE_FILE, PROVENANCE_FILE};

/// The files of a profile point (`profile_point`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProfilePointFile {
    /// `mle.toml`: the point's final log-likelihood, the profiled value and
    /// the other estimates.
    Mle,
    /// `provenance.json`, the point's settings as resolved (provenance).
    Provenance,
}

impl ProfilePointFile {
    pub(crate) const ALL: [ProfilePointFile; 2] = [ProfilePointFile::Mle, ProfilePointFile::Provenance];
}

impl ResultFile for ProfilePointFile {
    fn logical(&self) -> String {
        match self {
            ProfilePointFile::Mle => "mle",
            ProfilePointFile::Provenance => "provenance",
        }
        .into()
    }
    fn stored(&self) -> String {
        match self {
            ProfilePointFile::Mle => MLE_FILE,
            ProfilePointFile::Provenance => PROVENANCE_FILE,
        }
        .into()
    }
    fn role(&self) -> Role {
        match self {
            ProfilePointFile::Mle => Role::Result,
            ProfilePointFile::Provenance => Role::Provenance,
        }
    }
    fn format(&self) -> Format {
        match self {
            ProfilePointFile::Mle => Format::Toml,
            ProfilePointFile::Provenance => Format::Json,
        }
    }
    fn about(&self) -> &'static str {
        match self {
            ProfilePointFile::Mle => "`final_loglik`, a `[focal]` table with the profiled parameter's value, and an `[mle]` table with the other estimates. `final_loglik` is `-inf` for a point with no finite log-likelihood; a point a structural error stopped is failed and stores no file.",
            ProfilePointFile::Provenance => "The point's settings and starts as resolved. `non_finite_cause` is null, or for a point at `-inf` that an error depending on the parameter values stopped, the `stage` (`if2_run`, `estimate_evaluation` or `optimizer`) and the `error`.",
        }
    }
}

impl Files for ProfilePoint {
    type File = ProfilePointFile;
    const CONTRACT: u16 = 1;
}

impl ParseFile for ProfilePointFile {
    fn of_stored(stored: &str) -> Option<Self> {
        find(ProfilePointFile::ALL, stored)
    }
}
