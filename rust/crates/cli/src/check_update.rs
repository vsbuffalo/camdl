//! `camdl check-update` — tell the user whether a newer camdl release exists.
//!
//! Explicit and synchronous: the user ran it deliberately, so a network
//! round-trip with a tight timeout is fine and a visible failure is correct.
//! No cache, no detached child, no per-command hook, no on-by-default call.
//! See `docs/dev/proposals/2026-06-25-update-availability-check.md`.
//!
//! [`decide`] and [`newest_release`] do no I/O and are what the unit tests
//! cover; [`fetch_release_tags`] is the only function that touches the
//! network, and no test calls it.

use std::time::Duration;

/// GitHub REST endpoint for the releases list, pre-releases included.
/// `/releases/latest` returns 404 while every tag is a pre-release, so it
/// would report nothing for a project whose releases are all alpha tags.
const RELEASES_API_URL: &str = "https://api.github.com/repos/vsbuffalo/camdl/releases";

/// Human-facing releases page printed in the "an update is available" line.
const RELEASES_PAGE_URL: &str = "https://github.com/vsbuffalo/camdl/releases";

/// The outcome of comparing this binary's version with the published release
/// tags.
#[derive(Debug, PartialEq)]
pub enum UpdateStatus {
    /// A newer release exists.
    Available {
        current: semver::Version,
        latest: semver::Version,
    },
    /// The current binary is at or ahead of the newest release.
    UpToDate { current: semver::Version },
    /// The repository has published no (parseable) releases yet.
    NoReleases,
}

/// The newest release tag that parses as semver after a leading `v` is
/// stripped; `None` if the list is empty or nothing parses. A tag that does not
/// parse is skipped, so one stray tag does not fail the check.
fn newest_release(tags: &[String]) -> Option<semver::Version> {
    tags.iter()
        .filter_map(|t| semver::Version::parse(t.strip_prefix('v').unwrap_or(t)).ok())
        .max()
}

/// Whether an update is available. `current` is this binary's
/// `CARGO_PKG_VERSION`, parsed. Available iff the newest release strictly exceeds `current`; equal-or-lower
/// (including a dev build ahead of the newest release) reads as up to date.
/// Pre-release ordering is the semver crate's (SemVer §11).
fn decide(current: &semver::Version, tags: &[String]) -> UpdateStatus {
    match newest_release(tags) {
        None => UpdateStatus::NoReleases,
        Some(latest) if latest > *current => UpdateStatus::Available {
            current: current.clone(),
            latest,
        },
        Some(_) => UpdateStatus::UpToDate {
            current: current.clone(),
        },
    }
}

/// The `tag_name` of every release in the GitHub releases list, fetched with
/// `ureq` under 3 s connect and read timeouts. GitHub rejects requests without
/// a `User-Agent`, so one is set.
fn fetch_release_tags() -> Result<Vec<String>, Box<dyn std::error::Error>> {
    #[derive(serde::Deserialize)]
    struct GhRelease {
        tag_name: String,
    }

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(3))
        .build();

    let body = agent
        .get(RELEASES_API_URL)
        .set("User-Agent", "camdl-check-update")
        .set("Accept", "application/vnd.github+json")
        .set("X-GitHub-Api-Version", "2022-11-28")
        .call()?
        .into_string()?;

    let releases: Vec<GhRelease> = serde_json::from_str(&body)?;
    Ok(releases.into_iter().map(|r| r.tag_name).collect())
}

/// `camdl check-update`. Prints one line and exits 0, an unreachable network
/// included: the check could not be answered, which is not an error in the
/// user's request. Only a malformed version of camdl's own fails.
pub fn cmd_check_update() {
    let out = crate::out::Out::new(false);
    let current = match semver::Version::parse(env!("CARGO_PKG_VERSION")) {
        Ok(v) => v,
        Err(e) => {
            // A malformed version of camdl's own is a build defect; failing
            // keeps the command from printing a wrong answer.
            out.fail(format!(
                "error: camdl's own version ({}) is not valid semver: {e}",
                env!("CARGO_PKG_VERSION")
            ));
        }
    };

    let tags = match fetch_release_tags() {
        Ok(tags) => tags,
        Err(_) => {
            out.data_line("couldn't reach GitHub to check for updates (offline?).");
            return;
        }
    };

    match decide(&current, &tags) {
        UpdateStatus::Available { current, latest } => {
            out.data_line(format_args!("camdl {latest} is available (you have {current}). {RELEASES_PAGE_URL}"));
        }
        UpdateStatus::UpToDate { current } => {
            out.data_line(format_args!("camdl {current} is up to date."));
        }
        UpdateStatus::NoReleases => {
            out.data_line("no camdl releases published yet.");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use semver::Version;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    #[test]
    fn empty_tags_is_no_releases() {
        assert_eq!(decide(&v("0.2.0"), &[]), UpdateStatus::NoReleases);
    }

    #[test]
    fn only_unparseable_tags_is_no_releases() {
        let tags = vec!["latest".to_string(), "nightly".to_string()];
        assert_eq!(decide(&v("0.2.0"), &tags), UpdateStatus::NoReleases);
    }

    #[test]
    fn newer_release_is_available() {
        let tags = vec!["v0.3.0".to_string(), "v0.1.0".to_string()];
        assert_eq!(
            decide(&v("0.2.0"), &tags),
            UpdateStatus::Available {
                current: v("0.2.0"),
                latest: v("0.3.0"),
            }
        );
    }

    #[test]
    fn same_version_is_up_to_date() {
        let tags = vec!["v0.2.0".to_string()];
        assert_eq!(
            decide(&v("0.2.0"), &tags),
            UpdateStatus::UpToDate { current: v("0.2.0") }
        );
    }

    #[test]
    fn leading_v_is_stripped() {
        let tags = vec!["0.3.0".to_string()];
        assert_eq!(newest_release(&tags), Some(v("0.3.0")));
    }

    #[test]
    fn prerelease_orders_below_release() {
        // newest parseable is 0.2.0-rc.1 < 0.2.0 -> up to date
        let tags = vec!["v0.2.0-rc.1".to_string()];
        assert_eq!(
            decide(&v("0.2.0"), &tags),
            UpdateStatus::UpToDate { current: v("0.2.0") }
        );
    }

    #[test]
    fn release_above_own_prerelease_is_available() {
        // current is the rc; the final release supersedes it
        let tags = vec!["v0.2.0".to_string()];
        assert_eq!(
            decide(&v("0.2.0-rc.1"), &tags),
            UpdateStatus::Available {
                current: v("0.2.0-rc.1"),
                latest: v("0.2.0"),
            }
        );
    }

    #[test]
    fn prereleases_are_nudged() {
        // a higher minor pre-release still beats the current release
        let tags = vec!["v0.3.0-alpha".to_string(), "v0.2.0".to_string()];
        assert_eq!(
            decide(&v("0.2.0"), &tags),
            UpdateStatus::Available {
                current: v("0.2.0"),
                latest: v("0.3.0-alpha"),
            }
        );
    }

    #[test]
    fn dev_build_ahead_is_up_to_date() {
        let tags = vec!["v0.3.0".to_string()];
        assert_eq!(
            decide(&v("0.4.0"), &tags),
            UpdateStatus::UpToDate { current: v("0.4.0") }
        );
    }
}
