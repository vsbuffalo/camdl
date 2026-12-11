//! The chain number, counted from 0, the index base camdl uses for every
//! index a user sees.
//!
//! A fit's chains are named to the user in many places: the `chain_N/`
//! directories, the progress and error lines, `chain_starts.tsv`,
//! `fit_state.toml`'s `best_chain` and `chain_eval_ids`, the per-chain tables
//! of `fit summary`, `--exclude-chains`, the `chain` column of `draws.tsv` and
//! of a `camdl predict --by-chain` table. They all carry the same number: the
//! runner's own 0-based index, printed as it is. With one base there is no
//! conversion between bases to get wrong at any one of those sites.
//!
//! [`ChainIndex`] is that number as a type. Every struct field that names a
//! chain to a user holds one, so a bare `usize` cannot be written into an
//! artifact or a message as a chain by mistake; the runners keep their loop
//! index as `usize` for seeding and indexing and wrap it at the point a chain
//! is named. `Display` and serde render the number itself, so a TOML or JSON
//! consumer sees `best_chain = 2`, not a wrapper.

use std::path::Path;

use score::convergence::ChainIndex;

/// Refuses a method leaf whose chain directories are numbered from 1
/// (`chain_1/ … chain_N/`, beside a `draws.tsv` whose `chain` key runs
/// `0 … N-1`).
///
/// A reader that addressed such a leaf by name, counting from 0 (`--resume`
/// opening `chain_N/resume_state.bin`, `camdl predict` following a draw's
/// `chain` key into `chain_<key>/trajectories.tsv`, `fit summary` labelling
/// `chain_N/trace.tsv`), would read chain `k` where it wanted chain `k - 1`
/// and miss the last chain, with nothing erroring. So the shape is refused
/// outright, and it is unambiguous: every sampler creates a directory for
/// every chain it is asked to run, so a leaf numbered from 0 with any chain
/// directory at all has `chain_0/`, and a leaf with `chain_1/` and no
/// `chain_0/` was numbered from 1.
#[expect(
    clippy::disallowed_methods,
    reason = "reads `chain_starts.tsv` from a method directory: the folder of the run this process's `fit run` is writing, read back, or a `fit_store::RunFiles` copy of a stored run read out through the store"
)]
pub fn refuse_one_based_layout(method_dir: &Path) -> Result<(), String> {
    let has = |c: usize| ChainIndex(c).dir_in(method_dir).is_dir();
    if has(1) && !has(0) {
        // A 0-based fit whose chain 0 was refused at pre-flight creates no
        // `chain_0/` directory, yet its `chain_starts.tsv` records `chain_id = 0`.
        // A legacy 1-based leaf never records a `chain_id = 0` row.
        let zero_based_in_starts = std::fs::read_to_string(method_dir.join("chain_starts.tsv"))
            .ok()
            .is_some_and(|text| {
                text.lines()
                    .filter(|l| !l.starts_with('#'))
                    .skip(1)
                    .any(|l| l.split('\t').next() == Some("0"))
            });
        if zero_based_in_starts {
            return Ok(());
        }
        return Err(format!(
            "{}: this leaf was written by a camdl that counted chains from 1 \
             (it holds chain_1/ and no chain_0/). camdl now counts every chain \
             index from 0, the same numbering as the `chain` column of \
             draws.tsv, so this leaf's directories, `best_chain` and \
             `chain_eval_ids` cannot be read without shifting every chain by \
             one. Re-run the fit to rewrite the leaf under the current camdl.",
            method_dir.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[test]
    fn serde_is_transparent() {
        assert_eq!(serde_json::to_string(&ChainIndex(3)).unwrap(), "3");
        assert_eq!(serde_json::from_str::<ChainIndex>("3").unwrap(), ChainIndex(3));
        assert_eq!(
            serde_json::to_string(&vec![ChainIndex(0), ChainIndex(2)]).unwrap(),
            "[0,2]"
        );
        #[derive(Serialize, Deserialize, PartialEq, Debug)]
        struct S { best_chain: ChainIndex, ids: Vec<ChainIndex> }
        let s = S { best_chain: ChainIndex(1), ids: vec![ChainIndex(0), ChainIndex(1)] };
        let toml = toml::to_string(&s).unwrap();
        assert!(toml.contains("best_chain = 1"), "{toml}");
        assert!(toml.contains("ids = [0, 1]"), "{toml}");
        assert_eq!(toml::from_str::<S>(&toml).unwrap(), s);
    }

    #[test]
    fn a_leaf_counted_from_one_is_refused_and_every_other_shape_passes() {
        let dir = crate::test_support::unique_temp_dir("chain_index_layout");
        std::fs::create_dir_all(&dir).unwrap();
        // No chain directories at all (an optimizer leaf): fine.
        assert!(refuse_one_based_layout(&dir).is_ok());
        // chain_1/ without chain_0/: the old numbering.
        std::fs::create_dir(dir.join("chain_1")).unwrap();
        let e = refuse_one_based_layout(&dir).unwrap_err();
        assert!(e.contains("counted chains from 1"), "{e}");
        // chain_1/ without chain_0/, but chain_starts.tsv records chain_id 0 (chain 0 refused): 0-based.
        std::fs::write(dir.join("chain_starts.tsv"), "chain_id\tattempt\tstatus\n0\t0\trefused\n1\t0\taccepted\n").unwrap();
        assert!(refuse_one_based_layout(&dir).is_ok());
        std::fs::remove_file(dir.join("chain_starts.tsv")).unwrap();
        // chain_0/ present: the current numbering, whatever else is there.
        std::fs::create_dir(dir.join("chain_0")).unwrap();
        assert!(refuse_one_based_layout(&dir).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }
}
