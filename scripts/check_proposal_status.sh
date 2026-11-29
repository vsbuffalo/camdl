#!/usr/bin/env bash
# Checks that every design proposal under docs/dev/proposals/ (including
# archive/, excluding fixtures/ and the README.md index) declares its status in the first 15 lines,
# using one of the seven status words: Draft, Proposed, Accepted, Implemented,
# Superseded, Deferred, Abandoned.
#
# Agents read the status line to decide whether a proposal is accepted design,
# so a missing line or a free-form word ("proposal", "landed", "archived")
# misleads them. Accepted forms: `Status: Word`, `**Status:** Word`,
# `- Status: Word`, `status: Word` (front matter), also inline after other
# metadata (`Date: 2026-06-07 Status: Proposed`). The word must be capitalised
# exactly as above, optionally wrapped in `**`.
#
# Run from anywhere; exits non-zero and lists offending files on failure.

set -euo pipefail

root="$(git rev-parse --show-toplevel)"
dir="$root/docs/dev/proposals"
words='Draft|Proposed|Accepted|Implemented|Superseded|Deferred|Abandoned'
pattern="[Ss]tatus(:\*\*|\*\*:|:)[[:space:]]*(\*\*)?($words)([^A-Za-z]|\$)"

bad=()
while IFS= read -r -d '' f; do
  # Lines are joined first: dprint may wrap "Status:" and its word onto
  # consecutive lines.
  if ! head -n 15 "$f" | tr '\n' ' ' | grep -Eq "$pattern"; then
    bad+=("${f#"$root"/}")
  fi
done < <(find "$dir" -name '*.md' -not -path "$dir/fixtures/*" -not -name README.md -print0 | sort -z)

if ((${#bad[@]} > 0)); then
  echo "Proposals without a recognised status line in the first 15 lines:" >&2
  printf '  %s\n' "${bad[@]}" >&2
  echo "Expected: Status: <Draft|Proposed|Accepted|Implemented|Superseded|Deferred|Abandoned>" >&2
  exit 1
fi
echo "All proposals carry a recognised status word."
