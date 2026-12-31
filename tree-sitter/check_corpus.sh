#!/bin/sh
# Parse every committed .camdl file with the tree-sitter grammar and fail on
# any error node, except the fixtures that are deliberately invalid (the real
# parser, ocaml/lib/compiler/parser.mly, rejects them too).
#
# Run from anywhere:  sh tree-sitter/check_corpus.sh
# Uses `tree-sitter` on PATH; the generated src/parser.c must be current
# (regenerate with the pinned tree-sitter-cli 0.22.6).

root=$(git rev-parse --show-toplevel) || exit 2
cd "$root/tree-sitter" || exit 2

expected_invalid="
ocaml/golden/diagnostics/semantic/advance/e105_unknown_action_over_a_compartment.camdl
ocaml/golden/diagnostics/semantic/advance/e105_unknown_reactive_action.camdl
ocaml/golden/diagnostics/semantic/advance/e429_advance_keyword_argument.camdl
ocaml/golden/diagnostics/semantic/advance/e429_advance_quoted_dimension.camdl
ocaml/golden/diagnostics/semantic/advance/e429_advance_two_dimensions.camdl
ocaml/golden/diagnostics/semantic/advance/e429_advance_without_a_dimension.camdl
ocaml/golden/diagnostics/semantic/e115_bare_duration_word.camdl
ocaml/golden/diagnostics/semantic/e428_dimension_source_unknown_function.camdl
ocaml/golden/diagnostics/semantic/e428_order_by_after_inline_list.camdl
ocaml/golden/diagnostics/semantic/e428_order_by_inside_inline_list.camdl
ocaml/golden/diagnostics/semantic/e428_order_by_read_of_inline_list.camdl
ocaml/test/errors/e001_lex_error.camdl
ocaml/test/errors/e001_parse_error.camdl
"

# `git ls-files` lists only paths below its working directory, so it runs from
# the repository root.
files=$(git -C "$root" ls-files '*.camdl') || exit 2

status=0
parsed=0
for f in $files; do
  case "$expected_invalid" in *"$f"*) continue ;; esac
  # `tree-sitter parse` exits non-zero on an error or missing node, and also
  # when it cannot load the grammar.
  if tree-sitter parse --quiet "../$f" >/dev/null 2>&1; then
    parsed=$((parsed + 1))
  else
    echo "does not parse: $f"
    status=1
  fi
done

if [ "$parsed" -eq 0 ]; then
  echo "no file parsed: check that tree-sitter is on PATH and loads the grammar" >&2
  exit 2
fi
echo "parsed $parsed files"
exit $status
