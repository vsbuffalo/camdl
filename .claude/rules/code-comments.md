---
paths:
  - "rust/**/*.rs"
  - "ocaml/**/*.ml"
  - "ocaml/**/*.mli"
---

# Writing comments in camdl source

Before writing or editing a doc comment or an implementation comment, read
[`docs/_code-comments.md`](../../docs/_code-comments.md) in full. It is the only
copy of the guide; the website shows it as §10 of `docs/documentation-style.md`.

The rules it holds, in one line each: a doc comment says what the thing
represents, not its shape; a design is explained once and specifications are
linked, not restated; comments carry reasons, not history (no issue numbers,
dates, "previously", "now", "replaces"); every claim is checked against the
code; the scientific argument for a line is kept; a disagreement between
comment, code and specification is reported, not settled by an edit.
