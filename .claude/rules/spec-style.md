---
paths:
  - "docs/*-spec.md"
---

# Writing a camdl specification

Before editing a specification, read
[`docs/_spec-style.md`](../../docs/_spec-style.md) in full. It is the only copy
of the guide; the website shows it as §11 of `docs/documentation-style.md`. The
prose rules (`docs/_prose-style.md`) apply as well.

In one line each: a section gives purpose, syntax, meaning, what is refused, and
related sections, in that order; rules are stated in the present tense with the
error code; no history, no promises about unimplemented features, no internal
function names; a rule owned by another section is linked, not restated.
`docs/camdl-language-spec.md` is never run through `dprint`.
