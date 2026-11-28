---
paths:
  - "**/*.md"
description: Formatting Markdown — dprint on named files, and the language specification that is never formatted
---

# Formatting Markdown

Format any `.md` you touch with `dprint fmt <the files you touched>` as the last
step, so formatting never rides in on the next substantive commit. Name the
files: a bare `dprint fmt` reformats every Markdown file in the tree.

**Never format `docs/camdl-language-spec.md`.** The doc-test harness parses its
fences and comments, and a reflow turns passing doc-tests into failures. Edit it
by hand, and check any other `.md` for doctest preambles or data comments before
formatting.

The reasons, and the files that are safe to format although they are executed:
`docs/dev/documentation.md`, "Formatting". Prose follows
`docs/documentation-style.md`.
