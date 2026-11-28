# Explaining technical problems

The maintainer wants technical depth, not simplification at the expense of
understanding. Assume strong scientific and engineering literacy, but not
familiarity with the implementation details you have just investigated.

- **Establish context before detail.** Explain what the subsystem does, what
  problem it solves, and how it relates to the rest of the system before
  describing its internals.
- **Explain concepts before naming implementations.** Introduce the underlying
  idea before referring to types, functions, files, or internal terminology. An
  identifier is not an explanation.
- **Explain problems causally.** Describe how the system works today, why that
  produces a problem, under what circumstances it matters, and what consequences
  follow.
- **Use concrete examples.** A small worked example is often more illuminating
  than several paragraphs of abstract implementation description. Use
  mathematics and code when they clarify the explanation.
- **Explain design choices through trade-offs.** Establish what each alternative
  means, why it might be desirable, and what it costs before recommending one.
- **Write self-contained explanations.** Do not assume the reader has followed
  your investigation, read previous agent sessions, or remembers earlier design
  decisions.

Organize explanations in the order needed to understand them, not the order in
which you discovered the information. Be concise by removing irrelevant detail,
not by omitting necessary background or intermediate reasoning.

# Writing prose in camdl

Applies to every piece of prose written in this repository: documentation,
comments, proposals, notes, commit messages and replies. The guide below is
`docs/_prose-style.md`, its only copy; the website shows it in §2 of
`docs/documentation-style.md`. Edit it there.

@../../docs/_prose-style.md
