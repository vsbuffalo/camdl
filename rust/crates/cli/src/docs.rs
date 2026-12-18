//! `camdl docs [TOPIC]`: the user documentation, embedded in the binary.
//!
//! Bodies are compiled in with `include_str!`, so what `camdl docs` prints
//! matches this build of camdl and needs no network and no checkout of the
//! repository; an agent using an installed camdl can read the guides without
//! `AGENTS.md` or `docs/` on its filesystem.
//!
//! Only the docs listed in `TOPICS` are served, and the list holds
//! user-facing docs only, so developer documents are not printed here.
//!
//! Output is markdown on stdout, with the website's figure markers and boxes
//! rewritten for a terminal ([`terminal_text`]).

/// A servable documentation topic. `body` is embedded at compile time.
struct Topic {
    slug: &'static str,
    aliases: &'static [&'static str],
    summary: &'static str,
    body: &'static str,
    /// The doc's path under `docs/` when the website publishes it, so a figure
    /// marker can be printed as a link to the drawing (`terminal_text`).
    /// `None` for an embedded file the site does not render.
    page: Option<&'static str>,
}

/// Where the website is served; `site-url` in `docs/_quarto.yml`, which a test
/// holds this to.
const SITE_URL: &str = "https://camdl.dev/";

// Paths are four levels up from this file (`rust/crates/cli/src/docs.rs`) to
// the repository root, as in `rust/crates/ir/src/envelope.rs`
// (`../../../../ir/VERSION`).
const TOPICS: &[Topic] = &[
    Topic {
        slug: "agents",
        aliases: &["agent", "ai"],
        summary: "Orientation for agents using camdl: canonical workflow, idioms, when to ask the human",
        body: include_str!("../../../../docs/agents.md"),
        page: Some("agents.md"),
    },
    Topic {
        slug: "getting-started",
        aliases: &["intro", "start", "tutorial", "modeling", "model"],
        summary: "Write your first .camdl by example: compartments, transitions, rates, stratification",
        body: include_str!("../../../../docs/intro.md"),
        page: Some("intro.md"),
    },
    Topic {
        slug: "language",
        aliases: &["dsl", "spec", "syntax"],
        summary: "Full DSL reference: units & dimensions, parameter kinds, tables, forcings",
        body: include_str!("../../../../docs/camdl-language-spec.md"),
        page: Some("camdl-language-spec.md"),
    },
    Topic {
        slug: "language-changes",
        aliases: &["lang-changes", "migrations", "breaking", "what-changed"],
        summary: "Breaking DSL changes with migrations (old → new) — check here when a model that should compile is rejected",
        body: include_str!("../../../../docs/language-changes.md"),
        page: Some("language-changes.md"),
    },
    Topic {
        slug: "changelog",
        aliases: &["release-notes", "releases", "history"],
        summary: "Full changelog (all changes by version): DSL, CLI, inference, formats",
        body: include_str!("../../../../CHANGELOG.md"),
        page: None,
    },
    Topic {
        slug: "inference",
        aliases: &["fit", "fitting", "mcmc", "profile", "profiles", "profile-likelihood"],
        summary: "Fitting and profile likelihoods: particle filter, IF2, PGAS, ODE fitting (mh, NLopt), `camdl profile`, diagnostics",
        body: include_str!("../../../../docs/inference.md"),
        page: Some("inference.md"),
    },
    Topic {
        slug: "diagnosing-fits",
        aliases: &["diagnose", "diagnostics", "troubleshoot"],
        summary: "When a fit won't behave: model vs inference, the synthetic self-consistency test, which diagnostic to read",
        body: include_str!("../../../../docs/diagnosing-fits.md"),
        page: Some("diagnosing-fits.md"),
    },
    Topic {
        slug: "workflow",
        aliases: &["calibrate", "pipeline"],
        summary: "The canonical fit workflow: check → simulate → fit → diagnose → refine → validate",
        body: include_str!("../../../../docs/workflow.md"),
        page: Some("workflow.md"),
    },
    Topic {
        slug: "fit-toml",
        aliases: &["fittoml", "fit-config"],
        summary: "fit.toml reference: model/data/estimate/fixed/method/config, chain starts, priors, method algorithms",
        body: include_str!("../../../../docs/fit-toml.md"),
        page: Some("fit-toml.md"),
    },
    Topic {
        slug: "concepts",
        aliases: &["why", "identifiability"],
        summary: "The reasoning: identifiability, what priors are for, why a failing gate is information",
        body: include_str!("../../../../docs/concepts.md"),
        page: Some("concepts.md"),
    },
    Topic {
        slug: "features",
        aliases: &["catalogue", "catalog"],
        summary: "Feature catalogue, with the pomp comparison",
        body: include_str!("../../../../docs/user-features.md"),
        page: Some("user-features.md"),
    },
    Topic {
        slug: "backends",
        aliases: &["runtimes", "simulate"],
        summary: "Simulation backends: Gillespie, chain-binomial, ODE",
        body: include_str!("../../../../docs/runtimes.md"),
        page: Some("runtimes.md"),
    },
    Topic {
        slug: "data",
        aliases: &["observations", "obs"],
        summary: "Observation data format (a table over time x dims)",
        body: include_str!("../../../../docs/camdl-data-spec.md"),
        page: Some("camdl-data-spec.md"),
    },
    Topic {
        slug: "dates",
        aliases: &["calendar", "time", "origin", "anchored"],
        summary: "Calendar time: anchoring a model with `origin`, dated data columns, reading results back as dates",
        body: include_str!("../../../../docs/dates.md"),
        page: Some("dates.md"),
    },
    Topic {
        slug: "debugging",
        aliases: &["debug", "eval", "trace"],
        summary: "Debugging via `camdl eval` and the substep tracer",
        body: include_str!("../../../../docs/debugging.md"),
        page: Some("debugging.md"),
    },
    Topic {
        slug: "mre",
        aliases: &["bundle", "repro", "reproducible", "report-bug"],
        summary: "Package a minimal reproducible example (`camdl mre fit`) to send the maintainer when a fit misbehaves",
        body: include_str!("../../../../docs/mre.md"),
        page: Some("mre.md"),
    },
    Topic {
        slug: "model-comparison",
        aliases: &["compare", "comparison", "elpd", "evidence", "jeffreys", "holdout"],
        summary: "Reading `camdl compare`: elpd and the prequential score, LR and the Jeffreys tiers, se(Δ), PIT coverage, held-out evaluation",
        body: include_str!("../../../../docs/methods/model-comparison.md"),
        page: Some("methods/model-comparison.md"),
    },
];

fn resolve(name: &str) -> Option<&'static Topic> {
    let n = name.to_lowercase();
    TOPICS
        .iter()
        .find(|t| t.slug == n || t.aliases.contains(&n.as_str()))
}

/// The body of one topic, by slug or alias: the same text `camdl docs <slug>`
/// prints.
///
/// Another command serves a guide from its own surface through this function
/// (`camdl compare --explain`), so each doc has one `include_str!`. A second
/// one would put a second copy of the file in the binary, and the two would
/// drift the first time a topic is renamed or moved.
pub(crate) fn topic_body(name: &str) -> Option<String> {
    resolve(name).map(terminal_text)
}

/// The text `camdl docs` prints for an embedded doc: the markdown, with the
/// website's figure markers turned into links to the drawings and its boxes
/// into plain titled sections.
///
/// A doc places a web-only figure with an HTML comment on its own line,
///
///     <!-- figure: transition-anatomy -->
///
/// and may close it with `<!-- /figure -->` after a text diagram, which the
/// website then replaces with the drawing (`docs/_web/figures.lua`; the
/// conventions are in `docs/dev/documentation.md`). The markers are
/// instructions to the site build, so the terminal never sees them: an
/// opening marker becomes one line pointing at the figure's anchor on the
/// website, and a closing marker is dropped. A text diagram between the two is
/// kept, since it is the terminal's version of the figure. For a doc the site
/// does not publish, an opening marker is dropped together with the blank line
/// after it. Lines inside fenced code are never markers, and every other
/// comment, the doc-test preamble markers among them, is printed unchanged.
///
/// `marker` accepts exactly what `figures.lua` does, so the website and the
/// terminal agree on which lines are markers.
///
/// A box (`::: {.practice title="…"}` … `:::`, `docs/_web/boxes.lua`) is
/// collapsed on the website and open here: its opening fence prints as the
/// title the site shows, label first, in bold, and its closing fence is
/// dropped with the blank line after it. Any other fenced div is printed as
/// written.
///
/// The website follows the latest main, so the drawing a link reaches may be
/// newer than this binary.
fn terminal_text(topic: &Topic) -> String {
    let (body, page) = (topic.body, topic.page);
    let mut out = String::with_capacity(body.len());
    let mut lines = body.lines();
    // The open fence's character and length: a fence closes only on a run of
    // the same character at least as long (CommonMark), so a ```` fence can
    // show a ``` one inside it.
    let mut fence: Option<(char, usize)> = None;
    let mut drop_blank = false;
    // The fenced divs open at this line, innermost last: whether each is one
    // of the site's boxes, so its closing fence is dropped and any other
    // div's is printed.
    let mut divs: Vec<bool> = Vec::new();
    while let Some(line) = lines.next() {
        let t = line.trim();
        let run = |c: char| t.chars().take_while(|&x| x == c).count();
        if let Some((c, n)) = fence {
            if run(c) >= n && t.trim_start_matches(c).trim().is_empty() {
                fence = None;
            }
        } else if let Some(c) = ['`', '~'].into_iter().find(|&c| run(c) >= 3) {
            fence = Some((c, run(c)));
        } else if let Some(div) = div_fence(t) {
            match div {
                DivFence::Open(attrs) => match box_heading(attrs) {
                    Some(heading) => {
                        divs.push(true);
                        out.push_str(&heading);
                        out.push('\n');
                        continue;
                    }
                    None => divs.push(false),
                },
                DivFence::Close => {
                    if divs.pop() == Some(true) {
                        drop_blank = true;
                        continue;
                    }
                }
            }
        } else if let Some(m) = marker(t) {
            let name = match m {
                Marker::Open(name) => Some(name),
                Marker::OpenContinues(name) => {
                    // The marker's caption runs on; its end is the first line
                    // that closes the comment.
                    for rest in lines.by_ref() {
                        if rest.contains("-->") {
                            break;
                        }
                    }
                    Some(name)
                }
                Marker::Close => None,
            };
            match (name, page) {
                (Some(name), Some(page)) => {
                    out.push_str(&format!("[Figure on the website: {}]\n", figure_url(page, name)));
                }
                (Some(_), None) => drop_blank = true,
                (None, _) => {}
            }
            continue;
        }
        if drop_blank && t.is_empty() {
            drop_blank = false;
            continue;
        }
        drop_blank = false;
        out.push_str(line);
        out.push('\n');
    }
    if !body.ends_with('\n') {
        out.pop();
    }
    out
}

/// The site's boxes (`docs/_web/boxes.lua`, which a test holds this to): the
/// class a doc writes and the label the website puts before the title.
const BOX_LABELS: &[(&str, &str)] = &[
    ("practice", "In practice:"),
    ("modeling", "Modeling choice:"),
    ("internals", "Under the hood:"),
    ("warning", "Warning:"),
    ("agents", "For AI agents:"),
    ("feedback", "Feedback:"),
];

#[derive(Debug, PartialEq)]
enum DivFence<'a> {
    /// `::: {…}`, with the text between the braces.
    Open(&'a str),
    /// A line of three or more colons and nothing else.
    Close,
}

/// Whether a trimmed line is a Pandoc fenced-div fence.
fn div_fence(t: &str) -> Option<DivFence<'_>> {
    let colons = t.chars().take_while(|&c| c == ':').count();
    if colons < 3 {
        return None;
    }
    let rest = t[colons..].trim();
    if rest.is_empty() {
        return Some(DivFence::Close);
    }
    rest.strip_prefix('{')?.strip_suffix('}').map(DivFence::Open)
}

/// The line the terminal prints for a box's opening fence, as the website
/// titles it: `**<label> <title>**`, the label written once even when the
/// title already begins with it. `None` for a div that is not a box.
fn box_heading(attrs: &str) -> Option<String> {
    let label = attrs
        .split_whitespace()
        .filter_map(|w| w.strip_prefix('.'))
        .find_map(|class| BOX_LABELS.iter().find(|(k, _)| *k == class).map(|(_, l)| *l))?;
    let title = attrs
        .split_once("title=\"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .map(|(title, _)| title.trim())
        .unwrap_or("");
    let heading = if title.to_lowercase().starts_with(&label.to_lowercase()) {
        title.to_string()
    } else {
        format!("{label} {title}").trim_end().to_string()
    };
    Some(format!("**{heading}**"))
}

#[derive(Debug, PartialEq)]
enum Marker<'a> {
    /// `<!-- figure: name … -->` on one line.
    Open(&'a str),
    /// `<!-- figure: name …` whose `-->` is on a later line.
    OpenContinues(&'a str),
    /// `<!-- /figure -->`.
    Close,
}

/// Whether a trimmed line is a figure marker, by the grammar `figures.lua`
/// uses: `<!--`, optional space, `figure:` and a name of letters, digits, `-`
/// or `_`, anything, then `-->` ending the line; or `<!--`, `/figure`, `-->`
/// with optional space between. A line with text after its `-->` is not a
/// marker (Pandoc reads it as raw HTML, and the site leaves it alone).
fn marker(t: &str) -> Option<Marker<'_>> {
    let inner = t.strip_prefix("<!--")?.trim_start();
    let (inner, closed) = match inner.find("-->") {
        Some(i) if inner[i..].trim_end() == "-->" => (&inner[..i], true),
        Some(_) => return None,
        None => (inner, false),
    };
    if closed && inner.trim() == "/figure" {
        return Some(Marker::Close);
    }
    let rest = inner.strip_prefix("figure:")?.trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .unwrap_or(rest.len());
    let name = &rest[..end];
    if name.is_empty() {
        return None;
    }
    Some(if closed { Marker::Open(name) } else { Marker::OpenContinues(name) })
}

/// The website address of a figure: `<site>/<page>.html#fig-<name>`, the
/// anchor `figures.lua` gives the `<figure>` element.
fn figure_url(page: &str, name: &str) -> String {
    let html = page.strip_suffix(".md").unwrap_or(page);
    format!("{SITE_URL}{html}.html#fig-{name}")
}

fn print_index(out: &crate::out::Out) {
    out.report_line("camdl docs — usage guides embedded in this binary (offline, version-matched).\n");
    let w = TOPICS.iter().map(|t| t.slug.len()).max().unwrap_or(0);
    for t in TOPICS {
        out.report_line(format_args!("  {:<w$}  {}", t.slug, t.summary, w = w));
    }
    out.report_line("");
    out.report_line("  camdl docs <topic>        print a guide");
    out.report_line("  camdl docs --search TERM  find where a term is discussed");
    out.report_line("  camdl docs --all          print every guide (full corpus)");
    out.report_line(format_args!("  camdl docs {RESULT_FILES_TOPIC}  the files each kind of result stores, as this build stores them"));
    out.report_line("  camdl docs --json         machine-readable topic index");
}

fn print_json(out: &crate::out::Out) {
    let topics: Vec<serde_json::Value> = TOPICS
        .iter()
        .map(|t| {
            serde_json::json!({
                "slug": t.slug,
                "aliases": t.aliases,
                "summary": t.summary,
            })
        })
        .collect();
    let index = serde_json::json!({ "topics": topics });
    out.report_line(serde_json::to_string_pretty(&index).expect("serialize topic index"));
}

fn print_all(out: &crate::out::Out) {
    for t in TOPICS {
        let body = terminal_text(t);
        out.report_line(format_args!("<!-- camdl docs: {} -->", t.slug));
        out.report_raw(format_args!("{}", body));
        if !body.ends_with('\n') {
            out.report_line("");
        }
        out.report_line("");
    }
}

/// Searches every topic's printed text by a linear scan, with no index. The
/// match is case-insensitive and line by line: a line matches if it contains
/// every whitespace-separated term of `query`. Output is `slug:lineno: line`,
/// grouped by topic, topics with the most matching lines first, so it can be
/// read with `grep`-style tools.
fn search(out: &crate::out::Out, query: &str) {
    let terms: Vec<String> = query.to_lowercase().split_whitespace().map(String::from).collect();
    if terms.is_empty() {
        out.fail("error: empty search query");
    }

    let mut results: Vec<(&Topic, Vec<(usize, String)>)> = Vec::new();
    for t in TOPICS {
        // Search the printed text, so a reported line number is a line of
        // what `camdl docs <slug>` shows.
        let hits: Vec<(usize, String)> = terminal_text(t)
            .lines()
            .enumerate()
            .filter_map(|(i, line)| {
                let lc = line.to_lowercase();
                terms
                    .iter()
                    .all(|term| lc.contains(term.as_str()))
                    .then(|| (i + 1, line.trim().to_string()))
            })
            .collect();
        if !hits.is_empty() {
            results.push((t, hits));
        }
    }
    results.sort_by_key(|(_, hits)| std::cmp::Reverse(hits.len()));

    if results.is_empty() {
        out.fail(format!("no matches for '{}'", query));
    }
    for (t, hits) in &results {
        for (lineno, line) in hits {
            out.report_line(format_args!("{}:{}: {}", t.slug, lineno, line));
        }
    }
}

/// The topic that prints the result-file contract this binary stores by.
const RESULT_FILES_TOPIC: &str = "result-files";

pub fn cmd_docs(a: &crate::args::DocsArgs) {
    let out = crate::out::Out::new(false);
    if let Some(q) = &a.search {
        search(&out, q);
        return;
    }
    if a.all {
        print_all(&out);
        return;
    }
    if a.json {
        print_json(&out);
        return;
    }
    match &a.topic {
        None => print_index(&out),
        // The result-file contract of this binary, rendered from its file
        // enums: `docs/camdl-run-spec.md` §2.9 as this build stores files.
        Some(name) if name == RESULT_FILES_TOPIC => {
            out.report_raw(format_args!("# The result-file contract\n\n{}", crate::result_files::contract::render()))
        }
        Some(name) => match resolve(name) {
            Some(t) => out.report_raw(format_args!("{}", terminal_text(t))),
            None => {
                out.say(format_args!("error: unknown topic '{}'", name));
                out.fail(format!(
                    "available topics: {}",
                    TOPICS.iter().map(|t| t.slug).collect::<Vec<_>>().join(", ")
                ));
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topics_present_and_substantial() {
        assert!(!TOPICS.is_empty(), "no topics registered");
        for t in TOPICS {
            assert!(!t.slug.is_empty(), "empty slug");
            assert!(!t.summary.is_empty(), "empty summary for {}", t.slug);
            // Each embedded body is a real doc, not an accidentally-empty include.
            assert!(t.body.len() > 200, "topic {} body suspiciously short ({} bytes)", t.slug, t.body.len());
        }
    }

    #[test]
    fn slugs_and_aliases_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for t in TOPICS {
            assert!(seen.insert(t.slug), "duplicate slug: {}", t.slug);
            for a in t.aliases {
                assert!(seen.insert(*a), "alias '{}' collides with another slug/alias", a);
            }
        }
    }

    fn topic(body: &'static str, page: Option<&'static str>) -> Topic {
        Topic { slug: "t", aliases: &[], summary: "s", body, page }
    }

    #[test]
    fn a_published_doc_prints_each_figure_as_a_link() {
        let doc = "Intro.\n\n<!-- figure: a -->\n\nTable.\n\n<!-- figure: b, caption: B. -->\n```\nA --> B\n```\n<!-- /figure -->\n\nEnd.\n";
        assert_eq!(
            terminal_text(&topic(doc, Some("guide/x.md"))),
            "Intro.\n\n[Figure on the website: https://camdl.dev/guide/x.html#fig-a]\n\nTable.\n\n\
             [Figure on the website: https://camdl.dev/guide/x.html#fig-b]\n```\nA --> B\n```\n\nEnd.\n"
        );
    }

    #[test]
    fn an_unpublished_doc_drops_figure_markers_and_keeps_the_text_diagram() {
        let doc = "Intro.\n\n<!-- figure: a -->\n\nTable.\n\n<!-- figure: b -->\n```\nA --> B\n```\n<!-- /figure -->\n\nEnd.\n";
        assert_eq!(terminal_text(&topic(doc, None)), "Intro.\n\nTable.\n\n```\nA --> B\n```\n\nEnd.\n");
    }

    #[test]
    fn a_multi_line_marker_is_one_link() {
        let doc = "Before.\n\n<!-- figure: a, caption: a long\ncaption that wraps -->\n\nAfter.\n";
        assert_eq!(
            terminal_text(&topic(doc, Some("p.md"))),
            "Before.\n\n[Figure on the website: https://camdl.dev/p.html#fig-a]\n\nAfter.\n"
        );
    }

    #[test]
    fn marker_grammar_matches_the_site_filter() {
        // Spacing figures.lua accepts.
        assert_eq!(marker("<!--figure: a-->"), Some(Marker::Open("a")));
        assert_eq!(marker("<!-- figure:a, caption: x -->"), Some(Marker::Open("a")));
        assert_eq!(marker("<!--/figure-->"), Some(Marker::Close));
        assert_eq!(marker("<!--  /figure  -->"), Some(Marker::Close));
        assert_eq!(marker("<!-- figure: a, caption: long"), Some(Marker::OpenContinues("a")));
        // Not markers: text after the comment, no name, another comment.
        assert_eq!(marker("<!-- figure: a --> note"), None);
        assert_eq!(marker("<!-- figure: -->"), None);
        assert_eq!(marker("<!-- camdl-doctest-preamble: sir"), None);
        assert_eq!(marker("<!-- /figure --> x"), None);
    }

    #[test]
    fn a_marker_with_trailing_text_is_left_alone() {
        let doc = "<!-- figure: a --> note\nNext line.\n";
        assert_eq!(terminal_text(&topic(doc, Some("p.md"))), doc);
    }

    #[test]
    fn markers_inside_fenced_code_are_left_alone() {
        let doc = "Write:\n\n```markdown\n<!-- figure: a -->\n<!-- /figure -->\n```\n\n~~~\n<!-- figure: b -->\n~~~\n\n````markdown\n```\n<!-- figure: c -->\n```\n<!-- /figure -->\n````\n";
        assert_eq!(terminal_text(&topic(doc, Some("p.md"))), doc);
    }

    #[test]
    fn other_comments_are_printed_unchanged() {
        // The doc-test data markers are read by agents through `camdl docs`.
        let doc = "<!-- camdl-doctest-data: data/x.tsv -->\n```camdl\nx\n```\n";
        assert_eq!(terminal_text(&topic(doc, Some("p.md"))), doc);
    }

    #[test]
    fn no_embedded_topic_prints_a_raw_figure_marker() {
        // Positive control: the intro carries a marker, so the rewrite is exercised.
        let intro = resolve("intro").unwrap();
        assert!(intro.body.contains("<!-- figure:"));
        assert!(terminal_text(intro).contains("intro.html#fig-transition-anatomy"));
        for t in TOPICS {
            let text = terminal_text(t);
            assert!(!text.contains("<!-- figure:"), "topic {} prints a figure marker", t.slug);
            assert!(!text.contains("<!-- /figure -->"), "topic {} prints a figure close marker", t.slug);
        }
    }

    /// A link is only right if the page path names the file that was embedded,
    /// the site publishes that file, and the site is where SITE_URL says.
    #[test]
    fn page_paths_name_the_embedded_file_and_a_published_page() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let quarto = std::fs::read_to_string(repo.join("docs/_quarto.yml")).expect("read docs/_quarto.yml");
        assert!(quarto.contains(&format!("site-url: {SITE_URL}")), "SITE_URL disagrees with site-url in docs/_quarto.yml");
        // The render list: the `- path` items under the line that defines the
        // `&published` anchor (comment lines between them are section labels),
        // up to the first line that is neither.
        let published: Vec<&str> = quarto
            .lines()
            .skip_while(|l| !l.contains("&published"))
            .skip(1)
            .map(str::trim)
            .take_while(|l| l.starts_with("- ") || l.starts_with('#'))
            .filter_map(|l| l.strip_prefix("- ").map(str::trim))
            .collect();
        assert!(published.contains(&"intro.md"), "could not read the render list from docs/_quarto.yml");
        for t in TOPICS {
            let Some(page) = t.page else { continue };
            let on_disk = std::fs::read_to_string(repo.join("docs").join(page)).expect("read page");
            assert_eq!(on_disk, t.body, "topic {}: page {} is not the embedded file", t.slug, page);
            assert!(published.contains(&page), "topic {}: {} is not in the site's render list", t.slug, page);
        }
    }

    #[test]
    fn a_box_prints_as_its_titled_heading_and_other_divs_are_unchanged() {
        let doc = "Text.\n\n::: {.agents title=\"Ask before widening a prior\"}\n\nBody.\n\n:::\n\nNext.\n\n\
                   ::: {.callout-note}\nKept.\n:::\n\n::: {.warning title=\"Warning: stop\"}\n\nW.\n\n:::\n";
        assert_eq!(
            terminal_text(&topic(doc, Some("p.md"))),
            "Text.\n\n**For AI agents: Ask before widening a prior**\n\nBody.\n\nNext.\n\n\
             ::: {.callout-note}\nKept.\n:::\n\n**Warning: stop**\n\nW.\n\n"
        );
    }

    #[test]
    fn a_box_fence_inside_fenced_code_is_left_alone() {
        let doc = "```markdown\n::: {.practice title=\"x\"}\n:::\n```\n";
        assert_eq!(terminal_text(&topic(doc, Some("p.md"))), doc);
    }

    /// The terminal's labels are the website's: every kind and label in
    /// `boxes.lua` is in `BOX_LABELS`, and nothing else is.
    #[test]
    fn box_labels_match_the_site_filter() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let lua = std::fs::read_to_string(repo.join("docs/_web/boxes.lua")).expect("read boxes.lua");
        let kinds: Vec<(String, String)> = lua
            .lines()
            .map(str::trim)
            .filter(|l| l.contains("label = \""))
            .map(|l| {
                let kind = l.split_whitespace().next().unwrap().to_string();
                let label = l.split_once("label = \"").unwrap().1.split_once('"').unwrap().0.to_string();
                (kind, label)
            })
            .collect();
        assert!(kinds.len() >= 4, "could not read the box kinds from boxes.lua");
        let ours: Vec<(String, String)> =
            BOX_LABELS.iter().map(|(k, l)| (k.to_string(), l.to_string())).collect();
        assert_eq!(kinds, ours, "docs.rs BOX_LABELS disagree with docs/_web/boxes.lua");
    }

    #[test]
    fn no_embedded_topic_prints_a_box_fence() {
        for t in TOPICS {
            let text = terminal_text(t);
            for (kind, _) in BOX_LABELS {
                assert!(!text.contains(&format!("{{.{kind}")), "topic {} prints a .{kind} fence", t.slug);
            }
        }
    }

    #[test]
    fn resolve_handles_slug_alias_case_and_miss() {
        // exact slug
        assert_eq!(resolve("inference").map(|t| t.slug), Some("inference"));
        // alias → canonical slug
        assert_eq!(resolve("fit").map(|t| t.slug), Some("inference"));
        // case-insensitive
        assert_eq!(resolve("INFERENCE").map(|t| t.slug), Some("inference"));
        // negative control: a name that is neither a slug nor an alias
        assert!(resolve("definitely-not-a-topic").is_none());
    }
}
