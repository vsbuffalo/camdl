(* Compiler-diagnostics harness.

   Driven through the real compile pipeline via [Compiler.collect_diagnostics]
   (lex → parse → expand → validate → dimcheck → lint → autodiff), which
   returns every diagnostic (errors, warnings and infos) without rendering or
   aborting:

   - Fixture-by-code driver: every `.camdl` under `ocaml/golden/diagnostics/`
     (recursively) opens with three header lines, `# invariant:` (the one
     rule it tests), `# spec:` (where that rule is stated) and `# expect:`
     (the diagnostic codes and severities it must emit). The driver refuses a
     file missing any of them and asserts the emitted (code, severity) set
     matches exactly, catching both misses and spurious emissions, for
     errors, warnings, lints and infos alike. `make diagnostics-invariants`
     lists the invariants per area.

   - Clean corpus: every `.camdl` under the model corpora (`ocaml/golden/`,
     `tests/fixtures/`, `tests/recovery/`) must emit no error or warning,
     apart from an explicit allowlist, so that a new lint cannot fire on real
     models unnoticed.

   - Catalog consistency: the set of diagnostic codes emitted in the compiler
     source equals the set documented in `docs/dev/warning-catalog.md`, and
     each code is emitted from one source file unless listed as shared.

   - `camdl check` and a full compile agree on every fixture's error codes.

   - `dim_registry` is read through one accessor, by a source scan.

   - Parser-action errors survive a later syntax error, and the diagnostics
     the fixtures produce carry a source location.

   Run with:  cd ocaml && dune runtest *)

(* ── Small string helpers (no Str dependency) ───────────────────────────── *)

let trim = String.trim

let starts_with ~prefix s =
  let pl = String.length prefix in
  String.length s >= pl && String.sub s 0 pl = prefix

let split_on c s = String.split_on_char c s

(* Split a string into whitespace-separated tokens. *)
let words s =
  s |> String.split_on_char ' '
    |> List.concat_map (String.split_on_char '\t')
    |> List.map trim
    |> List.filter (fun w -> w <> "")

let read_file path =
  let ic = open_in_bin path in
  Fun.protect ~finally:(fun () -> close_in ic) (fun () ->
    let n = in_channel_length ic in
    really_input_string ic n)

(* ── Repo-root resolution (works regardless of dune cwd) ─────────────────── *)

(* The corpus directories `tests/fixtures`, `tests/recovery`, and
   `tests/external` live at the repository root, outside the `ocaml/`
   dune project root, so they cannot be pulled in as dune `(deps ...)`.
   Instead we locate the real repo root at runtime by walking up from the
   cwd looking for the `ir/VERSION` marker, then read the corpus files by
   their true source paths. `ocaml/golden/diagnostics/` and `ocaml/golden/` live
   inside the project and are also resolved this way for uniformity. *)
let repo_root =
  let is_root dir =
    Sys.file_exists (Filename.concat dir "ir/VERSION")
    && Sys.file_exists (Filename.concat dir "ocaml/dune-project")
  in
  let rec walk dir depth =
    if is_root dir then Some dir
    else if depth = 0 then None
    else
      let parent = Filename.dirname dir in
      if parent = dir then None else walk parent (depth - 1)
  in
  let start = Sys.getcwd () in
  match walk start 12 with
  | Some d -> d
  | None ->
    (* Fallback: walk up from the test executable's directory. *)
    let exe_dir = Filename.dirname Sys.executable_name in
    (match walk exe_dir 12 with
     | Some d -> d
     | None ->
       Alcotest.failf
         "could not locate repo root (no ir/VERSION + ocaml/dune-project) \
          from cwd=%s or exe_dir=%s" start exe_dir)

let root_path rel = Filename.concat repo_root rel

(* List every `*.camdl` under [dir], recursing into subdirectories so
   `tests/recovery/cases/<name>/model.camdl` is found. A subdirectory whose
   basename is in [skip_dirs] is pruned — used to skip
   `ocaml/golden/diagnostics/`, whose models are checked against their own
   `# expect:` lines and are not part of any clean corpus.
   Returns absolute paths, sorted; missing directory → []. *)
let camdl_files_under ?(skip_dirs = []) dir : string list =
  let rec collect d acc =
    if not (Sys.file_exists d && Sys.is_directory d) then acc
    else
      Sys.readdir d
      |> Array.to_list
      |> List.sort String.compare
      |> List.fold_left (fun acc entry ->
           let p = Filename.concat d entry in
           if Sys.is_directory p then
             (if List.mem entry skip_dirs then acc else collect p acc)
           else if Filename.check_suffix p ".camdl" then p :: acc
           else acc) acc
  in
  List.rev (collect dir [])

(* ── Expectation annotations ─────────────────────────────────────────────

   A fixture declares its expected diagnostics with one inline comment:

     # expect: L402 Warning
     # expect: E300 Error, E310 Error
     # expect: (none)

   We parse the (code, severity) pairs. Severity tokens are
   Error | Warning | Info (case-insensitive). `(none)` means zero
   diagnostics expected. The annotation is required: a fixture without one
   is a test authoring error. ─────────────────────────────────────────── *)

let severity_of_string s =
  match String.lowercase_ascii (trim s) with
  | "error"   -> Diagnostics.Error
  | "warning" -> Diagnostics.Warning
  | "info"    -> Diagnostics.Info
  | other -> Alcotest.failf "unknown severity token %S in expect: annotation" other

let severity_to_string = function
  | Diagnostics.Error -> "Error"
  | Diagnostics.Warning -> "Warning"
  | Diagnostics.Info -> "Info"

(* The set of expected (code, severity) pairs, sorted+deduped for stable
   comparison and printing. *)
module Pair = struct
  type t = string * Diagnostics.severity
  let compare (c1, s1) (c2, s2) =
    let c = String.compare c1 c2 in
    if c <> 0 then c else compare s1 s2
  let to_string (c, s) = Printf.sprintf "%s/%s" c (severity_to_string s)
end

let pairs_to_string ps =
  if ps = [] then "(none)"
  else String.concat ", " (List.map Pair.to_string ps)

(* The text after `# <key>:` on the first comment line carrying that key, with
   any spacing after the hash. *)
let header_field ~key (src : string) : string option =
  let prefix = key ^ ":" in
  split_on '\n' src
  |> List.find_map (fun line ->
       let l = trim line in
       if starts_with ~prefix:"#" l then
         let body = trim (String.sub l 1 (String.length l - 1)) in
         if starts_with ~prefix body then
           Some (trim (String.sub body (String.length prefix)
                         (String.length body - String.length prefix)))
         else None
       else None)

let require_header ~fixture ~key src =
  match header_field ~key src with
  | Some v when v <> "" -> v
  | _ -> Alcotest.failf "fixture %s has no `# %s:` header line" fixture key

let parse_expectation ~fixture (src : string) : Pair.t list =
  ignore (require_header ~fixture ~key:"invariant" src);
  ignore (require_header ~fixture ~key:"spec" src);
  match header_field ~key:"expect" src with
  | None ->
    Alcotest.failf "fixture %s has no `# expect:` header line" fixture
  | Some rest ->
    let rest = trim rest in
    if rest = "(none)" || rest = "" then []
    else
      rest
      |> split_on ','
      |> List.map trim
      |> List.filter (fun s -> s <> "")
      |> List.map (fun entry ->
           match words entry with
           | [code; sev] -> (code, severity_of_string sev)
           | [_code] ->
             Alcotest.failf
               "fixture %s expect-entry %S is missing a severity \
                (use `CODE Error|Warning|Info`)" fixture entry
           | _ ->
             Alcotest.failf
               "fixture %s has malformed expect-entry %S" fixture entry)
      |> List.sort_uniq Pair.compare

(* Run the real pipeline and collapse to the sorted (code, severity) set. *)
let emitted_pairs path : Pair.t list =
  let src = read_file path in
  Compiler.collect_diagnostics ~name:(Filename.basename path) ~filename:path src
  |> List.map (fun (d : Diagnostics.diagnostic) -> (d.code, d.severity))
  |> List.sort_uniq Pair.compare

(* ── Fixture-by-code driver ──────────────────────────────────────────────── *)

let diagnostics_dir = root_path "ocaml/golden/diagnostics"

(* A fixture's name in test output: its path under [diagnostics_dir], so the
   area is visible (`dimcheck/observations/e304_binomial_p_is_count`). *)
let fixture_name path =
  let prefix = diagnostics_dir ^ Filename.dir_sep in
  let pl = String.length prefix in
  if starts_with ~prefix path then String.sub path pl (String.length path - pl)
  else Filename.basename path

let test_fixture path () =
  let src = read_file path in
  let expected = parse_expectation ~fixture:(fixture_name path) src in
  let actual = emitted_pairs path in
  if expected <> actual then
    Alcotest.failf
      "diagnostic mismatch for %s\n  expected: %s\n  actual:   %s"
      (fixture_name path) (pairs_to_string expected) (pairs_to_string actual)

let fixture_cases () =
  let files = camdl_files_under ~skip_dirs:["data"] diagnostics_dir in
  if files = [] then
    Alcotest.failf "no .camdl fixtures found under %s" diagnostics_dir;
  List.map (fun path ->
    Alcotest.test_case (fixture_name path) `Quick (test_fixture path)
  ) files

(* The areas whose fixtures each hold one fault. The code set of [test_fixture]
   cannot see a fault reported twice, or a message that names a recovery value
   in place of what the modeller wrote. *)
let single_fault_areas =
  ["references"; "guards"; "advance"; "dimensions"; "tables"; "forcings"]

let test_one_fault_one_diagnostic () =
  List.iter (fun area ->
    let faulty =
      camdl_files_under ~skip_dirs:["data"]
        (Filename.concat diagnostics_dir ("semantic/" ^ area))
      |> List.filter (fun p -> starts_with ~prefix:"e" (Filename.basename p)) in
    if faulty = [] then Alcotest.failf "no faulty fixture under semantic/%s" area;
    List.iter (fun path ->
      let out = Compiler.compile_outcome ~filename:path (read_file path) in
      if out.value <> None then
        Alcotest.failf "%s compiled to a model" (fixture_name path);
      match out.diagnostics with
      | [ d ] ->
        if d.loc.line = 0 then
          Alcotest.failf "%s: diagnostic has no location" (fixture_name path);
        if String.contains d.message '?' then
          Alcotest.failf "%s: message names a placeholder: %s"
            (fixture_name path) d.message
      | ds ->
        Alcotest.failf "%s: expected one diagnostic, got %d:\n  %s"
          (fixture_name path) (List.length ds)
          (String.concat "\n  "
             (List.map (fun (d : Diagnostics.diagnostic) ->
                d.code ^ " " ^ d.message) ds))) faulty) single_fault_areas

(* What a fixture's one diagnostic points at and says: the line and column where
   it starts, and texts its message, detail and hint hold between them. *)
let reported = [
  "references/e398_table_other_dimension", (13, 36),
    [ "mu[r] expects level(age) on axis age, but 'r' has type level(risk)";
      {|'r' was bound by "r in risk"|}; "share labels"; "camdl docs language-changes" ];
  "references/e398_table_named_axis_other_dimension", (13, 36),
    [ "mu[age = r] expects level(age)" ];
  "references/e398_binder_spelled_like_a_level", (13, 42),
    [ "mu[low] expects level(age)"; {|"low in risk"|} ];
  "references/e398_compartment_binder_cell_other_dimension", (11, 3),
    [ "c[a] expects level(risk)"; "this holds for S, I" ];
  "guards/e398_level_lookups_of_two_dimensions", (17, 15),
    [ "mixing[a] (level(contact)) with wrong[a] (level(risk))" ];
  "e399_consecutive_unordered_read", (16, 3),
    [ "consecutive(patch) requires an ordered dimension"; "seir_defines_pop.tsv";
      "order_by" ];
  "advance/e399_advance_over_an_unordered_dimension", (11, 17),
    [ "advance(age) requires an ordered dimension"; "unordered.tsv"; "order_by" ];
  "e428_range_padding_mismatch", (6, 13), [ "'a01..a9'"; "a01..a09" ];
  "dimensions/e428_range_padding_on_one_end", (5, 24), [ "'a1..a09'"; "a01..a09" ];
  "e428_dimension_source_unknown_function", (5, 23),
    [ "unknown dimension source function 'load'"; "read(...)" ];
  "dimensions/e428_order_key_tied", (5, 14),
    [ "order_tied.tsv"; {|column "ord"|}; "levels 'a' and 'b'" ];
  "dimensions/e428_order_key_disagreeing", (5, 14),
    [ "order_disagreeing.tsv"; {|column "ord"|}; "level 'a'"; "1 at row 2 vs 3 at row 4" ];
  "dimensions/e428_order_key_blank", (5, 14),
    [ "missing"; "order_blank.tsv"; {|column "ord"|}; "level 'b' (row 3)" ];
  "dimensions/e428_order_key_not_a_number", (5, 14),
    [ "'abc'"; "order_not_a_number.tsv"; {|column "ord"|}; "level 'b' (row 3)" ];
  "dimensions/e428_order_key_column_missing", (5, 14),
    [ "'ord' not found in data/order_column_missing.tsv" ];
  "advance/e429_advance_one_level", (10, 20), [ "'age' has one level" ];
  "e429_advance_real_compartment", (21, 13), [ "real compartment 'W'" ];
  "tables/e430_level_table_unknown_level", (12, 44),
    [ "(place=v2)"; "'bogus'"; "d1, d2" ];
  "tables/e430_level_file_unknown_level", (15, 12),
    [ "level_file_unknown_level.tsv row 2"; "'dX'"; "d1, d2" ];
  "e431_level_in_numeric_expr", (15, 38),
    [ "mixing[a] has type `level(contact)`"; "mu[mixing[a]]" ];
  "guards/e431_level_ordered", (16, 15), [ "ordering operator '<'"; "`!=`" ];
  "references/e431_index_is_numeric_lookup", (18, 50),
    [ "num[a] is not a `level(...)` table" ];
]

let test_reported (name, position, parts) () =
  let path = Filename.concat diagnostics_dir ("semantic/" ^ name ^ ".camdl") in
  let ds = (Compiler.compile_outcome ~filename:path (read_file path)).diagnostics in
  let code = String.uppercase_ascii (String.sub (Filename.basename name) 0 4) in
  match List.filter (fun (d : Diagnostics.diagnostic) -> d.code = code) ds with
  | [ d ] ->
    Alcotest.(check (pair int int)) "line and column" position (d.loc.line, d.loc.col);
    let text = String.concat "\n" (d.message :: List.filter_map Fun.id [ d.detail; d.hint ]) in
    List.iter (fun part ->
      if not (Compile_support.contains ~sub:part text) then
        Alcotest.failf "no %S in:\n%s" part text) parts
  | ds -> Alcotest.failf "expected one %s, got %d" code (List.length ds)

(* ── Clean corpus ────────────────────────────────────────────────────────── *)

(* (file basename, code) pairs expected to fire on the corpus. Each entry
   carries a one-line reason. *)
let corpus_allowlist : (string * string) list = [
  (* W105, a transition indexed by two levels of one dimension where one index
     appears only in the rate: these spatial fixtures use the explicit
     per-pair importation form, which generates O(P²) transitions, rather
     than `sum(q in dim where …, …)`. *)
  ("polio_spatial_5.camdl", "W105");
  ("seir_defines_adj.camdl", "W105");
  ("seir_spatial_5_inference.camdl", "W105");
  ("polio_afp_es_2patch.camdl", "W105");
]

(* The model corpora presumed clean. `ocaml/golden/diagnostics/` is pruned:
   its models are checked against their own `# expect:` lines, and many are
   deliberately broken. `tests/fixtures/` and `tests/recovery/` carry real
   `.camdl` models (e.g. `polio_afp_es_2patch.camdl`), all scanned here. *)
let corpus_dirs = [
  ("ocaml/golden",   ["diagnostics"; "data"]);
  ("tests/fixtures", []);
  ("tests/recovery", []);
]

(* Severity policy: a clean corpus must emit no Error, Warning, or Lint
   (L4xx is Warning severity). Info (I300, "dimension could not be
   determined") is non-blocking and fires on otherwise-valid models whose
   parameter dimensions are under-annotated, so it is not an offender; the
   dimcheck `golden_no_false_positives` test likewise ignores Info. *)
let is_offending_severity = function
  | Diagnostics.Error | Diagnostics.Warning -> true
  | Diagnostics.Info -> false

let test_corpus_clean () =
  let allowed basename code =
    List.exists (fun (f, c) -> f = basename && c = code) corpus_allowlist
  in
  let files =
    List.concat_map (fun (rel, skip_dirs) ->
      camdl_files_under ~skip_dirs (root_path rel)) corpus_dirs
  in
  if files = [] then
    Alcotest.failf
      "clean-corpus test found no .camdl files under %s (repo_root=%s)"
      (String.concat ", " (List.map fst corpus_dirs)) repo_root;
  let offenders =
    List.concat_map (fun path ->
      let basename = Filename.basename path in
      emitted_pairs path
      |> List.filter (fun (code, sev) ->
           is_offending_severity sev && not (allowed basename code))
      |> List.map (fun (code, sev) ->
           Printf.sprintf "%s: %s/%s" basename code (severity_to_string sev))
    ) files
  in
  if offenders <> [] then
    Alcotest.failf
      "corpus models emitted unexpected diagnostics (presumed clean):\n  %s"
      (String.concat "\n  " offenders)

(* ── Catalog consistency ─────────────────────────────────────────────────── *)

(* Scan the compiler sources for emit-site codes. Codes appear two ways:
   as `~code:"Xnnn"` arguments and as bare `"Xnnn"` data passed to
   Dimcheck/Validate/Lint/Parser_errors helpers. Both reduce to the literal
   `"Xnnn"` string, so a single literal scan over .ml/.mll/.mly catches all
   of them. The .mly grammar carries parser-action emit sites (E1xx, etc.),
   so it is scanned too. *)

(* Match a 4-char code "Xnnn" (uppercase letter + 3 digits) inside a
   double-quoted literal. We scan for the quoted form to avoid matching
   prose like "E300" in comments without quotes — every real emit site
   passes the code as a string literal. *)
let codes_in_source (txt : string) : string list =
  let n = String.length txt in
  let is_upper c = c >= 'A' && c <= 'Z' in
  let is_digit c = c >= '0' && c <= '9' in
  let acc = ref [] in
  let i = ref 0 in
  while !i < n do
    (* look for the pattern: '"' UPPER DIGIT DIGIT DIGIT '"' *)
    if !i + 5 < n
       && txt.[!i] = '"'
       && is_upper txt.[!i + 1]
       && is_digit txt.[!i + 2]
       && is_digit txt.[!i + 3]
       && is_digit txt.[!i + 4]
       && txt.[!i + 5] = '"'
    then begin
      acc := String.sub txt (!i + 1) 4 :: !acc;
      i := !i + 6
    end else
      incr i
  done;
  !acc

(* gh#920: the scanner above only sees a quoted literal that already has the
   valid shape, so a code-shaped literal that does not, a placeholder such
   as "E25x", is reported neither as "emitted without a catalog row" nor as
   "catalog row without an emit site". Collect those here so the catalog
   test can reject them.

   Two shapes are flagged:
   - any `~code:"…"` argument whose literal is not UPPER + three digits
     (every Diagnostics emit helper takes the code as `~code`);
   - any quoted 4-char literal that begins UPPER DIGIT and continues with
     two alphanumerics that are not both digits ("E25x", "W1ab"), which
     catches the bare-literal emit sites passed to Dimcheck/Validate/Lint.
   The second rule requires a digit in position two so ordinary capitalised
   words in quotes ("Bref", "Uses") are not mistaken for codes. *)
let invalid_codes_in_source (txt : string) : string list =
  let n = String.length txt in
  let is_upper c = c >= 'A' && c <= 'Z' in
  let is_digit c = c >= '0' && c <= '9' in
  let is_alnum c = is_upper c || is_digit c || (c >= 'a' && c <= 'z') in
  let valid s =
    String.length s = 4 && is_upper s.[0]
    && is_digit s.[1] && is_digit s.[2] && is_digit s.[3]
  in
  let acc = ref [] in
  (* Rule 1: `~code:"<literal>"`. *)
  let prefix = "~code:\"" in
  let pl = String.length prefix in
  let i = ref 0 in
  while !i + pl <= n do
    if String.sub txt !i pl = prefix then begin
      match String.index_from_opt txt (!i + pl) '"' with
      | Some j ->
        let lit = String.sub txt (!i + pl) (j - !i - pl) in
        if not (valid lit) then acc := lit :: !acc;
        i := j + 1
      | None -> i := n
    end else incr i
  done;
  (* Rule 2: a bare quoted literal shaped like a code but not one. *)
  let i = ref 0 in
  while !i + 5 < n do
    if txt.[!i] = '"'
       && is_upper txt.[!i + 1]
       && is_digit txt.[!i + 2]
       && is_alnum txt.[!i + 3]
       && is_alnum txt.[!i + 4]
       && txt.[!i + 5] = '"'
    then begin
      let lit = String.sub txt (!i + 1) 4 in
      if not (valid lit) then acc := lit :: !acc;
      i := !i + 6
    end else incr i
  done;
  List.sort_uniq String.compare !acc

let rec source_files_under dir : string list =
  if not (Sys.file_exists dir && Sys.is_directory dir) then []
  else
    Sys.readdir dir
    |> Array.to_list
    |> List.sort String.compare
    |> List.concat_map (fun entry ->
         let p = Filename.concat dir entry in
         if Sys.is_directory p then source_files_under p
         else if List.exists (Filename.check_suffix p) [".ml"; ".mll"; ".mly"]
         then [p] else [])

module SS = Set.Make (String)

let emitted_codes () : SS.t =
  let files = source_files_under (root_path "ocaml/lib") in
  List.fold_left (fun s f ->
    List.fold_left (fun s c -> SS.add c s) s (codes_in_source (read_file f))
  ) SS.empty files

(* Parse the catalog. Two kinds of table rows carry codes in their first
   cell: a single code `| Xnnn | ... |`, and a range `| Xnnn–Xmmm | ... |`
   (en-dash or hyphen). A range denotes a reserved namespace: the emit side
   need not populate every code in it, so ranges are exempt from the
   "every catalog code is emitted" direction, but they do cover any emitted
   code that falls inside them. Returns (single_codes, ranges) where a range is
   (prefix_char, lo, hi). *)
let parse_catalog () : SS.t * (char * int * int) list =
  let txt = read_file (root_path "docs/dev/warning-catalog.md") in
  let singles = ref SS.empty in
  let ranges = ref [] in
  List.iter (fun line ->
    let l = trim line in
    if starts_with ~prefix:"|" l then begin
      match split_on '|' l with
      | _ :: cell :: _ ->
        let cell = trim cell in
        let cn = String.length cell in
        let is_upper c = c >= 'A' && c <= 'Z' in
        let is_digit c = c >= '0' && c <= '9' in
        let parse_code_at off =
          if off + 3 < cn + 1
             && off + 3 < cn
             && is_upper cell.[off]
             && is_digit cell.[off + 1]
             && is_digit cell.[off + 2]
             && is_digit cell.[off + 3]
          then Some (cell.[off], int_of_string (String.sub cell (off + 1) 3))
          else None
        in
        (match parse_code_at 0 with
         | None -> ()
         | Some (p1, n1) ->
           (* A range looks like "Xnnn–Xmmm" or "Xnnn-Xmmm"; the dash sits at
              offset 4. The en-dash is multi-byte (UTF-8 E2 80 93), so the
              cell is a range when a second code with the same letter
              follows anywhere after offset 4. *)
           let is_single () =
             cn = 4
           in
           if is_single () then
             singles := SS.add (Printf.sprintf "%c%03d" p1 n1) !singles
           else begin
             (* find a second code anywhere after offset 4 *)
             let second = ref None in
             let j = ref 4 in
             while !second = None && !j + 3 < cn do
               (match parse_code_at !j with
                | Some (p2, n2) when p2 = p1 -> second := Some n2
                | _ -> ());
               incr j
             done;
             (match !second with
              | Some n2 when n2 >= n1 -> ranges := (p1, n1, n2) :: !ranges
              | _ ->
                (* code followed by trailing prose, not a range: treat the
                   leading code as a single. *)
                singles := SS.add (Printf.sprintf "%c%03d" p1 n1) !singles)
           end)
      | _ -> ()
    end
  ) (split_on '\n' txt);
  (!singles, !ranges)

let code_in_range (code : string) (p, lo, hi) =
  String.length code = 4
  && code.[0] = p
  && (let n = try int_of_string (String.sub code 1 3) with _ -> -1 in
      n >= lo && n <= hi)

let test_catalog_consistency () =
  (* gh#920: a code-shaped literal the scanner cannot classify is a failure,
     since neither direction below would see it. *)
  let invalid =
    source_files_under (root_path "ocaml/lib")
    |> List.concat_map (fun f ->
         invalid_codes_in_source (read_file f)
         |> List.map (fun c ->
              Printf.sprintf "%s: %S" (Filename.basename f) c))
  in
  if invalid <> [] then
    Alcotest.failf
      "not a valid diagnostic code (must be an uppercase letter + 3 digits, \
       and catalogued in docs/dev/warning-catalog.md):\n  %s"
      (String.concat "\n  " invalid);
  let emitted = emitted_codes () in
  let (singles, ranges) = parse_catalog () in
  let covered code =
    SS.mem code singles || List.exists (code_in_range code) ranges
  in
  (* Direction 1: every emitted code is documented (by a single row or a
     covering range). Catches a new emit site shipped without a catalog
     entry. *)
  let orphan_emit =
    SS.elements emitted |> List.filter (fun c -> not (covered c))
  in
  (* Direction 2: every single-code catalog row has an emit site.
     Range rows are reserved namespaces and exempt. Catches a stale
     catalog row for a code that no longer exists. *)
  let orphan_catalog =
    SS.elements singles |> List.filter (fun c -> not (SS.mem c emitted))
  in
  if orphan_emit <> [] then
    Alcotest.failf
      "emit sites with NO catalog row (add to docs/dev/warning-catalog.md):\n  %s"
      (String.concat ", " orphan_emit);
  if orphan_catalog <> [] then
    Alcotest.failf
      "catalog rows with NO emit site (stale — remove or implement):\n  %s"
      (String.concat ", " orphan_catalog);
  (* Non-vacuity guard: a parsing bug that produced empty sets would make
     both directions trivially pass. Assert we actually found a healthy
     number of codes on both sides. *)
  Alcotest.(check bool) "scanned a non-trivial number of emit codes"
    true (SS.cardinal emitted > 50);
  Alcotest.(check bool) "parsed a non-trivial number of catalog codes"
    true (SS.cardinal singles + List.length ranges > 20)

(* The scanner's own contract, on synthetic input: placeholders are caught
   in both emit shapes; valid codes and capitalised words are not. "E2x"
   is reachable only by the `~code:` rule and "W1ab" only by the
   bare-literal rule, so each rule is exercised on its own. *)
let test_invalid_code_scanner () =
  let got = invalid_codes_in_source
      {|Diagnostics.error d ~code:"E25x" ~loc;
        Diagnostics.error d ~code:"E250" ~loc;
        Diagnostics.warning d ~code:"E2x" ~loc;
        Dimcheck.report "W1ab" msg; Lint.emit "L402" msg;
        let kind = "Bref" in let x = "Uses" in ()|} in
  Alcotest.(check (list string)) "only the placeholders are flagged"
    ["E25x"; "E2x"; "W1ab"] got

(* ── One code, one kind of diagnostic (gh#1214) ──────────────────────────────

   A code names one kind of problem, so documentation, `--json-errors`
   consumers and tests can refer to it. The reuse this guards against is a
   code taken over by a second, unrelated check, which in practice lands in
   another stage's source file: E310 named both a transition with no net
   effect (the expander) and an overflowing dimension exponent (the dimension
   checker); E101 both an invalid `origin` (the parser) and a built-in called
   with the wrong arguments (the expander).

   So every code's literal must appear in one source file under ocaml/lib,
   unless the code is listed below with the exact set of files. A file that
   only reads a code (the doctest classifier) counts as a site, so it is
   listed too. A listed set that no longer matches the sources also fails,
   so the lists cannot go stale. Reuse inside one file (E104 named two
   likelihood errors, both in parser.mly) is not detectable this way; the
   catalog's one row per code is the check there. *)

(* Codes emitted from several files with one meaning. *)
let shared_codes : (string * string list) list = [
  (* undeclared name; diagnostics.ml has it only in a doc-comment example *)
  "E100", ["diagnostics.ml"; "expander.ml"];
  (* a table reference or a row of a table's file with the wrong number of
     index columns: index_resolver.ml has the reference, expander.ml the
     schedule and data-file forms *)
  "E202", ["expander.ml"; "index_resolver.ml"];
  (* a name that is no level of the dimension it indexes: index_resolver.ml has
     an index slot, expander.ml the other places that name a dimension's level
     or a dimension *)
  "E263", ["expander.ml"; "index_resolver.ml"];
  (* a list table where a scalar, a dimension or a level is expected:
     index_resolver.ml has the `where` guard *)
  "E385", ["expander.ml"; "index_resolver.ml"];
  (* a malformed `simulate`, `output` or reactive configuration block *)
  "E106", ["expander.ml"; "parser.mly"];
  (* a data file the model names is missing (delimited_file.ml) or the call has
     no path (expander.ml); doctest.ml reads the code to skip data blocks *)
  "E200", ["delimited_file.ml"; "doctest.ml"; "expander.ml"];
  (* a column fault of a data file: delimited_file.ml checks that the header's
     names are usable, expander.ml that they are the ones the table needs *)
  "E383", ["delimited_file.ml"; "expander.ml"];
  (* an unknown or repeated keyword argument *)
  "E251", ["expander.ml"; "parser.mly"];
  (* a dimension's declared levels are not usable: parser.mly refuses the
     forms the tree has no place for, expander.ml checks the levels *)
  "E428", ["expander.ml"; "parser.mly"];
  (* an invalid `advance(D)`: parser.mly refuses arguments other than one
     dimension name, expander.ml checks the declaration *)
  "E429", ["expander.ml"; "parser.mly"];
  (* a constant expression whose value is NaN or infinite: compiler.ml
     renders Validate's report for an expression, expander.ml reports a typed
     `let` constant, which it evaluates itself (gh#1207) *)
  "E520", ["compiler.ml"; "expander.ml"];
  (* the dimension checker: dim_sites.ml generates the sites, dimcheck.ml
     the equations *)
  "E297", ["dim_sites.ml"; "dimcheck.ml"];
  "E300", ["dim_sites.ml"; "dimcheck.ml"];
  "E301", ["dim_sites.ml"; "dimcheck.ml"];
  "E302", ["dim_sites.ml"; "dimcheck.ml"];
  "E304", ["dim_sites.ml"; "dimcheck.ml"];
  "E316", ["dim_sites.ml"; "dimcheck.ml"];
  (* a time that is not a time *)
  "E315", ["dim_sites.ml"; "expander.ml"];
  (* a malformed `covers` declaration *)
  "E349", ["expander.ml"; "parser.mly"];
  (* reparameterization dimensional mismatch: expander emits pre-lowered source
     sites (keeping UnitLiteral), dim_sites emits IR-level fallback sites *)
  "E397", ["dim_sites.ml"; "expander.ml"];
]

(* Codes emitted from several files with more than one meaning, not yet
   split. Nothing may be added here; an entry leaves when its code is split. *)
let known_reuse : (string * string list) list = [
  (* a syntax error, and an internal error (an exception the front end
     caught, or the expander's unlowered `via`) *)
  "E001", ["compiler.ml"; "doctest.ml"; "expander.ml"; "parser.mly"];
  (* E270, E271, E273 and E274 each name an observation-surface migration
     (parser.mly) and unrelated expander errors: a list or range in a scalar
     position, a shaped `let`'s index count, and reactive-trigger errors. *)
  "E270", ["expander.ml"; "parser.mly"];
  "E271", ["expander.ml"; "parser.mly"];
  "E273", ["expander.ml"; "parser.mly"];
  "E274", ["expander.ml"; "parser.mly"];
]

let code_files () : (string * string list) list =
  let tbl : (string, SS.t) Hashtbl.t = Hashtbl.create 256 in
  List.iter (fun f ->
    let base = Filename.basename f in
    List.iter (fun c ->
      let prev = Option.value (Hashtbl.find_opt tbl c) ~default:SS.empty in
      Hashtbl.replace tbl c (SS.add base prev)) (codes_in_source (read_file f)))
    (source_files_under (root_path "ocaml/lib"));
  Hashtbl.fold (fun c fs acc -> (c, SS.elements fs) :: acc) tbl []
  |> List.sort compare

(* The rule, separated from the sources so it can be tested on its own. *)
let code_reuse_violations ~listed (files : (string * string list) list) =
  let multi = List.filter (fun (_, fs) -> List.length fs > 1) files in
  let unlisted =
    List.filter_map (fun (c, fs) ->
      match List.assoc_opt c listed with
      | Some lfs when List.sort compare lfs = fs -> None
      | Some lfs ->
        Some (Printf.sprintf "%s is listed as emitted from %s but is emitted from %s"
                c (String.concat ", " lfs) (String.concat ", " fs))
      | None ->
        Some (Printf.sprintf "%s is emitted from %s" c (String.concat ", " fs)))
      multi
  in
  let stale =
    List.filter_map (fun (c, _) ->
      if List.mem_assoc c multi then None
      else Some (Printf.sprintf "%s is listed but is emitted from one file or none" c))
      listed
  in
  unlisted @ stale

let test_one_code_one_kind () =
  let violations =
    code_reuse_violations ~listed:(shared_codes @ known_reuse) (code_files ()) in
  if violations <> [] then
    Alcotest.failf
      "a diagnostic code names one kind of problem. Give a new meaning its \
       own code (and a row in docs/dev/warning-catalog.md); if the sites \
       really are one kind, add the code to [shared_codes]:\n  %s"
      (String.concat "\n  " violations)

(* The second meanings of E104 and E101 have their own codes. Pinned by the
   message, since the placeholder these errors recover to produces further
   diagnostics a fixture's code set would have to list. *)
let obs_model lik = Printf.sprintf {camdl|time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters {
  beta  : rate
  gamma : rate
  k     : positive
}
transitions {
  infection : S --> I  @ beta * S * I / N
  recovery  : I --> R  @ gamma * I
}
observations {
  cases {
    columns       { time : time, cases : count }
    projected     = I
    emit_schedule = every 7 'days
    %s
  }
}
init {
  S = 990
  I = 10
}
simulate { from = 0 'days  to = 100 'days }
|camdl} lik

let code_of_message ~prefix src =
  Compiler.collect_diagnostics ~name:"m" ~filename:"m.camdl" src
  |> List.filter_map (fun (d : Diagnostics.diagnostic) ->
       if starts_with ~prefix d.message then Some d.code else None)

let test_split_codes () =
  Alcotest.(check (list string)) "unknown likelihood family is E104" ["E104"]
    (code_of_message ~prefix:"unknown likelihood"
       (obs_model "cases ~ negbinomial(mean = projected, r = k)"));
  Alcotest.(check (list string)) "a likelihood value that is not a call is E118"
    ["E118"]
    (code_of_message ~prefix:"likelihood value must be a function call"
       (obs_model "likelihood = projected"));
  Alcotest.(check (list string)) "an invalid origin is E101" ["E101"]
    (code_of_message ~prefix:"invalid origin declaration"
       ("origin = date(2020, 3, 1)\n" ^ obs_model "cases ~ poisson(rate = projected)"))

let test_one_code_one_kind_rule () =
  let listed = [ "E002", ["a.ml"; "b.ml"]; "E003", ["a.ml"; "b.ml"] ] in
  let files = [ "E001", ["a.ml"; "b.ml"];   (* reused, unlisted *)
                "E002", ["a.ml"; "b.ml"];   (* listed, matches *)
                "E003", ["a.ml"];           (* listed, stale *)
                "E004", ["a.ml"] ] in       (* one file *)
  Alcotest.(check (list string)) "unlisted reuse and stale entries flagged"
    [ "E001 is emitted from a.ml, b.ml";
      "E003 is listed but is emitted from one file or none" ]
    (code_reuse_violations ~listed files)

(* ── check ↔ compile parity (gh#9, gh#170) ───────────────────────────────────

   `camdl check` and a full compile must not disagree on whether a model is
   valid. A `check` that skips a stage the compile runs accepts models the
   compile rejects: gh#9 skipped dimension checking, and gh#170 skipped
   Validate, so a dangling observation reference (E507) passed `check` and
   failed the compile. `check` reads its diagnostics from
   [Compiler.collect_detail], whose analysis runs the stages
   [Compiler.compile] runs; these tests pin the agreement.

   The two production surfaces are compared directly:
     - check side: [Compiler.collect_detail], the function `Inspect.run_check`
       consumes, collapsed to its Error-severity codes.
     - compile side: [Compiler.compile], collapsed to the error codes of the
       JSON payload in its [Error] return, which carries every error,
       front-end or post-expansion.

   A divergence is one side accepting and the other rejecting, or the two
   reporting different code sets. *)

(* Pass the real source path as [~filename] so data-dependent models (a
   `patch` dimension `read(...)` from `data/*.tsv`) resolve their files
   relative to their own directory — exactly as [emitted_pairs] does.
   Compiling these out of their source dir would spuriously fail expansion
   (E200/E100/E263) and is not what either pipeline does in practice. *)

(* Error codes (sorted-unique) from the check pipeline: the diagnostics
   `run_check` renders. Only Error severity counts toward
   accept/reject parity; warnings/infos (e.g. L402) don't fail a compile. *)
let check_error_codes ~filename src : string list =
  let (_detail, diags, _src) =
    Compiler.collect_detail ~name:(Filename.basename filename) ~filename src in
  diags.Diagnostics.diags
  |> List.filter (fun (d : Diagnostics.diagnostic) ->
       d.severity = Diagnostics.Error)
  |> List.map (fun (d : Diagnostics.diagnostic) -> d.code)
  |> List.sort_uniq String.compare

(* Error codes (sorted-unique) from the compile pipeline. [Compiler.compile]
   prints to stderr and returns [Error json] for any compile failure,
   front-end (lex/parse/expand) or post-expansion (e.g. Validate E507).
   Under [json_errors_mode] the payload is a JSON array, which is parsed for
   `"code"` fields. An [Ok] compile yields []. *)
let compile_error_codes ~filename src : string list =
  let codes_of_json (payload : string) : string list =
    (* payload is a JSON array of diagnostic objects, each with a "code" and a
       "severity". The compile payload carries every diagnostic (errors,
       warnings such as W104, and infos), so it is filtered to "error"
       severity to compare like-for-like with [check_error_codes] above, which likewise
       keeps only Error-severity codes. Accept/reject (error-set) parity is the
       property under test; a warning that fires alongside an error must not
       register as a divergence. If it isn't valid JSON (the non-json
       "compilation failed" sentinel should never appear here since we set json
       mode), fall back to []. *)
    match Yojson.Safe.from_string payload with
    | exception _ -> []
    | `List items ->
      List.filter_map (fun item ->
        match item with
        | `Assoc fields ->
          (match List.assoc_opt "severity" fields, List.assoc_opt "code" fields with
           | Some (`String "error"), Some (`String c) -> Some c
           | _ -> None)
        | _ -> None) items
      |> List.sort_uniq String.compare
    | _ -> []
  in
  let prev = !Diagnostics.json_errors_mode in
  Diagnostics.json_errors_mode := true;
  let result =
    match Compiler.compile ~name:(Filename.basename filename) ~filename src with
    | Ok _ -> []
    | Error payload -> codes_of_json payload
  in
  Diagnostics.json_errors_mode := prev;
  result

(* gh#170: the dangling-obs fixture (E507, independent of stratified
   incidence) must be rejected by both pipelines with E507. The defect was
   `check` accepting it (an empty code set) while the compile rejected it. *)
let dangling_obs_fixture =
  Filename.concat diagnostics_dir "semantic/e507_dangling_obs_transition.camdl"

let test_dangling_obs_parity () =
  let src = read_file dangling_obs_fixture in
  let check_codes   = check_error_codes   ~filename:dangling_obs_fixture src in
  let compile_codes = compile_error_codes ~filename:dangling_obs_fixture src in
  Alcotest.(check bool) "check rejects (E507 present)"
    true (List.mem "E507" check_codes);
  Alcotest.(check bool) "compile rejects (E507 present)"
    true (List.mem "E507" compile_codes);
  Alcotest.(check (list string)) "check and compile agree on the error-code set"
    compile_codes check_codes

(* Across every fixture in the directories below, the check and compile
   error-code sets must be identical, so a `run_check` that drifts from the
   compile fails here whichever stage it skips.

   `ocaml/golden/diagnostics/dimcheck/` is excluded (deliberately broken
   dimension negatives, several crafted to trip a single pass in isolation).
   `diagnostics/lints/` and `diagnostics/semantic/` are included: they carry
   the E507 fixture plus L402 and clean models, exercising the
   warning-vs-error boundary of the parity (a lint warns in both and must not
   show up as an error-code divergence). *)
let parity_corpus_dirs = [
  ("ocaml/golden/diagnostics/lints",    ["data"]);
  ("ocaml/golden/diagnostics/semantic", []);
  ("ocaml/golden",     ["diagnostics"; "data"]);
  ("tests/fixtures",   []);
  ("tests/recovery",   []);
]

let test_corpus_check_compile_parity () =
  let files =
    List.concat_map (fun (rel, skip_dirs) ->
      camdl_files_under ~skip_dirs (root_path rel)) parity_corpus_dirs
  in
  if files = [] then
    Alcotest.failf
      "parity test found no .camdl files under %s (repo_root=%s)"
      (String.concat ", " (List.map fst parity_corpus_dirs)) repo_root;
  let divergences =
    List.filter_map (fun path ->
      let src = read_file path in
      let check_codes   = check_error_codes   ~filename:path src in
      let compile_codes = compile_error_codes ~filename:path src in
      if check_codes <> compile_codes then
        Some (Printf.sprintf
          "%s\n      check:   [%s]\n      compile: [%s]"
          (Filename.basename path)
          (String.concat ", " check_codes)
          (String.concat ", " compile_codes))
      else None
    ) files
  in
  if divergences <> [] then
    Alcotest.failf
      "check ↔ compile error-code divergence on %d fixture(s):\n    %s"
      (List.length divergences) (String.concat "\n    " divergences)

(* ── One lookup site for dimension levels ────────────────────────────────────

   `Expander.dim_values` (backed by `Domain_registry.level_names_opt`) returns
   `option` so "no such dimension" is distinct from "a dimension with no
   levels". Raw `assoc_opt` lookups over an unencapsulated dimension list would
   re-create that conflation where the type checker cannot see it. The scan
   pins that `expander.ml` and `inspect.ml` have zero raw `dim_registry`
   accesses and route level lookups through `Domain_registry.level_names_opt`
   inside `Expander.dim_values`. *)
let dim_registry_lookup_lines () : (string * int * string) list =
  let files =
    List.filter (fun p ->
      List.mem (Filename.basename p) ["expander.ml"; "inspect.ml"])
      (source_files_under (root_path "ocaml/lib/compiler"))
  in
  List.concat_map (fun path ->
    let has needle line = List.exists (fun i ->
      i + String.length needle <= String.length line
      && String.sub line i (String.length needle) = needle)
      (List.init (max 0 (String.length line - String.length needle + 1))
         (fun i -> i))
    in
    String.split_on_char '\n' (read_file path)
    |> List.mapi (fun i l -> (i + 1, l))
    |> List.filter_map (fun (n, l) ->
         if has "Domain_registry.level_names_opt" l
            || (has "dim_registry" l && has "assoc_opt" l)
         then Some (Filename.basename path, n, String.trim l) else None)
  ) files

let test_dim_registry_single_lookup_site () =
  let sites = dim_registry_lookup_lines () in
  (* Non-vacuity: the scan must find the accessor itself, or it is not
     looking at the right sources. *)
  Alcotest.(check bool) "the scan reaches expander.ml" true
    (List.exists (fun (f, _, _) -> f = "expander.ml") sites);
  match sites with
  | [(_, _, _)] -> ()
  | _ ->
    Alcotest.failf
      "expected exactly ONE `Domain_registry.level_names_opt` lookup (inside \
       Expander.dim_values); found %d — route the others through the accessor:\n  %s"
      (List.length sites)
      (String.concat "\n  "
         (List.map (fun (f, n, l) -> Printf.sprintf "%s:%d  %s" f n l) sites))

(* ── gh#1210: parser-action errors survive a failed parse or expansion ───────

   Parser actions record some errors (the comma-separated scenario `set`
   block, E001 with an explanatory message) and let the parse go on. They
   must reach the diagnostics when a later syntax error stops the parse, or
   the front end stops for another reason; the defect was that they reached
   them only when parsing and expansion both succeeded. *)

let sir_head = {camdl|
time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters {
  beta  : rate  in [0.001, 2.0]
  gamma : rate  in [0.001, 1.0]
}
transitions {
  infection : S --> I  @ beta * S * (I / N)
  recovery  : I --> R  @ gamma * I
}
init {
  S = 990
  I = 10
}
simulate { from = 0 'days
  to = 50 'days }
scenarios { baseline { set = { beta = 0.3, gamma = 0.1 } } }
|camdl}

let contains ~sub s =
  let n = String.length sub and m = String.length s in
  let rec go i = i + n <= m && (String.sub s i n = sub || go (i + 1)) in
  go 0

let comma_error_reported (ds : Diagnostics.diagnostic list) =
  List.exists (fun (d : Diagnostics.diagnostic) ->
    d.code = "E001" && contains ~sub:"separated by newlines" d.message) ds

(* A later syntax error stops the parse. *)
let test_pending_errors_survive_syntax_error () =
  let ds =
    Compiler.collect_diagnostics ~name:"pae" ~filename:"pae.camdl"
      (sir_head ^ "let oops = = 3\n")
  in
  Alcotest.(check bool) "the later syntax error is reported" true
    (List.exists (fun (d : Diagnostics.diagnostic) ->
       d.code = "E001" && d.message = "syntax error") ds);
  Alcotest.(check bool) "the comma error recorded before it is reported" true
    (comma_error_reported ds)

(* ── gh#1213: scenario, forcing, table and no-net-effect diagnostics are
   located ───────────────────────────────────────────────────────────────────

   The defect was these being reported with no source location (`line: 0` in
   the JSON), though the scenario declaration, the transition, the forcing and
   the table all carry one. Each case states the line its diagnostic must
   point at. *)

let sir_with ~transitions ~extra = Printf.sprintf {camdl|time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters {
  beta  : rate  in [0.001, 2.0]
  gamma : rate  in [0.001, 1.0]
}
%s
transitions {
  infection : S --> I  @ beta * S * (I / N)
  %s
}
init {
  S = 990
  I = 10
}
simulate {
  from = 0 'days
  to   = 80 'days
}
|camdl} extra transitions

let lines_of_code code src =
  Compiler.collect_diagnostics ~name:"m" ~filename:"m.camdl" src
  |> List.filter (fun (d : Diagnostics.diagnostic) -> d.code = code)
  |> List.map (fun (d : Diagnostics.diagnostic) -> d.loc.line)
  |> List.sort_uniq compare

let check_located ~code ~line src () =
  Alcotest.(check (list int)) (code ^ " points at its declaration") [line]
    (lines_of_code code src)

let recovery = "recovery  : I --> R  @ gamma * I"

let located_cases = [
  "E310 no net effect, at the transition", "E310", 11,
  sir_with ~extra:"" ~transitions:"recovery : I + S --> I + S @ gamma * I";
  "E268 scenario set, at the scenario", "E268", 22,
  sir_with ~extra:"" ~transitions:recovery
  ^ "scenarios {\n  baseline { set = { beta = 0.3\n    gammma = 0.1 } }\n}\n";
  "E354 scenario extends, at the scenario", "E354", 22,
  sir_with ~extra:"" ~transitions:recovery
  ^ "scenarios {\n  child { extends = parentt }\n}\n";
  "E291 reserved scenario name, at the scenario", "E291", 22,
  sir_with ~extra:"" ~transitions:recovery
  ^ "scenarios {\n  fitted { set = { beta = 0.3 } }\n}\n";
  "E312 forcing argument, at the forcing", "E312", 8,
  sir_with ~transitions:recovery
    ~extra:"forcing { school : periodic 'ratio { period = 365 'count  \
            values = [1.0, 0.5] } }";
  "E302 table cell, at the table", "E302", 9,
  sir_with ~transitions:recovery
    ~extra:"dimensions { age = [young, old] }\ntables { mu[age] : count = [beta, beta] }";
  "E305 balance expression, at the balance", "E305", 21,
  sir_with ~extra:"" ~transitions:recovery ^ "balance {\n  R = beta\n}\n";
]

(* The calendar checks (E321: an instant plus a calendar duration) on a model
   with an origin, one line above the plain model's lines. *)
let anchored src = "origin = date(\"2020-02-24\")\n" ^ src
let instant_plus_months = "date(\"2020-02-24\") + 6 'months"

let calendar_located_cases = [
  "E321 in a let body, at the let", "E321", 9,
  anchored (sir_with ~transitions:recovery
              ~extra:("let bad = " ^ instant_plus_months));
  "E321 in a forcing argument, at the forcing", "E321", 9,
  anchored (sir_with ~transitions:recovery
              ~extra:("forcing { school : sinusoid 'ratio { amplitude = 0.1  \
                       baseline = " ^ instant_plus_months
                      ^ "  period = 365 'days  phase = 0 'days } }"));
  "E321 in a balance, at the balance", "E321", 22,
  anchored (sir_with ~extra:"" ~transitions:recovery
            ^ "balance {\n  R = " ^ instant_plus_months ^ "\n}\n");
  "E321 in an ODE derivative, at the equation", "E321", 23,
  anchored (Printf.sprintf {camdl|time_unit = 'days
compartments { S, I, R, W : real }
let N = S + I + R
parameters {
  beta  : rate  in [0.001, 2.0]
  gamma : rate  in [0.001, 1.0]
}
transitions {
  infection : S --> I  @ beta * S * (I / N)
  recovery  : I --> R  @ gamma * I
}
init {
  S = 990
  I = 10
  W = 0
}
simulate {
  from = 0 'days
  to   = 80 'days
}
ode {
  W = %s
}
|camdl} instant_plus_months);
]

(* No diagnostic the fixtures produce is unlocated, except for these
   (fixture, code) pairs, which are not located. Keyed by fixture so
   that a code located at some sites cannot lose its location at another. *)
let unlocated_allowed = [
  (* a built-in called with the wrong arguments: a call has no span *)
  "semantic/e120_builtin_arity.camdl", "E120";
  (* a data file that cannot be read, and its absolute path *)
  "lints/w104_read_absolute_path.camdl", "E200";
  "lints/w104_read_absolute_path.camdl", "W104";
  (* a dimension exponent too large to represent: a whole-model failure *)
  "dimcheck/powers/pw_exponent_overflow.camdl", "E319";
  (* a parameter whose dimension could not be determined *)
  "dimcheck/observations/normal_count_noise_he2010.camdl", "I300";
  "dimcheck/priors/pr_units_theta_undetermined.camdl", "I300";
  "dimcheck/solver/jointly_undetermined.camdl", "I300";
  "dimcheck/solver/solve_contradiction.camdl", "I300";
  "dimcheck/solver/solve_not_integral.camdl", "I300";
]

let test_fixture_diagnostics_located () =
  let files = camdl_files_under ~skip_dirs:["data"] diagnostics_dir in
  let offenders =
    List.concat_map (fun path ->
      Compiler.collect_diagnostics ~name:(Filename.basename path)
        ~filename:path (read_file path)
      |> List.filter (fun (d : Diagnostics.diagnostic) ->
           d.loc.line = 0
           && not (List.mem (fixture_name path, d.code) unlocated_allowed))
      |> List.map (fun (d : Diagnostics.diagnostic) ->
           Printf.sprintf "%s: %s %s" (fixture_name path) d.code d.message))
      files
  in
  if offenders <> [] then
    Alcotest.failf "diagnostics with no source location:\n  %s"
      (String.concat "\n  " offenders)

(* ── Driver ──────────────────────────────────────────────────────────────── *)

let () =
  Alcotest.run "diagnostics" [
    "dim_registry", [
      Alcotest.test_case "dim_registry is read through one accessor"
        `Quick test_dim_registry_single_lookup_site;
    ];
    "fixtures", fixture_cases ();
    "single-fault", [
      Alcotest.test_case "one fault, one located diagnostic, no model" `Quick
        test_one_fault_one_diagnostic;
    ];
    "reported",
      List.map (fun ((name, _, _) as case) ->
        Alcotest.test_case name `Quick (test_reported case)) reported;
    "corpus", [
      Alcotest.test_case "model corpus is diagnostic-clean" `Quick test_corpus_clean;
    ];
    "catalog", [
      Alcotest.test_case "emit sites ↔ warning-catalog.md" `Quick test_catalog_consistency;
      Alcotest.test_case "scanner flags code-shaped non-codes (gh#920)"
        `Quick test_invalid_code_scanner;
      Alcotest.test_case "one code, one kind of diagnostic (gh#1214)"
        `Quick test_one_code_one_kind;
      Alcotest.test_case "the one-code rule on synthetic input"
        `Quick test_one_code_one_kind_rule;
      Alcotest.test_case "E104/E118 and E101 name one error each (gh#1214)"
        `Quick test_split_codes;
    ];
    "located-gh1213",
      (List.map (fun (name, code, line, src) ->
         Alcotest.test_case name `Quick (check_located ~code ~line src))
         (located_cases @ calendar_located_cases)
       @ [ Alcotest.test_case "fixture diagnostics have a location" `Quick
             test_fixture_diagnostics_located ]);
    "pending-errors-gh1210", [
      Alcotest.test_case "kept when a later syntax error stops the parse"
        `Quick test_pending_errors_survive_syntax_error;
    ];
    "check-compile-parity", [
      Alcotest.test_case "dangling obs (E507) rejected by check AND compile"
        `Quick test_dangling_obs_parity;
      Alcotest.test_case "every fixture: check error-set = compile error-set"
        `Quick test_corpus_check_compile_parity;
    ];
  ]
