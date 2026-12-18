let usage_text = {|camdlc — the camdl compiler. Expands a .camdl model into the JSON
intermediate representation (IR) the runtime consumes, with unit/dimension
checking and symbolic gradients.

Usage:
  camdlc FILE.camdl [--set NAME=VALUE ...]   compile to IR JSON (stdout)
  camdlc check   FILE.camdl [--no-dim-check]
                                             parse + type-check; report diagnostics
  camdlc inspect FILE.camdl [OPTIONS]        print model structure (summary, dims, ...)
  camdlc doctest [--gate] FILE.md ...        compile the camdl blocks in Markdown docs
  camdlc render  FILE.camdl [--format json]  render the model as LaTeX (or JSON, for display)

Flags (compile):
  --set NAME=VALUE   override a parameter value
  --define 'NAME = EXPR'
                     add a definition to the model's lets for `camdl eval`,
                     lowered and dimension-checked in the model's scope
  --json-errors      emit diagnostics as a JSON array to stderr
  --no-dim-check     disable dimensional analysis (only for a confirmed false positive)
  --no-state-grad    skip the state-Jacobian (rate_state_grad); smaller IR for
                     forward sim + gradient-free fits (IF2/PMMH/PF/MH), but the
                     IR can't be fit with `nl-lbfgs` on the ODE backend
  --camdl-version    print the compiler's git hash

To run models — simulate, fit, profile, browse results — use `camdl`,
which also wraps these compiler commands (camdl compile/check/inspect/doctest).
Run `camdl --help`.
|}

let inspect_usage_text = {|usage: camdlc inspect FILE.camdl [OPTIONS]

Prints the structure of a model: with no option, a summary of it.

Reports (one per run; when several are given, the first listed here wins):
  --cost-report            where the work of evaluating the rates lies
  --dims                   the physical dimension inferred for each parameter
  --tables [PATTERN]       each table's source and values
  --forcings [PATTERN]     each forcing and its definition
  --noise [PATTERN]        each noise process, its components and implied correlation matrix
  --reparameterization [N] declared reparameterization map(s), equations and Jacobian
  --compartments           each compartment, its dimensions and expanded names
  --parameters             the parameters, grouped by kind
  --count                  how many expanded transitions each declaration yields;
                           with --transitions PATTERN or --transition NAME, only
                           the declarations that match
  --transitions [PATTERN]  each transition as written, with its expanded rates
  --transition NAME        one expanded transition, such as infection_a
  --let NAME               one `let` definition and the transitions that use it
  --summary                the summary (the default)

A PATTERN is a name, or a glob in which `*` matches any text.

Display:
  --format text|json       output format (default: text; `json` supported with --parameters)
  --ascii                  write operators in ASCII (`*` rather than `×`)
  --no-color               turn colour off
  --help, -h               print this help
|}

let () =
  let args = Array.to_list Sys.argv |> List.tl in
  try
  match args with
  | [] ->
    print_string usage_text;
    exit 1

  (* ── camdlc --help / -h ───────────────────────────────────────────── *)
  | "--help" :: _ | "-h" :: _ ->
    print_string usage_text;
    exit 0

  (* ── camdlc doctest [--gate] [--verbose] FILE.md ... ──────────────── *)
  | "doctest" :: rest ->
    Doctest.main rest

  (* ── camdlc render FILE.camdl  (the pre-expansion model as LaTeX, KaTeX
     JSON or a flow graph) ── *)
  | "render" :: rest ->
    let validate_decls file decls =
      let has_derived =
        List.exists (function
          | Ast.DCompartments items ->
            List.exists (function Ast.CompDerived _ -> true | Ast.CompSimulated _ -> false) items
          | _ -> false) decls
      in
      if not has_derived then Ok ()
      else
        let source_dir = Filename.dirname file in
        let name = Filename.remove_extension (Filename.basename file) in
        let (_model, ctx, _sum) = Expander.expand_detail ~source_dir ~filename:file name decls in
        let derived_errors =
          List.filter (fun (d : Diagnostics.diagnostic) ->
            d.severity = Diagnostics.Error && (d.code = "E426" || d.code = "E427"))
            (Diagnostics.in_render_order ctx.Expander.diags)
        in
        match derived_errors with
        | [] -> Ok ()
        | errs ->
          let rendered =
            String.concat "\n"
              (List.map (fun (d : Diagnostics.diagnostic) ->
                Printf.sprintf "error[%s]: %s" d.code d.message) errs)
          in
          Error rendered
    in
    Latex.run ~validate_decls rest

  (* ── camdlc --camdl-version ──────────────────────────────────────── *)
  | ["--camdl-version"] | "--camdl-version" :: _ ->
    print_endline Version.git_hash;
    exit 0

  (* ── camdlc check FILE ────────────────────────────────────────────── *)
  | "check" :: rest ->
    (* `check` accepts the compile flag that changes what is checked,
       `--no-dim-check`, so a model that checks clean with a set of flags
       compiles clean with the same flags. *)
    let usage = "usage: camdlc check FILE.camdl [--no-dim-check]" in
    let path = ref None in
    let rec parse = function
      | [] -> ()
      | "--no-dim-check" :: tl -> Compiler.no_dim_check := true; parse tl
      | ("--help" | "-h") :: _ -> print_endline usage; exit 0
      | s :: _ when String.length s > 0 && s.[0] = '-' ->
        Printf.eprintf "error: unknown flag '%s' for `camdlc check`\n%s\n" s usage;
        exit 1
      | s :: tl -> path := Some s; parse tl
    in
    parse rest;
    (match !path with
     | None -> print_endline usage; exit 1
     | Some p -> Inspect.run_check p)

  (* ── camdlc inspect FILE [options] ───────────────────────────────── *)
  | "inspect" :: rest ->
    let files     = ref [] in
    let summary   = ref false in
    let cost_report = ref false in
    let comps     = ref false in
    let transitions_pat = ref None in
    let do_transitions  = ref false in
    let tr_rate   = ref None in
    let tr_count  = ref false in
    let let_name  = ref None in
    let ascii     = ref false in
    let no_color  = ref false in
    let dims      = ref false in
    let do_tables = ref false in
    let tables_pat = ref None in
    let do_forcings = ref false in
    let forcings_pat = ref None in
    let do_noise = ref false in
    let noise_pat = ref None in
    let do_reparam = ref false in
    let reparam_name = ref None in
    let do_parameters = ref false in
    let format    = ref Inspect.Text in
    let set_format = function
      | "text" -> format := Inspect.Text
      | "json" -> format := Inspect.Json
      | other  ->
        Printf.eprintf "error: unknown --format '%s' (want text|json)\n" other;
        exit 1
    in
    let rec parse = function
      | [] -> ()
      | "--summary"      :: tl -> summary := true;         parse tl
      | "--cost-report"  :: tl -> cost_report := true;     parse tl
      | "--dims"         :: tl -> dims    := true;         parse tl
      | "--compartments" :: tl -> comps   := true;         parse tl
      | "--parameters"   :: tl -> do_parameters := true;   parse tl
      | "--transitions"  :: tl ->
        do_transitions := true;
        (match tl with
         | s :: tl2 when not (String.length s > 0 && s.[0] = '-') ->
           transitions_pat := Some s; parse tl2
         | _ -> parse tl)
      | "--transition" :: name :: tl ->
        tr_rate := Some name; parse tl
      | "--count" :: tl ->
        tr_count := true; parse tl
      | "--let" :: name :: tl ->
        let_name := Some name; parse tl
      | "--tables" :: tl ->
        do_tables := true;
        (match tl with
         | s :: tl2 when not (String.length s > 0 && s.[0] = '-') ->
           tables_pat := Some s; parse tl2
         | _ -> parse tl)
      | "--forcings" :: tl ->
        do_forcings := true;
        (match tl with
         | s :: tl2 when not (String.length s > 0 && s.[0] = '-') ->
           forcings_pat := Some s; parse tl2
         | _ -> parse tl)
      | "--noise" :: tl ->
        do_noise := true;
        (match tl with
         | s :: tl2 when not (String.length s > 0 && s.[0] = '-') ->
           noise_pat := Some s; parse tl2
         | _ -> parse tl)
      | "--reparameterization" :: tl ->
        do_reparam := true;
        (match tl with
         | s :: tl2 when not (String.length s > 0 && s.[0] = '-') ->
           reparam_name := Some s; parse tl2
         | _ -> parse tl)
      | ("--help" | "-h") :: _ -> print_string inspect_usage_text; exit 0
      | "--format" :: fmt :: tl -> set_format fmt; parse tl
      | "--format" :: [] ->
        Printf.eprintf "error: --format requires an argument (text|json)\n";
        exit 1
      | s :: tl when String.length s >= 9 && String.sub s 0 9 = "--format=" ->
        set_format (String.sub s 9 (String.length s - 9)); parse tl
      | "--ascii"    :: tl -> ascii     := true; parse tl
      | "--no-color" :: tl -> no_color  := true; parse tl
      | s :: tl when not (String.length s > 0 && s.[0] = '-') ->
        files := s :: !files; parse tl
      | s :: _ ->
        (* An unknown flag is usually a typo (--sumary for --summary).
           Continuing would print the default report as if the flag had been
           honoured, so the run stops and names the flag. *)
        Printf.eprintf "error: unknown flag '%s'\n" s;
        Printf.eprintf "  run `camdlc inspect --help` for supported flags\n";
        exit 1
    in
    parse rest;
    let path = match List.rev !files with
      | [] -> print_string inspect_usage_text; exit 1
      | p :: _ -> p
    in
    let cmd =
      if !cost_report       then Inspect.CostReport
      else if !dims         then Inspect.Dims
      else if !do_tables    then Inspect.Tables !tables_pat
      else if !do_forcings  then Inspect.Forcings !forcings_pat
      else if !do_noise     then Inspect.Noise !noise_pat
      else if !do_reparam   then Inspect.Reparameterization !reparam_name
      else if !comps             then Inspect.Compartments
      else if !do_parameters then Inspect.Parameters
      (* `--count` reshapes `--transitions` / `--transition` into counts,
         narrowed to the pattern or name either gives. *)
      else if !tr_count then
        Inspect.TransitionCount
          (match !transitions_pat with Some p -> Some p | None -> !tr_rate)
      else if !do_transitions then Inspect.Transitions !transitions_pat
      else (match !tr_rate with
        | Some name -> Inspect.TransitionRate name
        | None ->
      match !let_name with
        | Some name -> Inspect.LetBinding name
        | None -> Inspect.Summary)
    in
    (match cmd, !format with
     | Inspect.Parameters, Inspect.Json | _, Inspect.Text -> ()
     | _, Inspect.Json ->
       Printf.eprintf "error: --format json is supported only with --parameters\n";
       exit 1);
    let opts : Inspect.inspect_opts = {
      cmd;
      format   = !format;
      ascii    = !ascii;
      no_color = !no_color;
    } in
    Inspect.run_inspect path opts

  (* ── camdlc FILE.camdl [--set ...] [-o FILE] (default: compile) ──── *)
  | _ ->
    let usage  = "camdlc FILE.camdl [--set NAME=VALUE ...] [-o FILE]" in
    let files  = ref [] in
    let set_kvs = ref [] in
    let output_path = ref "" in       (* "" → write to stdout *)
    let set_output p = output_path := p in
    let pretty_output = ref false in  (* false → canonical compact IR JSON *)
    let emit_deps_path = ref "" in    (* "" → don't emit a read-closure depfile *)
    let spec = [
      ("--set", Arg.String (fun s ->
        match String.split_on_char '=' s with
        | [k; v] ->
          (match float_of_string_opt v with
           | Some x -> set_kvs := (k, x) :: !set_kvs
           | None ->
             Printf.eprintf "bad --set %s: '%s' is not a number (want NAME=VALUE)\n" s v;
             exit 1)
        | _ -> Printf.eprintf "bad --set %s (want NAME=VALUE)\n" s; exit 1
       ), "NAME=VALUE  override a parameter value");
      ("--json-errors", Arg.Unit (fun () ->
        Diagnostics.json_errors_mode := true
       ), " emit diagnostics as JSON array to stderr instead of ANSI text");
      ("--define", Arg.String (fun d -> Compiler.defines := !Compiler.defines @ [d]),
       "'NAME = EXPR'  add a definition, lowered in the model's scope, to the \
        model's lets for `camdl eval` (repeatable); nothing else changes");
      ("--no-dim-check", Arg.Unit (fun () ->
        Compiler.no_dim_check := true
       ), " disable dimensional analysis checking");
      ("--no-state-grad", Arg.Unit (fun () ->
        Compiler.no_state_grad := true
       ), " skip the state-Jacobian (rate_state_grad/projection_state_grad); \
           shrinks the IR for forward simulation and gradient-free fits \
           (IF2/PMMH/PF/MH). A model compiled this way cannot be fit with \
           `nl-lbfgs` on the ODE backend");
      ("-o", Arg.String set_output,
       "FILE  write IR JSON to FILE instead of stdout");
      ("--output", Arg.String set_output,
       "FILE  write IR JSON to FILE instead of stdout (long form of -o)");
      ("--pretty", Arg.Set pretty_output,
       " emit indented (human-readable) IR JSON instead of the default compact form");
      ("--emit-deps", Arg.String (fun p -> emit_deps_path := p),
       "FILE  also write the compile's external-data read-closure to FILE (JSON)");
    ] in
    Arg.parse_argv (Array.of_list ("camdlc" :: args))
      spec (fun f -> files := f :: !files) usage;
    (match List.rev !files with
     | [] -> print_endline usage; exit 1
     | path :: _ ->
       let name = Filename.basename path |> Filename.remove_extension in
       let src =
         let ic = open_in path in
         let n  = in_channel_length ic in
         let s  = Bytes.create n in
         really_input ic s 0 n;
         close_in ic;
         Bytes.to_string s
       in
       match Compiler.compile_with_declared ~name ~filename:path src with
       | Error e when e = "compilation failed"
                   || (String.length e > 0 && e.[0] = '[') ->
         (* The diagnostics are already on stderr, written by
            [Diagnostics.render], whose return value is the [Error] string:
            "compilation failed" for text, or the JSON array (starting "[")
            under --json-errors. Printing it again would duplicate them. *)
         exit 1
       | Error e -> Printf.eprintf "Error: %s\n" e; exit 1
       | Ok (m, reads, declared) ->
         (* Read-closure depfile (`--emit-deps`): the external data files this
            compile opened. Written before the IR so a downstream `camdl mre`
            sees it even if IR streaming is later interrupted. *)
         if !emit_deps_path <> "" then
           Compiler.write_depfile ~path:!emit_deps_path ~model:path reads;
         let overrides = List.rev !set_kvs in
         (* `--set` names a parameter. A name that is not one is refused, not
            ignored; a model constant (a typed `let`) gets the hint that makes
            it settable. *)
         List.iter (fun (k, _) ->
           if not (List.exists (fun (p : Ir.parameter) -> p.name = k) m.Ir.parameters)
           then begin
             (match List.find_opt (fun (c : Ir.constant) -> c.c_name = k) m.Ir.constants with
              | Some c ->
                Printf.eprintf
                  "error: --set %s: '%s' is a constant of the model (`let %s : %s = %g`), \
                   not a parameter\n  hint: declare it in `parameters {}` to set it \
                   from outside\n"
                  k k k (Ir.param_kind_name c.c_kind) c.c_value
              | None ->
                Printf.eprintf "error: --set %s: unknown parameter '%s'\n" k k);
             exit 1
           end) overrides;
         let m = if overrides = [] then m else
           { m with Ir.parameters =
               List.map (fun (p : Ir.parameter) ->
                 match List.assoc_opt p.name overrides with
                 (* --set pins the parameter to a fixed constant. *)
                 | Some v -> { p with value = Ir.Fixed v }
                 | None   -> p
               ) m.Ir.parameters
           }
         in
         (* [Serde.model_to_channel] writes the IR JSON to the channel as it
            goes, so the whole document, large for a heavily stratified
            model, is never held as one string. The default is the
            canonical compact form; --pretty selects the indented view. *)
         let pretty = !pretty_output in
         (* The declared-model section, completed with what only this command
            line knows: the `--set` overrides just applied. *)
         let declared =
           Declared.to_json
             (Declared_emit.with_compile_inputs ~set_values:overrides declared) in
         (if !output_path = "" then begin
           Passtime.time "serialize" (fun () -> Serde.model_to_channel ~pretty ~declared stdout m);
           print_newline ()
         end else begin
           (* The trailing newline makes the file identical to what stdout
              receives without -o. *)
           let oc = open_out !output_path in
           Passtime.time "serialize" (fun () -> Serde.model_to_channel ~pretty ~declared oc m);
           output_char oc '\n';
           close_out oc
         end);
         (* Per-pass timings, written to stderr only when CAMDL_TIME_PASSES
            is set. *)
         Passtime.dump ())
  with Sys_error msg ->
    (* A bad input/output path (e.g. a misspelled .camdl) raises Sys_error from
       open_in / open_out; surface it as a clean diagnostic instead of an
       uncaught "Fatal error: exception …" trace. *)
    Printf.eprintf "error: %s\n" msg;
    exit 1
