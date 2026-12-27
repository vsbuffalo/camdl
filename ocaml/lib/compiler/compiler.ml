(** The driver of a compile: it runs the stages in order, decides when a
    compile stops, and hands back either the compiled model or the rendered
    diagnostics.

    A compile starts from the source text of a model and goes through three
    phases. The front end, [front_end_collect], parses the file and calls
    {!Expander.expand_detail}. It then adds the lexer's warnings (W100) and the
    errors that parser actions recorded in {!Parser_errors} to the expander's
    diagnostics. A lexing or syntax error is E001 at the position where
    parsing stopped, or E115 when the cause is a duration written without its
    tick ([80 days] for [80 'days]); an exception raised anywhere in parsing
    or expansion is caught and becomes E001 with no location. The result is a
    {!compile_detail}: the expanded model with the context and inputs that
    produced it.

    The analysis, [run_analysis], runs the checks of the expanded model and
    the differentiation of transition rates: {!Validate}, then {!Dimcheck} and
    {!Lint}, then {!Autodiff} on every rate, then the W203 warnings of the
    declared-model section. It stops after validation if validation reported
    anything, and after the dimension check and lint, or after
    differentiation, if any error has been reported by then. The passes over
    the IR return their diagnostics without source locations; this module
    gives each the location of the declaration it names, through the
    expander's [*_loc] lookups, or {!Diagnostics.no_loc} when there is none.
    The finish, [finish_compile], differentiates the rest of the model (the
    overdispersion variances, the observations, the projections, the initial
    state and the arguments of initial-state laws), writes the dimensions the
    dimension checker resolved onto the generated quantities, and applies
    {!Constant_fold} and then {!Licm}.

    {!compile}, {!compile_with_reads} and {!compile_with_declared} run all
    three; [camdlc] calls the last. They render every diagnostic to standard
    error as a side effect, warnings included on success, and return [Error]
    with the string {!Diagnostics.render} returned: ["compilation failed"], or
    the JSON array under [--json-errors]. [camdlc] recognises those two
    shapes to avoid printing the failure twice. {!collect_detail},
    {!collect_diagnostics} and {!compile_outcome} run the front end and the
    analysis without rendering and return the diagnostics as values; [camdlc
    check], [camdlc doctest] and the tests use them. Because both kinds of
    caller go through [run_analysis], a check added there runs in both. None
    of these functions raises on a bad model.

    Five process-wide switches change what a compile does. {!no_dim_check},
    set by [--no-dim-check], skips the dimension checker, so it reports
    nothing and resolves no quantity dimensions. {!no_state_grad}, set by
    [--no-state-grad], leaves out the derivatives of rates and projections
    with respect to compartments. {!constant_fold}, which only tests set,
    turns constant folding off, as does the environment variable
    [CAMDL_NO_CONSTANT_FOLD]; [CAMDL_NO_LICM] turns off loop-invariant code
    motion. {!Diagnostics.json_errors_mode} selects JSON rendering. The two
    environment variables are read at each compile; the references hold for
    the rest of the process. *)

(** One model after the front end: the expanded model together with what
    produced it, which the later stages need to report against the source. *)
type compile_detail = {
  model   : Ir.model;
      (** The expanded model as {!Expander.expand_detail} returned it: names
          resolved, no gradients, not folded. *)
  ctx     : Expander.context;
      (** The expander's working context, holding the declarations, the
          diagnostics collected so far, and the lookups that map an expanded
          name back to its declaration's location. *)
  summary : Expander.model_summary;
      (** Counts of declared and expanded constructs, for [camdlc inspect]. *)
  source  : Source_cache.t;
      (** The text of the model file, for rendering. *)
  decls   : Ast.declaration list;
      (** The declarations as parsed. The declared-model section is built
          from these and never from [ctx], whose transitions and compartments
          the [via] lowering has rewritten. *)
  declared : (Declared.declared_model * Declared_emit.unresolved list) Lazy.t;
      (** The declared-model section, and the names in it that could not be
          classified. Built at most once: [run_analysis] forces it to report
          W203, and {!compile_with_declared} returns the same value. *)
}

(** The result of a compile that does not render: every diagnostic, and a
    value only when none of them is an error. {!compile_outcome} returns one
    whose value is the {!compile_detail} after the analysis, not the finished
    model: its transitions carry no gradients. *)
type 'a outcome = {
  value       : 'a option;
      (** [Some] exactly when no diagnostic has severity [Error]. *)
  diagnostics : Diagnostics.diagnostic list;
      (** Every diagnostic, in the order it was reported. *)
  source      : Source_cache.t;
      (** The text of the compile's files, for rendering the diagnostics. *)
}

(** Read the entire contents of a file into a string. *)
let read_file path = In_channel.with_open_bin path In_channel.input_all

(* ── Front end ─────────────────────────────────────────────────────────── *)

(* Runs [body]; an exception it raises is recorded in [diags] as an E001 with
   no location, and the result is [Error ()]. The parse and the expansion each
   run under it; the located lex and syntax errors are recorded inside [body]
   by [parse_model]. *)
let capture_e001 (diags : Diagnostics.t) (body : unit -> ('a, unit) result)
    : ('a, unit) result =
  try body ()
  with
  | Failure msg ->
    Diagnostics.error diags ~code:"E001" ~loc:Diagnostics.no_loc ~message:msg ();
    Error ()
  | exn ->
    Diagnostics.error diags ~code:"E001" ~loc:Diagnostics.no_loc
      ~message:(Printexc.to_string exn) ();
    Error ()

(* camdl writes durations with a leading tick (`4 'weeks`); the CLI's
   `--to "last_obs + 8 weeks"` writes them as bare words, because a tick is a
   shell-quoting hazard. Each side therefore names the other's form when it
   is refused; the CLI refuses the tick form by name. Here the bare word is a
   parse failure, and the parse fails away from the mistake: inside a
   `{ key = value }` block, `to = 80 days` parses `80` as the value and `days`
   as the next key, so the parser does not complain until the closing brace,
   pointing at a token the author has no reason to suspect.

   Called only after a syntax error: re-lexes the source and finds the first
   duration word directly after a numeric literal. It is returned, with its
   span, only if it starts at or before the position where the parse failed;
   the parser cannot have failed before reaching it, so a match after that
   position belongs to an unrelated error. *)
let bare_duration_word_before (src : string) ~(before : Lexing.position)
    : (string * Lexing.position * Lexing.position) option =
  let lexbuf = Lexing.from_string src in
  let rec scan prev_was_number =
    match Lexer.token lexbuf with
    | exception _ -> None
    | Parser.EOF -> None
    | Parser.IDENT w
      when prev_was_number
        && List.mem w ["day"; "days"; "week"; "weeks";
                       "month"; "months"; "year"; "years"] ->
      let sp = lexbuf.Lexing.lex_start_p and ep = lexbuf.Lexing.lex_curr_p in
      if sp.Lexing.pos_cnum <= before.Lexing.pos_cnum then Some (w, sp, ep)
      else None
    | Parser.INT _ | Parser.FLOAT _ -> scan true
    | _ -> scan false
  in
  scan false

(* Parses the model file into its declarations, recording a lex or syntax
   error in [parse_diags]: E115 for a bare duration word found by
   [bare_duration_word_before], E001 otherwise, located where parsing stopped. *)
let parse_model (parse_diags : Diagnostics.t) ~(filename : string) (src : string)
    : (Ast.declaration list, unit) result =
  let lexbuf = Lexing.from_string src in
  Lexing.set_filename lexbuf filename;
  (* [paren_starts] is keyed by source offset, so an entry left by an earlier
     parse in this process could mark an expression as parenthesized and hide
     E107. *)
  Hashtbl.reset Parser_errors.paren_starts;
  try Ok (Parser.file Lexer.token lexbuf)
  with
  | Lexer.LexError msg ->
    let pos = lexbuf.Lexing.lex_curr_p in
    Diagnostics.error parse_diags ~code:"E001"
      ~loc:(Diagnostics.loc_of_positions ~file:filename pos pos)
      ~message:(Printf.sprintf "lex error: %s" msg) ();
    Error ()
  | Parser.Error ->
    let sp = lexbuf.Lexing.lex_start_p in
    let pos = lexbuf.Lexing.lex_curr_p in
    let tok = Lexing.lexeme lexbuf in
    (* Check whether `sp` lies inside an open `reparameterizations { ... }`
       block so an ordinary syntax error inside a map block (e.g. a missing `}`
       after `coordinates {`) reports E001 instead of the E130 migration
       message. *)
    let inside_reparam_block (s : string) ~(before : int) : bool =
      let lb = Lexing.from_string s in
      let rec loop depth reparam_depth expect_brace =
        match Lexer.token lb with
        | Parser.EOF -> reparam_depth <> None
        | tok ->
          if lb.Lexing.lex_start_p.Lexing.pos_cnum >= before then
            reparam_depth <> None
          else
            match tok with
            | Parser.REPARAMETERIZATIONS when depth = 0 ->
              loop depth reparam_depth true
            | Parser.LBRACE ->
              let rd =
                if expect_brace && reparam_depth = None then Some depth
                else reparam_depth
              in
              loop (depth + 1) rd false
            | Parser.RBRACE ->
              let depth' = depth - 1 in
              let rd = match reparam_depth with
                | Some d when depth' <= d -> None
                | x -> x
              in
              loop depth' rd false
            | _ -> loop depth reparam_depth false
      in
      try loop 0 None false with Lexer.LexError _ -> false
    in
    let new_reparam_kw =
      List.mem tok ["reparameterizations"; "replaces"; "coordinates"; "to_model"; "from_model"]
      && not (inside_reparam_block src ~before:sp.Lexing.pos_cnum)
    in
    (match bare_duration_word_before src ~before:pos with
     | Some (w, bsp, bep) ->
       let plural =
         if w.[String.length w - 1] = 's' then w else w ^ "s" in
       Diagnostics.error parse_diags ~code:"E115"
         ~loc:(Diagnostics.loc_of_positions ~file:filename bsp bep)
         ~message:(Printf.sprintf
           "`%s` is not a unit here: camdl writes durations with a \
            leading tick" w)
         ~hint:(Printf.sprintf
           "write `'%s` — e.g. `to = 80 '%s`, `last_obs + 4 '%s`. \
            (The CLI's `--to \"last_obs + 8 weeks\"` takes bare words \
            instead, because a tick is a shell-quoting hazard.)"
           plural plural plural)
         ()
     | None when new_reparam_kw ->
       Diagnostics.error parse_diags ~code:"E130"
         ~loc:(Diagnostics.loc_of_positions ~file:filename sp pos)
         ~message:(Printf.sprintf
           "`%s` is now a reserved keyword (for `reparameterizations { ... }`) \
            and cannot be used as an identifier" tok)
         ~hint:(Printf.sprintf
           "rename `%s` to another identifier (for example `%s_val`) — \
            see `camdl docs language-changes`" tok tok)
         ()
     | None ->
       Diagnostics.error parse_diags ~code:"E001"
         ~loc:(Diagnostics.loc_of_positions ~file:filename pos pos)
         ~message:"syntax error" ());
    Error ()

let front_end_collect ?(name = "model") ?(filename = "<input>") (src : string)
    : compile_detail option * Diagnostics.t * Source_cache.t =
  let source = Source_cache.of_string ~filename src in
  (* Both are process-wide; clear what an earlier compile in this process
     left. *)
  Lexer.pending_warnings := [];
  Parser_errors.pending_errors := [];
  let parse_diags = Diagnostics.create () in
  (* Move what the lexer and the parser actions recorded into [diags]: the
     W100 lex warnings, and the errors parser actions reported while parsing
     went on (see [Parser_errors]). Every return path drains, so a later
     syntax error or an expansion failure does not hide the errors reported
     before it. *)
  let drain_pending (diags : Diagnostics.t) =
    List.iter (fun (sp, ep, msg) ->
      Diagnostics.warning diags ~code:"W100"
        ~loc:(Diagnostics.loc_of_positions ~file:filename sp ep)
        ~message:msg ()
    ) (List.rev !Lexer.pending_warnings);
    Lexer.pending_warnings := [];
    List.iter (fun (sp, ep, code, msg, hint, fix) ->
      let fixes = match fix with
        | None -> []
        | Some (fsp, fep, replacement) ->
          [ { Diagnostics.fix_loc =
                Diagnostics.loc_of_positions ~file:filename fsp fep;
              replacement } ] in
      Diagnostics.error diags ~code
        ~loc:(Diagnostics.loc_of_positions ~file:filename sp ep)
        ~message:msg ?hint ~fixes ()
    ) (List.rev !Parser_errors.pending_errors);
    Parser_errors.pending_errors := []
  in
  match
    capture_e001 parse_diags (fun () ->
       let t_parse = Sys.time () in
       let decls = parse_model parse_diags ~filename src in
       Passtime.record "parse" (Sys.time () -. t_parse);
       decls)
  with
  | Error () -> drain_pending parse_diags; (None, parse_diags, source)
  | Ok decls ->
    let source_dir =
      if filename = "<input>" then "" else Filename.dirname filename
    in
    (match
       capture_e001 parse_diags (fun () ->
          Ok (Passtime.time "expand"
                (fun () -> Expander.expand_detail ~source_dir ~filename name decls)))
     with
     | Error () -> drain_pending parse_diags; (None, parse_diags, source)
     | Ok (model, ctx, summary) ->
       drain_pending ctx.diags;
       (Some { model; ctx; summary; source; decls;
               declared = lazy (Declared_emit.build_detail ~source ctx decls) },
        ctx.diags, source))

(** The [--define NAME = EXPR] arguments of a compile, in the order given.
    Each adds one entry to the model's [lets] for [camdl eval], lowered in
    the model's scope; nothing else in the model changes. Empty unless
    [camdlc] was given [--define]. *)
let defines : string list ref = ref []

(** The model of [d] with each of [defines] lowered and appended to its
    [lets], or [Error] with the rendered diagnostics of the first define that
    does not parse as one scalar [let] or does not resolve. A define's text
    is parsed as [let <text>], and its diagnostics are rendered against that
    text, so a caret points into the define, not into the model file. *)
let apply_defines (d : compile_detail) : (compile_detail, string) result =
  let rec go entries = function
    | [] -> Ok { d with model = { d.model with Ir.lets = d.model.Ir.lets @ List.rev entries } }
    | arg :: rest ->
      let label = Printf.sprintf "--define '%s'" arg in
      let text = "let " ^ arg in
      let cache = Source_cache.of_string ~filename:label text in
      let diags = Diagnostics.create () in
      let fail_with ds =
        List.iter (fun (x : Diagnostics.diagnostic) ->
            Diagnostics.emit diags
              { x with Diagnostics.loc = { x.Diagnostics.loc with Diagnostics.file = label } })
          ds;
        Error (Diagnostics.render diags cache)
      in
      let not_one_let () =
        fail_with [ Diagnostics.mk_error ~code:"E127"
                      ~loc:{ Diagnostics.file = label; line = 1; col = 1;
                             end_line = 1; end_col = String.length text + 1 }
                      ~message:"a `--define` is one scalar definition, `NAME = EXPR`"
                      ~hint:"write the expression after the name and `=`, such as \
                             `--define 'sf = 1 - summer_red * summer_hol(t)'`; an \
                             indexed or shaped definition, or anything after the \
                             expression, is not accepted" () ]
      in
      Lexer.pending_warnings := [];
      Parser_errors.pending_errors := [];
      (match parse_model diags ~filename:label text with
       | Error () -> Error (Diagnostics.render diags cache)
       | Ok _ when !Parser_errors.pending_errors <> [] ->
         Parser_errors.pending_errors := [];
         not_one_let ()
       | Ok [ Ast.DLet lb ] when lb.Ast.lindices = [] && lb.Ast.lshape = None ->
         (match Expander.lower_define d.ctx lb with
          | Ok entry -> go (entry :: entries) rest
          | Error ds -> fail_with ds)
       | Ok _ -> not_one_let ())
  in
  go [] !defines

(** Runs the front end for a compile that renders. If it reported any error
    (a lex, syntax or expansion failure, or an error a parser action or the
    expander recorded), renders the diagnostics and returns [Error] with the
    string {!Diagnostics.render} returned, which [camdlc] and
    [camdlc inspect] recognise so as not to print the failure again. Otherwise
    lowers the [--define] arguments ({!apply_defines}) and returns [Ok]
    without rendering: warnings are rendered once, at the end of
    [finish_compile], so an expansion warning is not printed twice. *)
let compile_detail_result ?(name = "model") ?(filename = "<input>") (src : string)
    : (compile_detail, string) result =
  let (detail, diags, source) = front_end_collect ~name ~filename src in
  match detail with
  | None ->
    Error (Diagnostics.render diags source)
  | Some d ->
    if Diagnostics.has_errors d.ctx.diags then
      Error (Diagnostics.render d.ctx.diags d.source)
    else
      apply_defines d

(** Skip the dimension checker. Off unless [--no-dim-check] is given, to
    [camdlc] or [camdlc check]. With it set, the checker reports nothing and
    no generated quantity gets a resolved dimension. *)
let no_dim_check = ref false

(** Leave out the state Jacobian: the derivatives of each transition rate
    ([rate_state_grad]) and of each nonlinear observation projection
    ([projection_state_grad]) with respect to every compartment. Off unless
    [--no-state-grad] is given; the Rust runtime passes that flag on every
    compile except one for an [nl-lbfgs] fit on the ODE backend, the only
    consumer of these maps. On a model with mean-field coupling across many
    strata the maps hold one entry per stratum per coupled transition and
    make up most of the IR, so leaving them out is what keeps such a model
    compilable. The derivatives with respect to parameters ([rate_grad],
    [ic_grad]) are unaffected. {!collect_detail} sets it for its own
    duration, because no diagnostic depends on these maps. *)
let no_state_grad = ref false

(** Run {!Constant_fold}. On by default; tests that inspect the unfolded IR
    set it to [false] for their duration. [CAMDL_NO_CONSTANT_FOLD], set to
    anything, also turns the pass off. *)
let constant_fold = ref true

(** Translate a [Validate.error] into an E5xx diagnostic. The E2xx range
    covers the expander's duplicates and unknowns; [Validate.validate] runs on
    the expanded model and catches what the expander missed, or an IR that
    did not come from it, so its codes have a range of their own. Most of
    them are a compiler invariant on a model compiled from source. *)
let diagnose_validate_error ctx (err : Validate.error) : Diagnostics.diagnostic =
  let open Validate in
  (* An error about a declared symbol points at that symbol's declaration,
     found by matching the expanded name against the declared base name
     ([Expander.is_expansion_of]). An error that carries a site, such as a
     reference to a symbol that does not exist, points at the declaration of
     the construct the reference is in ([site_loc]). *)
  let comp_loc = Expander.compartment_loc ctx in
  let tr_loc   = Expander.transition_loc  ctx in
  let par_loc  = Expander.param_loc       ctx in
  let obs_loc  = Expander.obs_loc         ctx in
  let interv_loc = Expander.interv_loc ctx in
  let site_loc = function
    | Validate.InTransition   n -> tr_loc n
    | Validate.InOde          c -> comp_loc c
    | Validate.InObservation  n -> obs_loc n
    | Validate.InIntervention n -> interv_loc n
    | Validate.InBinding      b -> Expander.let_loc ctx b
    | Validate.InInit         c -> comp_loc c
    | Validate.InQuantity     q -> Expander.quantity_loc ctx q
    | Validate.InNoiseDriver  n -> Expander.noise_loc ctx n
    | Validate.InDerivedCompartment n -> Expander.derived_loc ctx n
  in
  let (code, message, hint, loc) = match err with
    | DuplicateCompartment s ->
      "E500",
      Printf.sprintf "duplicate compartment after expansion: '%s'" s,
      Some "stratification produced two compartments with the same name",
      comp_loc s
    | DuplicateTransition s ->
      "E501",
      Printf.sprintf "duplicate transition after expansion: '%s'" s,
      Some "stratification produced two transitions with the same name",
      tr_loc s
    | DuplicateParameter s ->
      "E502",
      Printf.sprintf "duplicate parameter: '%s'" s,
      Some "two `parameters` entries (or a stratified family) share this name; \
            rename or remove one",
      par_loc s
    | DuplicateNoiseDriver s ->
      "E524",
      Printf.sprintf "duplicate noise driver after expansion: '%s'" s,
      Some "two `noise` entries (or an indexed family) share this name; \
            rename or remove one",
      Expander.noise_loc ctx s
    | UnknownCompartment (s, site) ->
      "E503",
      Printf.sprintf "unknown compartment referenced: '%s'" s,
      Some "check stratification / spelling against the compartments block",
      site_loc site
    | UnknownParameter (s, site) ->
      "E504",
      Printf.sprintf "unknown parameter referenced: '%s'" s,
      Some "check the parameters block for a matching declaration",
      site_loc site
    | UnknownConstant (s, site) ->
      "E518",
      Printf.sprintf "unknown constant referenced: '%s'" s,
      Some "a constant reference names no entry of the model's `constants`; \
            this is a compiler invariant, so report it",
      site_loc site
    | UnknownTable (s, site) ->
      "E505",
      Printf.sprintf "unknown table referenced: '%s'" s,
      Some "check the `tables` block for a matching declaration",
      site_loc site
    | UnknownTimeFunction (s, site) ->
      "E506",
      Printf.sprintf "unknown time_function referenced: '%s'" s,
      Some "check the `time_functions` block for a matching declaration",
      site_loc site
    | UnknownNoiseDriver (s, site) ->
      "E525",
      Printf.sprintf "unknown noise driver referenced: '%s'" s,
      Some "check the `noise` block for a matching declaration",
      site_loc site
    | ForcingBasisOutsideGradient (s, site) ->
      (* No DSL spelling reaches this: autodiff writes the node only into
         gradient maps. A hit is a compiler bug or hand-written IR. *)
      "E519",
      Printf.sprintf "a basis function of forcing '%s' appears outside a gradient" s,
      Some "forcing_basis is a derivative node; only the compiler's gradient entries may hold it",
      site_loc site
    | DuplicateFlowInUnion (s, site) ->
      (* The expander's lowering-site check (E342) catches this on the
         .camdl path with a located span and a binder-aware hint; E514 is the
         backstop for an IR that never passed through it — hand-written,
         generated, or drifted. *)
      "E514",
      Printf.sprintf
        "flow '%s' appears twice in one observation's flow union, so every \
         event on it would be counted twice" s,
      Some "a union of flows must be disjoint. From a .camdl this is E342 with \
            a source span; a bare E514 means the IR was hand-written or has \
            drifted",
      site_loc site
    | NonFiniteConstant (node, v, site) ->
      let where = match site with
        | Validate.InTransition   n -> Printf.sprintf "transition '%s'" n
        | Validate.InOde          c -> Printf.sprintf "the ODE equation of '%s'" c
        | Validate.InObservation  n -> Printf.sprintf "observation '%s'" n
        | Validate.InIntervention n -> Printf.sprintf "intervention '%s'" n
        | Validate.InBinding      b -> Printf.sprintf "let '%s'" b
        | Validate.InInit         c -> Printf.sprintf "the initial value of '%s'" c
        | Validate.InQuantity     q -> Printf.sprintf "quantity '%s'" q
        | Validate.InNoiseDriver  n -> Printf.sprintf "noise driver '%s'" n
        | Validate.InDerivedCompartment n -> Printf.sprintf "derived compartment '%s'" n
      in
      let value =
        if Float.is_nan v then "NaN"
        else if v > 0.0 then "infinity" else "-infinity"
      in
      "E520",
      Printf.sprintf
        "in %s, the constant expression `%s` evaluates to %s, which is not a number \
         a model can use" where (Pp_expr.to_string node) value,
      Some "this expression is made only of numbers, so its value is fixed when the \
            model compiles, and it is the same mistake whether or not the branch \
            holding it ever runs. A negative number to a fractional power, the log \
            of zero, a division by zero and a result too large for a float each \
            produce one. \
            Correct the arithmetic, or write the finite value you mean",
      site_loc site
    | UnknownTransition (s, site) ->
      "E507",
      Printf.sprintf "unknown transition referenced in observation: '%s'" s,
      Some "check the transition name against the `transitions` block; \
            stratified transitions expand to `<base>_<stratum>`",
      site_loc site
    | RealCompartmentInStoichiometry (tr, c) ->
      "E508",
      Printf.sprintf "real-valued compartment '%s' cannot appear in \
                      stoichiometry of transition '%s'" c tr,
      Some "real compartments have continuous dynamics (ODE); mixing them \
            into transition stoichiometry is ill-defined",
      tr_loc tr
    | MissingOdeEquation s ->
      "E509",
      Printf.sprintf "real-valued compartment '%s' has no ODE equation" s,
      Some "add an `ode { ... }` block with dX/dt for this compartment",
      comp_loc s
    | OdeForNonRealComp s ->
      "E510",
      Printf.sprintf "ODE equation for '%s', which is not a real-valued \
                      compartment" s,
      Some "only compartments declared `: real` can have ODE equations",
      comp_loc s
    | ZeroDelta (tr, c) ->
      "E511",
      Printf.sprintf "transition '%s' has zero delta for compartment '%s'" tr c,
      Some "a zero-delta stoichiometry entry has no effect; remove it",
      tr_loc tr
    | ParamInBinding (b, p) ->
      "E512",
      Printf.sprintf "hoisted binding '%s' references parameter '%s'" b p,
      Some "shared bindings must be param-free: the gradient pass \
            differentiates a binding reference to 0, so a parameter inside \
            one would be silently frozen during inference (zero gradient). \
            This is a compiler invariant — please file a bug.",
      (* Hoisted bindings are made after expansion and have no source span. *)
      Diagnostics.no_loc
    | InitUnknownCompartment s ->
      "E513",
      Printf.sprintf "initial condition '%s' names a compartment that does \
                      not exist in the expanded model" s,
      Some "init keys must be real (expanded) compartment cells; the \
            frontend reports this with a located E277 — a bare E513 here \
            means the IR was hand-written or has drifted",
      (* The IR carries no per-init-entry source span. *)
      Diagnostics.no_loc
    | InitLawKindMismatch (comp, family, seeds) ->
      (* The frontend reports this with a located E344; a bare E516 here means
         the IR was hand-written or has drifted. *)
      "E516",
      Printf.sprintf
        "initial condition '%s' is drawn from `%s`, which seeds %s; '%s' is not one"
        comp family seeds comp,
      Some "a count law (poisson, binomial, neg_binomial) seeds an integer \
            compartment and a continuous law (normal) seeds a real one",
      Diagnostics.no_loc
    | MalformedGroupedTransfer (iv, what) ->
      "E521",
      Printf.sprintf "the grouped transfer of intervention '%s' %s" iv what,
      Some "a grouped transfer moves individuals out of the stages of one cell \
            of a staged compartment: at least two (source, destination) pairs, \
            each source cell once, all cells integer or all real. The compiler \
            writes it from a `transfer(...)` whose source is a staged \
            compartment — a bare E521 here means the IR was hand-written or \
            has drifted",
      Diagnostics.no_loc
    | MalformedTable (tbl, what) ->
      "E522",
      Printf.sprintf "table '%s' %s" tbl what,
      Some "the compiler enforces table shape, axis-label, offset, scale and \
            default invariants — a bare E522 here means the IR was hand-written \
            or has drifted",
      Diagnostics.no_loc
    | MalformedSchedule (iv, what) ->
      "E523",
      Printf.sprintf "schedule of intervention '%s' %s" iv what,
      Some "an unbound schedule list entry must target an `instant[]` table \
            with a valid cell index — a bare E523 here means the IR was \
            hand-written or has drifted",
      Diagnostics.no_loc
    | MalformedNoiseProcess (proc, what) ->
      "E526",
      Printf.sprintf "noise process '%s' %s" proc what,
      Some "a `joint_gamma` noise process must have valid output_axes/outputs, \
            unique component names, strictly increasing valid consumers, \
            matching nominal allocation table axes, and constant/parameter-only \
            expressions — a bare E526 here means the IR was hand-written or \
            has drifted",
      Expander.noise_loc ctx proc
    | MalformedReparameterization (rp, what) ->
      "E537",
      Printf.sprintf "reparameterization '%s' %s" rp what,
      Some "a reparameterization must have matching target/coordinate arity, \
            unique valid targets and coordinates, in-range local variable indices, \
            and consistent Jacobian and second-derivative shapes",
      Expander.reparam_loc ctx rp
    | MalformedFlowBindings (what, site) ->
      let where = match site with
        | Validate.InTransition   n -> Printf.sprintf "transition '%s'" n
        | Validate.InOde          c -> Printf.sprintf "the ODE equation of '%s'" c
        | Validate.InObservation  n -> Printf.sprintf "observation '%s'" n
        | Validate.InIntervention n -> Printf.sprintf "intervention '%s'" n
        | Validate.InBinding      b -> Printf.sprintf "let '%s'" b
        | Validate.InInit         c -> Printf.sprintf "the initial value of '%s'" c
        | Validate.InQuantity     q -> Printf.sprintf "quantity '%s'" q
        | Validate.InNoiseDriver  n -> Printf.sprintf "noise driver '%s'" n
        | Validate.InDerivedCompartment n -> Printf.sprintf "derived compartment '%s'" n
      in
      "E538",
      Printf.sprintf "malformed observation flow bindings in %s: %s" where what,
      Some "stream-local flow bindings must be non-empty with unique names and \
            disjoint transitions, and `obs_flow_ref` may only appear inside its \
            enclosing observation stream",
      site_loc site
    | InitLawOnBalanceTarget comp ->
      "E517",
      Printf.sprintf
        "initial condition '%s' is drawn from a law, but '%s' is the `balance { }` \
         target: the balance expression overwrites it after every substep, so the \
         draw is discarded" comp comp,
      Some "draw one of the other compartments and let `balance` absorb it. The \
            frontend reports this with a located E345 — a bare E517 here means the \
            IR was hand-written or has drifted",
      Diagnostics.no_loc
    | InitDependencyCycle cyc ->
      (* An init entry may read another compartment's initial value, so
         the entries are evaluated in dependency order, and a cycle has none.
         The message names the whole cycle, because the entry the author is
         looking at is often not the one to change. *)
      "E515",
      Printf.sprintf
        "initial conditions reference each other in a cycle: %s"
        (String.concat " -> " (cyc @ [List.hd cyc])),
      Some "an initial condition may read another compartment's initial value, \
            but the references must form a chain, not a loop. Break the cycle \
            by writing one of these entries in terms of parameters only",
      (* The IR carries no per-init-entry source span. *)
      Diagnostics.no_loc
  in
  Diagnostics.mk_error ~code ~loc ~message ?hint ()

(** Run the structural validation of the expanded model.

    It runs before the dimension checker, and the compile stops on its
    errors. The dimension checker does not check that a name exists: an
    unknown parameter is an unconstrained dimension variable to it
    ([Dimcheck], the [Param] case), so on a structurally broken model it
    would judge dimensions with the defect in place. Stopping here reports
    "unknown parameter 'foo'" alone. *)
let run_validate (d : compile_detail) : Diagnostics.diagnostic list =
  match Validate.validate d.model with
  | Ok () -> []
  | Error errs -> List.map (diagnose_validate_error d.ctx) errs

(** Runs the dimension checker, returning its diagnostics with source
    locations and the dimension it resolved for each generated quantity cell,
    as exponents of population and time. [finish_compile] writes these onto
    the model's quantities ([q_dimension]), where the runtime's contrast
    evaluation reads them. Returns nothing under {!no_dim_check}. *)
let run_dimcheck_full (d : compile_detail)
    : Diagnostics.diagnostic list
      * ((string * (string * string) list) * (int * int)) list =
  if !no_dim_check then ([], [])
  else
    (* The checker works on the IR, which has no source spans; it tags each
       diagnostic with the construct it concerns, mapped here to that
       construct's declaration. *)
    let loc_of_subject = function
      | Some (Dimcheck.STransition n)  -> Expander.transition_loc  d.ctx n
      | Some (Dimcheck.SOde c)         -> Expander.compartment_loc d.ctx c
      | Some (Dimcheck.SObservation n) -> Expander.obs_loc         d.ctx n
      | Some (Dimcheck.SContrast n)    -> Expander.contrast_loc    d.ctx n
      | Some (Dimcheck.SInit c)        -> Expander.compartment_loc d.ctx c
      | Some (Dimcheck.SParameter p)   -> Expander.param_loc       d.ctx p
      | Some (Dimcheck.SQuantity q)    -> Expander.quantity_loc    d.ctx q
      | Some (Dimcheck.SIntervention i) -> Expander.interv_loc     d.ctx i
      | Some (Dimcheck.SLet l)         -> Expander.let_loc         d.ctx l
      | Some (Dimcheck.SForcing f)     -> Expander.forcing_loc     d.ctx f
      | Some (Dimcheck.STable t)       -> Expander.table_loc       d.ctx t
      | Some (Dimcheck.SBalance _)     -> Expander.balance_loc     d.ctx
      | Some (Dimcheck.SDerivedCompartment c) -> Expander.derived_loc d.ctx c
      | Some (Dimcheck.SNoiseDriver n) -> Expander.noise_loc       d.ctx n
      | Some (Dimcheck.SReparam r)     -> Expander.reparam_loc     d.ctx r
      | Some (Dimcheck.SBinding _) | None -> Diagnostics.no_loc
    in
    let reparam_sites =
      if d.ctx.reparam_dim_sites = [] then None else Some d.ctx.reparam_dim_sites
    in
    let result =
      Dimcheck.check_model ~prior_args:(Expander.prior_sources d.ctx)
        ~constant_dims:(Expander.constant_dims d.ctx)
        ~table_dims:(Expander.table_unit_dims d.ctx)
        ~typed_lets:(Expander.typed_let_uses d.ctx)
        ~defines:(Expander.define_dims d.ctx)
        ?reparam_sites
        ~transition_sources:(Expander.lowered_sources d.ctx) d.model in
    let diags =
      List.map (fun (dc : Dimcheck.diagnostic) ->
        let loc = loc_of_subject dc.subject in
        match dc.severity with
        | Dimcheck.Error ->
          Diagnostics.mk_error
            ~code:dc.code ~loc
            ~message:dc.message ?detail:dc.detail ?hint:dc.hint ()
        | Dimcheck.Info ->
          Diagnostics.mk_info
            ~code:dc.code ~loc
            ~message:dc.message ?detail:dc.detail ?hint:dc.hint ()
      ) result.diagnostics
    in
    let qdims =
      List.map (fun ((name, stratum), dv) -> ((name, stratum), (dv.(0), dv.(1))))
        result.quantity_dims
    in
    (diags, qdims)

(* Writes each resolved quantity dimension onto its IR quantity, matched by
   (name, stratum). A quantity without a resolved dimension keeps [None],
   which the serialized IR omits. *)
let annotate_quantity_dims
    (qdims : ((string * (string * string) list) * (int * int)) list)
    (m : Ir.model) : Ir.model =
  if qdims = [] then m
  else
    let quantities =
      List.map (fun (q : Ir.quantity) ->
        match List.assoc_opt (q.Ir.q_name, q.Ir.q_stratum) qdims with
        | Some dim -> { q with Ir.q_dimension = Some dim }
        | None -> q)
        m.Ir.quantities
    in
    { m with Ir.quantities = quantities }

(** Runs the model linter and returns its findings as warnings, located at
    the declaration each names ([Lint.subject]). A lint (an [L4xx] code, such
    as L402 for a dead compartment or L404 for two streams projecting one
    quantity) flags a valid model written in a discouraged way, and never
    stops the compile. *)
let run_lint (d : compile_detail) : Diagnostics.diagnostic list =
  List.map (fun (l : Lint.diagnostic) ->
    let loc = match l.subject with
      | Some (Lint.SCompartment c) -> Expander.compartment_loc d.ctx c
      | Some (Lint.SObservation n) -> Expander.obs_loc         d.ctx n
      | None                       -> Diagnostics.no_loc
    in
    match l.severity with
    | Lint.Warning ->
      Diagnostics.mk_warning
        ~code:l.code ~loc
        ~message:l.message ?detail:l.detail ?hint:l.hint ()
  ) (Lint.check_model d.model).diagnostics

(** Differentiates every transition rate with respect to every parameter,
    and, unless {!no_state_grad} is set, with respect to every compartment,
    returning the transitions with [rate_grad] and [rate_state_grad] filled
    in and the diagnostics the parameter derivatives produced. A construct
    that a parameter cannot drive differentiably ([mod] over a parameter,
    structural forcing data such as interpolation knots, piecewise steps or
    a spline's knots, window or period, or a non-constant table lookup index)
    is an E600, located at the transition's declaration, and leaves that
    transition's [rate_grad] empty; one E600 is reported per distinct
    message. A coefficient whose gradient is not emitted (a periodic step
    value, an inline-table value at a non-constant index) is not an error:
    the parameter is left out of [rate_grad], and the runtime refuses a
    gradient-based fit that depends on it. Neither emits nor renders. *)
let differentiate_transitions (d : compile_detail)
    : Ir.transition list * Diagnostics.diagnostic list =
  let param_names = List.map (fun (p : Ir.parameter) -> p.name) d.model.Ir.parameters in
  (* ∂rate/∂compartment ([rate_state_grad]), from which the ODE forward
     sensitivities build the Jacobian of the dynamics. A hoisted binding's body
     can depend on the state, so the bindings are passed. Unlike [rate_grad]
     it never fails: a rate that is not smooth in the state gets a
     [DEUnsupported] entry, which a gradient-based fit refuses, and the model
     still simulates and fits by methods that need no gradient. *)
  let comp_names = List.map (fun (c : Ir.compartment) -> c.name) d.model.Ir.compartments in
  let bindings = d.model.Ir.bindings in
  let tr_loc name =
    (* The declared transition an expanded one came from: "infection_child"
       comes from "infection". *)
    match List.find_opt (fun (td : Ast.transition_decl) ->
      Expander.is_expansion_of ~base:td.trname name
    ) d.ctx.orig_transitions with
    | Some td -> Expander.diag_loc_of_ast_ctx d.ctx td.trloc
    | None -> Diagnostics.no_loc
  in
  (* A transition the `via` lowering made is reported as the member the
     modeller wrote, once for all its copies. *)
  let lowered = Expander.lowered_sources d.ctx in
  let written_name name = match List.assoc_opt name lowered with
    | Some (src : Dimcheck.transition_source) -> src.member
    | None -> name in
  let diags = ref [] in
  let transitions =
    Passtime.time "autodiff" (fun () ->
      List.map (fun (t : Ir.transition) ->
        let rate_state_grad =
          if !no_state_grad then []
          else Autodiff.differentiate_rate_state t.rate comp_names
                 d.model.Ir.time_functions d.model.Ir.tables bindings
        in
        match Autodiff.differentiate_rate t.rate param_names
                d.model.Ir.time_functions d.model.Ir.tables with
        | Ok rate_grad -> { t with Ir.rate_grad; Ir.rate_state_grad }
        | Error msg ->
          let message = Printf.sprintf "transition '%s': %s" (written_name t.name) msg in
          if not (List.exists (fun (x : Diagnostics.diagnostic) -> x.message = message) !diags)
          then
            diags := Diagnostics.mk_error
                       ~code:"E600"
                       ~loc:(tr_loc t.name)
                       ~message
                       ~hint:"reparameterize as the message describes — a \
                              parameter cannot drive structural forcing data or a \
                              non-constant lookup index; see \
                              `camdl docs language-changes`"
                       () :: !diags;
          { t with Ir.rate_grad = []; Ir.rate_state_grad }
      ) d.model.Ir.transitions)
  in
  (transitions, List.rev !diags)

(** Applies {!Constant_fold}, which replaces lookups into literal tables at
    constant indices by their values and drops the terms of a sum that a
    zero cell zeroes, so a force of infection summed over a sparse coupling
    matrix keeps only its nonzero terms. The Rust test
    [gate_constant_fold_ab] checks that it does not change simulated output.
    Skipped when {!constant_fold} is [false] or [CAMDL_NO_CONSTANT_FOLD] is
    set, which emits the unfolded IR for debugging the pass. *)
let maybe_constant_fold (m : Ir.model) : Ir.model =
  let fold_on = !constant_fold && Sys.getenv_opt "CAMDL_NO_CONSTANT_FOLD" = None in
  if fold_on then Passtime.time "constant_fold" (fun () -> Constant_fold.fold_model m)
  else m

(* Loop-invariant code motion ({!Licm}), skipped when [CAMDL_NO_LICM] is set,
   for debugging and comparison. The rewrite preserves values (the Rust test
   [gate_licm_ab] compares trajectories with and without it). It runs after
   constant folding, so it hoists folded subtrees and the folder never meets
   a [PerEvalRef], and it is the last transform before serialisation, so no
   other pass meets one either. *)
let maybe_licm (m : Ir.model) : Ir.model =
  if Sys.getenv_opt "CAMDL_NO_LICM" <> None
  then m
  else Passtime.time "licm" (fun () -> Licm.licm_model m)

(* ── The analysis of the expanded model ──────────────────────────────── *)

(* W203: a name the declared-model section could not classify. The compile
   succeeds, since the compiled model does not depend on the section; but the
   section then says "unresolved" where it should say what the name is, and
   `camdl diff` cannot follow that declaration's dependencies. Reported here,
   on the no-error path, so `compile` and `check` both show it. *)
let run_declared_names (d : compile_detail) : Diagnostics.diagnostic list =
  let (_section, unresolved) = Lazy.force d.declared in
  List.map (fun (u : Declared_emit.unresolved) ->
    Diagnostics.mk_warning ~code:"W203"
      ~loc:(Expander.diag_loc_of_ast_ctx d.ctx u.u_loc)
      ~message:(Printf.sprintf
        "the declared-model section could not classify the name '%s' in %s"
        u.u_name u.u_site)
      ~detail:(Printf.sprintf
        "The model compiled, and the compiled model is unaffected. The record \
         of the model as written (the `declared` section of the compiled file) \
         tags '%s' as unresolved, so `camdl diff` will report the dependencies \
         of %s as unknown." u.u_name u.u_site)
      ~hint:"this is a gap in camdl's record of the model, not an error in the \
             model; please report it with the model file"
      ()) unresolved

(* Runs the analysis of the expanded model: validation, then the dimension
   check and lint, then the parameter and state derivatives of the rates,
   then W203. Each pass returns its diagnostics and this function adds them
   to [d.ctx.diags]. It stops after validation if validation reported
   anything (see [run_validate]), and after lint or after differentiation if
   any error has been reported by then. On [Some (qdims, transitions)] the
   analysis passed, and [finish_compile] builds the model from the resolved
   quantity dimensions and differentiated transitions; [collect_detail]
   discards them and keeps the diagnostics. Both kinds of compile go through
   this function, so they run the same passes and stop at the same points. *)
let differentiate_reparameterizations (d : compile_detail)
    : Ir.reparameterization list * Diagnostics.diagnostic list =
  let diags = ref [] in
  let rps =
    Passtime.time "autodiff-reparam" (fun () ->
      List.map (fun (rp : Ir.reparameterization) ->
        match Autodiff.differentiate_reparameterization rp with
        | Ok rp' -> rp'
        | Error (out_idx, coord_idx, reason) ->
          let target =
            Option.value ~default:(Printf.sprintf "#%d" out_idx)
              (List.nth_opt rp.rp_targets out_idx) in
          let coord =
            match List.nth_opt rp.rp_coordinates coord_idx with
            | Some c -> c.mc_name
            | None -> Printf.sprintf "#%d" coord_idx in
          diags := Diagnostics.mk_error
            ~code:"E536"
            ~loc:(Expander.reparam_to_model_loc d.ctx rp.rp_name target)
            ~message:(Printf.sprintf
              "reparameterization `%s`: cannot differentiate `to_model` output `%s` \
               with respect to coordinate `%s`: %s"
              rp.rp_name target coord reason)
            ~hint:"rewrite `to_model` using smooth arithmetic (+, -, *, /, ^) and \
                   smooth elementary functions (exp, log, sqrt, sin, cos, tanh)"
            () :: !diags;
          rp) d.model.Ir.reparameterizations)
  in
  (rps, List.rev !diags)

let run_analysis (d : compile_detail)
    : (((string * (string * string) list) * (int * int)) list
       * Ir.transition list
       * Ir.reparameterization list) option =
  let emit_all = List.iter (Diagnostics.emit d.ctx.diags) in
  let vdiags = Passtime.time "validate" (fun () -> run_validate d) in
  emit_all vdiags;
  if vdiags <> [] then None
  else begin
    let (ddiags, qdims) = Passtime.time "dimcheck" (fun () -> run_dimcheck_full d) in
    emit_all ddiags;
    emit_all (Expander.unused_noise_warnings d.ctx d.model.Ir.noise_processes);
    emit_all (Passtime.time "lint" (fun () -> run_lint d));
    if Diagnostics.has_errors d.ctx.diags then None
    else begin
      let (transitions, gdiags) = differentiate_transitions d in
      emit_all gdiags;
      let (reparameterizations, rdiags) = differentiate_reparameterizations d in
      emit_all rdiags;
      if Diagnostics.has_errors d.ctx.diags then None
      else begin
        emit_all (Passtime.time "declared-names" (fun () -> run_declared_names d));
        Some (qdims, transitions, reparameterizations)
      end
    end
  end

(* Runs the analysis and, if it passes, builds the finished model; shared by
   [compile], [compile_with_reads] and [compile_with_declared], which
   therefore produce the same model. On failure renders the diagnostics and
   returns [Error]. On success renders any warnings and infos, differentiates
   the rest of the model, writes the quantity dimensions, and applies
   constant folding and then LICM. *)
let finish_compile (d : compile_detail) : (Ir.model, string) result =
  match run_analysis d with
  | None -> Error (Diagnostics.render d.ctx.diags d.source)
  | Some (qdims, transitions, reparameterizations) ->
    (* The warnings, infos and lints of a compile that succeeds are rendered
       here and nowhere else; on failure they were rendered with the errors
       above. *)
    if Diagnostics.has_any d.ctx.diags then
      ignore (Diagnostics.render d.ctx.diags d.source);
    (* The derivatives of every likelihood argument (with the projection
       inlined) and of every [DrawOverdispersed] variance σ² with respect to
       every parameter, filling the observations' [*_grad] maps and
       [sigma_sq_grad]. Unlike the rate derivatives these never fail: an
       omitted or structural coefficient becomes a [DEUnsupported] entry,
       which the runtime refuses for a gradient-based fit. *)
    let param_names =
      List.map (fun (p : Ir.parameter) -> p.name) d.model.Ir.parameters in
    let tfs = d.model.Ir.time_functions and tbls = d.model.Ir.tables in
    let transitions =
      Passtime.time "autodiff-sigma"
        (fun () -> Autodiff.differentiate_overdispersion transitions param_names tfs tbls) in
    (* Prune declared noise processes with zero referenced outputs
       (W204 was already emitted during run_analysis, after Validate and
       Dimcheck checked all declared processes). Partially used JointGamma
       processes are retained whole so all rows remain validated at runtime. *)
    let active_noise_processes =
      List.filter (fun (np : Ir.noise_process) ->
        List.exists (Expander.is_noise_driver_used d.ctx) (Ir.noise_process_outputs np))
        d.model.Ir.noise_processes in
    let noise_processes =
      Passtime.time "autodiff-noise"
        (fun () -> Autodiff.differentiate_noise_processes active_noise_processes param_names tfs tbls) in
    let observations =
      Passtime.time "autodiff-obs"
        (fun () -> Autodiff.differentiate_observations d.model.Ir.observations param_names tfs tbls) in
    (* ∂projection/∂compartment for a nonlinear ([DerivedExpr]) projection,
       filling [projection_state_grad], which the ODE observation gradient
       reads. A linear projection (a current population or a cumulative flow)
       selects state directly and gets no entry. As for [rate_state_grad],
       the compartments and bindings are passed. *)
    let observations =
      let comp_names = List.map (fun (c : Ir.compartment) -> c.name) d.model.Ir.compartments in
      let bindings = d.model.Ir.bindings in
      Passtime.time "autodiff-projection" (fun () ->
        List.map
          (fun (om : Ir.observation_model) ->
            { om with Ir.projection_state_grad =
                if !no_state_grad then []
                else Autodiff.differentiate_projection om.projection comp_names tfs tbls bindings })
          observations)
    in
    (* ∂(initial state)/∂θ for each initial condition, filling [ic_grad], the
       seed S(t_start) of the ODE forward sensitivities. A compartment whose
       initial value does not depend on a parameter gets no entry.

       [Init_order.closed] first substitutes each compartment reference by that
       compartment's own initial expression: the runtime evaluates the
       entries in dependency order, so `init { A = A0   B = A0 - A }` starts B
       at 0, and the seed has to differentiate that, not the raw `A0 - A` whose
       [Pop] leaf differentiates to zero (which would report ∂B/∂A0 = 1). *)
    let ic_grad =
      Passtime.time "autodiff-ic" (fun () ->
        List.filter_map
          (fun (comp, expr) ->
            match Autodiff.differentiate_ic expr param_names tfs tbls with
            | [] -> None
            | grad -> Some (comp, grad))
          (Init_order.closed d.model.Ir.initial_conditions
             ~bindings:d.model.Ir.bindings))
    in
    (* Initial-state law autodiff: ∂arg/∂θ for every argument of a drawn initial
       condition, which is what `initial_state_logpdf_grad` chains through. A
       law is a sampler, a density and a gradient; emitting the first two and
       leaving the third empty would give NUTS a gradient identically zero on
       that coordinate. Distinct from [ic_grad] above, which differentiates the
       mean for the deterministic ODE forward-sensitivity seed. *)
    let initial_conditions =
      Passtime.time "autodiff-init-law" (fun () ->
        Autodiff.differentiate_initial_conditions
          d.model.Ir.initial_conditions param_names tfs tbls)
    in
    (* ∂amount/∂θ for every add, set, fraction transfer and grouped fraction
       transfer of every intervention and event, filling the action's
       [*_grad]: the source term of the jump in the sensitivities that the
       ODE gradient applies when the action fires. Reactive interventions are
       differentiated like the rest; an absolute or grouped-count transfer
       gets no derivative, and refusing a gradient fit that needs one is left
       to the runtime. A constant amount gets an empty map. *)
    let interventions =
      Passtime.time "autodiff-action" (fun () ->
        List.map
          (fun (iv : Ir.intervention) ->
            { iv with Ir.actions =
                List.map (Autodiff.differentiate_action param_names tfs tbls) iv.actions })
          d.model.Ir.interventions)
    in
    (* Constant folding and LICM leave quantities alone, so the dimensions can
       be written before them. *)
    let m = annotate_quantity_dims qdims
              { d.model with Ir.transitions = transitions;
                             Ir.reparameterizations;
                             Ir.noise_processes;
                             Ir.observations = observations;
                             Ir.interventions;
                             Ir.initial_conditions;
                             Ir.ic_grad } in
    Ok (maybe_licm (maybe_constant_fold m))

(** Compiles a model's source text to the finished IR, rendering every
    diagnostic. [name] becomes the model's name; [filename] is used in
    diagnostics and to resolve data paths relative to the model. *)
let compile ?(name = "model") ?(filename = "<input>") (src : string)
    : (Ir.model, string) result =
  match compile_detail_result ~name ~filename src with
  | Ok d -> finish_compile d
  | Error e -> Error e

(** As {!compile}, and also the distinct data files the compile opened, as
    (as written, resolved) pairs, for [camdlc --emit-deps]. The model is the
    one {!compile} returns. *)
let compile_with_reads ?(name = "model") ?(filename = "<input>") (src : string)
    : (Ir.model * (string * string) list, string) result =
  match compile_detail_result ~name ~filename src with
  | Ok d ->
    (match finish_compile d with
     | Ok m -> Ok (m, Expander.reads d.ctx)
     | Error e -> Error e)
  | Error e -> Error e

(** As {!compile_with_reads}, and also the declared-model section of the IR
    envelope: the model as its author wrote it, built from the same compile,
    so the two describe one model. The model is the one {!compile} returns.
    [camdlc] calls this. *)
let compile_with_declared ?(name = "model") ?(filename = "<input>") (src : string)
    : (Ir.model * (string * string) list * Declared.declared_model, string) result =
  match compile_detail_result ~name ~filename src with
  | Ok d ->
    (match finish_compile d with
     | Ok m -> Ok (m, Expander.reads d.ctx, fst (Lazy.force d.declared))
     | Error e -> Error e)
  | Error e -> Error e

(* Writes the depfile of [camdlc --emit-deps]: a JSON file, separate from the
   IR, listing the distinct data files the compile opened. It is written to
   [path ^ ".tmp"] and renamed onto [path], so a compile killed mid-write
   leaves no partial file at [path]. *)
let write_depfile ~(path : string) ~(model : string)
    (reads : (string * string) list) : unit =
  let j = `Assoc [
    "schema", `Int 1;
    "model",  `String model;
    "reads",  `List (List.map (fun (w, r) ->
      `Assoc [ "as_written", `String w; "resolved", `String r ]) reads);
  ] in
  let tmp = path ^ ".tmp" in
  let oc = open_out tmp in
  Fun.protect ~finally:(fun () -> close_out_noerr oc) (fun () ->
    output_string oc (Yojson.Safe.pretty_to_string j);
    output_char oc '\n');
  Sys.rename tmp path

(* ── Collecting diagnostics without rendering ──────────────────────────── *)

(* Runs the front end and the analysis, as a compile does, and returns every
   diagnostic (errors, warnings and infos) in [d.ctx.diags] without rendering
   any. [camdlc check] ([Inspect.run_check]) and {!collect_diagnostics} use
   it. The result is shaped as [front_end_collect]'s: [None] when the parse
   or expansion failed, with the E001 or E115 among the diagnostics, and
   [Some d] otherwise. The analysis does not build the finished model, so
   none of [finish_compile]'s passes run. *)
let collect_detail ?(name = "model") ?(filename = "<input>") (src : string)
    : compile_detail option * Diagnostics.t * Source_cache.t =
  let (detail, diags, source) = front_end_collect ~name ~filename src in
  (match detail with
   | None -> ()
   | Some d ->
     (* The analysis is skipped when the expander reported an error, as a
        compile skips it ([compile_detail_result] returns [Error] first). Run
        on such a model, validation would report the same cause a second
        time without a location: an initial condition naming a compartment
        that does not exist is a located E277 from [Expander.expand_init] and
        would be followed by an unlocated E513. *)
     if not (Diagnostics.has_errors d.ctx.diags) then begin
       (* The state Jacobian ([rate_state_grad]) produces no diagnostic (a
          problem in it is a [DEUnsupported] entry, refused when a gradient
          fit reads it), and its cost grows with the number of transitions
          times the number of compartments, so it is not computed here. *)
       let saved = !no_state_grad in
       no_state_grad := true;
       Fun.protect ~finally:(fun () -> no_state_grad := saved)
         (fun () -> ignore (run_analysis d))
     end);
  (detail, diags, source)

(* The diagnostics {!collect_detail} collects, in the order they were
   reported; [camdlc doctest] and the tests use it. *)
let collect_diagnostics ?(name = "model") ?(filename = "<input>") (src : string)
    : Diagnostics.diagnostic list =
  let (_detail, diags, _source) = collect_detail ~name ~filename src in
  List.rev diags.Diagnostics.diags

(** Runs {!collect_detail} and returns its result as an {!outcome}: every
    diagnostic in the order reported, and the {!compile_detail} after the
    analysis exactly when none of them is an error. A parse or expansion
    failure is an error, so it gives no value. *)
let compile_outcome ?(name = "model") ?(filename = "<input>") (src : string)
    : compile_detail outcome =
  let (detail, diags, source) = collect_detail ~name ~filename src in
  { value       = (if Diagnostics.has_errors diags then None else detail);
    diagnostics = List.rev diags.Diagnostics.diags;
    source }
