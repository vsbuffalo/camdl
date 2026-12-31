%{
  open Ast

  (* gh#414 — directional block-separator diagnostics. A `{}` block is either a
     comma-separated SET (`compartments`) or a whitespace/newline-separated
     STATEMENT LIST (everything else). Getting the separator wrong is otherwise
     a bare `E001 syntax error`; these two helpers turn it into a diagnostic
     that names the block and the fix. The offending token sits at the tail of
     the reported span, so the caret localizes to it.

     [comma_sep_error]: a stray comma between members of a whitespace block. *)
  let comma_sep_error ~sp ~ep block =
    Parser_errors.push_error ~sp ~ep ~code:"E001"
      ~msg:(Printf.sprintf
        "`%s` separates members with whitespace or newlines, not commas — \
         put each member on its own line. See `camdl docs language-changes`."
        block)

  (* [compartment_missing_comma_error]: two adjacent compartment names with no
     comma between them. `compartments` is the sole comma-separated block. *)
  let compartment_missing_comma_error ~sp ~ep =
    Parser_errors.push_error ~sp ~ep ~code:"E001"
      ~msg:"`compartments` members are comma-separated — write \
            `compartments { S, I, R }`. See `camdl docs language-changes`."

  (* A time position (proposal 2026-11-16-calendar-durations-by-position §3.1):
     the production that parses a time field knows its kind, so it builds the
     typed wrapper here and no table of positions exists anywhere. *)
  let tpos k e ~sp ~ep = Time_pos.make k e (Parser_errors.ast_loc_of ~sp ~ep)

  (* A dimension's levels come from an inline list or from `read(...)`; a call
     to anything else is refused by name. *)
  let check_dim_source_function ~sp ~ep fn =
    if fn <> "read" then
      Parser_errors.push_error_hint ~sp ~ep ~code:"E428"
        ~msg:(Printf.sprintf
          "unknown dimension source function '%s' — use `read(...)`" fn)
        ~hint:"example: patch = read(\"pop.tsv\", column = \"patch\")"

  (* An inline list is ordered as written, so it takes no keyword. *)
  let refuse_inline_dim_keyword ~dim (kw, sp, ep) =
    Parser_errors.push_error_hint ~sp ~ep ~code:"E428"
      ~msg:(Printf.sprintf
        "dimension '%s': `%s = ...` is not allowed on an inline dimension list"
        dim kw)
      ~hint:"inline lists and symbolic ranges are ordered by declaration order; \
             use `order_by` only with `read(...)`"

  (* The names in a scenario's `enable`/`disable`/`compose` list (spec §17.1:
     `enable = [NAME, ...]`). gh#1203: anything else used to read as the
     empty list, so `enable = boost` enabled nothing and a non-name member
     was dropped, both silently. Each is now E123 at the field; a bare name
     gets a fix-it to the bracketed form ([vsp]/[vep] span the value). *)
  let scenario_name_list ~key ~sp ~ep ~vsp ~vep v =
    let shape_error ~msg ~hint ~fix =
      Parser_errors.push_error_fix ~sp ~ep ~code:"E123" ~msg ~hint ~fix in
    let what = if key = "compose" then "a scenario" else "an intervention" in
    match v with
    | EList items ->
      let names = List.filter_map (function EIdent (n, _) -> Some n | _ -> None) items in
      if List.length names <> List.length items then
        shape_error
          ~msg:(Printf.sprintf
            "scenario `%s` lists something that is not a name: every member \
             of `%s = [...]` must be the name of %s" key key what)
          ~hint:(Printf.sprintf "write `%s = [NAME, ...]` with only names" key)
          ~fix:None;
      names
    | EIdent (n, _) ->
      shape_error
        ~msg:(Printf.sprintf
          "scenario `%s` takes a bracketed list, even for one name" key)
        ~hint:(Printf.sprintf
          "write `%s = [%s]`. See `camdl docs language-changes`" key n)
        ~fix:(Some (vsp, vep, Printf.sprintf "[%s]" n));
      [n]
    | _ ->
      shape_error
        ~msg:(Printf.sprintf
          "scenario `%s` takes a bracketed list of names of %s, \
           `%s = [NAME, ...]`" key (what ^ "s") key)
        ~hint:(Printf.sprintf "write `%s = [NAME, ...]`" key)
        ~fix:None;
      []

  (* Assemble an [obs_decl] from the header (name, indices, source) and the
     block's key/value entries. The entries are the polymorphic variants
     produced by [obs_kv]; we fold them into the record fields. A bare
     `likelihood = D(...)` on the (rejected) migration path arrives as a
     `Lik`; we wrap it into a measurement with an empty scored column so the
     parse completes — the E273 diagnostic already fired. *)
  (* Desugar a distribution call `D(kw = ..., ...)` into a [likelihood_kind],
     paired with a `diagnostic_test(...)` as written, its base and its `sens`
     and `spec` ([None] for any other family). Shared by the `~` measurement form, the
     `~` init law and the (rejected) migration `likelihood = D(...)` path;
     the first two keep the pair's second half, for E379.
     `diagnostic_test(...)` is compile-time sugar that reparameterizes a
     binomial/bernoulli `p` by sensitivity/specificity.

     A call reported as malformed becomes [LikReported], which the expander's
     checks of a family's arguments (E250, E251) skip, so the mistake is
     reported once. A wrapper whose base is one it accepts becomes that base,
     as written, so a mistake inside the base is still reported. *)
  let lik_of_funcall kind args ~sp ~ep =
    let plain l = (l, None) in
    (* A wrapper's argument that is none of [known] is reported (E251) rather
       than dropped, since the desugaring reads only the arguments it knows. *)
    let reject_unknown ~known ~expected =
      List.iter (fun (k, _) ->
        if k <> "" && not (List.mem k known) then
          Parser_errors.push_error ~sp ~ep
            ~code:"E251"
            ~msg:(Printf.sprintf "%s has no argument '%s'; expected %s"
              kind k expected))
        args
    in
    match kind with
    | "neg_binomial"  -> plain (LikNegBinomial  args)
    | "poisson"       -> plain (LikPoisson      args)
    | "normal"        -> plain (LikNormal       args)
    | "binomial"      -> plain (LikBinomial     args)
    | "beta_binomial" -> plain (LikBetaBinomial args)
    | "beta"          -> plain (LikBeta         args)
    | "bernoulli"     -> plain (LikBernoulli    args)
    | "diagnostic_test" ->
      reject_unknown ~known:["base"; "sens"; "spec"]
        ~expected:"base = <binomial|bernoulli>(...), sens = <expr>, spec = <expr>";
      let find k = List.assoc_opt k args in
      (match find "base", find "sens", find "spec" with
       | Some (EFuncCall (base_kind, base_args)), Some sens_e, Some spec_e ->
         let one_minus e = EBinOp (Sub, EConst 1.0, e) in
         let rewrite_p =
           List.map (fun (k, v) ->
             if k = "p" then
               let p_adj =
                 EBinOp (Add,
                   EBinOp (Mul, sens_e, v),
                   EBinOp (Mul, one_minus spec_e, one_minus v))
               in (k, p_adj)
             else (k, v))
         in
         let accuracy base =
           Some { ta_base = base; ta_sens = sens_e; ta_spec = spec_e } in
         (match base_kind with
          | "binomial"  ->
            (LikBinomial  (rewrite_p base_args), accuracy (LikBinomial base_args))
          | "bernoulli" ->
            (LikBernoulli (rewrite_p base_args), accuracy (LikBernoulli base_args))
          | other ->
            Parser_errors.push_error ~sp ~ep
              ~code:"E253"
              ~msg:(Printf.sprintf
                "diagnostic_test base must be binomial(...) or bernoulli(...); got %s(...)"
                other);
            plain (LikReported (kind, args)))
       | base, _, _ ->
         Parser_errors.push_error ~sp ~ep
           ~code:"E254"
           ~msg:"diagnostic_test requires keyword args base = <binomial|bernoulli>(...), sens = <expr>, spec = <expr>";
         (match base with
          | Some (EFuncCall ("binomial", base_args))  -> plain (LikBinomial base_args)
          | Some (EFuncCall ("bernoulli", base_args)) -> plain (LikBernoulli base_args)
          | _ -> plain (LikReported (kind, args))))
    | "zero_inflated" ->
      (* Zero-inflation wrapper: `zero_inflated(base = neg_binomial(mean=, r=),
         pi = )`. Desugar to the flat [LikZeroInflatedNegBinomial] by flattening
         the base's kwargs with `pi`. Base is restricted to neg_binomial for
         now. *)
      reject_unknown ~known:["base"; "pi"]
        ~expected:"base = neg_binomial(...), pi = <expr>";
      let find k = List.assoc_opt k args in
      (match find "base", find "pi" with
       | Some (EFuncCall (base_kind, base_args)), Some pi_e ->
         (match base_kind with
          | "neg_binomial" ->
            plain (LikZeroInflatedNegBinomial (base_args @ [("pi", pi_e)]))
          | other ->
            Parser_errors.push_error ~sp ~ep
              ~code:"E324"
              ~msg:(Printf.sprintf
                "zero_inflated base must be neg_binomial(...); got %s(...)" other);
            plain (LikReported (kind, args)))
       | base, _ ->
         Parser_errors.push_error ~sp ~ep
           ~code:"E325"
           ~msg:"zero_inflated requires keyword args base = neg_binomial(...), pi = <expr>";
         (match base with
          | Some (EFuncCall ("neg_binomial", base_args)) ->
            plain (LikNegBinomial base_args)
          | _ -> plain (LikReported (kind, args))))
    | s ->
      Parser_errors.push_error ~sp ~ep
        ~code:"E104"
        ~msg:(Printf.sprintf "unknown likelihood '%s': expected one of neg_binomial, poisson, normal, binomial, beta_binomial, beta, bernoulli, diagnostic_test, zero_inflated" s);
      plain (LikReported (s, args))

  (* Destructure `covers = <form>(<time column>[, <span>])` (gh#833) out of a
     parsed expression. Shape only — whether the form NAME is one of the three,
     whether the column matches the stream's declared time column, and what the
     span means in axis units are all the expander's to judge, since only it
     knows the stream and the model's time unit. On a malformed shape we report
     and return a placeholder so parsing continues and the author sees the rest
     of their errors. *)
  let build_covers e ~sp ~ep =
    let loc = Parser_errors.ast_loc_of ~sp ~ep in
    let bad msg =
      Parser_errors.push_error_hint ~sp ~ep
        ~code:"E349"
        ~msg:(Printf.sprintf "invalid `covers` declaration: %s" msg)
        ~hint:"write `covers = day(<time column>)`, \
               `covers = starting_on(<time column>, <duration>)`, or \
               `covers = ending_on(<time column>, <duration>)`";
      { ocv_form = ""; ocv_col = ""; ocv_span = None; ocv_loc = loc }
    in
    match e with
    | EFuncCall (form, [("", EIdent (col, _))]) ->
      { ocv_form = form; ocv_col = col; ocv_span = None; ocv_loc = loc }
    | EFuncCall (form, [("", EIdent (col, _)); ("", span)]) ->
      { ocv_form = form; ocv_col = col; ocv_span = Some (Time_pos.make Time_pos.Span span loc); ocv_loc = loc }
    | EFuncCall (_, (_ :: _ as args))
      when List.exists (fun (k, _) -> k <> "") args ->
      bad "its arguments are positional, not keyword — write `day(time)`, \
           not `day(column = time)`"
    | EFuncCall (form, args) ->
      bad (Printf.sprintf
             "`%s` takes the stream's time column and (except for `day`) a \
              duration; got %d argument(s)" form (List.length args))
    | _ ->
      bad "it must be a call naming the form"

  (* [kvs] are the block's entries, each with its start and end position.
     gh#1206: two checks the fold used to skip. A projection written under any
     key other than `projected` is E121 (the key was discarded, so a typo
     such as `projeted = ...` compiled); a key given twice is E122 (the later
     entry used to replace the earlier one). *)
  let build_obs_decl name ibs src kvs ~doc ~sp ~ep =
    let cols   = ref None in
    let sched  = ref None in
    let proj   = ref None in
    let meas   = ref None in
    let covers = ref None in
    let rev_flow_lets = ref [] in
    let seen_flow_lets = Hashtbl.create 8 in
    let seen   = Hashtbl.create 8 in
    let has_projected = List.exists (function
        | (`Proj ("projected", _, _, _), _, _) -> true | _ -> false) kvs in
    let once key ~sp ~ep =
      if Hashtbl.mem seen key then
        Parser_errors.push_error_hint ~sp ~ep ~code:"E122"
          ~msg:(Printf.sprintf
            "observation '%s' gives %s twice; a stream has one" name key)
          ~hint:"keep one of the two lines: the second does not add to the \
                 first, it would replace it"
      else Hashtbl.replace seen key ()
    in
    List.iter (fun (kv, sp, ep) -> match kv with
      | `Columns c     -> once "`columns`" ~sp ~ep; cols := Some c
      | `Schedule s    -> once "`emit_schedule`" ~sp ~ep; sched := Some s
      | `FlowLet (fl : obs_flow_let) ->
        if Hashtbl.mem seen_flow_lets fl.ofl_name then
          Parser_errors.push_error_hint ~sp ~ep ~code:"E122"
            ~msg:(Printf.sprintf
              "observation '%s' declares stream-local flow binding `%s` twice"
              name fl.ofl_name)
            ~hint:"give each stream-local `let` binding a distinct name"
        else begin
          Hashtbl.replace seen_flow_lets fl.ofl_name ();
          rev_flow_lets := fl :: !rev_flow_lets
        end
      | `Proj (key, ksp, kep, p) ->
        if key <> "projected" then begin
          let msg = Printf.sprintf
              "observation '%s': `%s = ...` is not an observation key; the \
               value the likelihood reads is written `projected = ...`"
              name key in
          let keys = "`columns { ... }`, `covers = ...`, `let <name> = incidence(...)`, \
                      `projected = ...`, `emit_schedule = ...` and `<column> ~ D(...)`" in
          (* Offer the rename only when it cannot collide: beside an existing
             `projected` line it would turn this E121 into an E122. *)
          if has_projected then
            Parser_errors.push_error_hint ~sp:ksp ~ep:kep ~code:"E121" ~msg
              ~hint:(Printf.sprintf
                "this block already has a `projected` line; the keys an \
                 observation block takes are %s" keys)
          else
            Parser_errors.push_error_fix ~sp:ksp ~ep:kep ~code:"E121" ~msg
              ~hint:(Printf.sprintf
                "rename `%s` to `projected`, and read it as `projected` in \
                 the `~` line. The keys an observation block takes are %s"
                key keys)
              ~fix:(Some (ksp, kep, "projected"))
        end
        else once "`projected`" ~sp ~ep;
        proj := Some p
      | `Covers c      -> once "`covers`" ~sp ~ep; covers := Some c
      | `Measurement m -> once "a `~` measurement line" ~sp ~ep; meas := Some m
      | `Lik (l, loc)  ->
        meas := Some { om_scored = ""; om_lik = l; om_accuracy = None; om_loc = loc }
    ) kvs;
    { oname = name; oindices = ibs;
      osource = src; ocolumns = !cols;
      oflow_lets = List.rev !rev_flow_lets;
      omeasurement = !meas; oprojection = !proj;
      oschedule = !sched; ocovers = !covers; odoc = doc;
      oloc = Parser_errors.ast_loc_of ~sp ~ep;
      ospan = Parser_errors.ast_loc_of ~sp ~ep }

  (* A doc line whose first non-space character is `@` followed by a tag name
     is a tag line; split it into the tag word and the rest. `@ref` with
     nothing after it yields "". *)
  let split_doc_tag (t : string) : string * string =
    let len = String.length t in
    let rec first_ws i =
      if i >= len then None
      else if t.[i] = ' ' || t.[i] = '\t' then Some i
      else first_ws (i + 1)
    in
    match first_ws 0 with
    | Some i -> (String.sub t 0 i, String.trim (String.sub t i (len - i)))
    | None   -> (t, "")

  let is_doc_tag_line (t : string) : bool =
    String.length t > 1 && t.[0] = '@' && t.[1] <> ' ' && t.[1] <> '\t'

  (* Split a `#'` doc block (the lines after each `#'`, trimmed) into prose
     description + recognized tags. A line whose first non-space character is
     `@` is a tag line: `@symbol <text>` / `@ref <text>`. Any other `@tag`
     (e.g. `@default`, `@plausible`, `@fixed`) is rejected (E111) — a
     parameter's value/bounds/prior live in the --params TOML, not the model.
     Non-`@` lines are joined into the prose description. *)
  let parse_doc_block ~sp ~ep (lines : string list) : Ast.doc =
    let texts = ref [] and symbol = ref None and reference = ref None in
    List.iter (fun line ->
      let t = String.trim line in
      if t = "" then ()
      else if t.[0] = '@' then begin
        let (tag, value) = split_doc_tag t in
        match tag with
        | "@symbol" -> symbol := Some value
        | "@ref"    -> reference := Some value
        | other ->
          Parser_errors.push_error ~sp ~ep ~code:"E111"
            ~msg:(Printf.sprintf
              "unknown doc tag '%s': a parameter's value, bounds, and prior \
               belong in the --params TOML / fit.toml, not the model — the only \
               recognized `#'` tags are @symbol and @ref" other)
      end
      else texts := t :: !texts
    ) lines;
    { Ast.d_text = (match List.rev !texts with [] -> None
                                              | xs -> Some (String.concat " " xs));
      d_symbol = !symbol;
      d_ref = !reference }

  (* The file-header block, which documents the model as a whole. Its `@tag`
     vocabulary is open: every `@tag` line (including `@ref`) is parsed into
     `md_tags` in first-appearance file order, keyed by tag name without the
     leading `@`. Repeated tags keep all occurrences as a list in file order.
     Non-tag prose lines join into paragraphs with spaces, with blank `#'`
     lines separating paragraphs (`\n\n`).

     E111's closed vocabulary stays on declarations, where `@default 0.3`
     reads as if it sets a value. *)
  let parse_model_doc_block (lines : string list) : Ast.model_doc =
    let paragraphs = ref [] and prose = ref [] in
    let tag_order = ref [] in
    let tag_vals : (string, string list) Hashtbl.t = Hashtbl.create 8 in
    let flush () =
      match List.rev !prose with
      | [] -> ()
      | ws -> paragraphs := String.concat " " ws :: !paragraphs; prose := []
    in
    List.iter (fun line ->
      let t = String.trim line in
      if t = "" then flush ()
      else if is_doc_tag_line t then begin
        flush ();
        let (raw_tag, value) = split_doc_tag t in
        let name = String.sub raw_tag 1 (String.length raw_tag - 1) in
        match Hashtbl.find_opt tag_vals name with
        | None ->
          tag_order := name :: !tag_order;
          Hashtbl.replace tag_vals name [ value ]
        | Some vs ->
          Hashtbl.replace tag_vals name (value :: vs)
      end
      else prose := t :: !prose
    ) lines;
    flush ();
    let md_tags =
      List.rev !tag_order
      |> List.map (fun name ->
           match List.rev (Hashtbl.find tag_vals name) with
           | [ v ] -> (name, Ast.TagOne v)
           | vs    -> (name, Ast.TagMany vs))
    in
    { Ast.md_text = (match List.rev !paragraphs with [] -> None
                                                    | ps -> Some (String.concat "\n\n" ps));
      md_tags }

  (* One element of a `sum(...)` argument list: a binder, or the body. Under the
     uniform rule the LAST element is the body and every earlier one is a
     binder, so the single-binder case is just the shortest such list. *)
  type sum_item =
    | SBinder of string * string * guard option * loc
    | SStages of string * string * loc
    | SBody   of expr

  (* `stage` and `stages` are not keywords: a model may name a parameter or a
     compartment either word. They are read by position. `stage(<reference>,
     <location>)` is the call form of an expression or of an endpoint, and
     `stages(<compartment>)` follows `in` where a dimension would. The lexer
     gives both as IDENT and the actions below check the spelling. *)

  (* The domain call after `in`: `st in stages(E)`. Returns the compartment. *)
  let stages_domain ~sp ~ep (f : string) (comp : string) : string =
    if f <> "stages" then
      Parser_errors.push_error_hint ~sp ~ep ~code:"E125"
        ~msg:(Printf.sprintf
          "`in %s(...)`: a binder ranges over a dimension, `compartments`, \
           `consecutive(<dimension>)` or `stages(<compartment>)`" f)
        ~hint:(Printf.sprintf
          "write `in stages(%s)` for the stages of '%s'" comp comp);
    comp

  (* `stage(<reference>, <location>)` as a transition, `transfer`, `add`,
     `set` or `init` endpoint: the reference with the location as its last
     index. *)
  let stage_endpoint ~sp ~ep (f : string) ((comp, idxs) : stoich_ref)
      (location : expr) : stoich_ref =
    if f <> "stage" then
      Parser_errors.push_error_hint ~sp ~ep ~code:"E126"
        ~msg:(Printf.sprintf
          "`%s(...)` is not a compartment reference" f)
        ~hint:(Printf.sprintf
          "an endpoint is a compartment (`%s`), or one stage of it: \
           `stage(%s, 1)`" comp comp);
    (comp, idxs @ [ IStage location ])

  (* `stage(<reference>, <location>)` in an expression. Any other argument
     list stays a call, which the expander reports. *)
  let stage_call ~sp ~ep (args : (string * expr) list) : expr =
    let l = Parser_errors.ast_loc_of ~sp ~ep in
    match args with
    | [ ("", EIdent (comp, cl)); ("", location) ] when cl <> dummy_loc ->
      EIndex (comp, [ IStage location ], l)
    | [ ("", EIndex (comp, idxs, _)); ("", location) ]
      when not (List.exists (function IStage _ -> true | _ -> false) idxs) ->
      EIndex (comp, idxs @ [ IStage location ], l)
    | _ -> EFuncCall ("stage", args)

  (* Fold a flat `sum(b1, …, bn, body)` into the nested chain the rest of the
     compiler already understands:

       sum(a in age, p in patch, e)  ≡  sum(a in age, sum(p in patch, e))

     Lowering the flat form THROUGH the nested one is what makes the sugar
     claim checkable rather than reviewable: the flat spelling builds exactly
     the nodes the nested spelling parses to — per-binder `where` guards
     included, in source order, so each guard still resolves with the enclosing
     binders in scope.

     ONE production covers every arity, replacing the two it supersedes. Adding
     a multi-binder rule ALONGSIDE the single-binder one instead introduces two
     shift/reduce conflicts at the comma after `IDENT IN IDENT`, where the old
     rule wants to shift (the body follows) and the list rule wants to reduce
     (the list continues). Measured with `menhir --explain`:

       baseline                     s/r=1  r/r=1
       add multi-binder alongside   s/r=3  r/r=1
       this replacement             s/r=1  r/r=1   ← identical to baseline

     A one-element list is `sum(I)`: no binder. A bare family name already
     means the total across all strata, so `sum(I)` has the body's value and
     needs no separate production — but it is wrapped in [Total], because an
     observation must be able to tell a total the modeller stated from a bare
     name that pools silently (E280, aggregation-semantics §10). *)
  let build_sum ~sp ~ep (items : sum_item list) : expr =
    let rec go = function
      | [SBody e]                    -> Ok e
      | SBinder (v, d, g, l) :: rest ->
        (match go rest with
         | Ok body      -> Ok (ESum (v, d, g, body, l))
         | Error _ as e -> e)
      | SStages (v, c, l) :: rest ->
        (match go rest with
         | Ok body      -> Ok (ESumStages (v, c, body, l))
         | Error _ as e -> e)
      | SBody _ :: _ :: _            -> Error `BodyNotLast
      (* [] is reached from the binder arm above when the list ends on a
         binder — `sum(a in age)`, `sum(a in age, p in patch)`. *)
      | []                           -> Error `NoBody
    in
    match items with
    | [SBody e] -> EUnOp (Total, e)
    | _ ->
    match go items with
    | Ok e -> e
    | Error reason ->
      (* A named error, not a bare E001: the grammar accepts the shape and the
         action rejects it, so the parser is the only place that can say which
         of the two mistakes was made. *)
      let msg = match reason with
        | `NoBody ->
          "`sum(...)` needs a body after its binders — write \
           `sum(a in age, I[a])`, or `sum(I)` to total a family"
        | `BodyNotLast ->
          "`sum(...)` takes its binders first and the body last — write \
           `sum(a in age, p in patch, N[a, p])`"
      in
      Parser_errors.push_error ~sp ~ep ~code:"E114" ~msg;
      EConst 0.0

  (* Migration helper for the old table declaration syntax (`name : dim × dim = …`,
     `name : dim : kind = …`, `a, b : dim = …`, `name : dim 'unit = …`). Emits E128
     naming the exact replacement form so models written against the old grammar get
     a direct rewrite rather than a bare E001. *)
  let unit_lit_spell = function
    | Days -> "'days" | Weeks -> "'weeks" | Months -> "'months" | Years -> "'years"
    | PerDay -> "'per_day" | PerWeek -> "'per_week" | PerMonth -> "'per_month"
    | PerYear -> "'per_year" | Count -> "'count" | Ratio -> "'ratio"

  let param_type_spell = function
    | PRate -> "rate" | PProbability -> "probability" | PPositive -> "positive"
    | PCount -> "count" | PReal -> "real" | PInstant -> "instant" | PDuration -> "duration"

  let format_migrated_axes (dims : (string * unit_lit option) list) =
    let counts = Hashtbl.create 4 in
    List.iter (fun (d, _) ->
      Hashtbl.replace counts d (1 + Option.value ~default:0 (Hashtbl.find_opt counts d))
    ) dims;
    let label_idx = ref 0 in
    let letters = [| "a"; "b"; "c"; "d" |] in
    let axes = List.map (fun (d, _) ->
      if Option.value ~default:0 (Hashtbl.find_opt counts d) > 1 then begin
        let lbl =
          if !label_idx < Array.length letters then letters.(!label_idx)
          else Printf.sprintf "ax%d" (!label_idx + 1)
        in
        incr label_idx;
        Printf.sprintf "%s: %s" lbl d
      end else d
    ) dims in
    "[" ^ String.concat ", " axes ^ "]"

  let suggested_kind_unit (kind_opt : param_type option) (unit_opt : unit_lit option) =
    match kind_opt, unit_opt with
    | Some k, Some u -> Printf.sprintf "%s %s" (param_type_spell k) (unit_lit_spell u)
    | Some k, None   -> param_type_spell k
    | None, Some (PerDay | PerWeek | PerMonth | PerYear as u) ->
      Printf.sprintf "rate %s" (unit_lit_spell u)
    | None, Some (Days | Weeks | Months | Years as u) ->
      Printf.sprintf "duration %s" (unit_lit_spell u)
    | None, Some Count -> "count"
    | None, Some Ratio -> "real 'ratio"
    | None, None -> "positive"

  let old_table_decl_error ~sp ~ep ~axes_sp ~axes_ep
      (names : string list) (dims : (string * unit_lit option) list)
      (kind_opt : param_type option) (v : expr) : table_decl =
    let unit_opt = List.find_map snd dims in
    let axes_str = format_migrated_axes dims in
    let ku = suggested_kind_unit kind_opt unit_opt in
    let replacement =
      match names with
      | [name] ->
        let extra =
          if kind_opt = None && unit_opt = None then " (or `real`, `count`, `probability`, …)"
          else ""
        in
        Printf.sprintf "write `%s%s : %s = …`%s — see `camdl docs language-changes`"
          name axes_str ku extra
      | _ ->
        let lines = List.map (fun n -> Printf.sprintf "`%s%s : %s = …`" n axes_str ku) names in
        Printf.sprintf "declare each table separately: %s — see `camdl docs language-changes`"
          (String.concat " and " lines)
    in
    let msg = match names with
      | _ :: _ :: _ ->
        "multi-name table declarations (`a, b : dim = …`) were removed; \
         declare one table per line with its own kind"
      | _ ->
        "tables now put index axes in brackets on the name and require a cell kind after `:`"
    in
    Parser_errors.push_error_hint ~sp ~ep ~code:"E128" ~msg ~hint:replacement;
    let recovered_axes =
      List.map (fun (d, _) -> { ta_label = d; ta_dim = d; ta_explicit_label = false }) dims
    in
    { tname      = List.hd names;
      taxes      = recovered_axes;
      tkind      = Numeric_kind (Option.value ~default:PReal kind_opt);
      tunit      = unit_opt;
      tcell      = TCellOne;
      tvalue     = v;
      tloc       = Parser_errors.ast_loc_of ~sp:axes_sp ~ep:axes_ep;
      tspan      = Parser_errors.ast_loc_of ~sp ~ep }
%}

(* ── Literals & identifiers ────────────────────────────────────────────── *)
%token <string> IDENT
%token <int>    INT
%token <float>  FLOAT
%token <string> STRING
%token <string> UNIT_IDENT   (* 'days, 'per_day, etc. *)
%token <string> DOC          (* #' doc-comment line (text after #', trimmed) *)
%token <string> MODEL_DOC    (* #' line in the file header — documents the model (gh#750) *)

(* ── Punctuation ────────────────────────────────────────────────────────── *)
%token ARROW       (* --> *)
%token AT          (* @ *)
%token TILDE       (* ~ *)
%token EQ          (* = *)
%token COLON       (* : *)
%token COMMA       (* , *)
%token DOT         (* . — observations.<stream> accessor (v1.1 quantities) *)
%token DOTDOT      (* .. — symbolic dimension ranges, e.g. k00..k44 *)
%token LBRACE RBRACE
%token LBRACKET RBRACKET
%token LPAREN RPAREN
%token PLUS MINUS STAR SLASH CARET
%token EQ2         (* == *)
%token NEQ         (* != *)
%token LT GT LE GE
%token CROSS       (* × *)
%token HASH_LBRACKET (* #[ — attribute opener *)

(* ── Keywords ───────────────────────────────────────────────────────────── *)
%token TIME_UNIT COMPARTMENTS PARAMETERS TABLES FORCING NOISE
%token TRANSITIONS OBSERVATIONS INTERVENTIONS ODE OUTPUT SIMULATE
%token INIT TIMEPOINTS SCENARIOS EXTENDS STRATIFY LET FROM TO WHERE SUM
%token CONSECUTIVE IN BY DIMENSIONS ONLY REAL INTEGER DERIVED RATE PROBABILITY POSITIVE COUNT
%token INSTANT DURATION
%token DIM   (* `dim` clause on a parameter (2026-11-05 size brackets §3.2) *)
%token AND OR NOT IF THEN ELSE EVERY UNTIL AT_KW FORMAT DESCRIPTION NULL TRANSFER LIKELIHOOD ORIGIN BALANCE EVENTS ADD AT_DAY
%token COLUMNS EMIT_SCHEDULE COVERS
%token QUANTITIES   (* proposal 2026-06-25: generated quantities *)
%token CONTRASTS   (* counterfactual contrasts, proposal 2026-06-25 *)
%token REPARAMETERIZATIONS REPLACES COORDINATES TO_MODEL FROM_MODEL   (* fit reparameterizations *)
%token REACTIVE_INTERVENTIONS WHEN ACTION   (* gh#204 *)
%token VIA   (* staged-residence dwell-law clause (2026-06-26 §3) *)
%token PIPE

%token EOF

(* ── Precedences (lowest → highest) ────────────────────────────────────── *)
%nonassoc ELSE
%left  OR
%left  AND
%nonassoc EQ2 NEQ LT GT LE GE
%left  PLUS MINUS
%left  STAR SLASH CROSS
%nonassoc UMINUS
%right CARET

%start <Ast.declaration list> file

%%

(* ── Top-level ──────────────────────────────────────────────────────────── *)

(* A file may open with a `#'` block that documents the model itself (gh#750):
   the lexer marks those lines MODEL_DOC precisely when no declaration has
   started yet, so this is the only rule that can produce a [DModelDoc], and it
   always lands at the head of the list. A `#'` block anywhere else at top level
   is still a stray doc and still an E001 — it documents nothing. *)
file:
  | md = list(MODEL_DOC) ds = declaration* EOF
      { match md with
        | []    -> ds
        | lines ->
          let doc = parse_model_doc_block lines in
          if doc.Ast.md_text = None && doc.Ast.md_tags = [] then ds
          else Ast.DModelDoc doc :: ds }

declaration:
  | TIME_UNIT EQ u = unit_lit
      { DTimeUnit (u, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | DESCRIPTION EQ s = STRING
      { DDescription (s, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | ORIGIN EQ e = expr
      { let l = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos in
        match e with
        | EFuncCall ("date", [("", EIdent (s, _))]) -> DOrigin (s, l)
        | _ ->
          Parser_errors.push_error ~sp:$startpos ~ep:$endpos
            ~code:"E101"
            ~msg:"invalid origin declaration: expected origin = date(\"YYYY-MM-DD\")";
          DOrigin ("", l) }
  | DIMENSIONS LBRACE es = list(dim_entry_sep) RBRACE
      { DDimensions es }
  | COMPARTMENTS LBRACE cs = compartment_list RBRACE
      { DCompartments cs }
  | PARAMETERS LBRACE ps = param_list RBRACE
      { DParameters ps }
  | TABLES LBRACE ts = table_list RBRACE
      { DTables ts }
  | FORCING LBRACE fs = func_list RBRACE
      { DForcing fs }
  | NOISE LBRACE ns = noise_list RBRACE
      { DNoise ns }
  | TRANSITIONS LBRACE trs = transition_list RBRACE
      { DTransitions trs }
  | OBSERVATIONS LBRACE obs = obs_list RBRACE
      { DObservations obs }
  | QUANTITIES LBRACE qs = quantity_list RBRACE
      { DQuantities qs }
  | CONTRASTS LBRACE cs = contrast_list RBRACE
      { DContrasts cs }
  | REPARAMETERIZATIONS LBRACE rps = list(reparam_decl) RBRACE
      { DReparameterizations rps }
  | INTERVENTIONS LBRACE ivs = intervention_list RBRACE
      { DInterventions ivs }
  | EVENTS LBRACE evs = intervention_list RBRACE
      { DEvents evs }
  | REACTIVE_INTERVENTIONS LBRACE rxs = list(reactive_decl_sep) RBRACE
      { DReactiveInterventions rxs }
  | ODE LBRACE odes = ode_list RBRACE
      { DODE odes }
  | OUTPUT LBRACE od = output_body RBRACE
      { DOutput { od with out_span = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | SIMULATE LBRACE sd = simulate_body RBRACE
      { (* gh#1202: `to` has no default inside a written block. The `100` the
           body carries when it is absent is a recovery value only; without
           this error it was a horizon of 100 model time units nobody wrote. A
           model with no `simulate` block at all keeps the documented (0, 100)
           window (spec §14.1). *)
        if sd.sim_to_loc = None then
          Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos
            ~code:"E106"
            ~msg:"a `simulate {}` block must set `to`, the end of the run"
            ~hint:"`to` is the end of the run; write it, e.g. `simulate { from = \
                   0 'days  to = 100 'days }`, or `to = origin + 100 'days` \
                   under an origin";
        DSimulate { sd with sim_span = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | INIT LBRACE ies = init_list RBRACE
      { DInit ies }
  | TIMEPOINTS LBRACE tps = timepoint_list RBRACE
      { DTimepoints tps }
  | STRATIFY LPAREN sa = stratify_args RPAREN
      { DStratify { sa with sspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* A typed `let` takes the parameter type grammar, `dim` clause included:
     `let b : positive dim P^-1*T^-1 = 0.0001` (2026-11-06 dimension checking
     §5.2, decision 2). *)
  | d = doc_opt LET name = IDENT ibs = index_bindings_opt COLON ka = param_type_ann EQ body = expr
      { DLet { lname = name; lindices = ibs; lshape = None; lkind = Some (fst ka);
               ldim = snd ka; lbody = body; ldoc = d;
               lloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          lspan = Parser_errors.ast_loc_of ~sp:$startpos($2) ~ep:$endpos } }
  | d = doc_opt LET name = IDENT ibs = index_bindings_opt shape = let_shape_opt EQ body = expr
      { DLet { lname = name; lindices = ibs; lshape = shape; lkind = None; ldim = None;
               lbody = body; ldoc = d;
               lloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          lspan = Parser_errors.ast_loc_of ~sp:$startpos($2) ~ep:$endpos } }
  | SCENARIOS LBRACE ss = list(scenario_block) RBRACE
      { DScenarios ss }
  | BALANCE LBRACE target = IDENT EQ e = expr RBRACE
      { DBalance { bcomp = target; bexpr = e;
                   bspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

(* ── Unit literals ──────────────────────────────────────────────────────── *)

unit_lit:
  | u = UNIT_IDENT { match u with
    | "days"      -> Days
    | "weeks"     -> Weeks
    | "months"    -> Months
    | "years"     -> Years
    | "per_day"   -> PerDay
    | "per_week"  -> PerWeek
    | "per_month" -> PerMonth
    | "per_year"  -> PerYear
    | "count"     -> Count
    | "ratio"     -> Ratio
    | s ->
      Parser_errors.push_error ~sp:$startpos ~ep:$endpos
        ~code:"E102"
        ~msg:(Printf.sprintf "unknown unit '%s': expected one of 'days, 'weeks, 'months, 'years, 'per_day, 'per_week, 'per_month, 'per_year, 'count, 'ratio" s);
      Days }

(* Optional leading doc-comment block: zero or more `#'` lines immediately
   preceding a declaration, joined into one prose string. Mirrors the
   leading-optional shape of `lineage_attr_opt`. A `#'` block that does NOT
   precede a documentable declaration leaves stray DOC tokens and surfaces as a
   parse error (E001) — it is rejected, never silently accepted. *)
doc_opt:
  | (* empty *)             { None }
  | ds = nonempty_list(DOC) { Some (parse_doc_block ~sp:$startpos ~ep:$endpos ds) }

(* ── Compartment block ──────────────────────────────────────────────────── *)

(* `compartments` is the sole comma-separated block. Two adjacent names with
   no comma (`compartments { S I R }`) would otherwise be a bare E001; the
   [compartment_tail] missing-comma alternative recovers and fires a directional
   diagnostic pointing at the second name. A trailing comma stays an E001 (the
   set/statement split; forgiving it is a separate, deliberate change). *)
compartment_list:
  |                                            { [] }
  | c = compartment_decl cs = compartment_tail { c :: cs }

compartment_tail:
  | (* empty *)                                       { [] }
  | COMMA c = compartment_decl cs = compartment_tail  { c :: cs }
  | c = compartment_decl cs = compartment_tail
      { compartment_missing_comma_error ~sp:$startpos(c) ~ep:$endpos(c);
        c :: cs }

compartment_decl:
  | d = doc_opt name = IDENT spec = compartment_spec_opt
      { match spec with
        | `Sim kind ->
          CompSimulated
            { cname = name; ckind = kind; cdoc = d;
              cloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
              cspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos }
        | `Derived e ->
          CompDerived
            { dcname = name; dcexpr = e; dcdoc = d;
              dcloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
              dcspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }

compartment_spec_opt:
  | (* empty *)               { `Sim Integer }
  | COLON REAL                { `Sim Real }
  | COLON INTEGER             { `Sim Integer }
  | COLON DERIVED EQ e = expr { `Derived e }

(* ── Parameter block ────────────────────────────────────────────────────── *)

param_list:
  | ps = list(param_decl_sep) { ps }

(* Whitespace-block member wrapper (gh#414): a stray comma between members is
   caught here and reported directionally instead of as a bare E001. Same shape
   as the scenario `set`/`scale` recovery below; the comma sits at the tail of
   the member's span so the caret localizes to it. *)
param_decl_sep:
  | p = param_decl       { p }
  | p = param_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "parameters"; p }

param_decl:
  (* scalar, no bounds, no prior *)
  | d = doc_opt name = IDENT COLON ka = param_type_ann
      { PScalar { pname = name; pkind = fst ka; pdim = snd ka; pbounds = None; pprior = None; pdoc = d;
                  ploc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          pspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }
  (* scalar, no bounds, with prior *)
  | d = doc_opt name = IDENT COLON ka = param_type_ann TILDE pr = prior_clause
      { PScalar { pname = name; pkind = fst ka; pdim = snd ka; pbounds = None; pprior = Some pr; pdoc = d;
                  ploc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          pspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }
  (* scalar, with bounds, no prior *)
  | d = doc_opt name = IDENT COLON ka = param_type_ann IN LBRACKET lo = expr COMMA hi = expr RBRACKET
      { PScalar { pname = name; pkind = fst ka; pdim = snd ka; pbounds = Some (make_bounds (fst ka) (snd ka) ~lo ~hi ~lo_loc:(Parser_errors.ast_loc_of ~sp:$startpos(lo) ~ep:$endpos(lo)) ~hi_loc:(Parser_errors.ast_loc_of ~sp:$startpos(hi) ~ep:$endpos(hi))); pprior = None; pdoc = d;
                  ploc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          pspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }
  (* scalar, with bounds, with prior *)
  | d = doc_opt name = IDENT COLON ka = param_type_ann IN LBRACKET lo = expr COMMA hi = expr RBRACKET TILDE pr = prior_clause
      { PScalar { pname = name; pkind = fst ka; pdim = snd ka; pbounds = Some (make_bounds (fst ka) (snd ka) ~lo ~hi ~lo_loc:(Parser_errors.ast_loc_of ~sp:$startpos(lo) ~ep:$endpos(lo)) ~hi_loc:(Parser_errors.ast_loc_of ~sp:$startpos(hi) ~ep:$endpos(hi))); pprior = Some pr; pdoc = d;
                  ploc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          pspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }
  (* indexed, no bounds, no prior *)
  | d = doc_opt name = IDENT LBRACKET dims = separated_nonempty_list(COMMA, IDENT) RBRACKET COLON ka = param_type_ann
      { PIndexed { pname = name; pdims = dims; pkind = fst ka; pdim = snd ka; pbounds = None; pprior = None; pdoc = d;
                   ploc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          pspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }
  (* indexed, no bounds, with prior *)
  | d = doc_opt name = IDENT LBRACKET dims = separated_nonempty_list(COMMA, IDENT) RBRACKET COLON ka = param_type_ann TILDE pr = prior_clause
      { PIndexed { pname = name; pdims = dims; pkind = fst ka; pdim = snd ka; pbounds = None; pprior = Some pr; pdoc = d;
                   ploc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          pspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }
  (* indexed, with bounds, no prior *)
  | d = doc_opt name = IDENT LBRACKET dims = separated_nonempty_list(COMMA, IDENT) RBRACKET COLON ka = param_type_ann IN LBRACKET lo = expr COMMA hi = expr RBRACKET
      { PIndexed { pname = name; pdims = dims; pkind = fst ka; pdim = snd ka; pbounds = Some (make_bounds (fst ka) (snd ka) ~lo ~hi ~lo_loc:(Parser_errors.ast_loc_of ~sp:$startpos(lo) ~ep:$endpos(lo)) ~hi_loc:(Parser_errors.ast_loc_of ~sp:$startpos(hi) ~ep:$endpos(hi))); pprior = None; pdoc = d;
                   ploc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          pspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }
  (* indexed, with bounds, with prior *)
  | d = doc_opt name = IDENT LBRACKET dims = separated_nonempty_list(COMMA, IDENT) RBRACKET COLON ka = param_type_ann IN LBRACKET lo = expr COMMA hi = expr RBRACKET TILDE pr = prior_clause
      { PIndexed { pname = name; pdims = dims; pkind = fst ka; pdim = snd ka; pbounds = Some (make_bounds (fst ka) (snd ka) ~lo ~hi ~lo_loc:(Parser_errors.ast_loc_of ~sp:$startpos(lo) ~ep:$endpos(lo)) ~hi_loc:(Parser_errors.ast_loc_of ~sp:$startpos(hi) ~ep:$endpos(hi))); pprior = Some pr; pdoc = d;
                   ploc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          pspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }

prior_clause:
  (* plain prior: ~ normal(mu = 0, sigma = 1) *)
  | name = prior_name LPAREN args = separated_list(COMMA, prior_kwarg) RPAREN
      { { ps_name = name; ps_args = args; ps_pool_over = None } }
  (* hierarchical / pooled prior: ~ log_normal(mu = mu_h, sigma = sigma_h) | age *)
  | name = prior_name LPAREN args = separated_list(COMMA, prior_kwarg) RPAREN PIPE dim = IDENT
      { { ps_name = name; ps_args = args; ps_pool_over = Some dim } }

(* Distribution names and keyword argument names accept identifiers AND
   common keywords (rate, count, etc.) that conflict with DSL reserved
   words but are natural in statistical contexts. *)
prior_name:
  | k = kw_arg_name { k }

prior_kwarg:
  | k = kw_arg_name EQ v = expr { (k, v) }

(* What follows a parameter's kind (proposal 2026-11-05-size-brackets-and-dim-clause
   §3): an optional size bracket and an optional `dim` clause, in that order.
   A unit literal or a dimension in the bracket is the old notation; both are
   parsed so [Param_annot.resolve] can refuse them with a fix-it rather than a
   bare syntax error. *)
param_type_ann:
  | pk = param_kind pu = param_unit_opt sz = size_bracket_opt dc = dim_clause_opt
      { (pk, Param_annot.resolve ~kind:pk ~kind_end:$endpos(pk)
               ~unit_:pu ~bracket:sz ~clause:dc) }

param_unit_opt:
  | (* empty *) { None }
  | u = unit_lit { Some (u, $startpos, $endpos) }

size_bracket_opt:
  | (* empty *) { None }
  | LBRACKET items = separated_nonempty_list(COMMA, dim_expr) RBRACKET
      { Some (items, $startpos, $endpos) }

dim_clause_opt:
  | (* empty *) { None }
  | DIM e = dim_expr { Some (e, $startpos, $endpos) }

(* A dimension over the base dimensions P and T: `1`, `P`, `T^-1`, `P/T`,
   `P*T^-1`, `P^2/T`. Evaluated (and refused if malformed) by [Param_annot]. *)
dim_expr:
  | f = dim_factor                  { [ (1, f) ] }
  | e = dim_expr STAR f = dim_factor  { e @ [ (1, f) ] }
  | e = dim_expr SLASH f = dim_factor { e @ [ (-1, f) ] }

dim_factor:
  | n = INT                             { Param_annot.FInt n }
  | id = IDENT                          { Param_annot.base_factor id 1 }
  | id = IDENT CARET n = INT            { Param_annot.base_factor id n }
  | id = IDENT CARET MINUS n = INT      { Param_annot.base_factor id (- n) }

param_kind:
  | RATE        { PRate }
  | PROBABILITY { PProbability }
  | POSITIVE    { PPositive }
  | COUNT       { PCount }
  | REAL        { PReal }
  | INSTANT     { PInstant }
  | DURATION    { PDuration }

(* ── Table block ────────────────────────────────────────────────────────── *)

table_list:
  | ts = list(table_decl_sep) { ts }

table_decl_sep:
  | t = table_decl       { t }
  | t = table_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "tables"; t }

table_decl:
  (* Canonical form with axes: NAME[AXIS, ...] : KIND [UNIT]? ([] | [N])? = VALUE *)
  | name = IDENT LBRACKET axes = separated_nonempty_list(COMMA, table_axis) RBRACKET COLON kind = param_kind u = table_unit_opt cell = table_cell_opt EQ v = expr
      { { tname = name; taxes = axes; tkind = Numeric_kind kind; tunit = u; tcell = cell; tvalue = v;
          tloc = Parser_errors.ast_loc_of ~sp:$startpos(axes) ~ep:$endpos(axes);
          tspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* Level table with axes: NAME[AXIS, ...] : level(DIM) [UNIT]? ([] | [N])? = VALUE (contextual `level`) *)
  | name = IDENT LBRACKET axes = separated_nonempty_list(COMMA, table_axis) RBRACKET COLON kw = IDENT LPAREN out_dim = IDENT RPAREN u = table_unit_opt cell = table_cell_opt EQ v = expr
      { if kw <> "level" then
          Parser_errors.push_error ~sp:$startpos(kw) ~ep:$endpos(kw) ~code:"E128"
            ~msg:(Printf.sprintf "unknown table kind '%s(...)' — expected `level(<dimension>)` or a numeric kind" kw);
        { tname = name; taxes = axes; tkind = Level_kind out_dim; tunit = u; tcell = cell; tvalue = v;
          tloc = Parser_errors.ast_loc_of ~sp:$startpos(axes) ~ep:$endpos(axes);
          tspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* Canonical form with no axes (unindexed list): NAME : KIND [UNIT]? ([] | [N])? = VALUE *)
  | name = IDENT COLON kind = param_kind u = table_unit_opt cell = table_cell_opt EQ v = expr
      { { tname = name; taxes = []; tkind = Numeric_kind kind; tunit = u; tcell = cell; tvalue = v;
          tloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos(name);
          tspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* 0-axis level(DIM): parsed so expander reports crisp E430 *)
  | name = IDENT COLON kw = IDENT LPAREN out_dim = IDENT RPAREN u = table_unit_opt cell = table_cell_opt EQ v = expr
      { if kw <> "level" then
          Parser_errors.push_error ~sp:$startpos(kw) ~ep:$endpos(kw) ~code:"E128"
            ~msg:(Printf.sprintf "unknown table kind '%s(...)' — expected `level(<dimension>)` or a numeric kind" kw);
        { tname = name; taxes = []; tkind = Level_kind out_dim; tunit = u; tcell = cell; tvalue = v;
          tloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos(name);
          tspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* Bracketed axes with missing `: KIND` — e.g. `pop[patch] = ...` *)
  | name = IDENT LBRACKET axes = separated_nonempty_list(COMMA, table_axis) RBRACKET EQ v = expr
      { let axes_str = "[" ^ String.concat ", " (List.map (fun a ->
            if a.ta_explicit_label then a.ta_label ^ ": " ^ a.ta_dim else a.ta_dim) axes) ^ "]" in
        Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos ~code:"E128"
          ~msg:(Printf.sprintf "table '%s' is missing its cell kind after `:`" name)
          ~hint:(Printf.sprintf "write `%s%s : positive = …` (or `real`, `count`, `probability`, `rate 'per_day`, `duration 'days`, `instant`, `level(DIM)`) — see `camdl docs language-changes`"
                   name axes_str);
        { tname = name; taxes = axes; tkind = Numeric_kind PReal; tunit = None; tcell = TCellOne; tvalue = v;
          tloc = Parser_errors.ast_loc_of ~sp:$startpos(axes) ~ep:$endpos(axes);
          tspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* Old forms: refused with E128 naming the exact replacement. *)
  | name = IDENT COLON dims = old_table_dims COLON kind = param_kind EQ v = expr
      { old_table_decl_error ~sp:$startpos ~ep:$endpos
          ~axes_sp:$startpos(dims) ~axes_ep:$endpos(dims) [name] dims (Some kind) v }
  | name = IDENT COLON dims = old_table_dims EQ v = expr
      { old_table_decl_error ~sp:$startpos ~ep:$endpos
          ~axes_sp:$startpos(dims) ~axes_ep:$endpos(dims) [name] dims None v }
  | first = IDENT COMMA rest = separated_nonempty_list(COMMA, IDENT) COLON dims = old_table_dims COLON kind = param_kind EQ v = expr
      { old_table_decl_error ~sp:$startpos ~ep:$endpos
          ~axes_sp:$startpos(dims) ~axes_ep:$endpos(dims) (first :: rest) dims (Some kind) v }
  | first = IDENT COMMA rest = separated_nonempty_list(COMMA, IDENT) COLON dims = old_table_dims EQ v = expr
      { old_table_decl_error ~sp:$startpos ~ep:$endpos
          ~axes_sp:$startpos(dims) ~axes_ep:$endpos(dims) (first :: rest) dims None v }
  | name = IDENT EQ v = expr
      { (* Untyped 0-axis table (`x = read(...)` or `x = 5`): still flows to
           expander E222 / migration check so existing scalar-seam error fires
           or emits E128 for non-read scalars. *)
        { tname = name; taxes = []; tkind = Numeric_kind PReal; tunit = None; tcell = TCellOne; tvalue = v;
          tloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos(name);
          tspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

axis_label:
  | id = IDENT { id }
  | FROM       { "from" }
  | TO         { "to" }

table_axis:
  | dim = IDENT
      { { ta_label = dim; ta_dim = dim; ta_explicit_label = false } }
  | label = axis_label COLON dim = IDENT
      { { ta_label = label; ta_dim = dim; ta_explicit_label = true } }

table_unit_opt:
  | (* empty *) { None }
  | u = unit_lit { Some u }

table_cell_opt:
  | (* empty *) { TCellOne }
  | LBRACKET RBRACKET { TCellList }
  | LBRACKET n = INT RBRACKET
      { Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos ~code:"E129"
          ~msg:(Printf.sprintf "fixed-size table cells (`[%d]`) are not yet supported" n)
          ~hint:"use `[]` for a variable-length list (e.g. `instant[]`), or index the table by a declared dimension";
        TCellList }

(* Old dimension-product separator (`×` / `*`), retained only for E128 migration
   diagnostics on old-syntax table declarations. *)
dim_sep:
  | CROSS { () }
  | STAR  { () }

old_table_dims:
  | ds = separated_nonempty_list(dim_sep, old_table_dim_entry) { ds }

old_table_dim_entry:
  | name = IDENT { (name, None) }
  | name = IDENT u = unit_lit { (name, Some u) }

(* ── Function block ─────────────────────────────────────────────────────── *)

func_list:
  | fs = list(func_decl_sep) { fs }

func_decl_sep:
  | f = func_decl       { f }
  | f = func_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "forcing"; f }

func_decl:
  (* Required tier-3 unit literal between kind and block — e.g.
     `pop : interpolated 'count { … }`, `birthrate : interpolated 'per_year { … }`,
     `seasonal : sinusoidal 'ratio { … }`. Parallels `tables { t :
     dim 'unit = ... }`. The dim-checker uses the declared dim
     authoritatively; no value-based inference fallback (GH #8). *)
  | name = IDENT ibs = index_bindings_opt COLON kind = IDENT u = unit_lit LBRACE args = func_args RBRACE
      { { fname = name; findices = ibs; fkind = forcing_kind_of_string kind; funit = u; fargs = args;
          fspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

func_args:
  | kvs = list(func_arg) { kvs }

(* A forcing kwarg's value carries the string-vs-expr distinction in the TYPE
   (gh#423): a quoted STRING RHS is an [FStr] (a data-file path or file column),
   any other expression is an [FExpr] (a model value, a model name, or a closed
   enum like `method = linear`). The consumers in `expand_time_function_one`
   require the arm matching each kwarg's role. A lone STRING resolves to [FStr]
   here rather than to `expr`'s `STRING -> EIdent(_, dummy_loc)` atom — this is
   the whole point of gh#423 (kill the dummy_loc discriminator).

   Grammar note: the two rules overlap on a lone STRING (which `expr` can also
   derive via the `STRING` atom needed for `date("…")`/`read("…")` args), so
   menhir reports one reduce/reduce conflict in this state, resolved in favour
   of the FIRST rule — i.e. [FStr]. That is exactly the wanted semantics (a
   quoted forcing value is always a string), and the resolution is deterministic
   as long as the FStr rule precedes the FExpr rule here. A bare STRING never
   starts a compound expression in a forcing value, so nothing else is lost. *)
func_arg:
  | k = IDENT EQ s = STRING { (k, FStr s) }
  | k = IDENT EQ v = expr   { (k, FExpr v) }

(* ── Noise block ────────────────────────────────────────────────────────── *)

noise_list:
  | ns = list(noise_decl_sep) { ns }

noise_decl_sep:
  | n = noise_decl       { n }
  | n = noise_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "noise"; n }

noise_index_item:
  | ib = index_binding { `Binder ib }
  | d  = IDENT         { `Axis d }

noise_indexing_opt:
  | (* empty *) { NoiseBinders [] }
  | LBRACKET items = separated_nonempty_list(COMMA, noise_index_item) RBRACKET
      { let binders = List.filter_map (function `Binder b -> Some b | `Axis _ -> None) items in
        let axes    = List.filter_map (function `Axis d   -> Some d | `Binder _ -> None) items in
        match binders, axes with
        | bs, [] -> NoiseBinders bs
        | [], ds -> NoiseAxes ds
        | _,  _  -> NoiseMixed }

noise_decl:
  | d = doc_opt name = IDENT idx = noise_indexing_opt COLON kind = IDENT
    LPAREN args = separated_list(COMMA, kw_expr) RPAREN
      { { ndname = name; ndindexing = idx; ndkind = kind; ndargs = args; nddoc = d;
          ndloc  = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          ndspan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }

(* ── Transitions block ──────────────────────────────────────────────────── *)

transition_list:
  | trs = list(transition_decl_sep) { trs }

transition_decl_sep:
  | t = transition_decl       { t }
  | t = transition_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "transitions"; t }

transition_decl:
  (* inline: [#[lineage]] name[...] : srcs --> dsts @ rate where guard.
     The optional `#[lineage]` attribute may sit on its own line above
     the transition or inline immediately before it — camdl has no
     statement separators, so both forms are the same production and
     produce identical IR.
     Every production here opens with two nullable nonterminals; when both
     are empty, menhir's bare `$startpos` is the END of the previous token, so
     `trloc` starts at `$startpos(name)` (gh#501). `obs_decl` does the same. *)
  | d = doc_opt lin = lineage_attr_opt name = IDENT ibs = index_bindings_opt COLON srcs = stoich_ref_list ARROW dsts = stoich_ref_list AT rate = expr guard = where_clause_opt
      { { trname = name; trindices = ibs;
          trsrc = srcs; trdst = DstSum dsts;
          trdyn = Rate rate; trguard = guard; trlineage = lin; trdoc = d;
          trloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          trspan = Parser_errors.ast_loc_of ~sp:(if lin then $startpos(lin) else $startpos(name)) ~ep:$endpos } }
  (* inline staged residence: [#[lineage]] name[...] : srcs --> dst via LAW(args)
     where guard.  `via` REPLACES the `@ rate` clause — a transition is `@ rate`
     XOR `via law`, never both (staged-residence proposal §3). The dwell law is
     stored as a raw via_call; Phase-2 lowering builds the typed via_spec. *)
  | d = doc_opt lin = lineage_attr_opt name = IDENT ibs = index_bindings_opt COLON srcs = stoich_ref_list ARROW dsts = stoich_ref_list VIA law = via_call guard = where_clause_opt
      { { trname = name; trindices = ibs;
          trsrc = srcs; trdst = DstSum dsts;
          trdyn = Via law; trguard = guard; trlineage = lin; trdoc = d;
          trloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          trspan = Parser_errors.ast_loc_of ~sp:(if lin then $startpos(lin) else $startpos(name)) ~ep:$endpos } }
  (* no-arrow staged residence: [#[lineage]] name[...] : srcs via LAW(args)
     where guard.  A `via` law whose branches carry their own `to =` (the
     per-destination `hyper_erlang`) needs no arrow target — each branch decides
     its own endpoint. `trdst = DstSum []` is the "no arrow target" sentinel; the
     expander resolves each branch's destination (its `to`, else the arrow target
     — here absent → a compile error if a branch omits both). Staged-residence
     proposal §4. *)
  | d = doc_opt lin = lineage_attr_opt name = IDENT ibs = index_bindings_opt COLON srcs = stoich_ref_list VIA law = via_call guard = where_clause_opt
      { { trname = name; trindices = ibs;
          trsrc = srcs; trdst = DstSum [];
          trdyn = Via law; trguard = guard; trlineage = lin; trdoc = d;
          trloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          trspan = Parser_errors.ast_loc_of ~sp:(if lin then $startpos(lin) else $startpos(name)) ~ep:$endpos } }
  (* block form: [#[lineage]] name[...] : srcs --> dsts { rate = ... | via = ...; where ... } *)
  | d = doc_opt lin = lineage_attr_opt name = IDENT ibs = index_bindings_opt COLON srcs = stoich_ref_list ARROW dsts = stoich_ref_list LBRACE tbody = transition_body RBRACE
      { let (rate_opt, via_opt, guard) = tbody in
        (* A block-form transition carries EITHER `rate = …` OR `via = …`, never
           both and never neither (the `@`-XOR-`via` rule, in brace form). Each
           illegal case is a hard error; on error we substitute a placeholder
           `Rate (EConst 0.0)` so parsing continues and the user sees every
           error at once. *)
        let trdyn = match rate_opt, via_opt with
          | Some e, None  -> Rate e
          | None,   Some v -> Via v
          | Some _, Some _ ->
            Parser_errors.push_error_hint ~sp:$startpos(name) ~ep:$endpos(name)
              ~code:"E112"
              ~msg:(Printf.sprintf
                "transition '%s' has both `rate =` and `via =`" name)
              ~hint:"a transition is either an ordinary `rate = <expr>` \
                     exponential OR a staged residence `via = <law>(...)` — \
                     not both; remove one";
            Rate (EConst 0.0)
          | None,   None ->
            Parser_errors.push_error_hint ~sp:$startpos(name) ~ep:$endpos(name)
              ~code:"E213"
              ~msg:(Printf.sprintf
                "transition '%s' is missing a rate" name)
              ~hint:"add `rate = <expr>` inside the block (or `via = <law>(...)` \
                     for a staged residence), or use the inline form \
                     `... --> ... @ <expr>`";
            Rate (EConst 0.0)
        in
        { trname = name; trindices = ibs;
          trsrc = srcs; trdst = DstSum dsts;
          trdyn; trguard = guard; trlineage = lin; trdoc = d;
          trloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          trspan = Parser_errors.ast_loc_of ~sp:(if lin then $startpos(lin) else $startpos(name)) ~ep:$endpos } }
  (* branching: [#'][#[lineage]] name[...] : srcs --> { D1 : w1, ... } @ rate where guard *)
  | d = doc_opt lin = lineage_attr_opt name = IDENT ibs = index_bindings_opt COLON srcs = stoich_ref_list ARROW LBRACE branches = separated_nonempty_list(COMMA, branch_entry) RBRACE AT rate = expr guard = where_clause_opt
      { { trname = name; trindices = ibs;
          trsrc = srcs; trdst = DstBranch branches;
          trdyn = Rate rate; trguard = guard; trlineage = lin; trdoc = d;
          trloc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          trspan = Parser_errors.ast_loc_of ~sp:(if lin then $startpos(lin) else $startpos(name)) ~ep:$endpos } }

(* A dwell-law call: `LAW(k1 = e1, k2 = e2, …)`. Reuses the same parenthesised
   keyword-argument machinery as distribution / function calls (`kw_expr`),
   stored as the raw `(name, kwargs)` via_call. The typed via_spec is built in
   Phase-2 lowering, not here. *)
via_call:
  | name = IDENT LPAREN args = separated_list(COMMA, kw_expr) RPAREN
      { (name, args) }

(* Optional transition attribute. Only `#[lineage]` is recognized in
   v1. An unknown attribute name (e.g. `#[transmission]`) is a hard
   error (E110) rather than a silent no-op — "no loose semantics":
   if a construct looks like it means something, it must mean exactly
   that or produce a clear error. *)
lineage_attr_opt:
  | (* empty *) { false }
  | HASH_LBRACKET name = IDENT RBRACKET
      { if name = "lineage" then true
        else begin
          Parser_errors.push_error ~sp:$startpos ~ep:$endpos
            ~code:"E110"
            ~msg:(Printf.sprintf
              "unknown transition attribute '#[%s]': the only attribute \
               supported in v1 is '#[lineage]'" name);
          false
        end }

stoich_ref_list:
  | (* empty *)                                           { [] }
  | items = separated_nonempty_list(PLUS, stoich_ref_item) { items }

stoich_ref_item:
  | name = IDENT idxs = index_items_opt { (name, idxs) }
  | f = IDENT LPAREN r = stoich_ref_item COMMA location = expr RPAREN
      { stage_endpoint ~sp:$startpos ~ep:$endpos f r location }

branch_entry:
  | dst = stoich_ref_item COLON weight = expr { (dst, weight) }

index_items_opt:
  | (* empty *) { [] }
  | LBRACKET items = separated_list(COMMA, index_item) RBRACKET { items }

index_item:
  | e = expr { IPosn e }
  | name = axis_label EQ e = expr { INamed (name, e) }

where_clause_opt:
  | (* empty *) { None }
  | WHERE g = guard_expr { Some g }

let_shape_opt:
  | (* empty *) { None }
  | COLON ds = separated_nonempty_list(dim_sep, IDENT) { Some ds }

transition_body:
  | kvs = list(transition_body_entry)
      { (* `rate`/`via` are options: `None` for both means no dynamics entry
           was given. The block-form production (above) resolves rate XOR via —
           neither is a hard E213, both is a hard E112 — so a missing/ambiguous
           dynamics must NOT silently default to a zero-rate transition. A
           repeated `rate =` (or `via =`) keeps the LAST occurrence. *)
        let rate  = ref None in
        let via   = ref None in
        let guard = ref None in
        List.iter (function
          | `Rate e  -> rate := Some e
          | `Via v   -> via := Some v
          | `Guard g -> guard := Some g
        ) kvs;
        (!rate, !via, !guard) }

transition_body_entry:
  | RATE EQ e = expr { `Rate e }
  | VIA EQ law = via_call { `Via law }
  | WHERE g = guard_expr { `Guard g }

guard_expr:
  | g = guard_atom { g }
  | g1 = guard_expr AND g2 = guard_expr { GAnd (g1, g2) }
  | g1 = guard_expr OR  g2 = guard_expr { GOr  (g1, g2) }

guard_index_expr:
  | id = IDENT
      { GiName (id, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | base = IDENT LBRACKET args = separated_nonempty_list(COMMA, guard_index_arg) RBRACKET
      { GiLookup (base, args, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }

guard_index_arg:
  | e = guard_index_expr
      { IPosn (expr_of_guard_index e) }
  | lbl = axis_label EQ e = guard_index_expr
      { INamed (lbl, expr_of_guard_index e) }

guard_atom:
  | lhs = guard_index_expr op = relop rhs = guard_operand { GCmp (lhs, op, rhs) }
  | LPAREN g = guard_expr RPAREN { g }

relop:
  | LT  { RLt }
  | LE  { RLe }
  | GT  { RGt }
  | GE  { RGe }
  | EQ2 { REq }
  | NEQ { RNe }

guard_operand:
  | i = INT            { GoNum (float_of_int i) }
  | f = FLOAT          { GoNum f }
  | MINUS i = INT      { GoNum (-. float_of_int i) }
  | MINUS f = FLOAT    { GoNum (-. f) }
  | e = guard_index_expr { GoIndex e }

(* ── Index bindings ─────────────────────────────────────────────────────── *)

index_bindings_opt:
  | (* empty *) { [] }
  | LBRACKET ibs = separated_list(COMMA, index_binding) RBRACKET { ibs }

index_binding:
  | v = IDENT IN d = IDENT { IBind (v, d) }
  | v = IDENT IN COMPARTMENTS { IComp v }
  | v = IDENT IN f = IDENT LPAREN c = IDENT RPAREN
      { IStages (v, stages_domain ~sp:$startpos(f) ~ep:$endpos f c) }
  | LPAREN v = IDENT COMMA vn = IDENT RPAREN IN CONSECUTIVE LPAREN d = IDENT RPAREN
      { IConsec (v, vn, d) }

(* ── Observations block ─────────────────────────────────────────────────── *)

obs_list:
  | obs = list(obs_decl_sep) { obs }

obs_decl_sep:
  | o = obs_decl       { o }
  | o = obs_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "observations"; o }

(* Header: `name [p in dim] (from <source>)? { ... }` — NO colon (§2.2/§2.4).
   The old `name : { ... }` form is rejected by [obs_decl_colon] below with a
   migration diagnostic. *)
obs_decl:
  | d = doc_opt name = IDENT ibs = index_bindings_opt src = obs_source_opt LBRACE obs_kvs = list(located_obs_kv) RBRACE
      { build_obs_decl name ibs src obs_kvs ~doc:d ~sp:$startpos(name) ~ep:$endpos }
  (* Migration: the stream header colon was dropped (2026-06-10 §9). Reject
     `name : { ... }` with a diagnostic that names the rewrite, not a bare
     E001. *)
  | d = doc_opt name = IDENT ibs = index_bindings_opt src = obs_source_opt COLON LBRACE obs_kvs = list(located_obs_kv) RBRACE
      { Parser_errors.push_error_hint ~sp:$startpos(name) ~ep:$endpos
          ~code:"E270"
          ~msg:(Printf.sprintf
            "observation '%s': the stream-header colon was removed" name)
          ~hint:(Printf.sprintf
            "write `%s { ... }` (no colon) — see `camdl docs language-changes`" name);
        build_obs_decl name ibs src obs_kvs ~doc:d ~sp:$startpos(name) ~ep:$endpos }

obs_source_opt:
  | (* empty *)        { None }
  | FROM src = IDENT   { Some src }

(* An observation-block entry with its source span, for the per-entry
   diagnostics [build_obs_decl] reports. *)
located_obs_kv:
  | kv = obs_kv { (kv, $startpos, $endpos) }

obs_kv:
  (* `columns { name : role }` — the explicit file schema (§2.2). Entries may
     be comma-separated (`{ time : time, cases : count }`) or newline-separated
     (one per line) — the comma after each entry is optional, matching the rest
     of camdl's block style. *)
  | COLUMNS LBRACE cols = list(obs_column) RBRACE { `Columns cols }
  (* `emit_schedule = every N 'unit | at [...] 'unit` — simulate-only cadence
     (§2.5). NOTE the literal form `every N` / `at [...]` (no inner `=`),
     distinct from the `every = ...` field form used by output/interventions. *)
  | EMIT_SCHEDULE EQ s = emit_schedule_spec { `Schedule s }
  (* `covers = day(t) | starting_on(t, d) | ending_on(t, d)` — what each row
     covers (gh#833). Parsed as an ordinary expression and destructured in
     [build_covers], the same shape `origin = date("...")` uses: a dedicated
     production for each arity collides with `expr`'s own call rule and makes
     menhir resolve a conflict arbitrarily. Going through `expr` also means
     the duration reuses the unit handling `emit_schedule = every 7 'days`
     already goes through, and leaves `day` / `starting_on` / `ending_on`
     usable as ordinary identifiers elsewhere — only `covers` is reserved. *)
  | COVERS EQ e = expr
      { `Covers (build_covers e ~sp:$startpos ~ep:$endpos) }
  (* Stream-local accumulated flow binding (`let adults = incidence(...)` or
     indexed `let inc[a in age] = incidence(infection[a])`). *)
  | LET name = IDENT ibs = index_bindings_opt EQ body = expr
      { `FlowLet { ofl_name = name; ofl_indices = ibs; ofl_body = body;
                   ofl_loc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* `<scored_col> ~ Dist(kw = ..., ...)` — the measurement model (§2.1).
     The `| dim` pooling suffix (legal on a prior `~`) is meaningless here and
     is rejected by [obs_measurement_pooled] below. *)
  | scored = IDENT TILDE m = obs_likelihood
      { let (lik, accuracy) = m in
        `Measurement { om_scored = scored; om_lik = lik; om_accuracy = accuracy;
                       om_loc = Parser_errors.ast_loc_of ~sp:$startpos(m) ~ep:$endpos(m) } }
  (* Migration: a likelihood `~` does NOT carry the prior's `| dim` pooling
     suffix (§2.1). Point the author at the bracket-index form. *)
  | scored = IDENT TILDE m = obs_likelihood PIPE dim = IDENT
      { Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos
          ~code:"E271"
          ~msg:(Printf.sprintf
            "observation '%s ~ ...': the `| %s` pooling suffix is a PRIOR \
             construct and is meaningless on a likelihood" scored dim)
          ~hint:(Printf.sprintf
            "to stratify the observation, index the stream header: \
             `%s[a in %s] from <source> { ... }`" scored dim);
        `Measurement { om_scored = scored; om_lik = fst m; om_accuracy = None;
                       om_loc = Parser_errors.ast_loc_of ~sp:$startpos(m) ~ep:$endpos(m) } }
  (* Migration: `every`/`at` at the top of an observation block was the old
     emission cadence; it is now `emit_schedule = ...` (§2.5). Reject the bare
     form with the rewrite. *)
  | s = schedule_core
      { Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos
          ~code:"E272"
          ~msg:"the observation emission cadence is now written `emit_schedule = ...`"
          ~hint:(match s with
            | SchedEvery _ -> "write `emit_schedule = every N 'unit` — see `camdl docs language-changes`"
            | SchedAt _    -> "write `emit_schedule = at [7 'days, 14 'days]`, keeping your entries: the unit goes on each one — see `camdl docs language-changes`");
        `Schedule s }
  | k = IDENT EQ proj = obs_projection
      { `Proj (k, $startpos(k), $endpos(k), proj) }
  (* Migration: `likelihood = D(...)` → `<col> ~ D(...)` (§9). Reject with the
     rewrite naming the new operator. *)
  | LIKELIHOOD EQ e = expr
      { Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos
          ~code:"E273"
          ~msg:"`likelihood = D(...)` was replaced by the `~` form"
          ~hint:"write `<value_col> ~ D(...)` where <value_col> is a declared \
                 column — see `camdl docs language-changes`";
        `Lik ((match e with
        | EFuncCall (kind, args) -> fst (lik_of_funcall kind args ~sp:$startpos ~ep:$endpos)
        | _ ->
          Parser_errors.push_error ~sp:$startpos ~ep:$endpos
            ~code:"E118"
            ~msg:"likelihood value must be a function call, e.g. cases ~ neg_binomial(mean = projected, r = k)";
          LikReported ("", [])),
          Parser_errors.ast_loc_of ~sp:$startpos(e) ~ep:$endpos(e)) }

(* The `emit_schedule` literal (§2.5): `every N 'unit` (regular) or
   `at [t1, t2, ...] 'unit` (explicit times). Lowers to the same
   [schedule_core] the expander already handles. The `'unit` on the `at` form
   rides on the list elements (each `expr` may carry a unit). *)
emit_schedule_spec:
  | EVERY e = expr
      { SchedEvery (tpos Time_pos.Cadence e ~sp:$startpos(e) ~ep:$endpos(e)) }
  | AT_KW LBRACKET ts = separated_list(COMMA, instant_entry) RBRACKET
      { SchedAt ts }

(* One entry of an `at [...]` list: an instant position. *)
instant_entry:
  | e = expr { tpos Time_pos.Instant e ~sp:$startpos ~ep:$endpos }

(* The `~` RHS distribution: `D(kw = ..., ...)` — keyword-only (the positional
   case is rejected downstream in the expander as E250), with a
   `diagnostic_test(...)` as written ([lik_of_funcall]). *)
obs_likelihood:
  | name = IDENT LPAREN args = separated_list(COMMA, kw_expr) RPAREN
      { lik_of_funcall name args ~sp:$startpos ~ep:$endpos }

(* `columns { name : role }` — one entry per declared file column (§2.2).
   role ∈ { time, dim, <value-type> }. `time`/`dim` are not reserved
   keywords; they are matched here by text so a model may still use those
   words as identifiers elsewhere. *)
obs_column:
  | name = IDENT COLON role = IDENT comma_opt
      { let r = match role with
          | "time"         -> ColTime
          | "window_start" -> ColWindowStart
          | "window_stop"  -> ColWindowStop
          | "dim"          -> ColDim name
          | other  ->
            Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos
              ~code:"E274"
              ~msg:(Printf.sprintf
                "column '%s': unknown role '%s'" name other)
              ~hint:"role must be `time`, `window_start`, `window_stop`, \
                     `dim`, or a value type (count, real, probability, \
                     positive)";
            ColValue PReal
        in { oc_name = name; oc_role = r } }
  | name = IDENT COLON pk = param_kind comma_opt
      { { oc_name = name; oc_role = ColValue pk } }
  (* `dim` is a keyword (the parameter `dim` clause), so the column role
     arrives as its token. *)
  | name = IDENT COLON DIM comma_opt
      { { oc_name = name; oc_role = ColDim name } }

(* Optional separator: columns may be comma- or newline-separated. *)
comma_opt:
  | (* empty *) { () }
  | COMMA       { () }

obs_projection:
  | e = expr { ProjDerived e }

(* ── Interventions block ─────────────────────────────────────────────────── *)

intervention_list:
  | ivs = list(intervention_decl_sep) { ivs }

(* Shared by both `interventions {}` and `events {}` (same member grammar), so
   the diagnostic names both. *)
intervention_decl_sep:
  | i = intervention_decl       { i }
  | i = intervention_decl COMMA
      { comma_sep_error ~sp:$startpos ~ep:$endpos "interventions/events"; i }

schedule_at:
  | LBRACKET ts = separated_list(COMMA, instant_entry) RBRACKET
      { SAtTimes ts }
  | e = schedule_list_expr
      { SAtList (tpos Time_pos.Instant e ~sp:$startpos ~ep:$endpos) }

schedule_list_expr:
  | name = IDENT
      { EIdent (name, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | name = IDENT LBRACKET items = separated_nonempty_list(COMMA, index_item) RBRACKET
      { EIndex (name, items, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | name = IDENT LPAREN args = separated_list(COMMA, kw_expr) RPAREN
      { EFuncCall (name, args) }

intervention_decl:
  | name = IDENT ibs = index_bindings_opt COLON LBRACE iv_kvs = list(iv_kv) RBRACE guard = where_clause_opt
      { (* Keep ALL `Action` items in source order — a block `set` may carry
           several `COMP = EXPR` assignments. The empty-action case is diagnosed
           in the expander (E296). Schedule: last one wins, as before. *)
        let actions = List.filter_map (function `Action a -> Some a | `Schedule _ -> None) iv_kvs in
        let sched = List.fold_left (fun acc -> function `Schedule s -> s | `Action _ -> acc)
                      (SAtTimes []) iv_kvs in
        { ivname = name; ivindices = ibs; ivbody = Explicit actions; ivschedule = sched; ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | name = IDENT ibs = index_bindings_opt COLON TRANSFER LPAREN kwargs = separated_list(COMMA, transfer_kwarg) RPAREN AT_KW sched = schedule_at guard = where_clause_opt
      { { ivname = name; ivindices = ibs; ivbody = Explicit [ATransfer kwargs]; ivschedule = sched; ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* transfer(...) { every = T, from = T0, to = T1 } — recurring schedule *)
  | name = IDENT ibs = index_bindings_opt COLON TRANSFER LPAREN kwargs = separated_list(COMMA, transfer_kwarg) RPAREN LBRACE sched = recurring_body RBRACE guard = where_clause_opt
      { { ivname = name; ivindices = ibs; ivbody = Explicit [ATransfer kwargs]; ivschedule = sched; ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* add(COMP, EXPR) at ... *)
  | name = IDENT ibs = index_bindings_opt COLON ADD LPAREN tgt = stoich_ref_item COMMA count = expr RPAREN AT_KW sched = schedule_at guard = where_clause_opt
      { { ivname = name; ivindices = ibs; ivbody = Explicit [AAdd (fst tgt, snd tgt, count)]; ivschedule = sched; ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* add(COMP, EXPR) { every = T, from = T0, to = T1 } — recurring schedule *)
  | name = IDENT ibs = index_bindings_opt COLON ADD LPAREN tgt = stoich_ref_item COMMA count = expr RPAREN LBRACE sched = recurring_body RBRACE guard = where_clause_opt
      { { ivname = name; ivindices = ibs; ivbody = Explicit [AAdd (fst tgt, snd tgt, count)]; ivschedule = sched; ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* add(COMP, EXPR) every PERIOD at_day DAY *)
  | name = IDENT ibs = index_bindings_opt COLON ADD LPAREN tgt = stoich_ref_item COMMA count = expr RPAREN EVERY period = expr AT_DAY day = expr guard = where_clause_opt
      { { ivname = name; ivindices = ibs; ivbody = Explicit [AAdd (fst tgt, snd tgt, count)];
          ivschedule = SEveryAtDay { every = tpos Time_pos.Cadence period ~sp:$startpos(period) ~ep:$endpos(period);
                                     at_day = tpos Time_pos.Phase day ~sp:$startpos(day) ~ep:$endpos(day) };
          ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* advance(DIM) at ... / { every = ... } / every ... at_day ... (contextual, not reserved) *)
  | name = IDENT ibs = index_bindings_opt COLON fn = IDENT LPAREN dim = IDENT RPAREN AT_KW sched = schedule_at guard = where_clause_opt
      { let aloc = Parser_errors.ast_loc_of ~sp:$startpos(fn) ~ep:$endpos(dim) in
        if fn <> "advance" then
          Parser_errors.push_error ~sp:$startpos(fn) ~ep:$endpos(fn) ~code:"E105"
            ~msg:(Printf.sprintf "unknown action '%s(...)' — expected `transfer(...)`, `add(...)`, or `advance(<dimension>)`" fn);
        { ivname = name; ivindices = ibs; ivbody = Advance { dim; loc = aloc }; ivschedule = sched; ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | name = IDENT ibs = index_bindings_opt COLON fn = IDENT LPAREN dim = IDENT RPAREN LBRACE sched = recurring_body RBRACE guard = where_clause_opt
      { let aloc = Parser_errors.ast_loc_of ~sp:$startpos(fn) ~ep:$endpos(dim) in
        if fn <> "advance" then
          Parser_errors.push_error ~sp:$startpos(fn) ~ep:$endpos(fn) ~code:"E105"
            ~msg:(Printf.sprintf "unknown action '%s(...)' — expected `transfer(...)`, `add(...)`, or `advance(<dimension>)`" fn);
        { ivname = name; ivindices = ibs; ivbody = Advance { dim; loc = aloc }; ivschedule = sched; ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | name = IDENT ibs = index_bindings_opt COLON fn = IDENT LPAREN dim = IDENT RPAREN EVERY period = expr AT_DAY day = expr guard = where_clause_opt
      { let aloc = Parser_errors.ast_loc_of ~sp:$startpos(fn) ~ep:$endpos(dim) in
        if fn <> "advance" then
          Parser_errors.push_error ~sp:$startpos(fn) ~ep:$endpos(fn) ~code:"E105"
            ~msg:(Printf.sprintf "unknown action '%s(...)' — expected `transfer(...)`, `add(...)`, or `advance(<dimension>)`" fn);
        { ivname = name; ivindices = ibs; ivbody = Advance { dim; loc = aloc };
          ivschedule = SEveryAtDay { every = tpos Time_pos.Cadence period ~sp:$startpos(period) ~ep:$endpos(period);
                                     at_day = tpos Time_pos.Phase day ~sp:$startpos(day) ~ep:$endpos(day) };
          ivguard = guard;
          ivloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ivspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

(* ── Reactive interventions (gh#204) ─────────────────────────────────────────
   `name[idx]? : when <predicate> { action = .., after = .., once = .., ... }`.
   The predicate is a dedicated boolean grammar over comparison atoms; observed()
   / sum_observed() are ordinary IDENT funcalls recognised only here (the expander
   rejects them in rate expressions). *)
reactive_decl_sep:
  | r = reactive_decl       { r }
  | r = reactive_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "reactive_interventions"; r }

reactive_decl:
  | name = IDENT ibs = index_bindings_opt COLON WHEN pred = trig_pred LBRACE kvs = list(reactive_kv) RBRACE guard = where_clause_opt
      { let action   = ref None in
        let after    = ref None in
        let once     = ref None in
        let cooldown = ref None in
        List.iter (function
          | `Action a   -> action   := Some a
          | `After e    -> after    := Some e
          | `Once e     -> once     := Some e
          | `Cooldown e -> cooldown := Some e
        ) kvs;
        let act = match !action with
          | Some a -> a
          | None ->
            Parser_errors.push_error ~sp:$startpos ~ep:$endpos
              ~code:"E105"
              ~msg:"reactive intervention missing required 'action = ...'";
            Explicit (ATransfer [])
        in
        { rxname = name; rxindices = ibs; rxwhen = pred;
          rxafter = !after; rxonce = !once; rxcooldown = !cooldown;
          rxbody = act; rxguard = guard;
          rxloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          rxspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

(* Boolean predicate. and/or/not over comparison atoms; the atom is a plain expr
   (a comparison like `observed(a) >= k`) validated/destructured in the expander.
   No `( predicate )` grouping in phase 1 — group inside the comparison via the
   expr's own parens. *)
trig_pred:
  | p1 = trig_pred OR  p2 = trig_pred   { TgOr  (p1, p2) }
  | p1 = trig_pred AND p2 = trig_pred   { TgAnd (p1, p2) }
  | NOT a = trig_atom                    { TgNot a }
  | a = trig_atom                        { a }

trig_atom:
  | e = expr   { TgAtom e }

(* Reactive policy body kvs — newline-separated, any order (camdl block style).
   `action = <action>` needs the ACTION token because its RHS is an action, not
   an expr; the rest are `key = expr`. *)
reactive_kv:
  | ACTION   EQ a = reactive_action  { `Action a }
  | k = IDENT EQ e = expr            { match k with
                                       | "after"    -> `After (tpos Time_pos.Runtime_offset e ~sp:$startpos(e) ~ep:$endpos(e))
                                       | "once"     -> `Once e
                                       | "cooldown" -> `Cooldown (tpos Time_pos.Runtime_offset e ~sp:$startpos(e) ~ep:$endpos(e))
                                       | "scope"    ->
                                         Parser_errors.push_error ~sp:$startpos ~ep:$endpos
                                           ~code:"E106"
                                           ~msg:"the `scope` reactive key was removed: latent-scope (scope = particle) triggers are deferred — remove it, exogenous is implicit. See `camdl docs language-changes`";
                                         `After (tpos Time_pos.Runtime_offset e ~sp:$startpos(e) ~ep:$endpos(e))
                                       | other ->
                                         Parser_errors.push_error ~sp:$startpos ~ep:$endpos
                                           ~code:"E106"
                                           ~msg:(Printf.sprintf
                                             "unknown reactive intervention key '%s' (expected action/after/once/cooldown)" other);
                                         `After (tpos Time_pos.Runtime_offset e ~sp:$startpos(e) ~ep:$endpos(e)) }

(* Reactive action RHS: the same action forms as scheduled interventions, minus
   the schedule (which the trigger replaces). *)
reactive_action:
  | TRANSFER LPAREN kwargs = separated_list(COMMA, transfer_kwarg) RPAREN
      { Explicit (ATransfer kwargs) }
  | ADD LPAREN tgt = stoich_ref_item COMMA count = expr RPAREN
      { Explicit (AAdd (fst tgt, snd tgt, count)) }
  | fn = IDENT LPAREN dim = IDENT RPAREN
      { let aloc = Parser_errors.ast_loc_of ~sp:$startpos(fn) ~ep:$endpos(dim) in
        if fn <> "advance" then
          Parser_errors.push_error ~sp:$startpos(fn) ~ep:$endpos(fn) ~code:"E105"
            ~msg:(Printf.sprintf "unknown reactive action '%s(...)' — expected `transfer(...)` or `add(...)`" fn);
        Advance { dim; loc = aloc } }

(* Recurring schedule body: kwargs in any order, newline-separated
   (matches the rest of camdl's block style — no commas required). *)
recurring_body:
  | kvs = list(recurring_kv)
      { let every = ref None in
        let from_ = ref None in
        let end_  = ref None in
        List.iter (function
          | `Every e  -> every := Some e
          | `From  e  -> from_ := Some e
          | `End   e  -> end_  := Some e
        ) kvs;
        let every_e = match !every with
          | Some e -> e
          | None   ->
            Parser_errors.push_error ~sp:$startpos ~ep:$endpos
              ~code:"E105"
              ~msg:"recurring schedule missing required 'every = ...'";
            tpos Time_pos.Cadence (EConst 1.0) ~sp:$startpos ~ep:$endpos
        in
        (* from and to default to simulate.from / simulate.to respectively. *)
        SRecurring { every = every_e; from = !from_; until = !end_ } }

recurring_kv:
  | EVERY EQ e = expr  { `Every (tpos Time_pos.Cadence e ~sp:$startpos(e) ~ep:$endpos(e)) }
  | FROM  EQ e = expr  { `From  (tpos Time_pos.Instant e ~sp:$startpos(e) ~ep:$endpos(e)) }
  | TO    EQ e = expr  { `End   (tpos Time_pos.Instant e ~sp:$startpos(e) ~ep:$endpos(e)) }
  (* Migration (gh#423 schedule cleanup): the recurring window end was spelled
     `until` in a `transfer`/`add` body but `to` in a `set` block and in
     `simulate { from … to … }`. `to` is now the only spelling; reject `until`
     with the rewrite, not a bare E001. *)
  | UNTIL EQ e = expr
      { Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos
          ~code:"E113"
          ~msg:"`until` is now `to`"
          ~hint:"write `to = <time>` for the recurring window end — see `camdl docs language-changes`";
        `End (tpos Time_pos.Instant e ~sp:$startpos(e) ~ep:$endpos(e)) }

transfer_kwarg:
  | k = IDENT EQ e = expr { (k, e) }
  | FROM EQ e = expr       { ("from", e) }
  | TO EQ e = expr         { ("to", e) }
  (* gh#49: `count` lexes to the COUNT token (it's reserved as a
     parameter type annotation, e.g. `S0 : count`), so the IDENT
     fallthrough doesn't catch it. Without this clause,
     `transfer(count = N, ...)` fails with E001 syntax error
     pointing at the `count` keyword. The expander has handled the
     "count" kwarg correctly since the IR was specced
     (Ir.AbsoluteTransfer with cap-at-source semantics in the
     runtime); only the parser was blocking. *)
  | COUNT EQ e = expr      { ("count", e) }

iv_kv:
  | AT_KW EQ sched = schedule_at
      { `Schedule sched }
  | EVERY EQ e = expr FROM EQ f = expr TO EQ t = expr
      { `Schedule (SRecurring {
          every = tpos Time_pos.Cadence e ~sp:$startpos(e) ~ep:$endpos(e);
          from  = Some (tpos Time_pos.Instant f ~sp:$startpos(f) ~ep:$endpos(f));
          until = Some (tpos Time_pos.Instant t ~sp:$startpos(t) ~ep:$endpos(t)) }) }
  (* A `set` entry: `COMP = expr`, or an indexed target `c[a] = expr` inside an
     effect family (proposal 2026-11-01-indexed-set-targets). The expander
     resolves the target to one expanded cell. *)
  | tgt = stoich_ref_item EQ e = expr
      { `Action (ASet (fst tgt, snd tgt, e)) }

(* ── ODE block ───────────────────────────────────────────────────────────── *)

ode_list:
  | odes = list(ode_decl_sep) { odes }

ode_decl_sep:
  | o = ode_decl       { o }
  | o = ode_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "ode"; o }

ode_decl:
  | comp = IDENT EQ e = expr
      { { ocomp = comp; oderiv = e;
          odspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

(* ── Quantities block (proposal 2026-06-25) ──────────────────────────────────
   A decl is `IDENT index_bindings_opt EQ expr` — the same shape as an ODE
   equation plus the shared `[p in dim]` index bindings. The body is a plain
   `expr`; the expander's quantity classifier (not `resolve_expr`) decides what
   it means. Reduction function names (`final`, `max`, `time_of_max`, …) are NOT
   keywords; they lex as IDENT and dispatch by name in the classifier. *)
quantity_list:
  | qs = list(quantity_decl_sep) { qs }

quantity_decl_sep:
  | q = quantity_decl       { q }
  | q = quantity_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "quantities"; q }

quantity_decl:
  | d = doc_opt name = IDENT ibs = index_bindings_opt EQ body = expr
      { { qd_name = name; qd_indices = ibs; qd_body = body; qd_doc = d;
          qd_loc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          qd_span = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }

(* ── Contrasts block (counterfactual contrasts, proposal 2026-06-25) ──────────
   Each entry is just `name = <body>`. The body reuses the shared `expr`
   (arithmetic over run-rooted `ERunMember` operands). There is no window: the
   counterfactual fork is *derived* in the reducer (the last saved snapshot
   before the toggled intervention's fire time), and the result is naturally
   shaped over `[fork, run-end]`. *)
contrast_list:
  | cs = list(contrast_decl_sep) { cs }

contrast_decl_sep:
  | c = contrast_decl       { c }
  | c = contrast_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "contrasts"; c }

contrast_decl:
  | d = doc_opt name = IDENT EQ body = expr
      { { cd_name = name; cd_body = body; cd_doc = d;
          cd_loc = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          cd_span = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }

(* ── Output block ────────────────────────────────────────────────────────── *)

output_body:
  | kvs = list(output_kv)
      { let traj = ref None in
        List.iter (function
          | `Traj t  -> traj  := Some t
        ) kvs;
        { out_trajectories = !traj; out_span = dummy_loc } }

output_kv:
  | name = IDENT LBRACE fields = list(traj_field) RBRACE
      { match name with
        | "trajectories" ->
          let sched = ref None in
          let fmt   = ref "tsv" in
          let set_sched s =
            match !sched with
            | None   -> sched := Some s
            | Some _ ->
              Parser_errors.push_error ~sp:$startpos ~ep:$endpos ~code:"E106"
                ~msg:"trajectories: specify only one of `every` or `at`"
          in
          List.iter (function
            | `Sched s  -> set_sched s
            | `Format f -> fmt := f
          ) fields;
          let otschedule = Option.value !sched
              ~default:(SchedEvery (tpos Time_pos.Cadence (EConst 1.0) ~sp:$startpos ~ep:$endpos)) in
          `Traj { otschedule; otformat = !fmt }
        | _ ->
          Parser_errors.push_error ~sp:$startpos ~ep:$endpos
            ~code:"E106"
            ~msg:(Printf.sprintf "unknown output section '%s': expected 'trajectories'" name);
          `Traj { otschedule = SchedEvery (tpos Time_pos.Cadence (EConst 1.0) ~sp:$startpos ~ep:$endpos);
                  otformat = "tsv" } }

traj_field:
  | s = schedule_core      { `Sched s }
  | FORMAT EQ f = IDENT    { `Format f }

(* Shared schedule core (every = E | at = [...]), reused by the surfaces
   that need a "specified times" schedule. *)
schedule_core:
  | EVERY EQ e = expr
      { SchedEvery (tpos Time_pos.Cadence e ~sp:$startpos(e) ~ep:$endpos(e)) }
  | AT_KW EQ LBRACKET ts = separated_list(COMMA, instant_entry) RBRACKET
      { SchedAt ts }

(* ── Simulate block ──────────────────────────────────────────────────────── *)

simulate_body:
  | kvs = list(simulate_kv)
      { let sim_from = ref (tpos Time_pos.Instant (EConst 0.0) ~sp:$startpos ~ep:$endpos) in
        let sim_to   = ref (tpos Time_pos.Instant (EConst 100.0) ~sp:$startpos ~ep:$endpos) in
        let sim_to_loc = ref None in
        let sim_dt   = ref None in
        let sim_integrator = ref None in
        let sim_atol = ref None in
        let sim_rtol = ref None in
        List.iter (function
          | `From e -> sim_from := e
          | `To (e, l) -> sim_to := e; sim_to_loc := Some l
          | `Dt   e -> sim_dt   := Some e
          | `Integrator (meth, mloc, opts) ->
            sim_integrator := Some (meth, mloc);
            List.iter (fun (ok, e, eloc) -> match ok with
              | "atol" -> sim_atol := Some (e, eloc)
              | "rtol" -> sim_rtol := Some (e, eloc)
              | _ -> ()  (* opt-key validity already diagnosed in simulate_kv *)
            ) opts
          | `UnknownKey _ -> ()  (* already diagnosed in simulate_kv *)
        ) kvs;
        { sim_from = !sim_from; sim_to = !sim_to; sim_to_loc = !sim_to_loc; sim_dt = !sim_dt;
          sim_integrator = !sim_integrator; sim_atol = !sim_atol; sim_rtol = !sim_rtol;
          sim_span = dummy_loc } }

(* `dt` is the discretization step (gh#161). It is a model knob — models are
   sensitive to it (discretization error; Richardson-extrapolation diagnostics
   deliberately vary it) — so it belongs in the model, with `--dt` as the CLI
   override. `dt` is *not* a keyword token: it is a bare identifier in rate
   expressions (`(1 - exp(-rate * dt))`), so it lexes as IDENT and is matched
   here by text. Unknown keys are a hard error (no-loose-semantics), never a
   silent drop. *)
simulate_kv:
  | FROM EQ e = expr { `From (tpos Time_pos.Instant e ~sp:$startpos(e) ~ep:$endpos(e)) }
  | TO   EQ e = expr { `To (tpos Time_pos.Instant e ~sp:$startpos(e) ~ep:$endpos(e),
                            Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  (* gh#166: TAGGED integrator with an optional tolerance block —
     `integrator = rk45 { atol = 1e-8  rtol = 1e-6 }`. atol/rtol are keys of the
     rk45 block, so they cannot be written without rk45 (illegal-states-
     unrepresentable: the IR type is `Rk4 | Rk45 { atol, rtol }`). Opt-key
     validity is checked here; method validity and "rk4 takes no tolerances" in
     the expander (which builds the enum). *)
  | k = IDENT EQ meth = IDENT LBRACE opts = list(integ_opt) RBRACE
      { if k <> "integrator" then
          Parser_errors.push_error ~sp:$startpos(k) ~ep:$endpos(k) ~code:"E106"
            ~msg:(Printf.sprintf
              "unknown simulate key '%s' { ... }: only `integrator` takes a block" k);
        List.iter (fun (ok, _, _) ->
          if ok <> "atol" && ok <> "rtol" then
            Parser_errors.push_error ~sp:$startpos(meth) ~ep:$endpos ~code:"E106"
              ~msg:(Printf.sprintf
                "unknown integrator option '%s': expected `atol` or `rtol`" ok)) opts;
        `Integrator (meth, Parser_errors.ast_loc_of ~sp:$startpos(meth) ~ep:$endpos(meth), opts) }
  | k = IDENT EQ e = expr
      { match k with
        | "dt"   -> `Dt (tpos Time_pos.Length e ~sp:$startpos(e) ~ep:$endpos(e))
        | "integrator" ->
          (* bare form: `integrator = rk4` / `integrator = rk45` (default tols).
             The method lexes as an EIdent (atom_expr), which carries its loc. *)
          (match e with
           | EIdent (s, l) -> `Integrator (s, l, [])
           | _ ->
             Parser_errors.push_error ~sp:$startpos(e) ~ep:$endpos(e) ~code:"E106"
               ~msg:"`integrator` names an integrator: `integrator = rk4` or \
                     `integrator = rk45 { atol = .., rtol = .. }`";
             `Integrator ("rk4", Parser_errors.ast_loc_of ~sp:$startpos(e) ~ep:$endpos(e), []))
        | _ -> begin
          Parser_errors.push_error ~sp:$startpos(k) ~ep:$endpos(k)
            ~code:"E106"
            ~msg:(Printf.sprintf
              "unknown simulate key '%s': expected one of from, to, dt, integrator" k);
          (* A DISTINGUISHABLE recovery value; the error above aborts
             compilation. It must not be `` `Dt ``: the scenario-block rule
             scans these variants to reject the whole-model knobs, and a `Dt`
             placeholder made an unknown key report "`dt` is not a per-scenario
             override" FIRST — naming a key the author never wrote (gh#561). *)
          `UnknownKey e
        end }

(* A single `key = expr` inside an `integrator = rk45 { ... }` block. The value's
   span rides along so the expander can locate a dimensioned-tolerance error. *)
integ_opt:
  | k = IDENT EQ e = expr
      { (k, e, Parser_errors.ast_loc_of ~sp:$startpos(e) ~ep:$endpos(e)) }

(* ── Init block ──────────────────────────────────────────────────────────── *)

init_list:
  | ies = list(init_entry_sep) { ies }

init_entry_sep:
  | i = init_entry       { i }
  | i = init_entry COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "init"; i }

(* Two forms, distinguished by a single terminal after a shared prefix:
     `S = N0 - I`            — a COMPUTED initial value (EQ)
     `I ~ poisson(rate = I0)`— a DRAWN one (TILDE)
   `~` already reads "is distributed as" for parameter priors and observation
   likelihoods, and [obs_likelihood] is reused verbatim so the two surfaces
   cannot drift in how a distribution call is spelled. *)
init_entry:
  | comp = IDENT LBRACKET ibs = separated_nonempty_list(COMMA, index_binding) RBRACKET EQ v = expr
      { { icomp = comp; iindices = []; ibindings = ibs; ivalue = IVExpr v;
          iloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ispan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | comp = IDENT idxs = index_items_opt EQ v = expr
      { { icomp = comp; iindices = idxs; ibindings = []; ivalue = IVExpr v;
          iloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ispan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | f = IDENT LPAREN r = stoich_ref_item COMMA location = expr RPAREN EQ v = expr
      { let (comp, idxs) = stage_endpoint ~sp:$startpos ~ep:$endpos(location) f r location in
        { icomp = comp; iindices = idxs; ibindings = []; ivalue = IVExpr v;
          iloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ispan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | f = IDENT LPAREN r = stoich_ref_item COMMA location = expr RPAREN TILDE l = obs_likelihood
      { let (comp, idxs) = stage_endpoint ~sp:$startpos ~ep:$endpos(location) f r location in
        { icomp = comp; iindices = idxs; ibindings = [];
          ivalue = IVLaw (fst l, snd l, Parser_errors.ast_loc_of ~sp:$startpos(l) ~ep:$endpos(l));
          iloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ispan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | comp = IDENT LBRACKET ibs = separated_nonempty_list(COMMA, index_binding) RBRACKET TILDE l = obs_likelihood
      { { icomp = comp; iindices = []; ibindings = ibs;
          ivalue = IVLaw (fst l, snd l, Parser_errors.ast_loc_of ~sp:$startpos(l) ~ep:$endpos(l));
          iloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ispan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | comp = IDENT idxs = index_items_opt TILDE l = obs_likelihood
      { { icomp = comp; iindices = idxs; ibindings = [];
          ivalue = IVLaw (fst l, snd l, Parser_errors.ast_loc_of ~sp:$startpos(l) ~ep:$endpos(l));
          iloc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos;
          ispan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

(* ── Timepoints block ────────────────────────────────────────────────────── *)

timepoint_list:
  | tps = list(timepoint_decl_sep) { tps }

timepoint_decl_sep:
  | t = timepoint_decl       { t }
  | t = timepoint_decl COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "timepoints"; t }

timepoint_decl:
  | name = IDENT EQ t = expr 
      { { tpname = name; tptime = tpos Time_pos.Instant t ~sp:$startpos(t) ~ep:$endpos(t);
          tpspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

(* ── Dimensions ─────────────────────────────────────────────────────────── *)

dim_entry_sep:
  | e = dim_entry       { e }
  | e = dim_entry COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "dimensions"; e }

dim_entry:
  | d = doc_opt name = IDENT EQ src = dim_source_expr 
      { let src, misplaced = src in
        List.iter (refuse_inline_dim_keyword ~dim:name) misplaced;
        { dename = name; desrc = src; dedoc = d;
          despan = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }

(* A dimension's source, with the keywords written on an inline list. An inline
   list takes none, and [dim_entry] refuses them because it has the dimension's
   name. *)
dim_source_expr:
  | src = inline_dim_list { src }
  | src = inline_dim_list
    LPAREN kvs = separated_nonempty_list(COMMA, misplaced_dim_kw) RPAREN
      { let items, misplaced = src in (items, misplaced @ kvs) }
  | fn = IDENT LPAREN src = inline_dim_list
    COMMA kvs = separated_nonempty_list(COMMA, misplaced_dim_kw) RPAREN
      { let items, misplaced = src in
        check_dim_source_function ~sp:$startpos(fn) ~ep:$endpos(fn) fn;
        (items, if fn = "read" then misplaced @ kvs else []) }
  | fn = IDENT LPAREN path = STRING COMMA kvs = separated_nonempty_list(COMMA, dim_read_kw) RPAREN
      { check_dim_source_function ~sp:$startpos(fn) ~ep:$endpos(fn) fn;
        (DRead { path; kwargs = kvs }, []) }

inline_dim_list:
  | LBRACKET items = separated_list(COMMA, inline_dim_element) RBRACKET
      { let items, misplaced = List.partition_map Fun.id items in
        (DInline items, misplaced) }

inline_dim_element:
  | v = IDENT
      { Either.Left (DItemLevel (v, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos)) }
  | lo = IDENT DOTDOT hi = IDENT
      { Either.Left (DItemRange (lo, hi, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos)) }
  | kw = misplaced_dim_kw
      { Either.Right kw }

misplaced_dim_kw:
  | kw = dim_read_kw
      { let name, _, _ = kw in (name, $startpos, $endpos) }

dim_read_kw:
  | kw = IDENT EQ v = STRING
      { (kw, v, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }

(* ── Stratify ────────────────────────────────────────────────────────────── *)

stratify_args:
  | kvs = separated_list(COMMA, stratify_kv)
      { let dim  = ref "" in
        let only = ref None in
        List.iter (function
          | `By d    -> dim := d
          | `Only cs -> only := Some cs
        ) kvs;
        { sdim = !dim; sonly = !only; sspan = dummy_loc } }

stratify_kv:
  | BY EQ d = IDENT { `By d }
  | ONLY EQ LBRACKET cs = separated_list(COMMA, IDENT) RBRACKET { `Only cs }

(* ── Expression grammar ──────────────────────────────────────────────────── *)

expr:
  | IF p = expr THEN a = expr ELSE b = expr
      { ECond (p, a, b) }
  | e1 = expr EQ2   e2 = expr { EBinOp (Eq,  e1, e2) }
  | e1 = expr NEQ   e2 = expr { EBinOp (Neq, e1, e2) }
  | e1 = expr LT    e2 = expr { EBinOp (Lt,  e1, e2) }
  | e1 = expr GT    e2 = expr { EBinOp (Gt,  e1, e2) }
  | e1 = expr LE    e2 = expr { EBinOp (Le,  e1, e2) }
  | e1 = expr GE    e2 = expr { EBinOp (Ge,  e1, e2) }
  | e1 = expr PLUS  e2 = expr { EBinOp (Add, e1, e2) }
  | e1 = expr MINUS e2 = expr { EBinOp (Sub, e1, e2) }
  | e1 = expr STAR  e2 = expr { EBinOp (Mul, e1, e2) }
  | e1 = expr SLASH e2 = expr {
      (* E103: unit literal as right operand of / is always ambiguous.
         20 / 100_000 'per_year — does 'per_year bind to 100_000 or the whole expr?
         The parser binds it to 100_000, which is almost never what the user wants. *)
      (match e2 with
       | EUnit _ when not (Hashtbl.mem Parser_errors.paren_starts
                             $startpos(e2).Lexing.pos_cnum) ->
         Parser_errors.push_error ~sp:$startpos ~ep:$endpos
           ~code:"E107"
           ~msg:"ambiguous unit literal after '/': the unit suffix binds to the \
                 adjacent number, not the whole expression. Use parentheses: \
                 (20 / 100_000) 'per_year, or pre-compute: 0.0002 'per_year"
       | _ -> ());
      EBinOp (Div, e1, e2)
    }
  | e1 = expr CROSS e2 = expr { EBinOp (Mul, e1, e2) }
  | e1 = expr CARET e2 = expr { EBinOp (Pow, e1, e2) }
  | MINUS e = expr %prec UMINUS { EUnOp (Neg, e) }
  | e = atom_expr { e }

atom_expr:
  | n = INT                    { EConst (float_of_int n) }
  | f = FLOAT                  { EConst f }
  | n = INT    u = unit_lit    { EUnit (float_of_int n, u) }
  | f = FLOAT  u = unit_lit    { EUnit (f, u) }
  | s = STRING                 { EIdent (s, dummy_loc) }   (* string literal usable as path arg *)
  | NULL                       { EConst 0.0 }
  | name = IDENT LPAREN args = separated_list(COMMA, kw_expr) RPAREN
      (* function call with optional keyword args *)
      { if name = "stage" then stage_call ~sp:$startpos ~ep:$endpos args
        else EFuncCall (name, args) }
  (* One uniform rule for every arity — see [build_sum] in the header for why
     this REPLACES the per-arity productions rather than sitting beside them. *)
  | SUM LPAREN items = separated_nonempty_list(COMMA, sum_item) RPAREN
      { build_sum ~sp:$startpos ~ep:$endpos items }
  | name = IDENT LBRACKET items = separated_list(COMMA, index_item) RBRACKET
      { EIndex (name, items, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | name = IDENT
      { EIdent (name, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  (* observations.<stream> — the v1.1 generated-quantity observation source.
     `observations` is the OBSERVATIONS keyword; the classifier lowers this to
     Ir.QSObservation. Valid only inside a `quantities { }` body. *)
  | OBSERVATIONS DOT stream = IDENT
      { EObsAccess (stream, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  (* <run>.quantities.<member> / <run>.observations.<member> — a run-rooted
     contrast operand (counterfactual contrasts, proposal 2026-06-25). The
     middle token is a keyword (QUANTITIES / OBSERVATIONS), so these are
     unambiguous against the bare `IDENT` / `IDENT[...]` / `IDENT(...)` forms
     and against the existing `observations.<stream>` form. Valid only inside a
     `contrasts { }` body; the expander rejects them elsewhere. *)
  | run = IDENT DOT QUANTITIES DOT member = IDENT
      { ERunMember { run; ns = NsQuantities; member;
                     loc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  | run = IDENT DOT OBSERVATIONS DOT member = IDENT
      { ERunMember { run; ns = NsObservations; member;
                     loc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
  (* `origin` as a referenceable identifier — Phase 2 of the
     2026-05-22 typed-time proposal §1.1. The ORIGIN keyword is
     consumed by the top-level `origin = date("...")` declaration
     via a separate production; here it appears in expression
     position. The expander resolves `origin` to Ir.Const 0.0 in
     anchored mode (it is the t=0 point) and errors in unanchored
     mode. *)
  | ORIGIN
      { EIdent ("origin", Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | LPAREN e = expr RPAREN
      { Hashtbl.replace Parser_errors.paren_starts $startpos.Lexing.pos_cnum (); e }
  | LPAREN e = expr RPAREN u = unit_lit
      (* (20 / 100_000) 'per_year — unit applies to the whole expression.
         For durations: multiply by days_per(u). For rates: divide by days_per(u).
         The expander normalizes to the model time unit later. We encode it as
         expr * EUnit(1.0, u) so the expander handles unit conversion. *)
      { EBinOp (Mul, e, EUnit (1.0, u)) }
  | LBRACKET es = separated_list(COMMA, list_element) RBRACKET
      { EList es }

(* A binder carries its OWN span, not the whole `sum(...)`'s: the flat form
   lowers to nested `ESum` nodes, and a diagnostic about one binder's domain
   (an empty `where`, an unknown dimension) has to point at that binder. *)
sum_item:
  | v = IDENT IN d = IDENT
      { SBinder (v, d, None,
                 Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | v = IDENT IN d = IDENT WHERE g = guard_expr
      { SBinder (v, d, Some g,
                 Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | v = IDENT IN f = IDENT LPAREN c = IDENT RPAREN
      { SStages (v, stages_domain ~sp:$startpos(f) ~ep:$endpos f c,
                 Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }
  | e = expr
      { SBody e }

list_element:
  | lo = atom_expr COLON hi = atom_expr { ERange (lo, hi) }
  | e = expr                            { e }

(* A keyword-arg key can be a bare IDENT or one of the soft keywords
   that are reserved elsewhere but unambiguous in kwarg position
   (e.g. `poisson(rate = ...)`, `normal(mean = ..., sd = ...)`).
   Same pattern as prior_name. Extend as new clashes appear. *)
kw_arg_name:
  | id = IDENT  { id }
  | RATE        { "rate" }
  | COUNT       { "count" }
  | PROBABILITY { "probability" }
  | POSITIVE    { "positive" }
  | REAL        { "real" }
  | INTEGER     { "integer" }
  | EVERY       { "every" }  (* date_range(start, end, every = 7 'days) — §4 *)
  | TO          { "to" }     (* hyper_erlang branch(..., to = D) — staged-residence §4 *)
  | DIM         { "dim" }    (* unchecked_dim(e, dim = population, ...) *)
  | NOISE       { "noise" }  (* overdispersed(rate, noise = driver) *)

kw_expr:
  | k = kw_arg_name EQ v = expr { (k, v) }
  | e = expr                     { ("", e) }

(* ── Scenarios block ─────────────────────────────────────────────────────── *)

scenario_block:
  | name = IDENT LBRACE fields = list(scenario_field) RBRACE
      { { Ast.scname = name; scfields = fields;
          scspan = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

scenario_field:
  | SIMULATE LBRACE kvs = list(simulate_kv) RBRACE
      { (* A scenario's `simulate {}` block overrides ONLY the end time
           (`to`), and `to` is required; it lowers to ScTEnd.

           The rule (gh#561 proposal §2): a scenario may overlay anything
           that leaves the trajectory PREFIX intact. `to` qualifies —
           extending or truncating the horizon never re-tiles
           [t_start, old_end], so paired-seed CRN survives and two
           scenarios differing only in horizon stay byte-identical over
           their shared span. `dt`/`integrator`/`atol`/`rtol` re-tile the
           substep grid, so arms would diverge from t_start for purely
           numerical reasons and every between-arm difference would mix in
           discretization error. `from` is the same class with an extra
           edge: `init {}` is evaluated at t_start, so shifting it changes
           both the initial condition's timing and the draw sequence.

           All are rejected here rather than silently dropped
           (no-loose-semantics). *)
        let rejected = List.find_map (function
           | `Dt _         -> Some "dt"
           | `Integrator _ -> Some "integrator"
           | `From _       -> Some "from"
           | _             -> None) kvs in
        (match rejected with
         | Some key ->
           Parser_errors.push_error ~sp:$startpos ~ep:$endpos
             ~code:"E106"
             ~msg:(Printf.sprintf
               "`%s` is not a per-scenario override: set it once in the \
                top-level `simulate {}` block" key)
         | None -> ());
        (* `to` is the block's only legal key, so a block that omits it —
           including an empty one — cannot mean anything. Before this was
           trapped it fell back to `EConst 0.0`, i.e. a scenario horizon of
           zero, which is inert only while the runtime discards the field
           (gh#561). The 0.0 below is now reached ONLY on an error path, as a
           parser recovery value.

           Suppressed when a rejected key was already reported: in
           `simulate { from = 10 }` the missing `to` is a CONSEQUENCE of the
           `from`, and the rejection points at the actual mistake. *)
        let e = match List.find_map (function `To (e, _) -> Some e | _ -> None) kvs with
                | Some e -> e
                | None ->
                  if rejected = None then
                    Parser_errors.push_error ~sp:$startpos ~ep:$endpos
                      ~code:"E106"
                      ~msg:"a scenario's `simulate {}` block must set `to`: it \
                            overrides the scenario's end time and nothing else";
                  tpos Time_pos.Instant (EConst 0.0) ~sp:$startpos ~ep:$endpos in
        Ast.ScTEnd e }
  | k = IDENT EQ LBRACE ps = list(scenario_kv_item) RBRACE
      { match k with
        | "set"   -> Ast.ScSet   ps
        | "scale" -> Ast.ScScale ps
        | _       ->
          (* gh#1203: this used to read as `set = { k = 0 }`, setting the
             parameter to zero. The only brace-block fields are set/scale. *)
          Parser_errors.push_error_hint ~sp:$startpos ~ep:$endpos
            ~code:"E124"
            ~msg:(Printf.sprintf
              "`%s = { ... }` is not a scenario field: the only fields that \
               take a `{ ... }` block are `set` and `scale`" k)
            ~hint:(Printf.sprintf
              "to override `%s` write `set = { %s = VALUE }`, or \
               `scale = { %s = FACTOR }` to multiply it" k k k);
          Ast.ScSet [] }
  | EXTENDS EQ v = expr
      { let s = match v with
          | EIdent (s, _)    -> s
          | EFuncCall (s, []) -> s
          | _ ->
            Parser_errors.push_error ~sp:$startpos ~ep:$endpos
              ~code:"E108"
              ~msg:"invalid extends clause: expected a scenario name, e.g. extends = baseline";
            "" in
        Ast.ScExtends s }
  | k = IDENT EQ v = expr
      { match k with
        | "label"   ->
          let s = match v with
            | EIdent (s, _)    -> s   (* quoted string or bare identifier *)
            | EFuncCall (s, []) -> s  (* zero-arg call used as name *)
            | EConst f         -> string_of_float f
            | _ ->
              Parser_errors.push_error ~sp:$startpos ~ep:$endpos
                ~code:"E109"
                ~msg:"invalid scenario label: expected a quoted string or identifier, e.g. label = \"baseline\"";
              "" in
          Ast.ScLabel s
        | "enable" | "disable" | "compose" ->
          let names = scenario_name_list ~key:k ~sp:$startpos ~ep:$endpos
              ~vsp:$startpos(v) ~vep:$endpos(v) v in
          (match k with
           | "enable"  -> Ast.ScEnable  names
           | "disable" -> Ast.ScDisable names
           | _         -> Ast.ScCompose names)
        | _         -> Ast.ScSet [(k, v)] }

scenario_kv_item:
  | k = IDENT LBRACKET idxs = separated_nonempty_list(COMMA, IDENT) RBRACKET EQ v = expr
      { (String.concat "_" (k :: idxs), v) }
  | k = IDENT EQ v = expr { (k, v) }
  (* Error production: entries in a scenario `set`/`scale` block are
     separated by NEWLINES, not commas. Commas are reserved for `[...]`
     lists and `(...)` argument lists. Without this clause a comma after
     a complete entry (`set = { mu = 0.1, nu = 0.2 }`) hits no production
     and surfaces as a bare E001 pointing at the next key, with no
     explanation. We consume the stray comma so parsing recovers, and
     buffer an E001 whose message names the separator and shows the fix.
     "Error messages are a feature" — see CLAUDE.md. *)
  | k = IDENT LBRACKET idxs = separated_nonempty_list(COMMA, IDENT) RBRACKET EQ v = expr COMMA
      { Parser_errors.push_error ~sp:$startpos ~ep:$endpos
          ~code:"E001"
          ~msg:"syntax error: entries in a scenario `set`/`scale` block are \
                separated by newlines, not commas. Write each assignment on \
                its own line, e.g.\n  set = {\n    mu = 0.1\n    nu = 0.2\n  }";
        (String.concat "_" (k :: idxs), v) }
  | k = IDENT EQ v = expr COMMA
      { Parser_errors.push_error ~sp:$startpos ~ep:$endpos
          ~code:"E001"
          ~msg:"syntax error: entries in a scenario `set`/`scale` block are \
                separated by newlines, not commas. Write each assignment on \
                its own line, e.g.\n  set = {\n    mu = 0.1\n    nu = 0.2\n  }";
        (k, v) }

(* ── Reparameterizations block ──────────────────────────────────────────── *)

reparam_decl:
  | d = doc_opt name = IDENT LBRACE sections = list(reparam_section) RBRACE
      { let replaces   = ref None in
        let coords     = ref None in
        let to_model   = ref None in
        let from_model = ref None in
        let set_once r label sp ep v =
          match !r with
          | None -> r := Some v
          | Some _ ->
            Parser_errors.push_error_hint ~sp ~ep ~code:"E131"
              ~msg:(Printf.sprintf "reparameterization `%s` declares `%s` more than once" name label)
              ~hint:(Printf.sprintf "each map entry must have exactly one `%s` section" label)
        in
        List.iter (function
          | `Replaces   (vs, sp, ep) -> set_once replaces   "replaces"    sp ep vs
          | `Coords     (vs, sp, ep) -> set_once coords     "coordinates" sp ep vs
          | `ToModel    (vs, sp, ep) -> set_once to_model   "to_model"    sp ep vs
          | `FromModel  (vs, sp, ep) -> set_once from_model "from_model"  sp ep vs
        ) sections;
        let require r label =
          match !r with
          | Some [] ->
            Parser_errors.push_error_hint ~sp:$startpos(name) ~ep:$endpos ~code:"E131"
              ~msg:(Printf.sprintf "reparameterization `%s` has an empty `%s` section" name label)
              ~hint:(Printf.sprintf "list at least one entry inside `%s`" label);
            []
          | Some vs -> vs
          | None ->
            Parser_errors.push_error_hint ~sp:$startpos(name) ~ep:$endpos ~code:"E131"
              ~msg:(Printf.sprintf "reparameterization `%s` is missing required `%s` section" name label)
              ~hint:"each map entry must declare `replaces = [...]`, `coordinates { ... }`, `to_model { ... }`, and `from_model { ... }`";
            []
        in
        { rp_name       = name;
          rp_replaces   = require replaces   "replaces";
          rp_coords     = require coords     "coordinates";
          rp_to_model   = require to_model   "to_model";
          rp_from_model = require from_model "from_model";
          rp_doc        = d;
          rp_loc        = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos(name);
          rp_span       = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }

reparam_section:
  | REPLACES EQ LBRACKET ids = separated_list(COMMA, located_ident) RBRACKET
      { `Replaces (ids, $startpos, $endpos) }
  | COORDINATES LBRACE cs = list(reparam_coord_sep) RBRACE
      { `Coords (cs, $startpos, $endpos) }
  | TO_MODEL LBRACE asgns = list(reparam_assign_sep) RBRACE
      { `ToModel (asgns, $startpos, $endpos) }
  | FROM_MODEL LBRACE asgns = list(reparam_assign_sep) RBRACE
      { `FromModel (asgns, $startpos, $endpos) }

located_ident:
  | id = IDENT { (id, Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos) }

reparam_coord_sep:
  | c = reparam_coord       { c }
  | c = reparam_coord COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "coordinates"; c }

reparam_coord:
  | d = doc_opt name = IDENT COLON ka = param_type_ann
      { { mc_name = name;
          mc_kind = fst ka;
          mc_dim  = snd ka;
          mc_doc  = d;
          mc_loc  = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos;
          mc_span = Parser_errors.ast_loc_of ~sp:$startpos(name) ~ep:$endpos } }

reparam_assign_sep:
  | a = reparam_assign       { a }
  | a = reparam_assign COMMA { comma_sep_error ~sp:$startpos ~ep:$endpos "to_model/from_model"; a }

reparam_assign:
  | lhs = IDENT EQ rhs = expr
      { { ma_lhs = lhs;
          ma_rhs = rhs;
          ma_loc = Parser_errors.ast_loc_of ~sp:$startpos ~ep:$endpos } }
