(** The model as mathematics: LaTeX for each expression, transition and
    derived equation, and a node-and-edge graph of the compartments, both
    computed from the syntax tree before expansion.

    The module reads the declaration list the parser produced
    ({!Ast.declaration}), never the IR, so index variables ([S[a]]), sums
    over a dimension, and [let] definitions keep the form the author gave
    them: [infection[a in age] : S[a] --> I[a] @ beta * S[a] * foi[a]] is
    one line with a subscript [a], not one per age group. It has three
    consumers. [Declared_emit] calls {!tex} and {!tex_loss} for every
    expression of the declared section of the IR envelope. [camdlc render]
    ({!run}) prints the whole model as a LaTeX document, as KaTeX strings
    in JSON ([--format json], {!rendered_model}), or as a flow graph
    ([--format graph], {!model_graph}); [--expand DIM] writes out the
    levels of a dimension whose levels are listed in the model.

    {!tex} renders one expression. A name becomes a symbol by a few rules,
    in order: a [#' @symbol] the author declared, a Greek letter's name
    ([gamma] becomes [\gamma], [Gamma] becomes [\Gamma]), a capitalised
    Greek name whose capital has no macro, set upright ([Beta] becomes
    [\mathrm{Beta}]), a single letter, a capital followed by lowercase
    letters ([Iv] becomes [I_v]), and otherwise the name set upright. LaTeX
    has no macro for capital alpha, beta, rho and the others like them
    because they are drawn with Latin glyphs (A, B, P); setting the name
    upright keeps [Rho] from reading as a parameter named [P]. Trailing
    digits and [_]-separated parts become subscripts, merged with the
    indices into one subscript group. A product or quotient is flattened into one fraction,
    so [beta * S * (I / N)] becomes [\frac{\beta\,S\,I}{N}]. Because these
    rules regroup, round numbers and drop units, a rendering can lose part
    of what the expression says; {!tex_loss} lists what is lost, so the
    declared section can say so beside the rendering.

    The derived dynamics, one equation per compartment, are assembled from
    the transitions: a transition changes a compartment instance by its net
    count (its appearances among the destinations less those among the
    sources) times the rate, so in [S + I --> I + I @ beta * S * I / N] the
    infected compartment gains one rate, and each branch of a branching
    destination changes it by the branch's own net count times its weight
    times the rate, so [I --> { R : 0.9, D : 0.1 } @ gamma * I] adds
    [0.9 gamma I] to [R] ([ode_terms]). They are a display, not the
    equations the runtime integrates, and one case is rendered wrongly: a
    [via] transition is read as written, not as its expansion into stage
    compartments, so the destinations a [via hyper_erlang] names per
    branch ([branch(..., to = D)]) get no gain term.

    The [@symbol] overrides live in one table global to the module,
    [overrides], which {!render_model}, {!build_graph} and [Declared_emit]
    fill from a declaration list before rendering; {!tex} and {!tex_loss}
    read whatever it last held. *)

open Ast

(* ── Symbol mapping ─────────────────────────────────────────────────────────── *)

let greek =
  [ "alpha"; "beta"; "gamma"; "delta"; "epsilon"; "zeta"; "eta"; "theta";
    "iota"; "kappa"; "lambda"; "mu"; "nu"; "xi"; "pi"; "rho"; "sigma";
    "tau"; "upsilon"; "phi"; "chi"; "psi"; "omega" ]

let upper_greek =
  [ "Gamma"; "Delta"; "Theta"; "Lambda"; "Xi"; "Pi"; "Sigma"; "Upsilon"; "Phi";
    "Psi"; "Omega" ]

(* Capital Greek letters drawn with a Latin glyph, which have no LaTeX macro. *)
let latin_glyph_greek =
  [ "Alpha"; "Beta"; "Epsilon"; "Zeta"; "Eta"; "Iota"; "Kappa"; "Mu"; "Nu";
    "Omicron"; "Rho"; "Tau"; "Chi" ]

let is_digit c = c >= '0' && c <= '9'
let is_lower c = c >= 'a' && c <= 'z'
let is_upper c = c >= 'A' && c <= 'Z'

(* "r1" -> ("r", ["1"]) ; "N0" -> ("N", ["0"]) ; "beta" -> ("beta", []) *)
let split_trailing_digits s =
  let n = String.length s in
  let i = ref n in
  while !i > 0 && is_digit s.[!i - 1] do decr i done;
  if !i = n || !i = 0 then (s, []) else (String.sub s 0 !i, [ String.sub s !i (n - !i) ])

(* "Iv" -> Some ("I", "v") — a single capital then lowercase (a compartment like
   Sv/Ev/Iv that means I_v). *)
let split_cap_lower s =
  if String.length s >= 2 && is_upper s.[0]
     && String.for_all is_lower (String.sub s 1 (String.length s - 1))
  then Some (String.sub s 0 1, String.sub s 1 (String.length s - 1))
  else None

let escape s = String.concat "\\_" (String.split_on_char '_' s)

(* LaTeX-escape free prose — the model's own `#'` block, the only
   author-written sentences the document emits. [escape] above covers names,
   where `_` is the only hazard; prose can carry more.

   `_ & % #` are escaped, because a model header names parameters
   (`f_cfr_unret`) and cites papers (`Anderson & May 1991`) and an unescaped one
   of those does not render badly, it fails the LaTeX run. `\ $ { }` pass
   through, so a deliberate macro or a piece of inline math survives; the
   casualty of that split is a subscript inside `$…$`, which comes out literal.
   The header is prose, and that is the trade the prose case wants. *)
let escape_prose s =
  String.concat ""
    (List.map
       (fun c -> match c with
          | '_' | '&' | '%' | '#' -> Printf.sprintf "\\%c" c
          | c -> String.make 1 c)
       (List.init (String.length s) (String.get s)))

(* `@symbol` overrides, keyed by declared name (a compartment / parameter with a
   `#' @symbol …` block). Populated per render; empty means "auto only". *)
let overrides : (string, string) Hashtbl.t = Hashtbl.create 16

(* A camdl identifier -> (base symbol, intrinsic subscripts). Order: an explicit
   `@symbol` wins; then greek (upper + lower), the Latin-glyph capitals set
   upright, single letters, the `Iv -> I_v`
   capital-lower split, and finally a multi-word name set upright in \mathrm.
   The *parts* form lets callers merge an index (S[a]) into one subscript rather
   than emitting an invalid double subscript `_{1}_{a}`. *)
let sym_parts (name : string) : string * string list =
  match Hashtbl.find_opt overrides name with
  | Some s -> (s, []) (* modeler-supplied symbol is authoritative *)
  | None ->
    let head, tail =
      match String.split_on_char '_' name with b :: r -> (b, r) | [] -> (name, [])
    in
    let head, dsub = split_trailing_digits head in
    let subs = dsub @ tail in
    if List.mem head upper_greek then ("\\" ^ head, subs)
    else if List.mem head greek then ("\\" ^ head, subs)
    else if tail = [] && dsub = [] && List.mem head latin_glyph_greek then
      ("\\mathrm{" ^ head ^ "}", [])
    else if String.length head = 1 then (head, subs)
    else if tail = [] && dsub = [] then
      (match split_cap_lower head with
       | Some (b, s) -> (b, [ s ]) (* Iv -> I_v *)
       | None -> ("\\mathrm{" ^ escape name ^ "}", []))
    else ("\\mathrm{" ^ escape name ^ "}", [] (* bite_rate -> \mathrm{bite\_rate} *))

let subs_join = function [] -> "" | subs -> Printf.sprintf "_{%s}" (String.concat "," subs)

(* base symbol with its intrinsic subscripts and an optional extra index string,
   all in one subscript group: comp_sym "Y1" "a" -> "Y_{1,a}". *)
let comp_sym name index_str =
  let base, isubs = sym_parts name in
  base ^ subs_join (isubs @ if index_str = "" then [] else [ index_str ])

let sym name = comp_sym name ""

let fmt_num f =
  if Float.is_integer f then string_of_int (int_of_float f) else Printf.sprintf "%g" f

(* ── Expressions ────────────────────────────────────────────────────────────── *)

let cmp_sym = function
  | Eq -> "=" | Neq -> "\\neq" | Lt -> "<" | Gt -> ">" | Le -> "\\le" | Ge -> "\\ge"
  | Add | Sub | Mul | Div | Pow -> "?" (* unreachable: [tex] calls this only for a comparison *)

(* Flatten a product/quotient tree into (numerator, denominator) factors so
   `beta * S * (I / N)` renders as one \frac, not nested. *)
let rec flatten_product (e : expr) : expr list * expr list =
  match e with
  | EBinOp (Mul, l, r) ->
    let ln, ld = flatten_product l and rn, rd = flatten_product r in
    (ln @ rn, ld @ rd)
  | EBinOp (Div, l, r) ->
    let ln, ld = flatten_product l and rn, rd = flatten_product r in
    (ln @ rd, ld @ rn)
  | atom -> ([ atom ], [])

let rec tex ?(prec = 0) (e : expr) : string =
  let paren p s = if p < prec then "\\left(" ^ s ^ "\\right)" else s in
  match e with
  | EConst f -> fmt_num f
  | EUnit (f, _) -> fmt_num f (* a rate literal like 0.5 'per_day — show the number *)
  | EIdent (n, _) -> sym n
  | EIndex (n, items, _) -> comp_sym n (index_tex items)
  | ESum (v, _, _, body, _) | ESumStages (v, _, body, _) ->
    Printf.sprintf "\\sum_{%s} %s" v (tex ~prec:7 body)
  | EBinOp ((Mul | Div), _, _) ->
    let num, den = flatten_product e in
    let render fs = String.concat "\\," (List.map (tex ~prec:7) fs) in
    if den = [] then paren 7 (render num)
    else Printf.sprintf "\\frac{%s}{%s}" (render num) (render den)
  | EBinOp (Pow, l, r) -> Printf.sprintf "%s^{%s}" (tex ~prec:9 l) (tex r)
  | EBinOp (Add, l, r) -> paren 6 (Printf.sprintf "%s + %s" (tex ~prec:6 l) (tex ~prec:6 r))
  | EBinOp (Sub, l, r) -> paren 6 (Printf.sprintf "%s - %s" (tex ~prec:6 l) (tex ~prec:6 r))
  | EBinOp (((Eq | Neq | Lt | Gt | Le | Ge) as op), l, r) ->
    Printf.sprintf "%s %s %s" (tex l) (cmp_sym op) (tex r)
  | EUnOp (op, a) -> un_tex op a
  | ECond (p, a, b) ->
    Printf.sprintf "\\begin{cases} %s & \\text{if } %s \\\\ %s & \\text{otherwise} \\end{cases}"
      (tex a) (tex p) (tex b)
  | EFuncCall (f, args) ->
    let a = String.concat ",\\, " (List.map (fun (_, e) -> tex e) args) in
    (match f with
     | "min" | "max" -> Printf.sprintf "\\%s\\!\\left(%s\\right)" f a
     | _ -> Printf.sprintf "\\mathrm{%s}\\!\\left(%s\\right)" (escape f) a)
  | EList _ | ERange _ | EObsAccess _ | ERunMember _ -> "\\,\\cdot\\," (* not valid in a rate *)

and index_tex (items : index_item list) : string =
  String.concat ","
    (List.map (function IPosn e | INamed (_, e) | IStage e -> tex e) items)

and un_tex op a =
  match op with
  | Neg -> "-" ^ tex ~prec:9 a
  | Exp -> Printf.sprintf "e^{%s}" (tex a)
  | Log -> Printf.sprintf "\\ln\\!\\left(%s\\right)" (tex a)
  | Sqrt -> Printf.sprintf "\\sqrt{%s}" (tex a)
  | Abs -> Printf.sprintf "\\left|%s\\right|" (tex a)
  | Floor -> Printf.sprintf "\\lfloor %s \\rfloor" (tex a)
  | Ceil -> Printf.sprintf "\\lceil %s \\rceil" (tex a)
  | Sin -> Printf.sprintf "\\sin\\!\\left(%s\\right)" (tex a)
  | Cos -> Printf.sprintf "\\cos\\!\\left(%s\\right)" (tex a)
  | Tanh -> Printf.sprintf "\\tanh\\!\\left(%s\\right)" (tex a)
  | Total -> Printf.sprintf "\\sum %s" (tex ~prec:7 a)

(* ── What [tex] does not show ───────────────────────────────────────────────── *)

(** Where {!tex} places a subexpression, which decides whether its
    rendering needs parentheses there to be read back as the same tree.
    [AddLeft] and [AddRight] are the operands of a sum or difference. *)
type slot =
  | Whole      (** Delimited by its surroundings: the whole expression, a call
                   argument, an index, an exponent, a branch of a conditional. *)
  | Factor     (** A factor of a product or a fraction that another follows. *)
  | LastFactor (** The last factor of a numerator or a denominator. *)
  | SumBody    (** The body of a [sum]. *)
  | AddLeft | AddRight
  | PowBase    (** The base of a power. *)
  | NegArg     (** The operand of a negation. *)
  | CmpArg     (** An operand of a comparison. *)

(** The ways [tex e] fails to show what [e] holds, each once, in the order of
    [Declared.katex_loss]; empty when the rendering can be read back as the
    tree. It walks [e] exactly as [tex] does and must change with it.

    The list errs towards reporting: a rendering a careful reader would still
    read correctly may be listed (a product written `beta * S * (I / N)` is
    rendered as one fraction and is reported as regrouped), and one that
    could be misread is never left out. Two things are outside it. The
    styling of a name ([sym]: `Iv` and `I_v` are both rendered `I_v`) is not
    a loss of this expression, and is caught where two renderings are
    compared. And [overrides] must hold this model's `@symbol` tags
    ([populate_overrides]) when this is called. *)
let tex_loss (e : expr) : Declared.katex_loss list =
  let found = ref [] in
  let add (l : Declared.katex_loss) =
    if not (List.mem l !found) then found := l :: !found in
  let number f =
    match float_of_string_opt (fmt_num f) with
    | Some g when g = f -> ()
    | _ -> add LNumberRounded in
  let named n = if Hashtbl.mem overrides n then add LSymbolOverride in
  let is_cmp = function
    | Eq | Neq | Lt | Gt | Le | Ge -> true
    | Add | Sub | Mul | Div | Pow -> false in
  (* A product as [tex] reads it back from its one fraction: the numerator
     factors multiplied left to right, over the denominator factors
     multiplied left to right. *)
  let chain = function
    | [] -> EConst 1.0
    | x :: xs -> List.fold_left (fun acc y -> EBinOp (Mul, acc, y)) x xs in
  let as_rendered num den =
    if den = [] then chain num else EBinOp (Div, chain num, chain den) in
  let negative = function
    | EConst f | EUnit (f, _) -> f < 0.0
    | _ -> false in
  (* Is [e], rendered without parentheses of its own, misread in [slot]? [tex]
     parenthesises a sum or difference wherever it is a factor, the body of a
     sum, a base or a negated operand, and a product with no denominator where
     it is a base or a negated operand; nothing else. *)
  let misread slot e =
    match slot, e with
    | Whole, _ -> false
    | _, EBinOp (op, _, _) when is_cmp op -> true
    | (Factor | LastFactor), _ when negative e -> true
    | (Factor | LastFactor), EUnOp (Neg, _) -> true
    (* A sum runs to the end of its product: only what follows it is
       ambiguous. *)
    | Factor, (EUnOp (Total, _) | ESum _ | ESumStages _) -> true
    | AddRight, EBinOp ((Add | Sub), _, _) -> true
    | PowBase, (EIdent _ | EIndex _ | EFuncCall _ | EBinOp ((Add | Sub), _, _)) ->
      false
    | PowBase, (EConst _ | EUnit _) -> negative e
    | PowBase, EUnOp ((Log | Sqrt | Abs | Floor | Ceil | Sin | Cos | Tanh), _) ->
      false
    | PowBase, EBinOp ((Mul | Div), _, _) -> snd (flatten_product e) <> []
    | PowBase, _ -> true
    | _ -> false
  in
  let rec go slot e =
    if misread slot e then add LGroupingChanged;
    match e with
    | EConst f -> number f
    | EUnit (f, _) -> add LUnitDropped; number f
    | EIdent (n, loc) ->
      (* A quoted string parses to a name with no location (parser.mly). *)
      if loc = dummy_loc then add LStringAsName;
      named n
    | EIndex (n, items, _) ->
      named n;
      List.iter (function
        | IPosn e | IStage e -> go Whole e
        | INamed (_, e) -> add LIndexDimDropped; go Whole e) items
    | (ESum (_, _, _, body, _) | ESumStages (_, _, body, _)) -> add LSumRangeDropped; go SumBody body
    | EBinOp ((Mul | Div), _, _) ->
      let num, den = flatten_product e in
      if e <> as_rendered num den then add LGroupingChanged;
      let factors fs =
        let last = List.length fs - 1 in
        List.iteri (fun i f -> go (if i = last then LastFactor else Factor) f) fs in
      factors num; factors den
    | EBinOp (Pow, l, r) -> go PowBase l; go Whole r
    | EBinOp ((Add | Sub), l, r) -> go AddLeft l; go AddRight r
    | EBinOp ((Eq | Neq | Lt | Gt | Le | Ge), l, r) -> go CmpArg l; go CmpArg r
    | EUnOp (Neg, a) -> go NegArg a
    | EUnOp (Total, a) -> go SumBody a
    | EUnOp ((Exp | Log | Sqrt | Abs | Floor | Ceil | Sin | Cos | Tanh), a) ->
      go Whole a
    | ECond (p, a, b) -> go Whole p; go Whole a; go Whole b
    | EFuncCall (_, args) ->
      if List.exists (fun (k, _) -> k <> "") args then add LArgNamesDropped;
      List.iter (fun (_, a) -> go Whole a) args
    | EList _ | ERange _ | EObsAccess _ | ERunMember _ -> add LPlaceholder
  in
  go Whole e;
  List.sort compare !found

(* ── Partial expansion (`--expand dim`) ─────────────────────────────────────── *)

(* Substitute a binder variable with a concrete level throughout an expression —
   the one operation that turns `X[a]` into `X[child]`. Reused to enumerate a
   dimension the reader asked to spell out, while leaving other dimensions
   symbolic. *)
let rec subst (v : string) (level : string) (e : expr) : expr =
  match e with
  | EIdent (n, loc) when n = v -> EIdent (level, loc)
  | EIndex (n, items, loc) -> EIndex (n, List.map (subst_item v level) items, loc)
  | EBinOp (op, l, r) -> EBinOp (op, subst v level l, subst v level r)
  | EUnOp (op, a) -> EUnOp (op, subst v level a)
  | ESum (sv, dim, g, body, l) -> if sv = v then e else ESum (sv, dim, g, subst v level body, l)
  | ESumStages (sv, c, body, l) ->
    if sv = v then e else ESumStages (sv, c, subst v level body, l)
  | ECond (p, a, b) -> ECond (subst v level p, subst v level a, subst v level b)
  | EFuncCall (f, args) -> EFuncCall (f, List.map (fun (k, e) -> (k, subst v level e)) args)
  | EList es -> EList (List.map (subst v level) es)
  | ERange (a, b) -> ERange (subst v level a, subst v level b)
  | EConst _ | EUnit _ | EIdent _ | EObsAccess _ | ERunMember _ -> e

and subst_item v level = function
  | IPosn e -> IPosn (subst v level e)
  | INamed (d, e) -> INamed (d, subst v level e)
  | IStage e -> IStage (subst v level e)

let subst_ref v level ((n, items) : stoich_ref) : stoich_ref =
  (n, List.map (subst_item v level) items)

(* Expand every binder over a dimension the reader requested (dim -> levels),
   cartesian over multiple such binders; binders over other dimensions stay. *)
let expand_transition (expand : (string * string list) list) (t : transition_decl) : transition_decl list =
  let to_expand, keep =
    List.partition (function IBind (_, d) -> List.mem_assoc d expand | _ -> false) t.trindices
  in
  let apply v level (t : transition_decl) : transition_decl =
    { t with
      trsrc = List.map (subst_ref v level) t.trsrc;
      trdst =
        (match t.trdst with
         | DstSum refs -> DstSum (List.map (subst_ref v level) refs)
         | DstBranch bs -> DstBranch (List.map (fun (r, w) -> (subst_ref v level r, subst v level w)) bs));
      trdyn =
        (match t.trdyn with
         | Rate e -> Rate (subst v level e)
         | Via (l, args) -> Via (l, List.map (fun (k, e) -> (k, subst v level e)) args)) }
  in
  let rec go binders t =
    match binders with
    | [] -> [ t ]
    | IBind (v, d) :: rest ->
      List.concat_map (fun level -> go rest (apply v level t)) (List.assoc d expand)
    | _ :: rest -> go rest t
  in
  List.map (fun t -> { t with trindices = keep }) (go to_expand t)

(* ── Transitions ────────────────────────────────────────────────────────────── *)

let comp_ref ((name, items) : stoich_ref) : string = comp_sym name (index_tex items)

let rate_tex (d : trans_dynamics) : string =
  match d with
  | Rate e -> tex e
  | Via (law, _) -> Printf.sprintf "\\text{via } \\mathrm{%s}" (escape law)

(* The three renderable parts of a transition — reactants, products, rate —
   kept separate so a web consumer can lay them out as a reaction table, while
   the document assembles them into the \xrightarrow arrow. *)
let reaction_parts (t : transition_decl) : string * string * string =
  let lhs = String.concat " + " (List.map comp_ref t.trsrc) in
  let rhs =
    match t.trdst with
    | DstSum refs -> String.concat " + " (List.map comp_ref refs)
    | DstBranch bs ->
      String.concat ",\\ "
        (List.map (fun (r, w) -> Printf.sprintf "%s\\,(%s)" (comp_ref r) (tex w)) bs)
  in
  ( (if lhs = "" then "\\varnothing" else lhs),
    (if rhs = "" then "\\varnothing" else rhs),
    rate_tex t.trdyn )

let reaction (t : transition_decl) : string =
  let reactants, products, rate = reaction_parts t in
  Printf.sprintf "%s &\\xrightarrow{\\; %s \\;} %s" reactants rate products

(* ── Derived dynamics (assembled from stoichiometry, kept indexed) ──────────── *)

let transitions_of = List.concat_map (function DTransitions ts -> ts | _ -> [])
let compartment_items_of = List.concat_map (function DCompartments cs -> cs | _ -> [])
let compartments_of decls =
  List.filter_map (function CompSimulated c -> Some c | CompDerived _ -> None)
    (compartment_items_of decls)
let derived_compartments_of decls =
  List.filter_map (function CompDerived dc -> Some dc | CompSimulated _ -> None)
    (compartment_items_of decls)
let lets_of = List.filter_map (function DLet l -> Some l | _ -> None)
let dims_of = List.concat_map (function DDimensions ds -> ds | _ -> [])

let dst_refs = function DstSum refs -> refs | DstBranch bs -> List.map fst bs

(* Distinct compartment instances (base + rendered index) referenced by the
   transitions, in first-occurrence order. Symbolic mode gives one per family
   (X[a]); under --expand, one per enumerated cell (X[child], X[adult]). Deduped
   by (base, rendered index) so source locations never split an instance. *)
let comp_instances (transitions : transition_decl list) (comps : compartment_decl list) : stoich_ref list =
  let names = List.map (fun (c : compartment_decl) -> c.cname) comps in
  let seen = Hashtbl.create 16 in
  List.concat_map (fun t -> t.trsrc @ dst_refs t.trdst) transitions
  |> List.filter_map (fun ((n, items) as r) ->
         if not (List.mem n names) then None
         else
           let key = n ^ "|" ^ index_tex items in
           if Hashtbl.mem seen key then None else (Hashtbl.add seen key (); Some r))

(* The signed terms one transition contributes to the derivative of the
   instance [matches] selects, as (gained?, magnitude), following the
   stoichiometry the expander emits for it, except in the one case below.

   A plain destination changes the instance by its net count: the number of
   times it appears among the destinations less the number among the sources.
   So a catalyst (`S + I --> S + I`) contributes nothing, and `S + I --> I + I`
   contributes one rate to I. A split destination `{ A : w_1, B : w_2 }` is one
   transition per branch at rate `w_k * rate`, each consuming the sources, so
   branch k changes the instance by its own net count times `w_k * rate`. When
   every weight is a number and the instance changes by the same count in every
   branch (a source that no branch returns to), the branches are one term with
   the sum of the weights as its factor, which a split whose weights sum to one
   drops. Otherwise each branch is its own term: the weights need not sum to
   one, and a symbolic sum such as `p + (1 - p)` is not simplified.

   One case is not handled: a staged residence (`via`) is read as
   written, not as its expansion into stage compartments, and the destinations
   a `via hyper_erlang` gives per branch (`branch(..., to = D)`) live in the
   law's arguments, not in [trdst]. Such a transition is counted here as a
   consumption of its source only, so those destinations get no gain term (and
   no equation, if nothing else reaches them). *)
let ode_terms (matches : stoich_ref -> bool) (t : transition_decl) : (bool * string) list =
  let count refs = List.length (List.filter matches refs) in
  let n_src = count t.trsrc in
  (* [factor] multiplies the rate; [None] is a factor of one. *)
  let magnitude (factor : expr option) =
    match (factor, t.trdyn) with
    | None, d -> rate_tex d
    | Some f, Rate e -> tex (EBinOp (Mul, f, e))
    | Some f, (Via _ as d) -> tex ~prec:7 f ^ "\\," ^ rate_tex d
  in
  let term net (weight : expr option) =
    if net = 0 then None
    else
      let n = abs net in
      let factor =
        match weight with
        | None -> if n = 1 then None else Some (EConst (float_of_int n))
        | Some w -> if n = 1 then Some w else Some (EBinOp (Mul, EConst (float_of_int n), w))
      in
      Some (net > 0, magnitude factor)
  in
  match t.trdst with
  | DstSum refs -> Option.to_list (term (count refs - n_src) None)
  | DstBranch bs ->
    let nets = List.map (fun (r, _) -> (if matches r then 1 else 0) - n_src) bs in
    let numeric = List.filter_map (function (_, EConst w) -> Some w | _ -> None) bs in
    (match nets with
     | k :: rest
       when List.for_all (( = ) k) rest && List.length numeric = List.length bs ->
       let total = List.fold_left ( +. ) 0.0 numeric in
       if Float.abs (total -. 1.0) <= 1e-12 then Option.to_list (term k None)
       else Option.to_list (term k (Some (EConst total)))
     | _ -> List.filter_map Fun.id (List.map2 (fun net (_, w) -> term net (Some w)) nets bs))

(* One line \dot{X}_i = <signed rates> for a compartment instance, over every
   transition that changes exactly that instance ({!ode_terms}), split into its
   LHS (`\dot{X}_i`) and signed-rate RHS, plus the compartment base name — so
   the document assembles the aligned `\dot{X}_i &= …` while the web shape keys
   each equation by its state. *)
let derived_ode_parts (transitions : transition_decl list) ((base, items) : stoich_ref) :
    string * string * string =
  let idx_str = index_tex items in
  let matches (n, its) = n = base && index_tex its = idx_str in
  let terms = List.concat_map (ode_terms matches) transitions in
  let bt, isubs = sym_parts base in
  let dot =
    Printf.sprintf "\\dot{%s}%s" bt (subs_join (isubs @ if idx_str = "" then [] else [ idx_str ]))
  in
  let rhs =
    match terms with
    | [] -> "0"
    | _ ->
      String.concat " "
        (List.mapi
           (fun i (plus, r) ->
             if i = 0 then if plus then r else "-" ^ r
             else if plus then "+ " ^ r
             else "- " ^ r)
           terms)
  in
  (base, dot, rhs)

let derived_ode (transitions : transition_decl list) (inst : stoich_ref) : string =
  let _, dot, rhs = derived_ode_parts transitions inst in
  Printf.sprintf "%s &= %s" dot rhs

(* ── Document ───────────────────────────────────────────────────────────────── *)

(* Harvest `#' @symbol …` blocks off compartments, parameters and `let`
   definitions into the override table, so the modeler controls the symbol where
   the auto-heuristic would guess (a FOI written \Lambda, a rate written
   \beta_h).

   A `let` is the site where the heuristic guesses worst: the name is chosen for
   code (`foi_h`, `Ntot`) while the paper spells it `\Lambda_h`, `N`. The symbol
   propagates everywhere the name renders, not just the definition's own
   left-hand side, because every name is rendered through `sym_parts`. *)
let populate_overrides (decls : declaration list) : unit =
  Hashtbl.clear overrides;
  let add name = function Some { d_symbol = Some s; _ } -> Hashtbl.replace overrides name s | _ -> () in
  List.iter
    (function
      | DCompartments items ->
        List.iter (function
          | CompSimulated (c : compartment_decl) -> add c.cname c.cdoc
          | CompDerived (dc : derived_compartment_decl) -> add dc.dcname dc.dcdoc) items
      | DParameters ps ->
        List.iter
          (function PScalar { pname; pdoc; _ } | PIndexed { pname; pdoc; _ } -> add pname pdoc)
          ps
      | DLet lb -> add lb.lname lb.ldoc
      | _ -> ())
    decls

(* ── Structured render: one record, two projections ────────────────────────── *)

(** A parameter as the rendering lists it: its camdl name [rp_name], its
    LaTeX symbol [rp_symbol], and the text of its [#'] block, if any. *)
type r_param = { rp_name : string; rp_symbol : string; rp_desc : string option }

(** A transition as a row of a reaction table: its name, its sources and
    its destinations as LaTeX joined by [+] (or [\varnothing] for none),
    and its rate as LaTeX. A branching destination lists each destination
    with its weight in parentheses. *)
type r_transition = { rt_name : string; rt_reactants : string; rt_products : string; rt_rate : string }

(** A [let] definition: its name, its left-hand side as LaTeX with its
    index variables as a subscript, and its body as LaTeX. *)
type r_definition = { rd_name : string; rd_lhs : string; rd_body : string }

(** One derived equation: the base name of the compartment, the left-hand
    side [\dot{X}_a], and the signed sum of the rates that change it, or
    [0]. *)
type r_dynamics = { ry_state : string; ry_lhs : string; ry_rhs : string }

(** The model rendered to LaTeX, by section, with every equation its own
    string that KaTeX can render. {!to_document} assembles it into a
    standalone [.tex] file, and {!to_json} into the JSON that
    [camdlc render --format json] prints. *)
type rendered_model = {
  rm_name : string;                       (** The model's name, from its file name. *)
  rm_doc : model_doc option;              (** The model's own [#'] block, at the head of the file. *)
  rm_mode : string;                       (** ["indexed"], or ["expanded over "] and the expanded dimensions. *)
  rm_states : string list;                (** The compartment names, as declared (simulated and derived). *)
  rm_derived_states : string list;        (** The subset of [rm_states] declared [: derived = ...]. *)
  rm_dims : (string * string list) list;  (** Each dimension whose levels the model lists, with its levels in order; a dimension read from a file is left out. *)
  rm_params : r_param list;               (** The parameters, in declaration order. *)
  rm_definitions : r_definition list;     (** The [let] definitions, in declaration order. *)
  rm_transitions : r_transition list;     (** One per transition, or one per combination of levels of the expanded dimensions. *)
  rm_dynamics : r_dynamics list;          (** One per simulated compartment instance a transition reads or writes, followed by algebraic equations for derived compartments. *)
}

let param_entry = function
  | PScalar { pname; pdoc; _ } | PIndexed { pname; pdoc; _ } ->
    { rp_name = pname;
      rp_symbol = sym pname;
      rp_desc = (match pdoc with Some { d_text; _ } -> d_text | None -> None) }

let render_model ?(name = "model") ?(expand = []) (decls : declaration list) : rendered_model =
  populate_overrides decls;
  let dims = dims_of decls in
  let lets = lets_of decls in
  let comps = compartments_of decls in
  let derived_comps = derived_compartments_of decls in
  let all_comp_items = compartment_items_of decls in
  let expand_levels =
    List.filter_map
      (fun (de : dimensions_entry) ->
        match de.desrc with
        | DInline levels when List.mem de.dename expand -> Some (de.dename, levels)
        | DInlineItems items when List.mem de.dename expand ->
          Some (de.dename, Domain_registry.expand_dim_items_best_effort items)
        | _ -> None)
      dims
  in
  let transitions =
    let raw = transitions_of decls in
    if expand_levels = [] then raw else List.concat_map (expand_transition expand_levels) raw
  in
  let mode =
    if expand_levels = [] then "indexed"
    else "expanded over " ^ String.concat ", " (List.map fst expand_levels)
  in
  let binder_var = function IBind (v, _) | IConsec (v, _, _) -> v | IComp v | IStages (v, _) -> v in
  {
    rm_name = name;
    rm_doc = List.fold_left
        (fun acc d -> match d with DModelDoc doc -> Some doc | _ -> acc) None decls;
    rm_mode = mode;
    rm_states = List.map (function
      | CompSimulated (c : compartment_decl) -> c.cname
      | CompDerived (dc : derived_compartment_decl) -> dc.dcname) all_comp_items;
    rm_derived_states = List.map (fun (dc : derived_compartment_decl) -> dc.dcname) derived_comps;
    rm_dims =
      List.filter_map
        (fun (de : dimensions_entry) ->
          match de.desrc with
          | DInline levels -> Some (de.dename, levels)
          | DInlineItems items -> Some (de.dename, Domain_registry.expand_dim_items_best_effort items)
          | DRead _ -> None)
        dims;
    rm_params = List.concat_map (function DParameters ps -> List.map param_entry ps | _ -> []) decls;
    rm_definitions =
      List.map
        (fun (l : let_binding) ->
          let idx = String.concat "," (List.map binder_var l.lindices) in
          { rd_name = l.lname; rd_lhs = comp_sym l.lname idx; rd_body = tex l.lbody })
        lets;
    rm_transitions =
      List.map
        (fun (t : transition_decl) ->
          let reactants, products, rate = reaction_parts t in
          { rt_name = t.trname; rt_reactants = reactants; rt_products = products; rt_rate = rate })
        transitions;
    rm_dynamics =
      List.map
        (fun inst ->
          let state, lhs, rhs = derived_ode_parts transitions inst in
          { ry_state = state; ry_lhs = lhs; ry_rhs = rhs })
        (comp_instances transitions comps)
      @ List.map
          (fun (dc : derived_compartment_decl) ->
            { ry_state = dc.dcname;
              ry_lhs = Printf.sprintf "%s(t)" (sym dc.dcname);
              ry_rhs = tex dc.dcexpr })
          derived_comps;
  }

let to_document (rm : rendered_model) : string =
  let buf = Buffer.create 4096 in
  let p fmt = Printf.ksprintf (Buffer.add_string buf) fmt in
  p "\\documentclass[12pt]{article}\n";
  p "\\usepackage[utf8]{inputenc}\n\\usepackage{amsmath,amssymb}\n";
  p "\\usepackage[margin=1in]{geometry}\n\\pagestyle{empty}\n";
  p "\\begin{document}\n";
  p "\\begin{center}\\Large\\textbf{Model: \\texttt{%s}}\\end{center}\n\\vspace{0.5em}\n\n" (escape rm.rm_name);
  (* The model's own `#'` block: what this model is, before any of its
     mathematics. Prose paragraphs first, then each structured tag in file
     order (`@ref` in smaller type). *)
  (match rm.rm_doc with
   | Some { md_text; md_tags } ->
     (match md_text with
      | Some t ->
        List.iter (fun line ->
          if line <> "" then p "\\noindent %s\\par\n" (escape_prose line))
          (String.split_on_char '\n' t);
        p "\\medskip\n\n"
      | None -> ());
     if md_tags <> [] then begin
       List.iter (fun (k, v) ->
         let vals = match v with TagOne s -> [ s ] | TagMany ss -> ss in
         List.iter (fun s ->
           if k = "ref" then
             p "\\noindent\\small %s\\normalsize\\par\\medskip\n\n" (escape_prose s)
           else
             let line = if s = "" then "@" ^ k else Printf.sprintf "@%s %s" k s in
             p "\\noindent %s\\par\n" (escape_prose line))
           vals)
         md_tags;
       p "\\medskip\n\n"
     end
   | None -> ());
  List.iter
    (fun (name, levels) ->
      p "\\noindent\\textbf{Dimension} $\\mathrm{%s} = \\{%s\\}$.\\par\\medskip\n" (escape name)
        (String.concat ",\\ " (List.map (fun l -> "\\text{" ^ l ^ "}") levels)))
    rm.rm_dims;
  if rm.rm_definitions <> [] then begin
    p "\\noindent\\textbf{Definitions}\n\\begin{align*}\n";
    p "%s\n"
      (String.concat " \\\\\n"
         (List.map (fun d -> Printf.sprintf "%s &= %s" d.rd_lhs d.rd_body) rm.rm_definitions));
    p "\\end{align*}\n\n"
  end;
  p "\\noindent\\textbf{Transitions}\n\\begin{align*}\n";
  p "%s\n"
    (String.concat " \\\\\n"
       (List.map
          (fun t -> Printf.sprintf "%s &\\xrightarrow{\\; %s \\;} %s" t.rt_reactants t.rt_rate t.rt_products)
          rm.rm_transitions));
  p "\\end{align*}\n\n";
  p "\\noindent\\textbf{Derived dynamics} \\; \\small(%s; assembled from stoichiometry)\\normalsize\n" rm.rm_mode;
  p "\\begin{align*}\n";
  p "%s\n"
    (String.concat " \\\\\n"
       (List.map (fun d -> Printf.sprintf "%s &= %s" d.ry_lhs d.ry_rhs) rm.rm_dynamics));
  p "\\end{align*}\n";
  if rm.rm_derived_states <> [] then
    p "\\noindent\\small\\emph{Note: derived compartment%s %s %s determined algebraically by the formula above and also absorb%s unlabelled exits and exogenous population changes.}\\normalsize\\par\n"
      (if List.length rm.rm_derived_states = 1 then "" else "s")
      (String.concat ", " (List.map (fun s -> Printf.sprintf "$%s$" (sym s)) rm.rm_derived_states))
      (if List.length rm.rm_derived_states = 1 then "is" else "are")
      (if List.length rm.rm_derived_states = 1 then "s" else "");
  p "\\end{document}\n";
  Buffer.contents buf

(* The web/display shape a KaTeX consumer renders — every math string is a
   standalone expression; transitions are split into parts for a reaction table. *)
let to_json (rm : rendered_model) : string =
  let str s : Yojson.Safe.t = `String s in
  let opt_desc = function Some d -> [ ("description", str d) ] | None -> [] in
  (* The model's own `#'` block, keyed exactly as in the IR envelope's
     `docs.model` (`text` / `tags`) so a consumer reads one shape from either
     source. Absent when the file opens with no `#'` block. *)
  let tag_value_json = function
    | TagOne s   -> str s
    | TagMany ss -> `List (List.map str ss)
  in
  let doc_field = match rm.rm_doc with
    | None -> []
    | Some { md_text; md_tags } ->
      let fields =
        (match md_text with None -> [] | Some t -> [ ("text", str t) ]) @
        (if md_tags = [] then []
         else [ ("tags", `Assoc (List.map (fun (k, v) -> (k, tag_value_json v)) md_tags)) ])
      in
      match fields with
      | []  -> []
      | kvs -> [ ("doc", `Assoc kvs) ]
  in
  let j : Yojson.Safe.t =
    `Assoc
      ([ ("model", str rm.rm_name) ] @ doc_field @
      [ ("mode", str rm.rm_mode);
        ("states", `List (List.map str rm.rm_states)); ]
      @ (if rm.rm_derived_states = [] then []
         else [ ("derived_states", `List (List.map str rm.rm_derived_states)) ])
      @ [
        ( "dimensions",
          `List
            (List.map
               (fun (n, ls) -> `Assoc [ ("name", str n); ("levels", `List (List.map str ls)) ])
               rm.rm_dims) );
        ( "parameters",
          `List
            (List.map
               (fun p -> `Assoc ([ ("name", str p.rp_name); ("symbol", str p.rp_symbol) ] @ opt_desc p.rp_desc))
               rm.rm_params) );
        ( "definitions",
          `List
            (List.map
               (fun d -> `Assoc [ ("name", str d.rd_name); ("tex", str (d.rd_lhs ^ " = " ^ d.rd_body)) ])
               rm.rm_definitions) );
        ( "transitions",
          `List
            (List.map
               (fun t ->
                 `Assoc
                   [ ("name", str t.rt_name);
                     ("reactants", str t.rt_reactants);
                     ("products", str t.rt_products);
                     ("rate", str t.rt_rate) ])
               rm.rm_transitions) );
        ( "dynamics",
          `List
            (List.map
               (fun d -> `Assoc [ ("state", str d.ry_state); ("tex", str (d.ry_lhs ^ " = " ^ d.ry_rhs)) ])
               rm.rm_dynamics) );
      ])
  in
  Yojson.Safe.pretty_to_string j

let of_model ?(name = "model") ?(expand = []) (decls : declaration list) : string =
  to_document (render_model ~name ~expand decls)

(* ── Structured render: the compartmental flow graph (model.graph.json) ──────
   The id-based sibling of `to_json`'s LaTeX transitions: a structured node/edge
   graph a viewer can lay out as a compartmental flow diagram. Like the rest of
   this module it is a pure projection of the pre-expansion `Ast` — base
   compartments are the nodes, dimensions are the plates, transitions are the
   edges — so a stratified model stays compact (one edge per transition family,
   not one per stratum). *)

(** A node of the flow graph: a base compartment, by its camdl name, its
    LaTeX symbol, and its kind (["integer"], ["real"], or ["derived"]). *)
type g_node    = { gn_id : string; gn_label : string; gn_kind : string }

(** A plate of the flow graph: a dimension and its levels, empty when the
    levels are read from a file. *)
type g_plate   = { gp_name : string; gp_levels : string list }

(** An edge of the flow graph: one transition between base compartments, or
    one source-destination pair of a transition with several. [ge_id] is
    the transition's name, or for a transition that fans out
    [name__source__destination], with [src] or [sink] for a missing end.
    [ge_from] and [ge_to] are written names: for a transition over
    [c in compartments] they are the variable [c], which stands for every
    node. *)
type g_edge    = {
  ge_id         : string;          (** Unique among the edges; see above. *)
  ge_from       : string option;   (** [None] for an inflow from outside the model, such as births. *)
  ge_to         : string option;   (** [None] for an outflow from the model, such as deaths. *)
  ge_rate       : string;          (** The rate as KaTeX, as in the reaction table, multiplied by the branch's weight when the edge is one branch of several. *)
  ge_advances   : string option;   (** The plate a [consecutive(dim)] binder steps along, such as [age] for ageing. *)
  ge_reads_pool : bool;            (** The rate reads an aggregate over a dimension: a [sum], directly or through [let] definitions. *)
}

(** One aggregate an edge's rate reads: the edge's id, the aggregate (the
    name of the [let] definition that sums, or ["sum"] for a sum written in
    the rate), and the dimensions it sums over. *)
type g_coupling = { gc_edge : string; gc_aggregate : string; gc_over : string list }

(** The compartmental flow graph of a model before expansion, which
    [camdlc render --format graph] prints: base compartments as nodes,
    dimensions as plates, transitions as edges, so a stratified model has
    one edge per transition, not one per stratum. *)
type model_graph = {
  mg_name      : string;            (** The model's name, from its file name. *)
  mg_nodes     : g_node list;       (** One per declared compartment. *)
  mg_plates    : g_plate list;      (** One per declared dimension. *)
  mg_edges     : g_edge list;       (** The edges of every transition, in declaration order. *)
  mg_couplings : g_coupling list;   (** Every aggregate each edge reads. *)
}

let index_item_expr = function IPosn e | INamed (_, e) | IStage e -> e

(* Dimensions summed over by every `sum(i in dim, …)` (ESum) node anywhere in
   [e], without resolving through `let` bindings — nested sums are flattened
   (`sum(a, sum(m, …))` → [a; m]), first-occurrence order, deduped. This is the
   "full-dimension aggregate" predicate the mean-field pool detection is built
   on: a `let` whose body has any ESum is a pool binding. *)
let sum_dims_in (e : expr) : string list =
  let acc = ref [] in
  let add d = if not (List.mem d !acc) then acc := !acc @ [ d ] in
  let rec go = function
    | ESum (_, dim, _, body, _) -> add dim; go body
    | ESumStages (_, _, body, _) -> go body
    | EBinOp (_, l, r) -> go l; go r
    | EUnOp (_, a) -> go a
    | ECond (p, a, b) -> go p; go a; go b
    | EFuncCall (_, args) -> List.iter (fun (_, e) -> go e) args
    | EIndex (_, items, _) -> List.iter (fun it -> go (index_item_expr it)) items
    | EList es -> List.iter go es
    | ERange (a, b) -> go a; go b
    | EConst _ | EUnit _ | EIdent _ | EObsAccess _ | ERunMember _ -> ()
  in
  go e; !acc

(* `let`-binding name → the dimensions its body aggregates over, for every
   binding that is a pool (its body contains a `sum`): a body
   `sum(a in age, I[a])` maps the binding to [age]. *)
let pool_bindings (lets : let_binding list) : (string, string list) Hashtbl.t =
  let tbl = Hashtbl.create 16 in
  List.iter
    (fun (l : let_binding) ->
      match sum_dims_in l.lbody with [] -> () | dims -> Hashtbl.replace tbl l.lname dims)
    lets;
  tbl

let let_body_table (lets : let_binding list) : (string, expr) Hashtbl.t =
  let tbl = Hashtbl.create 16 in
  List.iter (fun (l : let_binding) -> Hashtbl.replace tbl l.lname l.lbody) lets;
  tbl

(* The mean-field couplings a rate expression reads, resolving references
   through *transparent* (non-pool) `let` bindings and terminating at either a
   pool binding (aggregate = the binding's name, e.g. "inf_vil") or an inline
   `sum(…)` in the rate itself (aggregate = "sum"). `over` is the summed
   dimension(s). Deduped. A `where`-restricted sum is still reported (its guard
   is not distinguished). *)
let rate_couplings (pools : (string, string list) Hashtbl.t)
    (lets : (string, expr) Hashtbl.t) (rate : expr) : (string * string list) list =
  let acc = ref [] in
  let add name dims =
    if not (List.mem (name, dims) !acc) then acc := !acc @ [ (name, dims) ]
  in
  let rec go visited (e : expr) =
    match e with
    | ESum _ | ESumStages _ -> add "sum" (sum_dims_in e) (* inline aggregate; sum_dims_in already descends *)
    | EIdent (n, _) ->
      if Hashtbl.mem pools n then add n (Hashtbl.find pools n)
      else if Hashtbl.mem lets n && not (List.mem n visited) then
        go (n :: visited) (Hashtbl.find lets n)
    | EIndex (n, items, _) ->
      (if Hashtbl.mem pools n then add n (Hashtbl.find pools n)
       else if Hashtbl.mem lets n && not (List.mem n visited) then
         go (n :: visited) (Hashtbl.find lets n));
      List.iter (fun it -> go visited (index_item_expr it)) items
    | EBinOp (_, l, r) -> go visited l; go visited r
    | EUnOp (_, a) -> go visited a
    | ECond (p, a, b) -> go visited p; go visited a; go visited b
    | EFuncCall (_, args) -> List.iter (fun (_, e) -> go visited e) args
    | EList es -> List.iter (go visited) es
    | ERange (a, b) -> go visited a; go visited b
    | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> ()
  in
  go [] rate; !acc

(* The plate a transition steps along: the dim of its `consecutive(dim)` binder
   (aging `(a, a_next) in consecutive(age)`, immunity `consecutive(imm)`). *)
let advances_of (t : transition_decl) : string option =
  List.find_map (function IConsec (_, _, dim) -> Some dim | _ -> None) t.trindices

(* Base compartment names of a stoichiometry side, first-occurrence, deduped.
   These are the names *as written*: an ordinary transition yields a
   declared compartment (S_naive), while a transition over `c in compartments`
   moves a compartment-iteration binder (`c[…] --> c[…]`), so `from`/`to`
   there is the iterator variable `c`, which stands for every node.
   We do not net-cancel same-name endpoints: `c[a] --> c[a_next]` is a real
   move along the age plate (a self-loop with `advances=age`), not a no-op. *)
let ref_bases (refs : stoich_ref list) : string list =
  let seen = Hashtbl.create 8 in
  List.filter_map
    (fun (n, _) -> if Hashtbl.mem seen n then None else (Hashtbl.add seen n (); Some n))
    refs

(* The destinations a `via hyper_erlang(branch(..., to = D), ...)` law gives its
   branches, with each branch's share of the flow: a branch's own `to`, else
   the transition's arrow target [arrow]. The last branch has no weight (the
   expander refuses one, E256), and its share is one minus the others'. Empty when the law is not `hyper_erlang`
   or no branch names a `to`: the arrow target is then the whole answer.
   Branches that share a destination are drawn as one edge, with no share. *)
let hyper_branch_dests (t : transition_decl) ~(arrow : string list)
    : (string option * expr option) list =
  match t.trdyn with
  | Rate _ -> []
  | Via (law, _) when law <> "hyper_erlang" -> []
  | Via (_, args) ->
    let branches =
      List.filter_map (function
        | (_, EFuncCall ("branch", kvs)) -> Some kvs
        | _ -> None) args in
    let own_to kvs =
      match List.assoc_opt "to" kvs with
      | Some (EIdent (d, _)) | Some (EIndex (d, _, _)) -> Some d
      | _ -> None in
    if not (List.exists (fun kvs -> own_to kvs <> None) branches) then []
    else begin
      let explicit = List.filter_map (List.assoc_opt "weight") branches in
      let remainder =
        match explicit with
        | [] -> None
        | w :: ws ->
          Some (EBinOp (Sub, EConst 1.0,
                        List.fold_left (fun acc x -> EBinOp (Add, acc, x)) w ws)) in
      let specs =
        List.concat_map (fun kvs ->
          let share = match List.assoc_opt "weight" kvs with
            | Some w -> Some w
            | None -> remainder in
          match own_to kvs with
          | Some d -> [ (Some d, share) ]
          | None -> List.map (fun d -> (Some d, share)) arrow) branches in
      let dests = List.map fst specs in
      let once d = List.length (List.filter (( = ) d) dests) = 1 in
      List.fold_left (fun acc (d, share) ->
        if List.mem_assoc d acc then acc
        else acc @ [ (d, if once d then share else None) ]) [] specs
    end

(* One transition → its edges and their couplings. A single-source, single-
   destination transition is one edge keyed by the transition name; a multi-
   destination (branch or multi-`+` arrow) or multi-source transition fans out
   to one edge per (source, destination) pair with a disambiguated id. *)
let transition_graph (pools : (string, string list) Hashtbl.t)
    (lets : (string, expr) Hashtbl.t) (t : transition_decl) : g_edge list * g_coupling list =
  let advances = advances_of t in
  let base_rate = rate_tex t.trdyn in
  let couplings =
    List.concat_map (rate_couplings pools lets) (trans_dynamics_exprs t.trdyn)
    |> List.fold_left (fun acc c -> if List.mem c acc then acc else acc @ [ c ]) []
  in
  let reads_pool = couplings <> [] in
  let from_opts =
    match ref_bases t.trsrc with [] -> [ None ] | xs -> List.map (fun x -> Some x) xs
  in
  let to_specs =
    match t.trdst with
    | DstSum refs ->
      let arrow = ref_bases refs in
      (match hyper_branch_dests t ~arrow with
       | [] ->
         (match arrow with
          | [] -> [ (None, None) ]
          | xs -> List.map (fun x -> (Some x, None)) xs)
       | specs -> specs)
    | DstBranch bs -> List.map (fun ((n, _), w) -> (Some n, Some w)) bs
  in
  let n_edges = List.length from_opts * List.length to_specs in
  let name_or dflt = function Some s -> s | None -> dflt in
  let edges =
    List.concat_map
      (fun from_opt ->
        List.map
          (fun (to_opt, w) ->
            let id =
              if n_edges = 1 then t.trname
              else
                Printf.sprintf "%s__%s__%s" t.trname (name_or "src" from_opt) (name_or "sink" to_opt)
            in
            let rate =
              match w with
              | None -> base_rate
              (* The share is a factor: a sum or difference (`1 - cfr`) is
                 parenthesised, or the label reads as `1 - (cfr · rate)`. *)
              | Some w -> Printf.sprintf "%s \\cdot %s" (tex ~prec:7 w) base_rate
            in
            { ge_id = id; ge_from = from_opt; ge_to = to_opt; ge_rate = rate;
              ge_advances = advances; ge_reads_pool = reads_pool })
          to_specs)
      from_opts
  in
  let couplings_out =
    List.concat_map
      (fun (e : g_edge) ->
        List.map (fun (agg, over) -> { gc_edge = e.ge_id; gc_aggregate = agg; gc_over = over }) couplings)
      edges
  in
  (edges, couplings_out)

let build_graph ?(name = "model") (decls : declaration list) : model_graph =
  populate_overrides decls;
  let all_comp_items = compartment_items_of decls in
  let dims = dims_of decls in
  let pools = pool_bindings (lets_of decls) in
  let lets = let_body_table (lets_of decls) in
  let per_transition = List.map (transition_graph pools lets) (transitions_of decls) in
  {
    mg_name = name;
    mg_nodes = List.map (function
      | CompSimulated (c : compartment_decl) ->
        let gn_kind = match c.ckind with Integer -> "integer" | Real -> "real" in
        { gn_id = c.cname; gn_label = sym c.cname; gn_kind }
      | CompDerived (dc : derived_compartment_decl) ->
        { gn_id = dc.dcname; gn_label = sym dc.dcname; gn_kind = "derived" }) all_comp_items;
    mg_plates =
      List.map
        (fun (de : dimensions_entry) ->
          match de.desrc with
          | DInline levels -> { gp_name = de.dename; gp_levels = levels }
          | DInlineItems items ->
            { gp_name = de.dename; gp_levels = Domain_registry.expand_dim_items_best_effort items }
          | DRead _ -> { gp_name = de.dename; gp_levels = [] })
        dims;
    mg_edges = List.concat_map fst per_transition;
    mg_couplings = List.concat_map snd per_transition;
  }

(* The flow-graph shape a diagram consumer renders: nodes = base compartments,
   plates = dimensions, edges = transitions (`from`/`to` null ⇒ birth/death),
   couplings = the mean-field pools each edge reads. *)
let to_graph_json (g : model_graph) : string =
  let str s : Yojson.Safe.t = `String s in
  let opt = function Some s -> str s | None -> `Null in
  let j : Yojson.Safe.t =
    `Assoc
      [ ("model", str g.mg_name);
        ("nodes", `List (List.map (fun n -> `Assoc [ ("id", str n.gn_id); ("label", str n.gn_label); ("kind", str n.gn_kind) ]) g.mg_nodes));
        ( "plates",
          `List
            (List.map
               (fun p -> `Assoc [ ("name", str p.gp_name); ("levels", `List (List.map str p.gp_levels)) ])
               g.mg_plates) );
        ( "edges",
          `List
            (List.map
               (fun e ->
                 `Assoc
                   [ ("id", str e.ge_id);
                     ("from", opt e.ge_from);
                     ("to", opt e.ge_to);
                     ("rate", str e.ge_rate);
                     ("advances", opt e.ge_advances);
                     ("reads_pool", `Bool e.ge_reads_pool) ])
               g.mg_edges) );
        ( "couplings",
          `List
            (List.map
               (fun c ->
                 `Assoc
                   [ ("edge", str c.gc_edge);
                     ("aggregate", str c.gc_aggregate);
                     ("over", `List (List.map str c.gc_over)) ])
               g.mg_couplings) );
      ]
  in
  Yojson.Safe.pretty_to_string j

(* ── Subcommand driver: `camdlc render FILE.camdl` ─────────────────────────── *)

let read_file path =
  let ic = open_in_bin path in
  let n = in_channel_length ic in
  let s = really_input_string ic n in
  close_in ic;
  s

let usage_text = {|usage: camdlc render [--format json|document|graph] [--expand DIM[,DIM]] FILE.camdl

Renders a model's mathematics, before stratification is expanded.

  --format document   a standalone LaTeX document (the default; also `latex`, `tex`)
  --format json       the same content as JSON, one KaTeX string per equation
  --format graph      the flow graph (one edge per transition family) as JSON
  --expand DIM[,DIM]  write the listed dimensions out level by level, keeping
                      the others as indices (not used by --format graph)
  --help, -h          print this help
|}

let run ?(validate_decls = fun _ _ -> Ok ()) (args : string list) : unit =
  let expand = ref [] and files = ref [] and format = ref `Document in
  let add_dims s = expand := !expand @ List.filter (( <> ) "") (String.split_on_char ',' s) in
  let set_format = function
    | "json" -> format := `Json
    | "document" | "latex" | "tex" -> format := `Document
    | "graph" -> format := `Graph
    | other ->
      Printf.eprintf "camdlc render: unknown --format '%s' (want json|document|graph)\n" other;
      exit 2
  in
  let rec parse = function
    | [] -> ()
    | "--expand" :: dims :: tl -> add_dims dims; parse tl
    | a :: tl when String.length a >= 9 && String.sub a 0 9 = "--expand=" ->
      add_dims (String.sub a 9 (String.length a - 9)); parse tl
    | ("--help" | "-h") :: _ -> print_string usage_text; exit 0
    | "--format" :: fmt :: tl -> set_format fmt; parse tl
    | a :: tl when String.length a >= 9 && String.sub a 0 9 = "--format=" ->
      set_format (String.sub a 9 (String.length a - 9)); parse tl
    | a :: _ when String.length a > 0 && a.[0] = '-' ->
      Printf.eprintf "camdlc render: unknown flag '%s'\n  run `camdlc render --help` for supported flags\n" a;
      exit 2
    | f :: tl -> files := f :: !files; parse tl
  in
  parse args;
  match List.rev !files with
  | [] ->
    prerr_string usage_text;
    exit 2
  | file :: _ ->
    let src = read_file file in
    let lexbuf = Lexing.from_string src in
    Lexing.set_filename lexbuf file;
    (match try Ok (Parser.file Lexer.token lexbuf) with _ -> Error "parse error" with
     | Error msg ->
       Printf.eprintf "camdlc render: %s in %s\n" msg file;
       exit 1
     | Ok decls ->
       (match validate_decls file decls with
        | Error msg ->
          Printf.eprintf "%s\n" msg;
          exit 1
        | Ok () -> ());
       let name = Filename.remove_extension (Filename.basename file) in
       (* The flow graph is a pre-expansion projection (one edge per transition
          family), so `--expand` — which unfolds strata for the LaTeX views —
          does not apply to it. *)
       print_string
         (match !format with
          | `Json -> to_json (render_model ~name ~expand:!expand decls)
          | `Document -> to_document (render_model ~name ~expand:!expand decls)
          | `Graph -> to_graph_json (build_graph ~name decls)))
