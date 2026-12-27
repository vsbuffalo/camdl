(** The structural check of an expanded model: duplicate names, references
    to names the model does not declare, and combinations of declarations the
    runtime cannot execute.

    {!validate} reads an {!Ir.model} and returns [Ok ()] or every {!error} it
    found, in the order found; it changes nothing. It is the first check the
    compiler runs on the expanded model, and the compile stops after it if it
    reports anything. The compiler turns each error into a diagnostic with a
    code from E500 to E521 and places it at the declaration of the named
    construct or, for a reference to a name that does not exist, at the
    construct that contains the reference ({!site}).

    Almost every check here repeats one the expander makes, with a source
    location, while it builds the model. This module is a self-check of the
    compiler: it catches an expander that has drifted from its own rules,
    before the passes that follow it run. It is not the check for an IR
    the compiler did not build. That is the Rust validation
    ([rust/crates/ir/src/validate.rs]), which the [camdl] CLI runs on every
    model it loads ([load_model], [rust/crates/cli/src/util.rs]) and which is
    the boundary for an IR written by hand or produced by another tool. The
    checks of initial-state laws and intervention targets here mirror its.

    The checks are:

    - no two compartments, transitions or parameters share a name;
    - every name read by a transition rate, an ODE derivative, a likelihood
      argument or an intervention action's expression is a declared
      compartment, parameter, constant, table or forcing, and no such
      expression holds a spline basis function, which only gradient maps may;
    - every compartment named in a stoichiometry, a projection or an action
      target exists, every transition named by a projection exists, and a
      union of flows names no flow twice;
    - a compartment of real kind appears in no stoichiometry and has an ODE
      equation, and no other compartment has one (two equations for one
      compartment are not detected);
    - no transition changes a compartment by zero;
    - a grouped transfer lists at least two pairs, names no source cell
      twice, and moves between cells that are all integer or all real;
    - no shared binding reads a parameter (see {!first_param});
    - no sub-expression made only of literals has a value that is NaN or
      infinite ({!first_non_finite}), in any expression walked for
      references and also in shared bindings, derived projections,
      overdispersion variances, initial conditions and quantities;
    - every initial condition names a compartment, its law suits the
      compartment's kind, no drawn compartment is the balance target, and
      the initial conditions do not read each other in a cycle
      ({!Init_order.topo}).

    Some expressions are not walked for references: initial conditions,
    shared bindings, derived projections, forcing arguments, overdispersion
    variances, quantities and contrasts. A [BindingRef] is not resolved
    either; the Rust runtime resolves binding names when it builds the
    model. Duplicate constants, tables, forcings, observations and bindings
    are left to the expander. *)

open Ir

(** The construct that contains a reference, where a diagnostic about a
    name that does not exist is placed. *)
type site =
  | InTransition  of string   (** A transition, by expanded name. *)
  | InOde         of string   (** The ODE equation of the named compartment. *)
  | InObservation of string   (** An observation stream. *)
  | InIntervention of string  (** An intervention or event. *)
  | InBinding     of string   (** A shared binding (a hoisted [let]), by name. *)
  | InInit        of string   (** The initial condition of the named compartment. *)
  | InQuantity    of string   (** A generated quantity, by name. *)
  | InNoiseDriver of string   (** A shared noise driver, by expanded name. *)
  | InDerivedCompartment of string (** A derived compartment's defining expression, by name. *)

(** One structural defect of an expanded model. The compiler's code for each
    is given in brackets. *)
type error =
  | DuplicateCompartment  of string   (** [E500]. *)
  | DuplicateTransition   of string   (** [E501]. *)
  | DuplicateParameter    of string   (** [E502]. *)
  | DuplicateNoiseDriver  of string   (** [E522]. *)
  | UnknownCompartment    of string * site   (** [E503]. *)
  | UnknownParameter      of string * site   (** [E504]. *)
  | UnknownConstant       of string * site   (** [E518]. *)
  | UnknownTable          of string * site   (** [E505]. *)
  | UnknownTimeFunction   of string * site   (** [E506]: no forcing of that name. *)
  | UnknownNoiseDriver    of string * site   (** [E523]: transition names no declared noise driver. *)
  | ForcingBasisOutsideGradient of string * site
      (** [E519]: a model expression holds a basis function of the named
          forcing, a node only the derivatives autodiff writes may hold. No
          camdl source produces it. *)
  | UnknownTransition     of string * site   (** [E507]: a projection names no transition. *)
  | DuplicateFlowInUnion  of string * site  (** [E514]: a sum or ratio of flows names one flow twice, which would count each of its events twice. *)
  | RealCompartmentInStoichiometry of string * string  (** [E508]: (transition, compartment); a real compartment changes only by its ODE. *)
  | MissingOdeEquation    of string   (** [E509]: a real compartment with no ODE equation. *)
  | OdeForNonRealComp     of string   (** [E510]: an ODE equation for a compartment that is not real, or does not exist. *)
  | ZeroDelta             of string * string  (** [E511]: (transition, compartment) with a change of zero. *)
  | ParamInBinding        of string * string  (** [E512]: (binding, parameter) read by it. *)
  | InitUnknownCompartment of string          (** [E513]: an initial condition for a compartment that does not exist. *)
  | InitDependencyCycle   of string list      (** [E515]: initial conditions that read each other, listed in the order they close the cycle. *)
  | InitLawKindMismatch   of string * string * string
      (** [E516]: (compartment, law family, the kind of compartment the law
          seeds); an integer law on a real compartment or the reverse. *)
  | InitLawOnBalanceTarget of string          (** [E517]: a compartment both drawn from a law and set by the balance, which overwrites the draw. *)
  | MalformedGroupedTransfer of string * string
      (** [E521]: (intervention, what is wrong) for a grouped transfer with
          fewer than two pairs, a repeated source cell, or cells that are
          not all integer or all real. *)
  | MalformedTable of string * string
      (** [E522]: (table, what is wrong) for a table violating IR shape,
          axis-label, offset, scale, default, or lookup-target invariants. *)
  | MalformedSchedule of string * string
      (** [E523]: (intervention, what is wrong) for an [AtUnbound] schedule
          entry targeting a missing, non-list, non-instant, or out-of-range
          table cell. *)
  | MalformedNoiseProcess of string * string
      (** [E526]: (process, what is wrong) for a {!JointGamma} process violating
          output cardinality/order, component uniqueness/consumers, external-table
          nominal axis identity, metadata consistency, or disallowed transitive
          dependencies. *)
  | MalformedReparameterization of string * string
      (** [E537]: (map_name, what is wrong) for a {!reparameterization}
          violating arity, target/coordinate uniqueness, scope bounds,
          constant references, or Jacobian/second-derivative matrix shapes. *)
  | MalformedFlowBindings of string * site
      (** [E538]: an observation's {!projection.FlowBindings} or an
          {!expr.ObsFlowRef} violates structural invariants (empty bindings,
          duplicate binding name, empty flow list, unknown binding reference,
          [ObsFlowRef] outside an observation, or [Projected] when
          [projected = None]). *)
  | NonFiniteConstant of expr * float * site
      (** [E520]: a sub-expression made only of literals whose value is NaN or
          infinite, such as [(0 - 8) ^ 0.5], with that value. The innermost
          such sub-expression is reported, once per expression. *)

let error_to_string = function
  | DuplicateCompartment s -> Printf.sprintf "duplicate compartment: %s" s
  | DuplicateTransition  s -> Printf.sprintf "duplicate transition: %s" s
  | DuplicateParameter   s -> Printf.sprintf "duplicate parameter: %s" s
  | DuplicateNoiseDriver s -> Printf.sprintf "duplicate noise driver: %s" s
  | UnknownCompartment  (s, _) -> Printf.sprintf "unknown compartment: %s" s
  | UnknownParameter    (s, _) -> Printf.sprintf "unknown parameter: %s" s
  | UnknownConstant     (s, _) -> Printf.sprintf "unknown constant: %s" s
  | UnknownTable        (s, _) -> Printf.sprintf "unknown table: %s" s
  | UnknownTimeFunction (s, _) -> Printf.sprintf "unknown time_function: %s" s
  | UnknownNoiseDriver  (s, _) -> Printf.sprintf "unknown noise driver: %s" s
  | ForcingBasisOutsideGradient (s, _) ->
    Printf.sprintf "forcing_basis of '%s' outside a gradient map; only derivative entries may hold it" s
  | UnknownTransition   (s, _) -> Printf.sprintf "unknown transition: %s" s
  | DuplicateFlowInUnion (s, _) ->
    Printf.sprintf
      "flow '%s' appears twice in a cumulative_flow_sum — a union of flows must \
       be disjoint, or every event on it is counted twice" s
  | RealCompartmentInStoichiometry (tr, c) ->
    Printf.sprintf "real compartment '%s' in stoichiometry of '%s'" c tr
  | MissingOdeEquation s -> Printf.sprintf "real compartment '%s' has no ODE equation" s
  | OdeForNonRealComp  s -> Printf.sprintf "ODE equation for non-real compartment '%s'" s
  | ZeroDelta (tr, c)    -> Printf.sprintf "zero delta for '%s' in transition '%s'" c tr
  | ParamInBinding (b, p) ->
    Printf.sprintf "parameter '%s' reachable from hoisted binding '%s'" p b
  | InitUnknownCompartment s ->
    Printf.sprintf "initial condition names unknown compartment: %s" s
  | InitDependencyCycle cyc ->
    Printf.sprintf "initial conditions reference each other in a cycle: %s"
      (String.concat " -> " (cyc @ [List.hd cyc]))
  | InitLawKindMismatch (comp, family, seeds) ->
    Printf.sprintf "initial condition '%s' is drawn from '%s', which seeds %s"
      comp family seeds
  | InitLawOnBalanceTarget comp ->
    Printf.sprintf "initial condition '%s' is drawn from a law but is the balance target"
      comp
  | MalformedGroupedTransfer (iv, what) ->
    Printf.sprintf "grouped transfer of '%s' %s" iv what
  | MalformedTable (tbl, what) ->
    Printf.sprintf "table '%s' %s" tbl what
  | MalformedSchedule (iv, what) ->
    Printf.sprintf "schedule of '%s' %s" iv what
  | MalformedNoiseProcess (proc, what) ->
    Printf.sprintf "noise process '%s' %s" proc what
  | MalformedReparameterization (rp, what) ->
    Printf.sprintf "reparameterization '%s' %s" rp what
  | MalformedFlowBindings (what, _) ->
    Printf.sprintf "malformed observation flow bindings: %s" what
  | NonFiniteConstant (_, v, _) ->
    Printf.sprintf "a sub-expression of literals evaluates to %F" v

module SS = Set.Make(String)

(** The first parameter an expression reads directly, if any.

    A shared binding must read no parameter, because {!Autodiff}
    differentiates a [BindingRef] to zero: a parameter inside a binding would
    silently lose its gradient. The walk does not follow a [BindingRef] (each
    binding is checked on its own, so a parameter read through another
    binding is reported on that one), nor the cells of a table or the
    coefficients of a forcing: a parameter reached only through a table or
    forcing is not found here. *)
let first_param (e : expr) : string option =
  let rec go = function
    | Param p -> Some p
    | Const _ | ConstRef _ | Pop _ | PopSum _ | Time | Dt | TimeFunc _ | ForcingBasis _ | BindingRef _
    | Projected | ObsColumnRef _ | ObsFlowRef _ | ObsAnchor _ | UnitLiteral _ -> None
    | PerEvalRef _ -> failwith "PerEvalRef before LICM (gh#272 compiler invariant)"
    | BinOp b -> (match go b.left with Some _ as r -> r | None -> go b.right)
    | UnOp u  -> go u.arg
    | Cond c  ->
      (match go c.pred with
       | Some _ as r -> r
       | None -> (match go c.then_ with Some _ as r -> r | None -> go c.else_))
    | TableLookup (_, idxs) -> List.find_map go idxs
    | Reduce terms -> List.find_map go terms
    | UncheckedDim u -> go u.inner
  in
  go e

let references_param (e : expr) : bool = first_param e <> None

let uniq_check name_of xs constructor errors =
  let seen = Hashtbl.create 16 in
  List.iter (fun x ->
    let n = name_of x in
    if Hashtbl.mem seen n
    then errors := constructor n :: !errors
    else Hashtbl.add seen n ()
  ) xs;
  let set = Hashtbl.fold (fun k () s -> SS.add k s) seen SS.empty in
  set

(** The value of a binary operation on two numbers, as the runtime evaluator
    computes it for finite operands, or [None] for an operator this check
    does not evaluate (the comparisons, whose value is always finite). *)
let literal_bin_op op a b : float option =
  match op with
  | Add -> Some (a +. b)
  | Sub -> Some (a -. b)
  | Mul -> Some (a *. b)
  | Div -> Some (a /. b)
  | Pow -> Some (a ** b)
  | Min -> Some (Float.min a b)
  | Max -> Some (Float.max a b)
  | Mod -> Some (if b = 0.0 then Float.nan else Float.rem a b)
  | Eq | Neq | Lt | Gt | Le | Ge -> None

let literal_un_op op a : float =
  match op with
  | Neg -> -. a | Exp -> exp a | Log -> log a | Sqrt -> sqrt a
  | Abs -> abs_float a | Floor -> floor a | Ceil -> ceil a
  | Sin -> sin a | Cos -> cos a | Tanh -> tanh a

(** The innermost sub-expression of [e] made only of literals whose value is
    NaN or infinite, with that value, if there is one.

    A literal is a [Const] or a [UnitLiteral]; arithmetic and the elementary
    functions of literals are literal too. A literal whose value is not
    finite, such as [(0 - 8) ^ 0.5] or [1 / 0], is a mistake in the model
    wherever it stands, even in a branch that never runs, and JSON cannot
    carry its value. The first one found, left to right, is returned. *)
let first_non_finite (e : expr) : (expr * float) option =
  let found = ref None in
  (* The value of a literal node, or [None] when it is not literal or its
     value is not finite, so that only the innermost one is kept. *)
  let literal node v =
    if Float.is_finite v then Some v
    else begin
      (if !found = None then found := Some (node, v));
      None
    end
  in
  let rec go node : float option =
    match node with
    | Const v -> literal node v
    | UnitLiteral u -> literal node u.value
    | BinOp b ->
      let l = go b.left in
      let r = go b.right in
      (match l, r with
       | Some a, Some c ->
         (match literal_bin_op b.op a c with Some v -> literal node v | None -> None)
       | _ -> None)
    | UnOp u ->
      (match go u.arg with Some a -> literal node (literal_un_op u.op a) | None -> None)
    | UncheckedDim u -> go u.inner
    | Cond c -> ignore (go c.pred); ignore (go c.then_); ignore (go c.else_); None
    | TableLookup (_, idxs) -> List.iter (fun i -> ignore (go i)) idxs; None
    | Reduce terms -> List.iter (fun t -> ignore (go t)) terms; None
    | Param _ | ConstRef _ | Pop _ | PopSum _ | Time | Dt | TimeFunc _ | ForcingBasis _
    | BindingRef _ | PerEvalRef _ | Projected | ObsColumnRef _ | ObsFlowRef _ | ObsAnchor _ -> None
  in
  ignore (go e);
  !found

(** A quantity's scalar arithmetic as an {!expr}, for {!first_non_finite}:
    a number stays a number, and a reference to a parameter or another
    quantity becomes a non-literal leaf. *)
let rec scalar_as_expr (e : scalar_expr) : expr =
  match e with
  | SConst v -> Const v
  | SParam p -> Param p
  | SQRef _ -> Time
  | SUnOp { op; arg } -> UnOp { op; arg = scalar_as_expr arg }
  | SBinOp { op; left; right } ->
    BinOp { op; left = scalar_as_expr left; right = scalar_as_expr right }
  | SCond { pred; then_; else_ } ->
    Cond { pred = scalar_as_expr pred; then_ = scalar_as_expr then_;
           else_ = scalar_as_expr else_ }

(** Every expression a quantity's body holds: the series, the threshold or
    time of its reduction, or its scalar arithmetic. *)
let quantity_exprs (q : quantity) : expr list =
  match q.q_body with
  | QBDerived s -> [scalar_as_expr s]
  | QBReduced { source; reduce } ->
    let src = match source with QSState e -> [e] | QSObservation _ -> [] in
    let red = match reduce with
      | Some (RValue (VCountAbove c | VCountBelow c))
      | Some (RTime (FirstAbove c | FirstBelow c | LastAbove c | LastBelow c)) -> [c]
      | Some (RValue (VValueAt (ATime t))) -> [t]
      | Some (RValue (VFinal | VMax | VMin | VMean | VValueAt (AObs _)))
      | Some (RTime (TimeOfMax | TimeOfMin)) | Some RIntegral | None -> []
    in
    src @ red

(** Record an E520 error for the first non-finite literal of [e]. *)
let check_finite ~site errors e =
  match first_non_finite e with
  | Some (node, v) -> errors := NonFiniteConstant (node, v, site) :: !errors
  | None -> ()

let check_expr_refs ?(obs_flows : SS.t option) ?(allow_projected = true)
    ~site ~comps ~params ~constants ~tables ~list_tables ~tfs errors e =
  let rec go = function
    | Const _ | UnitLiteral _ | Time | Dt | ObsColumnRef _ | ObsAnchor _ -> ()
    | Projected ->
      if not allow_projected then
        errors := MalformedFlowBindings (
          "`projected` referenced in likelihood of a stream that declares no `projected = ...` expression",
          site) :: !errors
    | ObsFlowRef f ->
      (match obs_flows with
       | None ->
         errors := MalformedFlowBindings (
           Printf.sprintf "observation flow binding '%s' referenced outside an observation stream" f,
           site) :: !errors
       | Some allowed ->
         if not (SS.mem f allowed) then
           errors := MalformedFlowBindings (
             Printf.sprintf "unknown stream-local flow binding '%s'" f,
             site) :: !errors)
    | Param p -> if not (SS.mem p params) then errors := UnknownParameter (p, site) :: !errors
    | ConstRef c -> if not (SS.mem c constants) then errors := UnknownConstant (c, site) :: !errors
    | Pop   c -> if not (SS.mem c comps)  then errors := UnknownCompartment (c, site) :: !errors
    | PopSum cs -> List.iter (fun c -> if not (SS.mem c comps) then errors := UnknownCompartment (c, site) :: !errors) cs
    | BinOp b -> go b.left; go b.right
    | UnOp u  -> go u.arg
    | Cond c  -> go c.pred; go c.then_; go c.else_
    | TimeFunc n ->
      if not (SS.mem n tfs) then errors := UnknownTimeFunction (n, site) :: !errors
    (* Model expressions only (gradients are not walked here). *)
    | ForcingBasis { forcing; _ } -> errors := ForcingBasisOutsideGradient (forcing, site) :: !errors
    | TableLookup (t, idxs) ->
      (if not (SS.mem t tables) then errors := UnknownTable (t, site) :: !errors
       else if SS.mem t list_tables then
         errors := MalformedTable (t, "is a list table and cannot be targeted by TableLookup") :: !errors);
      List.iter go idxs
    | UncheckedDim u -> go u.inner
    | Reduce terms -> List.iter go terms
    | BindingRef _ -> ()   (* leaf; binding name resolution happens at CompiledModel::new *)
    | PerEvalRef _ -> failwith "PerEvalRef before LICM (gh#272 compiler invariant)"
  in
  go e;
  check_finite ~site errors e

let checked_mul a b =
  if a = 0 || b = 0 then Some 0
  else if a > max_int / b then None
  else Some (a * b)

let kind_accepts_value (k : param_kind) (v : float) : bool =
  if not (Float.is_finite v) then false
  else match k with
    | Rate | Positive | Count | Duration -> v >= 0.0
    | Probability -> v >= 0.0 && v <= 1.0
    | Real | Instant -> true

let validate (m : model) : (unit, error list) result =
  let errors = ref [] in

  (* Unique-name checks; the returned name sets are reused by the reference
     checks below. *)
  let comp_names = uniq_check (fun (c: compartment)     -> c.name) m.compartments (fun n -> DuplicateCompartment n) errors in
  let tr_set     = uniq_check (fun (t: transition)      -> t.name) m.transitions  (fun n -> DuplicateTransition  n) errors in
  let params     = uniq_check (fun (p: parameter)       -> p.name) m.parameters   (fun n -> DuplicateParameter   n) errors in
  let all_noise_outputs =
    List.concat_map Ir.noise_process_outputs m.noise_processes in
  let noise_set  = uniq_check (fun n -> n) all_noise_outputs (fun n -> DuplicateNoiseDriver n) errors in

  let real_comps = List.filter_map (fun (c: compartment)     -> if c.kind = Real then Some c.name else None) m.compartments |> SS.of_list in
  let tables     = List.map (fun (t: table)         -> t.name) m.tables        |> SS.of_list in
  let list_tables =
    List.filter_map (fun (t: table) ->
      match t.values with
      | Lists _ | External { ext_cell = CellMany; _ } -> Some t.name
      | Scalars _ | External { ext_cell = CellOne; _ } -> None
    ) m.tables |> SS.of_list
  in
  let tfs        = List.map (fun (f: time_function) -> f.name) m.time_functions |> SS.of_list in

  let constants  = List.map (fun (c : constant) -> c.c_name) m.constants |> SS.of_list in
  let check_expr_r ~site e = check_expr_refs ~site ~comps:comp_names ~params ~constants ~tables ~list_tables ~tfs errors e in

  (* Table structural invariants (mirrors rust/crates/ir/src/validate.rs). *)
  let strat_dims =
    match m.model_structure with
    | Some ms ->
      let h = Hashtbl.create (List.length ms.dimensions) in
      List.iter (fun (d : dimension) -> Hashtbl.replace h d.dim_name d.dim_values) ms.dimensions;
      Some h
    | None -> None
  in
  let table_cell_counts = Hashtbl.create (List.length m.tables) in
  let table_map = Hashtbl.create (List.length m.tables) in
  List.iter (fun (t : table) ->
    Hashtbl.replace table_map t.name t;
    let bad msg = errors := MalformedTable (t.name, msg) :: !errors in
    let seen_labels = Hashtbl.create 8 in
    let axis_labels = List.map (fun a -> a.axis_label) t.axes in
    List.iter (fun (a : table_axis) ->
      if a.axis_label = t.name then
        bad (Printf.sprintf "has axis label '%s' equal to the table's own name" a.axis_label);
      if Hashtbl.mem seen_labels a.axis_label then
        bad (Printf.sprintf "repeats axis label '%s'" a.axis_label)
      else Hashtbl.replace seen_labels a.axis_label ();
      if a.axis_levels = [] then
        bad (Printf.sprintf "axis '%s' has no levels" a.axis_label)
      else begin
        let seen_lv = Hashtbl.create (List.length a.axis_levels) in
        List.iter (fun lv ->
          if Hashtbl.mem seen_lv lv then
            bad (Printf.sprintf "axis '%s' repeats level '%s'" a.axis_label lv)
          else Hashtbl.replace seen_lv lv ()
        ) a.axis_levels;
        (match strat_dims with
         | Some ds ->
           (match Hashtbl.find_opt ds a.axis_dim with
            | Some strat_lv when strat_lv <> a.axis_levels ->
              bad (Printf.sprintf "axis '%s' levels do not match dimension '%s'" a.axis_label a.axis_dim)
            | _ -> ())
         | None -> ())
      end
    ) t.axes;
    let expected_cells =
      List.fold_left (fun acc (a : table_axis) ->
        match acc with
        | None -> None
        | Some prod ->
          let sz = List.length a.axis_levels in
          if sz = 0 then None
          else match checked_mul prod sz with
          | Some p -> Some p
          | None ->
            bad "axis cardinalities overflow cell count";
            None
      ) (Some 1) t.axes
    in
    Option.iter (fun n -> Hashtbl.replace table_cell_counts t.name n) expected_cells;
    match t.values with
    | Scalars vs ->
      (match expected_cells with
       | Some n when List.length vs <> n ->
         bad (Printf.sprintf "has %d scalar values for %d cells" (List.length vs) n)
       | _ -> ())
    | Lists { offsets; values } ->
      let n_vals = List.length values in
      (match offsets with
       | [] -> bad "has empty offsets list"
       | first :: _ ->
         if first <> 0 then
           bad (Printf.sprintf "has offsets[0] = %d (must be 0)" first);
         (match expected_cells with
          | Some n when List.length offsets <> n + 1 ->
            bad (Printf.sprintf "has %d offsets for %d cells (expected %d)" (List.length offsets) n (n + 1))
          | _ -> ());
         let rec check_mono prev = function
           | [] ->
             if prev <> n_vals then
               bad (Printf.sprintf "ends at offset %d but holds %d values" prev n_vals)
           | x :: rest ->
             if x < prev then
               bad (Printf.sprintf "has decreasing offsets (%d followed by %d)" prev x)
             else check_mono x rest
         in
         check_mono first (List.tl offsets))
    | External e ->
      if not (Float.is_finite e.ext_scale) || e.ext_scale <= 0.0 then
        bad (Printf.sprintf "has non-positive or non-finite scale %g" e.ext_scale);
      (match e.ext_default, e.ext_cell with
       | None, _ -> ()
       | Some (DefaultValue v), CellOne ->
         if not (kind_accepts_value t.kind v) then
           bad (Printf.sprintf "has default %g outside the range of kind '%s'" v (param_kind_name t.kind))
         else if not (Float.is_finite (v *. e.ext_scale)) then
           bad (Printf.sprintf "has default %g that overflows after scaling by %g" v e.ext_scale)
       | Some (DefaultValue _), CellMany ->
         bad "has scalar default on a list table"
       | Some DefaultEmptyList, CellOne ->
         bad "has empty-list default on a one-value table"
       | Some DefaultEmptyList, CellMany when t.axes = [] ->
         bad "has empty-list default on a zero-axis list table"
       | Some DefaultEmptyList, CellMany -> ());
      List.iter (fun col ->
        if col = t.name || List.mem col axis_labels then
          bad (Printf.sprintf "ignore list names column '%s' which is read by the table" col)
      ) e.ext_ignore
  ) m.tables;

  (* stoichiometry *)
  List.iter (fun (tr: transition) ->
    List.iter (fun (comp, delta) ->
      if not (SS.mem comp comp_names)
      then errors := UnknownCompartment (comp, InTransition tr.name) :: !errors
      else if SS.mem comp real_comps
      then errors := RealCompartmentInStoichiometry (tr.name, comp) :: !errors;
      if delta = 0
      then errors := ZeroDelta (tr.name, comp) :: !errors
    ) tr.stoichiometry;
    check_expr_r ~site:(InTransition tr.name) tr.rate;
    (match tr.draw_method with
     | DrawOverdispersed { sigma_sq; _ } ->
       check_finite ~site:(InTransition tr.name) errors sigma_sq
     | DrawSharedOverdispersed { driver } ->
       if not (SS.mem driver noise_set) then
         errors := UnknownNoiseDriver (driver, InTransition tr.name) :: !errors
     | DrawPoisson | DrawDeterministic -> ())
  ) m.transitions;

  (* Build lookup map of hoisted bindings + per_eval_bindings for transitive
     dependency checks on JointGamma expressions. *)
  let binding_expr_map = Hashtbl.create (List.length m.bindings + List.length m.per_eval_bindings) in
  List.iter (fun (b : binding) -> Hashtbl.replace binding_expr_map b.bname b.bexpr) m.bindings;
  List.iter (fun (b : binding) -> Hashtbl.replace binding_expr_map b.bname b.bexpr) m.per_eval_bindings;
  let rec first_disallowed_joint_dep visited (e : expr) : string option =
    match e with
    | Const _ | UnitLiteral _ | Param _ | ConstRef _ -> None
    | Pop c -> Some (Printf.sprintf "compartment '%s'" c)
    | PopSum cs -> Some (Printf.sprintf "compartment sum (%s)" (String.concat ", " cs))
    | Time -> Some "simulation time `t`"
    | Dt -> Some "substep `dt`"
    | TimeFunc tf -> Some (Printf.sprintf "forcing '%s'" tf)
    | ForcingBasis { forcing; _ } -> Some (Printf.sprintf "forcing '%s'" forcing)
    | ObsColumnRef col -> Some (Printf.sprintf "observation column '%s'" col)
    | ObsFlowRef f -> Some (Printf.sprintf "observation flow binding '%s'" f)
    | ObsAnchor _ -> Some "observation anchor"
    | Projected -> Some "`projected`"
    | BindingRef b | PerEvalRef b ->
      if SS.mem b visited then None
      else (match Hashtbl.find_opt binding_expr_map b with
        | None -> None
        | Some be -> first_disallowed_joint_dep (SS.add b visited) be)
    | UnOp { arg; _ } -> first_disallowed_joint_dep visited arg
    | UncheckedDim { inner; _ } -> first_disallowed_joint_dep visited inner
    | BinOp { left; right; _ } ->
      (match first_disallowed_joint_dep visited left with
       | Some _ as r -> r
       | None -> first_disallowed_joint_dep visited right)
    | Cond { pred; then_; else_ } ->
      (match first_disallowed_joint_dep visited pred with
       | Some _ as r -> r
       | None ->
         match first_disallowed_joint_dep visited then_ with
         | Some _ as r -> r
         | None -> first_disallowed_joint_dep visited else_)
    | Reduce terms | TableLookup (_, terms) ->
      List.find_map (first_disallowed_joint_dep visited) terms
  in
  let rec cartesian_levels (axes : noise_axis list) : string list list =
    match axes with
    | [] -> [[]]
    | ax :: rest ->
      let tails = cartesian_levels rest in
      List.concat_map (fun lv -> List.map (fun tl -> lv :: tl) tails) ax.na_levels
  in
  let check_axis_valid bad kind (ax : noise_axis) =
    if ax.na_levels = [] then
      bad (Printf.sprintf "%s axis '%s' (dim '%s') has no levels" kind ax.na_label ax.na_dim)
    else begin
      let seen = Hashtbl.create (List.length ax.na_levels) in
      List.iter (fun lv ->
        if Hashtbl.mem seen lv then
          bad (Printf.sprintf "%s axis '%s' repeats level '%s'" kind ax.na_label lv)
        else Hashtbl.replace seen lv ()
      ) ax.na_levels;
      (match strat_dims with
       | Some ds ->
         (match Hashtbl.find_opt ds ax.na_dim with
          | Some strat_lv when strat_lv <> ax.na_levels ->
            bad (Printf.sprintf "%s axis '%s' levels do not match dimension '%s'" kind ax.na_label ax.na_dim)
          | _ -> ())
       | None -> ())
    end
  in
  let check_table_axes_match bad tname (t : table) output_axes component_axis =
    let k = List.length output_axes in
    if List.length t.axes <> k + 1 then
      bad (Printf.sprintf "allocation table '%s' has rank %d (expected %d)"
             tname (List.length t.axes) (k + 1))
    else begin
      let rec check_leading idx oa ta =
        match oa, ta with
        | [], [comp_ta] ->
          (match component_axis with
           | Some cax when comp_ta.axis_dim <> cax.na_dim || comp_ta.axis_levels <> cax.na_levels ->
             bad (Printf.sprintf "allocation table '%s' trailing axis ('%s') does not match component_axis ('%s')"
                    tname comp_ta.axis_dim cax.na_dim)
           | _ -> ())
        | na :: orest, ta1 :: trest ->
          if ta1.axis_dim <> na.na_dim || ta1.axis_levels <> na.na_levels then
            bad (Printf.sprintf "allocation table '%s' axis %d has dimension '%s' (expected '%s' with matching levels)"
                   tname idx ta1.axis_dim na.na_dim);
          check_leading (idx + 1) orest trest
        | _ -> ()
      in
      check_leading 0 output_axes t.axes
    end
  in

  (* noise processes *)
  List.iter (function
    | IndependentGamma { nd_name; nd_sigma_sq; _ } ->
      check_expr_r ~site:(InNoiseDriver nd_name) nd_sigma_sq
    | JointGamma { jg_name; jg_output_axes; jg_outputs; jg_component_axis;
                   jg_source_table; jg_sigma_sq; jg_allocation } ->
      let bad msg = errors := MalformedNoiseProcess (jg_name, msg) :: !errors in
      check_expr_r ~site:(InNoiseDriver jg_name) jg_sigma_sq;
      (match first_disallowed_joint_dep SS.empty jg_sigma_sq with
       | Some what -> bad (Printf.sprintf "intensity depends on %s (only constants and parameters are allowed)" what)
       | None -> ());
      if jg_output_axes = [] then
        bad "has no output_axes"
      else begin
        List.iter (check_axis_valid bad "output") jg_output_axes;
        let all_nonempty = List.for_all (fun a -> a.na_levels <> []) jg_output_axes in
        if all_nonempty then begin
          let expected_outputs =
            List.map (fun combo -> jg_name ^ "_" ^ String.concat "_" combo)
              (cartesian_levels jg_output_axes) in
          if List.length jg_outputs <> List.length expected_outputs then
            bad (Printf.sprintf "has %d outputs (expected %d from output_axes)"
                   (List.length jg_outputs) (List.length expected_outputs))
          else if jg_outputs <> expected_outputs then
            bad "outputs do not match row-major expansion of output_axes"
        end
      end;
      Option.iter (check_axis_valid bad "component") jg_component_axis;
      let n_out = List.length jg_outputs in
      (match jg_allocation with
       | AllocComponents cs ->
         let seen_comp = Hashtbl.create (List.length cs) in
         List.iter (fun (c : gamma_component) ->
           if Hashtbl.mem seen_comp c.gc_name then
             bad (Printf.sprintf "repeats component name '%s'" c.gc_name)
           else Hashtbl.replace seen_comp c.gc_name ();
           check_expr_r ~site:(InNoiseDriver jg_name) c.gc_fraction;
           (match first_disallowed_joint_dep SS.empty c.gc_fraction with
            | Some what ->
              bad (Printf.sprintf "component '%s' fraction depends on %s (only constants and parameters are allowed)"
                     c.gc_name what)
            | None -> ());
           let rec check_consumers prev = function
             | [] -> ()
             | idx :: rest ->
               if idx < 0 || idx >= n_out then
                 bad (Printf.sprintf "component '%s' has out-of-range consumer index %d (n_outputs = %d)"
                        c.gc_name idx n_out)
               else if idx <= prev then
                 bad (Printf.sprintf "component '%s' consumers must be strictly increasing (got %d after %d)"
                        c.gc_name idx prev);
               check_consumers idx rest
           in
           check_consumers (-1) c.gc_consumers
         ) cs;
         (match jg_component_axis with
          | Some cax when List.map (fun (c : gamma_component) -> c.gc_name) cs <> cax.na_levels ->
            bad (Printf.sprintf "component names do not match component_axis '%s' levels" cax.na_dim)
          | _ -> ())
       | AllocExternalTable tname ->
         (match Hashtbl.find_opt table_map tname with
          | None ->
            bad (Printf.sprintf "external allocation references unknown table '%s'" tname)
          | Some t ->
            if t.kind <> Probability then
              bad (Printf.sprintf "external allocation table '%s' has kind '%s' (expected 'probability')"
                     tname (param_kind_name t.kind));
            (match t.values with
             | External { ext_cell = CellOne; _ } | Scalars _ -> ()
             | External { ext_cell = CellMany; _ } | Lists _ ->
               bad (Printf.sprintf "external allocation table '%s' must hold scalar cells, not lists" tname));
            check_table_axes_match bad tname t jg_output_axes jg_component_axis));
      (match jg_source_table with
       | None -> ()
       | Some tname ->
         (match Hashtbl.find_opt table_map tname with
          | None ->
            bad (Printf.sprintf "source_table references unknown table '%s'" tname)
          | Some t ->
            check_table_axes_match bad tname t jg_output_axes jg_component_axis))
  ) m.noise_processes;

  (* ODE equations *)
  let ode_comps = List.map (fun (e: ode_equation) -> e.compartment) m.ode_equations |> SS.of_list in
  SS.iter (fun rc ->
    if not (SS.mem rc ode_comps) then errors := MissingOdeEquation rc :: !errors
  ) real_comps;
  List.iter (fun (eq: ode_equation) ->
    if not (SS.mem eq.compartment real_comps)
    then errors := OdeForNonRealComp eq.compartment :: !errors;
    check_expr_r ~site:(InOde eq.compartment) eq.derivative
  ) m.ode_equations;

  (* observations *)
  List.iter (fun (obs: observation_model) ->
    let here = InObservation obs.name in
    (* Projection reference check: every flow and compartment a projection
       names must exist. A projection of a partly indexed family, such as
       `I[child]` on an `[age, patch]` family, lowers to a name like `I_child`
       that is no compartment. *)
    (match obs.projection with
     | CumulativeFlow tn ->
       if not (SS.mem tn tr_set) then errors := UnknownTransition (tn, here) :: !errors
     | CumulativeFlowSum tns ->
       List.iter (fun tn ->
         if not (SS.mem tn tr_set) then errors := UnknownTransition (tn, here) :: !errors
       ) tns;
       (* The expander checks this where it lowers a union (E342); this
          repeats the check as a self-check. *)
       let seen = Hashtbl.create 8 in
       List.iter (fun tn ->
         if Hashtbl.mem seen tn then
           errors := DuplicateFlowInUnion (tn, here) :: !errors
         else Hashtbl.add seen tn ()) tns
     | FlowRatio { numerator; denominator } ->
       (* Each side is a flow union in its own right: every name must be a
          transition and no side may name one twice. The same flow on both
          sides is the expected shape (`a / (a + b)`) and is not a collision. *)
       List.iter (fun tns ->
         List.iter (fun tn ->
           if not (SS.mem tn tr_set) then errors := UnknownTransition (tn, here) :: !errors
         ) tns;
         let seen = Hashtbl.create 8 in
         List.iter (fun tn ->
           if Hashtbl.mem seen tn then
             errors := DuplicateFlowInUnion (tn, here) :: !errors
           else Hashtbl.add seen tn ()) tns
       ) [numerator; denominator]
     | CurrentPop cn ->
       if not (SS.mem cn comp_names) then errors := UnknownCompartment (cn, here) :: !errors
     | CurrentPopSum cns ->
       List.iter (fun cn ->
         if not (SS.mem cn comp_names) then errors := UnknownCompartment (cn, here) :: !errors
       ) cns
     | DerivedExpr e -> check_finite ~site:here errors e
     | FlowBindings { bindings; projected } ->
       if bindings = [] then
         errors := MalformedFlowBindings ("flow_bindings must declare at least one binding", here) :: !errors;
       let seen_names = Hashtbl.create 8 in
       List.iter (fun (b : obs_flow_binding) ->
         if Hashtbl.mem seen_names b.ofb_name then
           errors := MalformedFlowBindings (
             Printf.sprintf "duplicate stream-local flow binding '%s'" b.ofb_name, here) :: !errors
         else Hashtbl.add seen_names b.ofb_name ();
         if b.ofb_flows = [] then
           errors := MalformedFlowBindings (
             Printf.sprintf "flow binding '%s' names no transitions" b.ofb_name, here) :: !errors;
         let seen_flows = Hashtbl.create 8 in
         List.iter (fun tn ->
           if not (SS.mem tn tr_set) then errors := UnknownTransition (tn, here) :: !errors;
           if Hashtbl.mem seen_flows tn then
             errors := DuplicateFlowInUnion (tn, here) :: !errors
           else Hashtbl.add seen_flows tn ()
         ) b.ofb_flows
       ) bindings;
       let flow_set =
         List.fold_left (fun acc (b : obs_flow_binding) -> SS.add b.ofb_name acc) SS.empty bindings
       in
       Option.iter (fun pe ->
         check_expr_refs ~obs_flows:flow_set ~allow_projected:false ~site:here
           ~comps:comp_names ~params ~constants ~tables ~list_tables ~tfs errors pe
       ) projected);
    (* Every name in every likelihood argument. *)
    let obs_flows, allow_projected = match obs.projection with
      | FlowBindings { bindings; projected } ->
        let set = List.fold_left (fun acc (b : obs_flow_binding) -> SS.add b.ofb_name acc) SS.empty bindings in
        (Some set, Option.is_some projected)
      | _ -> (Some SS.empty, true)
    in
    let chk e =
      check_expr_refs ?obs_flows ~allow_projected ~site:here
        ~comps:comp_names ~params ~constants ~tables ~list_tables ~tfs errors e
    in
    (match obs.likelihood with
     | Poisson      { rate }                    -> chk rate.expr
     | NegBinomial  { mean; dispersion }        -> chk mean.expr; chk dispersion.expr
     | Normal       { mean; sd }                -> chk mean.expr; chk sd.expr
     | Binomial     { n; p }                    -> chk n; chk p.expr
     | BetaBinomial { n; alpha; beta }          -> chk n; chk alpha.expr; chk beta.expr
     | Beta         { mean; concentration }     -> chk mean.expr; chk concentration.expr
     | Bernoulli    { p }                       -> chk p.expr
     | ZeroInflatedNegBinomial { mean; dispersion; pi } ->
       chk mean.expr; chk dispersion.expr; chk pi.expr)
  ) m.observations;

  (* No binding reads a parameter (see [first_param]). The expander hoists
     only parameter-free lets, so this fires only if that rule breaks. *)
  List.iter (fun (b : binding) ->
    (match first_param b.bexpr with
     | Some p -> errors := ParamInBinding (b.bname, p) :: !errors
     | None -> ());
    check_finite ~site:(InBinding b.bname) errors b.bexpr
  ) m.bindings;

  (* Every initial condition names a compartment of the model. The expander
     reports the same mistake with a location (E277). *)
  List.iter (fun (k, spec) ->
    if not (SS.mem k comp_names)
    then errors := InitUnknownCompartment k :: !errors;
    List.iter (check_finite ~site:(InInit k) errors) (init_spec_exprs spec)
  ) m.initial_conditions;

  (* Initial-state law admissibility. The compartment's kind selects which laws
     may seed it, and the `balance { }` target may be seeded by none of them:
     the balance stage overwrites it after every substep, so a draw there is
     discarded. The expander reports both with a location (E344, E345). The
     same two checks are in `rust/crates/ir/src/validate.rs`; nothing but
     review keeps the two copies in agreement. *)
  List.iter (fun (comp, spec) ->
    let real = SS.mem comp real_comps in
    (match spec with
     | Deterministic _ -> ()
     | InitCount _ when real ->
       errors := InitLawKindMismatch
                   (comp, Option.get (init_spec_law_name spec),
                    "an integer compartment") :: !errors
     | InitReal _ when not real && SS.mem comp comp_names ->
       errors := InitLawKindMismatch
                   (comp, Option.get (init_spec_law_name spec),
                    "a real compartment") :: !errors
     | InitCount _ | InitReal _ -> ());
    if init_spec_law_name spec <> None
       && (match m.balance with Some b -> b.balance_target = comp | None -> false)
    then errors := InitLawOnBalanceTarget comp :: !errors
  ) m.initial_conditions;

  (* Initial-condition dependency cycle. An init entry may read another
     compartment's initial value, so the entries are evaluated in topological
     order; `A = B + 1` beside `B = A - 1` has no order to evaluate in and no
     value to report. The IC-gradient inlining ({!Init_order}) assumes the
     entries form a DAG and fails if they do not; the Rust validator makes the
     same check for the runtime. *)
  (match Init_order.topo m.initial_conditions ~bindings:m.bindings with
   | Ok _ -> ()
   | Error cyc -> errors := InitDependencyCycle cyc :: !errors);

  (* Intervention and event action targets. The expander reports an unknown
     target with a location (E265). The same check is `check_target` in
     `rust/crates/ir/src/validate.rs`; nothing but review keeps the two copies
     in agreement. *)
  List.iter (fun (iv : intervention) ->
    let site = InIntervention iv.name in
    (match iv.fire with
     | Scheduled (AtTimesExpr es) ->
       List.iter (check_expr_r ~site) es
     | Scheduled (AtUnbound entries) ->
       List.iter (function
         | SchedTime e -> check_expr_r ~site e
         | SchedList { table; cell } ->
           (match Hashtbl.find_opt table_map table with
            | None ->
              errors := MalformedSchedule (iv.name, Printf.sprintf "references unknown table '%s'" table) :: !errors
            | Some t ->
              let is_list = match t.values with
                | Lists _ | External { ext_cell = CellMany; _ } -> true
                | Scalars _ | External { ext_cell = CellOne; _ } -> false
              in
              if not is_list then
                errors := MalformedSchedule (iv.name, Printf.sprintf "references non-list table '%s'" table) :: !errors
              else if t.kind <> Instant then
                errors := MalformedSchedule (iv.name, Printf.sprintf "references list table '%s' of kind '%s' (expected 'instant')" table (param_kind_name t.kind)) :: !errors;
              (match Hashtbl.find_opt table_cell_counts table with
               | Some n when cell < 0 || cell >= n ->
                 errors := MalformedSchedule (iv.name, Printf.sprintf "references cell %d of table '%s' (has %d cells)" cell table n) :: !errors
               | _ when cell < 0 ->
                 errors := MalformedSchedule (iv.name, Printf.sprintf "references negative cell %d of table '%s'" cell table) :: !errors
               | _ -> ()))) entries
     | Scheduled (AtTimes _ | Recurring _) | Reactive _ -> ());
    let check_target c =
      if not (SS.mem c comp_names)
      then errors := UnknownCompartment (c, site) :: !errors
    in
    List.iter (fun a ->
      match a with
      | FractionTransfer ft -> check_target ft.src; Option.iter check_target ft.dst;
                               check_expr_r ~site ft.fraction
      | AbsoluteTransfer at -> check_target at.src; Option.iter check_target at.dst;
                               check_expr_r ~site at.count
      | GroupedTransfer gt ->
        let malformed what =
          errors := MalformedGroupedTransfer (iv.name, what) :: !errors in
        let sources = List.map fst gt.pairs in
        let dsts = List.filter_map snd gt.pairs in
        let cells = sources @ dsts in
        List.iter check_target cells;
        if List.length gt.pairs < 2 then
          malformed "lists fewer than two (source, destination) pairs";
        (match List.find_opt (fun c ->
           List.length (List.filter (( = ) c) sources) > 1) sources with
         | Some c ->
           malformed (Printf.sprintf "lists the source cell '%s' more than once" c)
         | None -> ());
        let declared = List.filter (fun c -> SS.mem c comp_names) cells in
        if List.exists (fun c -> SS.mem c real_comps) declared
           && List.exists (fun c -> not (SS.mem c real_comps)) declared then
          malformed "mixes integer and real compartments";
        (match gt.amount with
         | GroupedFraction { fraction; _ } -> check_expr_r ~site fraction
         | GroupedCount { count } -> check_expr_r ~site count)
      | Set s               -> check_target s.compartment;
                               check_expr_r ~site s.value
      | AddAction a         -> check_target a.add_compartment;
                               check_expr_r ~site a.add_count
    ) iv.actions
  ) m.interventions;

  (* Quantities: a non-finite literal in a reported summary is the same
     mistake (E520) as in a rate. *)
  List.iter (fun (q : quantity) ->
    List.iter (check_finite ~site:(InQuantity q.q_name) errors) (quantity_exprs q)
  ) m.quantities;

  (* Derived compartments: unique names disjoint from simulated compartments,
     and valid expression references. *)
  let seen_derived = ref SS.empty in
  List.iter (fun (dc : derived_compartment) ->
    if SS.mem dc.dc_name comp_names || SS.mem dc.dc_name !seen_derived then
      errors := DuplicateCompartment dc.dc_name :: !errors
    else
      seen_derived := SS.add dc.dc_name !seen_derived;
    check_expr_r ~site:(InDerivedCompartment dc.dc_name) dc.dc_expr
  ) m.derived_compartments;

  (* Reparameterizations: structural & scope checks (mirrors rust/crates/ir/src/validate.rs). *)
  let seen_reparams = Hashtbl.create (List.length m.reparameterizations) in
  List.iter (fun (rp : reparameterization) ->
    let bad msg = errors := MalformedReparameterization (rp.rp_name, msg) :: !errors in
    if Hashtbl.mem seen_reparams rp.rp_name then
      bad "is declared more than once"
    else
      Hashtbl.replace seen_reparams rp.rp_name ();
    if SS.mem rp.rp_name params then
      bad "has the same name as a model parameter";
    let k = List.length rp.rp_targets in
    if k = 0 then bad "lists no target parameters";
    if List.length rp.rp_coordinates <> k then
      bad (Printf.sprintf "has %d coordinates for %d targets" (List.length rp.rp_coordinates) k);
    let seen_targets = Hashtbl.create k in
    List.iter (fun t ->
      if not (SS.mem t params) then
        bad (Printf.sprintf "targets unknown parameter '%s'" t);
      if Hashtbl.mem seen_targets t then
        bad (Printf.sprintf "targets parameter '%s' more than once" t)
      else Hashtbl.replace seen_targets t ()
    ) rp.rp_targets;
    let seen_coords = Hashtbl.create k in
    List.iteri (fun idx (c : map_coordinate) ->
      if c.mc_local_id <> idx then
        bad (Printf.sprintf "coordinate '%s' has local_id %d (expected %d)" c.mc_name c.mc_local_id idx);
      if Hashtbl.mem seen_coords c.mc_name then
        bad (Printf.sprintf "declares coordinate '%s' more than once" c.mc_name)
      else Hashtbl.replace seen_coords c.mc_name ();
      if SS.mem c.mc_name params || SS.mem c.mc_name comp_names || SS.mem c.mc_name constants
         || SS.mem c.mc_name tables || SS.mem c.mc_name tfs || SS.mem c.mc_name noise_set then
        bad (Printf.sprintf "coordinate '%s' collides with an existing model name" c.mc_name)
    ) rp.rp_coordinates;
    let rec check_map_expr ~where ~max_shared (e : map_expr) =
      match e with
      | MConst v ->
        if not (Float.is_finite v) then
          bad (Printf.sprintf "%s contains non-finite constant %F" where v)
      | MVar i ->
        if i < 0 || i >= k then
          bad (Printf.sprintf "%s references out-of-range local variable %d (arity %d)" where i k)
      | MShared i ->
        if i < 0 || i >= max_shared then
          bad (Printf.sprintf "%s references out-of-range or forward shared slot %d (limit %d)" where i max_shared)
      | MConstRef c ->
        if not (SS.mem c constants) then
          bad (Printf.sprintf "%s references unknown model constant '%s'" where c)
      | MBinOp { left; right; _ } ->
        check_map_expr ~where ~max_shared left;
        check_map_expr ~where ~max_shared right
      | MUnOp { arg; _ } -> check_map_expr ~where ~max_shared arg
      | MCond { pred; then_; else_ } ->
        check_map_expr ~where ~max_shared pred;
        check_map_expr ~where ~max_shared then_;
        check_map_expr ~where ~max_shared else_
    in
    let n_to_shared = List.length rp.rp_to_model_shared in
    List.iteri (fun i e ->
      check_map_expr ~where:(Printf.sprintf "to_model_shared[%d]" i) ~max_shared:i e)
      rp.rp_to_model_shared;
    let n_from_shared = List.length rp.rp_from_model_shared in
    List.iteri (fun i e ->
      check_map_expr ~where:(Printf.sprintf "from_model_shared[%d]" i) ~max_shared:i e)
      rp.rp_from_model_shared;
    if List.length rp.rp_to_model <> k then
      bad (Printf.sprintf "has %d to_model expressions for %d targets" (List.length rp.rp_to_model) k);
    List.iteri (fun i e ->
      check_map_expr ~where:(Printf.sprintf "to_model[%d]" i) ~max_shared:n_to_shared e) rp.rp_to_model;
    if List.length rp.rp_from_model <> k then
      bad (Printf.sprintf "has %d from_model expressions for %d coordinates" (List.length rp.rp_from_model) k);
    List.iteri (fun i e ->
      check_map_expr ~where:(Printf.sprintf "from_model[%d]" i) ~max_shared:n_from_shared e) rp.rp_from_model;
    if rp.rp_jacobian <> [] then begin
      if List.length rp.rp_jacobian <> k then
        bad (Printf.sprintf "jacobian has %d rows (expected %d)" (List.length rp.rp_jacobian) k);
      List.iteri (fun r row ->
        if List.length row <> k then
          bad (Printf.sprintf "jacobian row %d has %d columns (expected %d)" r (List.length row) k);
        List.iteri (fun c d ->
          match d with
          | MZero -> ()
          | MExpr e ->
            check_map_expr ~where:(Printf.sprintf "jacobian[%d][%d]" r c) ~max_shared:n_to_shared e) row)
        rp.rp_jacobian
    end;
    let seen_sd = Hashtbl.create (List.length rp.rp_second_derivatives) in
    List.iter (fun (sd : map_second_deriv) ->
      if sd.msd_row < 0 || sd.msd_row >= k || sd.msd_col < 0 || sd.msd_col >= k
         || sd.msd_wrt < 0 || sd.msd_wrt >= k then
        bad (Printf.sprintf "second_derivative (%d,%d,%d) out of range (arity %d)"
               sd.msd_row sd.msd_col sd.msd_wrt k);
      if sd.msd_col > sd.msd_wrt then
        bad (Printf.sprintf "second_derivative (%d,%d,%d) violates col <= wrt"
               sd.msd_row sd.msd_col sd.msd_wrt);
      let key = (sd.msd_row, sd.msd_col, sd.msd_wrt) in
      if Hashtbl.mem seen_sd key then
        bad (Printf.sprintf "duplicate second_derivative (%d,%d,%d)"
               sd.msd_row sd.msd_col sd.msd_wrt)
      else Hashtbl.replace seen_sd key ();
      match sd.msd_deriv with
      | MSDUnsupported _ -> ()
      | MSDExpr e ->
        check_map_expr ~where:(Printf.sprintf "second_derivative(%d,%d,%d)"
                                 sd.msd_row sd.msd_col sd.msd_wrt)
          ~max_shared:n_to_shared e
    ) rp.rp_second_derivatives
  ) m.reparameterizations;

  if !errors = [] then Ok ()
  else Error (List.rev !errors)
