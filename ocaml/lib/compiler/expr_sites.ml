(* Every expression a model declares, with where it stands.

   [sites decls] lists, for each declaration in source order, every
   expression, guard and indexed reference it holds, together with the
   declaration's kind and location and the binders in scope there. A check
   that must see the whole model as written, before expansion, folds over this
   list and decides per [content] and per [kind] what it does: the census of
   time positions ([Time_census]), and the expander's checks of index
   dimensions, of shadowed sum variables and of arithmetic on instants.

   How the list stays complete. The functions below destructure every
   [Ast.declaration] constructor and every record they read with no wildcard
   and no `; _` in a record pattern, and the file turns warnings 4 (fragile
   match) and 9 (missing record fields) into errors, beside warning 8
   (non-exhaustive match), which the library's dune flags already make one.
   Adding a constructor to [Ast.declaration], or a field to a record read
   here, therefore fails the build until this file says what it holds.

   To repeat the check by hand (it cannot be a test that runs): add a scratch
   constructor `| DScratch of expr` to [Ast.declaration] and run `dune build`
   in `ocaml/`; the build must fail with warning 8, as an error, in
   [of_declaration]. Add a scratch field to [Ast.simulate_decl] instead and it
   must fail with warning 9, as an error, in [of_simulate] (and in the parser,
   which constructs the record). *)

open Ast

[@@@warning "@4@9"]

(* The kind of declaration a site belongs to. *)
type kind =
  | Compartment
  | Parameter
  | Table
  | Forcing
  | Noise
  | Transition
  | Observation
  | Intervention
  | Event
  | Reactive
  | Ode
  | Output
  | Simulate
  | Init
  | Timepoint
  | Let
  | Scenario
  | Balance
  | Quantity
  | Contrast
  | Reparameterization

type content =
  | Value of expr
      (* an expression evaluated as a number, a table's cells included *)
  | Time of Time_pos.any
  | Instant_value of string * Time_pos.instant Time_pos.t
      (* a value given to an `instant` parameter (a scenario's `set`, a prior's
         location argument), with the name diagnostics give it *)
  | Word of expr
      (* a keyword that takes a name or a word from a closed set, and refuses
         anything else: a forcing's `method`, a noise process's `fractions`, a
         reactive intervention's `once` *)
  | Level_cells of expr
      (* the cells of a `level(D)` table, which hold level names *)
  | Trigger of trig_pred
  | Where of guard
  | Cell of stoich_ref
      (* a compartment named with its indices: a side of a transition's arrow,
         an action's target, the left side of an `init` entry *)
  | Cell_family of string * index_binding list
      (* the left side of an `init` entry that binds its indices *)
  | Flow of string * index_item list
      (* a transition read as an observation's projection *)

type site = {
  kind    : kind;
  what    : string;      (* the declaration as diagnostics name it *)
  loc     : loc;
  binders : (index_binding * loc) list;
      (* the declaration's binders, outermost first, with the location of the
         declaration or flow binding that introduces each *)
  flows   : (string * index_binding list) list;
      (* the indexed flow bindings of the observation stream *)
  read_as : string option;
      (* the name of the indexed or shaped [let] the site is the body of. Such a
         body is resolved with the binders in scope at each use, a scalar [let]'s
         with none. *)
  content : content;
}

(* A prior's location arguments: for an `instant` parameter these are dates
   (`normal(mu = …)`, `uniform(lower = …, upper = …)`); its scale arguments
   (`sigma`, `sd`, `rate`, …) are lengths and keep the average month. *)
let prior_location_args = ["mu"; "mean"; "lower"; "upper"]

(* The names of the `instant`-kind parameters, for the values given to them. *)
let instant_param_names (decls : declaration list) : string list =
  List.concat_map (fun d ->
    match[@warning "-4"] d with
    | DParameters ps ->
      List.filter_map (function
        | PScalar { pname; pkind = PInstant; _ }
        | PIndexed { pname; pkind = PInstant; _ } -> Some pname
        | PScalar _ | PIndexed _ -> None) ps
    | _ -> []) decls

let site kind what loc ?(indices = []) contents : site list =
  let binders = List.map (fun ib -> (ib, loc)) indices in
  List.map (fun content -> { kind; what; loc; binders; flows = []; read_as = None; content }) contents

let time p = Time (Time_pos.Any p)
let value e = Value e
let opt f o = Option.to_list (Option.map f o)
let tolerance (e, (_ : loc)) = Value e

let schedule_core = function
  | SchedEvery p -> [time p]
  | SchedAt ps -> List.map time ps

let schedule = function
  | SAtTimes ps -> List.map time ps
  | SAtList p -> [time p]
  | SRecurring { every; from; until } -> time every :: opt time from @ opt time until
  | SEveryAtDay { every; at_day } -> [time every; time at_day]

let action = function
  | ATransfer kws -> List.map (fun (_, e) -> Value e) kws
  | ASet (comp, items, e) | AAdd (comp, items, e) -> [Cell (comp, items); Value e]

let effect_body of_actions = function
  | Explicit actions -> of_actions actions
  | Advance { dim = _; loc = _ } | Unreadable -> []

let of_param (pd : param_decl) : site list =
  match pd with
  | PScalar { pname; pkind; pdim = _; pbounds; pprior; pdoc = _; ploc; pspan = _ }
  | PIndexed { pname; pdims = _; pkind; pdim = _; pbounds; pprior; pdoc = _; ploc; pspan = _ } ->
    let bound = match pbounds with
      | None -> []
      | Some (Instant_bounds (lo, hi)) -> [time lo; time hi]
      | Some (Length_bounds (lo, hi)) -> [time lo; time hi]
      | Some (Value_bounds (lo, hi)) -> [Value lo; Value hi]
    in
    let prior = match pprior with
      | None -> []
      | Some { ps_name = _; ps_args; ps_pool_over = _ } ->
        List.map (fun (k, e) ->
          match pkind with
          | PInstant when List.mem k prior_location_args ->
            Instant_value (Printf.sprintf "the prior on '%s' (`%s`)" pname k,
                           Time_pos.make Time_pos.Instant e ploc)
          | PInstant | PRate | PProbability | PPositive | PCount | PReal | PDuration ->
            Value e) ps_args
    in
    site Parameter "parameter bound" ploc bound
    @ site Parameter (Printf.sprintf "prior on '%s'" pname) ploc prior

let of_table { tname; taxes = _; tkind; tunit = _; tcell = _; tvalue;
               tloc = _; tspan } =
  site Table (Printf.sprintf "table '%s'" tname) tspan
    [ match tkind with Numeric_kind _ -> Value tvalue | Level_kind _ -> Level_cells tvalue ]

let of_forcing { fname; findices; fkind; funit = _; fargs; fspan = loc } =
  let arg (key, fv) =
    match fv with
    | FStr _ -> []
    | FExpr e ->
      match Forcing_schema.role fkind key with
      | Some (Instants | Instant_pair) ->
        List.map time (Forcing_schema.instant_entries ~loc e)
      | Some Phase_ranges -> List.map time (Forcing_schema.phase_endpoints ~loc e)
      | Some Phase_value -> [time (Forcing_schema.phase ~loc e)]
      | Some Length_value -> [time (Forcing_schema.length ~loc e)]
      | Some (Enum | File | Name) -> [Word e]
      | Some (Value | Count) | None -> [Value e]
  in
  site Forcing (Printf.sprintf "forcing '%s'" fname) loc ~indices:findices
    (List.concat_map arg fargs)

let of_noise { ndname; ndindexing; ndkind = _; ndargs; nddoc = _; ndloc; ndspan = _ } =
  let indices = match ndindexing with
    | NoiseBinders ibs -> ibs
    | NoiseAxes _ | NoiseMixed -> []
  in
  site Noise (Printf.sprintf "noise driver '%s'" ndname) ndloc ~indices
    (List.map (fun (k, e) -> if k = "fractions" then Word e else Value e) ndargs)

let of_transition { trname; trindices; trsrc; trdst; trdyn; trguard; trlineage = _;
                    trdoc = _; trloc; trspan = _ } =
  let dst = match trdst with
    | DstSum refs -> List.map (fun r -> Cell r) refs
    | DstBranch brs -> List.concat_map (fun (r, w) -> [Cell r; Value w]) brs
  in
  site Transition (Printf.sprintf "transition '%s'" trname) trloc ~indices:trindices
    (opt (fun g -> Where g) trguard
     @ List.map (fun r -> Cell r) trsrc @ dst
     @ List.map value (trans_dynamics_exprs trdyn))

let of_observation { oname; oindices; osource = _; ocolumns = _; oflow_lets; omeasurement;
                     oprojection; oschedule; ocovers; odoc = _; oloc; ospan = _ } =
  let what = Printf.sprintf "observation '%s'" oname in
  let flows = List.filter_map (fun { ofl_name; ofl_indices; ofl_body = _; ofl_loc = _ } ->
    if ofl_indices = [] then None else Some (ofl_name, ofl_indices)) oflow_lets in
  let header = List.map (fun ib -> (ib, oloc)) oindices in
  let flow_let { ofl_name = _; ofl_indices; ofl_body; ofl_loc } =
    { kind = Observation; what; loc = ofl_loc; flows; read_as = None; content = Value ofl_body;
      binders = header @ List.map (fun ib -> (ib, ofl_loc)) ofl_indices }
  in
  let projection = match oprojection with
    | None -> []
    | Some (ProjDerived e) -> [Value e]
    | Some (ProjIncidence (tr, items)) -> [Flow (tr, items)]
  in
  let measurement = match omeasurement with
    | None -> []
    (* A `diagnostic_test` is folded into the distribution's arguments. *)
    | Some { om_scored = _; om_lik; om_accuracy = _; om_loc = _ } ->
      List.map (fun (_, e) -> Value e) (likelihood_kwargs om_lik)
  in
  let covers = match ocovers with
    | None -> []
    | Some { ocv_form = _; ocv_col = _; ocv_span; ocv_loc = _ } -> opt time ocv_span
  in
  let schedule = List.concat_map schedule_core (Option.to_list oschedule) in
  List.map flow_let oflow_lets
  @ List.map (fun s -> { s with flows })
      (site Observation what oloc ~indices:oindices
         (schedule @ covers @ projection @ measurement))

let of_intervention kind noun { ivname; ivindices; ivbody; ivschedule; ivguard; ivloc;
                                ivspan = _ } =
  site kind (Printf.sprintf "%s '%s'" noun ivname) ivloc ~indices:ivindices
    (opt (fun g -> Where g) ivguard @ schedule ivschedule
     @ effect_body (List.concat_map action) ivbody)

let of_reactive { rxname; rxindices; rxwhen; rxafter; rxonce; rxcooldown; rxbody;
                  rxguard; rxloc; rxspan = _ } =
  site Reactive (Printf.sprintf "reactive intervention '%s'" rxname) rxloc
    ~indices:rxindices
    (opt (fun g -> Where g) rxguard @ [Trigger rxwhen]
     @ opt time rxafter @ opt time rxcooldown @ opt (fun e -> Word e) rxonce
     @ effect_body action rxbody)

let of_simulate { sim_from; sim_to; sim_to_loc = _; sim_dt; sim_integrator = _; sim_atol;
                  sim_rtol; sim_span } =
  site Simulate "simulate" sim_span
    ([time sim_from; time sim_to] @ opt time sim_dt
     @ opt tolerance sim_atol @ opt tolerance sim_rtol)

let of_scenario ~instant_params { scname; scfields; scspan } =
  let set (k, e) =
    if List.mem k instant_params then
      Instant_value (Printf.sprintf "scenario '%s' `set` of '%s'" scname k,
                     Time_pos.make Time_pos.Instant e scspan)
    else Value e
  in
  let field = function
    | ScTEnd p -> [time p]
    | ScSet kvs -> List.map set kvs
    | ScScale kvs -> List.map (fun (_, e) -> Value e) kvs
    | ScLabel _ | ScEnable _ | ScDisable _ | ScCompose _ | ScExtends _ -> []
  in
  site Scenario (Printf.sprintf "scenario '%s'" scname) scspan
    (List.concat_map field scfields)

let of_init { icomp; iindices; ibindings; ivalue; iloc; ispan = _ } =
  site Init (Printf.sprintf "init '%s'" icomp) iloc ~indices:ibindings
    ((if ibindings = [] then [] else [Cell_family (icomp, ibindings)])
     @ (if iindices = [] then [] else [Cell (icomp, iindices)])
     @ List.map value (init_value_exprs ivalue))

let of_reparam { rp_name; rp_replaces = _; rp_coords = _; rp_to_model; rp_from_model;
                 rp_doc = _; rp_loc; rp_span = _ } =
  site Reparameterization (Printf.sprintf "reparameterization '%s'" rp_name) rp_loc
    (List.map (fun { ma_lhs = _; ma_rhs; ma_loc = _ } -> Value ma_rhs)
       (rp_to_model @ rp_from_model))

let of_declaration ~instant_params (d : declaration) : site list =
  match d with
  | DTimeUnit _ | DDescription _ | DModelDoc _ | DOrigin _ | DDimensions _
  | DStratify _ -> []
  | DCompartments items ->
    List.concat_map (function
      | CompSimulated _ -> []
      | CompDerived { dcname; dcexpr; dcdoc = _; dcloc; dcspan = _ } ->
        site Compartment (Printf.sprintf "derived compartment '%s'" dcname) dcloc
          [Value dcexpr]) items
  | DParameters ps -> List.concat_map of_param ps
  | DTables tds -> List.concat_map of_table tds
  | DForcing fs -> List.concat_map of_forcing fs
  | DNoise ns -> List.concat_map of_noise ns
  | DTransitions trs -> List.concat_map of_transition trs
  | DObservations obs -> List.concat_map of_observation obs
  | DInterventions ivs -> List.concat_map (of_intervention Intervention "intervention") ivs
  | DEvents evs -> List.concat_map (of_intervention Event "event") evs
  | DReactiveInterventions rxs -> List.concat_map of_reactive rxs
  | DODE odes ->
    List.concat_map (fun { ocomp; oderiv; odspan } ->
      site Ode (Printf.sprintf "ODE d(%s)/dt" ocomp) odspan [Value oderiv]) odes
  | DOutput { out_trajectories; out_span } ->
    site Output "output" out_span
      (match out_trajectories with
       | None -> []
       | Some { otschedule; otformat = _ } -> schedule_core otschedule)
  | DSimulate sd -> of_simulate sd
  | DInit ies -> List.concat_map of_init ies
  | DTimepoints tps ->
    List.concat_map (fun { tpname; tptime; tpspan } ->
      site Timepoint (Printf.sprintf "timepoint '%s'" tpname) tpspan [time tptime]) tps
  | DLet { lname; lindices; lshape; lkind = _; ldim = _; lloc; lspan = _; lbody;
           ldoc = _ } ->
    List.map (fun s ->
        { s with read_as = if lindices = [] && lshape = None then None else Some lname })
      (site Let (Printf.sprintf "let binding '%s'" lname) lloc ~indices:lindices [Value lbody])
  | DScenarios ss -> List.concat_map (of_scenario ~instant_params) ss
  | DBalance { bcomp; bexpr; bspan } ->
    site Balance (Printf.sprintf "balance '%s'" bcomp) bspan [Value bexpr]
  | DQuantities qs ->
    List.concat_map (fun { qd_name; qd_indices; qd_body; qd_doc = _; qd_loc; qd_span = _ } ->
      site Quantity (Printf.sprintf "quantity '%s'" qd_name) qd_loc ~indices:qd_indices
        [Value qd_body]) qs
  | DContrasts cs ->
    List.concat_map (fun { cd_name; cd_body; cd_doc = _; cd_loc; cd_span = _ } ->
      site Contrast (Printf.sprintf "contrast '%s'" cd_name) cd_loc [Value cd_body]) cs
  | DReparameterizations rps -> List.concat_map of_reparam rps

(* Every site of the model, in source order. *)
let sites (decls : declaration list) : site list =
  let instant_params = instant_param_names decls in
  List.concat_map (of_declaration ~instant_params) decls
