(* Compiling model text in a test and reading what came out. *)

let render (d : Diagnostics.diagnostic) = d.code ^ " " ^ d.message

let render_all ds = String.concat "\n  " (List.map render ds)

let errors_of (diagnostics : Diagnostics.diagnostic list) =
  List.filter (fun (d : Diagnostics.diagnostic) -> d.severity = Diagnostics.Error)
    diagnostics

(* Run [f] in a new directory that is removed afterwards, with its files. *)
let with_temp_dir f =
  let dir = Filename.temp_dir "camdl_test" "" in
  Fun.protect
    ~finally:(fun () ->
      Array.iter (fun e -> Sys.remove (Filename.concat dir e)) (Sys.readdir dir);
      Sys.rmdir dir)
    (fun () -> f dir)

let write_file path content =
  Out_channel.with_open_bin path (fun oc -> output_string oc content)

(* Compile [src] as a file in [dir], which is where its `read(...)` paths
   start. *)
let compile ?(dir = "") src =
  Compiler.compile_outcome ~filename:(Filename.concat dir "model.camdl") src

(* The compiled model; the test fails if there is an error. Warnings pass. *)
let compile_ok ?dir ~label src =
  let out = compile ?dir src in
  match out.value, errors_of out.diagnostics with
  | Some d, [] -> d
  | _, errs -> Alcotest.failf "%s: expected a model, got:\n  %s" label (render_all errs)

(* The numerical model as written to the IR file, for comparing two sources. *)
let model_json (d : Compiler.compile_detail) =
  Yojson.Safe.to_string (Serde.model_to_json d.model)

let transition (d : Compiler.compile_detail) name =
  match List.find_opt (fun (t : Ir.transition) -> t.name = name) d.model.transitions with
  | Some t -> t
  | None -> Alcotest.failf "no transition '%s'" name

let transition_names (d : Compiler.compile_detail) =
  List.map (fun (t : Ir.transition) -> t.name) d.model.transitions

let event_names (d : Compiler.compile_detail) =
  List.map (fun (iv : Ir.intervention) -> iv.name) d.model.interventions

let levels (d : Compiler.compile_detail) dim =
  Option.value ~default:[] (Expander.dim_values d.ctx dim)

let contains ~sub s =
  let n = String.length sub and m = String.length s in
  let rec go i = i + n <= m && (String.sub s i n = sub || go (i + 1)) in
  go 0
