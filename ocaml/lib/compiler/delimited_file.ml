(** Reading of the [.csv] and [.tsv] files a model names: the levels of a
    dimension, the cells of a table, the knots of a forcing.

    The rules of the format are here and hold for every such file. The extension
    gives the separator, and quotes are not parsed. A byte-order mark at the
    start of the file is dropped. Lines that are blank, or whose first
    non-space character is [#], are skipped. The first remaining line is the
    header, whose names must be nonblank and distinct. A line is split before
    any trimming, so a blank first or last field stays a field, and every row
    must have as many fields as the header. *)

type row = {
  line   : int;           (** The line of the file, counted from 1. *)
  fields : string array;  (** One per header column, without surrounding spaces. *)
}

type t = {
  path     : string;  (** As the model writes it. *)
  header   : string list;
  rows     : row list;
  complete : bool;
      (** Every row had the header's width. A row that did not was reported and
          is not in [rows]. *)
}

(** The position of the column named [name], if the file has one. *)
let column file name = List.find_index (String.equal name) file.header

(** The header as messages quote it. *)
let header_text file = String.concat ", " file.header

(** [s] without the spaces around it. Other white space is part of the field. *)
let trim_spaces s =
  let n = String.length s in
  let rec first i = if i < n && s.[i] = ' ' then first (i + 1) else i in
  let rec last j = if j > 0 && s.[j - 1] = ' ' then last (j - 1) else j in
  let i = first 0 in
  String.sub s i (max i (last n) - i)

let split_by sep line =
  Array.of_list (List.map trim_spaces (String.split_on_char sep line))

let byte_order_mark = "\xEF\xBB\xBF"

let without_byte_order_mark s =
  if String.starts_with ~prefix:byte_order_mark s then
    let n = String.length byte_order_mark in
    String.sub s n (String.length s - n)
  else s

let without_carriage_return s =
  if String.ends_with ~suffix:"\r" s then String.sub s 0 (String.length s - 1) else s

(* A tab before the [#] is a separator, so only spaces may precede it. *)
let is_skipped line =
  let rec starts_comment i =
    i < String.length line
    && (line.[i] = '#' || (line.[i] = ' ' && starts_comment (i + 1))) in
  String.trim line = "" || starts_comment 0

(** The lines of [channel] that are not skipped, numbered. *)
let content_lines channel : (int * string) list =
  let rec go n acc =
    match In_channel.input_line channel with
    | None -> List.rev acc
    | Some raw ->
      let raw = if n = 1 then without_byte_order_mark raw else raw in
      let line = without_carriage_return raw in
      go (n + 1) (if is_skipped line then acc else (n, line) :: acc)
  in
  go 1 []

(** Reports blank and repeated names of [header]; true when there are none. *)
let check_header diags ~loc ~path header =
  let seen = Hashtbl.create 8 in
  let error ?hint message =
    Diagnostics.error diags ~code:"E383" ~loc ~message ?hint (); false in
  List.fold_left (fun ok h ->
    let this =
      if h = "" then error (Printf.sprintf "%s: header contains a blank column name" path)
      else if Hashtbl.mem seen h then
        error (Printf.sprintf "%s: duplicate column header '%s'" path h)
          ~hint:"every column in the header must have a unique name"
      else (Hashtbl.replace seen h (); true)
    in
    ok && this) true header

(** Reads the file the model names [path] and finds at [resolved]. [construct]
    and [example] say in the W104 warning what reads it and how a relative path
    would look. [opened] is called once if the file exists. [None] means the
    file has no usable header; every fault has been reported at [loc]. *)
let read diags ~(loc : Diagnostics.loc) ~construct ~example ~opened ~resolved path : t option =
  let error ~code ?hint message = Diagnostics.error diags ~code ~loc ~message ?hint () in
  (* An absolute path ties the model to one machine's file system. It still
     works there, so this is a warning, given whether or not the file exists. A
     path that climbs out with [../] is a legitimate layout for a repository
     of several models. *)
  if not (Filename.is_relative path) then
    Diagnostics.warning diags ~code:"W104" ~loc
      ~message:(Printf.sprintf "%s uses an absolute path %S — non-portable model" construct path)
      ~hint:(Printf.sprintf
        "use a path relative to the .camdl source file (e.g. %s) so the model runs \
         on any machine" example) ();
  if not (Sys.file_exists resolved) then begin
    error ~code:"E200" (Printf.sprintf "data file not found: %s" path)
      ~hint:"check the path is relative to the .camdl source file";
    None
  end else begin
    opened ();
    let extension = String.lowercase_ascii (Filename.extension path) in
    match List.assoc_opt extension [ (".csv", ','); (".tsv", '\t') ] with
    | None ->
      error ~code:"E205"
        (Printf.sprintf "unrecognized extension '%s' in %s; use .csv or .tsv" extension path);
      None
    | Some sep ->
      match In_channel.with_open_bin resolved content_lines with
      | [] ->
        error ~code:"E210" (Printf.sprintf "%s: file is empty (no header row)" path);
        None
      | (_, first) :: lines ->
        let header = Array.to_list (split_by sep first) in
        if not (check_header diags ~loc ~path header) then None
        else begin
          let width = List.length header in
          let rows = List.filter_map (fun (line, text) ->
            let fields = split_by sep text in
            if Array.length fields = width then Some { line; fields }
            else begin
              error ~code:"E206"
                (Printf.sprintf "%s row %d: expected %d column(s) to match header, got %d"
                   path line width (Array.length fields));
              None
            end) lines in
          Some { path; header; rows; complete = List.compare_lengths rows lines = 0 }
        end
  end
