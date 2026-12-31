(** Positions of the cells of a table stored in row-major order: the first axis
    varies slowest and the last fastest. Everything that turns the indices of a
    cell into its position, or back, goes through these functions. *)

(** The number of cells of a table with axes of these [sizes]. A table with no
    axes has one cell. *)
let cell_count (sizes : int list) : int = List.fold_left ( * ) 1 sizes

(** The position of a cell, from the size of each axis and the index along it. *)
let offset (indices : (int * int) list) : int =
  List.fold_left (fun acc (size, i) -> acc * size + i) 0 indices

(** The index along each axis of the cell at position [offset]. *)
let indices (sizes : int list) (offset : int) : int list =
  fst (List.fold_right (fun size (acc, rest) -> (rest mod size :: acc, rest / size))
         sizes ([], offset))
