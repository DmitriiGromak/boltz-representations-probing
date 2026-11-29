from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np

BLOCK_ROWS = 1 << 17


class StreamingCheckpointWriter:
    def __init__(
        self,
        final_path,
        tmp_path,
        split: str,
        recycle: int,
        layer: int,
        total_rows: int,
        pair_dim: int,
        tmp_dtype=np.float16,
        compress: bool = True,
    ):
        self.final_path = str(final_path)
        self.tmp_path = str(tmp_path)
        self.split, self.recycle, self.layer = str(split), int(recycle), int(layer)
        self.total_rows, self.pair_dim = int(total_rows), int(pair_dim)
        self.tmp_dtype = np.dtype(tmp_dtype)
        self.compress = bool(compress)
        Path(self.tmp_path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.tmp_path, "wb")
        np.lib.format.write_array_header_1_0(
            self._f,
            dict(
                shape=(self.total_rows, self.pair_dim),
                fortran_order=False,
                descr=np.lib.format.dtype_to_descr(self.tmp_dtype),
            ),
        )
        self.rows = 0
        self.group_ids, self.pair_counts = [], []
        self.residue, self.residue_counts = [], []
        self.single = []
        self.single_ok = True

    def add(
        self,
        group_id: int,
        pair_rows: np.ndarray,
        residue: np.ndarray,
        residue_single=None,
    ) -> None:
        a = np.ascontiguousarray(pair_rows, dtype=self.tmp_dtype)
        if a.ndim != 2 or a.shape[1] != self.pair_dim:
            raise ValueError(
                f"pair rows have shape {a.shape}, expected (n, {self.pair_dim})"
            )
        a.tofile(self._f)
        self.rows += a.shape[0]
        self.group_ids.append(int(group_id))
        self.pair_counts.append(int(a.shape[0]))
        self.residue.append(np.asarray(residue, dtype=np.float32))
        self.residue_counts.append(int(residue.shape[0]))
        if residue_single is None:
            self.single_ok = False
        else:
            self.single.append(np.asarray(residue_single, dtype=np.float32))

    def export_state(self) -> dict:
        self._f.close()
        return dict(
            final_path=self.final_path,
            tmp_path=self.tmp_path,
            split=self.split,
            recycle=self.recycle,
            layer=self.layer,
            total_rows=self.total_rows,
            pair_dim=self.pair_dim,
            rows=self.rows,
            group_ids=self.group_ids,
            pair_counts=self.pair_counts,
            residue=self.residue,
            residue_counts=self.residue_counts,
            single=self.single if self.single_ok else None,
            compress=self.compress,
        )


def finalize_checkpoint(state: dict) -> str:
    if state["rows"] != state["total_rows"]:
        raise RuntimeError(
            f"{state['final_path']}: wrote {state['rows']} pair rows but expected "
            f"{state['total_rows']} (a structure is missing from the run)"
        )
    gids = np.asarray(state["group_ids"], dtype=np.int64)
    arrays = dict(
        groups_pair=np.repeat(gids, state["pair_counts"]),
        X_residue=np.concatenate(state["residue"])
        if state["residue"]
        else np.zeros((0, state["pair_dim"]), np.float32),
        groups_residue=np.repeat(gids, state["residue_counts"]),
    )
    if state["single"]:
        arrays["X_residue_single"] = np.concatenate(state["single"])
    final = state["final_path"]
    partial = final + ".partial"
    Path(final).parent.mkdir(parents=True, exist_ok=True)
    comp = zipfile.ZIP_DEFLATED if state["compress"] else zipfile.ZIP_STORED

    def put(zf, name, arr):
        with zf.open(name + ".npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, np.asanyarray(arr), allow_pickle=False)

    with zipfile.ZipFile(partial, "w", compression=comp, allowZip64=True) as zf:
        put(zf, "split", np.asarray(state["split"]))
        put(zf, "recycle", np.asarray(state["recycle"]))
        put(zf, "layer", np.asarray(state["layer"]))
        for k, v in arrays.items():
            put(zf, k, v)
        with zf.open("X_pair.npy", "w", force_zip64=True) as f:
            np.lib.format.write_array_header_1_0(
                f,
                dict(
                    shape=(state["total_rows"], state["pair_dim"]),
                    fortran_order=False,
                    descr=np.lib.format.dtype_to_descr(np.dtype(np.float32)),
                ),
            )
            if state["total_rows"]:
                mm = np.load(state["tmp_path"], mmap_mode="r")
                for i in range(0, state["total_rows"], BLOCK_ROWS):
                    f.write(
                        np.ascontiguousarray(
                            mm[i : i + BLOCK_ROWS], dtype=np.float32
                        ).tobytes()
                    )
                del mm
    os.replace(partial, final)
    os.remove(state["tmp_path"])
    return final
