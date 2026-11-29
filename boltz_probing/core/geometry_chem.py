from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# Class indices used by atom_class_code.
CHEM_CLASSES = (
    "bbN",  # Backbone nitrogen
    "bbO",  # Backbone oxygen and OXT
    "bbC",  # Backbone CA and C
    "CB",  # Beta carbon
    "scP",  # Side-chain nitrogen and oxygen
    "scAr",  # Aromatic side-chain carbon
    "scAl",  # Other side-chain carbon
    "scS",  # Side-chain sulfur
)
N_CHEM = len(CHEM_CLASSES)


# Geometry cache signatures hash the source of these functions.
# fmt: off
def atom_class_code(res_name: str, atom_name: str) -> int:
    """Class index (see module docstring) of one atom, or -1 for hydrogens / unknown atoms."""
    name = str(atom_name).strip().upper()
    res = str(res_name).strip().upper()
    if not name or not name[0].isalpha() or name[0] == "H":
        return -1
    if name == "N":
        return 0
    if name in ("O", "OXT"):
        return 1
    if name in ("CA", "C"):
        return 2
    if name == "CB":
        return 3
    first = name[0]
    if first in "NO":
        return 4
    if first == "S":
        return 7
    if first == "C":
        aromatic = {"PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
                    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
                    "TRP": ("CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
                    "HIS": ("CG", "CD2", "CE1")}
        return 5 if name in aromatic.get(res, ()) else 6
    return -1


def compute_chem_contact_modes(atom_coords, atom_res_idx, atom_names, res_names, n_res: int, threshold: float = 4.0):
    """-> (present (L,8) uint8, pairs (K,2) int32 with i<j, modes (K,8,8) uint8)."""
    atom_res_idx = np.asarray(atom_res_idx)
    cache = {}
    cls = np.empty(len(atom_names), dtype=np.int8)
    for k, (nm, r) in enumerate(zip(atom_names, atom_res_idx)):
        key = (res_names[r], nm)
        if key not in cache:
            cache[key] = atom_class_code(res_names[r], nm)
        cls[k] = cache[key]
    valid = cls >= 0
    present = np.zeros((n_res, N_CHEM), dtype=np.uint8)
    present[atom_res_idx[valid], cls[valid]] = 1
    keep = np.flatnonzero(valid)
    xyz = np.asarray(atom_coords, dtype=np.float64)[keep]
    res, c = atom_res_idx[keep], cls[keep]
    if len(keep) < 2:
        return present, np.zeros((0, 2), np.int32), np.zeros((0, N_CHEM, N_CHEM), np.uint8)
    pr = cKDTree(xyz).query_pairs(r=threshold, output_type="ndarray")
    ra, rb = res[pr[:, 0]], res[pr[:, 1]]
    ca, cb = c[pr[:, 0]], c[pr[:, 1]]
    m = ra != rb
    ra, rb, ca, cb = ra[m], rb[m], ca[m], cb[m]
    swap = ra > rb
    i, j = np.where(swap, rb, ra).astype(np.int64), np.where(swap, ra, rb).astype(np.int64)
    ci, cj = np.where(swap, cb, ca), np.where(swap, ca, cb)
    key = i * n_res + j
    uniq, inv = np.unique(key, return_inverse=True)
    modes = np.zeros((len(uniq), N_CHEM, N_CHEM), dtype=np.uint8)
    modes[inv, ci, cj] = 1
    pairs = np.stack([uniq // n_res, uniq % n_res], axis=1).astype(np.int32)
    return present, pairs, modes
# fmt: on


def chem_pair_rows(L: int, pairs, modes, present):
    """Rows of combine.py's ordered pair block (row-major over i != j) for pairs (i,j) AND (j,i).
    -> (row (2K,) int64 within the structure's pair block, y (2K,8,8) uint8, present_i (2K,8), present_j (2K,8))."""
    i, j = (
        np.asarray(pairs[:, 0], dtype=np.int64),
        np.asarray(pairs[:, 1], dtype=np.int64),
    )

    def row(a, b):
        return a * (L - 1) + np.where(b < a, b, b - 1)

    rows = np.concatenate([row(i, j), row(j, i)])
    y = np.concatenate([modes, np.swapaxes(modes, 1, 2)]).astype(np.uint8)
    pi = np.concatenate([present[i], present[j]]).astype(np.uint8)
    pj = np.concatenate([present[j], present[i]]).astype(np.uint8)
    return rows, y, pi, pj
