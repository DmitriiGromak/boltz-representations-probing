from __future__ import annotations

import numpy as np

ORIENT_TARGET_NAMES = (
    "omega",
    "theta_ij",
    "theta_ji",
    "phi_ij",
    "phi_ji",
    "dsc",
    "thsc_ij",
    "thsc_ji",
    "tau",
)
ORIENT_KINDS = {
    "omega": "dihedral",
    "theta_ij": "dihedral",
    "theta_ji": "dihedral",
    "phi_ij": "planar",
    "phi_ji": "planar",
    "dsc": "distance",
    "thsc_ij": "planar",
    "thsc_ji": "planar",
    "tau": "dihedral",
}
FRAME_GROUP = ("omega", "theta_ij", "theta_ji", "phi_ij", "phi_ji")
SIDECHAIN_GROUP = ("dsc", "thsc_ij", "thsc_ji", "tau")


# Geometry cache signatures hash the source of these functions.
# fmt: off
def gamma_atom_name(res_name: str):
    """Name of the chi1 gamma atom for a 3-letter residue name (None for Ala/Gly/unknown)."""
    table = {"ARG": "CG", "ASN": "CG", "ASP": "CG", "CYS": "SG", "GLN": "CG", "GLU": "CG", "HIS": "CG",
             "ILE": "CG1", "LEU": "CG", "LYS": "CG", "MET": "CG", "PHE": "CG", "PRO": "CG", "SER": "OG",
             "THR": "OG1", "TRP": "CG", "TYR": "CG", "VAL": "CG1"}
    return table.get(str(res_name).strip().upper())


def residue_anchor_points(n_coords, ca_coords, atom_coords, atom_res_idx, atom_names, res_names) -> dict:
    """-> {"N","CA","CB","CG"}: (L, 3) float64, NaN where the atom is absent."""
    ca = np.asarray(ca_coords, dtype=np.float64)
    L = len(ca)
    N = np.asarray(n_coords, dtype=np.float64).copy()
    N[np.all(N == ca, axis=1)] = np.nan          # parse_native_structure falls back to CA when N is missing
    CB = np.full((L, 3), np.nan)
    CG = np.full((L, 3), np.nan)
    names = np.asarray(atom_names, dtype=object)
    idx = np.asarray(atom_res_idx)
    xyz = np.asarray(atom_coords, dtype=np.float64)
    m = names == "CB"
    CB[idx[m]] = xyz[m]
    gname = np.array([gamma_atom_name(r) or "" for r in res_names], dtype=object)
    mg = names == gname[idx]
    CG[idx[mg]] = xyz[mg]
    return dict(N=N, CA=ca, CB=CB, CG=CG)
# fmt: on


def _dihedral_rad(p0, p1, p2, p3):
    """Dihedral (radians, (-pi, pi]) of broadcastable (..., 3) point arrays; same convention as geometry._dihedral."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
        v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
        w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
        x = (v * w).sum(-1)
        y = (np.cross(b1, v) * w).sum(-1)
        return np.arctan2(y, x)


# fmt: off
def _angle_rad(a, b, c):
    """Planar angle at b (radians, [0, pi]) between b->a and b->c."""
    u = a - b
    v = c - b
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        return np.arccos(np.clip(cosang, -1.0, 1.0))
# fmt: on


def _ij(P):
    L = len(P)
    return np.broadcast_to(P[:, None, :], (L, L, 3)), np.broadcast_to(
        P[None, :, :], (L, L, 3)
    )


def _blank_diagonal(a):
    idx = np.arange(a.shape[0])
    a[idx, idx, :] = np.nan
    return a


def compute_frame_angles(anchors: dict) -> np.ndarray:
    Ni, _ = _ij(anchors["N"])
    CAi, CAj = _ij(anchors["CA"])
    CBi, CBj = _ij(anchors["CB"])
    omega = _dihedral_rad(CAi, CBi, CBj, CAj)
    theta = _dihedral_rad(Ni, CAi, CBi, CBj)
    phi = _angle_rad(CAi, CBi, CBj)
    with np.errstate(invalid="ignore"):
        d = np.linalg.norm(CBi - CBj, axis=-1)
    return _blank_diagonal(np.stack([omega, theta, phi, d], axis=-1).astype(np.float32))


def compute_sidechain_angles(anchors: dict) -> np.ndarray:
    CBi, CBj = _ij(anchors["CB"])
    CGi, CGj = _ij(anchors["CG"])
    tau = _dihedral_rad(CGi, CBi, CBj, CGj)
    thsc = _angle_rad(CGi, CBi, CBj)
    with np.errstate(invalid="ignore"):
        dsc = np.linalg.norm(CGi - CGj, axis=-1)
    return _blank_diagonal(np.stack([tau, thsc, dsc], axis=-1).astype(np.float32))


def pair_orient_targets(frame_angles, sidechain_angles, idx_i, idx_j):
    """-> (Y (n, 9) float32 in ORIENT_TARGET_NAMES order, d_cb (n,) float32) for the ordered pair rows (idx_i, idx_j)."""
    fa = np.asarray(frame_angles)
    n = len(idx_i)
    Y = np.full((n, len(ORIENT_TARGET_NAMES)), np.nan, dtype=np.float32)
    Y[:, 0] = fa[idx_i, idx_j, 0]  # omega
    Y[:, 1] = fa[idx_i, idx_j, 1]  # theta_ij
    Y[:, 2] = fa[idx_j, idx_i, 1]  # theta_ji
    Y[:, 3] = fa[idx_i, idx_j, 2]  # phi_ij
    Y[:, 4] = fa[idx_j, idx_i, 2]  # phi_ji
    if sidechain_angles is not None:
        sa = np.asarray(sidechain_angles)
        Y[:, 5] = sa[idx_i, idx_j, 2]  # dsc
        Y[:, 6] = sa[idx_i, idx_j, 1]  # thsc_ij
        Y[:, 7] = sa[idx_j, idx_i, 1]  # thsc_ji
        Y[:, 8] = sa[idx_i, idx_j, 0]  # tau
    return Y, fa[idx_i, idx_j, 3].astype(np.float32)
