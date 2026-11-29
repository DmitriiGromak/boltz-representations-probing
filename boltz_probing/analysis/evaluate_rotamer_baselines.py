from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from boltz_probing.core.geometry_orient import _dihedral_rad, residue_anchor_points
from boltz_probing.core.native_structures import (
    build_manifests_from_exp_dir,
    parse_native_structure,
)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
CODE = np.full(256, -1, dtype=np.int8)
for _k, _a in enumerate(AA20):
    CODE[ord(_a)] = _k
PAIR_LUT = -np.ones((20, 20), dtype=np.int64)
TYPE_LABELS = []
for _a in range(20):
    for _b in range(_a, 20):
        PAIR_LUT[_a, _b] = PAIR_LUT[_b, _a] = len(TYPE_LABELS)
        TYPE_LABELS.append(AA20[_a] + AA20[_b])
NT = len(TYPE_LABELS)

RES3 = [
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
]
T18 = {r: i for i, r in enumerate(RES3)}
# Approximate Engh–Huber CB–CG lengths (Å) and CA–CB–CG angles (degrees).
IDEAL = {
    "ARG": (1.52, 114.1),
    "ASN": (1.52, 112.6),
    "ASP": (1.52, 112.6),
    "CYS": (1.81, 114.4),
    "GLN": (1.52, 114.1),
    "GLU": (1.52, 114.1),
    "HIS": (1.50, 113.8),
    "ILE": (1.53, 110.4),
    "LEU": (1.53, 116.3),
    "LYS": (1.52, 114.1),
    "MET": (1.52, 114.1),
    "PHE": (1.50, 113.8),
    "PRO": (1.50, 104.5),
    "SER": (1.42, 110.8),
    "THR": (1.43, 109.6),
    "TRP": (1.50, 113.6),
    "TYR": (1.51, 113.9),
    "VAL": (1.52, 110.7),
}

PREDS = (
    "ceiling",
    "dun_map",
    "dun_mix_exp",
    "dun_mix_med",
    "bbind_map",
    "bbind_mix_exp",
)
JOINT_PREDS = ("ceiling", "dun_map", "dun_mix_med", "bbind_map")
K = 3  # chi1 classes (g+, t, g-); r1 index - 1
G = 37  # phi/psi grid points (-180..180, step 10)
GH_NODES = np.array([0.0, math.sqrt(3.0), -math.sqrt(3.0)])
GH_W = np.array([2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0])
ERR_BINS, JOINT_BINS = 36, 36  # error 0-180 deg in 5 deg; tau 10 deg bins
D_BIN, D_MAX = 0.5, 20.0
D_EDGES = np.arange(0.0, D_MAX + 1e-9, D_BIN)
ND = len(D_EDGES)
LN2 = math.log(2.0)


def bin_labels(edges):
    """Probe-style sequence-separation labels: edges [7,12,24] -> 0-7, 7-12, 12-24, 24+."""
    b = [0] + [int(e) for e in edges]
    return [f"{lo}-{hi}" for lo, hi in zip(b[:-1], b[1:])] + [f"{b[-1]}+"]


def _np(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def circ_err_deg(a, b):
    return np.degrees(np.abs((a - b + np.pi) % (2 * np.pi) - np.pi))


LIB_COLS = [
    "T",
    "phi",
    "psi",
    "count",
    "r1",
    "r2",
    "r3",
    "r4",
    "p",
    "c1",
    "c2",
    "c3",
    "c4",
    "s1",
    "s2",
    "s3",
    "s4",
]


def read_library(path: str) -> dict:
    p = Path(path)
    if p.suffix == ".npz":
        z = np.load(p)
        return {k: z[k] for k in z.files}
    files = [p] if p.is_file() else sorted(p.glob("*.bbdep.rotamers.lib"))
    if not files:
        raise FileNotFoundError(f"no rotamer library found at {path}")
    df = pd.concat(
        [
            pd.read_csv(f, sep=r"\s+", comment="#", header=None, names=LIB_COLS)
            for f in files
        ]
    )
    df = df[df["T"].isin(RES3)]
    missing = [r for r in RES3 if r not in set(df["T"])]
    if missing:
        raise ValueError(f"library lacks residue types {missing}")
    if df["r1"].max() > K:
        raise ValueError("unexpected chi1 class index > 3")
    W = np.zeros((18, K, G, G))
    VC = np.zeros_like(W)
    VS = np.zeros_like(W)
    Q = np.zeros_like(W)
    CNT = np.zeros((18, G, G))
    for ti, name in enumerate(RES3):
        d = df[df["T"] == name]
        ip = np.rint((d["phi"].values + 180.0) / 10.0).astype(int)
        iq = np.rint((d["psi"].values + 180.0) / 10.0).astype(int)
        if ip.min() < 0 or ip.max() >= G or iq.min() < 0 or iq.max() >= G:
            raise ValueError(f"{name}: phi/psi outside the expected 10-degree grid")
        k = d["r1"].values.astype(int) - 1
        pr, ch, sg = (
            d["p"].values,
            np.radians(d["c1"].values),
            np.radians(d["s1"].values),
        )
        flat = (k * G + ip) * G + iq
        n = K * G * G
        w = np.bincount(flat, pr, n)
        vc = np.bincount(flat, pr * np.cos(ch), n)
        vs = np.bincount(flat, pr * np.sin(ch), n)
        mu_g = np.arctan2(vs, vc)[flat]
        dev = (ch - mu_g + np.pi) % (2 * np.pi) - np.pi
        q = np.bincount(flat, pr * (sg**2 + dev**2), n)
        W[ti], VC[ti], VS[ti], Q[ti] = (a.reshape(K, G, G) for a in (w, vc, vs, q))
        CNT[ti][ip, iq] = d["count"].values
    cw = CNT[:, : G - 1, : G - 1]  # drop the redundant +180 row/column
    den = np.maximum(cw.sum((1, 2)), 1e-12)[:, None]
    WB, VCB, VSB, QB = (
        np.einsum("tkxy,txy->tk", a[:, :, : G - 1, : G - 1], cw) / den
        for a in (W, VC, VS, Q)
    )
    return dict(
        W=W,
        VC=VC,
        VS=VS,
        Q=Q,
        CNT=CNT,
        WB=WB,
        VCB=VCB,
        VSB=VSB,
        QB=QB,
        res3=np.array(RES3),
    )


def _finish(W, VC, VS, Q):
    s = W.sum(-1, keepdims=True)
    Wn = np.where(s > 0, W / np.maximum(s, 1e-12), 0.0)
    mu = np.arctan2(VS, VC)
    sig = np.sqrt(np.where(W > 1e-9, Q / np.maximum(W, 1e-12), 0.0))
    return Wn, mu, sig


def lookup_dep(lib, t, phi_deg, psi_deg):
    """Interpolated chi1 class weights / circular means / sigmas (radians) at (phi, psi). -> three (n, K) arrays."""
    ok = np.isfinite(phi_deg) & np.isfinite(psi_deg)
    x = (np.where(ok, phi_deg, 0.0) + 180.0) / 10.0
    y = (np.where(ok, psi_deg, 0.0) + 180.0) / 10.0
    i0 = np.clip(np.floor(x).astype(int), 0, G - 2)
    fx = x - i0
    j0 = np.clip(np.floor(y).astype(int), 0, G - 2)
    fy = y - j0
    acc = {k: np.zeros((len(t), K)) for k in ("W", "VC", "VS", "Q")}
    for dx, dy, wt in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        for k in acc:
            acc[k] += wt[:, None] * lib[k][t, :, i0 + dx, j0 + dy]
    Wn, mu, sig = _finish(acc["W"], acc["VC"], acc["VS"], acc["Q"])
    if (~ok).any():
        Wb, mb, sb = lookup_bbind(lib, t[~ok])
        Wn[~ok], mu[~ok], sig[~ok] = Wb, mb, sb
    return Wn, mu, sig


def lookup_bbind(lib, t):
    return _finish(lib["WB"][t], lib["VCB"][t], lib["VSB"][t], lib["QB"][t])


def class_means(lib):
    """Type-level class centres (radians) and validity, used to assign a native chi1 to a class."""
    Wn, mu, _ = _finish(lib["WB"], lib["VCB"], lib["VSB"], lib["QB"])
    return mu, Wn > 0.01


def place_cg(N, CA, CB, chi, length, angle):
    """N, CA, CB (L,3); chi (L,A) rad; length, angle(rad) (L,) -> CG (L,A,3). NeRF with torsion N-CA-CB-CG = chi."""
    bc = CB - CA
    bc = bc / np.linalg.norm(bc, axis=-1, keepdims=True)
    n = np.cross(CA - N, bc)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    m = np.cross(n, bc)
    l, th = length[:, None], angle[:, None]
    d0 = -l * np.cos(th)
    d1 = l * np.sin(th) * np.cos(chi)
    d2 = l * np.sin(th) * np.sin(chi)
    return (
        CB[:, None, :]
        + d0[..., None] * bc[:, None, :]
        + d1[..., None] * m[:, None, :]
        + d2[..., None] * n[:, None, :]
    )


def backbone_phi_psi(N, CA, C):
    L = len(CA)
    phi, psi = np.full(L, np.nan), np.full(L, np.nan)
    if L < 2:
        return phi, psi
    with np.errstate(invalid="ignore"):
        bonded = (
            np.linalg.norm(C[:-1] - N[1:], axis=1) < 2.0
        )  # C(i-1)-N(i) peptide bond present
        phi[1:] = np.where(
            bonded, np.degrees(_dihedral_rad(C[:-1], N[1:], CA[1:], C[1:])), np.nan
        )
        psi[:-1] = np.where(
            bonded, np.degrees(_dihedral_rad(N[:-1], CA[:-1], C[:-1], N[1:])), np.nan
        )
    return phi, psi


def mixture_atoms(Wn, mu, sig, nodes):
    n = len(Wn)
    if nodes == 1:
        return mu.copy(), Wn.copy()
    chi = (mu[:, :, None] + sig[:, :, None] * GH_NODES[None, None, :]).reshape(n, -1)
    w = (Wn[:, :, None] * GH_W[None, None, :]).reshape(n, -1)
    return chi, w


def map_atom(Wn, mu):
    k = Wn.argmax(1)
    return mu[np.arange(len(Wn)), k][:, None], np.ones((len(Wn), 1)), k


def new_acc(variants):
    NP = len(PREDS)
    a = {
        "res_n": np.zeros(18),
        "hit_dep": np.zeros(18),
        "hit_bb": np.zeros(18),
        "pnat_dep": np.zeros(18),
        "pnat_bb": np.zeros(18),
        "chi_err_map": np.zeros(18),
        "conf": np.zeros((18, K, K)),
        "geom": np.zeros((18, 5)),
        "check_max": np.zeros(1),
        "check_bad": np.zeros(1),
        "n_struct": np.zeros(1),
    }
    for v in variants:
        a[v] = {
            "n": np.zeros(1),
            "err_hist": np.zeros((NP, ERR_BINS)),
            "type_err": np.zeros((NP, NT)),
            "type_n": np.zeros(NT),
            "dist_err": np.zeros((NP, ND)),
            "dist_n": np.zeros(ND),
            "joint": np.zeros((len(JOINT_PREDS), JOINT_BINS, JOINT_BINS)),
            "nat_hist": np.zeros(JOINT_BINS),
        }
    return a


def merge_acc(dst, src):
    for k, v in src.items():
        if isinstance(v, dict):
            merge_acc(dst[k], v)
        elif k == "check_max":
            dst[k] = np.maximum(dst[k], v)
        else:
            dst[k] = dst[k] + v


CTX = {}


def init_worker(lib, p):
    CTX["lib"], CTX["p"] = lib, p
    CTX["mu_cls"], CTX["valid_cls"] = class_means(lib)
    L18 = np.array([IDEAL[r][0] for r in RES3])
    A18 = np.radians([IDEAL[r][1] for r in RES3])
    if p.get("geometry"):
        for r, (l, a) in p["geometry"].items():
            L18[T18[r]], A18[T18[r]] = l, math.radians(a)
    CTX["len18"], CTX["ang18"] = L18, A18


def tau_atoms(CBi, CBj, CGi, CGj):
    return _dihedral_rad(
        CGi[:, :, None, :],
        CBi[:, None, None, :],
        CBj[:, None, None, :],
        CGj[:, None, :, :],
    )


def process_structure(split, sid, cif, cache, acc):
    p, lib = CTX["p"], CTX["lib"]
    nat = parse_native_structure(cif, sid)
    with np.load(cache) as z:
        seq_c, sa, fa, mac = (
            str(z["sequence"]),
            z["sidechain_angles"],
            z["frame_angles"],
            z["min_atom_contact"],
        )
    L = nat.length
    if seq_c != nat.sequence or sa.shape[0] != L:
        raise ValueError("cache/cif mismatch (sequence or length)")
    anch = residue_anchor_points(
        _np(nat.n_coords),
        _np(nat.ca_coords),
        _np(nat.atom_coords),
        nat.atom_res_idx,
        nat.atom_names,
        nat.res_names,
    )
    N, CA, CB, CG = (anch[k].astype(np.float64) for k in ("N", "CA", "CB", "CG"))
    C = _np(nat.c_coords).astype(np.float64)
    t18 = np.array([T18.get(str(r).strip().upper(), -1) for r in nat.res_names])
    usable = (t18 >= 0) & np.isfinite(np.concatenate([N, CA, CB, CG], 1)).all(1)
    if usable.sum() < 2:
        return []
    phi, psi = backbone_phi_psi(N, CA, C)
    chi_nat = np.full(L, np.nan)
    chi_nat[usable] = _dihedral_rad(N[usable], CA[usable], CB[usable], CG[usable])
    u = np.flatnonzero(usable)
    tu = t18[u]
    len_L = np.where(usable, CTX["len18"][np.maximum(t18, 0)], np.nan)
    ang_L = np.where(usable, CTX["ang18"][np.maximum(t18, 0)], np.nan)

    bl = np.linalg.norm(CG[u] - CB[u], axis=1)
    v1, v2 = CA[u] - CB[u], CG[u] - CB[u]
    ba = np.degrees(
        np.arccos(
            np.clip(
                (v1 * v2).sum(1)
                / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)),
                -1,
                1,
            )
        )
    )
    for tt in range(18):
        m = tu == tt
        if m.any():
            acc["geom"][tt] += [
                m.sum(),
                bl[m].sum(),
                (bl[m] ** 2).sum(),
                ba[m].sum(),
                (ba[m] ** 2).sum(),
            ]

    Wd, mud, sgd = lookup_dep(lib, tu, phi[u], psi[u])
    Wb, mub, sgb = lookup_bbind(lib, tu)
    mu_cls, valid_cls = CTX["mu_cls"][tu], CTX["valid_cls"][tu]
    dist_cls = np.where(valid_cls, circ_err_deg(chi_nat[u][:, None], mu_cls), np.inf)
    k_nat = dist_cls.argmin(1)
    ar = np.arange(len(u))
    k_dep, k_bb = Wd.argmax(1), Wb.argmax(1)
    for tt in range(18):
        m = tu == tt
        if m.any():
            acc["res_n"][tt] += m.sum()
            acc["hit_dep"][tt] += (k_dep[m] == k_nat[m]).sum()
            acc["hit_bb"][tt] += (k_bb[m] == k_nat[m]).sum()
            acc["pnat_dep"][tt] += Wd[ar, k_nat][m].sum()
            acc["pnat_bb"][tt] += Wb[ar, k_nat][m].sum()
            acc["chi_err_map"][tt] += circ_err_deg(
                chi_nat[u][m], mud[ar, k_dep][m]
            ).sum()
            np.add.at(acc["conf"][tt], (k_nat[m], k_dep[m]), 1)

    # candidate chi1 atoms per predictor, placed on the native backbone
    def full(chi, w):
        A = chi.shape[1]
        c = np.full((L, A), np.nan)
        ww = np.zeros((L, A))
        c[u], ww[u] = chi, w
        return c, ww

    atoms = {
        "ceiling": full(chi_nat[u][:, None], np.ones((len(u), 1))),
        "dun_map": full(*map_atom(Wd, mud)[:2]),
        "dun_mix": full(*mixture_atoms(Wd, mud, sgd, p["nodes"])),
        "bbind_map": full(*map_atom(Wb, mub)[:2]),
        "bbind_mix": full(*mixture_atoms(Wb, mub, sgb, p["nodes"])),
    }
    CGs = {k: place_cg(N, CA, CB, c, len_L, ang_L) for k, (c, _) in atoms.items()}
    W_ = {k: w for k, (_, w) in atoms.items()}
    nA = atoms["dun_mix"][0].shape[1]
    cand = np.arange(0, nA, p["nodes"])  # class-mean atoms (node 0) = median candidates

    i, j = np.triu_indices(L, 1)
    tau_nat = sa[i, j, 0].astype(np.float64)
    ok = usable[i] & usable[j] & np.isfinite(tau_nat)
    i, j, tau_nat = i[ok], j[ok], tau_nat[ok]
    if len(i) == 0:
        return []
    dcb = fa[i, j, 3]
    contact = mac[i, j] == 1
    with np.errstate(invalid="ignore"):
        frame_ok = (
            np.isfinite(fa[i, j, 0])
            & np.isfinite(fa[i, j, 1])
            & np.isfinite(fa[j, i, 1])
            & np.isfinite(fa[i, j, 2])
            & np.isfinite(fa[j, i, 2])
            & np.isfinite(dcb)
        )
        sc_ok = (
            np.isfinite(sa[i, j, 2])
            & (np.abs(np.sin(sa[i, j, 1])) >= p["sin_min"])
            & (np.abs(np.sin(sa[j, i, 1])) >= p["sin_min"])
        )
    sels = {
        "probe": contact & ((j - i) >= p["min_sep"]) & frame_ok & sc_ok,
        "all": np.isfinite(dcb) & (dcb <= p["all_max_dist"]),
    }

    # Check that cached tau agrees with the current gamma-atom extraction.
    chk = np.flatnonzero(sels["probe"] | sels["all"])[:3000]
    if len(chk):
        re = _dihedral_rad(CG[i[chk]], CB[i[chk]], CB[j[chk]], CG[j[chk]])
        d = circ_err_deg(re, tau_nat[chk]) * math.pi / 180
        acc["check_max"] = np.maximum(acc["check_max"], np.nanmax(d))
        acc["check_bad"] += float(np.nanmax(d) > 0.01)
    acc["n_struct"] += 1

    rows = []
    NB = len(p["bin_labels"])
    aa_code = CODE[np.frombuffer(seq_c.encode("ascii", "replace"), np.uint8)]
    sin_i = {nm: k for k, nm in enumerate(PREDS)}
    for v in p["variants"]:
        q_all = np.flatnonzero(sels[v])
        if len(q_all) == 0:
            continue
        a = acc[v]
        sums = np.zeros(len(PREDS))
        bsum, bcnt = np.zeros((len(PREDS), NB)), np.zeros(NB)
        for s in range(0, len(q_all), p["pair_chunk"]):
            q = q_all[s : s + p["pair_chunk"]]
            ii, jj, nt = i[q], j[q], tau_nat[q]
            CBi, CBj = CB[ii], CB[jj]
            tcode = PAIR_LUT[aa_code[ii], aa_code[jj]]
            sepb = np.searchsorted(
                p["seqsep_edges"], jj - ii, side="right"
            )  # probe-style bin of |i-j|
            err, ptau = {}, {}
            hist_w = {}
            for nm, key in (
                ("ceiling", "ceiling"),
                ("dun_map", "dun_map"),
                ("bbind_map", "bbind_map"),
            ):
                T = tau_atoms(CBi, CBj, CGs[key][ii], CGs[key][jj])[:, 0, 0]
                ptau[nm], err[nm] = T, circ_err_deg(T, nt)
                hist_w[nm] = (err[nm], np.ones(len(q)))
            for nm, key in (("dun_mix", "dun_mix"), ("bbind_mix", "bbind_mix")):
                T = tau_atoms(CBi, CBj, CGs[key][ii], CGs[key][jj])  # (P, A, B)
                pi_ = W_[key][ii][:, :, None] * W_[key][jj][:, None, :]
                E = circ_err_deg(T, nt[:, None, None])
                err[nm + "_exp"] = (pi_ * E).sum((1, 2))
                hist_w[nm + "_exp"] = (E.reshape(len(q), -1), pi_.reshape(len(q), -1))
                if nm == "dun_mix":
                    P_, A_, B_ = T.shape
                    Tf, pf = T.reshape(P_, -1), pi_.reshape(P_, -1)
                    ci = (cand[:, None] * B_ + cand[None, :]).ravel()
                    D = circ_err_deg(
                        Tf[:, ci, None], Tf[:, None, :]
                    )  # (P, candidates, atoms)
                    best = (D * pf[:, None, :]).sum(-1).argmin(1)
                    pm = Tf[np.arange(P_), ci[best]]
                    ptau["dun_mix_med"], err["dun_mix_med"] = pm, circ_err_deg(pm, nt)
                    hist_w["dun_mix_med"] = (err["dun_mix_med"], np.ones(P_))
            db = np.minimum(np.searchsorted(D_EDGES, dcb[q], side="right") - 1, ND - 1)
            tb = np.minimum(
                (
                    (np.arctan2(np.sin(nt), np.cos(nt)) + np.pi)
                    / (2 * np.pi)
                    * JOINT_BINS
                ).astype(int),
                JOINT_BINS - 1,
            )
            a["n"] += len(q)
            a["type_n"] += np.bincount(tcode, minlength=NT)
            a["dist_n"] += np.bincount(db, minlength=ND)
            a["nat_hist"] += np.bincount(tb, minlength=JOINT_BINS)
            bcnt += np.bincount(sepb, minlength=NB)
            for nm in PREDS:
                k = sin_i[nm]
                e = err[nm]
                sums[k] += e.sum()
                bsum[k] += np.bincount(sepb, e, NB)
                a["type_err"][k] += np.bincount(tcode, e, NT)
                a["dist_err"][k] += np.bincount(db, e, ND)
                ev, wv = hist_w[nm]
                eb = np.minimum((ev / (180.0 / ERR_BINS)).astype(int), ERR_BINS - 1)
                a["err_hist"][k] += np.bincount(
                    eb.ravel(), np.broadcast_to(wv, eb.shape).ravel(), ERR_BINS
                )
            for m_, nm in enumerate(JOINT_PREDS):
                pb = np.minimum(
                    (
                        (np.arctan2(np.sin(ptau[nm]), np.cos(ptau[nm])) + np.pi)
                        / (2 * np.pi)
                        * JOINT_BINS
                    ).astype(int),
                    JOINT_BINS - 1,
                )
                a["joint"][m_] += np.bincount(
                    tb * JOINT_BINS + pb, minlength=JOINT_BINS**2
                ).reshape(JOINT_BINS, JOINT_BINS)
        row = dict(
            split=split, structure_id=sid, variant=v, seqsep_bin="all", n=len(q_all)
        )
        row.update({f"mae_{nm}": sums[k] / len(q_all) for k, nm in enumerate(PREDS)})
        rows.append(row)
        for b_ in range(NB):
            if bcnt[b_] > 0:
                row = dict(
                    split=split,
                    structure_id=sid,
                    variant=v,
                    seqsep_bin=p["bin_labels"][b_],
                    n=int(bcnt[b_]),
                )
                row.update(
                    {f"mae_{nm}": bsum[k, b_] / bcnt[b_] for k, nm in enumerate(PREDS)}
                )
                rows.append(row)
    return rows


def run_chunk(task):
    split, items = task
    p = CTX["p"]
    acc = new_acc(p["variants"])
    rows, bad = [], []
    for sid, cif, cache in items:
        try:
            rows += process_structure(split, sid, cif, cache, acc)
        except Exception as e:
            bad.append((sid, f"{type(e).__name__}: {e}"))
    return split, acc, rows, bad


def _h(C):
    C = np.asarray(C, dtype=np.float64)
    N = C.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = C / N[..., None]
        h = -np.where(C > 0, p * np.log2(p), 0.0).sum(-1)
        mm = ((C > 0).sum(-1) - 1) / (2.0 * N * LN2)
    return np.where(N > 0, h, np.nan), np.where(N > 0, h + mm, np.nan), N


def mi_stats(C2):
    """C2 (groups, bins) -> H(bins), H(bins|group), MI, MI Miller-Madow (bits)."""
    C2 = np.asarray(C2, dtype=np.float64)
    C2 = C2[C2.sum(1) > 0]
    N = C2.sum()
    if N == 0:
        return dict(N=0, H=np.nan, Hc=np.nan, MI=np.nan, MI_mm=np.nan)
    H, Hm, _ = _h(C2.sum(0)[None, :])
    Ht, Htm, Nt = _h(C2)
    w = Nt / N
    Hc, Hcm = float((w * Ht).sum()), float((w * Htm).sum())
    return dict(
        N=float(N), H=float(H[0]), Hc=Hc, MI=float(H[0]) - Hc, MI_mm=float(Hm[0]) - Hcm
    )


def mi_null(C2, reps, rng):
    C2 = np.asarray(C2, dtype=np.float64)
    C2 = C2[C2.sum(1) > 0]
    N = int(C2.sum())
    if N == 0 or reps <= 0:
        return np.nan, np.nan
    P = np.outer(C2.sum(1), C2.sum(0)).ravel()
    P /= P.sum()
    v = [mi_stats(rng.multinomial(N, P).reshape(C2.shape))["MI"] for _ in range(reps)]
    return float(np.mean(v)), float(np.std(v))


def boot_ci(x, B, rng):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.nan, np.nan
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument(
        "--library",
        required=True,
        help="ALL.bbdep.rotamers.lib | directory of *.bbdep.rotamers.lib | chi1-grid .npz",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--n-workers", type=int, required=True, help="number of CPU processes"
    )
    ap.add_argument("--geometry-dir", default=None, help="default {exp-dir}/geometry")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument(
        "--variants", nargs="+", default=["probe"], choices=["probe", "all"]
    )
    ap.add_argument(
        "--nodes",
        type=int,
        default=3,
        choices=[1, 3],
        help="chi1 quadrature nodes per class (1 = class mean only)",
    )
    ap.add_argument(
        "--min-sep",
        type=int,
        default=0,
        help="use the same value as the probe run (--orient-min-sep)",
    )
    ap.add_argument(
        "--seqsep-edges",
        type=int,
        nargs="+",
        default=[7, 12, 24],
        help="sequence-separation bin edges of the probe (default 7 12 24 -> 0-7 7-12 12-24 24+)",
    )
    ap.add_argument("--sin-min", type=float, default=0.1)
    ap.add_argument(
        "--all-max-dist",
        type=float,
        default=float("inf"),
        help="CB-CB cutoff (A) for variant 'all'",
    )
    ap.add_argument(
        "--geometry-csv",
        default=None,
        help="columns res3,length,angle: override the idealised CB-CG geometry",
    )
    ap.add_argument("--pair-chunk", type=int, default=4000)
    ap.add_argument("--chunks-per-worker", type=int, default=4)
    ap.add_argument("--max-structures", type=int, default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--null-reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exp = Path(a.exp_dir)
    gdir = Path(a.geometry_dir) if a.geometry_dir else exp / "geometry"
    lib = read_library(a.library)
    if not str(a.library).endswith(".npz"):
        np.savez_compressed(out / "dunbrack_chi1_grid.npz", **lib)
    geom = None
    if a.geometry_csv:
        g = pd.read_csv(a.geometry_csv)
        geom = {r.res3: (r.length, r.angle) for r in g.itertuples()}
    blabels = bin_labels(a.seqsep_edges)
    p = dict(
        nodes=a.nodes,
        min_sep=a.min_sep,
        sin_min=a.sin_min,
        all_max_dist=a.all_max_dist,
        variants=a.variants,
        pair_chunk=a.pair_chunk,
        geometry=geom,
        seqsep_edges=np.asarray(a.seqsep_edges),
        bin_labels=blabels,
    )

    manifests = build_manifests_from_exp_dir(exp, data_dir=a.data_dir)
    splits = [s for s in (a.splits or list(manifests)) if manifests.get(s)]
    tasks, nstruct = [], {}
    for s in splits:
        items = [
            (sid, path, str(gdir / s / f"{sid}.npz"))
            for sid, path in sorted(manifests[s].items())
        ][: a.max_structures]
        items = [it for it in items if Path(it[2]).exists()]
        nstruct[s] = len(items)
        size = max(1, math.ceil(len(items) / (a.n_workers * a.chunks_per_worker)))
        tasks += [(s, items[k : k + size]) for k in range(0, len(items), size)]
    print(
        f"[dunbrack] splits={nstruct} tasks={len(tasks)} workers={a.n_workers} variants={a.variants} nodes={a.nodes} "
        f"bins={blabels} min_sep={a.min_sep}"
    )

    tot = {s: new_acc(a.variants) for s in splits}
    rows, bad, t0 = [], [], time.time()
    with mp.get_context("spawn").Pool(
        max(1, min(a.n_workers, len(tasks))), initializer=init_worker, initargs=(lib, p)
    ) as pool:
        for k, (s, acc, r, b) in enumerate(pool.imap_unordered(run_chunk, tasks), 1):
            merge_acc(tot[s], acc)
            rows += r
            bad += b
            if k % max(1, len(tasks) // 10) == 0 or k == len(tasks):
                print(f"[dunbrack] {k}/{len(tasks)} chunks ({time.time() - t0:.0f}s)")
    if bad:
        print(f"[dunbrack] WARNING {len(bad)} structure(s) failed; first 5: {bad[:5]}")
    live = [s for s in splits if tot[s]["n_struct"][0] > 0]
    if len(live) > 1:
        tot["pooled"] = new_acc(a.variants)
        for s in live:
            merge_acc(tot["pooled"], tot[s])
        live.append("pooled")
    dfb = pd.DataFrame(rows)
    dfb.to_csv(out / "per_structure_by_bin.csv", index=False)
    df = dfb[dfb["seqsep_bin"] == "all"].drop(columns="seqsep_bin")
    df.to_csv(out / "per_structure.csv", index=False)

    rng = np.random.default_rng(a.seed)
    summ, sbin, typ, dist, hist, mis, rec = [], [], [], [], [], [], []
    arrays = {}
    for s in live:
        d_s = df if s == "pooled" else df[df["split"] == s]
        db_s = dfb if s == "pooled" else dfb[dfb["split"] == s]
        T = tot[s]
        for v in a.variants:
            dv = d_s[d_s["variant"] == v]
            base = dv["mae_dun_map"].values
            for nm in PREDS:
                x = dv[f"mae_{nm}"].values
                lo, hi = boot_ci(x, a.boot, rng)
                dl, dh = boot_ci(x - base, a.boot, rng)
                micro = T[v]["type_err"][PREDS.index(nm)].sum() / max(
                    T[v]["type_n"].sum(), 1
                )
                summ.append(
                    dict(
                        split=s,
                        variant=v,
                        predictor=nm,
                        n_structures=len(x),
                        n_pairs=int(T[v]["type_n"].sum()),
                        mae_macro=float(np.mean(x)) if len(x) else np.nan,
                        ci_lo=lo,
                        ci_hi=hi,
                        mae_median=float(np.median(x)) if len(x) else np.nan,
                        mae_micro=micro,
                        delta_vs_dun_map=float(np.mean(x - base)) if len(x) else np.nan,
                        delta_ci_lo=dl,
                        delta_ci_hi=dh,
                    )
                )
                k = PREDS.index(nm)
                for ti in np.flatnonzero(T[v]["type_n"] > 0):
                    typ.append(
                        dict(
                            split=s,
                            variant=v,
                            predictor=nm,
                            type=TYPE_LABELS[ti],
                            n=int(T[v]["type_n"][ti]),
                            mae=T[v]["type_err"][k][ti] / T[v]["type_n"][ti],
                        )
                    )
                for di in np.flatnonzero(T[v]["dist_n"] > 0):
                    dist.append(
                        dict(
                            split=s,
                            variant=v,
                            predictor=nm,
                            d_lo=D_EDGES[di],
                            n=int(T[v]["dist_n"][di]),
                            mae=T[v]["dist_err"][k][di] / T[v]["dist_n"][di],
                        )
                    )
                for b_ in range(ERR_BINS):
                    hist.append(
                        dict(
                            split=s,
                            variant=v,
                            predictor=nm,
                            err_lo=b_ * 180 / ERR_BINS,
                            mass=T[v]["err_hist"][k][b_],
                        )
                    )
            # per sequence-separation bin (probe-style macro mean over structures + bootstrap CI)
            for b in ["all"] + blabels:
                dvb = db_s[(db_s["variant"] == v) & (db_s["seqsep_bin"] == b)]
                for nm in PREDS:
                    x = dvb[f"mae_{nm}"].values
                    if len(x) == 0:
                        continue
                    lo, hi = boot_ci(x, a.boot, rng)
                    sbin.append(
                        dict(
                            split=s,
                            variant=v,
                            seqsep_bin=b,
                            predictor=nm,
                            n_structures=len(x),
                            n_pairs=int(dvb["n"].sum()),
                            mae_macro=float(np.mean(x)),
                            ci_lo=lo,
                            ci_hi=hi,
                            mae_median=float(np.median(x)),
                            mae_micro=float(np.average(x, weights=dvb["n"].values)),
                        )
                    )
            for m_, nm in enumerate(JOINT_PREDS):
                J = T[v]["joint"][m_]
                st = mi_stats(J.T)  # groups = predicted bin, bins = native bin
                nm_, ns_ = mi_null(J.T, a.null_reps, rng)
                mis.append(
                    dict(
                        split=s,
                        variant=v,
                        predictor=nm,
                        N=st["N"],
                        H_native=st["H"],
                        H_native_given_pred=st["Hc"],
                        MI=st["MI"],
                        MI_mm=st["MI_mm"],
                        MI_null_mean=nm_,
                        MI_null_std=ns_,
                        MI_over_H=st["MI"] / st["H"] if st["N"] else np.nan,
                    )
                )
            arrays[f"err_hist__{s}__{v}"] = T[v]["err_hist"]
            arrays[f"joint__{s}__{v}"] = T[v]["joint"]
            arrays[f"nat_hist__{s}__{v}"] = T[v]["nat_hist"]
        n_ = np.maximum(T["res_n"], 1)
        for ti, r in enumerate(RES3):
            rec.append(
                dict(
                    split=s,
                    res3=r,
                    n_residues=int(T["res_n"][ti]),
                    acc_dep=T["hit_dep"][ti] / n_[ti],
                    acc_bbind=T["hit_bb"][ti] / n_[ti],
                    p_native_dep=T["pnat_dep"][ti] / n_[ti],
                    p_native_bbind=T["pnat_bb"][ti] / n_[ti],
                    chi1_err_map_deg=T["chi_err_map"][ti] / n_[ti],
                )
            )
        arrays[f"conf__{s}"] = T["conf"]
    g = tot["pooled"]["geom"] if "pooled" in tot else sum(tot[s]["geom"] for s in live)
    gr = []
    for ti, r in enumerate(RES3):
        n_, sl, sl2, sa_, sa2 = g[ti]
        if n_ > 0:
            gr.append(
                dict(
                    res3=r,
                    n=int(n_),
                    len_mean=sl / n_,
                    len_std=math.sqrt(max(sl2 / n_ - (sl / n_) ** 2, 0)),
                    ang_mean=sa_ / n_,
                    ang_std=math.sqrt(max(sa2 / n_ - (sa_ / n_) ** 2, 0)),
                    len_ideal=IDEAL[r][0],
                    ang_ideal=IDEAL[r][1],
                )
            )
    top = tot["pooled"] if "pooled" in tot else tot[live[0]]
    print(
        f"[dunbrack] native-tau consistency: max |recomputed - cached| = {top['check_max'][0]:.2e} rad; "
        f"{int(top['check_bad'][0])} structure(s) above 0.01 rad (should be ~0)"
    )
    for name, rr in (
        ("summary_mae", summ),
        ("summary_mae_by_bin", sbin),
        ("type_mae", typ),
        ("distance_mae", dist),
        ("err_hist", hist),
        ("mi_summary", mis),
        ("rotamer_recovery", rec),
        ("geometry_check", gr),
    ):
        pd.DataFrame(rr).to_csv(out / f"{name}.csv", index=False)
    np.savez_compressed(
        out / "dunbrack_arrays.npz",
        preds=np.array(PREDS),
        joint_preds=np.array(JOINT_PREDS),
        type_labels=np.array(TYPE_LABELS),
        res3=np.array(RES3),
        d_edges=D_EDGES,
        **arrays,
    )
    s_ = pd.DataFrame(sbin)
    print(
        s_[(s_["split"] == live[-1]) & (s_["predictor"] == "dun_map")][
            ["variant", "seqsep_bin", "n_structures", "mae_macro", "ci_lo", "ci_hi"]
        ].to_string(index=False)
    )
    print(f"[dunbrack] done -> {out}")


if __name__ == "__main__":
    main()
