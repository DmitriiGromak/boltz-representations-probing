from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

try:
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import is_aa
except ImportError:
    PDBParser = None  # only required for the min_atom_distance CA-agreement filter
    is_aa = None

_PRED_CA_CACHE: dict[tuple[str, str], np.ndarray] = {}
_PRED_CA_CACHE_LOCK = threading.Lock()


def _resolve_split_and_sid(split: str, structure_id: str) -> tuple[str, str]:
    """Undo build_mixture_data()'s "origin_split::sid" composite naming for anything path- or
    cache-related. Predicted PDBs live under their ORIGINAL split, keyed by the ORIGINAL structure ID.
    No-op for every real split."""
    if "::" in structure_id:
        origin_split, origin_sid = structure_id.split("::", 1)
        return origin_split, origin_sid
    return split, structure_id


def predicted_pdb_path(exp_dir: str, split: str, structure_id: str) -> Path:
    return (
        Path(exp_dir)
        / "results"
        / split
        / "boltz_results_yaml_inputs"
        / "predictions"
        / structure_id
        / f"{structure_id}_model_0.pdb"
    )


def _predicted_ca_coords(exp_dir: str, split: str, structure_id: str) -> np.ndarray:
    real_split, real_sid = _resolve_split_and_sid(split, structure_id)
    key = (real_split, real_sid)
    with _PRED_CA_CACHE_LOCK:
        if key in _PRED_CA_CACHE:
            return _PRED_CA_CACHE[key]

    if PDBParser is None:
        raise ImportError(
            "ca_agreement_filter requires biopython (pip install biopython)"
        )

    path = predicted_pdb_path(exp_dir, real_split, real_sid)
    parser = PDBParser(QUIET=True)  # Use a separate parser for each concurrent call.
    structure = parser.get_structure(real_sid, str(path))
    model0 = next(structure.get_models())
    all_chains = list(model0.get_chains())
    poly_chains = [c for c in all_chains if any(is_aa(r, standard=True) for r in c)]
    if len(poly_chains) != 1:
        raise ValueError(
            f"{path}: expected exactly 1 polypeptide chain in the PREDICTED structure, "
            f"found {len(poly_chains)} (of {len(all_chains)} total chain(s))."
        )
    coords = [
        res["CA"].get_coord()
        for res in poly_chains[0]
        if is_aa(res, standard=True) and "CA" in res
    ]
    if not coords:
        raise ValueError(f"No CA atoms in predicted structure: {path}")
    result = np.asarray(coords, dtype=np.float64)

    with _PRED_CA_CACHE_LOCK:
        _PRED_CA_CACHE[key] = result
    return result


def _precompute_predicted_ca_cache(exp_dir: str, split: str, needed_ids) -> None:
    if exp_dir is None:
        return
    needed_ids = list(needed_ids)
    logging.info(
        f"[probing] {split}: warming predicted-CA cache for {len(needed_ids)} structure(s) "
        f"(sequential, before any thread-parallel leaf runs)..."
    )
    n_ok = n_failed = n_reused = 0
    for sid in needed_ids:
        real_split, real_sid = _resolve_split_and_sid(split, sid)
        already_cached = (real_split, real_sid) in _PRED_CA_CACHE
        try:
            _predicted_ca_coords(exp_dir, split, sid)
            n_reused += int(already_cached)
            n_ok += 1
        except Exception as e:
            n_failed += 1
            logging.debug(
                f"[probing] {split}/{sid} (resolved -> {real_split}/{real_sid}): predicted-CA "
                f"precompute failed ({type(e).__name__}: {e}) -- will be re-attempted (and "
                f"logged again) inside predicted_ca_distance_rows when actually used."
            )
    logging.info(
        f"[probing] {split}: predicted-CA cache warm done -- {n_ok} ok ({n_reused} reused from "
        f"an already-cached origin split, e.g. mixture rows sharing a structure with a real "
        f"split), {n_failed} failed (failed structures will be gracefully skipped for "
        f"min_atom_distance)."
    )


def predicted_ca_distance_rows(
    exp_dir: str,
    split: str,
    structure_ids: list[str],
    groups: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
) -> np.ndarray:
    out = np.full(len(groups), np.nan, dtype=np.float64)
    for g in np.unique(groups):
        if g >= len(structure_ids):
            continue
        sid = structure_ids[g]
        sel = groups == g
        try:
            coords = _predicted_ca_coords(exp_dir, split, sid)
        except Exception as e:
            real_split, real_sid = _resolve_split_and_sid(split, sid)
            logging.warning(
                f"[probing] {sid} (resolved -> {real_split}/{real_sid}): failed to parse "
                f"predicted structure ({type(e).__name__}: {e}) -- skipping this structure "
                f"for the CA-agreement filter."
            )
            continue
        i_idx, j_idx = pair_i[sel], pair_j[sel]
        if coords.shape[0] <= max(int(i_idx.max()), int(j_idx.max())):
            real_split, real_sid = _resolve_split_and_sid(split, sid)
            logging.warning(
                f"[probing] {sid} (resolved -> {real_split}/{real_sid}): predicted PDB has "
                f"{coords.shape[0]} CA atoms but native-derived indices go up to "
                f"{max(int(i_idx.max()), int(j_idx.max()))} -- skipping this structure "
                f"for the CA-agreement filter."
            )
            continue
        out[sel] = np.linalg.norm(coords[i_idx] - coords[j_idx], axis=1)
    return out


def ca_agreement_filter(
    exp_dir: str,
    split: str,
    structure_ids: list[str],
    groups: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    native_ca_distance: np.ndarray,
    tol: float = 0.001,
) -> np.ndarray:
    pred = predicted_ca_distance_rows(
        exp_dir, split, structure_ids, groups, pair_i, pair_j
    )
    return np.abs(pred - np.asarray(native_ca_distance)) <= tol


def contacts_only_filter(
    native_ca_distance: np.ndarray, contact_threshold: float = 8.0
) -> np.ndarray:
    return np.asarray(native_ca_distance) < contact_threshold


def nonzero_filter(y: np.ndarray) -> np.ndarray:
    return np.asarray(y) > 0


def _extra_mask_for(filter_name, data, sl, exp_dir, contact_threshold, ca_tol):
    if filter_name is None:
        return None
    if filter_name == "contacts_only":
        return contacts_only_filter(data["y_distance"][sl], contact_threshold)
    if filter_name == "ca_agreement":
        if exp_dir is None:
            logging.warning(
                "[probing] ca_agreement filter requested but exp_dir=None -- skipping "
                "min_atom_distance entirely for this checkpoint."
            )
            return np.zeros(int(sl.sum()), dtype=bool)
        return ca_agreement_filter(
            exp_dir,
            str(data["split"]),
            data["structure_ids"],
            data["groups_pair"][sl],
            data["pair_i"][sl],
            data["pair_j"][sl],
            data["y_distance"][sl],
            tol=ca_tol,
        )
    raise ValueError(f"Unknown filter: {filter_name}")


def _extra_mask_for_residue(filter_name, y):
    if filter_name is None:
        return None
    if filter_name == "nonzero":
        return nonzero_filter(y)
    raise ValueError(f"Unsupported residue-level filter: {filter_name!r}")
