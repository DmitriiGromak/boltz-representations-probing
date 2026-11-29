from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch

from boltz_probing.core.geometry_cache import load_split_geometry
from boltz_probing.core.geometry_chem import chem_pair_rows
from boltz_probing.core.geometry_orient import ORIENT_TARGET_NAMES, pair_orient_targets
from boltz_probing.core.probing import (
    AA_TO_IDX,
    AA_UNKNOWN_IDX,
    DEFAULT_SEQSEP_EDGES,
    flatten_pair_targets,
    pair_valid_mask,
    residue_contact_counts_by_bin,
    residue_counts_by_bin_from_matrix,
    seqsep_bin_labels,
    seqsep_bin_map,
)

_RESIDUE_CONTACT_SOURCES = ("atom_pairs", "min_atom", "ca")


def structure_order_path(work_dir: str, split: str) -> Path:
    return Path(work_dir) / split / "structure_order.npz"


def save_structure_order(work_dir: str, split: str, structure_ids: list[str]) -> None:
    """Save structure IDs in recorder group order."""
    path = structure_order_path(work_dir, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, structure_ids=np.asarray(structure_ids, dtype=object))


def load_structure_order(work_dir: str, split: str) -> list[str]:
    """Load the structure ID assigned to each recorder group."""
    path = structure_order_path(work_dir, split)
    if not path.exists():
        raise FileNotFoundError(
            f"No structure_order.npz found at {path}. This file is written once per split by "
            f"run_boltz_stage.py right after `boltz predict` finishes -- re-run it for this split "
            f"if the run was interrupted before this file was written."
        )
    with np.load(path, allow_pickle=True) as data:
        return [str(s) for s in data["structure_ids"]]


def _encode_aa(seq_chars: np.ndarray) -> np.ndarray:
    return np.array(
        [AA_TO_IDX.get(c, AA_UNKNOWN_IDX) for c in seq_chars], dtype=np.int8
    )


def _residue_contact_count_from_matrix(atom_contact_count: np.ndarray) -> np.ndarray:
    """(L,L) atom_contact_count -> (L,) total atom-atom contacts each residue
    makes with every OTHER residue (diagonal zeroed before summing, so a
    residue never counts contacts "with itself"). Kept for backward compatibility;
    residue_counts_by_bin_from_matrix(...)["all"] is numerically identical."""
    mat = np.array(atom_contact_count, dtype=np.float64, copy=True)
    np.fill_diagonal(mat, 0.0)
    return np.nansum(mat, axis=1)


def _residue_contact_by_bin(targets, seqsep_edges, source: str, distance: float):
    """-> {"all": (L,), "<bin>": (L,), ...} float32, or None if the structure has no cached all-atom metrics."""
    if source == "atom_pairs":
        if targets.min_atom_distance is None or targets.atom_contact_count is None:
            return None
        return residue_counts_by_bin_from_matrix(
            targets.atom_contact_count, seqsep_edges
        )
    if source == "min_atom":
        if targets.min_atom_distance is None:
            return None
        return residue_contact_counts_by_bin(
            targets.min_atom_distance, seqsep_edges, distance, require_positive=True
        )
    dmap = targets.distance_map
    dmap = dmap.numpy() if hasattr(dmap, "numpy") else np.asarray(dmap)
    return residue_contact_counts_by_bin(
        dmap, seqsep_edges, distance, require_positive=False
    )


def combine_checkpoint_with_geometry(
    rep_npz_path: str | Path,
    geometry_dir: str,
    work_dir: str | None = None,
    contact_threshold: float = 8.0,
    fa_rep_exclude_bonded_sep: int = 1,
    seqsep_edges=DEFAULT_SEQSEP_EDGES,
    n_workers: int | None = None,
    residue_contact_source: str = "atom_pairs",
    residue_contact_distance: float = 4.0,
    residue_contact_bins: bool = False,
) -> dict:
    """Align the recorded features with cached geometry targets.

    Returns
    -------
    dict
        Pair and residue feature matrices, aligned targets, and structure
        group indices. Optional single features include offsets by group.
        Residue contact counts can also be emitted by sequence-separation
        bin as `y_residue_contact_count__<bin>`.

    """
    if residue_contact_source not in _RESIDUE_CONTACT_SOURCES:
        raise ValueError(
            f"Unknown residue_contact_source {residue_contact_source!r}; "
            f"choices are {_RESIDUE_CONTACT_SOURCES}"
        )
    rc_labels = (
        (["all"] + seqsep_bin_labels(seqsep_edges)) if residue_contact_bins else ["all"]
    )

    rep_npz_path = Path(rep_npz_path)
    split = rep_npz_path.parent.parent.name
    if work_dir is None:
        work_dir = rep_npz_path.parent.parent.parent

    with np.load(rep_npz_path, allow_pickle=False) as f:
        rep = {k: f[k] for k in f.files}

    structure_ids = load_structure_order(work_dir, split)

    groups_pair = rep["groups_pair"]
    groups_residue = rep["groups_residue"]
    present_groups = sorted(
        set(np.unique(groups_pair).tolist()) | set(np.unique(groups_residue).tolist())
    )
    present_ids = [structure_ids[g] for g in present_groups if g < len(structure_ids)]

    geo = load_split_geometry(
        geometry_dir,
        split,
        present_ids,
        n_workers=n_workers,
        contact_threshold=contact_threshold,
        fa_rep_exclude_bonded_sep=fa_rep_exclude_bonded_sep,
    )

    has_single = "X_residue_single" in rep
    groups_residue_single = (
        rep.get("groups_residue_single", groups_residue) if has_single else None
    )
    groups_with_single = (
        set(np.unique(groups_residue_single).tolist()) if has_single else set()
    )

    per_length_cache = {}

    group_meta = []
    dropped, no_sequence, no_single, no_atom_metrics = [], [], [], []
    total_pairs = total_residues = 0

    for g in present_groups:
        if g >= len(structure_ids):
            dropped.append(f"<group {g} out of range>")
            continue
        sid = structure_ids[g]
        if sid not in geo:
            dropped.append(sid)
            continue
        length, targets = geo[sid]

        pmask = groups_pair == g
        rmask = groups_residue == g
        rmask_single = (groups_residue_single == g) if has_single else None
        n_pair_g = int(pmask.sum())
        n_res_g = int(rmask.sum())
        n_res_single_g = int(rmask_single.sum()) if has_single else 0

        if has_single and g not in groups_with_single:
            no_single.append(sid)

        if n_pair_g and n_pair_g != int(pair_valid_mask(length).sum().item()):
            raise ValueError(
                f"[{split}] structure {sid}: checkpoint has {n_pair_g} pair rows but the rebuilt "
                f"pair mask for length={length} has {int(pair_valid_mask(length).sum().item())}."
            )
        if n_res_g and n_res_g != length:
            raise ValueError(
                f"[{split}] structure {sid}: checkpoint has {n_res_g} residue rows but cached "
                f"geometry length is {length}."
            )
        if n_res_single_g and n_res_single_g != length:
            raise ValueError(
                f"[{split}] structure {sid}: checkpoint has {n_res_single_g} single-rep residue "
                f"rows but cached geometry length is {length}."
            )

        if length not in per_length_cache:
            valid = pair_valid_mask(length)
            bins = seqsep_bin_map(length, seqsep_edges)
            ii, jj = torch.meshgrid(
                torch.arange(length), torch.arange(length), indexing="ij"
            )
            idx_i = flatten_pair_targets(ii.float(), valid).astype(np.int64)
            idx_j = flatten_pair_targets(jj.float(), valid).astype(np.int64)
            seqsep_flat = flatten_pair_targets(bins.float(), valid).astype(np.int64)
            per_length_cache[length] = (seqsep_flat, idx_i, idx_j)
        seqsep_bins, idx_i, idx_j = per_length_cache[length]

        seq_arr = None
        if targets.sequence and len(targets.sequence) == length:
            seq_arr = np.array(list(targets.sequence))

        has_atom_metrics = targets.min_atom_distance is not None
        if not has_atom_metrics:
            no_atom_metrics.append(sid)

        residue_contact_by_bin = (
            _residue_contact_by_bin(
                targets, seqsep_edges, residue_contact_source, residue_contact_distance
            )
            if n_res_g
            else None
        )

        if n_pair_g:
            if seq_arr is not None:
                aa_i, aa_j = _encode_aa(seq_arr[idx_i]), _encode_aa(seq_arr[idx_j])
            else:
                aa_i = np.full(n_pair_g, AA_UNKNOWN_IDX, dtype=np.int8)
                aa_j = np.full(n_pair_g, AA_UNKNOWN_IDX, dtype=np.int8)
                no_sequence.append(sid)
        else:
            aa_i = aa_j = None

        if n_res_g:
            res_aa = (
                _encode_aa(seq_arr)
                if seq_arr is not None
                else np.full(n_res_g, AA_UNKNOWN_IDX, dtype=np.int8)
            )
        else:
            res_aa = None

        group_meta.append(
            dict(
                g=g,
                sid=sid,
                length=length,
                targets=targets,
                pmask=pmask,
                rmask=rmask,
                rmask_single=rmask_single,
                n_pair_g=n_pair_g,
                n_res_g=n_res_g,
                n_res_single_g=n_res_single_g,
                idx_i=idx_i,
                idx_j=idx_j,
                seqsep_bins=seqsep_bins if n_pair_g else None,
                aa_i=aa_i,
                aa_j=aa_j,
                res_aa=res_aa,
                has_atom_metrics=has_atom_metrics,
                residue_contact_by_bin=residue_contact_by_bin,
            )
        )
        total_pairs += n_pair_g
        total_residues += n_res_g

    if dropped:
        print(
            f"[combine] {rep_npz_path.name} ({split}): dropped {len(dropped)} structure(s) with no "
            f"current cached geometry (first 10: {dropped[:10]}) -- run run_geometry_stage.py to "
            f"refresh if these are unexpectedly missing/stale."
        )
    if no_sequence:
        print(
            f"[combine] {rep_npz_path.name} ({split}): {len(set(no_sequence))} structure(s) have no "
            f"cached `sequence` -- their rows get AA_UNKNOWN_IDX for the seq/position-only baselines "
            f"only (first 10: {sorted(set(no_sequence))[:10]})."
        )
    if no_single:
        print(
            f"[combine] {rep_npz_path.name} ({split}): {len(set(no_single))} of "
            f"{len(present_groups)} structure(s) have NO captured single representation for this "
            f"checkpoint -- their pairs will be EXCLUDED from the single_concat baseline "
            f"(first 10: {sorted(set(no_single))[:10]})."
        )
    if no_atom_metrics:
        print(
            f"[combine] {rep_npz_path.name} ({split}): {len(set(no_atom_metrics))} of "
            f"{len(present_groups)} structure(s) have no cached all-atom metrics "
            f"(min_atom_distance/min_atom_contact/residue_contact_count) -- their rows get NaN "
            f"for these targets only (excluded per-target at probe time, not dropped from "
            f"contact/clash/distance/burial) -- re-run run_geometry_stage.py to backfill "
            f"(first 10: {sorted(set(no_atom_metrics))[:10]})."
        )

    c_dtype, r_dtype = rep["X_pair"].dtype, rep["X_residue"].dtype
    c_dim, r_dim = rep["X_pair"].shape[1], rep["X_residue"].shape[1]
    single_dim = rep["X_residue_single"].shape[1] if has_single else None

    X_pair_out = np.empty((total_pairs, c_dim), dtype=c_dtype)
    y_contact_out = np.empty(total_pairs, dtype=np.float32)
    y_clash_out = np.empty(total_pairs, dtype=np.float32)
    y_distance_out = np.empty(total_pairs, dtype=np.float32)
    y_orient_out = np.full(
        (total_pairs, len(ORIENT_TARGET_NAMES)), np.nan, dtype=np.float32
    )
    y_cb_distance_out = np.full(total_pairs, np.nan, dtype=np.float32)
    y_min_atom_distance_out = np.full(total_pairs, np.nan, dtype=np.float32)
    y_min_atom_contact_out = np.full(total_pairs, np.nan, dtype=np.float32)
    groups_pair_out = np.empty(total_pairs, dtype=np.int64)
    seqsep_out = np.empty(total_pairs, dtype=np.int64)
    pair_i_out = np.empty(total_pairs, dtype=np.int64)
    pair_j_out = np.empty(total_pairs, dtype=np.int64)
    pair_aa_i_out = np.empty(total_pairs, dtype=np.int8)
    pair_aa_j_out = np.empty(total_pairs, dtype=np.int8)

    X_residue_out = np.empty((total_residues, r_dim), dtype=r_dtype)
    y_ss_out = np.empty(total_residues, dtype=np.int64)
    y_burial_out = np.empty(total_residues, dtype=np.float32)
    y_rc_out = {
        lab: np.full(total_residues, np.nan, dtype=np.float32) for lab in rc_labels
    }
    groups_residue_out = np.empty(total_residues, dtype=np.int64)
    residue_aa_out = np.empty(total_residues, dtype=np.int8)

    total_residues_single = (
        sum(m["n_res_single_g"] for m in group_meta) if has_single else 0
    )
    X_residue_single_out = (
        np.empty((total_residues_single, single_dim), dtype=r_dtype)
        if has_single
        else None
    )
    max_group = max(present_groups) if present_groups else -1
    residue_offset_by_group = (
        np.full(max_group + 1, -1, dtype=np.int64) if has_single else None
    )

    p_off = r_off = rs_off = 0
    chem_row_parts, chem_y_parts, chem_pi_parts, chem_pj_parts = [], [], [], []
    for m in group_meta:
        g, targets, pmask, rmask = m["g"], m["targets"], m["pmask"], m["rmask"]
        n_pair_g, n_res_g = m["n_pair_g"], m["n_res_g"]
        idx_i, idx_j = m["idx_i"], m["idx_j"]

        if n_pair_g:
            sl = slice(p_off, p_off + n_pair_g)
            X_pair_out[sl] = rep["X_pair"][pmask]
            y_contact_out[sl] = flatten_pair_targets(
                targets.contact_map, pair_valid_mask(m["length"])
            )
            y_clash_out[sl] = flatten_pair_targets(
                targets.clash_map, pair_valid_mask(m["length"])
            )
            y_distance_out[sl] = flatten_pair_targets(
                targets.distance_map, pair_valid_mask(m["length"])
            )
            if targets.frame_angles is not None:
                y_orient_out[sl], y_cb_distance_out[sl] = pair_orient_targets(
                    targets.frame_angles, targets.sidechain_angles, idx_i, idx_j
                )
            if m["has_atom_metrics"]:
                y_min_atom_distance_out[sl] = targets.min_atom_distance[
                    idx_i, idx_j
                ].astype(np.float32)
                y_min_atom_contact_out[sl] = targets.min_atom_contact[
                    idx_i, idx_j
                ].astype(np.float32)
            groups_pair_out[sl] = g
            seqsep_out[sl] = m["seqsep_bins"]
            pair_i_out[sl] = idx_i
            pair_j_out[sl] = idx_j
            pair_aa_i_out[sl] = m["aa_i"]
            pair_aa_j_out[sl] = m["aa_j"]
            if getattr(targets, "chem_contact_pairs", None) is not None:
                _cr, _cy, _cpi, _cpj = chem_pair_rows(
                    m["length"],
                    targets.chem_contact_pairs,
                    targets.chem_contact_modes,
                    targets.chem_class_present,
                )
                chem_row_parts.append(_cr + p_off)
                chem_y_parts.append(_cy)
                chem_pi_parts.append(_cpi)
                chem_pj_parts.append(_cpj)
            p_off += n_pair_g

        if n_res_g:
            sl = slice(r_off, r_off + n_res_g)
            X_residue_out[sl] = rep["X_residue"][rmask]
            y_ss_out[sl] = targets.secondary_structure
            y_burial_out[sl] = targets.burial
            if m["residue_contact_by_bin"] is not None:
                for lab in rc_labels:
                    y_rc_out[lab][sl] = m["residue_contact_by_bin"][lab]
            groups_residue_out[sl] = g
            residue_aa_out[sl] = m["res_aa"]
            r_off += n_res_g

        if has_single and m["n_res_single_g"]:
            sl_s = slice(rs_off, rs_off + m["n_res_single_g"])
            X_residue_single_out[sl_s] = rep["X_residue_single"][m["rmask_single"]]
            residue_offset_by_group[g] = rs_off
            rs_off += m["n_res_single_g"]

    split_name, recycle, layer = (
        str(rep["split"]),
        int(rep["recycle"]),
        int(rep["layer"]),
    )

    del rep, group_meta, per_length_cache
    gc.collect()

    combined = dict(
        split=split_name,
        recycle=recycle,
        layer=layer,
        structure_ids=structure_ids,
        X_pair=X_pair_out,
        y_contact=y_contact_out,
        y_clash=y_clash_out,
        y_distance=y_distance_out,
        y_orient=y_orient_out,
        y_cb_distance=y_cb_distance_out,
        y_min_atom_distance=y_min_atom_distance_out,
        y_min_atom_contact=y_min_atom_contact_out,
        groups_pair=groups_pair_out,
        seqsep_bin=seqsep_out,
        pair_i=pair_i_out,
        pair_j=pair_j_out,
        pair_aa_i=pair_aa_i_out,
        pair_aa_j=pair_aa_j_out,
        X_residue=X_residue_out,
        y_secondary_structure=y_ss_out,
        y_burial=y_burial_out,
        y_residue_contact_count=y_rc_out["all"],
        groups_residue=groups_residue_out,
        residue_aa=residue_aa_out,
    )
    for lab in rc_labels:
        if lab != "all":
            combined[f"y_residue_contact_count__{lab}"] = y_rc_out[lab]
    if chem_row_parts:
        combined["chem_row"] = np.concatenate(chem_row_parts)
        combined["y_chem"] = np.concatenate(chem_y_parts)
        combined["chem_pres_i"] = np.concatenate(chem_pi_parts)
        combined["chem_pres_j"] = np.concatenate(chem_pj_parts)
    else:
        combined["chem_row"] = np.zeros(0, dtype=np.int64)
        combined["y_chem"] = np.zeros((0, 8, 8), dtype=np.uint8)
        combined["chem_pres_i"] = np.zeros((0, 8), dtype=np.uint8)
        combined["chem_pres_j"] = np.zeros((0, 8), dtype=np.uint8)
    if has_single:
        combined["X_residue_single"] = X_residue_single_out
        combined["residue_offset_by_group"] = residue_offset_by_group
    return combined
