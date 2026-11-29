from __future__ import annotations

import hashlib
import inspect
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from boltz_probing.core import geometry as _geometry_module
from boltz_probing.core.geometry import (
    ALL_GEOMETRY_FIELDS,
    GeometricTargets,
    compute_geometric_targets,
)
from boltz_probing.core.native_structures import parse_native_structure

_MP_CONTEXT = mp.get_context("spawn")


_FIELD_DEPS = {
    "distance_map": ["distance_map_from_ca"],
    "contact_map": ["distance_map_from_ca", "contact_map_from_ca"],
    "clash_map": [
        "clash_map_from_fa_rep",
        "_load_rosetta_pose",
        "_write_clean_pdb_for_rosetta",
        "_clean_residues_for_rosetta",
    ],
    "secondary_structure": [
        "compute_phi_psi",
        "_dihedral",
        "secondary_structure_from_dihedrals",
    ],
    "burial": ["contact_number_burial"],
    "min_atom_distance": ["compute_all_atom_pair_metrics"],
    "atom_contact_count": ["compute_all_atom_pair_metrics"],
    "min_atom_contact": ["compute_all_atom_pair_metrics", "min_atom_contact_map"],
    "radius_of_gyration": ["radius_of_gyration"],
    "frame_angles": [
        "residue_anchor_points",
        "gamma_atom_name",
        "_dihedral_rad",
        "_angle_rad",
        "compute_frame_angles",
    ],
    "sidechain_angles": [
        "residue_anchor_points",
        "gamma_atom_name",
        "_dihedral_rad",
        "_angle_rad",
        "compute_sidechain_angles",
    ],
    "chem_class_present": ["atom_class_code", "compute_chem_contact_modes"],
    "chem_contact_pairs": ["atom_class_code", "compute_chem_contact_modes"],
    "chem_contact_modes": ["atom_class_code", "compute_chem_contact_modes"],
}


_FIELD_PARAM_KEYS = {
    "contact_map": ("contact_threshold",),
    "clash_map": ("fa_rep_exclude_bonded_sep",),
    "min_atom_distance": ("atom_contact_threshold",),
    "atom_contact_count": ("atom_contact_threshold",),
    "min_atom_contact": ("atom_contact_threshold",),
    "chem_contact_pairs": ("atom_contact_threshold",),
    "chem_contact_modes": ("atom_contact_threshold",),
}


def _field_signature(field: str, params: dict) -> str:
    h = hashlib.sha256()
    for fn_name in _FIELD_DEPS[field]:
        h.update(inspect.getsource(getattr(_geometry_module, fn_name)).encode("utf-8"))
    for key in _FIELD_PARAM_KEYS.get(field, ()):
        h.update(f"|{key}={params[key]}".encode("utf-8"))
    return h.hexdigest()[:16]


def all_field_signatures(
    contact_threshold: float = 8.0,
    fa_rep_exclude_bonded_sep: int = 1,
    atom_contact_threshold: float = 4.0,
) -> dict:
    """Compute cache signatures from each field's dependencies and parameters."""
    params = dict(
        contact_threshold=contact_threshold,
        fa_rep_exclude_bonded_sep=fa_rep_exclude_bonded_sep,
        atom_contact_threshold=atom_contact_threshold,
    )
    return {field: _field_signature(field, params) for field in ALL_GEOMETRY_FIELDS}


def geometry_path(geometry_dir: str, split: str, structure_id: str) -> Path:
    return Path(geometry_dir) / split / f"{structure_id}.npz"


def _load_raw(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    except Exception:
        return None  # corrupt/partial file -- treat as fully missing


def missing_or_stale_fields(path: Path, field_sigs: dict) -> set:
    """Returns the subset of field_sigs' keys that are absent from the cached
    file at `path`, or present but signed with a now-outdated signature."""
    raw = _load_raw(path)
    if raw is None:
        return set(field_sigs.keys())
    needed = set()
    for field, sig in field_sigs.items():
        sig_key = f"{field}_sig"
        if field not in raw or sig_key not in raw or str(raw[sig_key]) != sig:
            needed.add(field)
    return needed


def geometry_is_current(
    geometry_dir: str, split: str, structure_id: str, field_sigs: dict
) -> bool:
    path = geometry_path(geometry_dir, split, structure_id)
    return len(missing_or_stale_fields(path, field_sigs)) == 0


def pending_structures(
    geometry_dir: str,
    split: str,
    manifest: dict,
    field_sigs: dict,
    resume: bool = True,
) -> dict:
    """Return structures that need fields recomputed under the current signatures."""
    if not resume:
        return dict(manifest)
    return {
        sid: path
        for sid, path in manifest.items()
        if not geometry_is_current(geometry_dir, split, sid, field_sigs)
    }


_FIELD_CASTERS = {
    "contact_map": lambda v: v.numpy().astype(np.float32),
    "clash_map": lambda v: v.numpy().astype(np.float32),
    "distance_map": lambda v: v.numpy().astype(np.float32),
    "secondary_structure": lambda v: np.asarray(v, dtype=np.int64),
    "burial": lambda v: np.asarray(v, dtype=np.float32),
    "min_atom_distance": lambda v: np.asarray(v, dtype=np.float32),
    "atom_contact_count": lambda v: np.asarray(v, dtype=np.int32),
    "min_atom_contact": lambda v: np.asarray(v, dtype=np.float32),
    "radius_of_gyration": lambda v: np.float32(v),
    "frame_angles": lambda v: np.asarray(v, dtype=np.float32),
    "sidechain_angles": lambda v: np.asarray(v, dtype=np.float32),
    "chem_class_present": lambda v: np.asarray(v, dtype=np.uint8),
    "chem_contact_pairs": lambda v: np.asarray(v, dtype=np.int32),
    "chem_contact_modes": lambda v: np.asarray(v, dtype=np.uint8),
}


def _compute_geometry_worker(args):
    (
        pdb_path,
        structure_id,
        contact_threshold,
        fa_rep_exclude_bonded_sep,
        atom_contact_threshold,
        field_sigs,
        cache_path_str,
    ) = args
    cache_path = Path(cache_path_str)
    try:
        needed = missing_or_stale_fields(cache_path, field_sigs)
        if not needed:
            return structure_id, None, "unchanged"

        old = _load_raw(cache_path) or {}
        native = parse_native_structure(pdb_path, structure_id)
        targets = compute_geometric_targets(
            native.ca_coords,
            native.n_coords,
            native.c_coords,
            pdb_path,
            native.length,
            contact_threshold=contact_threshold,
            fa_rep_exclude_bonded_sep=fa_rep_exclude_bonded_sep,
            sequence=native.sequence,
            atom_coords=native.atom_coords,
            atom_res_idx=native.atom_res_idx,
            atom_contact_threshold=atom_contact_threshold,
            only_fields=needed,
            atom_names=native.atom_names,
            res_names=native.res_names,
        )

        arrays = dict(old)  # Preserve fields outside this update.
        arrays["length"] = np.int64(native.length)
        arrays["sequence"] = np.str_(native.sequence if native.sequence else "")

        target_values = dict(
            contact_map=targets.contact_map,
            clash_map=targets.clash_map,
            distance_map=targets.distance_map,
            secondary_structure=targets.secondary_structure,
            burial=targets.burial,
            min_atom_distance=targets.min_atom_distance,
            atom_contact_count=targets.atom_contact_count,
            min_atom_contact=targets.min_atom_contact,
            radius_of_gyration=targets.radius_of_gyration,
            frame_angles=targets.frame_angles,
            sidechain_angles=targets.sidechain_angles,
            chem_class_present=targets.chem_class_present,
            chem_contact_pairs=targets.chem_contact_pairs,
            chem_contact_modes=targets.chem_contact_modes,
        )
        for field in needed:
            arrays[field] = _FIELD_CASTERS[field](target_values[field])
            arrays[f"{field}_sig"] = np.str_(field_sigs[field])

        return structure_id, arrays, None
    except Exception as e:
        return structure_id, None, f"{type(e).__name__}: {e}"


def compute_geometry_parallel(
    manifest: dict,
    geometry_dir: str,
    split: str,
    contact_threshold: float = 8.0,
    fa_rep_exclude_bonded_sep: int = 1,
    atom_contact_threshold: float = 4.0,
    field_sigs: dict | None = None,
    n_workers=None,
) -> dict:
    """
    manifest: {structure_id: pdb_path}, already filtered to structures
    with >=1 missing/stale field (see pending_structures). Returns
    {structure_id: arrays_dict} -- arrays_dict is the FULL merged set
    (old untouched fields + newly (re)computed ones), ready to overwrite
    the cache file directly.
    """
    field_sigs = field_sigs or all_field_signatures(
        contact_threshold, fa_rep_exclude_bonded_sep, atom_contact_threshold
    )
    n_workers = n_workers or mp.cpu_count()
    n_workers = max(1, min(n_workers, len(manifest))) if manifest else 1
    jobs = [
        (
            path,
            sid,
            contact_threshold,
            fa_rep_exclude_bonded_sep,
            atom_contact_threshold,
            field_sigs,
            str(geometry_path(geometry_dir, split, sid)),
        )
        for sid, path in manifest.items()
    ]
    results, failed, unchanged = {}, [], 0
    with _MP_CONTEXT.Pool(processes=n_workers) as pool:
        for sid, arrays, err in pool.imap_unordered(_compute_geometry_worker, jobs):
            if err == "unchanged":
                unchanged += 1
                continue
            if arrays is None:
                failed.append((sid, err))
                continue
            results[sid] = arrays
    if unchanged:
        print(
            f"[compute_geometry_parallel] {unchanged} structure(s) already fully current "
            f"(no fields needed recomputing)."
        )
    if failed:
        print(
            f"[compute_geometry_parallel] {len(failed)} structure(s) failed to parse/compute "
            f"(first 10: {failed[:10]})"
        )
    return results


def _write_geometry_worker(args) -> str:
    geometry_dir, split, structure_id, arrays = args
    path = geometry_path(geometry_dir, split, structure_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return f"[{split}] Cached geometry for {structure_id} -> {path} (L={int(arrays['length'])})"


def save_geometry_parallel(pending: list, write_workers: int) -> None:
    """pending: list of (geometry_dir, split, structure_id, arrays)."""
    if not pending:
        return
    n_workers = max(1, min(write_workers, len(pending)))
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=_MP_CONTEXT) as executor:
        futures = [executor.submit(_write_geometry_worker, item) for item in pending]
        for future in as_completed(futures):
            try:
                print(future.result())
            except Exception as e:
                print(f"[write_geometry] FAILED: {e}")


def _load_geometry_worker(args):
    geometry_dir, split, structure_id, field_sigs = args
    path = geometry_path(geometry_dir, split, structure_id)
    raw = _load_raw(path)
    if raw is None:
        return structure_id, None, "missing"

    if field_sigs is not None:
        needed = missing_or_stale_fields(path, field_sigs)
        if needed:
            return structure_id, None, "stale"

    sequence = str(raw["sequence"]) if "sequence" in raw else None
    if sequence == "":
        sequence = None

    targets = GeometricTargets(
        contact_map=torch.from_numpy(raw["contact_map"]),
        clash_map=torch.from_numpy(raw["clash_map"]),
        distance_map=torch.from_numpy(raw["distance_map"]),
        secondary_structure=raw["secondary_structure"],
        burial=raw["burial"],
        sequence=sequence,
        min_atom_distance=raw.get("min_atom_distance"),
        atom_contact_count=raw.get("atom_contact_count"),
        min_atom_contact=raw.get("min_atom_contact"),
        radius_of_gyration=(
            float(raw["radius_of_gyration"]) if "radius_of_gyration" in raw else None
        ),
        frame_angles=raw.get("frame_angles"),
        sidechain_angles=raw.get("sidechain_angles"),
        chem_class_present=raw.get("chem_class_present"),
        chem_contact_pairs=raw.get("chem_contact_pairs"),
        chem_contact_modes=raw.get("chem_contact_modes"),
    )
    length = int(raw["length"])
    return structure_id, (length, targets), None


def load_split_geometry(
    geometry_dir: str,
    split: str,
    structure_ids,
    n_workers=None,
    contact_threshold: float = 8.0,
    fa_rep_exclude_bonded_sep: int = 1,
    atom_contact_threshold: float = 4.0,
    check_signature: bool = True,
) -> dict:
    """
    Reads cached geometry for every structure_id in `structure_ids`,
    in parallel. Returns {structure_id: (length, GeometricTargets)} for
    whatever was found AND fully current (every field's signature
    matches); missing or STALE (any field outdated) ids are omitted and
    reported separately.
    """
    structure_ids = list(structure_ids)
    if not structure_ids:
        return {}
    field_sigs = (
        all_field_signatures(
            contact_threshold, fa_rep_exclude_bonded_sep, atom_contact_threshold
        )
        if check_signature
        else None
    )
    n_workers = n_workers or mp.cpu_count()
    n_workers = max(1, min(n_workers, len(structure_ids)))
    jobs = [(geometry_dir, split, sid, field_sigs) for sid in structure_ids]
    results, missing, stale = {}, [], []
    with _MP_CONTEXT.Pool(processes=n_workers) as pool:
        for sid, value, status in pool.imap_unordered(_load_geometry_worker, jobs):
            if value is not None:
                results[sid] = value
            elif status == "stale":
                stale.append(sid)
            else:
                missing.append(sid)
    if missing:
        print(
            f"[load_split_geometry] {len(missing)} structure(s) have no cached geometry under "
            f"{geometry_dir}/{split}/ (first 10: {sorted(missing)[:10]}) -- "
            f"run run_geometry_stage.py first."
        )
    if stale:
        print(
            f"[load_split_geometry] {len(stale)} structure(s) have at least one STALE field under "
            f"{geometry_dir}/{split}/ (first 10: {sorted(stale)[:10]}) -- re-run run_geometry_stage.py "
            f"(only the stale fields will actually be recomputed for them, not everything)."
        )
    return results
