from __future__ import annotations

import multiprocessing as mp

from boltz_probing.core.native_structures import parse_native_structure

_MP_CONTEXT = mp.get_context("spawn")


def _length_worker(args):
    pdb_path, structure_id = args
    try:
        native = parse_native_structure(pdb_path, structure_id)
        return structure_id, native.length, None
    except Exception as e:
        return structure_id, None, f"{type(e).__name__}: {e}"


def compute_structure_lengths(manifest: dict, n_workers=None) -> dict:
    """Read resolved residue counts directly from the manifest's structure files."""
    n_workers = n_workers or mp.cpu_count()
    n_workers = max(1, min(n_workers, len(manifest))) if manifest else 1
    jobs = [(path, sid) for sid, path in manifest.items()]
    results, failed = {}, []
    with _MP_CONTEXT.Pool(processes=n_workers) as pool:
        for sid, length, err in pool.imap_unordered(_length_worker, jobs):
            if length is None:
                failed.append((sid, err))
                continue
            results[sid] = length
    if failed:
        print(
            f"[compute_structure_lengths] {len(failed)} structure(s) failed to parse "
            f"(first 10: {failed[:10]})"
        )
    return results
