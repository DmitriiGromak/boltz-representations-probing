from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

from boltz_probing.core.geometry_cache import (
    all_field_signatures,
    compute_geometry_parallel,
    pending_structures,
    save_geometry_parallel,
)
from boltz_probing.core.native_structures import build_manifests_from_exp_dir


def run_geometry_stage(
    manifests: dict,
    geometry_dir: str,
    contact_threshold: float = 8.0,
    fa_rep_exclude_bonded_sep: int = 1,
    atom_contact_threshold: float = 4.0,
    n_workers: int | None = None,
    write_workers: int | None = None,
    resume: bool = True,
):
    write_workers = write_workers or n_workers or mp.cpu_count()
    field_sigs = all_field_signatures(
        contact_threshold, fa_rep_exclude_bonded_sep, atom_contact_threshold
    )
    print(f"[run_geometry_stage] per-field signatures: {field_sigs}")
    print(
        f"[run_geometry_stage] contact_threshold={contact_threshold}, "
        f"fa_rep_exclude_bonded_sep={fa_rep_exclude_bonded_sep}, "
        f"atom_contact_threshold={atom_contact_threshold}"
    )

    for split_name, manifest in manifests.items():
        if not manifest:
            print(f"[{split_name}] Empty manifest, skipping.")
            continue

        todo = pending_structures(
            geometry_dir, split_name, manifest, field_sigs, resume=resume
        )
        if not todo:
            print(
                f"[{split_name}] All {len(manifest)} structure(s) already fully cached and current, "
                f"skipping."
            )
            continue
        print(
            f"[{split_name}] {len(todo)}/{len(manifest)} structure(s) have at least one missing/stale "
            f"field -- computing/updating (only the affected fields per structure, not necessarily "
            f"everything)..."
        )

        computed = compute_geometry_parallel(
            todo,
            geometry_dir,
            split_name,
            contact_threshold=contact_threshold,
            fa_rep_exclude_bonded_sep=fa_rep_exclude_bonded_sep,
            atom_contact_threshold=atom_contact_threshold,
            field_sigs=field_sigs,
            n_workers=n_workers,
        )
        pending = [
            (geometry_dir, split_name, sid, arrays) for sid, arrays in computed.items()
        ]
        print(
            f"[{split_name}] Writing {len(pending)} geometry cache file(s) using "
            f"{min(write_workers, max(1, len(pending)))} process(es)..."
        )
        save_geometry_parallel(pending, write_workers)
        print(
            f"[{split_name}] Done ({len(pending)}/{len(todo)} updated, "
            f"{len(todo) - len(pending)} failed to compute)."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Stage 0: cache ground-truth geometry to disk"
    )
    parser.add_argument(
        "--exp-dir",
        required=True,
        help="Experiment dir populated by boltz_probing.benchmark.match_cohort, e.g. ./exp_1_homo_500",
    )
    parser.add_argument(
        "--geometry-dir", default=None, help="Defaults to {exp-dir}/geometry if not set"
    )
    parser.add_argument("--data-dir", default=None, help="Defaults to data if not set")
    parser.add_argument("--contact-threshold", type=float, default=8.0)
    parser.add_argument(
        "--fa-rep-exclude-bonded-sep",
        type=int,
        default=1,
        help="Residue pairs with |i-j| <= this are zeroed out in the fa_rep clash map.",
    )
    parser.add_argument(
        "--atom-contact-threshold",
        type=float,
        default=4.0,
        help="Distance (A) below which two ATOMS (not Ca) are considered contacting, "
        "for the new min_atom_distance/atom_contact_count/min_atom_contact fields.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help="CPU workers for geometry computation. Defaults to all CPU cores.",
    )
    parser.add_argument(
        "--write-workers",
        type=int,
        default=None,
        help="CPU workers for parallel cache-file writes. Defaults to --n-workers, "
        "then all CPU cores, if not set.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute and overwrite every field for every structure, ignoring "
        "whatever's already cached and current.",
    )
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    geometry_dir = args.geometry_dir or str(exp_dir / "geometry")
    data_dir = args.data_dir or "data"

    manifests = build_manifests_from_exp_dir(exp_dir, data_dir=data_dir)

    run_geometry_stage(
        manifests,
        geometry_dir,
        contact_threshold=args.contact_threshold,
        fa_rep_exclude_bonded_sep=args.fa_rep_exclude_bonded_sep,
        atom_contact_threshold=args.atom_contact_threshold,
        n_workers=args.n_workers,
        write_workers=args.write_workers,
        resume=not args.no_resume,
    )
    print(
        f"[done] Stage 0 complete. Geometry cached under {geometry_dir}/<split>/. "
        f"Run boltz_probing.experiments.capture_representations --exp-dir {exp_dir} --geometry-dir {geometry_dir} next."
    )


if __name__ == "__main__":
    main()
