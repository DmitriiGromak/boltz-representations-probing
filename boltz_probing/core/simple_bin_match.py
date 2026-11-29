from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from boltz_probing.core.geometry import (
    compute_phi_psi,
    secondary_structure_from_dihedrals,
)
from boltz_probing.core.native_structures import (
    build_manifests_from_report,
    parse_native_structure,
)

_MP_CONTEXT = mp.get_context("spawn")


def radius_of_gyration(ca_coords) -> float:
    coords = ca_coords.numpy() if hasattr(ca_coords, "numpy") else np.asarray(ca_coords)
    centroid = coords.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=1))))


def ss_percentages(ss_labels: np.ndarray) -> tuple[float, float, float]:
    """Plain (helix_pct, sheet_pct, coil_pct), ignoring the sum-to-100 constraint."""
    L = len(ss_labels)
    helix_pct = 100.0 * np.sum(ss_labels == 0) / L
    sheet_pct = 100.0 * np.sum(ss_labels == 1) / L
    coil_pct = 100.0 * np.sum(ss_labels == 2) / L
    return float(helix_pct), float(sheet_pct), float(coil_pct)


def _feature_worker_safe(args):
    pdb_path, structure_id, min_length, max_length = args
    try:
        native = parse_native_structure(pdb_path, structure_id)
        if min_length is not None and native.length < min_length:
            return structure_id, None
        if max_length is not None and native.length > max_length:
            return structure_id, None

        rg = radius_of_gyration(native.ca_coords)
        phi, psi = compute_phi_psi(
            native.n_coords, native.ca_coords.numpy(), native.c_coords
        )
        ss = secondary_structure_from_dihedrals(phi, psi)
        helix_pct, sheet_pct, coil_pct = ss_percentages(ss)
        return structure_id, dict(
            length=native.length,
            rg=rg,
            helix_pct=helix_pct,
            sheet_pct=sheet_pct,
            coil_pct=coil_pct,
        )
    except Exception as e:
        print(f"[feature_worker] {structure_id} failed: {e}")
        return structure_id, None


def compute_features_parallel(
    manifest: dict,
    min_length: int | None = None,
    max_length: int | None = None,
    n_workers: int | None = None,
) -> dict:
    n_workers = n_workers or mp.cpu_count()
    n_workers = max(1, min(n_workers, len(manifest))) if manifest else 1
    jobs = [(path, sid, min_length, max_length) for sid, path in manifest.items()]
    results, filtered_or_failed = {}, 0
    with _MP_CONTEXT.Pool(processes=n_workers) as pool:
        for sid, feats in pool.imap_unordered(_feature_worker_safe, jobs):
            if feats is None:
                filtered_or_failed += 1
                continue
            results[sid] = feats
    bound_desc = (
        f"[{min_length}, {max_length}]"
        if (min_length is not None or max_length is not None)
        else "no bound"
    )
    print(
        f"[compute_features_parallel] Kept {len(results)}/{len(manifest)} "
        f"(dropped {filtered_or_failed} outside safety bound {bound_desc} or failed to parse)"
    )
    return results


def fixed_bin(value: float, step: float, max_value: float | None = None) -> int:
    """Floor-bin on a fixed step, e.g. step=5 -> 0-5, 5-10, 10-15, ..."""
    if max_value is not None:
        value = min(
            value, max_value - 1e-9
        )  # keep exact upper edge (e.g. 100%) in the last bin
    return int(value // step)


def bin_label(bin_idx: int, step: float) -> str:
    lo, hi = bin_idx * step, (bin_idx + 1) * step
    return f"{lo:g}-{hi:g}"


def stratum_key(
    feats: dict, length_step: float, rg_step: float, pct_step: float
) -> tuple:
    return (
        fixed_bin(feats["length"], length_step),
        fixed_bin(feats["rg"], rg_step),
        fixed_bin(feats["helix_pct"], pct_step, max_value=100.0),
        fixed_bin(feats["sheet_pct"], pct_step, max_value=100.0),
        fixed_bin(feats["coil_pct"], pct_step, max_value=100.0),
    )


def build_strata(
    all_features: dict, length_step: float, rg_step: float, pct_step: float
):
    splits = list(all_features.keys())
    by_stratum = defaultdict(lambda: {s: [] for s in splits})
    for split, feats_by_id in all_features.items():
        for sid, feats in feats_by_id.items():
            key = stratum_key(feats, length_step, rg_step, pct_step)
            by_stratum[key][split].append(sid)
    return by_stratum, splits


def rank_strata(by_stratum: dict, splits: list) -> list[dict]:
    rows = []
    for key, per_split_ids in by_stratum.items():
        counts = {s: len(ids) for s, ids in per_split_ids.items()}
        quota = min(counts.values())
        rows.append(
            {
                "stratum": key,
                **{f"count_{s}": counts[s] for s in splits},
                "quota": quota,
            }
        )
    return sorted(rows, key=lambda r: r["quota"], reverse=True)


def select_and_sample(
    by_stratum: dict, ranked: list[dict], splits: list, seed: int, rank: int = 0
):
    """rank=0 picks the most populated stratum; rank=1 picks the runner-up, etc."""
    chosen = ranked[rank]
    key = chosen["stratum"]
    quota = chosen["quota"]
    rng = random.Random(seed)
    sampled = {}
    for s in splits:
        ids = by_stratum[key][s]
        sampled[s] = rng.sample(ids, quota) if len(ids) > quota else list(ids)
    return key, quota, sampled


def format_counts(row: dict, splits: list) -> str:
    parts = [f"{s}:{row['count_' + s]}" for s in splits]
    return "{" + ", ".join(parts) + "}"


def main():
    parser = argparse.ArgumentParser(
        description="Length/Rg/SS fixed-bin matching (single most populated bin)"
    )
    parser.add_argument("--report-csv", required=True)
    parser.add_argument("--structures-dir", required=True)
    parser.add_argument("--out-dir", default="./match_work")
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help="CPU workers for feature computation",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=None,
        help="Optional safety lower bound (default: none)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Optional safety upper bound (default: none)",
    )
    parser.add_argument(
        "--length-step", type=float, default=50.0, help="Length bin width in residues"
    )
    parser.add_argument(
        "--rg-step", type=float, default=5.0, help="Rg bin width in Angstrom"
    )
    parser.add_argument(
        "--pct-step",
        type=float,
        default=10.0,
        help="SS composition bin width in percent",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=0,
        help="0 = most populated stratum, 1 = runner-up, ...",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_manifests = build_manifests_from_report(
        args.report_csv, args.structures_dir, max_structures=None
    )

    print(
        f"[simple_bin_match] Computing length/Rg/SS composition per split "
        f"(safety bound: [{args.min_length}, {args.max_length}])..."
    )
    all_features = {
        split: compute_features_parallel(
            manifest, args.min_length, args.max_length, args.n_workers
        )
        for split, manifest in raw_manifests.items()
    }

    with (out_dir / "structure_features.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "structure_id",
                "length",
                "rg",
                "helix_pct",
                "sheet_pct",
                "coil_pct",
            ],
        )
        writer.writeheader()
        for split, feats_by_id in all_features.items():
            for sid, feats in feats_by_id.items():
                writer.writerow({"split": split, "structure_id": sid, **feats})

    by_stratum, splits = build_strata(
        all_features, args.length_step, args.rg_step, args.pct_step
    )
    ranked = rank_strata(by_stratum, splits)

    with (out_dir / "bin_diagnostics.csv").open("w", newline="") as f:
        fieldnames = ["stratum", *[f"count_{s}" for s in splits], "quota"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ranked)

    print(
        f"[simple_bin_match] {len(ranked)} non-empty "
        f"(length_bin, rg_bin, helix_bin, sheet_bin, coil_bin) strata found."
    )
    print(
        "[simple_bin_match] Top 5 candidate strata by quota (min count across splits):"
    )
    for row in ranked[:5]:
        l_b, rg_b, h_b, s_b, c_b = row["stratum"]
        print(
            f"    quota={row['quota']:4d}  length[{bin_label(l_b, args.length_step)}]  "
            f"Rg[{bin_label(rg_b, args.rg_step)}]  helix%[{bin_label(h_b, args.pct_step)}]  "
            f"sheet%[{bin_label(s_b, args.pct_step)}]  coil%[{bin_label(c_b, args.pct_step)}]  "
            f"counts={format_counts(row, splits)}"
        )

    chosen_key, quota, sampled = select_and_sample(
        by_stratum, ranked, splits, args.seed, args.rank
    )
    l_b, rg_b, h_b, s_b, c_b = chosen_key
    print(
        f"\n[simple_bin_match] Selected stratum (rank={args.rank}): "
        f"length[{bin_label(l_b, args.length_step)}]  Rg[{bin_label(rg_b, args.rg_step)}]  "
        f"helix%[{bin_label(h_b, args.pct_step)}]  sheet%[{bin_label(s_b, args.pct_step)}]  "
        f"coil%[{bin_label(c_b, args.pct_step)}]  "
        f"-> {quota} structures per split ({quota * len(splits)} total)"
    )

    matched_manifests = {
        split: {sid: raw_manifests[split][sid] for sid in ids}
        for split, ids in sampled.items()
    }
    with (out_dir / "matched_manifests.json").open("w") as f:
        json.dump(matched_manifests, f, indent=2)

    print(
        f"[simple_bin_match] Wrote matched_manifests.json, bin_diagnostics.csv, "
        f"structure_features.csv to {out_dir}"
    )


if __name__ == "__main__":
    main()
