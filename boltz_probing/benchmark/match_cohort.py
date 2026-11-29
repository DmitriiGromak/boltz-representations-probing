from __future__ import annotations

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import random
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from boltz_probing.core.native_structures import build_manifests_from_report
from boltz_probing.core.simple_bin_match import compute_features_parallel, stratum_key

_MP_CONTEXT = mp.get_context("spawn")

DEFAULT_REFERENCE_SPLITS = ["novel_both"]

PLOT_PARAMETERS = ["length", "rg", "helix_pct", "sheet_pct", "coil_pct"]


def apply_rg_bounds(
    all_features: dict,
    min_rg: float | None,
    max_rg: float | None,
) -> dict:
    """Apply radius-of-gyration bounds after feature extraction."""
    if min_rg is None and max_rg is None:
        return all_features

    filtered = {}
    for split, feats_by_id in all_features.items():
        kept = {}
        dropped = 0
        for sid, feats in feats_by_id.items():
            rg = feats["rg"]
            if min_rg is not None and rg < min_rg:
                dropped += 1
                continue
            if max_rg is not None and rg > max_rg:
                dropped += 1
                continue
            kept[sid] = feats
        filtered[split] = kept
        if dropped:
            print(
                f"[build_experiment_data] {split}: dropped {dropped}/{len(feats_by_id)} structures "
                f"outside Rg safety bound [{min_rg}, {max_rg}] (kept {len(kept)})"
            )
    return filtered


def group_by_stratum(
    feats_by_id: dict, length_step: float, rg_step: float, pct_step: float
) -> dict:
    grouped = {}
    for sid, feats in feats_by_id.items():
        key = stratum_key(feats, length_step, rg_step, pct_step)
        grouped.setdefault(key, []).append(sid)
    return grouped


def compute_local_ratios(grouped_by_split: dict) -> dict:
    """{split: {stratum: within-split share}}, each split's own ratios sum to 1."""
    per_split_local_ratio = {}
    for split, grouped in grouped_by_split.items():
        total = sum(len(ids) for ids in grouped.values())
        per_split_local_ratio[split] = {
            k: (len(ids) / total if total > 0 else 0.0) for k, ids in grouped.items()
        }
    return per_split_local_ratio


def compute_reference_ratio(
    per_split_local_ratio: dict, reference_splits: list
) -> dict:
    """
    Macro-average of per_split_local_ratio, restricted to `reference_splits`
    only -- every reference split counted equally regardless of raw size,
    and non-reference splits do not influence this ratio at all.
    """
    missing = [s for s in reference_splits if s not in per_split_local_ratio]
    if missing:
        raise ValueError(
            f"--reference-splits not found among available splits: {missing}"
        )

    all_strata = set()
    for s in reference_splits:
        all_strata.update(per_split_local_ratio[s].keys())

    n_ref = len(reference_splits)
    reference_ratio = {
        stratum: sum(
            per_split_local_ratio[s].get(stratum, 0.0) for s in reference_splits
        )
        / n_ref
        for stratum in all_strata
    }
    total = sum(reference_ratio.values())
    if total > 0:
        reference_ratio = {k: v / total for k, v in reference_ratio.items()}
    return reference_ratio


def allocate_by_target_ratio(weights: dict, capacity: dict, target_n: int) -> dict:
    """Allocate a sample under each stratum's capacity.

    Redistribute unfilled quotas to available strata in proportion to the
    reference weights.
    """
    allocation = {k: 0 for k in weights}
    remaining_capacity = {k: capacity.get(k, 0) for k in weights}
    remaining_target = min(target_n, sum(remaining_capacity.values()))
    active_weights = dict(weights)

    while remaining_target > 0:
        active = {
            k: w
            for k, w in active_weights.items()
            if w > 0 and remaining_capacity.get(k, 0) > 0
        }
        if not active:
            break
        total_w = sum(active.values())
        raw_shares = {k: remaining_target * (w / total_w) for k, w in active.items()}
        floor_shares = {
            k: min(int(np.floor(s)), remaining_capacity[k])
            for k, s in raw_shares.items()
        }
        leftover = remaining_target - sum(floor_shares.values())

        order = sorted(
            active.keys(), key=lambda k: raw_shares[k] - floor_shares[k], reverse=True
        )
        i = 0
        while leftover > 0 and i < len(order):
            k = order[i]
            if floor_shares[k] < remaining_capacity[k]:
                floor_shares[k] += 1
                leftover -= 1
            i += 1

        progressed = False
        for k, v in floor_shares.items():
            if v <= 0:
                continue
            allocation[k] += v
            remaining_capacity[k] -= v
            remaining_target -= v
            progressed = True

        if not progressed:
            break

    return allocation


def total_variation_distance(props_a: dict, props_b: dict) -> float:
    all_keys = set(props_a) | set(props_b)
    return 0.5 * sum(abs(props_a.get(k, 0.0) - props_b.get(k, 0.0)) for k in all_keys)


def sample_selected_ids(
    features_by_split: dict,
    length_step: float,
    rg_step: float,
    pct_step: float,
    target_n: int,
    seed: int,
    reference_splits: list,
):
    """
    Returns (selected_ids, ratio_rows, bin_allocation_rows, tvd_rows).
    Allocation for ALL 4 splits is driven by the macro-averaged ratio of
    ONLY `reference_splits`; non-reference splits are sampled toward it
    but don't contribute to defining it.
    """
    grouped_by_split = {
        split: group_by_stratum(feats_by_id, length_step, rg_step, pct_step)
        for split, feats_by_id in features_by_split.items()
    }
    per_split_local_ratio = compute_local_ratios(grouped_by_split)
    reference_ratio = compute_reference_ratio(per_split_local_ratio, reference_splits)

    ratio_rows = []
    for stratum, g in sorted(
        reference_ratio.items(), key=lambda kv: kv[1], reverse=True
    ):
        row = {"stratum": stratum, "reference_ratio": g}
        for split in grouped_by_split:
            row[f"local_ratio_{split}"] = per_split_local_ratio[split].get(stratum, 0.0)
        ratio_rows.append(row)

    selected = {}
    bin_allocation_rows = []
    achieved_ratio_by_split = {}

    for split_idx, (split, grouped) in enumerate(grouped_by_split.items()):
        capacity = {k: len(ids) for k, ids in grouped.items()}
        allocation = allocate_by_target_ratio(reference_ratio, capacity, target_n)

        rng = random.Random(seed + split_idx)
        chosen_ids = []
        for stratum, n_take in allocation.items():
            if n_take <= 0:
                continue
            pool = grouped[stratum]
            chosen = rng.sample(pool, n_take) if len(pool) > n_take else list(pool)
            chosen_ids.extend(chosen)
            bin_allocation_rows.append(
                {
                    "split": split,
                    "stratum": stratum,
                    "available": capacity.get(stratum, 0),
                    "reference_ratio": reference_ratio.get(stratum, 0.0),
                    "allocated": n_take,
                }
            )

        selected[split] = chosen_ids
        n_achieved = len(chosen_ids)
        achieved_ratio_by_split[split] = (
            {k: v / n_achieved for k, v in allocation.items() if v > 0}
            if n_achieved > 0
            else {}
        )

        is_reference = split in reference_splits
        shortfall = target_n - n_achieved
        tag = "reference split" if is_reference else "non-reference split"
        if shortfall > 0:
            print(
                f"[build_experiment_data] WARNING: {split} ({tag}) got {n_achieved}/{target_n} "
                f"(shortfall {shortfall}) -- some reference-common bins are underrepresented "
                f"or absent in this split's own pool."
            )
        else:
            print(
                f"[build_experiment_data] {split} ({tag}): selected {n_achieved}/{target_n}, "
                f"targeting the {'+'.join(reference_splits)} reference bin ratio."
            )

    tvd_rows = []
    for split_a, split_b in itertools.combinations(achieved_ratio_by_split.keys(), 2):
        tvd = total_variation_distance(
            achieved_ratio_by_split[split_a], achieved_ratio_by_split[split_b]
        )
        tvd_rows.append(
            {"split_a": split_a, "split_b": split_b, "total_variation_distance": tvd}
        )
        print(f"[build_experiment_data] achieved TVD {split_a} vs {split_b}: {tvd:.4f}")

    return selected, ratio_rows, bin_allocation_rows, tvd_rows


def plot_parameter_distributions(
    all_features: dict,
    selected: dict,
    exp_dir: Path,
    parameters: list | None = None,
) -> Path:
    """
    For each parameter in `parameters` (default PLOT_PARAMETERS), draws one
    figure with a KDE curve per split, using the raw continuous feature
    values of each split's ACHIEVED (post-sampling) selection -- i.e. the
    same structures that were actually copied into {exp_dir}/data/{split}.
    Produces len(parameters) PNGs, each with one line per split.
    """
    parameters = parameters or PLOT_PARAMETERS
    plots_dir = exp_dir / "sampling" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    splits = list(selected.keys())

    for param in parameters:
        fig, ax = plt.subplots(figsize=(8, 5))
        any_line = False

        # Shared x-range across splits for this parameter, for comparable curves.
        all_vals = []
        per_split_vals = {}
        for split in splits:
            feats_by_id = all_features.get(split, {})
            vals = np.array(
                [
                    feats_by_id[sid][param]
                    for sid in selected.get(split, [])
                    if sid in feats_by_id
                ],
                dtype=float,
            )
            per_split_vals[split] = vals
            if vals.size:
                all_vals.append(vals)

        if all_vals:
            concat = np.concatenate(all_vals)
            xmin, xmax = float(concat.min()), float(concat.max())
        else:
            xmin, xmax = 0.0, 1.0
        pad = (xmax - xmin) * 0.1 if xmax > xmin else 1.0
        xs = np.linspace(xmin - pad, xmax + pad, 300)

        for split in splits:
            vals = per_split_vals[split]
            if vals.size < 2 or np.allclose(vals, vals[0]):
                print(
                    f"[build_experiment_data] skipping KDE for {split}/{param}: "
                    f"insufficient variation ({vals.size} points)"
                )
                continue
            try:
                kde = gaussian_kde(vals)
                ys = kde(xs)
            except np.linalg.LinAlgError:
                print(
                    f"[build_experiment_data] skipping KDE for {split}/{param}: singular covariance"
                )
                continue
            ax.plot(xs, ys, label=f"{split} (n={vals.size})", linewidth=2)
            any_line = True

        ax.set_xlabel(param)
        ax.set_ylabel("density")
        ax.set_title(f"Post-sampling distribution of {param} by split")
        if any_line:
            ax.legend()
        fig.tight_layout()
        out_path = plots_dir / f"{param}_distribution.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    print(
        f"[build_experiment_data] Wrote {len(parameters)} distribution plots to {plots_dir}"
    )
    return plots_dir


def _copy_one(args):
    src, dst = args
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst, True, None
    except Exception as e:
        return dst, False, str(e)


def copy_selected_structures(
    raw_manifests: dict,
    selected: dict,
    exp_dir: Path,
    n_workers: int | None = None,
):
    jobs = []
    for split, ids in selected.items():
        split_dir = exp_dir / "data" / split
        for sid in ids:
            src = Path(raw_manifests[split][sid])
            dst = split_dir / f"{sid}.cif"
            jobs.append((src, dst))

    n_workers = n_workers or mp.cpu_count()
    n_workers = max(1, min(n_workers, len(jobs))) if jobs else 1
    n_ok, failures = 0, []
    with _MP_CONTEXT.Pool(processes=n_workers) as pool:
        for dst, ok, err in pool.imap_unordered(_copy_one, jobs):
            if ok:
                n_ok += 1
            else:
                failures.append((str(dst), err))
    if failures:
        print(
            f"[build_experiment_data] {len(failures)} copy failures (first 5): {failures[:5]}"
        )
    print(
        f"[build_experiment_data] Copied {n_ok}/{len(jobs)} structures into {exp_dir / 'data'}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build an experiment-local homogeneous dataset"
    )
    parser.add_argument("--report-csv", required=True)
    parser.add_argument(
        "--structures-dir",
        required=True,
        help="Source directory with post_cutoff/pre_cutoff",
    )
    parser.add_argument(
        "--exp-dir", required=True, help="Experiment parent dir, e.g. ./exp_1_homo_500"
    )
    parser.add_argument(
        "--target-n", type=int, default=500, help="Target structures per split"
    )
    parser.add_argument(
        "--reference-splits",
        nargs="+",
        default=DEFAULT_REFERENCE_SPLITS,
        help="Splits whose bin distributions are macro-averaged to define the shared "
        "sampling target. All 4 splits are then sampled TOWARD this target, but only "
        "these splits contribute to defining it. Default: novel_both",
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
        "--min-rg",
        type=float,
        default=None,
        help="Optional Rg (radius of gyration, Angstrom) safety lower bound (default: none). "
        "Applied as a post-filter after feature computation, since Rg is a computed "
        "value rather than something known before parsing (unlike length).",
    )
    parser.add_argument(
        "--max-rg",
        type=float,
        default=None,
        help="Optional Rg (radius of gyration, Angstrom) safety upper bound (default: none).",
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
        "--n-workers",
        type=int,
        default=None,
        help="CPU workers for features + file copy",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    sampling_dir = exp_dir / "sampling"
    sampling_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "results").mkdir(parents=True, exist_ok=True)

    raw_manifests = build_manifests_from_report(
        args.report_csv, args.structures_dir, max_structures=None
    )

    print(
        f"[build_experiment_data] Computing length/Rg/SS composition per split "
        f"(length safety bound: [{args.min_length}, {args.max_length}])..."
    )
    all_features = {
        split: compute_features_parallel(
            manifest, args.min_length, args.max_length, args.n_workers
        )
        for split, manifest in raw_manifests.items()
    }

    if args.min_rg is not None or args.max_rg is not None:
        print(
            f"[build_experiment_data] Applying Rg safety bound [{args.min_rg}, {args.max_rg}]..."
        )
        all_features = apply_rg_bounds(all_features, args.min_rg, args.max_rg)

    with (sampling_dir / "structure_features.csv").open("w", newline="") as f:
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

    print(
        f"[build_experiment_data] Reference splits for shared target ratio: {args.reference_splits}"
    )
    selected, ratio_rows, bin_allocation_rows, tvd_rows = sample_selected_ids(
        all_features,
        args.length_step,
        args.rg_step,
        args.pct_step,
        args.target_n,
        args.seed,
        args.reference_splits,
    )

    splits = list(all_features.keys())
    with (sampling_dir / "global_bin_ratios.csv").open("w", newline="") as f:
        fieldnames = [
            "stratum",
            "reference_ratio",
            *[f"local_ratio_{s}" for s in splits],
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ratio_rows)

    with (sampling_dir / "bin_allocation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "stratum",
                "available",
                "reference_ratio",
                "allocated",
            ],
        )
        writer.writeheader()
        writer.writerows(bin_allocation_rows)

    with (sampling_dir / "tvd_diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split_a", "split_b", "total_variation_distance"]
        )
        writer.writeheader()
        writer.writerows(tvd_rows)

    with (sampling_dir / "selected_manifest.json").open("w") as f:
        json.dump(
            {
                split: {sid: raw_manifests[split][sid] for sid in ids}
                for split, ids in selected.items()
            },
            f,
            indent=2,
        )

    plot_parameter_distributions(all_features, selected, exp_dir)

    copy_selected_structures(raw_manifests, selected, exp_dir, args.n_workers)

    print(
        f"[build_experiment_data] Done. Experiment data ready under {exp_dir / 'data'}/<split>/*.cif"
    )
    print(
        f"[build_experiment_data] Next: boltz_probing.experiments.capture_representations --exp-dir {exp_dir} ..."
    )


if __name__ == "__main__":
    main()
