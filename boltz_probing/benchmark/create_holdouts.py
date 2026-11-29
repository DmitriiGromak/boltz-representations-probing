from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

COVARIATES = ("length", "radius_of_gyration", "frac_helix", "frac_sheet")


def _discover_splits(work_dir: str) -> list[str]:
    """Every split with at least one *.npz under {work_dir}/{split}/reps/."""
    splits = sorted(
        {
            p.parent.parent.name
            for p in Path(work_dir).glob("*/reps/recycle*_layer*.npz")
        }
    )
    if not splits:
        raise ValueError(
            f"No checkpoints found under {work_dir}/*/reps/recycle*_layer*.npz -- "
            f"pass --splits explicitly if your layout differs."
        )
    return splits


def _structure_covariates(structure_ids, geo: dict):
    kept_ids, length_l, rg_l, helix_l, sheet_l = [], [], [], [], []
    for sid in structure_ids:
        if sid not in geo:
            continue
        length, targets = geo[sid]
        rg = getattr(targets, "radius_of_gyration", None)
        if rg is None:
            print(
                f"[build_balanced_holdout] {sid}: no cached radius_of_gyration -- excluded from "
                f"the balance search (re-run boltz_probing.experiments.compute_geometry to backfill)."
            )
            continue
        ss = np.asarray(targets.secondary_structure)
        kept_ids.append(sid)
        length_l.append(length)
        rg_l.append(float(rg))
        helix_l.append(float(np.mean(ss == 0)) if len(ss) else float("nan"))
        sheet_l.append(float(np.mean(ss == 1)) if len(ss) else float("nan"))
    cov = dict(
        length=np.array(length_l, dtype=np.float64),
        radius_of_gyration=np.array(rg_l, dtype=np.float64),
        frac_helix=np.array(helix_l, dtype=np.float64),
        frac_sheet=np.array(sheet_l, dtype=np.float64),
    )
    return kept_ids, cov


def _balance_score(
    mask_held_out: np.ndarray, cov: dict, full_mean: dict, full_std: dict
) -> float:
    diffs = []
    for c in COVARIATES:
        held_mean = cov[c][mask_held_out].mean()
        sd = full_std[c] if full_std[c] > 1e-9 else 1.0
        diffs.append(abs(held_mean - full_mean[c]) / sd)
    return float(np.mean(diffs))


def _search_best_partition(
    cov: dict, n_total: int, holdout_frac: float, n_candidates: int, seed: int
):
    n_holdout = max(1, int(round(n_total * holdout_frac)))
    full_mean = {c: float(cov[c].mean()) for c in COVARIATES}
    full_std = {c: float(cov[c].std()) for c in COVARIATES}

    rng = np.random.default_rng(seed)
    best_score, best_mask = np.inf, None
    for _ in range(n_candidates):
        idx = rng.choice(n_total, n_holdout, replace=False)
        mask = np.zeros(n_total, dtype=bool)
        mask[idx] = True
        score = _balance_score(mask, cov, full_mean, full_std)
        if score < best_score:
            best_score, best_mask = score, mask
    return best_mask, best_score, full_mean, full_std


def _diagnostics(mask_held_out: np.ndarray, cov: dict) -> dict:
    diag = {}
    for c in COVARIATES:
        full_vals, held_vals = cov[c], cov[c][mask_held_out]
        _, ks_p = ks_2samp(full_vals, held_vals)
        diag[c] = dict(
            full_mean=float(full_vals.mean()),
            full_std=float(full_vals.std()),
            held_out_mean=float(held_vals.mean()),
            held_out_std=float(held_vals.std()),
            ks_pvalue=float(ks_p),
        )
    return diag


def build_holdout_for_split(job) -> dict:
    (
        split,
        work_dir,
        geometry_dir,
        out_dir,
        holdout_frac,
        n_candidates,
        seed,
        contact_threshold,
        fa_rep_exclude_bonded_sep,
    ) = job

    from boltz_probing.core.combine import load_structure_order
    from boltz_probing.core.geometry_cache import load_split_geometry

    structure_ids = load_structure_order(work_dir, split)
    geo = load_split_geometry(
        geometry_dir,
        split,
        structure_ids,
        contact_threshold=contact_threshold,
        fa_rep_exclude_bonded_sep=fa_rep_exclude_bonded_sep,
    )
    kept_ids, cov = _structure_covariates(structure_ids, geo)
    if len(kept_ids) < 10:
        raise ValueError(
            f"[{split}] only {len(kept_ids)} structure(s) with usable covariates -- "
            f"too few to build a balanced hold-out."
        )

    mask, score, full_mean, full_std = _search_best_partition(
        cov, len(kept_ids), holdout_frac, n_candidates, seed
    )
    held_out_ids = [sid for sid, held in zip(kept_ids, mask) if held]
    train_pool_ids = [sid for sid, held in zip(kept_ids, mask) if not held]
    diagnostics = _diagnostics(mask, cov)

    result = dict(
        split=split,
        holdout_frac=holdout_frac,
        seed=seed,
        n_candidates=n_candidates,
        balance_score=score,
        train_pool_ids=train_pool_ids,
        held_out_ids=held_out_ids,
        diagnostics=diagnostics,
    )
    out_path = Path(out_dir) / f"{split}_holdout.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"[build_balanced_holdout] {split}: {len(train_pool_ids)} train-pool / {len(held_out_ids)} "
        f"held-out (balance_score={score:.4f}) -> {out_path}"
    )
    for c, d in diagnostics.items():
        print(
            f"    {c}: full_mean={d['full_mean']:.3f} held_out_mean={d['held_out_mean']:.3f} "
            f"ks_pvalue={d['ks_pvalue']:.3f}"
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--exp-dir",
        default=None,
        help="Derives --work-dir/--geometry-dir/--out-dir if not set explicitly, matching "
        "boltz_probing.experiments.fit_probes's convention: {exp-dir}/results, {exp-dir}/geometry, "
        "{work-dir}/holdout.",
    )
    p.add_argument("--work-dir", default=None)
    p.add_argument("--geometry-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Omit to auto-discover every split with a */reps/*.npz under --work-dir.",
    )
    p.add_argument("--holdout-frac", type=float, default=0.2)
    p.add_argument(
        "--n-candidates",
        type=int,
        default=5000,
        help="Number of random candidate partitions searched per split.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--geometry-contact-threshold", type=float, default=8.0)
    p.add_argument("--geometry-fa-rep-exclude-bonded-sep", type=int, default=1)
    p.add_argument("--processes", type=int, default=1)
    a = p.parse_args()

    if a.exp_dir is None and (a.work_dir is None or a.geometry_dir is None):
        p.error("Provide --exp-dir, or both --work-dir and --geometry-dir")
    if a.processes < 1:
        raise ValueError("--processes must be >= 1")

    work_dir = a.work_dir or str(Path(a.exp_dir) / "results")
    geometry_dir = a.geometry_dir or str(Path(a.exp_dir) / "geometry")
    out_dir = a.out_dir or str(Path(work_dir) / "holdout")
    splits = a.splits or _discover_splits(work_dir)

    print(
        f"[build_balanced_holdout] work_dir={work_dir} geometry_dir={geometry_dir} out_dir={out_dir} "
        f"splits={splits}"
    )

    jobs = [
        (
            split,
            work_dir,
            geometry_dir,
            out_dir,
            a.holdout_frac,
            a.n_candidates,
            a.seed,
            a.geometry_contact_threshold,
            a.geometry_fa_rep_exclude_bonded_sep,
        )
        for split in splits
    ]

    if a.processes == 1:
        for job in jobs:
            build_holdout_for_split(job)
    else:
        with ProcessPoolExecutor(max_workers=a.processes) as ex:
            list(ex.map(build_holdout_for_split, jobs))


if __name__ == "__main__":
    main()
