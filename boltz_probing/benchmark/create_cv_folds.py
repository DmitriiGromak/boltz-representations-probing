from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

COVARIATES = ("length", "radius_of_gyration", "frac_helix", "frac_sheet")


def _discover_splits(work_dir: str) -> list[str]:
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


def _covariates_from_csv(csv_path: str, split: str, structure_ids):
    rows = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split:
                rows[r["structure_id"]] = (
                    float(r["length"]),
                    float(r["rg"]),
                    float(r["helix_pct"]) / 100.0,
                    float(r["sheet_pct"]) / 100.0,
                )
    kept = [s for s in structure_ids if s in rows]
    cov = {
        c: np.array([rows[s][j] for s in kept], dtype=np.float64)
        for j, c in enumerate(COVARIATES)
    }
    return kept, cov


def _covariates_from_geometry(
    split, structure_ids, work_dir, geometry_dir, contact_threshold, fa_rep
):
    from boltz_probing.core.geometry_cache import load_split_geometry

    geo = load_split_geometry(
        geometry_dir,
        split,
        structure_ids,
        contact_threshold=contact_threshold,
        fa_rep_exclude_bonded_sep=fa_rep,
    )
    kept, L_l, rg_l, h_l, s_l = [], [], [], [], []
    for sid in structure_ids:
        if sid not in geo:
            continue
        length, t = geo[sid]
        rg = getattr(t, "radius_of_gyration", None)
        if rg is None:
            dm = (
                t.distance_map.numpy()
                if hasattr(t.distance_map, "numpy")
                else np.asarray(t.distance_map)
            )
            rg = float(
                np.sqrt((dm.astype(np.float64) ** 2).sum() / (2.0 * length * length))
            )
        ss = np.asarray(t.secondary_structure)
        kept.append(sid)
        L_l.append(length)
        rg_l.append(float(rg))
        h_l.append(float(np.mean(ss == 0)) if len(ss) else float("nan"))
        s_l.append(float(np.mean(ss == 1)) if len(ss) else float("nan"))
    cov = dict(
        length=np.array(L_l, float),
        radius_of_gyration=np.array(rg_l, float),
        frac_helix=np.array(h_l, float),
        frac_sheet=np.array(s_l, float),
    )
    return kept, cov


def _strata(cov: dict, length_step=50.0, rg_step=5.0, pct_step=0.10) -> np.ndarray:
    """(n, 4) int bins; primary sort key = LAST column, so order is (length, rg, helix, sheet) lexicographic."""
    return np.stack(
        [
            np.floor(cov["frac_sheet"] / pct_step),
            np.floor(cov["frac_helix"] / pct_step),
            np.floor(cov["radius_of_gyration"] / rg_step),
            np.floor(cov["length"] / length_step),
        ],
        axis=1,
    ).astype(np.int64)


def _stratified_folds(strata: np.ndarray, k: int, rng) -> np.ndarray:
    n = len(strata)
    tie = rng.random(n)
    order = np.lexsort([tie] + [strata[:, j] for j in range(strata.shape[1])])
    folds = np.empty(n, dtype=np.int64)
    for s in range(0, n, k):
        block = order[s : s + k]
        folds[block] = rng.permutation(k)[: len(block)]
    return folds


def _grouped_folds(group_idx: np.ndarray, k: int, rng) -> np.ndarray:
    """Whole groups -> one fold each; greedy to the currently smallest fold (random order among equal sizes)."""
    groups, inv, sizes = np.unique(group_idx, return_inverse=True, return_counts=True)
    order = np.lexsort([rng.random(len(groups)), -sizes])
    fold_sizes = np.zeros(k)
    g2f = np.empty(len(groups), dtype=np.int64)
    for gi in order:
        smallest = np.flatnonzero(fold_sizes == fold_sizes.min())
        f = int(rng.choice(smallest))
        g2f[gi] = f
        fold_sizes[f] += sizes[gi]
    return g2f[inv]


def _balance_score(folds: np.ndarray, k: int, cov: dict) -> float:
    per_cov = []
    for c in COVARIATES:
        v = cov[c]
        sd = v.std() if v.std() > 1e-9 else 1.0
        dev = [
            abs(v[folds == f].mean() - v.mean()) / sd
            for f in range(k)
            if (folds == f).any()
        ]
        per_cov.append(max(dev))
    return float(np.mean(per_cov))


def _diagnostics(folds: np.ndarray, k: int, cov: dict) -> dict:
    diag = {"fold_sizes": [int((folds == f).sum()) for f in range(k)]}
    for c in COVARIATES:
        v = cov[c]
        diag[c] = dict(
            full_mean=float(v.mean()),
            full_std=float(v.std()),
            fold_means=[float(v[folds == f].mean()) for f in range(k)],
            ks_pvalues=[float(ks_2samp(v, v[folds == f])[1]) for f in range(k)],
        )
    return diag


def build_folds_from_covariates(
    kept_ids,
    cov: dict,
    k: int,
    n_repeats: int,
    n_candidates: int,
    seed: int,
    groups: dict | None = None,
) -> list[dict]:
    """-> [{repeat, balance_score, assignment: {sid: fold}, diagnostics}] (pure numpy; unit-testable)."""
    strata = _strata(cov)
    group_idx = None
    if groups is not None:
        labels = {
            g: i
            for i, g in enumerate(
                sorted(set(groups.get(s, f"__single__{s}") for s in kept_ids))
            )
        }
        group_idx = np.array(
            [labels[groups.get(s, f"__single__{s}")] for s in kept_ids]
        )
    out = []
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + 7919 * r)
        best_score, best = np.inf, None
        for _ in range(n_candidates):
            folds = (
                _grouped_folds(group_idx, k, rng)
                if group_idx is not None
                else _stratified_folds(strata, k, rng)
            )
            score = _balance_score(folds, k, cov)
            if score < best_score:
                best_score, best = score, folds
        out.append(
            dict(
                repeat=r,
                balance_score=best_score,
                assignment={sid: int(f) for sid, f in zip(kept_ids, best)},
                diagnostics=_diagnostics(best, k, cov),
            )
        )
    return out


def build_cv_folds_for_split(job) -> dict:
    (
        split,
        work_dir,
        geometry_dir,
        out_dir,
        features_csv,
        pool,
        group_csv,
        k,
        n_repeats,
        n_candidates,
        seed,
        contact_threshold,
        fa_rep,
    ) = job

    from boltz_probing.core.combine import load_structure_order

    structure_ids = load_structure_order(work_dir, split)
    if pool == "train":
        hp = Path(work_dir) / "holdout" / f"{split}_holdout.json"
        if not hp.exists():
            raise FileNotFoundError(
                f"--pool train needs {hp} (run boltz_probing.benchmark.create_holdouts first)."
            )
        keep = set(json.load(open(hp))["train_pool_ids"])
        structure_ids = [s for s in structure_ids if s in keep]

    if features_csv and Path(features_csv).exists():
        kept, cov = _covariates_from_csv(features_csv, split, structure_ids)
        src = features_csv
    else:
        kept, cov = _covariates_from_geometry(
            split, structure_ids, work_dir, geometry_dir, contact_threshold, fa_rep
        )
        src = "cached geometry"
    ok = np.ones(len(kept), dtype=bool)
    for c in COVARIATES:
        ok &= ~np.isnan(cov[c])
    kept = [s for s, o in zip(kept, ok) if o]
    cov = {c: v[ok] for c, v in cov.items()}
    if len(kept) < 2 * k:
        raise ValueError(
            f"[{split}] only {len(kept)} structure(s) with covariates -- too few for {k} folds."
        )

    groups = None
    if group_csv:
        with open(group_csv, newline="") as f:
            groups = {r["structure_id"]: r["group"] for r in csv.DictReader(f)}

    repeats = build_folds_from_covariates(
        kept, cov, k, n_repeats, n_candidates, seed, groups
    )
    result = dict(
        split=split,
        n_folds=k,
        n_repeats=n_repeats,
        seed=seed,
        n_candidates=n_candidates,
        pool=pool,
        covariate_source=src,
        grouped=groups is not None,
        n_structures=len(kept),
        repeats=repeats,
    )
    out_path = Path(out_dir) / f"{split}_cvfolds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"[build_cv_folds] {split}: {len(kept)} structure(s) ({pool}), {k} folds x {n_repeats} repeat(s), "
        f"covariates from {src}{', grouped' if groups else ''} -> {out_path}"
    )
    for rep in repeats:
        d = rep["diagnostics"]
        print(
            f"    repeat {rep['repeat']}: balance_score={rep['balance_score']:.3f} sizes={d['fold_sizes']} "
            f"min KS p over folds/covariates={min(min(d[c]['ks_pvalues']) for c in COVARIATES):.3f}"
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--exp-dir",
        default=None,
        help="Derives --work-dir/--geometry-dir/--out-dir/--features-csv: "
        "{exp-dir}/results, {exp-dir}/geometry, {work-dir}/cvfolds, {exp-dir}/sampling/structure_features.csv",
    )
    p.add_argument("--work-dir", default=None)
    p.add_argument("--geometry-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--features-csv", default=None)
    p.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Omit to auto-discover every split under --work-dir.",
    )
    p.add_argument(
        "--pool",
        choices=["all", "train"],
        default="all",
        help="all: every structure of the split; train: only the train pool of {work-dir}/holdout.",
    )
    p.add_argument(
        "--group-csv",
        default=None,
        help="CSV with columns structure_id,group; whole groups share a fold.",
    )
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=1)
    p.add_argument(
        "--n-candidates",
        type=int,
        default=2000,
        help="Candidate assignments searched per repeat.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--geometry-contact-threshold", type=float, default=8.0)
    p.add_argument("--geometry-fa-rep-exclude-bonded-sep", type=int, default=1)
    p.add_argument("--processes", type=int, default=1)
    a = p.parse_args()

    if a.exp_dir is None and (a.work_dir is None or a.geometry_dir is None):
        p.error("Provide --exp-dir, or both --work-dir and --geometry-dir")
    if a.processes < 1 or a.n_folds < 2 or a.n_repeats < 1:
        raise ValueError("--processes >= 1, --n-folds >= 2, --n-repeats >= 1 required")

    work_dir = a.work_dir or str(Path(a.exp_dir) / "results")
    geometry_dir = a.geometry_dir or str(Path(a.exp_dir) / "geometry")
    out_dir = a.out_dir or str(Path(work_dir) / "cvfolds")
    features_csv = a.features_csv or (
        str(Path(a.exp_dir) / "sampling" / "structure_features.csv")
        if a.exp_dir
        else None
    )
    splits = a.splits or _discover_splits(work_dir)
    print(
        f"[build_cv_folds] work_dir={work_dir} out_dir={out_dir} splits={splits} pool={a.pool} "
        f"features_csv={features_csv}"
    )

    jobs = [
        (
            s,
            work_dir,
            geometry_dir,
            out_dir,
            features_csv,
            a.pool,
            a.group_csv,
            a.n_folds,
            a.n_repeats,
            a.n_candidates,
            a.seed,
            a.geometry_contact_threshold,
            a.geometry_fa_rep_exclude_bonded_sep,
        )
        for s in splits
    ]
    if a.processes == 1 or len(jobs) == 1:
        for j in jobs:
            build_cv_folds_for_split(j)
    else:
        with ProcessPoolExecutor(max_workers=min(a.processes, len(jobs))) as ex:
            list(ex.map(build_cv_folds_for_split, jobs))


if __name__ == "__main__":
    main()
