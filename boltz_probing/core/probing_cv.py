from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from boltz_probing.core.probing_bins import (
    DEFAULT_SEQSEP_EDGES,
    bin_selected,
    expand_residue_targets,
    seqsep_bin_labels,
)
from boltz_probing.core.probing_features import (
    _to_dense,
    build_baseline_features,
    build_residue_baseline_features,
)
from boltz_probing.core.probing_filters import (
    _extra_mask_for,
    _extra_mask_for_residue,
    _precompute_predicted_ca_cache,
)
from boltz_probing.core.probing_metrics import (
    _fit_binary,
    _fit_poisson,
    _fit_regression,
    _per_structure_binary,
    _per_structure_regression,
    _stratified_subsample,
)
from boltz_probing.core.probing_options import (
    describe,
    keep_analysis,
    spearman_enabled,
    timing_enabled,
)
from boltz_probing.core.probing_probes import (
    _BINARY_PAIR_TARGETS,
    _REGRESSION_PAIR_TARGETS,
    _REGRESSION_RESIDUE_TARGETS,
)
from boltz_probing.core.probing_runtime import (
    TIMERS,
    Timers,
    format_timing,
    run_tasks_lpt,
)

CV_FIELDS = [
    "split",
    "source_split",
    "target_split",
    "recycle",
    "layer",
    "analysis",
    "split_strategy",
    "target",
    "seqsep_bin",
    "repeat",
    "fold",
    "metric",
    "structure_id",
    "value",
    "n",
]
SUFF_METRICS = ("sum_y", "sum_yy", "sum_p", "sum_pp", "sum_py", "sse")


def load_cv_folds(
    folds_dir: str, split: str, n_folds: int | None = None, n_repeats: int | None = None
) -> list[dict]:
    """Load the structure-to-fold assignments for each repeat."""
    path = Path(folds_dir) / f"{split}_cvfolds.json"
    with open(path) as f:
        obj = json.load(f)
    if n_folds is not None and obj["n_folds"] != n_folds:
        raise ValueError(
            f"{path} was built with n_folds={obj['n_folds']} but --cv-folds={n_folds}; "
            f"rebuild with build_cv_folds.py or pass the matching value."
        )
    reps = obj["repeats"]
    if n_repeats is not None:
        if n_repeats > len(reps):
            raise ValueError(
                f"{path} has {len(reps)} repeat(s) but --cv-repeats={n_repeats} was requested."
            )
        reps = reps[:n_repeats]
    logging.debug(
        f"[cv] loaded {len(reps)} repeat(s) x {obj['n_folds']} folds from {path} "
        f"(pool={obj.get('pool')}, grouped={obj.get('grouped')}, n={obj.get('n_structures')})"
    )
    return [dict(r["assignment"]) for r in reps]


def make_fold_map(
    lengths,
    in_pool,
    k: int,
    seed: int,
    strata: np.ndarray | None = None,
    jitter: float = 0.1,
) -> np.ndarray:
    """ON-THE-FLY fallback. -> (n_structures,) fold id in [0, k) for in-pool structures, -1 otherwise.
    Orders structures by optional integer strata (lexicographic, random tie-break) or by jittered length, and spreads
    each block of k neighbours over the k folds."""
    fm = -np.ones(len(lengths), dtype=np.int64)
    ids = np.flatnonzero(in_pool)
    if len(ids) < 2:
        return fm
    k = min(k, len(ids))
    rng = np.random.default_rng(seed)
    if strata is not None:
        tie = rng.random(len(ids))
        order = ids[
            np.lexsort(
                [tie] + [strata[ids, j] for j in range(strata.shape[1] - 1, -1, -1)]
            )
        ]
    else:
        noisy = np.asarray(lengths, dtype=np.float64)[ids] * np.exp(
            rng.normal(0.0, jitter, len(ids))
        )
        order = ids[np.argsort(noisy)]
    for s in range(0, len(order), k):
        block = order[s : s + k]
        fm[block] = rng.permutation(k)[: len(block)]
    return fm


def _fit_kind(kind, X, rows_tr, y_tr, max_train, rng):
    pos = np.arange(len(y_tr))
    if kind == "binary":
        yb = (np.asarray(y_tr) > 0).astype(int)
        if len(np.unique(yb)) < 2:
            return None
        if len(pos) > max_train:
            pos = _stratified_subsample(yb, pos, max_train, rng)
        return _fit_binary(X[rows_tr[pos]], yb[pos])
    if len(pos) > max_train:
        pos = rng.choice(pos, max_train, replace=False)
    fit = _fit_poisson if kind == "poisson" else _fit_regression
    return fit(X[rows_tr[pos]], np.asarray(y_tr)[pos])


def _predict(model, kind, X, rows_te, chunk: int = 200_000):
    out = []
    for s in range(0, len(rows_te), chunk):
        Xc = _to_dense(X[rows_te[s : s + chunk]])
        out.append(
            model.predict_proba(Xc)[:, 1] if kind == "binary" else model.predict(Xc)
        )
    return np.concatenate(out)


def _fold_rows(base, repeat, fold, kind, y_te, pred, g_te, structure_ids):
    rows = []

    def add(metric, sid, value, n):
        rows.append(
            dict(
                base,
                repeat=repeat,
                fold=fold,
                metric=metric,
                structure_id=sid,
                value=value,
                n=n,
            )
        )

    if kind == "binary":
        for r in _per_structure_binary(
            (np.asarray(y_te) > 0).astype(int), pred, g_te, structure_ids
        ):
            add("pr_auc", r["structure_id"], r["pr_auc"], r["n"])
        return rows

    headline = "poisson_pseudo_r2" if kind == "poisson" else "r2"
    metric_names = (
        (headline, "rmse", "pearson_r", "spearman_r")
        if spearman_enabled()
        else (headline, "rmse", "pearson_r")
    )
    for r in _per_structure_regression(y_te, pred, g_te, structure_ids, kind=kind):
        for m in metric_names:
            add(m, r["structure_id"], r[m], r["n"])

    y = np.asarray(y_te, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    size = int(g_te.max()) + 1
    bc = lambda w: np.bincount(g_te, weights=w, minlength=size)
    cnt = np.bincount(g_te, minlength=size)
    sums = dict(
        sum_y=bc(y),
        sum_yy=bc(y * y),
        sum_p=bc(p),
        sum_pp=bc(p * p),
        sum_py=bc(p * y),
        sse=bc((y - p) ** 2),
    )
    for g in np.unique(g_te):
        sid = structure_ids[g] if g < len(structure_ids) else str(g)
        for m in SUFF_METRICS:
            add(m, sid, float(sums[m][g]), int(cnt[g]))
    return rows


def _cv_task(X, rows, y, g, kind, base, fold_maps, structure_ids, max_train, seed):
    """rows: absolute row indices into X; y, g aligned with rows. -> (cv_rows, agg_rows)."""
    out = []
    rng = np.random.default_rng(seed)
    t_task = time.perf_counter()
    t_fit = t_pred = t_met = 0.0
    for rep, fm in enumerate(fold_maps):
        f_rows = fm[g]
        k = int(fm.max()) + 1
        for f in range(k):
            te = np.flatnonzero(f_rows == f)
            tr = np.flatnonzero((f_rows >= 0) & (f_rows != f))
            if len(te) == 0 or len(tr) < 10:
                continue
            t0 = time.perf_counter()
            model = _fit_kind(kind, X, rows[tr], y[tr], max_train, rng)
            t_fit += time.perf_counter() - t0
            if model is None:
                continue
            t0 = time.perf_counter()
            pred = _predict(model, kind, X, rows[te])
            t_pred += time.perf_counter() - t0
            t0 = time.perf_counter()
            out += _fold_rows(base, rep, f, kind, y[te], pred, g[te], structure_ids)
            t_met += time.perf_counter() - t0

    agg = []
    for m in sorted({r["metric"] for r in out} - set(SUFF_METRICS)):
        v = np.array([r["value"] for r in out if r["metric"] == m], dtype=np.float64)
        v = v[~np.isnan(v)]
        agg.append(
            {
                k_: base[k_]
                for k_ in (
                    "split",
                    "source_split",
                    "target_split",
                    "recycle",
                    "layer",
                    "analysis",
                    "split_strategy",
                    "target",
                    "seqsep_bin",
                )
            }
            | dict(
                metric=m,
                agg="macro_mean",
                value=float(v.mean()) if len(v) else float("nan"),
                n=int(len(v)),
            )
        )
    TIMERS.add(f"cv.task[{base['analysis']}]", time.perf_counter() - t_task)
    TIMERS.add("cv.fit", t_fit)
    TIMERS.add("cv.predict", t_pred)
    TIMERS.add("cv.metrics", t_met)
    return out, agg


def run_cv_probes(
    data: dict,
    seqsep_edges=DEFAULT_SEQSEP_EDGES,
    n_folds: int = 5,
    n_repeats: int = 1,
    max_train: int = 200_000,
    seed: int = 123,
    n_jobs: int = 1,
    exp_dir: str | None = None,
    contact_threshold: float = 8.0,
    ca_tol: float = 0.001,
    metrics: list[str] | None = None,
    partition: dict | None = None,
    only_bins: list[str] | None = None,
    contact_bins: bool = False,
    fold_assignment: list[dict] | None = None,
):
    """-> (agg_rows [AGG_FIELDS-compatible, agg='macro_mean'], cv_rows [CV_FIELDS]).
    fold_assignment: [{structure_id: fold}] per repeat (load_cv_folds) -- used as-is; n_folds/n_repeats/partition
    are then ignored. Otherwise folds are built on the fly (length-stratified) over `partition`'s train pool, or all
    structures if partition is None."""
    split, recycle, layer = str(data["split"]), int(data["recycle"]), int(data["layer"])
    structure_ids = data["structure_ids"]
    groups_pair, groups_residue = data["groups_pair"], data["groups_residue"]
    n_struct = len(structure_ids)
    snap0 = TIMERS.snapshot()

    present = np.zeros(n_struct, dtype=bool)
    present[np.unique(np.concatenate([groups_pair, groups_residue]))] = True

    if fold_assignment is not None:
        sid_index = {sid: i for i, sid in enumerate(structure_ids)}
        fold_maps = []
        for assign in fold_assignment:
            fm = -np.ones(n_struct, dtype=np.int64)
            for sid, f in assign.items():
                i = sid_index.get(sid)
                if i is not None and present[i]:
                    fm[i] = f
            fold_maps.append(fm)
        in_pool = fold_maps[0] >= 0
        n_unassigned = int(present.sum() - in_pool.sum())
        n_missing = len(fold_assignment[0]) - int(in_pool.sum())
        src = (
            f"CACHED folds ({len(fold_maps)} repeat(s); {n_unassigned} present structure(s) not in the fold "
            f"file are excluded; {n_missing} fold-file structure(s) absent from this checkpoint)"
        )
        k_log = int(fold_maps[0].max()) + 1
    else:
        in_pool = (
            present
            & np.array([sid in partition["train_pool_ids"] for sid in structure_ids])
            if partition is not None
            else present
        )
        lengths = np.bincount(groups_residue, minlength=n_struct)
        fold_maps = [
            make_fold_map(lengths, in_pool, n_folds, seed + 1000 * r)
            for r in range(n_repeats)
        ]
        src = f"ON-THE-FLY length-stratified folds ({'train pool' if partition is not None else 'all structures'})"
        k_log = n_folds
    logging.info(
        f"[cv] {split} r{recycle}/l{layer}: {int(in_pool.sum())} in-pool structure(s), {k_log} folds x "
        f"{len(fold_maps)} repeat(s); {src}; only_bins={only_bins or 'ALL'}, contact_bins={contact_bins}; "
        f"options: {describe()}"
    )
    if int(in_pool.sum()) < 2:
        logging.warning(
            f"[cv] {split}: fewer than 2 in-pool structures -- nothing to do"
        )
        return [], []

    def base(analysis, target, bin_label):
        return dict(
            split=split,
            source_split=split,
            target_split=split,
            recycle=recycle,
            layer=layer,
            analysis=analysis,
            split_strategy="cv",
            target=target,
            seqsep_bin=bin_label,
        )

    tasks = []
    task_no = 0  # Count skipped tasks so the remaining seeds stay fixed.

    binary_t = [
        (t, yk, "binary", None)
        for t, yk in _BINARY_PAIR_TARGETS
        if metrics is None or t in metrics
    ]
    reg_t = [
        (t, yk, k, f)
        for t, yk, k, f in _REGRESSION_PAIR_TARGETS
        if metrics is None or t in metrics
    ]
    pair_targets = binary_t + reg_t
    if pair_targets:
        if exp_dir is not None and any(f == "ca_agreement" for *_, f in pair_targets):
            _precompute_predicted_ca_cache(
                exp_dir,
                split,
                {structure_ids[g] for g in np.unique(groups_pair) if g < n_struct},
            )
        feats = build_baseline_features(data, apply_filter=False)
        seqsep_bin = data.get("seqsep_bin")
        bin_slices = {"all": np.ones(len(groups_pair), dtype=bool)}
        if seqsep_bin is not None:
            for b, label in enumerate(seqsep_bin_labels(seqsep_edges)):
                bin_slices[label] = seqsep_bin == b
        for bin_label, sl in bin_slices.items():
            if not bin_selected(bin_label, only_bins) or not sl.any():
                continue
            abs_idx = np.flatnonzero(sl)
            for target, y_key, kind, fname in pair_targets:
                y_sl = np.asarray(data[y_key][sl], dtype=np.float64)
                valid = ~np.isnan(y_sl)
                extra = _extra_mask_for(
                    fname, data, sl, exp_dir, contact_threshold, ca_tol
                )
                if extra is not None:
                    valid &= extra
                valid &= in_pool[groups_pair[sl]]
                if valid.sum() < 10:
                    continue
                rows = abs_idx[valid]
                for analysis, Xfull in feats.items():
                    if keep_analysis(analysis):
                        tasks.append(
                            (
                                Xfull,
                                rows,
                                y_sl[valid],
                                groups_pair[rows],
                                kind,
                                base(analysis, target, bin_label),
                                task_no,
                            )
                        )
                    task_no += 1

    res_t = expand_residue_targets(
        _REGRESSION_RESIDUE_TARGETS, metrics, only_bins, contact_bins, seqsep_edges
    )
    if res_t:
        rfeats = build_residue_baseline_features(data, apply_filter=False)
        for target, y_key, kind, fname, rbin in res_t:
            if y_key not in data:
                raise KeyError(
                    f"{y_key!r} missing from data (contact_bins needs "
                    f"combine_checkpoint_with_geometry(..., residue_contact_bins=True))."
                )
            y = np.asarray(data[y_key], dtype=np.float64)
            valid = ~np.isnan(y) & in_pool[groups_residue]
            extra = _extra_mask_for_residue(fname, y)
            if extra is not None:
                valid &= extra
            if valid.sum() < 10:
                continue
            rows = np.flatnonzero(valid)
            for analysis, Xfull in rfeats.items():
                if keep_analysis(analysis):
                    tasks.append(
                        (
                            Xfull,
                            rows,
                            y[valid],
                            groups_residue[rows],
                            kind,
                            base(analysis, target, rbin),
                            task_no,
                        )
                    )
                task_no += 1

    logging.info(
        f"[cv] {split} r{recycle}/l{layer}: dispatching {len(tasks)} CV task(s) (of {task_no} before "
        f"skipping analyses) with n_jobs={n_jobs}"
    )
    items = [
        (X, rows, y, g, kind, b, fold_maps, structure_ids, max_train, seed + no)
        for X, rows, y, g, kind, b, no in tasks
    ]

    def cost(it):
        d = it[0].shape[1]
        return len(it[1]) * d * (d if it[4] == "regression" else 8)

    results = run_tasks_lpt(items, _cv_task, cost, n_jobs)
    cv_rows = [r for out, _ in results for r in out]
    agg_rows = [r for _, agg in results for r in agg]
    logging.info(
        f"[cv] {split} r{recycle}/l{layer}: DONE -> {len(cv_rows)} per-structure row(s), "
        f"{len(agg_rows)} agg row(s)"
    )
    if timing_enabled():
        logging.info(format_timing("cv", Timers.diff(snap0, TIMERS.snapshot())))
    return agg_rows, cv_rows
