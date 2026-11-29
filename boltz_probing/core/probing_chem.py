from __future__ import annotations

import logging
import time

import numpy as np
from scipy.optimize import minimize

from boltz_probing.core.geometry_chem import CHEM_CLASSES, N_CHEM
from boltz_probing.core.geometry_orient import FRAME_GROUP
from boltz_probing.core.probing_bins import (
    DEFAULT_SEQSEP_EDGES,
    bin_selected,
    seqsep_bin_labels,
)
from boltz_probing.core.probing_options import keep_analysis, timing_enabled
from boltz_probing.core.probing_orient import (
    build_fold_maps,
    encode_columns,
    geom_baseline_features,
)
from boltz_probing.core.probing_runtime import (
    TIMERS,
    Timers,
    format_timing,
    run_tasks_lpt,
)

CHEM_ANALYSES = (
    "aligned",
    "geom_baseline",
    "aligned+geom",
    "frame_oracle",
    "aligned+frame_oracle",
)
_LOG2 = np.log(2.0)


def cell_name(c: int) -> str:
    return f"chem_{CHEM_CLASSES[c // N_CHEM]}_{CHEM_CLASSES[c % N_CHEM]}"


def fit_masked_multilogit(X, Y, M, l2: float = 1e-3, maxiter: int = 150):
    """Joint fit of K independent masked logistic regressions. X (n,d), Y (n,K) in {0,1}, M (n,K) validity.
    Objective per column = mean masked logistic loss + 0.5*l2*||w||^2 (columns are separable). -> (W (d,K), b (K,))."""
    n, d = X.shape
    K = Y.shape[1]
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    denom = np.maximum(M.sum(0), 1.0)

    def fun(theta):
        W = theta[: d * K].reshape(d, K)
        b = theta[d * K :]
        Z = X @ W + b
        loss_cells = (np.logaddexp(0.0, Z) - Y * Z) * M
        loss = float((loss_cells.sum(0) / denom).sum() + 0.5 * l2 * (W**2).sum())
        G = (1.0 / (1.0 + np.exp(-Z)) - Y) * M / denom
        return loss, np.concatenate([(X.T @ G + l2 * W).ravel(), G.sum(0)])

    res = minimize(
        fun,
        np.zeros(d * K + K),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=maxiter),
    )
    return res.x[: d * K].reshape(d, K), res.x[d * K :]


def predict_proba(X, W, b):
    return 1.0 / (1.0 + np.exp(-(np.asarray(X, dtype=np.float64) @ W + b)))


def _chem_task(
    analysis,
    X,
    Y,
    M,
    g,
    fold_maps,
    structure_ids,
    base,
    max_train,
    seed,
    min_pos,
    l2,
    maxiter,
):
    rng = np.random.default_rng(seed)
    out = []
    size = int(g.max()) + 1
    t_task = time.perf_counter()
    t_fit = t_met = 0.0
    for rep, fm in enumerate(fold_maps):
        f_rows = fm[g]
        for f in range(int(fm.max()) + 1):
            te = np.flatnonzero(f_rows == f)
            tr = np.flatnonzero((f_rows >= 0) & (f_rows != f))
            if len(te) == 0 or len(tr) < 200:
                continue
            if len(tr) > max_train:
                tr = rng.choice(tr, max_train, replace=False)
            pos = (Y[tr] * M[tr]).sum(0)
            neg = ((1 - Y[tr]) * M[tr]).sum(0)
            cols = np.flatnonzero((pos >= min_pos) & (neg >= min_pos))
            if len(cols) == 0:
                continue
            t0 = time.perf_counter()
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            W, b = fit_masked_multilogit(
                (X[tr] - mu) / sd, Y[tr][:, cols], M[tr][:, cols], l2, maxiter
            )
            t_fit += time.perf_counter() - t0
            t0 = time.perf_counter()
            P = np.clip(predict_proba((X[te] - mu) / sd, W, b), 1e-6, 1 - 1e-6)
            Yt, Mt, gt = (
                Y[te][:, cols].astype(np.float64),
                M[te][:, cols].astype(np.float64),
                g[te],
            )
            nll = -(Yt * np.log(P) + (1 - Yt) * np.log(1 - P)) / _LOG2 * Mt
            struct = np.unique(gt)

            def add(target, metric, sums, cnts):
                for s in struct:
                    if cnts[s] > 0:
                        out.append(
                            dict(
                                base,
                                analysis=analysis,
                                target=target,
                                repeat=rep,
                                fold=f,
                                metric=metric,
                                structure_id=structure_ids[s],
                                value=float(sums[s] / cnts[s]),
                                n=int(cnts[s]),
                            )
                        )

            for k, c in enumerate(cols):
                add(
                    cell_name(int(c)),
                    "nll_bits",
                    np.bincount(gt, weights=nll[:, k], minlength=size),
                    np.bincount(gt, weights=Mt[:, k], minlength=size),
                )
            add(
                "chem_all",
                "nll_bits",
                np.bincount(gt, weights=nll.sum(1), minlength=size),
                np.bincount(gt, weights=Mt.sum(1), minlength=size),
            )
            has_pos = (Yt * Mt).sum(1) > 0
            if has_pos.any():
                top = np.argmax(np.where(Mt > 0, P, -1.0), axis=1)
                hit = Yt[np.arange(len(te)), top] * has_pos
                add(
                    "chem_all",
                    "top1_hit",
                    np.bincount(gt, weights=hit, minlength=size),
                    np.bincount(gt, weights=has_pos.astype(float), minlength=size),
                )
            t_met += time.perf_counter() - t0
    agg = []
    for tg, mt in sorted({(r["target"], r["metric"]) for r in out}):
        v = np.array(
            [r["value"] for r in out if r["target"] == tg and r["metric"] == mt]
        )
        agg.append(
            {
                k: base[k]
                for k in (
                    "split",
                    "source_split",
                    "target_split",
                    "recycle",
                    "layer",
                    "split_strategy",
                    "seqsep_bin",
                )
            }
            | dict(
                analysis=analysis,
                target=tg,
                metric=mt,
                agg="macro_mean",
                value=float(v.mean()),
                n=int(len(v)),
            )
        )
    TIMERS.add(f"chem.task[{analysis}]", time.perf_counter() - t_task)
    TIMERS.add("chem.fit", t_fit)
    TIMERS.add("chem.predict+metrics", t_met)
    return out, agg


def run_chem_probes(
    data: dict,
    seqsep_edges=DEFAULT_SEQSEP_EDGES,
    n_folds: int = 5,
    n_repeats: int = 1,
    max_train: int = 30_000,
    seed: int = 123,
    n_jobs: int = 1,
    partition: dict | None = None,
    fold_assignment: list[dict] | None = None,
    only_bins: list[str] | None = None,
    min_sep: int = 0,
    min_pos: int = 20,
    min_rows: int = 400,
    l2: float = 1e-3,
    maxiter: int = 150,
):
    """-> (agg_rows [AGG_FIELDS-compatible], chem_rows [probing_cv.CV_FIELDS]). Uses combine's chem_row / y_chem /
    chem_pres_i / chem_pres_j (contacting ordered pairs only) and y_orient / y_cb_distance for the baselines.
    Rows: contacts with |i-j| >= min_sep, in the fold pool, with a valid backbone frame (non-Gly pairs)."""
    for key in (
        "chem_row",
        "y_chem",
        "chem_pres_i",
        "chem_pres_j",
        "y_orient",
        "y_cb_distance",
    ):
        if key not in data:
            raise KeyError(
                f"{key!r} missing -- re-run run_geometry_stage.py (new fields) and use the patched combine.py"
            )
    split, recycle, layer = str(data["split"]), int(data["recycle"]), int(data["layer"])
    structure_ids = data["structure_ids"]
    snap0 = TIMERS.snapshot()
    fold_maps, in_pool = build_fold_maps(
        data, n_folds, n_repeats, seed, partition, fold_assignment
    )
    if int(in_pool.sum()) < 2:
        logging.warning(
            f"[chem] {split}: fewer than 2 in-pool structures -- nothing to do"
        )
        return [], []

    rows_all = np.asarray(data["chem_row"])
    g_all = data["groups_pair"][rows_all]
    sep = np.abs(data["pair_i"][rows_all] - data["pair_j"][rows_all])
    frame_cols = np.asarray(data["y_orient"])[rows_all][:, : len(FRAME_GROUP)].astype(
        np.float64
    )
    ok = (
        in_pool[g_all]
        & (sep >= min_sep)
        & np.isfinite(frame_cols).all(1)
        & np.isfinite(np.asarray(data["y_cb_distance"])[rows_all])
        & np.isfinite(np.asarray(data["y_distance"])[rows_all])
    )
    seqsep_bin = data.get("seqsep_bin")
    bins = {"all": np.ones(len(rows_all), dtype=bool)}
    if seqsep_bin is not None:
        sb = np.asarray(seqsep_bin)[rows_all]
        for b, label in enumerate(seqsep_bin_labels(seqsep_edges)):
            bins[label] = sb == b

    Y_full = np.asarray(data["y_chem"]).reshape(len(rows_all), -1).astype(np.float32)
    pi, pj = (
        np.asarray(data["chem_pres_i"]).astype(bool),
        np.asarray(data["chem_pres_j"]).astype(bool),
    )
    M_full = (
        (pi[:, :, None] & pj[:, None, :]).reshape(len(rows_all), -1).astype(np.float32)
    )
    X_pair = np.asarray(data["X_pair"])

    tasks, task_no = (
        [],
        0,
    )  # task_no counts skipped analyses too, so kept tasks keep their original seeds
    for bin_label, bmask in bins.items():
        if not bin_selected(bin_label, only_bins):
            continue
        sel = np.flatnonzero(ok & bmask)
        if len(sel) < min_rows or len(np.unique(g_all[sel])) < 5:
            logging.info(
                f"[chem] {split} bin={bin_label}: only {len(sel)} usable contact row(s) -- skipped"
            )
            continue
        prow = rows_all[sel]
        b1 = geom_baseline_features(data, prow)
        frame_true = encode_columns(frame_cols[sel], FRAME_GROUP)
        z = X_pair[prow].astype(np.float32)
        feats = {
            "aligned": z,
            "geom_baseline": b1,
            "aligned+geom": np.concatenate([z, b1], 1),
            "frame_oracle": np.concatenate([b1, frame_true], 1),
            "aligned+frame_oracle": np.concatenate([z, b1, frame_true], 1),
        }
        base = dict(
            split=split,
            source_split=split,
            target_split=split,
            recycle=recycle,
            layer=layer,
            split_strategy="chem_cv",
            seqsep_bin=bin_label,
        )
        for an in CHEM_ANALYSES:
            if keep_analysis(an):
                tasks.append(
                    (an, feats[an], Y_full[sel], M_full[sel], g_all[sel], base, task_no)
                )
            task_no += 1

    logging.info(
        f"[chem] {split} r{recycle}/l{layer}: {len(tasks)} probe task(s) (of {task_no} before skipping "
        f"analyses), {len(fold_maps)} repeat(s) x {int(fold_maps[0].max()) + 1} folds, n_jobs={n_jobs}"
    )
    items = [
        (
            an,
            X,
            Y,
            M,
            g,
            fold_maps,
            structure_ids,
            base,
            max_train,
            seed + no,
            min_pos,
            l2,
            maxiter,
        )
        for an, X, Y, M, g, base, no in tasks
    ]
    results = run_tasks_lpt(
        items,
        _chem_task,
        lambda it: len(it[1]) * it[1].shape[1] * it[2].shape[1],
        n_jobs,
    )
    chem_rows = [r for out, _ in results for r in out]
    agg_rows = [r for _, agg in results for r in agg]
    logging.info(
        f"[chem] {split} r{recycle}/l{layer}: DONE -> {len(chem_rows)} per-structure row(s)"
    )
    if timing_enabled():
        logging.info(format_timing("chem", Timers.diff(snap0, TIMERS.snapshot())))
    return agg_rows, chem_rows
