from __future__ import annotations

import logging
import time

import numpy as np

from boltz_probing.core.geometry_orient import (
    FRAME_GROUP,
    ORIENT_KINDS,
    ORIENT_TARGET_NAMES,
    SIDECHAIN_GROUP,
)
from boltz_probing.core.probing_bins import (
    DEFAULT_SEQSEP_EDGES,
    bin_selected,
    seqsep_bin_labels,
)
from boltz_probing.core.probing_cv import make_fold_map
from boltz_probing.core.probing_features import onehot_aa_single_features
from boltz_probing.core.probing_metrics import make_ols
from boltz_probing.core.probing_options import keep_analysis, timing_enabled
from boltz_probing.core.probing_runtime import (
    TIMERS,
    Timers,
    format_timing,
    run_tasks_lpt,
)

ANALYSES_FRAME = ("aligned", "geom_baseline", "aligned+geom")
ANALYSES_SIDECHAIN = (
    "aligned",
    "geom_baseline",
    "oracle_baseline",
    "aligned+geom",
    "aligned+oracle",
)


def encode_columns(Y, names):
    """Raw targets (n, T) [radians / Angstrom] -> regression columns: dihedral -> sin, cos; others unchanged."""
    cols = []
    for k, nm in enumerate(names):
        if ORIENT_KINDS[nm] == "dihedral":
            cols += [np.sin(Y[:, k]), np.cos(Y[:, k])]
        else:
            cols.append(Y[:, k])
    return np.stack(cols, axis=1).astype(np.float32)


def decode_errors(P, Y, names):
    """Predicted columns -> absolute error per target (n, T): degrees for angles (circular for dihedrals), Angstrom for dsc."""
    errs, c = [], 0
    for k, nm in enumerate(names):
        kind = ORIENT_KINDS[nm]
        if kind == "dihedral":
            pred = np.arctan2(P[:, c], P[:, c + 1])
            c += 2
            diff = np.abs((pred - Y[:, k] + np.pi) % (2 * np.pi) - np.pi)
            errs.append(np.degrees(diff))
        elif kind == "planar":
            errs.append(np.degrees(np.abs(P[:, c] - Y[:, k])))
            c += 1
        else:
            errs.append(np.abs(P[:, c] - Y[:, k]))
            c += 1
    return np.stack(errs, axis=1)


def geom_baseline_features(data, rows):
    sep = np.abs(data["pair_i"][rows] - data["pair_j"][rows]).astype(np.float32)
    return np.concatenate(
        [
            onehot_aa_single_features(data["pair_aa_i"][rows]),
            onehot_aa_single_features(data["pair_aa_j"][rows]),
            np.log(sep)[:, None],
            np.asarray(data["y_cb_distance"])[rows][:, None],
            np.asarray(data["y_distance"])[rows][:, None],
        ],
        axis=1,
    ).astype(np.float32)


def _make_model(kind: str, seed: int):
    if kind == "linear":
        return make_ols()
    if kind == "mlp":
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(256,),
                    early_stopping=True,
                    max_iter=200,
                    random_state=seed,
                ),
            ),
            transformer=StandardScaler(),
        )
    raise ValueError(f"unknown probe model {kind!r} (linear | mlp)")


def build_fold_maps(
    data, n_folds, n_repeats, seed, partition=None, fold_assignment=None
):
    """Same logic as probing_cv.run_cv_probes: cached fold_assignment ([{sid: fold}] per repeat) or on-the-fly
    length-stratified folds over the train pool (partition) / all structures. -> (fold_maps, in_pool)."""
    structure_ids = data["structure_ids"]
    n_struct = len(structure_ids)
    groups_pair, groups_residue = data["groups_pair"], data["groups_residue"]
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
        return fold_maps, fold_maps[0] >= 0
    in_pool = present.copy()
    if partition is not None:
        in_pool &= np.array(
            [sid in partition["train_pool_ids"] for sid in structure_ids]
        )
    lengths = np.bincount(groups_residue, minlength=n_struct)
    return [
        make_fold_map(lengths, in_pool, n_folds, seed + 1000 * r)
        for r in range(n_repeats)
    ], in_pool


def _orient_task(
    group_names,
    analysis,
    X,
    Y_raw,
    Y_enc,
    g,
    fold_maps,
    structure_ids,
    base,
    model_kind,
    max_train,
    seed,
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
            if len(te) == 0 or len(tr) < 50:
                continue
            if len(tr) > max_train:
                tr = rng.choice(tr, max_train, replace=False)
            t0 = time.perf_counter()
            model = _make_model(model_kind, seed).fit(X[tr], Y_enc[tr])
            t_fit += time.perf_counter() - t0
            t0 = time.perf_counter()
            err = decode_errors(model.predict(X[te]), Y_raw[te], group_names)
            gt = g[te]
            cnt = np.bincount(gt, minlength=size)
            for t, name in enumerate(group_names):
                sums = np.bincount(gt, weights=err[:, t], minlength=size)
                for gid in np.unique(gt):
                    out.append(
                        dict(
                            base,
                            analysis=analysis,
                            target=f"orient_{name}",
                            repeat=rep,
                            fold=f,
                            metric="mae",
                            structure_id=structure_ids[gid],
                            value=float(sums[gid] / cnt[gid]),
                            n=int(cnt[gid]),
                        )
                    )
            t_met += time.perf_counter() - t0
    agg = []
    keys = sorted({(r["analysis"], r["target"]) for r in out})
    for an, tg in keys:
        v = np.array(
            [r["value"] for r in out if r["analysis"] == an and r["target"] == tg]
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
                analysis=an,
                target=tg,
                metric="mae",
                agg="macro_mean",
                value=float(v.mean()),
                n=int(len(v)),
            )
        )
    TIMERS.add(f"orient.task[{analysis}]", time.perf_counter() - t_task)
    TIMERS.add("orient.fit", t_fit)
    TIMERS.add("orient.predict+metrics", t_met)
    return out, agg


def run_orient_probes(
    data: dict,
    seqsep_edges=DEFAULT_SEQSEP_EDGES,
    n_folds: int = 5,
    n_repeats: int = 1,
    max_train: int = 200_000,
    seed: int = 123,
    n_jobs: int = 1,
    partition: dict | None = None,
    fold_assignment: list[dict] | None = None,
    only_bins: list[str] | None = None,
    model: str = "linear",
    min_sep: int = 0,
    sin_min: float = 0.1,
    min_rows: int = 200,
):
    """-> (agg_rows [AGG_FIELDS-compatible], orient_rows [probing_cv.CV_FIELDS]).
    Rows: true contacts (y_min_atom_contact == 1) with |i-j| >= min_sep, in the fold pool. Frame group: rows where the
    five frame targets and both distances exist (non-Gly pairs). Side-chain group: additionally both gamma atoms exist
    and |sin(thsc_ij)|, |sin(thsc_ji)| >= sin_min (tau is ill-defined when Cg, Cb, Cb are nearly collinear)."""
    for key in ("y_orient", "y_cb_distance"):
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
            f"[orient] {split}: fewer than 2 in-pool structures -- nothing to do"
        )
        return [], []

    g_all = data["groups_pair"]
    Yo = np.asarray(data["y_orient"], dtype=np.float64)
    col = {n: Yo[:, k] for k, n in enumerate(ORIENT_TARGET_NAMES)}
    sep = np.abs(data["pair_i"] - data["pair_j"])
    contact = np.asarray(data["y_min_atom_contact"]) == 1
    base_mask = contact & in_pool[g_all] & (sep >= min_sep)
    base_mask &= np.isfinite(data["y_cb_distance"]) & np.isfinite(data["y_distance"])
    frame_ok = np.all([np.isfinite(col[n]) for n in FRAME_GROUP], axis=0)
    sc_ok = np.all([np.isfinite(col[n]) for n in SIDECHAIN_GROUP], axis=0)
    with np.errstate(invalid="ignore"):
        sc_ok &= (np.abs(np.sin(col["thsc_ij"])) >= sin_min) & (
            np.abs(np.sin(col["thsc_ji"])) >= sin_min
        )

    seqsep_bin = data.get("seqsep_bin")
    bins = {"all": np.ones(len(g_all), dtype=bool)}
    if seqsep_bin is not None:
        for b, label in enumerate(seqsep_bin_labels(seqsep_edges)):
            bins[label] = seqsep_bin == b

    X_all = np.asarray(data["X_pair"])
    tasks, task_no = (
        [],
        0,
    )  # task_no counts skipped analyses too, so kept tasks keep their original seeds
    for bin_label, bmask in bins.items():
        if not bin_selected(bin_label, only_bins):
            continue
        for group_names, ok, analyses in (
            (FRAME_GROUP, frame_ok, ANALYSES_FRAME),
            (SIDECHAIN_GROUP, frame_ok & sc_ok, ANALYSES_SIDECHAIN),
        ):
            rows = np.flatnonzero(base_mask & bmask & ok)
            if len(rows) < min_rows or len(np.unique(g_all[rows])) < 5:
                logging.info(
                    f"[orient] {split} bin={bin_label} {group_names[0]}..: only {len(rows)} usable row(s) -- skipped"
                )
                continue
            Y_raw = np.stack([col[n][rows] for n in group_names], axis=1)
            Y_enc = encode_columns(Y_raw, group_names)
            b1 = geom_baseline_features(data, rows)
            frame_true = encode_columns(
                np.stack([col[n][rows] for n in FRAME_GROUP], axis=1), FRAME_GROUP
            )
            feats = {
                "aligned": X_all[rows].astype(np.float32),
                "geom_baseline": b1,
                "oracle_baseline": np.concatenate([b1, frame_true], axis=1),
            }
            feats["aligned+geom"] = np.concatenate([feats["aligned"], b1], axis=1)
            feats["aligned+oracle"] = np.concatenate(
                [feats["aligned"], feats["oracle_baseline"]], axis=1
            )
            base = dict(
                split=split,
                source_split=split,
                target_split=split,
                recycle=recycle,
                layer=layer,
                split_strategy="orient_cv",
                seqsep_bin=bin_label,
            )
            for an in analyses:
                if keep_analysis(an):
                    tasks.append(
                        (
                            group_names,
                            an,
                            feats[an],
                            Y_raw,
                            Y_enc,
                            g_all[rows],
                            base,
                            task_no,
                        )
                    )
                task_no += 1

    logging.info(
        f"[orient] {split} r{recycle}/l{layer}: {len(tasks)} probe task(s) (of {task_no} before skipping "
        f"analyses), model={model}, {len(fold_maps)} repeat(s) x {int(fold_maps[0].max()) + 1} folds, "
        f"n_jobs={n_jobs}"
    )
    items = [
        (
            gn,
            an,
            X,
            Yr,
            Ye,
            g,
            fold_maps,
            structure_ids,
            base,
            model,
            max_train,
            seed + no,
        )
        for gn, an, X, Yr, Ye, g, base, no in tasks
    ]
    results = run_tasks_lpt(
        items, _orient_task, lambda it: len(it[2]) * it[2].shape[1] ** 2, n_jobs
    )
    orient_rows = [r for out, _ in results for r in out]
    agg_rows = [r for _, agg in results for r in agg]
    logging.info(
        f"[orient] {split} r{recycle}/l{layer}: DONE -> {len(orient_rows)} per-structure row(s)"
    )
    if timing_enabled():
        logging.info(format_timing("orient", Timers.diff(snap0, TIMERS.snapshot())))
    return agg_rows, orient_rows
