from __future__ import annotations

import logging

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, r2_score
from sklearn.model_selection import GroupKFold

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
    _MIN_STD,
    _fit_binary,
    _fit_poisson,
    _fit_regression,
    _per_structure_binary,
    _per_structure_regression,
    _robust_agg,
    _stratified_subsample,
    group_train_test_split,
    macro_mean,
    poisson_pseudo_r2,
    rmse,
)
from boltz_probing.core.probing_partition import (
    _prepare_target_rows,
    _prepare_target_rows_flat,
    _train_test_idx_from_partition,
)


def evaluate_regression_probe(
    X,
    y,
    groups,
    structure_ids=None,
    mode: str = "traintest",
    n_splits: int = 5,
    max_train: int = 200_000,
    max_test: int | None = None,
    alpha: float = 1.0,
    seed: int = 0,
    standardize: bool = False,
    test_size: float = 0.2,
    X_other=None,
    y_other=None,
    groups_other=None,
    structure_ids_other=None,
    kind: str = "regression",
    train_idx=None,
    test_idx=None,
):
    max_test = max_train if max_test is None else max_test
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)

    rng = np.random.default_rng(seed)
    rmses, headline, pearsons, spearmans = [], [], [], []
    per_structure = []

    def _fit(X_tr, y_tr):
        return (
            _fit_poisson(X_tr, y_tr)
            if kind == "poisson"
            else _fit_regression(X_tr, y_tr, alpha=alpha)
        )

    def _run_fold(X_tr, y_tr, X_te, y_te, te_groups, te_structure_ids):
        tr_idx_local = np.arange(len(y_tr))
        if len(tr_idx_local) > max_train:
            sub = rng.choice(len(tr_idx_local), max_train, replace=False)
            X_tr, y_tr = X_tr[sub], y_tr[sub]
        te_idx_local = np.arange(len(y_te))
        if len(te_idx_local) > max_test:
            sub = rng.choice(len(te_idx_local), max_test, replace=False)
            X_te, y_te, te_groups = X_te[sub], y_te[sub], te_groups[sub]
        logging.debug(
            f"[probing] fitting kind={kind} on {len(y_tr)} train row(s), "
            f"evaluating on {len(y_te)} test row(s)"
        )
        reg = _fit(X_tr, y_tr)
        pred = reg.predict(_to_dense(X_te))
        rmses.append(rmse(y_te, pred))
        headline.append(
            poisson_pseudo_r2(y_te, pred) if kind == "poisson" else r2_score(y_te, pred)
        )
        if np.std(pred) > _MIN_STD and np.std(y_te) > _MIN_STD:
            pearsons.append(pearsonr(pred, y_te)[0])
            spearmans.append(spearmanr(pred, y_te)[0])
        per_structure.extend(
            _per_structure_regression(
                y_te, pred, te_groups, te_structure_ids, kind=kind
            )
        )

    headline_key = "poisson_pseudo_r2" if kind == "poisson" else "r2"
    empty_agg = {
        headline_key: _robust_agg([]),
        "rmse": _robust_agg([]),
        "pearson_r": _robust_agg([]),
        "spearman_r": _robust_agg([]),
    }

    if mode == "cross":
        if X_other is None or y_other is None or groups_other is None:
            raise ValueError("mode='cross' requires X_other/y_other/groups_other")
        y_other = np.asarray(y_other, dtype=np.float64)
        groups_other = np.asarray(groups_other)
        _run_fold(X, y, X_other, y_other, groups_other, structure_ids_other)
    elif mode == "traintest":
        if train_idx is not None and test_idx is not None:
            tr, te = np.asarray(train_idx), np.asarray(test_idx)
        else:
            if len(np.unique(groups)) < 2:
                return empty_agg, []
            tr, te = group_train_test_split(groups, test_size=test_size, seed=seed)
        if len(tr) == 0 or len(te) == 0:
            return empty_agg, []
        _run_fold(X[tr], y[tr], X[te], y[te], groups[te], structure_ids)
    elif mode == "cv":
        n_groups = len(np.unique(groups))
        if n_groups < 2:
            return empty_agg, []
        gkf = GroupKFold(n_splits=min(n_splits, n_groups))
        for tr, te in gkf.split(np.zeros(len(groups)), y, groups):
            _run_fold(X[tr], y[tr], X[te], y[te], groups[te], structure_ids)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    agg = {
        headline_key: _robust_agg(headline),
        "rmse": _robust_agg(rmses),
        "pearson_r": _robust_agg(pearsons),
        "spearman_r": _robust_agg(spearmans),
    }
    return agg, per_structure


def evaluate_binary_probe(
    X,
    y,
    groups,
    structure_ids=None,
    mode: str = "traintest",
    n_splits: int = 5,
    max_train: int = 200_000,
    max_test: int | None = None,
    seed: int = 0,
    test_size: float = 0.2,
    X_other=None,
    y_other=None,
    groups_other=None,
    structure_ids_other=None,
    train_idx=None,
    test_idx=None,
):
    max_test = max_train if max_test is None else max_test
    y = (np.asarray(y) > 0).astype(int)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    prs = []
    per_structure = []

    def _run_fold(X_tr, y_tr, X_te, y_te, te_groups, te_structure_ids):
        if len(np.unique(y_tr)) < 2:
            return
        tr_idx_local = np.arange(len(y_tr))
        if len(tr_idx_local) > max_train:
            sub = _stratified_subsample(y_tr, tr_idx_local, max_train, rng)
            X_tr, y_tr = X_tr[sub], y_tr[sub]
        te_idx_local = np.arange(len(y_te))
        if len(te_idx_local) > max_test:
            sub = _stratified_subsample(y_te, te_idx_local, max_test, rng)
            X_te, y_te, te_groups = X_te[sub], y_te[sub], te_groups[sub]
        logging.debug(
            f"[probing] fitting kind=binary on {len(y_tr)} train row(s), "
            f"evaluating on {len(y_te)} test row(s)"
        )
        clf = _fit_binary(X_tr, y_tr)
        prob = clf.predict_proba(_to_dense(X_te))[:, 1]
        if len(np.unique(y_te)) >= 2:
            prs.append(average_precision_score(y_te, prob))
        per_structure.extend(
            _per_structure_binary(y_te, prob, te_groups, te_structure_ids)
        )

    if mode == "cross":
        if X_other is None or y_other is None or groups_other is None:
            raise ValueError("mode='cross' requires X_other/y_other/groups_other")
        y_other = (np.asarray(y_other) > 0).astype(int)
        groups_other = np.asarray(groups_other)
        _run_fold(X, y, X_other, y_other, groups_other, structure_ids_other)
    elif mode == "traintest":
        if train_idx is not None and test_idx is not None:
            tr, te = np.asarray(train_idx), np.asarray(test_idx)
        else:
            if len(np.unique(groups)) < 2 or len(np.unique(y)) < 2:
                return float("nan"), []
            tr, te = group_train_test_split(groups, test_size=test_size, seed=seed)
        if len(tr) == 0 or len(te) == 0:
            return float("nan"), []
        _run_fold(X[tr], y[tr], X[te], y[te], groups[te], structure_ids)
    elif mode == "cv":
        n_groups = len(np.unique(groups))
        if n_groups < 2 or len(np.unique(y)) < 2:
            return float("nan"), []
        gkf = GroupKFold(n_splits=min(n_splits, n_groups))
        for tr, te in gkf.split(np.zeros(len(groups)), y, groups):
            _run_fold(X[tr], y[tr], X[te], y[te], groups[te], structure_ids)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    pr_auc = float(np.mean(prs)) if prs else float("nan")
    return pr_auc, per_structure


_BINARY_PAIR_TARGETS = [
    ("contact", "y_contact"),
    ("clash", "y_clash"),
    ("min_atom_contact", "y_min_atom_contact"),
]
_REGRESSION_PAIR_TARGETS = [
    ("clash", "y_clash", "regression", None),
    ("distance", "y_distance", "regression", "contacts_only"),
    ("min_atom_distance", "y_min_atom_distance", "regression", "ca_agreement"),
]
_REGRESSION_RESIDUE_TARGETS = [
    ("burial", "y_burial", "regression", None),
    ("atom_contact_count", "y_residue_contact_count", "regression", None),
]


def run_extended_pairwise_probes(
    data: dict,
    seqsep_edges=DEFAULT_SEQSEP_EDGES,
    split_strategies=("traintest",),
    test_size: float = 0.2,
    max_train: int = 200_000,
    max_test: int | None = None,
    seed: int = 123,
    other_data: dict | None = None,
    other_split_name: str | None = None,
    n_jobs: int = 1,
    exp_dir: str | None = None,
    contact_threshold: float = 8.0,
    ca_tol: float = 0.001,
    metrics: list[str] | None = None,
    partition: dict | None = None,
    only_bins: list[str] | None = None,
):
    split, recycle, layer = str(data["split"]), int(data["recycle"]), int(data["layer"])
    structure_ids = data.get("structure_ids")
    bin_labels = seqsep_bin_labels(seqsep_edges)
    seqsep_bin = data.get("seqsep_bin")
    groups_pair = data["groups_pair"]

    logging.info(
        f"[probing] run_extended_pairwise_probes START: {split} r{recycle}/l{layer}, "
        f"strategies={list(split_strategies)}, metrics={metrics or 'ALL'}, "
        f"only_bins={only_bins or 'ALL'}, {len(groups_pair)} pair row(s)"
    )

    binary_targets = [
        (t, yk) for t, yk in _BINARY_PAIR_TARGETS if metrics is None or t in metrics
    ]
    regression_targets = [
        (t, yk, k, f)
        for t, yk, k, f in _REGRESSION_PAIR_TARGETS
        if metrics is None or t in metrics
    ]
    logging.debug(
        f"[probing] {split} r{recycle}/l{layer}: binary_targets={[t for t, _ in binary_targets]}, "
        f"regression_targets={[t for t, _, _, _ in regression_targets]}"
    )

    if exp_dir is not None and any(
        f == "ca_agreement" for _, _, _, f in regression_targets
    ):
        needed_ids = {
            structure_ids[g] for g in np.unique(groups_pair) if g < len(structure_ids)
        }
        _precompute_predicted_ca_cache(exp_dir, split, needed_ids)
        if other_data is not None:
            other_ids_field = other_data.get("structure_ids")
            other_groups_field = other_data.get("groups_pair")
            if other_ids_field is not None and other_groups_field is not None:
                other_needed = {
                    other_ids_field[g]
                    for g in np.unique(other_groups_field)
                    if g < len(other_ids_field)
                }
                _precompute_predicted_ca_cache(
                    exp_dir, str(other_data["split"]), other_needed
                )

    bin_slices = {"all": np.ones(len(groups_pair), dtype=bool)}
    if seqsep_bin is not None:
        for b, label in enumerate(bin_labels):
            bin_slices[label] = seqsep_bin == b

    feats = build_baseline_features(data)
    other_feats = build_baseline_features(other_data) if other_data is not None else {}
    other_groups = other_data["groups_pair"] if other_data is not None else None
    other_seqsep = other_data.get("seqsep_bin") if other_data is not None else None
    other_bin_slices = (
        {"all": np.ones(len(other_groups), dtype=bool)}
        if other_data is not None
        else {}
    )
    if other_data is not None and other_seqsep is not None:
        for b, label in enumerate(bin_labels):
            other_bin_slices[label] = other_seqsep == b

    strategies = list(split_strategies)
    if other_data is not None:
        strategies = strategies + ["cross"]

    def _process_leaf(analysis, Xb_full, strategy, bin_label, sl):
        logging.debug(
            f"[probing] leaf START: {split} r{recycle}/l{layer} analysis={analysis} "
            f"strategy={strategy} bin={bin_label} ({int(sl.sum())} row(s) in this bin)"
        )
        if not sl.any():
            logging.debug(
                f"[probing] leaf SKIP (empty bin): {analysis}/{strategy}/{bin_label}"
            )
            return [], []
        target_split = other_split_name if strategy == "cross" else None
        agg_local, macro_local = [], []
        Xb, gb = Xb_full[sl], groups_pair[sl]

        cross_ok = strategy == "cross" and analysis in other_feats
        other_sl = other_bin_slices.get(bin_label) if strategy == "cross" else None
        if strategy == "cross" and (
            not cross_ok or other_sl is None or not other_sl.any()
        ):
            other_Xo_raw, other_go_raw = None, None
        elif strategy == "cross":
            other_Xo_raw = other_feats[analysis][other_sl]
            other_go_raw = other_groups[other_sl]
        else:
            other_Xo_raw, other_go_raw = None, None

        if strategy == "cross" and other_Xo_raw is None:
            logging.debug(
                f"[probing] leaf SKIP (no usable cross data): {analysis}/{strategy}/{bin_label}"
            )
            return [], []

        tr_idx_bin = te_idx_bin = None
        if strategy == "traintest" and partition is not None:
            tr_idx_bin, te_idx_bin = _train_test_idx_from_partition(
                gb, structure_ids, partition
            )

        def _emit_agg(target, metric, agg, value, n):
            agg_local.append(
                dict(
                    split=split,
                    source_split=split,
                    target_split=target_split or split,
                    recycle=recycle,
                    layer=layer,
                    analysis=analysis,
                    split_strategy=strategy,
                    target=target,
                    seqsep_bin=bin_label,
                    metric=metric,
                    agg=agg,
                    value=value,
                    n=n,
                )
            )

        def _emit_macro(target, metric, rows):
            for r in rows:
                macro_local.append(
                    dict(
                        split=split,
                        source_split=split,
                        target_split=target_split or split,
                        recycle=recycle,
                        layer=layer,
                        analysis=analysis,
                        split_strategy=strategy,
                        target=target,
                        seqsep_bin=bin_label,
                        metric=metric,
                        structure_id=r["structure_id"],
                        value=r[metric],
                        n=r["n"],
                    )
                )

        for target, y_key in binary_targets:
            logging.debug(
                f"[probing] leaf {analysis}/{strategy}/{bin_label}: processing binary "
                f"target={target}"
            )
            y_sl = data[y_key][sl]
            y_other_sl = other_data[y_key][other_sl] if strategy == "cross" else None
            Xb_v, gb_v, y_v, Xo_v, go_v, yo_v = _prepare_target_rows(
                y_sl,
                Xb,
                gb,
                y_other_sl=y_other_sl,
                Xo=other_Xo_raw,
                go=other_go_raw,
            )
            if len(y_v) == 0 or (
                strategy == "cross" and (yo_v is None or len(yo_v) == 0)
            ):
                logging.debug(
                    f"[probing] leaf {analysis}/{strategy}/{bin_label}: target={target} "
                    f"has 0 usable row(s) after filtering -- skipped"
                )
                continue
            kw = (
                dict(X_other=Xo_v, groups_other=go_v, y_other=yo_v)
                if strategy == "cross"
                else {}
            )
            if tr_idx_bin is not None:
                kw = dict(kw, train_idx=tr_idx_bin, test_idx=te_idx_bin)
            pr_auc, macro = evaluate_binary_probe(
                Xb_v,
                y_v,
                gb_v,
                structure_ids=structure_ids,
                mode=strategy,
                max_train=max_train,
                max_test=max_test,
                seed=seed,
                test_size=test_size,
                **kw,
            )
            _emit_agg(target, "pr_auc", "point", pr_auc, len(y_v))
            _emit_macro(target, "pr_auc", macro)

        for target, y_key, kind, filter_name in regression_targets:
            logging.debug(
                f"[probing] leaf {analysis}/{strategy}/{bin_label}: processing regression "
                f"target={target} kind={kind} filter={filter_name}"
            )
            y_sl = data[y_key][sl]
            extra_mask = _extra_mask_for(
                filter_name, data, sl, exp_dir, contact_threshold, ca_tol
            )
            y_other_sl, extra_mask_other = None, None
            if strategy == "cross":
                y_other_sl = other_data[y_key][other_sl]
                extra_mask_other = _extra_mask_for(
                    filter_name,
                    other_data,
                    other_sl,
                    exp_dir,
                    contact_threshold,
                    ca_tol,
                )
            Xb_v, gb_v, y_v, Xo_v, go_v, yo_v = _prepare_target_rows(
                y_sl,
                Xb,
                gb,
                y_other_sl=y_other_sl,
                Xo=other_Xo_raw,
                go=other_go_raw,
                extra_mask=extra_mask,
                extra_mask_other=extra_mask_other,
            )
            if len(y_v) == 0 or (
                strategy == "cross" and (yo_v is None or len(yo_v) == 0)
            ):
                logging.debug(
                    f"[probing] leaf {analysis}/{strategy}/{bin_label}: target={target} "
                    f"has 0 usable row(s) after filtering -- skipped"
                )
                continue
            kw = (
                dict(X_other=Xo_v, groups_other=go_v, y_other=yo_v)
                if strategy == "cross"
                else {}
            )
            if tr_idx_bin is not None:
                valid_mask = (
                    extra_mask
                    if extra_mask is not None
                    else np.ones(len(gb), dtype=bool)
                )
                valid_mask = valid_mask & ~np.isnan(y_sl)
                remap = -np.ones(len(gb), dtype=np.int64)
                remap[np.flatnonzero(valid_mask)] = np.arange(int(valid_mask.sum()))
                tr_remapped = (
                    remap[tr_idx_bin[remap[tr_idx_bin] >= 0]]
                    if len(tr_idx_bin)
                    else tr_idx_bin
                )
                te_remapped = (
                    remap[te_idx_bin[remap[te_idx_bin] >= 0]]
                    if len(te_idx_bin)
                    else te_idx_bin
                )
                kw = dict(kw, train_idx=tr_remapped, test_idx=te_remapped)
            reg_agg, reg_macro = evaluate_regression_probe(
                Xb_v,
                y_v,
                gb_v,
                structure_ids=structure_ids,
                mode=strategy,
                kind=kind,
                max_train=max_train,
                max_test=max_test,
                seed=seed,
                test_size=test_size,
                **kw,
            )
            headline = "poisson_pseudo_r2" if kind == "poisson" else "r2"
            for metric_name, adict in reg_agg.items():
                for agg_name in ("mean", "median", "iqr"):
                    _emit_agg(target, metric_name, agg_name, adict[agg_name], len(y_v))
            for metric_name in (headline, "rmse", "pearson_r", "spearman_r"):
                _emit_macro(target, metric_name, reg_macro)
            if reg_macro:
                macro_agg = {
                    headline: macro_mean([r[headline] for r in reg_macro]),
                    "rmse": macro_mean([r["rmse"] for r in reg_macro]),
                    "pearson_r": macro_mean([r["pearson_r"] for r in reg_macro]),
                    "spearman_r": macro_mean([r["spearman_r"] for r in reg_macro]),
                }
                for metric_name, v in macro_agg.items():
                    _emit_agg(target, metric_name, "macro_mean", v, len(y_v))

        logging.debug(
            f"[probing] leaf DONE: {analysis}/{strategy}/{bin_label} -> "
            f"{len(agg_local)} agg row(s), {len(macro_local)} macro row(s)"
        )
        return agg_local, macro_local

    leaves = [
        (analysis, Xb_full, strategy, bin_label, sl)
        for analysis, Xb_full in feats.items()
        for strategy in strategies
        for bin_label, sl in bin_slices.items()
        if bin_selected(bin_label, only_bins)
    ]
    logging.info(
        f"[probing] {split} r{recycle}/l{layer}: dispatching {len(leaves)} leaf/leaves "
        f"(analyses={list(feats.keys())}, strategies={strategies}, "
        f"bins={[b for b in bin_slices if bin_selected(b, only_bins)]}) with n_jobs={n_jobs}"
    )
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_process_leaf)(*leaf) for leaf in leaves
    )

    agg_rows = [row for agg_local, _ in results for row in agg_local]
    macro_rows = [row for _, macro_local in results for row in macro_local]
    logging.info(
        f"[probing] run_extended_pairwise_probes DONE: {split} r{recycle}/l{layer} -> "
        f"{len(agg_rows)} agg row(s), {len(macro_rows)} macro row(s)"
    )
    return agg_rows, macro_rows


def run_extended_residue_probes(
    data: dict,
    split_strategies=("traintest",),
    test_size: float = 0.2,
    max_train: int = 200_000,
    max_test: int | None = None,
    seed: int = 123,
    other_data: dict | None = None,
    other_split_name: str | None = None,
    n_jobs: int = 1,
    metrics: list[str] | None = None,
    partition: dict | None = None,
    only_bins: list[str] | None = None,
    contact_bins: bool = False,
    seqsep_edges=DEFAULT_SEQSEP_EDGES,
):
    split, recycle, layer = str(data["split"]), int(data["recycle"]), int(data["layer"])
    structure_ids = data.get("structure_ids")
    groups_residue = data["groups_residue"]

    residue_targets = expand_residue_targets(
        _REGRESSION_RESIDUE_TARGETS, metrics, only_bins, contact_bins, seqsep_edges
    )
    missing = sorted({yk for _, yk, _, _, _ in residue_targets if yk not in data})
    if missing:
        raise KeyError(
            f"{missing} missing from data -- combine_checkpoint_with_geometry(..., "
            f"residue_contact_bins=True) is required for contact_bins=True."
        )
    logging.info(
        f"[probing] run_extended_residue_probes START: {split} r{recycle}/l{layer}, "
        f"residue_targets={[(t, b) for t, _, _, _, b in residue_targets]}, "
        f"{len(groups_residue)} residue row(s)"
    )
    if not residue_targets:
        logging.info(
            "[probing] run_extended_residue_probes: no residue targets requested -- skipping"
        )
        return [], []

    feats = build_residue_baseline_features(data)
    other_feats = (
        build_residue_baseline_features(other_data) if other_data is not None else {}
    )
    other_groups = other_data["groups_residue"] if other_data is not None else None
    other_structure_ids = (
        other_data.get("structure_ids") if other_data is not None else None
    )

    strategies = list(split_strategies)
    if other_data is not None:
        strategies = strategies + ["cross"]

    def _process_leaf(
        analysis, X_full, strategy, target, y_key, kind, filter_name, bin_label
    ):
        logging.debug(
            f"[probing] residue leaf START: {analysis}/{strategy}/{target}/{bin_label} "
            f"kind={kind} filter={filter_name}"
        )
        target_split = other_split_name if strategy == "cross" else None
        if strategy == "cross" and analysis not in other_feats:
            return [], []

        y = data[y_key]
        extra_mask = _extra_mask_for_residue(filter_name, y)
        valid = _prepare_target_rows_flat(y, extra_mask=extra_mask)
        Xv, yv, gv = X_full[valid], y[valid], groups_residue[valid]
        if len(yv) == 0:
            logging.debug(
                f"[probing] residue leaf {analysis}/{strategy}/{target}/{bin_label}: 0 usable "
                f"row(s) after filtering -- skipped"
            )
            return [], []

        kw = {}
        if strategy == "cross":
            y_other = other_data[y_key]
            extra_mask_other = _extra_mask_for_residue(filter_name, y_other)
            valid_other = _prepare_target_rows_flat(
                y_other, extra_mask=extra_mask_other
            )
            Xo, yo, go = (
                other_feats[analysis][valid_other],
                y_other[valid_other],
                other_groups[valid_other],
            )
            if len(yo) == 0:
                return [], []
            kw = dict(
                X_other=Xo,
                groups_other=go,
                structure_ids_other=other_structure_ids,
                y_other=yo,
            )
        elif strategy == "traintest" and partition is not None:
            valid_idx = np.flatnonzero(valid)
            tr_full, te_full = _train_test_idx_from_partition(
                groups_residue, structure_ids, partition
            )
            remap = -np.ones(len(groups_residue), dtype=np.int64)
            remap[valid_idx] = np.arange(len(valid_idx))
            tr = remap[tr_full[remap[tr_full] >= 0]] if len(tr_full) else tr_full
            te = remap[te_full[remap[te_full] >= 0]] if len(te_full) else te_full
            kw = dict(train_idx=tr, test_idx=te)

        reg_agg, reg_macro = evaluate_regression_probe(
            Xv,
            yv,
            gv,
            structure_ids=structure_ids,
            mode=strategy,
            kind=kind,
            max_train=max_train,
            max_test=max_test,
            seed=seed,
            test_size=test_size,
            **kw,
        )
        headline = "poisson_pseudo_r2" if kind == "poisson" else "r2"

        agg_local, macro_local = [], []
        for metric_name, adict in reg_agg.items():
            for agg_name in ("mean", "median", "iqr"):
                agg_local.append(
                    dict(
                        split=split,
                        source_split=split,
                        target_split=target_split or split,
                        recycle=recycle,
                        layer=layer,
                        analysis=analysis,
                        split_strategy=strategy,
                        target=target,
                        seqsep_bin=bin_label,
                        metric=metric_name,
                        agg=agg_name,
                        value=adict[agg_name],
                        n=len(yv),
                    )
                )
        if reg_macro:
            macro_agg = {
                headline: macro_mean([r[headline] for r in reg_macro]),
                "rmse": macro_mean([r["rmse"] for r in reg_macro]),
                "pearson_r": macro_mean([r["pearson_r"] for r in reg_macro]),
                "spearman_r": macro_mean([r["spearman_r"] for r in reg_macro]),
            }
            for metric_name, v in macro_agg.items():
                agg_local.append(
                    dict(
                        split=split,
                        source_split=split,
                        target_split=target_split or split,
                        recycle=recycle,
                        layer=layer,
                        analysis=analysis,
                        split_strategy=strategy,
                        target=target,
                        seqsep_bin=bin_label,
                        metric=metric_name,
                        agg="macro_mean",
                        value=v,
                        n=len(yv),
                    )
                )
        for metric_name in (headline, "rmse", "pearson_r", "spearman_r"):
            for r in reg_macro:
                macro_local.append(
                    dict(
                        split=split,
                        source_split=split,
                        target_split=target_split or split,
                        recycle=recycle,
                        layer=layer,
                        analysis=analysis,
                        split_strategy=strategy,
                        target=target,
                        seqsep_bin=bin_label,
                        metric=metric_name,
                        structure_id=r["structure_id"],
                        value=r[metric_name],
                        n=r["n"],
                    )
                )
        logging.debug(
            f"[probing] residue leaf DONE: {analysis}/{strategy}/{target}/{bin_label} -> "
            f"{len(agg_local)} agg row(s), {len(macro_local)} macro row(s)"
        )
        return agg_local, macro_local

    leaves = [
        (analysis, X_full, strategy, target, y_key, kind, filter_name, bin_label)
        for analysis, X_full in feats.items()
        for strategy in strategies
        for target, y_key, kind, filter_name, bin_label in residue_targets
    ]
    logging.info(
        f"[probing] {split} r{recycle}/l{layer}: dispatching {len(leaves)} residue leaf/leaves "
        f"with n_jobs={n_jobs}"
    )
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_process_leaf)(*leaf) for leaf in leaves
    )
    agg_rows = [row for agg_local, _ in results for row in agg_local]
    macro_rows = [row for _, macro_local in results for row in macro_local]
    logging.info(
        f"[probing] run_extended_residue_probes DONE: {split} r{recycle}/l{layer} -> "
        f"{len(agg_rows)} agg row(s), {len(macro_rows)} macro row(s)"
    )
    return agg_rows, macro_rows
