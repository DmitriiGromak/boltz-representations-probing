from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, r2_score

from boltz_probing.core.probing_bins import (
    bin_selected,
    expand_residue_targets,
    seqsep_bin_labels,
)
from boltz_probing.core.probing_features import (
    _to_dense,
    build_baseline_features,
    build_residue_baseline_features,
)
from boltz_probing.core.probing_filters import _extra_mask_for, _extra_mask_for_residue
from boltz_probing.core.probing_metrics import (
    _MIN_STD,
    ALL_METRICS,
    _fit_binary,
    _fit_poisson,
    _fit_regression,
    _per_structure_binary,
    _per_structure_regression,
    _stratified_subsample,
    poisson_pseudo_r2,
    rmse,
)
from boltz_probing.core.probing_partition import (
    _prepare_target_rows_flat,
    _row_membership_mask,
)


def _select_rows_for_cache(
    data: dict,
    sl: np.ndarray,
    metric: str,
    exp_dir: str,
    contact_threshold: float,
    ca_tol: float,
    restrict_ids: set | None = None,
):
    spec = ALL_METRICS[metric]
    y_sl = data[spec["y_key"]][sl]
    valid = ~np.isnan(np.asarray(y_sl, dtype=np.float64))
    if spec["filter"] is not None:
        extra = _extra_mask_for(
            spec["filter"], data, sl, exp_dir, contact_threshold, ca_tol
        )
        if extra is not None:
            valid = valid & extra
    if restrict_ids is not None:
        member = _row_membership_mask(
            data["groups_pair"][sl], data["structure_ids"], restrict_ids
        )
        valid = valid & member
    if valid.sum() < 10:
        return None, None
    return valid, y_sl[valid]


def _select_residue_rows_for_cache(
    data: dict, metric: str, restrict_ids: set | None = None, y_key: str | None = None
):
    spec = ALL_METRICS[metric]
    y = data[y_key or spec["y_key"]]
    extra = _extra_mask_for_residue(spec["filter"], y)
    valid = _prepare_target_rows_flat(y, extra_mask=extra)
    if restrict_ids is not None:
        member = _row_membership_mask(
            data["groups_residue"], data["structure_ids"], restrict_ids
        )
        valid = valid & member
    if valid.sum() < 10:
        return None, None
    return valid, y[valid]


def _residue_cache_targets(metric: str, only_bins, contact_bins: bool, seqsep_edges):
    """-> [(y_key, bin_label)] for one residue metric under the current bin options."""
    spec = ALL_METRICS[metric]
    return [
        (yk, b)
        for _, yk, _, _, b in expand_residue_targets(
            [(metric, spec["y_key"], spec["kind"], spec["filter"])],
            None,
            only_bins,
            contact_bins,
            seqsep_edges,
        )
    ]


def fit_probe(X, y, kind: str, max_train: int = 200_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    if kind == "binary":
        y_bin = (np.asarray(y) > 0).astype(int)
        if len(np.unique(y_bin)) < 2:
            return None
        if len(idx) > max_train:
            idx = _stratified_subsample(y_bin, idx, max_train, rng)
        return _fit_binary(X[idx], y_bin[idx])
    if len(idx) > max_train:
        idx = rng.choice(idx, max_train, replace=False)
    if kind == "poisson":
        return _fit_poisson(X[idx], y[idx])
    return _fit_regression(X[idx], y[idx])


def evaluate_probe_on(
    model,
    kind: str,
    X,
    y,
    groups,
    structure_ids=None,
    max_test: int = 200_000,
    seed: int = 0,
):
    if model is None:
        headline_key = "poisson_pseudo_r2" if kind == "poisson" else "r2"
        empty = {
            headline_key: float("nan"),
            "rmse": float("nan"),
            "pearson_r": float("nan"),
            "spearman_r": float("nan"),
        }
        return (float("nan") if kind == "binary" else empty), []

    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))

    if kind == "binary":
        y_bin = (np.asarray(y) > 0).astype(int)
        if len(idx) > max_test:
            idx = _stratified_subsample(y_bin, idx, max_test, rng)
        X_te, y_te, g_te = X[idx], y_bin[idx], groups[idx]
        if len(np.unique(y_te)) < 2:
            return float("nan"), []
        prob = model.predict_proba(_to_dense(X_te))[:, 1]
        pr_auc = float(average_precision_score(y_te, prob))
        macro = _per_structure_binary(y_te, prob, g_te, structure_ids)
        return pr_auc, macro

    if len(idx) > max_test:
        idx = rng.choice(idx, max_test, replace=False)
    X_te, y_te, g_te = X[idx], y[idx], groups[idx]
    pred = model.predict(_to_dense(X_te))

    agg = dict(rmse=rmse(y_te, pred))
    if kind == "poisson":
        agg["poisson_pseudo_r2"] = poisson_pseudo_r2(y_te, pred)
    else:
        agg["r2"] = float(r2_score(y_te, pred))
    if np.std(pred) > _MIN_STD and np.std(y_te) > _MIN_STD:
        agg["pearson_r"] = float(pearsonr(pred, y_te)[0])
        agg["spearman_r"] = float(spearmanr(pred, y_te)[0])
    else:
        agg["pearson_r"] = agg["spearman_r"] = float("nan")
    macro = _per_structure_regression(y_te, pred, g_te, structure_ids, kind=kind)
    return agg, macro


def model_cache_path(
    models_dir: str,
    split: str,
    recycle: int,
    layer: int,
    analysis: str,
    seqsep_bin: str,
    metric: str,
) -> Path:
    return (
        Path(models_dir)
        / split
        / f"recycle{recycle}_layer{layer}"
        / f"{analysis}__{seqsep_bin}__{metric}.joblib"
    )


def model_exists(
    models_dir: str,
    split: str,
    recycle: int,
    layer: int,
    metric: str,
    bin_label: str,
    analysis: str = "aligned",
) -> bool:
    return model_cache_path(
        models_dir, split, recycle, layer, analysis, bin_label, metric
    ).exists()


def fit_and_cache_split_models(
    data: dict,
    exp_dir: str,
    seqsep_edges,
    models_dir: str,
    contact_threshold: float,
    ca_tol: float,
    max_train: int,
    seed: int,
    metrics: list[str],
    restrict_ids: set | None = None,
    only_bins: list[str] | None = None,
    contact_bins: bool = False,
) -> list[str]:
    split, recycle, layer = str(data["split"]), int(data["recycle"]), int(data["layer"])
    bin_labels = seqsep_bin_labels(seqsep_edges)
    seqsep_bin = data.get("seqsep_bin")
    groups_pair = data["groups_pair"]

    logging.info(
        f"[probing] fit_and_cache_split_models START: {split} r{recycle}/l{layer}, "
        f"metrics={metrics}, only_bins={only_bins or 'ALL'}, contact_bins={contact_bins}, "
        f"restrict_to_train_pool={'yes' if restrict_ids else 'no'}"
    )

    pair_feats = build_baseline_features(data)
    residue_feats = build_residue_baseline_features(data)

    written = []
    for metric in metrics:
        spec = ALL_METRICS[metric]
        logging.debug(
            f"[probing] fit_and_cache_split_models: metric={metric} (kind={spec['kind']}, "
            f"residue={spec['residue']})"
        )
        if spec["residue"]:
            for y_key, rbin in _residue_cache_targets(
                metric, only_bins, contact_bins, seqsep_edges
            ):
                if y_key not in data:
                    raise KeyError(
                        f"{y_key!r} missing from data (contact_bins requires "
                        f"combine_checkpoint_with_geometry(..., residue_contact_bins=True))."
                    )
                valid, y_valid = _select_residue_rows_for_cache(
                    data, metric, restrict_ids=restrict_ids, y_key=y_key
                )
                if valid is None:
                    logging.debug(
                        f"[probing] metric={metric} bin={rbin}: too few usable residue row(s) -- skipped"
                    )
                    continue
                for analysis, Xf in residue_feats.items():
                    model = fit_probe(
                        Xf[valid], y_valid, spec["kind"], max_train=max_train, seed=seed
                    )
                    if model is None:
                        continue
                    path = model_cache_path(
                        models_dir, split, recycle, layer, analysis, rbin, metric
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(dict(model=model, kind=spec["kind"]), path)
                    written.append(str(path))
                    logging.debug(f"[probing] cached model: {path}")
            continue

        bin_slices = {"all": np.ones(len(groups_pair), dtype=bool)}
        if seqsep_bin is not None:
            for b, label in enumerate(bin_labels):
                bin_slices[label] = seqsep_bin == b

        for bin_label, sl in bin_slices.items():
            if not bin_selected(bin_label, only_bins) or not sl.any():
                continue
            valid_within_sl, y_valid = _select_rows_for_cache(
                data,
                sl,
                metric,
                exp_dir,
                contact_threshold,
                ca_tol,
                restrict_ids=restrict_ids,
            )
            if valid_within_sl is None:
                logging.debug(
                    f"[probing] metric={metric} bin={bin_label}: too few usable row(s) -- skipped"
                )
                continue
            for analysis, Xf_full in pair_feats.items():
                Xf_valid = Xf_full[sl][valid_within_sl]
                model = fit_probe(
                    Xf_valid, y_valid, spec["kind"], max_train=max_train, seed=seed
                )
                if model is None:
                    continue
                path = model_cache_path(
                    models_dir, split, recycle, layer, analysis, bin_label, metric
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(dict(model=model, kind=spec["kind"]), path)
                written.append(str(path))
                logging.debug(f"[probing] cached model: {path}")
    logging.info(
        f"[probing] fit_and_cache_split_models DONE: {split} r{recycle}/l{layer} -> "
        f"{len(written)} model(s) cached"
    )
    return written


def evaluate_cached_models_on_split(
    source_split: str,
    data: dict,
    exp_dir: str,
    seqsep_edges,
    models_dir: str,
    contact_threshold: float,
    ca_tol: float,
    max_test: int,
    seed: int,
    metrics: list[str],
    restrict_ids: set | None = None,
    only_bins: list[str] | None = None,
    contact_bins: bool = False,
):
    target_split, recycle, layer = (
        str(data["split"]),
        int(data["recycle"]),
        int(data["layer"]),
    )
    bin_labels = seqsep_bin_labels(seqsep_edges)
    seqsep_bin = data.get("seqsep_bin")
    groups_pair = data["groups_pair"]

    logging.info(
        f"[probing] evaluate_cached_models_on_split START: {source_split} -> {target_split} "
        f"r{recycle}/l{layer}, metrics={metrics}, only_bins={only_bins or 'ALL'}, "
        f"contact_bins={contact_bins}, restrict_to_held_out={'yes' if restrict_ids else 'no'}"
    )

    pair_feats = build_baseline_features(data)
    residue_feats = build_residue_baseline_features(data)
    structure_ids = data.get("structure_ids")

    agg_rows, macro_rows = [], []

    def _emit(analysis, bin_label, metric, agg_dict, macro_list, n):
        for metric_name, value in agg_dict.items():
            agg_rows.append(
                dict(
                    split="",
                    source_split=source_split,
                    target_split=target_split,
                    recycle=recycle,
                    layer=layer,
                    analysis=analysis,
                    split_strategy="cross",
                    target=metric,
                    seqsep_bin=bin_label,
                    metric=metric_name,
                    agg="point",
                    value=value,
                    n=n,
                )
            )
        for row in macro_list:
            for metric_name, value in row.items():
                if metric_name in ("structure_id", "n"):
                    continue
                macro_rows.append(
                    dict(
                        split="",
                        source_split=source_split,
                        target_split=target_split,
                        recycle=recycle,
                        layer=layer,
                        analysis=analysis,
                        split_strategy="cross",
                        target=metric,
                        seqsep_bin=bin_label,
                        metric=metric_name,
                        structure_id=row["structure_id"],
                        value=value,
                        n=row["n"],
                    )
                )

    for metric in metrics:
        spec = ALL_METRICS[metric]
        logging.debug(f"[probing] evaluate_cached_models_on_split: metric={metric}")
        if spec["residue"]:
            groups = data["groups_residue"]
            for y_key, rbin in _residue_cache_targets(
                metric, only_bins, contact_bins, seqsep_edges
            ):
                if y_key not in data:
                    raise KeyError(
                        f"{y_key!r} missing from data (contact_bins requires "
                        f"combine_checkpoint_with_geometry(..., residue_contact_bins=True))."
                    )
                valid, y_valid = _select_residue_rows_for_cache(
                    data, metric, restrict_ids=restrict_ids, y_key=y_key
                )
                if valid is None:
                    continue
                for analysis, Xf in residue_feats.items():
                    path = model_cache_path(
                        models_dir, source_split, recycle, layer, analysis, rbin, metric
                    )
                    if not path.exists():
                        logging.debug(f"[probing] no cached model at {path} -- skipped")
                        continue
                    obj = joblib.load(path)
                    agg, macro = evaluate_probe_on(
                        obj["model"],
                        obj["kind"],
                        Xf[valid],
                        y_valid,
                        groups[valid],
                        structure_ids,
                        max_test=max_test,
                        seed=seed,
                    )
                    _emit(
                        analysis,
                        rbin,
                        metric,
                        dict(pr_auc=agg) if obj["kind"] == "binary" else agg,
                        macro,
                        int(valid.sum()),
                    )
            continue

        bin_slices = {"all": np.ones(len(groups_pair), dtype=bool)}
        if seqsep_bin is not None:
            for b, label in enumerate(bin_labels):
                bin_slices[label] = seqsep_bin == b

        for bin_label, sl in bin_slices.items():
            if not bin_selected(bin_label, only_bins) or not sl.any():
                continue
            valid_within_sl, y_valid = _select_rows_for_cache(
                data,
                sl,
                metric,
                exp_dir,
                contact_threshold,
                ca_tol,
                restrict_ids=restrict_ids,
            )
            if valid_within_sl is None:
                continue
            groups_valid = groups_pair[sl][valid_within_sl]
            for analysis, Xf_full in pair_feats.items():
                path = model_cache_path(
                    models_dir,
                    source_split,
                    recycle,
                    layer,
                    analysis,
                    bin_label,
                    metric,
                )
                if not path.exists():
                    logging.debug(f"[probing] no cached model at {path} -- skipped")
                    continue
                obj = joblib.load(path)
                Xf_valid = Xf_full[sl][valid_within_sl]
                agg, macro = evaluate_probe_on(
                    obj["model"],
                    obj["kind"],
                    Xf_valid,
                    y_valid,
                    groups_valid,
                    structure_ids,
                    max_test=max_test,
                    seed=seed,
                )
                _emit(
                    analysis,
                    bin_label,
                    metric,
                    dict(pr_auc=agg) if obj["kind"] == "binary" else agg,
                    macro,
                    len(y_valid),
                )

    logging.info(
        f"[probing] evaluate_cached_models_on_split DONE: {source_split} -> {target_split} "
        f"r{recycle}/l{layer} -> {len(agg_rows)} agg row(s)"
    )
    return agg_rows, macro_rows
