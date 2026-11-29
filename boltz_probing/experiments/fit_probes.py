from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing as mp
import os
import resource
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

from threadpoolctl import threadpool_limits

AGG_FIELDS = [
    "split",
    "source_split",
    "target_split",
    "recycle",
    "layer",
    "analysis",
    "split_strategy",
    "target",
    "seqsep_bin",
    "metric",
    "agg",
    "value",
    "n",
]
MACRO_FIELDS = [
    "split",
    "source_split",
    "target_split",
    "recycle",
    "layer",
    "analysis",
    "split_strategy",
    "target",
    "seqsep_bin",
    "metric",
    "structure_id",
    "value",
    "n",
]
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

WITHIN_STRATEGIES = ("traintest",)

_LOG_FORMAT = "%(asctime)s [%(levelname)s] [pid=%(process)d] %(message)s"

_REP_METRICS = {
    "contact": ("pr_auc",),
    "clash": ("pr_auc",),
    "min_atom_contact": ("pr_auc",),
    "clash_severity": ("r2",),
    "distance": ("r2",),
    "min_atom_distance": ("r2",),
    "burial": ("r2",),
    "atom_contact_count": ("r2", "poisson_pseudo_r2"),
}


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 1024.0 if sys.platform != "darwin" else raw / (1024.0 * 1024.0)


def setup_logging(log_file: str, to_console: bool = True) -> logging.Logger:
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    if to_console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def _detect_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def init_worker(log_file: str):
    setup_logging(log_file, to_console=False)
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    threadpool_limits(limits=1)
    logging.info("Worker process started (fresh, will handle exactly 1 job then exit).")


def key(path: Path):
    split = path.parent.parent.name
    a, b = path.stem.split("_")
    return split, int(a.replace("recycle", "")), int(b.replace("layer", ""))


def _kill_pool_now(ex: ProcessPoolExecutor):
    try:
        ex.shutdown(wait=False, cancel_futures=True)
    except TypeError:
        ex.shutdown(wait=False)
    for proc in list(getattr(ex, "_processes", {}).values()):
        if proc.is_alive():
            proc.kill()


def _chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def _run_jobs_fresh_per_batch(
    jobs, submit_fn, outer_workers, on_success, on_error, label, *, log_file
):
    if not jobs:
        return
    ctx = mp.get_context("spawn")
    batches = list(_chunked(jobs, outer_workers))
    total = len(jobs)
    done_count = 0
    for bi, batch in enumerate(batches, 1):
        logging.info(
            f"[{label}] starting batch {bi}/{len(batches)} ({len(batch)} job(s), fresh pool)"
        )
        with ProcessPoolExecutor(
            max_workers=outer_workers,
            mp_context=ctx,
            initializer=init_worker,
            initargs=(log_file,),
        ) as ex:
            futures = {submit_fn(ex, job): job for job in batch}
            try:
                for fut in as_completed(futures):
                    job = futures[fut]
                    done_count += 1
                    try:
                        result = fut.result()
                    except Exception as e:
                        on_error(job, e)
                        continue
                    on_success(job, result, done_count, total)
            except KeyboardInterrupt:
                logging.warning(
                    f"[interrupt] Cancelling queued {label} jobs and killing running "
                    f"worker processes..."
                )
                _kill_pool_now(ex)
                raise
        logging.info(
            f"[{label}] batch {bi}/{len(batches)} done ({done_count}/{total} total); "
            f"pool torn down. Main process peak RSS so far: {_peak_rss_mb():.0f} MB."
        )


def _combine(
    path_str,
    work_dir,
    geometry_dir,
    contact_threshold,
    fa_rep_exclude_bonded_sep,
    seqsep_edges,
    rc,
):
    from boltz_probing.core.combine import combine_checkpoint_with_geometry

    return combine_checkpoint_with_geometry(
        path_str,
        geometry_dir,
        work_dir=work_dir,
        contact_threshold=contact_threshold,
        fa_rep_exclude_bonded_sep=fa_rep_exclude_bonded_sep,
        seqsep_edges=seqsep_edges,
        residue_contact_source=rc["source"],
        residue_contact_distance=rc["distance"],
        residue_contact_bins=bool(rc["binned"]),
    )


def _validation_partitions(split, folds_dir, holdout_dir, n_folds, n_repeats):
    if folds_dir:
        from boltz_probing.core.probing_cv import load_cv_folds

        return load_cv_folds(folds_dir, split, n_folds, n_repeats), None
    if holdout_dir:
        from boltz_probing.core.probing_partition import load_holdout_partition

        return None, load_holdout_partition(holdout_dir, split)
    return None, None


def worker_within(
    path_str,
    work_dir,
    geometry_dir,
    exp_dir,
    contact_threshold,
    fa_rep_exclude_bonded_sep,
    seqsep_edges,
    split_strategies,
    traintest_size,
    max_train,
    max_test,
    ca_tol,
    seed,
    inner_jobs,
    metrics,
    holdout_dir,
    only_bins,
    rc,
):
    from boltz_probing.core.probing import (
        ALL_METRICS,
        load_holdout_partition,
        run_extended_pairwise_probes,
        run_extended_residue_probes,
    )

    strategies = [s for s in split_strategies if s in WITHIN_STRATEGIES]
    if not strategies:
        return [], []

    t0 = time.time()
    data = _combine(
        path_str,
        work_dir,
        geometry_dir,
        contact_threshold,
        fa_rep_exclude_bonded_sep,
        seqsep_edges,
        rc,
    )
    partition = (
        load_holdout_partition(holdout_dir, str(data["split"])) if holdout_dir else None
    )
    logging.info(
        f"[within] combine done in {time.time() - t0:.1f}s: "
        f"{len(data['y_contact'])} pair row(s), {len(data['y_burial'])} residue row(s), "
        f"partition={'balanced' if partition else 'random (no holdout dir)'}, "
        f"only_bins={only_bins}, peak RSS={_peak_rss_mb():.0f} MB"
    )

    pairwise_metrics = [m for m in metrics if not ALL_METRICS[m]["residue"]]
    residue_metrics = [m for m in metrics if ALL_METRICS[m]["residue"]]
    agg_rows, macro_rows = [], []

    if pairwise_metrics:
        t1 = time.time()
        a, m = run_extended_pairwise_probes(
            data,
            seqsep_edges=seqsep_edges,
            split_strategies=strategies,
            test_size=traintest_size,
            max_train=max_train,
            max_test=max_test,
            seed=seed,
            n_jobs=inner_jobs,
            exp_dir=exp_dir,
            contact_threshold=contact_threshold,
            ca_tol=ca_tol,
            metrics=pairwise_metrics,
            partition=partition,
            only_bins=only_bins,
        )
        agg_rows += a
        macro_rows += m
        logging.info(
            f"[within] pairwise probes done in {time.time() - t1:.1f}s: {len(a)} agg row(s)"
        )

    if residue_metrics:
        t2 = time.time()
        a, m = run_extended_residue_probes(
            data,
            split_strategies=strategies,
            test_size=traintest_size,
            max_train=max_train,
            max_test=max_test,
            seed=seed,
            n_jobs=inner_jobs,
            metrics=residue_metrics,
            partition=partition,
            only_bins=only_bins,
            contact_bins=bool(rc["binned"]),
            seqsep_edges=seqsep_edges,
        )
        agg_rows += a
        macro_rows += m
        logging.info(
            f"[within] residue probes done in {time.time() - t2:.1f}s: {len(a)} agg row(s)"
        )

    logging.info(f"[within] job total: {time.time() - t0:.1f}s")
    return agg_rows, macro_rows


def worker_cv(
    path_str,
    work_dir,
    geometry_dir,
    exp_dir,
    contact_threshold,
    fa_rep_exclude_bonded_sep,
    seqsep_edges,
    max_train,
    ca_tol,
    seed,
    inner_jobs,
    metrics,
    holdout_dir,
    only_bins,
    rc,
    n_folds,
    n_repeats,
    folds_dir,
):
    from boltz_probing.core.probing_cv import run_cv_probes

    t0 = time.time()
    data = _combine(
        path_str,
        work_dir,
        geometry_dir,
        contact_threshold,
        fa_rep_exclude_bonded_sep,
        seqsep_edges,
        rc,
    )
    fold_assignment, partition = _validation_partitions(
        str(data["split"]),
        folds_dir,
        holdout_dir,
        n_folds,
        n_repeats,
    )
    logging.info(
        f"[cv] combine done in {time.time() - t0:.1f}s; folds="
        f"{'cached (' + str(folds_dir) + ')' if fold_assignment else 'on-the-fly'}, "
        f"{n_folds}-fold x {n_repeats}, only_bins={only_bins}, peak RSS={_peak_rss_mb():.0f} MB"
    )

    agg_rows, cv_rows = run_cv_probes(
        data,
        seqsep_edges=seqsep_edges,
        n_folds=n_folds,
        n_repeats=n_repeats,
        max_train=max_train,
        seed=seed,
        n_jobs=inner_jobs,
        exp_dir=exp_dir,
        contact_threshold=contact_threshold,
        ca_tol=ca_tol,
        metrics=metrics,
        partition=partition,
        only_bins=only_bins,
        contact_bins=bool(rc["binned"]),
        fold_assignment=fold_assignment,
    )
    logging.info(f"[cv] job total: {time.time() - t0:.1f}s")
    return agg_rows, cv_rows


def worker_orient(
    path_str,
    work_dir,
    geometry_dir,
    exp_dir,
    contact_threshold,
    fa_rep_exclude_bonded_sep,
    seqsep_edges,
    max_train,
    seed,
    inner_jobs,
    holdout_dir,
    only_bins,
    rc,
    n_folds,
    n_repeats,
    folds_dir,
    model,
    min_sep,
):
    from boltz_probing.core.probing_orient import run_orient_probes

    t0 = time.time()
    data = _combine(
        path_str,
        work_dir,
        geometry_dir,
        contact_threshold,
        fa_rep_exclude_bonded_sep,
        seqsep_edges,
        rc,
    )
    fold_assignment, partition = _validation_partitions(
        str(data["split"]),
        folds_dir,
        holdout_dir,
        n_folds,
        n_repeats,
    )
    logging.info(
        f"[orient] combine done in {time.time() - t0:.1f}s; folds="
        f"{'cached (' + str(folds_dir) + ')' if fold_assignment else 'on-the-fly'}, model={model}, "
        f"min_sep={min_sep}, only_bins={only_bins}, peak RSS={_peak_rss_mb():.0f} MB"
    )
    agg_rows, orient_rows = run_orient_probes(
        data,
        seqsep_edges=seqsep_edges,
        n_folds=n_folds,
        n_repeats=n_repeats,
        max_train=max_train,
        seed=seed,
        n_jobs=inner_jobs,
        partition=partition,
        fold_assignment=fold_assignment,
        only_bins=only_bins,
        model=model,
        min_sep=min_sep,
    )
    logging.info(f"[orient] job total: {time.time() - t0:.1f}s")
    return agg_rows, orient_rows


def worker_chem(
    path_str,
    work_dir,
    geometry_dir,
    exp_dir,
    contact_threshold,
    fa_rep_exclude_bonded_sep,
    seqsep_edges,
    max_train,
    seed,
    inner_jobs,
    holdout_dir,
    only_bins,
    rc,
    n_folds,
    n_repeats,
    folds_dir,
    min_sep,
):
    from boltz_probing.core.probing_chem import run_chem_probes

    t0 = time.time()
    data = _combine(
        path_str,
        work_dir,
        geometry_dir,
        contact_threshold,
        fa_rep_exclude_bonded_sep,
        seqsep_edges,
        rc,
    )
    fold_assignment, partition = _validation_partitions(
        str(data["split"]),
        folds_dir,
        holdout_dir,
        n_folds,
        n_repeats,
    )
    logging.info(
        f"[chem] combine done in {time.time() - t0:.1f}s; folds="
        f"{'cached (' + str(folds_dir) + ')' if fold_assignment else 'on-the-fly'}, min_sep={min_sep}, "
        f"max_train={max_train}, only_bins={only_bins}, peak RSS={_peak_rss_mb():.0f} MB"
    )
    agg_rows, chem_rows = run_chem_probes(
        data,
        seqsep_edges=seqsep_edges,
        n_folds=n_folds,
        n_repeats=n_repeats,
        max_train=max_train,
        seed=seed,
        n_jobs=inner_jobs,
        partition=partition,
        fold_assignment=fold_assignment,
        only_bins=only_bins,
        min_sep=min_sep,
    )
    logging.info(f"[chem] job total: {time.time() - t0:.1f}s")
    return agg_rows, chem_rows


def worker_cross_train(
    path_str,
    work_dir,
    geometry_dir,
    exp_dir,
    contact_threshold,
    fa_rep_exclude_bonded_sep,
    seqsep_edges,
    metrics,
    models_dir,
    max_train,
    ca_tol,
    seed,
    holdout_dir,
    only_bins,
    rc,
):
    from boltz_probing.core.probing import (
        fit_and_cache_split_models,
        load_holdout_partition,
    )

    t0 = time.time()
    data = _combine(
        path_str,
        work_dir,
        geometry_dir,
        contact_threshold,
        fa_rep_exclude_bonded_sep,
        seqsep_edges,
        rc,
    )
    restrict_ids = None
    if holdout_dir:
        restrict_ids = load_holdout_partition(holdout_dir, str(data["split"]))[
            "train_pool_ids"
        ]
    logging.info(
        f"[cross-train] combine done in {time.time() - t0:.1f}s, "
        f"restrict_to_train_pool={'yes' if restrict_ids else 'no (no holdout dir)'}, "
        f"only_bins={only_bins}, peak RSS={_peak_rss_mb():.0f} MB"
    )

    written = fit_and_cache_split_models(
        data,
        exp_dir,
        seqsep_edges,
        models_dir,
        contact_threshold,
        ca_tol,
        max_train,
        seed,
        metrics,
        restrict_ids=restrict_ids,
        only_bins=only_bins,
        contact_bins=bool(rc["binned"]),
    )
    logging.info(
        f"[cross-train] cached {len(written)} model(s) in {time.time() - t0:.1f}s total"
    )
    return str(data["split"]), int(data["recycle"]), int(data["layer"]), written


def worker_cross_eval(
    source_split,
    target_path_str,
    work_dir,
    geometry_dir,
    exp_dir,
    contact_threshold,
    fa_rep_exclude_bonded_sep,
    seqsep_edges,
    metrics,
    models_dir,
    max_test,
    ca_tol,
    seed,
    holdout_dir,
    only_bins,
    rc,
):
    from boltz_probing.core.probing import (
        evaluate_cached_models_on_split,
        load_holdout_partition,
    )

    t0 = time.time()
    data = _combine(
        target_path_str,
        work_dir,
        geometry_dir,
        contact_threshold,
        fa_rep_exclude_bonded_sep,
        seqsep_edges,
        rc,
    )
    restrict_ids = None
    if holdout_dir:
        restrict_ids = load_holdout_partition(holdout_dir, str(data["split"]))[
            "held_out_ids"
        ]
    logging.info(
        f"[cross-eval] combine done in {time.time() - t0:.1f}s, "
        f"restrict_to_held_out={'yes' if restrict_ids else 'no (no holdout dir)'}, "
        f"only_bins={only_bins}, peak RSS={_peak_rss_mb():.0f} MB"
    )

    agg_rows, macro_rows = evaluate_cached_models_on_split(
        source_split,
        data,
        exp_dir,
        seqsep_edges,
        models_dir,
        contact_threshold,
        ca_tol,
        max_test,
        seed,
        metrics,
        restrict_ids=restrict_ids,
        only_bins=only_bins,
        contact_bins=bool(rc["binned"]),
    )
    logging.info(
        f"[cross-eval] {source_split} -> {data['split']}: {len(agg_rows)} agg row(s) in "
        f"{time.time() - t0:.1f}s total"
    )
    return agg_rows, macro_rows


def worker_mixture_train(
    paths_by_split: dict,
    work_dir,
    geometry_dir,
    exp_dir,
    contact_threshold,
    fa_rep_exclude_bonded_sep,
    seqsep_edges,
    metrics,
    models_dir,
    max_train,
    ca_tol,
    seed,
    holdout_dir,
    mixture_quota,
    mixture_seed,
    only_bins,
    rc,
    mixture_name="mixture",
):
    from boltz_probing.core.probing import (
        build_mixture_data,
        fit_and_cache_split_models,
        load_holdout_partition,
    )

    t0 = time.time()
    data_by_split, train_pool_by_split = {}, {}
    for split, path in paths_by_split.items():
        data_by_split[split] = _combine(
            str(path),
            work_dir,
            geometry_dir,
            contact_threshold,
            fa_rep_exclude_bonded_sep,
            seqsep_edges,
            rc,
        )
        train_pool_by_split[split] = load_holdout_partition(holdout_dir, split)[
            "train_pool_ids"
        ]
    logging.info(
        f"[mixture-train] combined {len(paths_by_split)} split(s) in {time.time() - t0:.1f}s"
    )

    mixture_data = build_mixture_data(
        data_by_split,
        train_pool_by_split,
        mixture_quota,
        mixture_seed,
        mixture_name=mixture_name,
    )
    logging.info(
        f"[mixture-train] built mixture from {sorted(paths_by_split)}: "
        f"{mixture_quota} structure(s)/split, {len(mixture_data['structure_ids'])} total, "
        f"{len(mixture_data['y_contact'])} pair row(s)"
    )

    written = fit_and_cache_split_models(
        mixture_data,
        exp_dir,
        seqsep_edges,
        models_dir,
        contact_threshold,
        ca_tol,
        max_train,
        seed,
        metrics,
        restrict_ids=None,  # already restricted to train-pool quotas
        only_bins=only_bins,
        contact_bins=bool(rc["binned"]),
    )
    recycle, layer = int(mixture_data["recycle"]), int(mixture_data["layer"])
    logging.info(
        f"[mixture-train] cached {len(written)} model(s) in {time.time() - t0:.1f}s total"
    )
    return mixture_name, recycle, layer, written


def _expected_bins(metric, only_bins, rc):
    """Bins whose rows/models must exist for `metric` to count as done.
    None = legacy "any bin row counts" (pairwise, no --only-bin).  [] = nothing expected.
    A binned residue metric always requires at least its "all" bin, so an earlier unbinned ("n/a") run
    cannot mask a pending binned one."""
    from boltz_probing.core.probing import ALL_METRICS, expected_bins_for

    is_res = ALL_METRICS[metric]["residue"]
    binned = bool(rc["binned"])
    if only_bins is not None:
        return expected_bins_for(metric, is_res, only_bins, binned, tuple(rc["edges"]))
    if not is_res:
        return None
    return ["all"] if binned and metric == "atom_contact_count" else ["n/a"]


def _completed_within(path, strategy: str = "traintest") -> dict:
    """{(split, recycle, layer, analysis, target): {(metric, seqsep_bin), ...}} for rows of `strategy`."""
    done = defaultdict(set)
    if not Path(path).exists():
        return done
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["split_strategy"] == strategy:
                done[
                    (
                        r["split"],
                        int(r["recycle"]),
                        int(r["layer"]),
                        r["analysis"],
                        r["target"],
                    )
                ].add((r["metric"], r.get("seqsep_bin", "n/a")))
    return done


def _within_job_complete(
    split, recycle, layer, metrics, done: dict, only_bins, rc
) -> bool:
    for m in metrics:
        bins = _expected_bins(m, only_bins, rc)
        if bins == []:
            continue
        have = done.get((split, recycle, layer, "aligned", m), set())
        reps = _REP_METRICS.get(m, ("r2",))
        if bins is None:
            if not any(mm in reps for mm, _ in have):
                return False
        else:
            for b in bins:
                if not any((rep, b) in have for rep in reps):
                    return False
    return True


def _completed_cross_eval(path) -> dict:
    """{(source_split, target_split, recycle, layer, target): {seqsep_bin, ...}}"""
    done = defaultdict(set)
    if not Path(path).exists():
        return done
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["split_strategy"] == "cross":
                done[
                    (
                        r["source_split"],
                        r["target_split"],
                        int(r["recycle"]),
                        int(r["layer"]),
                        r["target"],
                    )
                ].add(r.get("seqsep_bin", "n/a"))
    return done


def _cross_eval_complete(
    src, tgt, recycle, layer, metrics, done: dict, only_bins, rc
) -> bool:
    for m in metrics:
        bins = _expected_bins(m, only_bins, rc)
        if bins == []:
            continue
        have = done.get((src, tgt, recycle, layer, m), set())
        if bins is None:
            if not have:
                return False
        elif not set(bins) <= have:
            return False
    return True


def _completed_cross_train(
    models_dir: str, split: str, recycle: int, layer: int, metrics, only_bins, rc
) -> bool:
    """Legacy (any cached pairwise model) unless --only-bin or --residue-contact-bins is active; then every
    expected (metric, bin) 'aligned' model must exist."""
    if only_bins is None and not rc["binned"]:
        d = Path(models_dir) / split / f"recycle{recycle}_layer{layer}"
        return d.exists() and any(d.glob("*.joblib"))
    from boltz_probing.core.probing import model_exists

    for m in metrics:
        bins = _expected_bins(m, only_bins, rc)
        if bins is None:
            bins = ["all"]
        if not all(model_exists(models_dir, split, recycle, layer, m, b) for b in bins):
            return False
    return True


def _completed_cv_bins(path, strategy) -> set:
    done = set()
    if not Path(path).exists():
        return done
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["split_strategy"] == strategy:
                done.add(
                    (
                        row["split"],
                        int(row["recycle"]),
                        int(row["layer"]),
                        row["seqsep_bin"],
                    )
                )
    return done


def _cv_bins_complete(split, recycle, layer, done, only_bins):
    bins = only_bins if only_bins is not None else ["all"]
    return all((split, recycle, layer, bin_label) in done for bin_label in bins)


def _append_csv(out_path, fields, rows):
    if not rows:
        return
    exists = Path(out_path).exists()
    with open(out_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerows(rows)
        f.flush()


def _run_cv_jobs(
    jobs, submit, outer_workers, label, *, log_file, aggregate_csv, structure_csv
):
    def on_success(path, result, done_count, total):
        aggregate_rows, structure_rows = result
        # Write the rows used for bootstrapping before marking their bins complete.
        _append_csv(structure_csv, CV_FIELDS, structure_rows)
        _append_csv(aggregate_csv, AGG_FIELDS, aggregate_rows)
        logging.info(
            f"[{label} {done_count}/{total}] wrote {len(structure_rows)} per-structure + "
            f"{len(aggregate_rows)} agg row(s): {path}"
        )

    def on_error(path, exc):
        logging.error(f"[{label}] job failed: {path}", exc_info=exc)

    _run_jobs_fresh_per_batch(
        jobs, submit, outer_workers, on_success, on_error, label, log_file=log_file
    )


def main():
    from boltz_probing.core.probing import (
        ALL_METRICS,
        all_bin_labels,
        parse_metric_strategy_map,
        resolve_only_bins,
    )

    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", required=True)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--geometry-dir", default=None)
    p.add_argument("--models-dir", default=None)
    p.add_argument(
        "--holdout-dir",
        default=None,
        help="Directory of {split}_holdout.json from boltz_probing.benchmark.create_holdouts. If "
        "omitted, auto-detects {work-dir}/holdout and uses it if that directory "
        "already exists; otherwise falls back to random traintest / full-split "
        "cross eval (uniform test sets disabled).",
    )
    p.add_argument(
        "--cv-folds-dir",
        default=None,
        help="Directory of {split}_cvfolds.json from boltz_probing.benchmark.create_cv_folds. If omitted, auto-detects "
        "{work-dir}/cvfolds; otherwise the cv strategy falls back to on-the-fly folds.",
    )
    p.add_argument("--out-csv", default=None)
    p.add_argument("--macro-out-csv", default=None)
    p.add_argument(
        "--cv-out-csv",
        default=None,
        help="Per-structure CV rows (default {work-dir}/probe_cv_by_structure.csv)",
    )
    p.add_argument("--log-file", default=None)
    p.add_argument(
        "--outer-workers", type=int, default=1, help="Concurrent jobs (processes)."
    )
    p.add_argument(
        "--cpus",
        type=int,
        default=None,
        help="Total CPU budget; each job gets cpus // outer-workers threads.",
    )
    p.add_argument("--geometry-contact-threshold", type=float, default=8.0)
    p.add_argument("--geometry-fa-rep-exclude-bonded-sep", type=int, default=1)
    p.add_argument("--seqsep-edges", type=int, nargs="+", default=[7, 12])
    p.add_argument("--ca-tol", type=float, default=0.001)
    p.add_argument(
        "--metrics",
        nargs="+",
        default=list(ALL_METRICS.keys()),
        choices=list(ALL_METRICS.keys()),
    )
    p.add_argument(
        "--split-strategies",
        nargs="+",
        default=["traintest", "cross"],
        choices=["traintest", "cross", "cv"],
    )
    p.add_argument("--metric-strategy", nargs="+", default=[])
    p.add_argument("--cross-scope", choices=["all", "last-checkpoint"], default="all")
    p.add_argument(
        "--traintest-size",
        type=float,
        default=0.2,
        help="Only used when uniform test sets are disabled (no --holdout-dir, and "
        "{work-dir}/holdout doesn't exist).",
    )
    p.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Must equal boltz_probing.benchmark.create_cv_folds --n-folds.",
    )
    p.add_argument(
        "--cv-repeats",
        type=int,
        default=1,
        help="Number of stored fold partitions to use (<= boltz_probing.benchmark.create_cv_folds --n-repeats).",
    )
    p.add_argument(
        "--chem-probes",
        action="store_true",
        help="Run the chemical-class contact-mode probes (boltz_probing.core.probing_chem) on the cached CV folds.",
    )
    p.add_argument(
        "--chem-only",
        action="store_true",
        help="Skip the traintest / cv / cross phases; run only the chemical-class probes.",
    )
    p.add_argument(
        "--chem-min-sep", type=int, default=0, help="Only pairs with |i-j| >= this."
    )
    p.add_argument(
        "--chem-max-train",
        type=int,
        default=30000,
        help="Max training rows per fold for each chemical-class probe fit.",
    )
    p.add_argument(
        "--chem-out-csv",
        default=None,
        help="Per-structure chemical-class rows (default {work-dir}/probe_chem_by_structure.csv)",
    )
    p.add_argument(
        "--orient-probes",
        action="store_true",
        help="Run the nine orientation probes (boltz_probing.core.probing_orient) on the cached CV folds.",
    )
    p.add_argument(
        "--orient-only",
        action="store_true",
        help="Skip the traintest / cv / cross phases; run only the orientation probes.",
    )
    p.add_argument("--orient-model", choices=["linear", "mlp"], default="linear")
    p.add_argument(
        "--orient-min-sep",
        type=int,
        default=0,
        help="Only pairs with |i-j| >= this (use 12 for the long-range primary analysis).",
    )
    p.add_argument(
        "--orient-out-csv",
        default=None,
        help="Per-structure orientation rows (default {work-dir}/probe_orient_by_structure.csv)",
    )
    p.add_argument("--max-train", type=int, default=200000)
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--mixture-splits",
        nargs="+",
        default=None,
        help="Splits to draw the mixture from (requires an active --holdout-dir). "
        "Default: all splits present at a given checkpoint.",
    )
    p.add_argument(
        "--mixture-quota",
        type=int,
        default=None,
        help="Structures sampled from EACH mixture split's train-pool (equal allocation). "
        "Set this to enable the mixture protocol.",
    )
    p.add_argument("--mixture-seed", type=int, default=123)
    p.add_argument(
        "--only-bin",
        nargs="+",
        default=None,
        metavar="BIN",
        help="Run only these bin(s): 'all' and/or seqsep labels from --seqsep-edges "
        "(default edges -> 0-7 7-12 12-24 24+). Default: every bin.",
    )
    p.add_argument(
        "--residue-contact-bins",
        action="store_true",
        help="Probe atom_contact_count once per bin (all + seqsep bins).",
    )
    p.add_argument(
        "--residue-contact-source",
        choices=["atom_pairs", "min_atom", "ca"],
        default="atom_pairs",
        help="atom_pairs (default): existing y_residue_contact_count (sum of the atom-atom "
        "contact-count matrix; 4.0 A fixed by the geometry cache) split by bin. "
        "min_atom / ca: count of CONTACTING RESIDUES within --residue-contact-distance.",
    )
    p.add_argument(
        "--residue-contact-distance",
        type=float,
        default=None,
        help="Distance (A) for --residue-contact-source min_atom/ca (default 4.0). "
        "Not allowed with atom_pairs.",
    )
    a = p.parse_args()

    if a.outer_workers < 1:
        raise ValueError("--outer-workers must be >= 1")
    if a.cv_folds < 2 or a.cv_repeats < 1:
        raise ValueError("--cv-folds must be >= 2 and --cv-repeats >= 1")
    if (
        a.residue_contact_source == "atom_pairs"
        and a.residue_contact_distance is not None
    ):
        raise ValueError(
            "--residue-contact-distance has no effect with --residue-contact-source atom_pairs "
            "(its threshold is fixed in the geometry cache); use min_atom or ca."
        )

    seqsep_edges = tuple(a.seqsep_edges)
    only_bins = resolve_only_bins(a.only_bin, seqsep_edges)
    rc = dict(
        binned=a.residue_contact_bins,
        source=a.residue_contact_source,
        distance=a.residue_contact_distance
        if a.residue_contact_distance is not None
        else 4.0,
        edges=list(seqsep_edges),
    )

    work_dir = a.work_dir or str(Path(a.exp_dir) / "results")
    geometry_dir = a.geometry_dir or str(Path(a.exp_dir) / "geometry")
    models_dir = a.models_dir or str(Path(work_dir) / "models")
    out_csv = a.out_csv or str(Path(work_dir) / "probe_results.csv")
    macro_out_csv = a.macro_out_csv or str(
        Path(work_dir) / "probe_results_macro_by_structure.csv"
    )
    cv_out_csv = a.cv_out_csv or str(Path(work_dir) / "probe_cv_by_structure.csv")
    chem_out_csv = a.chem_out_csv or str(Path(work_dir) / "probe_chem_by_structure.csv")
    orient_out_csv = a.orient_out_csv or str(
        Path(work_dir) / "probe_orient_by_structure.csv"
    )
    log_file = a.log_file or str(Path(work_dir) / "run_probe_stage.log")
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file, to_console=True)

    default_holdout_dir = Path(work_dir) / "holdout"
    holdout_dir = a.holdout_dir or (
        str(default_holdout_dir) if default_holdout_dir.exists() else None
    )
    default_cvfolds_dir = Path(work_dir) / "cvfolds"
    cvfolds_dir = a.cv_folds_dir or (
        str(default_cvfolds_dir) if default_cvfolds_dir.exists() else None
    )

    if a.mixture_quota is not None and not holdout_dir:
        raise ValueError(
            "--mixture-quota requires an active --holdout-dir (explicit, or "
            f"auto-detected at {default_holdout_dir}, which does not exist yet -- "
            f"run boltz_probing.benchmark.create_holdouts first)."
        )

    total_cpus = a.cpus or _detect_cpu_count()
    inner_jobs = max(1, total_cpus // a.outer_workers)
    max_test = a.max_test or a.max_train

    if a.no_resume:
        for f in (out_csv, macro_out_csv, cv_out_csv, orient_out_csv, chem_out_csv):
            if Path(f).exists():
                Path(f).unlink()
    for f in (out_csv, macro_out_csv, cv_out_csv, orient_out_csv, chem_out_csv):
        Path(f).parent.mkdir(parents=True, exist_ok=True)

    strategy_map = parse_metric_strategy_map(
        a.metrics, a.metric_strategy, a.split_strategies
    )
    traintest_metrics = [m for m, s in strategy_map.items() if "traintest" in s]
    cross_metrics = [m for m, s in strategy_map.items() if "cross" in s]
    cv_metrics = [m for m, s in strategy_map.items() if "cv" in s]
    if a.chem_only or a.orient_only:
        traintest_metrics, cross_metrics, cv_metrics = [], [], []

    logging.info(f"Starting boltz_probing.experiments.fit_probes with args: {vars(a)}")
    logging.info(f"Per-metric strategies: {strategy_map}")
    logging.info(
        f"Bins: only_bins={only_bins or 'ALL'} (valid: {all_bin_labels(seqsep_edges)}); "
        f"residue-contact bins={'ON' if rc['binned'] else 'off'} (source={rc['source']}, "
        f"distance={rc['distance'] if rc['source'] != 'atom_pairs' else 'n/a (fixed by geometry cache)'})"
    )
    logging.info(
        f"holdout_dir={holdout_dir!r} "
        f"(uniform test sets {'ENABLED' if holdout_dir else 'DISABLED'}"
        f"{' -- auto-detected' if holdout_dir and not a.holdout_dir else ''})"
    )
    if cv_metrics:
        if cvfolds_dir:
            logging.info(
                f"cvfolds_dir={cvfolds_dir!r}{' -- auto-detected' if not a.cv_folds_dir else ''} "
                f"({a.cv_folds}-fold x {a.cv_repeats} repeat(s))"
            )
        else:
            logging.warning(
                f"No cached CV folds found ({default_cvfolds_dir} does not exist): falling back to "
                f"on-the-fly length-stratified folds. Run boltz_probing.benchmark.create_cv_folds for covariate-balanced, "
                f"paired and resumable folds."
            )
    logging.info(
        f"CPU budget: {total_cpus} core(s). --outer-workers={a.outer_workers} -> "
        f"{inner_jobs} inner thread(s)/worker."
    )

    files = sorted(Path(work_dir).glob("*/reps/recycle*_layer*.npz"))
    by_split = {}
    for path in files:
        split, _, _ = key(path)
        by_split.setdefault(split, []).append(path)

    try:
        # Within-split holdout
        if traintest_metrics:
            done_within = _completed_within(out_csv, "traintest")
            within_jobs = [
                pth
                for pth in files
                if a.no_resume
                or not _within_job_complete(
                    *key(pth), traintest_metrics, done_within, only_bins, rc
                )
            ]
            logging.info(
                f"=== WITHIN-SPLIT (TRAINTEST) PHASE START "
                f"({len(within_jobs)}/{len(files)} pending, metrics={traintest_metrics}) ==="
            )

            def submit_within(ex, path):
                return ex.submit(
                    worker_within,
                    str(path),
                    work_dir,
                    geometry_dir,
                    a.exp_dir,
                    a.geometry_contact_threshold,
                    a.geometry_fa_rep_exclude_bonded_sep,
                    seqsep_edges,
                    ["traintest"],
                    a.traintest_size,
                    a.max_train,
                    max_test,
                    a.ca_tol,
                    a.seed,
                    inner_jobs,
                    traintest_metrics,
                    holdout_dir,
                    only_bins,
                    rc,
                )

            def on_success_within(path, result, done_count, total):
                agg_rows, macro_rows = result
                _append_csv(out_csv, AGG_FIELDS, agg_rows)
                _append_csv(macro_out_csv, MACRO_FIELDS, macro_rows)
                logging.info(
                    f"[within {done_count}/{total}] wrote {len(agg_rows)} agg row(s): {path}"
                )

            def on_error_within(path, e):
                logging.error(f"[within] job failed: {path}", exc_info=e)

            _run_jobs_fresh_per_batch(
                within_jobs,
                submit_within,
                a.outer_workers,
                on_success_within,
                on_error_within,
                "within",
                log_file=log_file,
            )
            logging.info("=== WITHIN-SPLIT (TRAINTEST) PHASE DONE ===")

        # Cross-validation
        if cv_metrics:
            done_cv = _completed_within(out_csv, "cv")
            cv_jobs = [
                pth
                for pth in files
                if a.no_resume
                or not _within_job_complete(
                    *key(pth), cv_metrics, done_cv, only_bins, rc
                )
            ]
            logging.info(
                f"=== CV PHASE START ({len(cv_jobs)}/{len(files)} pending, metrics={cv_metrics}, "
                f"{a.cv_folds}-fold x {a.cv_repeats}) ==="
            )

            def submit_cv(ex, path):
                return ex.submit(
                    worker_cv,
                    str(path),
                    work_dir,
                    geometry_dir,
                    a.exp_dir,
                    a.geometry_contact_threshold,
                    a.geometry_fa_rep_exclude_bonded_sep,
                    seqsep_edges,
                    a.max_train,
                    a.ca_tol,
                    a.seed,
                    inner_jobs,
                    cv_metrics,
                    holdout_dir,
                    only_bins,
                    rc,
                    a.cv_folds,
                    a.cv_repeats,
                    cvfolds_dir,
                )

            _run_cv_jobs(
                cv_jobs,
                submit_cv,
                a.outer_workers,
                "cv",
                log_file=log_file,
                aggregate_csv=out_csv,
                structure_csv=cv_out_csv,
            )
            logging.info(
                f"=== CV PHASE DONE -> {cv_out_csv} (next: boltz_probing.analysis.bootstrap_scores) ==="
            )

        # Orientation probes
        if a.orient_probes or a.orient_only:
            done_orient = _completed_cv_bins(out_csv, "orient_cv")
            orient_jobs = [
                pth
                for pth in files
                if a.no_resume
                or not _cv_bins_complete(*key(pth), done_orient, only_bins)
            ]
            logging.info(
                f"=== ORIENT PHASE START ({len(orient_jobs)}/{len(files)} pending, model={a.orient_model}, "
                f"min_sep={a.orient_min_sep}, {a.cv_folds}-fold x {a.cv_repeats}) ==="
            )

            def submit_orient(ex, path):
                return ex.submit(
                    worker_orient,
                    str(path),
                    work_dir,
                    geometry_dir,
                    a.exp_dir,
                    a.geometry_contact_threshold,
                    a.geometry_fa_rep_exclude_bonded_sep,
                    seqsep_edges,
                    a.max_train,
                    a.seed,
                    inner_jobs,
                    holdout_dir,
                    only_bins,
                    rc,
                    a.cv_folds,
                    a.cv_repeats,
                    cvfolds_dir,
                    a.orient_model,
                    a.orient_min_sep,
                )

            _run_cv_jobs(
                orient_jobs,
                submit_orient,
                a.outer_workers,
                "orient",
                log_file=log_file,
                aggregate_csv=out_csv,
                structure_csv=orient_out_csv,
            )
            logging.info(
                f"=== ORIENT PHASE DONE -> {orient_out_csv} (next: boltz_probing.analysis.bootstrap_scores) ==="
            )

        # Atom-type contact probes
        if a.chem_probes or a.chem_only:
            done_chem = _completed_cv_bins(out_csv, "chem_cv")
            chem_jobs = [
                pth
                for pth in files
                if a.no_resume or not _cv_bins_complete(*key(pth), done_chem, only_bins)
            ]
            logging.info(
                f"=== CHEM PHASE START ({len(chem_jobs)}/{len(files)} pending, min_sep={a.chem_min_sep}, "
                f"max_train={a.chem_max_train}, {a.cv_folds}-fold x {a.cv_repeats}) ==="
            )

            def submit_chem(ex, path):
                return ex.submit(
                    worker_chem,
                    str(path),
                    work_dir,
                    geometry_dir,
                    a.exp_dir,
                    a.geometry_contact_threshold,
                    a.geometry_fa_rep_exclude_bonded_sep,
                    seqsep_edges,
                    a.chem_max_train,
                    a.seed,
                    inner_jobs,
                    holdout_dir,
                    only_bins,
                    rc,
                    a.cv_folds,
                    a.cv_repeats,
                    cvfolds_dir,
                    a.chem_min_sep,
                )

            _run_cv_jobs(
                chem_jobs,
                submit_chem,
                a.outer_workers,
                "chem",
                log_file=log_file,
                aggregate_csv=out_csv,
                structure_csv=chem_out_csv,
            )
            logging.info(
                f"=== CHEM PHASE DONE -> {chem_out_csv} (next: boltz_probing.analysis.bootstrap_scores) ==="
            )

        # Fit one probe per source split
        cross_files = files
        if cross_metrics and a.cross_scope == "last-checkpoint":
            cross_files = [max(paths, key=key) for paths in by_split.values()]
            logging.info(
                f"--cross-scope=last-checkpoint: {len(cross_files)} checkpoint(s)"
            )

        def _train_done(split, recycle, layer):
            return _completed_cross_train(
                models_dir, split, recycle, layer, cross_metrics, only_bins, rc
            )

        if cross_metrics:
            pending_train = [
                pth for pth in cross_files if a.no_resume or not _train_done(*key(pth))
            ]
            logging.info(
                f"=== CROSS-TRAIN PHASE START ({len(pending_train)}/{len(cross_files)} pending) ==="
            )

            def submit_train(ex, path):
                return ex.submit(
                    worker_cross_train,
                    str(path),
                    work_dir,
                    geometry_dir,
                    a.exp_dir,
                    a.geometry_contact_threshold,
                    a.geometry_fa_rep_exclude_bonded_sep,
                    seqsep_edges,
                    cross_metrics,
                    models_dir,
                    a.max_train,
                    a.ca_tol,
                    a.seed,
                    holdout_dir,
                    only_bins,
                    rc,
                )

            def on_success_train(path, result, done_count, total):
                split, recycle, layer, written = result
                logging.info(
                    f"[cross-train {done_count}/{total}] {split} r{recycle}/l{layer}: "
                    f"cached {len(written)} model(s)"
                )

            def on_error_train(path, e):
                logging.error(f"[cross-train] failed {path}: {e}")

            _run_jobs_fresh_per_batch(
                pending_train,
                submit_train,
                a.outer_workers,
                on_success_train,
                on_error_train,
                "cross-train",
                log_file=log_file,
            )
            logging.info("=== CROSS-TRAIN PHASE DONE ===")

        # Fit the mixed-split probe
        by_rl = {}
        for path in cross_files:
            split, recycle, layer = key(path)
            by_rl.setdefault((recycle, layer), {})[split] = path

        if a.mixture_quota is not None:
            mixture_splits_wanted = set(a.mixture_splits) if a.mixture_splits else None
            mixture_jobs = []
            for (recycle, layer), split_map in by_rl.items():
                splits_here = sorted(split_map)
                if mixture_splits_wanted is not None:
                    splits_here = [s for s in splits_here if s in mixture_splits_wanted]
                if len(splits_here) < 2:
                    continue
                paths_by_split = {s: split_map[s] for s in splits_here}
                if not a.no_resume and _train_done("mixture", recycle, layer):
                    continue
                mixture_jobs.append(paths_by_split)

            logging.info(
                f"=== MIXTURE-TRAIN PHASE START ({len(mixture_jobs)} checkpoint(s) pending) ==="
            )

            def submit_mixture(ex, paths_by_split):
                return ex.submit(
                    worker_mixture_train,
                    paths_by_split,
                    work_dir,
                    geometry_dir,
                    a.exp_dir,
                    a.geometry_contact_threshold,
                    a.geometry_fa_rep_exclude_bonded_sep,
                    seqsep_edges,
                    cross_metrics,
                    models_dir,
                    a.max_train,
                    a.ca_tol,
                    a.seed,
                    holdout_dir,
                    a.mixture_quota,
                    a.mixture_seed,
                    only_bins,
                    rc,
                )

            def on_success_mixture(paths_by_split, result, done_count, total):
                name, recycle, layer, written = result
                logging.info(
                    f"[mixture-train {done_count}/{total}] r{recycle}/l{layer}: "
                    f"cached {len(written)} model(s) from {sorted(paths_by_split)}"
                )

            def on_error_mixture(paths_by_split, e):
                logging.error(f"[mixture-train] failed {sorted(paths_by_split)}: {e}")

            _run_jobs_fresh_per_batch(
                mixture_jobs,
                submit_mixture,
                a.outer_workers,
                on_success_mixture,
                on_error_mixture,
                "mixture-train",
                log_file=log_file,
            )
            logging.info("=== MIXTURE-TRAIN PHASE DONE ===")

        # Evaluate on destination holdouts
        if cross_metrics:
            done_cross = _completed_cross_eval(out_csv)
            cross_jobs = []
            for (recycle, layer), split_map in by_rl.items():
                sources = sorted(split_map)
                if a.mixture_quota is not None and _train_done(
                    "mixture", recycle, layer
                ):
                    sources = sources + ["mixture"]
                for src in sources:
                    for tgt in sorted(split_map):
                        if src == tgt:
                            continue
                        if not a.no_resume and _cross_eval_complete(
                            src,
                            tgt,
                            recycle,
                            layer,
                            cross_metrics,
                            done_cross,
                            only_bins,
                            rc,
                        ):
                            continue
                        cross_jobs.append((src, split_map[tgt]))

            logging.info(
                f"=== CROSS-EVAL PHASE START ({len(cross_jobs)} pending pair(s), including "
                f"mixture if trained) ==="
            )

            def submit_eval(ex, job):
                src_split, tgt_path = job
                return ex.submit(
                    worker_cross_eval,
                    src_split,
                    str(tgt_path),
                    work_dir,
                    geometry_dir,
                    a.exp_dir,
                    a.geometry_contact_threshold,
                    a.geometry_fa_rep_exclude_bonded_sep,
                    seqsep_edges,
                    cross_metrics,
                    models_dir,
                    max_test,
                    a.ca_tol,
                    a.seed,
                    holdout_dir,
                    only_bins,
                    rc,
                )

            def on_success_eval(job, result, done_count, total):
                agg_rows, macro_rows = result
                _append_csv(out_csv, AGG_FIELDS, agg_rows)
                _append_csv(macro_out_csv, MACRO_FIELDS, macro_rows)
                logging.info(
                    f"[cross-eval {done_count}/{total}] {job[0]} -> {job[1]}: "
                    f"{len(agg_rows)} agg row(s)"
                )

            def on_error_eval(job, e):
                logging.error(f"[cross-eval] failed {job}: {e}")

            _run_jobs_fresh_per_batch(
                cross_jobs,
                submit_eval,
                a.outer_workers,
                on_success_eval,
                on_error_eval,
                "cross-eval",
                log_file=log_file,
            )
            logging.info("=== CROSS-EVAL PHASE DONE ===")

    except KeyboardInterrupt:
        logging.warning(
            "Stopped by user; workers were killed. Progress preserved -- re-run to resume."
        )
        sys.exit(130)

    logging.info(f"[done] Aggregate results -> {out_csv}")
    logging.info(f"[done] Per-structure macro results -> {macro_out_csv}")
    logging.info(f"[done] Per-structure CV results -> {cv_out_csv}")
    logging.info(f"[done] Per-structure chemical-class results -> {chem_out_csv}")
    logging.info(f"[done] Per-structure orientation results -> {orient_out_csv}")
    logging.info(f"[done] Cached models -> {models_dir}")


if __name__ == "__main__":
    main()
