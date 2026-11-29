import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import boltz_probing.experiments.fit_transfer_probes as cached
from boltz_probing.core.combine import load_structure_order
from boltz_probing.core.probing_cv import _fold_rows, _predict, load_cv_folds
from boltz_probing.core.probing_metrics import (
    ALL_METRICS,
    _fit_binary,
    _fit_regression,
    _stratified_subsample,
)

EXP = cached.EXP
STAGE = EXP / "paper_final"
RANDOM = EXP / "results_random_cv" / "random_weights"
OUT = STAGE / "random_aligned_long_range"
TARGETS = cached.TARGETS
CHECKPOINTS = {
    (split, recycle, layer)
    for split, recycle, layer in product(cached.SPLITS, (0, 1), range(7, 64, 8))
}
HEADLINE = ["pr_auc", "rmse"]
CHECKPOINT_COLUMNS = ["split", "recycle", "layer"]
KEY = CHECKPOINT_COLUMNS + ["target", "metric", "structure_id"]
BENCHMARK = ("similar_both", 0, 7)


def existing():
    pieces = []
    want = TARGETS.keys()
    for chunk in pd.read_csv(
        RANDOM / "probe_cv_by_structure.csv", chunksize=300_000, low_memory=False
    ):
        rows = chunk.query(
            'analysis == "aligned" and split_strategy == "cv" and seqsep_bin == "12+"'
        )
        pieces.append(rows[rows.target.isin(want) & rows.metric.isin(HEADLINE)])
    data = pd.concat(pieces, ignore_index=True)
    data = data.drop_duplicates()
    for _, group in data.groupby(CHECKPOINT_COLUMNS):
        if set(group.target) != set(TARGETS):
            data = data.drop(group.index)
    if data.duplicated(KEY).any():
        raise ValueError("Original random output has duplicate scores")
    return data


def checkpoints_in(rows):
    return set(rows[CHECKPOINT_COLUMNS].itertuples(index=False, name=None))


def cv_rows(
    matrix, rows, labels, groups, kind, base, fold_map, structure_ids, seed, eval_folds
):
    """Match the stock CV sampler before dispatching independent fold fits."""
    rng = np.random.default_rng(seed)
    fold_ids = fold_map[groups]
    samples = []
    for fold in range(5):
        test = np.flatnonzero(fold_ids == fold)
        train = np.flatnonzero((fold_ids >= 0) & (fold_ids != fold))
        if not len(test) or len(train) < 10:
            continue
        positions = np.arange(len(train))
        if kind == "binary":
            y = (labels[train] > 0).astype(int)
            if np.unique(y).size < 2:
                continue
            if len(train) > 200_000:
                positions = _stratified_subsample(y, positions, 200_000, rng)
        else:
            y = labels[train]
            if len(train) > 200_000:
                positions = rng.choice(positions, 200_000, replace=False)
        if fold in eval_folds:
            samples.append((fold, rows[train[positions]], y[positions], test))

    fit = _fit_binary if kind == "binary" else _fit_regression

    def fit_score(task):
        fold, sampled_rows, sampled_y, test = task
        model = fit(matrix[sampled_rows], sampled_y)
        prediction = _predict(model, kind, matrix, rows[test])
        return _fold_rows(
            base, 0, fold, kind, labels[test], prediction, groups[test], structure_ids
        )

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(samples)))) as executor:
        return [row for result in executor.map(fit_score, samples) for row in result]


def new_rows(key, eval_folds=(0, 1, 2, 3, 4), reference=False):
    split, recycle, layer = key
    prefix = "reference_" if reference else ""
    path = OUT / f"{prefix}{split}_r{recycle}_l{layer}.csv"
    if path.exists():
        return pd.read_csv(path)
    checkpoint = RANDOM / split / "reps" / f"recycle{recycle}_layer{layer}.npz"
    with np.load(checkpoint) as rep:
        if not {"X_pair", "X_residue_single"}.issubset(rep.files):
            raise ValueError(f"{checkpoint}: unexpected feature baselines")
    structure_ids = load_structure_order(str(RANDOM), split)
    (assignment,) = load_cv_folds(str(EXP / "results" / "cvfolds"), split, 5, 1)
    fold_map = np.asarray([assignment.get(sid, -1) for sid in structure_ids])
    if np.any(fold_map < 0):
        raise ValueError(f"{split}: some structures are absent from the cached folds")
    with tempfile.TemporaryDirectory(
        prefix=f"{split}_r{recycle}l{layer}_", dir=OUT
    ) as scratch:
        with threadpool_limits(limits=1):
            matrix = cached.load_pair_matrix(checkpoint, split, scratch_dir=scratch)
            prepared = cached.checkpoint_rows(
                checkpoint, split, structure_ids, set(structure_ids), len(matrix)
            )
            rows = []
            for index, (target, metric) in enumerate(TARGETS.items()):
                selected, labels, groups = prepared.pop(target)
                base = dict(
                    split=split,
                    source_split=split,
                    target_split=split,
                    recycle=recycle,
                    layer=layer,
                    analysis="aligned",
                    split_strategy="cv",
                    target=target,
                    seqsep_bin="12+",
                )
                # Three earlier bins and three analyses per target in the original full run.
                seed = 123 + 3 * len(TARGETS) * 3 + 3 * index
                metrics = cv_rows(
                    matrix,
                    selected,
                    labels.astype(np.float64),
                    groups,
                    ALL_METRICS[target]["kind"],
                    base,
                    fold_map,
                    structure_ids,
                    seed,
                    eval_folds,
                )
                rows.extend(row for row in metrics if row["metric"] == metric)
                print("aligned-only", key, target, "done", flush=True)
            data = pd.DataFrame(rows)
            pending = path.with_suffix(".partial")
            data.to_csv(pending, index=False)
            pending.replace(path)
    return data


def verify(reference, rerun):
    merged = reference.merge(
        rerun,
        on=KEY,
        suffixes=("_reference", "_rerun"),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if len(merged) == 0 or not merged._merge.eq("both").all():
        raise ValueError("Reference check has different structure coverage")
    for col in ("n", "fold"):
        if not merged[f"{col}_reference"].eq(merged[f"{col}_rerun"]).all():
            raise ValueError(f"Reference check has different {col}")
    errors = merged.assign(delta=(merged.value_reference - merged.value_rerun).abs())
    macro = merged.groupby(["target", "metric"])[
        ["value_reference", "value_rerun"]
    ].mean()
    max_diff = (macro["value_rerun"] - macro["value_reference"]).abs().max()
    if not np.isfinite(max_diff) or max_diff > 5e-5:
        raise ValueError(f"Reference check disagrees materially: {max_diff}")
    errors.to_csv(OUT / "reference_checkpoint_validation.csv", index=False)
    print(
        "Validated checkpoint",
        BENCHMARK,
        "max absolute macro delta",
        max_diff,
        flush=True,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recorded = existing()
    available = checkpoints_in(recorded)
    missing = CHECKPOINTS - available
    print(
        "Original random control:",
        len(available),
        "checkpoint-regime jobs available;",
        len(missing),
        "gaps",
        flush=True,
    )
    if missing:
        bench = recorded[
            (recorded.split == BENCHMARK[0])
            & (recorded.recycle == BENCHMARK[1])
            & (recorded.layer == BENCHMARK[2])
        ]
        eval_folds = (0, 4)
        verify(
            bench[bench.fold.isin(eval_folds)],
            new_rows(BENCHMARK, eval_folds, reference=True),
        )
        remaining = sorted(missing)
        while remaining:
            current = checkpoints_in(existing())
            remaining = [key for key in remaining if key not in current]
            if not remaining:
                break
            batch, remaining = remaining[:3], remaining[3:]
            with ProcessPoolExecutor(max_workers=3) as pool:
                list(pool.map(new_rows, batch))
    recorded = existing()
    available = checkpoints_in(recorded)
    outputs = [recorded]
    for key in sorted(CHECKPOINTS - available):
        split, recycle, layer = key
        outputs.append(pd.read_csv(OUT / f"{split}_r{recycle}_l{layer}.csv"))
    combined = pd.concat(outputs, ignore_index=True)
    present = checkpoints_in(combined)
    if present != CHECKPOINTS or combined.duplicated(KEY).any():
        raise ValueError("Aligned random grid incomplete or ambiguous")
    combined.to_csv(OUT / "paper_12plus_per_structure.csv", index=False)
    print(
        "Complete aligned random grid:",
        len(present),
        "checkpoint-regime jobs",
        flush=True,
    )


if __name__ == "__main__":
    main()
