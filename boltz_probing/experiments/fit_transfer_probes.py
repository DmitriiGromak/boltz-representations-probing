import logging
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from boltz_probing.core.combine import load_structure_order
from boltz_probing.core.probing_cache import model_cache_path
from boltz_probing.core.probing_cv import _fit_kind, _predict
from boltz_probing.core.probing_filters import _predicted_ca_coords
from boltz_probing.core.probing_metrics import (
    ALL_METRICS,
    _per_structure_binary,
    _per_structure_regression,
)
from boltz_probing.core.probing_partition import load_holdout_partition

EXP = Path("exp_1_upd_300")
OUT = EXP / "paper_final" / "cross_12plus"
SPLITS = ("similar_both", "seq_novel_but_struct_hit", "novel_both")
TARGETS = {
    "contact": "pr_auc",
    "min_atom_contact": "pr_auc",
    "distance": "rmse",
    "min_atom_distance": "rmse",
}

BIN = "12+"
CAP = 200_000
SEED = 123


def load_pair_matrix(checkpoint, split, *, scratch_dir=None):
    """Extract the pair matrix to a memory-mapped file.

    Parameters
    ----------
    checkpoint : str or Path
        Representation archive containing `X_pair.npy`.
    split : str
        Split name used to identify the scratch file.
    scratch_dir : str or Path, optional
        Directory for the extracted matrix. Defaults to the transfer work area.

    Returns
    -------
    numpy.memmap
        Read-only pair features in checkpoint row order.

    """
    scratch_dir = OUT / "scratch" if scratch_dir is None else Path(scratch_dir)
    cache = scratch_dir / f"{split}_X_pair.npy"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        pending = cache.with_suffix(".partial")
        with (
            ZipFile(checkpoint) as archive,
            archive.open("X_pair.npy") as source,
            pending.open("wb") as target,
        ):
            shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
        pending.replace(cache)
    return np.load(cache, mmap_mode="r")


def checkpoint_rows(checkpoint, split, structure_ids, keep_ids, matrix_length):
    with np.load(checkpoint) as capture:
        groups = capture["groups_pair"]
    starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
    ends = np.r_[starts[1:], len(groups)]
    block_ids = groups[starts]
    if not (
        len(groups) == matrix_length
        and np.all(np.diff(block_ids) > 0)
        and set(block_ids) == set(range(len(structure_ids)))
    ):
        raise ValueError(f"{split}: unexpected checkpoint row layout")

    prepared = {target: ([], [], []) for target in TARGETS}
    for group, start, end in zip(block_ids, starts, ends):
        sid = structure_ids[group]
        if sid not in keep_ids:
            continue
        with np.load(EXP / "geometry" / split / f"{sid}.npz") as geo:
            distance = geo["distance_map"]
            length = len(distance)
            i, j = np.nonzero(~np.eye(length, dtype=bool))
            if len(i) != end - start:
                raise ValueError(
                    f"{split}/{sid}: checkpoint and geometry lengths differ"
                )
            long_range = np.flatnonzero(np.abs(i - j) >= 12)
            i, j = i[long_range], j[long_range]
            native_ca = distance[i, j]
            ref = _predicted_ca_coords(str(EXP), split, sid)
            if len(ref) != length:
                raise ValueError(
                    f"{split}/{sid}: predicted/native C-alpha lengths differ"
                )
            agreement = (
                np.abs(np.linalg.norm(ref[i] - ref[j], axis=-1) - native_ca) <= 0.001
            )
            for target, field in (
                ("contact", "contact_map"),
                ("min_atom_contact", "min_atom_contact"),
                ("distance", "distance_map"),
                ("min_atom_distance", "min_atom_distance"),
            ):
                labels = geo[field][i, j]
                valid = np.isfinite(labels)
                if target == "distance":
                    valid &= native_ca < 8
                if target == "min_atom_distance":
                    valid &= agreement
                indices, values, ids = prepared[target]
                indices.append(long_range[valid] + start)
                values.append(labels[valid])
                ids.append(np.full(valid.sum(), group, dtype=np.int16))
    return {
        target: tuple(np.concatenate(parts) for parts in arrays)
        for target, arrays in prepared.items()
    }


def run_split(split, phase):
    with threadpool_limits(limits=3):
        work = EXP / "results"
        checkpoint = work / split / "reps" / "recycle1_layer63.npz"
        structure_ids = load_structure_order(str(work), split)
        partition = load_holdout_partition(str(work / "holdout"), split)
        train = set(partition["train_pool_ids"])
        test = set(partition["held_out_ids"])
        if train & test or train | test != set(structure_ids):
            raise ValueError(f"{split}: unexpected partition")
        matrix = load_pair_matrix(checkpoint, split)
        prepared = checkpoint_rows(
            checkpoint,
            split,
            structure_ids,
            train if phase == "fit" else test,
            len(matrix),
        )
        split_rows = []
        for target, metric in TARGETS.items():
            kind = ALL_METRICS[target]["kind"]
            selected, labels, groups = prepared.pop(target)
            if len(selected) < 10:
                raise ValueError(f"{split}/{target}: insufficient rows")
            print(
                phase,
                split,
                target,
                "pairs",
                len(selected),
                "structures",
                len(np.unique(groups)),
                flush=True,
            )
            if phase == "fit":
                model = _fit_kind(
                    kind, matrix, selected, labels, CAP, np.random.default_rng(SEED)
                )
                if model is None:
                    raise ValueError(f"{split}/{target}: fit failed")
                path = model_cache_path(
                    str(OUT / "models"), split, 1, 63, "aligned", BIN, target
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump({"model": model, "kind": kind}, path)
                continue
            for source in SPLITS:
                path = model_cache_path(
                    str(OUT / "models"), source, 1, 63, "aligned", BIN, target
                )
                model = joblib.load(path)["model"]
                predictions = _predict(model, kind, matrix, selected)
                score = (
                    _per_structure_binary
                    if kind == "binary"
                    else _per_structure_regression
                )
                for row in score(labels, predictions, groups, structure_ids):
                    split_rows.append(
                        {
                            "source": source,
                            "destination": split,
                            "target": target,
                            "metric": metric,
                            "structure": row["structure_id"],
                            "pairs": row["n"],
                            "value": row[metric],
                        }
                    )
        if split_rows:
            pd.DataFrame(split_rows).to_csv(
                OUT / f"{split}_per_structure.csv", index=False
            )


def summarize():
    rows = pd.concat(
        [pd.read_csv(OUT / f"{split}_per_structure.csv") for split in SPLITS]
    )
    rows.to_csv(OUT / "per_structure.csv", index=False)
    results = []
    rng = np.random.default_rng(SEED)
    for (destination, target, metric), group in rows.groupby(
        ["destination", "target", "metric"]
    ):
        scores = group.pivot(index="structure", columns="source", values="value")
        scores = scores.where(np.isfinite(scores)).dropna(how="all")
        if scores.empty or scores.isna().any().any() or set(scores) != set(SPLITS):
            raise ValueError(
                f"{destination}/{target}: unequal or empty scored structure sets"
            )
        boot = rng.integers(len(scores), size=(2000, len(scores)))
        for source in SPLITS:
            values = scores[source].to_numpy()
            delta = values - scores[destination].to_numpy()
            lo, hi = np.quantile(values[boot].mean(axis=1), [0.025, 0.975])
            dlo, dhi = np.quantile(delta[boot].mean(axis=1), [0.025, 0.975])
            results.append(
                dict(
                    source=source,
                    destination=destination,
                    target=target,
                    metric=metric,
                    estimate=values.mean(),
                    ci_lo=lo,
                    ci_hi=hi,
                    n=len(scores),
                    delta=delta.mean(),
                    delta_ci_lo=dlo,
                    delta_ci_hi=dhi,
                )
            )
    pd.DataFrame(results).to_csv(OUT / "transfer.csv", index=False)

    cosines = []
    for target in TARGETS:
        coefficients = {}
        for split in SPLITS:
            path = model_cache_path(
                str(OUT / "models"), split, 1, 63, "aligned", BIN, target
            )
            model = joblib.load(path)["model"]
            if getattr(model, "_fallback", None) is not None:
                model = model._fallback
            if hasattr(model, "steps"):
                scaler, estimator = model.steps[0][1], model.steps[-1][1]
                coefficients[split] = estimator.coef_.ravel() / scaler.scale_
            else:
                coefficients[split] = model.coef_.ravel()
        for source in SPLITS:
            for other in SPLITS:
                a, b = coefficients[source], coefficients[other]
                cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                cosines.append(
                    dict(
                        target=target, source=source, other_source=other, cosine=cosine
                    )
                )
    pd.DataFrame(cosines).to_csv(OUT / "weight_cosines.csv", index=False)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for phase in ("fit", "eval"):
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(run_split, SPLITS, [phase] * len(SPLITS)))
    summarize()
    print("Cross-split transfer finished.", flush=True)
