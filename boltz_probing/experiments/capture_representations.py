from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import random
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from boltz_probing.core.cli_bootstrap import (
    DEFAULT_SAMPLING_STEPS,
    run_instrumented_prediction,
)
from boltz_probing.core.combine import save_structure_order
from boltz_probing.core.native_structures import build_manifests_from_exp_dir
from boltz_probing.core.probing import (
    flatten_pair_features,
    pair_valid_mask,
    pooled_token_representation,
)
from boltz_probing.core.structure_lengths import compute_structure_lengths

DRY_RUN_N_PER_SPLIT = 5
_MP_CONTEXT = mp.get_context("spawn")


def _release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def checkpoint_path(work_dir: str | Path, split: str, recycle: int, layer: int) -> Path:
    return Path(work_dir) / split / "reps" / f"recycle{recycle}_layer{layer}.npz"


def split_is_complete(
    work_dir: str, split: str, checkpoint_layers, recycling_steps: int
) -> bool:
    expected = [
        checkpoint_path(work_dir, split, r, l)
        for r in range(recycling_steps + 1)
        for l in checkpoint_layers
    ]
    return bool(expected) and all(path.exists() for path in expected)


def _write_checkpoint_worker(args) -> str:
    """Write the flattened arrays for one checkpoint and publish it atomically."""
    work_dir, split, recycle, layer, arrays = args
    path = checkpoint_path(work_dir, split, recycle, layer)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        pending = Path(scratch) / path.name
        np.savez(pending, split=split, recycle=recycle, layer=layer, **arrays)
        pending.replace(path)
    has_single = "X_residue_single" in arrays
    return (
        f"[{split}] Saved checkpoint recycle={recycle} layer={layer} -> {path} "
        f"({len(arrays['groups_pair'])} pairs, {len(arrays['groups_residue'])} residues, "
        f"single_reps={'yes' if has_single else 'no'})"
    )


def _pool_single_repr(s_full: torch.Tensor, L: int) -> np.ndarray:
    s = s_full[0, :L] if s_full.dim() == 3 else s_full[:L]
    return s.numpy()


def _drain_to_limit(inflight: dict, limit: int, completed: set) -> None:
    """Wait until the number of pending checkpoint writes is below the limit."""
    while len(inflight) >= limit:
        done, _ = wait(inflight, return_when=FIRST_COMPLETED)
        for future in done:
            recycle, layer = inflight.pop(future)
            try:
                print(future.result())
                completed.add((recycle, layer))
            except Exception as exc:
                print(
                    f"[write_checkpoint] FAILED (recycle={recycle} layer={layer}): {exc}"
                )


def _checkpoint_arrays(tensors, singles, structure_order, lengths, mask_cache):
    pair_features, pair_groups = [], []
    residue_features, residue_groups, single_features = [], [], []

    for group, (structure_id, tensor) in enumerate(zip(structure_order, tensors)):
        if structure_id not in lengths:
            continue
        length = lengths[structure_id]
        if length not in mask_cache:
            mask_cache[length] = pair_valid_mask(length)
        pair = (
            tensor[0, :length, :length]
            if tensor.dim() == 4
            else tensor[:length, :length]
        )
        pair = pair.float()
        flattened = flatten_pair_features(pair, mask_cache[length])
        pair_features.append(flattened)
        pair_groups.append(np.full(len(flattened), group))
        residue_features.append(pooled_token_representation(pair, mode="row_mean"))
        residue_groups.append(np.full(length, group))
        if group < len(singles):
            single_features.append(_pool_single_repr(singles[group].float(), length))

    if not pair_features:
        return None

    arrays = {
        "X_pair": np.concatenate(pair_features),
        "groups_pair": np.concatenate(pair_groups),
        "X_residue": np.concatenate(residue_features),
        "groups_residue": np.concatenate(residue_groups),
    }
    if len(single_features) == len(residue_features):
        arrays["X_residue_single"] = np.concatenate(single_features)
    return arrays


def write_split_checkpoints(
    recorder,
    keys,
    structure_order,
    lengths,
    work_dir,
    split,
    executor,
    max_inflight,
    *,
    warn_missing_single=False,
):
    """Write representation checkpoints for one split.

    The recorder releases the tensors for each key as they are flattened.
    Group indices follow the saved structure order.

    Parameters
    ----------
    recorder : PairRepRecorder
        Recorded pair and optional single activations.
    keys : iterable of tuple[int, int]
        Checkpoint keys in (recycle, layer) order of processing.
    structure_order : sequence of str
        Structure IDs in the order used by the recorder.
    lengths : dict[str, int]
        Number of resolved residues per structure.
    work_dir : str or Path
        Root directory for the split's representations.
    split : str
        Novelty split name.
    executor : Executor
        Pool that writes flattened arrays to disk.
    max_inflight : int
        Maximum number of pending writes.
    warn_missing_single : bool, optional
        Emit a warning when a checkpoint has incomplete single activations.

    Returns
    -------
    list[tuple[int, int]]
        Successfully written checkpoint keys in the requested order.

    """
    if max_inflight < 1:
        raise ValueError("max_inflight must be positive")
    keys = tuple(keys)
    mask_cache = {}
    inflight, completed = {}, set()
    for key in keys:
        _drain_to_limit(inflight, max_inflight, completed)
        recycle, layer = key
        arrays = _checkpoint_arrays(
            recorder.records.pop(key),
            recorder.records_single.pop(key, []),
            structure_order,
            lengths,
            mask_cache,
        )
        if arrays is None:
            print(
                f"[{split}] recycle={recycle} layer={layer}: no usable structures, skipping."
            )
            continue

        if warn_missing_single and "X_residue_single" not in arrays:
            print(
                f"[{split}] recycle={recycle} layer={layer}: "
                "single representation unavailable or incomplete, saving pair-derived features."
            )

        future = executor.submit(
            _write_checkpoint_worker, (work_dir, split, recycle, layer, arrays)
        )
        inflight[future] = key
        del arrays

    _drain_to_limit(inflight, 1, completed)
    return [key for key in keys if key in completed]


def run_boltz_stage(
    checkpoint_ckpt_path: str,
    manifests: dict,
    work_dir: str,
    checkpoint_layers,
    recycling_steps: int = 3,
    sampling_steps: int = DEFAULT_SAMPLING_STEPS,
    n_workers: int | None = None,
    write_workers: int | None = None,
    max_inflight_writes: int | None = None,
    msa: str | None = None,
    use_msa_server: bool = False,
    cache: str | None = None,
    layer_attr_path: str | None = None,
    max_retries: int = 3,
    resume: bool = True,
    random_weights: bool = False,
    random_weights_seed: int = 0,
    record_dtype: str = "float16",
):
    write_workers = write_workers or n_workers or mp.cpu_count()
    max_inflight_writes = max_inflight_writes or write_workers

    if random_weights:
        work_dir = str(Path(work_dir) / "random_weights")
        print(f"[run_boltz_stage] --random-weights active: writing under {work_dir}")

    for split_name, manifest in manifests.items():
        if not manifest:
            print(f"[{split_name}] Empty manifest, skipping.")
            continue

        if resume and split_is_complete(
            work_dir, split_name, checkpoint_layers, recycling_steps
        ):
            print(f"[{split_name}] All expected checkpoints already on disk, skipping.")
            continue

        print(
            f"[{split_name}] Computing sequence lengths for {len(manifest)} structures "
            f"(geometry-independent parse)..."
        )
        lengths = compute_structure_lengths(manifest, n_workers)
        usable_manifest = {sid: manifest[sid] for sid in lengths}

        print(
            f"[{split_name}] Running instrumented boltz predict over {len(usable_manifest)} structures "
            f"(random_weights={random_weights}, record_dtype={record_dtype})..."
        )
        recorder, structure_order = run_instrumented_prediction(
            usable_manifest,
            checkpoint_ckpt_path,
            Path(work_dir) / split_name,
            checkpoint_layers,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            layer_attr_path=layer_attr_path,
            msa=msa,
            use_msa_server=use_msa_server,
            cache=cache,
            max_retries=max_retries,
            random_weights=random_weights,
            random_weights_seed=random_weights_seed,
            storage_dtype=record_dtype,
        )
        print(
            f"[{split_name}] boltz predict finished; captured {len(structure_order)} structure(s), "
            f"{len(recorder.records)} checkpoint(s) each."
        )

        save_structure_order(work_dir, split_name, structure_order)

        with ProcessPoolExecutor(
            max_workers=write_workers, mp_context=_MP_CONTEXT
        ) as executor:
            written = write_split_checkpoints(
                recorder,
                recorder.records,
                structure_order,
                lengths,
                work_dir,
                split_name,
                executor,
                max_inflight_writes,
                warn_missing_single=True,
            )

        print(
            f"[{split_name}] Wrote {len(written)} checkpoint(s) using up to {write_workers} "
            f"process(es) (max {max_inflight_writes} in flight at once)."
        )

        recorder.reset()
        del recorder, lengths, usable_manifest
        _release_memory()
        print(f"[{split_name}] Done, memory released.")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: record representations to disk (no geometry)"
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to boltz2_conf.ckpt. Still required with --random-weights.",
    )
    parser.add_argument(
        "--exp-dir",
        required=True,
        help="Experiment dir populated by boltz_probing.benchmark.match_cohort, e.g. ./exp_1_homo_500",
    )
    parser.add_argument(
        "--work-dir", default=None, help="Defaults to {exp-dir}/results if not set"
    )
    parser.add_argument(
        "--layers", type=int, nargs="+", default=[7, 15, 23, 31, 39, 47, 55, 63]
    )
    parser.add_argument("--layer-attr-path", default=None)
    parser.add_argument("--recycling-steps", type=int, default=3)
    parser.add_argument("--sampling-steps", type=int, default=DEFAULT_SAMPLING_STEPS)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--record-dtype",
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Precision the recorder stores captured tensors at.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help="CPU workers for structure-length parsing.",
    )
    parser.add_argument(
        "--write-workers",
        type=int,
        default=None,
        help="CPU workers for parallel checkpoint compression/write. Defaults to "
        "--n-workers, then all CPU cores, if not set.",
    )
    parser.add_argument(
        "--max-inflight-writes",
        type=int,
        default=None,
        help="Max number of checkpoints allowed to be queued-or-writing at once. "
        "Defaults to --write-workers.",
    )
    parser.add_argument(
        "--msa",
        default=None,
        help="Omit (default: None) to request MSA generation. 'empty' for "
        "single-sequence mode, or '/path/{structure_id}.a3m' for precomputed.",
    )
    parser.add_argument("--use-msa-server", action="store_true")
    parser.add_argument("--cache", default=None)
    parser.add_argument(
        "--seed", type=int, default=42, help="Only used to pick the dry-run subset"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="Run with randomly re-initialized weights instead of trained weights. "
        "Output written under {work-dir}/random_weights/.",
    )
    parser.add_argument("--random-weights-seed", type=int, default=0)
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    work_dir = args.work_dir or str(exp_dir / "results")
    layers = args.layers
    recycling_steps = args.recycling_steps
    sampling_steps = args.sampling_steps

    if args.use_msa_server and args.msa is not None:
        print(
            f"[warning] --use-msa-server with --msa={args.msa!r} means --use-msa-server has NO EFFECT."
        )

    manifests = build_manifests_from_exp_dir(exp_dir)

    if args.dry_run:
        rng = random.Random(args.seed)
        for split_name, manifest in manifests.items():
            if len(manifest) > DRY_RUN_N_PER_SPLIT:
                keep_ids = rng.sample(list(manifest.keys()), DRY_RUN_N_PER_SPLIT)
                manifests[split_name] = {sid: manifest[sid] for sid in keep_ids}
        layers = sorted(set(min(l, max(args.layers)) for l in [7, 15, 23]))
        recycling_steps = 1
        sampling_steps = min(sampling_steps, DEFAULT_SAMPLING_STEPS)
        work_dir = str(Path(work_dir) / "dryrun")
        print(
            f"[dry-run] layers={layers}, recycling_steps={recycling_steps}, sampling_steps={sampling_steps}"
        )
        for split_name, manifest in manifests.items():
            print(f"[dry-run] {split_name} -> {list(manifest.keys())}")

    run_boltz_stage(
        args.checkpoint,
        manifests,
        work_dir,
        layers,
        recycling_steps=recycling_steps,
        sampling_steps=sampling_steps,
        n_workers=args.n_workers,
        write_workers=args.write_workers,
        max_inflight_writes=args.max_inflight_writes,
        msa=args.msa,
        use_msa_server=args.use_msa_server,
        cache=args.cache,
        layer_attr_path=args.layer_attr_path,
        max_retries=args.max_retries,
        resume=not args.no_resume,
        random_weights=args.random_weights,
        random_weights_seed=args.random_weights_seed,
        record_dtype=args.record_dtype,
    )
    effective_work_dir = (
        str(Path(work_dir) / "random_weights") if args.random_weights else work_dir
    )
    print(
        f"[done] Stage 1 complete. Representations saved under {effective_work_dir}/<split>/reps/. "
        f"Run boltz_probing.experiments.fit_probes --exp-dir {exp_dir} --work-dir {effective_work_dir} next."
    )


if __name__ == "__main__":
    main()
