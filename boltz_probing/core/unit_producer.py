from __future__ import annotations

import gc
import inspect
import json
import os
import resource
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def fixed_chunks(ids: list, n: int) -> list:
    return [ids[i : i + n] for i in range(0, len(ids), n)]


def chunk_ram_bytes(
    chunk, lengths, n_keys, pair_dim, rec_bytes, overhead=1.25
) -> float:
    held = sum(lengths[s] ** 2 for s in chunk) * pair_dim * rec_bytes * n_keys
    transient = max((lengths[s] ** 2 for s in chunk), default=0) * pair_dim * 4 * 2
    return held * overhead + transient


def n_keys_for(unit: dict, recycling_steps: int) -> int:
    if unit["cell"]["protocol"] == "B":
        return len(unit["layers"]) * (recycling_steps + 1)
    return 3


def misaligned_keys(recorder, keys, n_structures: int) -> dict:
    """{key: n_tensors} for every recorded key whose tensor count differs from the number of structures."""
    return {
        k: len(recorder.records[k])
        for k in keys
        if len(recorder.records[k]) != n_structures
    }


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _rss_gb() -> float:
    return (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    )  # Linux: KB -> GB


class Context:
    """Per-GPU-process cache: manifests, structure lengths, calibration."""

    def __init__(self, cfg: dict, cpus: int):
        import sys

        from boltz_probing.core.noise_injection import Calibration
        from boltz_probing.core.structure_lengths import compute_structure_lengths
        from boltz_probing.experiments.calibrate_perturbations import load_manifests

        self.cfg, self.cpus = cfg, cpus
        self.manifests = load_manifests(cfg)
        self._lengths = {}
        self._compute = compute_structure_lengths
        cal = Path(cfg["calibration"])
        self.calibration = Calibration(cal) if cal.exists() else None

    def lengths(self, split: str) -> dict:
        if split not in self._lengths:
            self._lengths[split] = self._compute(self.manifests[split], self.cpus)
        return self._lengths[split]

    def estimate_bytes(self, unit: dict):
        """-> (tmp_bytes, final_bytes) the unit will occupy at its peak (conservative: uncompressed float32)."""
        cfg = self.cfg
        L = self.lengths(unit["split"])
        rows = sum(L[s] * (L[s] - 1) for s in self.manifests[unit["split"]] if s in L)
        nk = n_keys_for(unit, cfg["recycling_steps"])
        elems = rows * cfg["pair_dim"] * nk
        return elems * 2, elems * 4 * cfg["compress_ratio"]


def make_context(cfg: dict, cpus: int) -> Context:
    return Context(cfg, cpus)


def _predict_chunk(unit, cfg, ctx, chunk, start):
    cell, split = unit["cell"], unit["split"]
    manifest = {sid: ctx.manifests[split][sid] for sid in chunk}
    chunk_dir = Path(unit["unit_dir"]) / "_boltz" / f"chunk{start:05d}"
    clean_split_dir = str(Path(cfg["clean_work_dir"]) / split)
    common = dict(
        recycling_steps=cfg["recycling_steps"],
        sampling_steps=cfg["sampling_steps"],
        layer_attr_path=cfg["layer_attr_path"],
        msa=cfg["msa"],
        use_msa_server=cfg["use_msa_server"],
        cache=cfg["cache"],
        max_retries=cfg["max_retries"],
        base_seed=cfg["base_seed"],
        storage_dtype=cfg["record_dtype"],
    )
    if cell["protocol"] == "B":
        from boltz_probing.core.noise_points import PointSpec, run_point_prediction

        spec = PointSpec(
            point=cell["point"],
            mode=cell["mode"],
            alpha=cell["alpha"],
            draw=cell["draw"],
            target=cfg["noise_target"],
            seed=cfg["noise_seed"],
            split=f"{split}@{start}",
        )
        rec, order = run_point_prediction(
            manifest,
            cfg["checkpoint"],
            chunk_dir,
            spec,
            unit["layers"],
            clean_split_dir=clean_split_dir,
            **common,
        )
        return rec, order, sorted(rec.records.keys())
    from boltz_probing.core.noise_injection import (
        NoiseSpec,
        run_noise_prediction,
        select_keep_keys,
    )

    spec = NoiseSpec(
        pass_idx=cell["pass_idx"],
        layer=cell["layer"],
        mode=cell["mode"],
        alpha=cell["alpha"],
        draw=cell["draw"],
        target=cfg["noise_target"],
        scale=cfg["noise_scale"],
        seed=cfg["noise_seed"],
        split=f"{split}@{start}",
    )
    extra = {}
    if "clean_split_dir" in inspect.signature(run_noise_prediction).parameters:
        extra["clean_split_dir"] = clean_split_dir
    rec, order = run_noise_prediction(
        manifest, cfg["checkpoint"], chunk_dir, spec, ctx.calibration, **common, **extra
    )
    keep = select_keep_keys(list(rec.records.keys()), spec.pass_idx, spec.layer)
    for k in [k for k in rec.records if k not in keep]:
        rec.records.pop(k)
        rec.records_single.pop(k, None)
    return rec, order, keep


def produce_unit(unit: dict, cfg: dict, ctx: Context) -> dict:
    try:
        return _produce_unit(unit, cfg, ctx)
    except BaseException:
        shutil.rmtree(
            Path(unit["unit_dir"]), ignore_errors=True
        )  # never leak quota on failure
        raise


def _produce_unit(unit: dict, cfg: dict, ctx: Context) -> dict:
    import torch

    from boltz_probing.core.combine import save_structure_order
    from boltz_probing.core.probing import (
        flatten_pair_features,
        pair_valid_mask,
        pooled_token_representation,
    )
    from boltz_probing.core.stream_writer import (
        StreamingCheckpointWriter,
        finalize_checkpoint,
    )

    split = unit["split"]
    unit_dir = Path(unit["unit_dir"])
    lengths = ctx.lengths(split)
    ids = [s for s in ctx.manifests[split] if s in lengths]
    chunks = fixed_chunks(ids, cfg["chunk_structures"])
    nk = n_keys_for(unit, cfg["recycling_steps"])
    rec_bytes = 2 if cfg["record_dtype"] in ("float16", "bfloat16") else 4
    worst = max(
        chunk_ram_bytes(c, lengths, nk, cfg["pair_dim"], rec_bytes) for c in chunks
    )
    if not cfg["skip_resource_check"] and worst > cfg["gpu_ram_gb"] * 2**30:
        raise RuntimeError(
            f"worst chunk needs ~{worst / 2**30:.1f} GiB > --gpu-ram-gb {cfg['gpu_ram_gb']:g}; "
            f"lower --chunk-structures"
        )
    tmp_dtype = np.float16 if cfg["record_dtype"] == "float16" else np.float32
    tmp_root = unit_dir / "_tmp"
    shutil.rmtree(tmp_root, ignore_errors=True)
    reps_dir = unit_dir / split / "reps"
    reps_dir.mkdir(parents=True, exist_ok=True)
    total_rows = sum(lengths[s] * (lengths[s] - 1) for s in ids)
    mask_cache = {}

    def mask_for(L):
        if L not in mask_cache:
            mask_cache[L] = pair_valid_mask(L)
        return mask_cache[L]

    writers, full_order, start, expected = {}, [], 0, None
    t0 = time.perf_counter()
    t_predict = t_write = 0.0
    chunk_stats = []
    cuda = torch.cuda.is_available()
    for chunk in chunks:
        print(
            f"[unit {unit['id']}] chunk {start}-{start + len(chunk) - 1} of {len(ids)}",
            flush=True,
        )
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        tp = time.perf_counter()
        recorder, order, keep = _predict_chunk(unit, cfg, ctx, chunk, start)
        dt = time.perf_counter() - tp
        t_predict += dt
        chunk_stats.append(
            dict(
                ids=list(chunk),
                n=len(chunk),
                lengths=[lengths[s] for s in chunk],
                predict_s=dt,
                vram_alloc_gb=torch.cuda.max_memory_allocated() / 2**30
                if cuda
                else 0.0,
                vram_reserved_gb=torch.cuda.max_memory_reserved() / 2**30
                if cuda
                else 0.0,
            )
        )
        if not keep or not order:
            raise RuntimeError(
                f"chunk at {start}: nothing recorded (structures={len(order)}, keys={len(keep)}); "
                f"check MSA/cache flags and the Boltz log"
            )
        if set(order) != set(chunk):
            missing = sorted(set(chunk) - set(order))
            raise RuntimeError(
                f"chunk at {start}: Boltz returned {len(order)} of {len(chunk)} structures; missing "
                f"{missing[:10]}. Boltz swallows per-input processing errors ('Failed to process <yaml>. Skipping. "
                f"Error: ...'), e.g. 'Disk quota exceeded', a bad MSA path or YAML. Look for those lines above."
            )
        bad = misaligned_keys(recorder, keep, len(order))
        if bad:
            raise RuntimeError(
                f"chunk at {start}: {len(bad)} recorded key(s) hold a different number of tensors than the "
                f"{len(order)} structures (e.g. {dict(list(bad.items())[:3])}). Boltz most likely skipped a batch "
                f"('ran out of memory, skipping batch'); the recorded tensors can no longer be matched to "
                f"structures. Use a GPU with more memory or drop the longest structures; a smaller "
                f"--chunk-structures does not help."
            )
        if expected is None:
            expected = set(keep)
            if unit["cell"]["protocol"] == "B":
                want = {
                    (p, l)
                    for p in range(cfg["recycling_steps"] + 1)
                    for l in unit["layers"]
                }
                if expected != want:
                    raise RuntimeError(
                        f"recorded keys {sorted(expected)} != expected {sorted(want)}; Boltz-2 may not "
                        f"run recycling_steps+1 passes"
                    )
        elif set(keep) != expected:
            raise RuntimeError(
                f"chunk at {start}: recorded keys changed between chunks"
            )
        tw = time.perf_counter()
        for key in keep:
            tensors = recorder.records.pop(key)
            singles = recorder.records_single.pop(key, [])
            for i, sid in enumerate(order):
                L = lengths[sid]
                z_full = tensors[i]
                z = (z_full[0, :L, :L] if z_full.dim() == 4 else z_full[:L, :L]).float()
                if key not in writers:
                    writers[key] = StreamingCheckpointWriter(
                        reps_dir / f"recycle{key[0]}_layer{key[1]}.npz",
                        tmp_root / f"r{key[0]}_l{key[1]}.npy",
                        split,
                        key[0],
                        key[1],
                        total_rows,
                        z.shape[-1],
                        tmp_dtype=tmp_dtype,
                        compress=not cfg["no_compress"],
                    )
                s_np = None
                if i < len(singles):
                    s_t = singles[i]
                    s_np = (s_t[0, :L] if s_t.dim() == 3 else s_t[:L]).float().numpy()
                writers[key].add(
                    start + i,
                    flatten_pair_features(z, mask_for(L)),
                    pooled_token_representation(z, mode="row_mean"),
                    s_np,
                )
                del z
            del tensors, singles
        t_write += time.perf_counter() - tw
        full_order += list(order)
        start += len(order)
        recorder.reset()
        del recorder
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

    save_structure_order(str(unit_dir), split, full_order)
    states = [w.export_state() for _, w in sorted(writers.items())]
    ta = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, cfg["assembly_workers"])) as ex:
        done = list(ex.map(finalize_checkpoint, states))
    t_asm = time.perf_counter() - ta
    missing = [p for p in done if not Path(p).exists()]
    if missing or len(done) != len(expected):
        raise RuntimeError(
            f"assembled {len(done)}/{len(expected)} files, missing on disk: {missing}"
        )
    bytes_final = sum(Path(p).stat().st_size for p in done)
    bytes_boltz = dir_bytes(unit_dir / "_boltz")
    shutil.rmtree(tmp_root, ignore_errors=True)
    if not cfg["keep_predictions"]:
        shutil.rmtree(unit_dir / "_boltz", ignore_errors=True)
    timing = dict(
        predict_s=t_predict,
        write_s=t_write,
        assemble_s=t_asm,
        total_s=time.perf_counter() - t0,
        n_chunks=len(chunks),
        chunks=chunk_stats,
        n_keys=len(expected),
        rows=total_rows,
        pair_dim=int(states[0]["pair_dim"]) if states else cfg["pair_dim"],
        bytes_final=bytes_final,
        bytes_boltz=bytes_boltz,
        assembly_workers=cfg["assembly_workers"],
        compressed=not cfg["no_compress"],
        chunk_structures=cfg["chunk_structures"],
        rss_peak_gb=_rss_gb(),
    )
    info = dict(
        keys=[list(k) for k in sorted(expected)],
        n_structures=len(full_order),
        seconds=timing["total_s"],
        chunk_structures=cfg["chunk_structures"],
        timing=timing,
    )
    (unit_dir / "_produced.json").write_text(json.dumps(info))
    return info
