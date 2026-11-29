#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from boltz_probing.experiments.calibrate_perturbations import (
    _detect_cpu_count,
    link_shared_dirs,
    load_manifests,
)

_SPAWN = mp.get_context("spawn")
DEFAULT_POINTS = ["msa", "embed", "p0_l31", "p0_end", "p1_l31"]
MSA_MODES = ("col_shuffle", "row_drop")


def build_cells(a) -> list[dict]:
    cells = []
    for point in a.points:
        mode = a.msa_mode if point == "msa" else a.tensor_mode
        for alpha in a.alphas:
            deterministic = alpha == 0 or mode in ("mean", "row_drop")
            for d in range(1 if deterministic else a.draws):
                name = f"pt-{point}_{mode}_a{alpha:g}_d{d}"
                if point != "msa" and a.noise_target != "pair":
                    name += f"_t{a.noise_target}"
                cells.append(
                    dict(name=name, point=point, mode=mode, alpha=float(alpha), draw=d)
                )
    return cells


def _gpu_worker(gpu, cells, cfg, n_procs):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch

    cpus = max(1, cfg["cpus"] // n_procs)
    torch.set_num_threads(cpus)

    from boltz_probing.core.combine import save_structure_order
    from boltz_probing.core.noise_points import (
        PointSpec,
        expected_keys,
        run_point_prediction,
    )
    from boltz_probing.core.structure_lengths import compute_structure_lengths
    from boltz_probing.experiments.capture_representations import (
        _MP_CONTEXT,
        checkpoint_path,
        write_split_checkpoints,
    )

    manifests = load_manifests(cfg)
    lengths_cache = {}
    out_dir = Path(cfg["out_dir"])
    max_inflight = cfg["max_inflight_writes"] or cpus
    tag = f"[gpu {gpu}]" if gpu is not None else "[run]"
    expected = expected_keys(cfg["layers"], cfg["recycling_steps"])

    with ProcessPoolExecutor(max_workers=cpus, mp_context=_MP_CONTEXT) as executor:
        for ci, cell in enumerate(cells, 1):
            work_dir = out_dir / cell["name"]
            t0 = time.time()
            for split, manifest in manifests.items():
                if not manifest:
                    continue
                marker = work_dir / split / "_complete.json"
                if not cfg["no_resume"] and marker.exists():
                    listed = [
                        tuple(k) for k in json.loads(marker.read_text()).get("keys", [])
                    ]
                    if set(listed) == expected and all(
                        checkpoint_path(work_dir, split, *key).exists()
                        for key in listed
                    ):
                        print(
                            f"{tag} {cell['name']}/{split}: already complete, skipping"
                        )
                        continue
                    print(
                        f"{tag} {cell['name']}/{split}: stale/incomplete marker -> rerunning"
                    )
                if split not in lengths_cache:
                    lengths_cache[split] = compute_structure_lengths(manifest, cpus)
                lengths = lengths_cache[split]
                usable = {sid: manifest[sid] for sid in lengths}
                spec = PointSpec(
                    point=cell["point"],
                    mode=cell["mode"],
                    alpha=cell["alpha"],
                    draw=cell["draw"],
                    target=cfg["noise_target"],
                    seed=cfg["noise_seed"],
                    split=split,
                )
                print(
                    f"{tag} cell {ci}/{len(cells)} {cell['name']} / {split}: {len(usable)} structure(s)"
                )
                recorder, order = run_point_prediction(
                    usable,
                    cfg["checkpoint"],
                    work_dir / split,
                    spec,
                    cfg["layers"],
                    recycling_steps=cfg["recycling_steps"],
                    sampling_steps=cfg["sampling_steps"],
                    layer_attr_path=cfg["layer_attr_path"],
                    msa=cfg["msa"],
                    clean_split_dir=str(Path(cfg["clean_work_dir"]) / split),
                    use_msa_server=cfg["use_msa_server"],
                    cache=cfg["cache"],
                    max_retries=cfg["max_retries"],
                    base_seed=cfg["base_seed"],
                    storage_dtype=cfg["record_dtype"],
                )
                n_pred = len(
                    list((work_dir / split).glob("boltz_results_*/predictions/*"))
                )
                print(
                    f"{tag} {cell['name']}/{split}: boltz returned {len(order)} structure(s), recorder holds "
                    f"{len(recorder.records)} checkpoint key(s), {n_pred} prediction folder(s) on disk"
                )
                have = set(recorder.records.keys())
                if not have or not order:
                    raise RuntimeError(
                        f"[{cell['name']}/{split}] nothing recorded (structures={len(order)}, "
                        f"keys={len(have)}); check MSA/cache flags and the Boltz log above."
                    )
                if have != expected:
                    raise RuntimeError(
                        f"[{cell['name']}/{split}] recorded (pass, layer) keys differ from the "
                        f"expected grid. missing={sorted(expected - have)} "
                        f"unexpected={sorted(have - expected)}. Boltz-2 may not run "
                        f"recycling_steps+1 passes, or --layers is wrong."
                    )
                marker.unlink(missing_ok=True)
                save_structure_order(str(work_dir), split, order)
                written = write_split_checkpoints(
                    recorder,
                    sorted(have),
                    order,
                    lengths,
                    work_dir,
                    split,
                    executor,
                    max_inflight,
                )
                missing = expected - set(written)
                if missing:
                    raise RuntimeError(
                        f"[{cell['name']}/{split}] checkpoint write incomplete "
                        f"(written={len(written)}/{len(expected)}, missing={sorted(missing)}); "
                        f"see '[write_checkpoint] FAILED' above. No marker written."
                    )
                marker.write_text(
                    json.dumps(
                        dict(
                            cell=cell,
                            split=split,
                            keys=[list(k) for k in written],
                            n_structures=len(order),
                            target=cfg["noise_target"],
                        )
                    )
                )
                recorder.reset()
                del recorder
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"{tag} {cell['name']} done in {time.time() - t0:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Perturb named trunk points and record the full checkpoint grid.\n"
            "\n"
            "The default sites span the MSA, the first Pairformer input, and\n"
            "intermediate or final layer outputs in the two trunk passes. Each\n"
            "condition writes checkpoints that can be used as a probe work directory.\n"
            "A split's completion marker is written after its expected files are\n"
            "verified.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument(
        "--clean-work-dir",
        default=None,
        help="default {exp-dir}/results (holdout/cvfolds/MSA source)",
    )
    ap.add_argument(
        "--out-dir", default=None, help="default {exp-dir}/results_noise_points"
    )
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--points", nargs="+", default=DEFAULT_POINTS)
    ap.add_argument(
        "--tensor-mode", default="gaussian", choices=["gaussian", "mean", "shuffle"]
    )
    ap.add_argument("--msa-mode", default="col_shuffle", choices=list(MSA_MODES))
    ap.add_argument(
        "--noise-target",
        default="pair",
        choices=["pair", "single", "both"],
        help="tensor points only; the msa point ignores it",
    )
    ap.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 1.0, 2.0],
        help="msa / mean / shuffle modes need alpha in [0, 1]",
    )
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument(
        "--layers", type=int, nargs="+", default=[7, 15, 23, 31, 39, 47, 55, 63]
    )
    ap.add_argument("--recycling-steps", type=int, default=1)
    ap.add_argument("--sampling-steps", type=int, default=None)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument(
        "--record-dtype", default="float16", choices=["float16", "bfloat16", "float32"]
    )
    ap.add_argument("--layer-attr-path", default=None)
    ap.add_argument(
        "--msa",
        default=None,
        help="same value as the clean run, or 'auto' to reuse its MSA files",
    )
    ap.add_argument("--use-msa-server", action="store_true")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--cpus", type=int, default=None)
    ap.add_argument("--gpus", type=int, nargs="*", default=None)
    ap.add_argument("--max-inflight-writes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42, help="dry-run subset seed")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="5 structures/split, first point only, out-dir/dryrun",
    )
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args(argv)

    a.cpus = a.cpus or _detect_cpu_count()
    exp = Path(a.exp_dir)
    a.clean_work_dir = a.clean_work_dir or str(exp / "results")
    a.out_dir = a.out_dir or str(exp / "results_noise_points")
    if a.sampling_steps is None:
        from boltz_probing.core.cli_bootstrap import DEFAULT_SAMPLING_STEPS

        a.sampling_steps = DEFAULT_SAMPLING_STEPS
    from boltz_probing.core.noise_points import parse_point

    for p in a.points:
        parse_point(p)
    if a.dry_run:
        a.points = a.points[:1]
        a.out_dir = str(Path(a.out_dir) / "dryrun")
    cells = build_cells(a)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    link_shared_dirs(out_dir, Path(a.clean_work_dir), [c["name"] for c in cells])
    cfg = vars(a).copy()
    gpus = a.gpus or [None]
    shards = [cells[i :: len(gpus)] for i in range(len(gpus))]
    print(
        f"[run_noise_points] points={a.points} -> {len(cells)} cell(s) over {len(gpus)} process(es); "
        f"cpus={a.cpus}; out={out_dir}; checkpoints per split = {len(a.layers) * (a.recycling_steps + 1)}"
    )
    if len(gpus) == 1:
        _gpu_worker(gpus[0], shards[0], cfg, 1)
        return
    procs = [
        _SPAWN.Process(target=_gpu_worker, args=(g, sh, cfg, len(gpus)))
        for g, sh in zip(gpus, shards)
        if sh
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode]
    if bad:
        raise SystemExit(f"{len(bad)} GPU worker(s) failed (exit codes {bad})")


if __name__ == "__main__":
    main()
