#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_SPAWN = mp.get_context("spawn")
DRY_RUN_N_PER_SPLIT = 5
LINKED_DIRS = ("holdout", "cvfolds")


def _detect_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def build_sites(a) -> list[tuple[int, int]]:
    if a.sites:
        return [tuple(int(x) for x in tok.split(":")) for tok in a.sites]
    return [(p, l) for p in range(a.recycling_steps + 1) for l in a.layers]


def build_cells(a, sites) -> list[dict]:
    cells = []
    for p, l in sites:
        for alpha in a.alphas:
            n_draws = 1 if (alpha == 0 or a.noise_mode == "mean") else a.draws
            for d in range(n_draws):
                name = f"{a.noise_mode}_p{p}_l{l}_a{alpha:g}_d{d}"
                if a.noise_target != "pair":
                    name += f"_t{a.noise_target}"
                cells.append(
                    dict(name=name, pass_idx=p, layer=l, alpha=float(alpha), draw=d)
                )
    return cells


def load_manifests(cfg: dict) -> dict:
    from boltz_probing.core.native_structures import build_manifests_from_exp_dir

    manifests = build_manifests_from_exp_dir(Path(cfg["exp_dir"]))
    if cfg["splits"]:
        manifests = {k: v for k, v in manifests.items() if k in set(cfg["splits"])}
    if cfg["dry_run"]:
        rng = random.Random(cfg["seed"])
        for k, m in manifests.items():
            if len(m) > DRY_RUN_N_PER_SPLIT:
                keep = rng.sample(list(m.keys()), DRY_RUN_N_PER_SPLIT)
                manifests[k] = {sid: m[sid] for sid in keep}
    return manifests


def link_shared_dirs(out_dir: Path, clean_work_dir: Path, cell_names) -> None:
    """Make every cell see the SAME holdout / cvfolds as the clean run (identical train/test structures)."""
    for name in cell_names:
        cell = out_dir / name
        cell.mkdir(parents=True, exist_ok=True)
        for d in LINKED_DIRS:
            src, dst = clean_work_dir / d, cell / d
            if src.exists() and not dst.exists() and not dst.is_symlink():
                os.symlink(src.resolve(), dst, target_is_directory=True)


def _gpu_worker(gpu, cells, cfg, n_procs):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import gc

    import torch

    cpus = max(1, cfg["cpus"] // n_procs)
    torch.set_num_threads(cpus)

    from boltz_probing.core.combine import save_structure_order
    from boltz_probing.core.noise_injection import (
        Calibration,
        NoiseSpec,
        run_noise_prediction,
        select_keep_keys,
    )
    from boltz_probing.core.structure_lengths import compute_structure_lengths
    from boltz_probing.experiments.capture_representations import (
        _MP_CONTEXT,
        checkpoint_path,
        write_split_checkpoints,
    )

    manifests = load_manifests(cfg)
    calibration = (
        Calibration(cfg["calibration"]) if Path(cfg["calibration"]).exists() else None
    )
    lengths_cache = {}
    out_dir = Path(cfg["out_dir"])
    max_inflight = cfg["max_inflight_writes"] or cpus
    tag = f"[gpu {gpu}]" if gpu is not None else "[run]"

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
                    if listed and all(
                        checkpoint_path(work_dir, split, *key).exists()
                        for key in listed
                    ):
                        print(
                            f"{tag} {cell['name']}/{split}: already complete, skipping"
                        )
                        continue
                    print(
                        f"{tag} {cell['name']}/{split}: stale marker (no/missing checkpoint files) -> rerunning"
                    )
                if split not in lengths_cache:
                    lengths_cache[split] = compute_structure_lengths(manifest, cpus)
                lengths = lengths_cache[split]
                usable = {sid: manifest[sid] for sid in lengths}
                spec = NoiseSpec(
                    pass_idx=cell["pass_idx"],
                    layer=cell["layer"],
                    mode=cfg["noise_mode"],
                    alpha=cell["alpha"],
                    draw=cell["draw"],
                    target=cfg["noise_target"],
                    scale=cfg["noise_scale"],
                    seed=cfg["noise_seed"],
                    split=split,
                )
                print(
                    f"{tag} cell {ci}/{len(cells)} {cell['name']} / {split}: {len(usable)} structure(s)"
                )
                recorder, order = run_noise_prediction(
                    usable,
                    cfg["checkpoint"],
                    work_dir / split,
                    spec,
                    calibration,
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
                n_pred = len(
                    list((work_dir / split).glob("boltz_results_*/predictions/*"))
                )
                print(
                    f"{tag} {cell['name']}/{split}: boltz returned {len(order)} structure(s), recorder holds "
                    f"{len(recorder.records)} checkpoint key(s), {n_pred} prediction folder(s) on disk"
                )
                if not recorder.records or not order:
                    raise RuntimeError(
                        f"[{cell['name']}/{split}] nothing was recorded (structures={len(order)}, "
                        f"record keys={len(recorder.records)}, prediction folders={n_pred}). Boltz probably skipped "
                        f"or failed every batch (look above for 'ran out of memory, skipping batch' or a "
                        f"traceback). No completion marker was written."
                    )
                marker.unlink(missing_ok=True)
                save_structure_order(str(work_dir), split, order)
                keep = select_keep_keys(
                    list(recorder.records.keys()), spec.pass_idx, spec.layer
                )
                for k in [k for k in recorder.records if k not in keep]:
                    recorder.records.pop(k)
                    recorder.records_single.pop(k, None)
                written = write_split_checkpoints(
                    recorder,
                    keep,
                    order,
                    lengths,
                    work_dir,
                    split,
                    executor,
                    max_inflight,
                )
                missing = set(keep) - set(written)
                if not written or missing:
                    raise RuntimeError(
                        f"[{cell['name']}/{split}] checkpoint write failed (written={written}, "
                        f"missing={sorted(missing)}); see '[write_checkpoint] FAILED' above. "
                        f"No completion marker was written."
                    )
                marker.write_text(
                    json.dumps(
                        dict(
                            cell=cell,
                            split=split,
                            keys=[list(k) for k in written],
                            n_structures=len(order),
                            mode=cfg["noise_mode"],
                            target=cfg["noise_target"],
                            scale=cfg["noise_scale"],
                        )
                    )
                )
                recorder.reset()
                del recorder
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"{tag} {cell['name']} done in {time.time() - t0:.0f}s")


def stage_run(a):
    if (
        a.noise_mode != "shuffle"
        and not Path(a.calibration).exists()
        and any(al != 0 for al in a.alphas)
    ):
        raise SystemExit(
            f"Calibration file {a.calibration} not found -- run `--stage calibrate` first "
            f"(or use --noise-mode shuffle, which needs none)."
        )
    if not a.checkpoint:
        raise SystemExit("--checkpoint is required for --stage run")
    sites = build_sites(a)
    if a.dry_run:
        sites = sites[:1]
        a.out_dir = str(Path(a.out_dir) / "dryrun")
    cells = build_cells(a, sites)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    link_shared_dirs(out_dir, Path(a.clean_work_dir), [c["name"] for c in cells])
    cfg = vars(a).copy()
    cfg["out_dir"] = str(out_dir)
    gpus = a.gpus or [None]
    shards = [cells[i :: len(gpus)] for i in range(len(gpus))]
    print(
        f"[run_noise_ablation] {len(sites)} site(s) -> {len(cells)} cell(s) over {len(gpus)} process(es); "
        f"cpus={a.cpus}; mode={a.noise_mode}, alphas={a.alphas}, draws={a.draws}, target={a.noise_target}; "
        f"out={out_dir}"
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


def _moments(X: np.ndarray, chunk: int = 1_000_000):
    n, c = X.shape
    s1 = np.zeros(c, np.float64)
    s2 = np.zeros(c, np.float64)
    for i in range(0, n, chunk):
        blk = X[i : i + chunk].astype(np.float64)
        s1 += blk.sum(0)
        s2 += (blk * blk).sum(0)
    return n, s1, s2


def _calib_file_task(args):
    path, max_structs = args
    out = {}
    with np.load(path, allow_pickle=False) as f:
        meta = (str(f["split"]), int(f["recycle"]), int(f["layer"]))
        for kind, xk, gk in (
            ("z", "X_pair", "groups_pair"),
            ("s", "X_residue_single", "groups_residue"),
        ):
            if xk not in f.files:
                continue
            g = f[gk]
            end = int(np.searchsorted(g, max_structs))
            X = f[xk][:end]
            out[kind] = _moments(X) if end else (0, 0, 0)
            del X
    return meta, out


def stage_calibrate(a):
    clean = Path(a.clean_work_dir)
    files = sorted(clean.glob("*/reps/recycle*_layer*.npz"))
    if a.calib_splits:
        files = [f for f in files if f.parent.parent.name in set(a.calib_splits)]
    if not files:
        raise SystemExit(f"No clean checkpoints under {clean}/*/reps/")
    workers = max(1, min(a.cpus, a.calib_workers, len(files)))
    print(
        f"[calibrate] {len(files)} file(s), {workers} worker(s) (max {a.calib_max_structures} structures/file)"
    )
    acc = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=_SPAWN) as ex:
        for (split, r, l), kinds in ex.map(
            _calib_file_task, [(str(f), a.calib_max_structures) for f in files]
        ):
            for kind, (n, s1, s2) in kinds.items():
                if not n:
                    continue
                cur = acc.setdefault((kind, r, l), [0, 0.0, 0.0])
                cur[0] += n
                cur[1] = cur[1] + s1
                cur[2] = cur[2] + s2
    arrays = {}
    for (kind, r, l), (n, s1, s2) in acc.items():
        mean = s1 / n
        std = np.sqrt(np.maximum(s2 / n - mean**2, 0.0))
        arrays[f"{kind}_mean__p{r}_l{l}"] = mean.astype(np.float32)
        arrays[f"{kind}_std__p{r}_l{l}"] = np.maximum(std, a.calib_min_std).astype(
            np.float32
        )
        arrays[f"{kind}_n__p{r}_l{l}"] = np.asarray(n)
    Path(a.calibration).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.calibration, **arrays)
    print(
        f"[calibrate] wrote {len(arrays) // 3} (kind, pass, layer) entries -> {a.calibration}"
    )


def _load_order(path: Path):
    with np.load(path, allow_pickle=True) as f:
        return [str(x) for x in f["structure_ids"]]


def _group_slices(groups: np.ndarray, n_groups: int):
    """groups is sorted ascending (rows are appended structure by structure) -> {group: (start, stop)}."""
    ids = np.arange(n_groups)
    lo = np.searchsorted(groups, ids, side="left")
    hi = np.searchsorted(groups, ids, side="right")
    return {int(g): (int(x), int(y)) for g, x, y in zip(ids, lo, hi) if y > x}


def _verify_task(args):
    """Compare structure by structure (matched through structure_order.npz), so a dry-run subset can be
    verified against the full clean files."""
    noisy_path, clean_path, noisy_order_path, clean_order_path = args
    p = Path(noisy_path)
    row = dict(
        cell=p.parent.parent.parent.name, split=p.parent.parent.name, file=p.name
    )
    for q in (clean_path, noisy_order_path, clean_order_path):
        if not Path(q).exists():
            return dict(row, status=f"missing_{Path(q).name}")
    ids_n, ids_c = (
        _load_order(Path(noisy_order_path)),
        _load_order(Path(clean_order_path)),
    )
    pos_c = {sid: i for i, sid in enumerate(ids_c)}
    n_common = 0
    with np.load(noisy_path) as fn, np.load(clean_path) as fc:
        row["n_structures_noisy"] = len(ids_n)
        for key, gkey in (
            ("X_pair", "groups_pair"),
            ("X_residue_single", "groups_residue"),
        ):
            if key not in fn.files or key not in fc.files:
                continue
            an, ac = fn[key], fc[key]
            sl_n = _group_slices(fn[gkey], len(ids_n))
            sl_c = _group_slices(fc[gkey], len(ids_c))
            num = den = mx = 0.0
            n_common = 0
            for gi, (a0, a1) in sl_n.items():
                ci = pos_c.get(ids_n[gi]) if gi < len(ids_n) else None
                if ci is None or ci not in sl_c:
                    continue
                b0, b1 = sl_c[ci]
                if (a1 - a0) != (b1 - b0):
                    return dict(row, status=f"shape_mismatch_{key}_{ids_n[gi]}")
                d = an[a0:a1].astype(np.float32) - ac[b0:b1].astype(np.float32)
                y = ac[b0:b1].astype(np.float64)
                num += float((d.astype(np.float64) ** 2).sum())
                den += float((y**2).sum())
                mx = max(mx, float(np.abs(d).max()))
                n_common += 1
            if n_common == 0:
                return dict(row, status=f"no_common_structures_{key}")
            row[f"{key}_max_abs"] = mx
            row[f"{key}_rel_l2"] = float(np.sqrt(num / max(den, 1e-24)))
        row["n_structures_compared"] = n_common
    return dict(row, status="ok")


def stage_verify(a):
    out_dir = Path(a.out_dir)
    if a.dry_run and out_dir.name != "dryrun":
        out_dir = out_dir / "dryrun"
    clean = Path(a.clean_work_dir)
    tasks = []
    for f in sorted(out_dir.glob("*/*/reps/recycle*_layer*.npz")):
        split, cell_dir = f.parent.parent.name, f.parent.parent.parent
        tasks.append(
            (
                str(f),
                str(clean / split / "reps" / f.name),
                str(cell_dir / split / "structure_order.npz"),
                str(clean / split / "structure_order.npz"),
            )
        )
    if not tasks:
        no_reps = sorted(
            d
            for d in out_dir.glob("*/*")
            if d.is_dir() and (d / "structure_order.npz").exists()
        )
        if no_reps:
            print(
                f"[verify] found {len(no_reps)} split folder(s) with structure_order.npz but NO reps/*.npz "
                f"(e.g. {no_reps[0]}): the run stage wrote no checkpoints there. Check the 'keys' field of its "
                f"_complete.json and the run log, then rerun the run stage with --no-resume."
            )
        raise SystemExit(
            f"No noise-ablation checkpoints under {out_dir} (did the run use --dry-run? "
            f"then pass --dry-run here too, or --out-dir {out_dir / 'dryrun'})"
        )
    workers = max(1, min(a.cpus, a.calib_workers, len(tasks)))
    print(f"[verify] {len(tasks)} file(s) under {out_dir}, {workers} worker(s)")
    with ProcessPoolExecutor(max_workers=workers, mp_context=_SPAWN) as ex:
        rows = list(ex.map(_verify_task, tasks))
    cols = sorted({k for r in rows for k in r})
    rep = out_dir / "verify_report.csv"
    with open(rep, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    zero = [r for r in rows if re.search(r"_a0_", r["cell"]) and r["status"] == "ok"]
    bad = [
        r
        for r in zero
        if any(
            r.get(f"{k}_rel_l2", 0.0) > a.verify_rtol
            for k in ("X_pair", "X_residue_single")
        )
    ]
    print(f"[verify] report -> {rep}")
    print(
        f"[verify] alpha=0 files: {len(zero)}, exceeding rel-L2 {a.verify_rtol:g}: {len(bad)}"
        + ("" if not bad else f" (first: {[(r['cell'], r['file']) for r in bad[:3]]})")
    )
    print(f"[verify] non-ok rows: {sum(r['status'] != 'ok' for r in rows)}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Calibrate, run, or verify noise at a chosen Pairformer layer.\n"
            "\n"
            "`calibrate` estimates channel means and standard deviations from clean\n"
            "checkpoints. `run` records the affected layer, the end of its pass,\n"
            "and the final checkpoint. `verify` compares with clean activations by\n"
            "structure ID, including when the run uses a dry-run subset.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--stage", required=True, choices=["calibrate", "run", "verify"])
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--checkpoint", default=None, help="boltz2_conf.ckpt (stage run)")
    ap.add_argument(
        "--clean-work-dir",
        default=None,
        help="clean Stage-1 work dir (default {exp-dir}/results)",
    )
    ap.add_argument("--out-dir", default=None, help="default {exp-dir}/results_noise")
    ap.add_argument(
        "--calibration", default=None, help="default {out-dir}/noise_calibration.npz"
    )
    ap.add_argument(
        "--splits", nargs="*", default=None, help="restrict to these split names"
    )
    ap.add_argument(
        "--layers", type=int, nargs="+", default=[7, 15, 23, 31, 39, 47, 55, 63]
    )
    ap.add_argument(
        "--recycling-steps",
        type=int,
        default=1,
        help="Boltz --recycling_steps; Boltz-2 runs recycling_steps+1 trunk passes (1 -> your '2 runs')",
    )
    ap.add_argument(
        "--sites",
        nargs="*",
        default=None,
        help="explicit PASS:LAYER sites, e.g. 0:31 1:63 "
        "(default: every pass x --layers)",
    )
    ap.add_argument(
        "--noise-mode", default="gaussian", choices=["gaussian", "shuffle", "mean"]
    )
    ap.add_argument(
        "--noise-target", default="pair", choices=["pair", "single", "both"]
    )
    ap.add_argument(
        "--noise-scale", default="per_channel", choices=["per_channel", "global"]
    )
    ap.add_argument(
        "--alphas", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    )
    ap.add_argument(
        "--draws", type=int, default=3, help="independent noise draws per alpha>0 cell"
    )
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument(
        "--sampling-steps",
        type=int,
        default=None,
        help="default: cli_bootstrap.DEFAULT_SAMPLING_STEPS "
        "(keep equal to the clean run!)",
    )
    ap.add_argument(
        "--base-seed",
        type=int,
        default=42,
        help="Boltz seed (same as the clean run's default)",
    )
    ap.add_argument(
        "--record-dtype", default="float16", choices=["float16", "bfloat16", "float32"]
    )
    ap.add_argument("--layer-attr-path", default=None)
    ap.add_argument("--msa", default=None)
    ap.add_argument("--use-msa-server", action="store_true")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument(
        "--cpus",
        type=int,
        default=None,
        help="total CPU budget (default: all available)",
    )
    ap.add_argument(
        "--gpus",
        type=int,
        nargs="*",
        default=None,
        help="GPU ids; one worker process per GPU",
    )
    ap.add_argument("--max-inflight-writes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42, help="dry-run subset seed")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="5 structures/split, first site only, out-dir/dryrun",
    )
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--calib-splits", nargs="*", default=None)
    ap.add_argument("--calib-max-structures", type=int, default=100)
    ap.add_argument(
        "--calib-workers",
        type=int,
        default=4,
        help="RAM cap: each worker holds one decompressed file "
        "(also caps the verify stage)",
    )
    ap.add_argument("--calib-min-std", type=float, default=1e-6)
    ap.add_argument("--verify-rtol", type=float, default=1e-3)
    a = ap.parse_args(argv)
    a.cpus = a.cpus or _detect_cpu_count()
    exp = Path(a.exp_dir)
    a.clean_work_dir = a.clean_work_dir or str(exp / "results")
    a.out_dir = a.out_dir or str(exp / "results_noise")
    a.calibration = a.calibration or str(Path(a.out_dir) / "noise_calibration.npz")
    if a.sampling_steps is None:
        try:
            from boltz_probing.core.cli_bootstrap import DEFAULT_SAMPLING_STEPS

            a.sampling_steps = DEFAULT_SAMPLING_STEPS
        except Exception:
            a.sampling_steps = 20
    return a


def main(argv=None):
    a = parse_args(argv)
    {"calibrate": stage_calibrate, "run": stage_run, "verify": stage_verify}[a.stage](a)


if __name__ == "__main__":
    main()
