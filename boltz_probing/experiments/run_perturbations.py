#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
_SPAWN = mp.get_context("spawn")
LINKED_DIRS = ("holdout", "cvfolds")
CV_CSV = "probe_cv_by_structure.csv"
MACRO_CSV = "probe_results_macro_by_structure.csv"
DEFAULT_OPTIONS = dict(
    skip=[], spearman=True, standardize=False, fast_ols=True, timing=True
)


def _detect_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _total_ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 64.0


def probe_options_from_args(a) -> dict:
    return dict(
        skip=sorted(set(a.skip_analyses or [])),
        spearman=not a.no_spearman,
        standardize=bool(a.standardize_logit),
        fast_ols=not a.no_fast_ols,
        timing=not a.no_probe_timing,
    )


def probe_env(opts: dict) -> dict:
    env = {
        "PROBE_SPEARMAN": "1" if opts["spearman"] else "0",
        "PROBE_STANDARDIZE_LOGIT": "1" if opts["standardize"] else "0",
        "PROBE_FAST_OLS": "1" if opts["fast_ols"] else "0",
        "PROBE_TIMING": "1" if opts["timing"] else "0",
    }
    if opts["skip"]:
        env["PROBE_SKIP_ANALYSES"] = ",".join(opts["skip"])
    return env


def options_compatible(stored: dict | None, cur: dict) -> bool:
    """Can results computed with `stored` options be reused by a run with `cur` options?"""
    s = {**DEFAULT_OPTIONS, **(stored or {})}
    return (
        s["standardize"] == cur["standardize"]
        and s["fast_ols"] == cur["fast_ols"]
        and set(s["skip"]) <= set(cur["skip"])
        and (s["spearman"] or not cur["spearman"])
    )


# Disk credit (shared between the scheduler and the GPU worker processes)


class DiskCredit:
    def __init__(self, budget_bytes: float):
        self.budget = float(budget_bytes)
        self._cond = _SPAWN.Condition(_SPAWN.Lock())
        self._used = _SPAWN.RawValue("d", 0.0)

    def acquire(self, n: float, poll: float = 5.0) -> None:
        with self._cond:
            while self._used.value + n > self.budget and self._used.value > 0:
                self._cond.wait(poll)
            self._used.value += n

    def force(self, n: float) -> None:
        with self._cond:
            self._used.value += n

    def release(self, n: float) -> None:
        with self._cond:
            self._used.value = max(0.0, self._used.value - n)
            self._cond.notify_all()

    @property
    def used(self) -> float:
        return self._used.value


def make_layer_groups(layers, per_group):
    layers = list(layers)
    if not per_group or per_group >= len(layers):
        return [layers]
    return [layers[i : i + per_group] for i in range(0, len(layers), per_group)]


def build_all_cells(a) -> list:
    from boltz_probing.experiments.calibrate_perturbations import build_cells as cells_a
    from boltz_probing.experiments.calibrate_perturbations import build_sites
    from boltz_probing.experiments.capture_perturbations import build_cells as cells_b

    exp = Path(a.exp_dir)
    suffix = "dryrun" if a.dry_run else ""
    cells = []
    if "sites" in a.protocols:
        ns = argparse.Namespace(
            sites=a.sites,
            recycling_steps=a.recycling_steps,
            layers=a.layers,
            alphas=a.alphas,
            draws=a.draws,
            noise_mode=a.noise_mode,
            noise_target=a.noise_target,
        )
        sites = build_sites(ns)[:1] if a.dry_run else build_sites(ns)
        root = (
            str(exp / "results_noise" / suffix)
            if suffix
            else str(exp / "results_noise")
        )
        cells += [
            dict(c, protocol="A", mode=a.noise_mode, root=root)
            for c in cells_a(ns, sites)
        ]
    if "points" in a.protocols:
        pts = a.points[:1] if a.dry_run else a.points
        ns = argparse.Namespace(
            points=pts,
            msa_mode=a.msa_mode,
            tensor_mode=a.tensor_mode,
            alphas=a.alphas,
            draws=a.draws,
            noise_target=a.noise_target,
        )
        root = (
            str(exp / "results_noise_points" / suffix)
            if suffix
            else str(exp / "results_noise_points")
        )
        cells += [dict(c, protocol="B", root=root) for c in cells_b(ns)]
    return cells


def plan_units(cells, splits, layer_groups) -> list:
    units = []
    for c in cells:
        groups = layer_groups if c["protocol"] == "B" else [None]
        for sp in splits:
            for gi, g in enumerate(groups):
                units.append(
                    dict(
                        id=f"{c['name']}/{sp}/g{gi}",
                        cell=c,
                        split=sp,
                        group=gi,
                        layers=g,
                        cell_dir=str(Path(c["root"]) / c["name"]),
                        unit_dir=str(
                            Path(c["root"]) / c["name"] / "_units" / f"{sp}__g{gi}"
                        ),
                    )
                )
    return units


def expected_unit_keys(unit: dict, recycling_steps: int, last_layer: int) -> list:
    """(recycle, layer) files a unit produces (must match unit_producer / the two ablation protocols)."""
    c = unit["cell"]
    if c["protocol"] == "B":
        return sorted(
            {(p, l) for p in range(recycling_steps + 1) for l in unit["layers"]}
        )
    return sorted(
        {
            (c["pass_idx"], c["layer"]),
            (c["pass_idx"], last_layer),
            (recycling_steps, last_layer),
        }
    )


def link_shared(target_dir: Path, clean_work_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for d in LINKED_DIRS:
        src, dst = clean_work_dir / d, target_dir / d
        if src.exists() and not dst.exists() and not dst.is_symlink():
            os.symlink(src.resolve(), dst, target_is_directory=True)


def merge_csvs(files, out: Path) -> int:
    files = [Path(f) for f in files if Path(f).exists() and Path(f).stat().st_size > 0]
    if not files:
        return 0
    fields = []
    for f in files:
        with open(f, newline="") as fh:
            for c in next(csv.reader(fh), []):
                if c not in fields:
                    fields.append(c)
    n = 0
    with open(out, "w", newline="") as oh:
        w = csv.DictWriter(oh, fieldnames=fields, restval="")
        w.writeheader()
        for f in files:
            with open(f, newline="") as fh:
                for row in csv.DictReader(fh):
                    w.writerow(row)
                    n += 1
    return n


def backup_path(p: Path) -> Path:
    q = p.with_name(p.name + ".prev")
    if q.exists():
        q = p.with_name(f"{p.name}.prev-{int(time.time())}")
    return q


# Resuming: earlier probes and earlier checkpoints


def flag_values(args, flag):
    out, take = [], False
    for t in args:
        if t == flag:
            take = True
            continue
        if take and t.startswith("--"):
            break
        if take:
            out.append(t)
    return out


def required_csvs(probe_args) -> list:
    strategies = flag_values(probe_args, "--split-strategies") or ["traintest"]
    need = []
    if "cv" in strategies:
        need.append(CV_CSV)
    if any(s in strategies for s in ("traintest", "cross")):
        need.append(MACRO_CSV)
    return need or [MACRO_CSV]


def stored_probe_state(cell_dir: Path):
    """(forwarded probe arguments, options dict or None) recorded by an earlier run, or (None, None) if unknown."""
    pj = cell_dir / "_pipeline_done.json"
    if pj.exists():
        try:
            d = json.loads(pj.read_text())
            if "probe_args" in d:
                return list(d["probe_args"]), d.get("probe_options")
        except Exception:
            return None, None
    pj = cell_dir / "_probe_done.json"
    if pj.exists():
        try:
            cmd = json.loads(pj.read_text()).get("cmd")
            if cmd and "--cpus" in cmd:
                return list(cmd[cmd.index("--cpus") + 2 :]), None
        except Exception:
            return None, None
    return None, None


def stored_probe_args(cell_dir: Path):
    return stored_probe_state(cell_dir)[0]


def complete_files(csv_path: Path) -> set:
    """{(split, recycle, layer)} whose rows contain every (analysis, target, seqsep_bin) seen for that split."""
    import pandas as pd

    cols = ["split", "recycle", "layer", "analysis", "target", "seqsep_bin"]
    combos = {}
    for ch in pd.read_csv(
        csv_path,
        usecols=lambda c: c in cols,
        dtype=str,
        keep_default_na=False,
        chunksize=1_000_000,
    ):
        if not set(cols) <= set(ch.columns):
            return set()
        ch = ch.drop_duplicates()
        for sp, r, l, an, tg, sb in ch[cols].itertuples(index=False):
            combos.setdefault(sp, {}).setdefault(
                (int(float(r)), int(float(l))), set()
            ).add((an, tg, sb))
    done = set()
    for sp, files in combos.items():
        union = set().union(*files.values()) if files else set()
        done |= {(sp, r, l) for (r, l), cs in files.items() if cs >= union}
    return done


def adopt_cell(task: dict) -> dict:
    """Runs in a worker process. Returns a manifest dict (possibly with no adopted units)."""
    import pandas as pd

    cell_dir = Path(task["cell_dir"])
    man_path = cell_dir / "_adopted" / "_manifest.json"
    if man_path.exists():
        return json.loads(man_path.read_text())
    res = dict(cell=task["cell"], units=[], note="")
    stored, stored_opts = stored_probe_state(cell_dir)
    if stored is not None and stored != task["probe_args"]:
        res["note"] = "probe arguments differ from the earlier run -> nothing adopted"
        return res
    if not options_compatible(stored_opts, task["options"]):
        res["note"] = (
            "probe options (numerics / skipped analyses / spearman) are incompatible with the earlier run"
        )
        return res
    complete = None
    for name in task["required"]:
        p = cell_dir / name
        if not p.exists():
            res["note"] = f"{name} missing"
            return res
        ck = complete_files(p)
        complete = ck if complete is None else complete & ck
    adopted = [
        u
        for u in task["units"]
        if all((u["split"], r, l) in complete for r, l in u["keys"])
    ]
    if not adopted:
        res["note"] = "no unit fully covered"
        return res
    keyset = {f"{u['split']}|{r}|{l}" for u in adopted for r, l in u["keys"]}
    tmp = cell_dir / "_adopted.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in sorted(cell_dir.glob("probe_*.csv")):
        first = True
        for ch in pd.read_csv(f, dtype=str, keep_default_na=False, chunksize=500_000):
            if not {"split", "recycle", "layer"} <= set(ch.columns):
                break
            key = (
                ch["split"]
                + "|"
                + ch["recycle"].map(lambda x: str(int(float(x))))
                + "|"
                + ch["layer"].map(lambda x: str(int(float(x))))
            )
            ch = ch[key.isin(keyset)]
            if len(ch) or first:
                ch.to_csv(
                    tmp / f.name, mode="w" if first else "a", header=first, index=False
                )
                first = False
    res["units"] = [
        dict(id=u["id"], split=u["split"], keys=[list(k) for k in u["keys"]])
        for u in adopted
    ]
    res["verified_args"] = stored is not None
    res["note"] = f"adopted {len(adopted)}/{len(task['units'])} unit(s)"
    (tmp / "_manifest.json").write_text(json.dumps(res))
    os.replace(tmp, cell_dir / "_adopted")
    if task["delete_reps"]:
        for u in adopted:
            for r, l in u["keys"]:
                (cell_dir / u["split"] / "reps" / f"recycle{r}_layer{l}.npz").unlink(
                    missing_ok=True
                )
    return res


def _npz_ok(p: Path) -> bool:
    """Cheap integrity check: valid zip central directory and an X_pair array."""
    try:
        with zipfile.ZipFile(p) as zf:
            return "X_pair.npy" in zf.namelist()
    except Exception:
        return False


def existing_reps(unit: dict, keys) -> list | None:
    """Paths of the unit's npz files if the cell already holds ALL of them (complete + valid), else None."""
    cell_dir, sp = Path(unit["cell_dir"]), unit["split"]
    cj, so = cell_dir / sp / "_complete.json", cell_dir / sp / "structure_order.npz"
    if not cj.exists() or not so.exists():
        return None
    try:
        have = {tuple(k) for k in json.loads(cj.read_text()).get("keys", [])}
    except Exception:
        return None
    if have and not set(map(tuple, keys)) <= have:
        return None
    paths = []
    for r, l in keys:
        p = cell_dir / sp / "reps" / f"recycle{r}_layer{l}.npz"
        if not p.is_file() or p.is_symlink() or not _npz_ok(p):
            return None
        paths.append(p)
    return paths


def stage_existing(unit: dict, paths: list) -> dict:
    """Make <unit_dir> look like a freshly produced unit by symlinking the existing npz files."""
    cell_dir, sp = Path(unit["cell_dir"]), unit["split"]
    ud = Path(unit["unit_dir"])
    shutil.rmtree(ud, ignore_errors=True)
    reps = ud / sp / "reps"
    reps.mkdir(parents=True)
    for p in paths:
        os.symlink(p.resolve(), reps / p.name)
    shutil.copy(cell_dir / sp / "structure_order.npz", ud / sp / "structure_order.npz")
    keys = []
    for p in paths:
        r, l = [int(x) for x in p.stem.replace("recycle", "").split("_layer")]
        keys.append([r, l])
    info = dict(
        keys=sorted(keys), reused=True, targets=[str(p.resolve()) for p in paths]
    )
    (ud / "_produced.json").write_text(json.dumps(info))
    return info


def finalize_cell(cell: dict, units: list, cfg: dict) -> None:
    cell_dir = Path(cell["root"]) / cell["name"]
    adopted_dir = cell_dir / "_adopted"
    names = sorted(
        {f.name for u in units for f in Path(u["unit_dir"]).glob("probe_*.csv")}
        | {f.name for f in adopted_dir.glob("probe_*.csv")}
    )
    ordered = sorted(units, key=lambda u: (u["split"], u["group"]))
    for name in names:
        target = cell_dir / name
        if target.exists():
            os.replace(target, backup_path(target))
        merge_csvs(
            [adopted_dir / name] + [Path(u["unit_dir"]) / name for u in ordered], target
        )
    keys_by_split = {}
    if (adopted_dir / "_manifest.json").exists():
        for au in json.loads((adopted_dir / "_manifest.json").read_text())["units"]:
            keys_by_split.setdefault(au["split"], []).extend(au["keys"])
    for u in units:
        pj = Path(u["unit_dir"]) / "_unit_done.json"
        if pj.exists():
            keys_by_split.setdefault(u["split"], []).extend(
                json.loads(pj.read_text()).get("keys", [])
            )
    for sp, keys in keys_by_split.items():
        keys = sorted({tuple(k) for k in keys})
        (cell_dir / sp / "reps").mkdir(parents=True, exist_ok=True)
        (cell_dir / sp / "_complete.json").write_text(
            json.dumps(
                dict(
                    cell=cell["name"],
                    split=sp,
                    keys=[list(k) for k in keys],
                    streamed=True,
                )
            )
        )
        so = next(
            (
                Path(u["unit_dir"]) / sp / "structure_order.npz"
                for u in units
                if u["split"] == sp
                and (Path(u["unit_dir"]) / sp / "structure_order.npz").exists()
            ),
            None,
        )
        if so is not None and not (cell_dir / sp / "structure_order.npz").exists():
            shutil.copy(so, cell_dir / sp / "structure_order.npz")
    link_shared(cell_dir, Path(cfg["clean_work_dir"]))
    (cell_dir / "_pipeline_done.json").write_text(
        json.dumps(
            dict(
                csvs=names,
                units=len(units),
                time=time.time(),
                probe_args=cfg["probe_args"],
                probe_options=cfg["probe_options"],
            )
        )
    )
    if not cfg["keep_units"]:
        shutil.rmtree(cell_dir / "_units", ignore_errors=True)
        shutil.rmtree(adopted_dir, ignore_errors=True)


# GPU worker process


def gpu_proc(gpu, task_q, ready_q, credit, cfg):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import importlib

    mod = importlib.import_module(cfg["producer_module"])
    try:
        import torch

        torch.set_num_threads(cfg["gpu_threads"])
    except Exception:
        pass
    ctx = mod.make_context(cfg, cfg["gpu_threads"])
    tag = f"[gpu {gpu}]" if gpu is not None else "[gpu]"
    while True:
        unit = task_q.get()
        if unit is None:
            break
        acquired = 0.0
        try:
            tmp_b, final_b = ctx.estimate_bytes(unit)
            acquired = tmp_b + final_b
            print(
                f"{tag} waiting for disk credit for {unit['id']} (~{acquired / 2**30:.0f} GiB, "
                f"in use {credit.used / 2**30:.0f}/{credit.budget / 2**30:.0f})",
                flush=True,
            )
            credit.acquire(acquired)
            t0 = time.time()
            info = mod.produce_unit(unit, cfg, ctx)
            credit.release(tmp_b)
            acquired = final_b
            ready_q.put(dict(kind="ready", unit=unit, final_bytes=final_b, info=info))
            print(f"{tag} produced {unit['id']} in {time.time() - t0:.0f}s", flush=True)
        except BaseException:  # noqa: BLE001 - report everything to the scheduler
            if acquired:
                credit.release(acquired)
            shutil.rmtree(Path(unit["unit_dir"]) / "_tmp", ignore_errors=True)
            ready_q.put(dict(kind="error", unit=unit, error=traceback.format_exc()))


def probe_unit(unit: dict, cfg: dict, cpus: int, info: dict) -> tuple:
    unit_dir = Path(unit["unit_dir"])
    link_shared(unit_dir, Path(cfg["clean_work_dir"]))
    cmd = [
        sys.executable,
        str(cfg["probe_script"]),
        "--exp-dir",
        str(cfg["exp_dir"]),
        "--work-dir",
        str(unit_dir),
        "--cpus",
        str(cpus),
        *cfg["probe_args"],
    ]
    env = {**os.environ, **cfg["probe_env"]}
    t0 = time.time()
    with open(unit_dir / "probe.log", "w") as log:
        rc = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env
        ).returncode
    reps = unit_dir / unit["split"] / "reps"
    for f in reps.glob("*.npz"):
        f.unlink()
    if not cfg["keep_models"]:
        shutil.rmtree(unit_dir / "models", ignore_errors=True)
    if rc != 0:
        return False, f"run_probe_stage exit {rc}, see {unit_dir / 'probe.log'}"
    if info.get("reused") and cfg["delete_existing_reps"]:
        for t in info.get("targets", []):
            Path(t).unlink(missing_ok=True)
    (unit_dir / "_unit_done.json").write_text(
        json.dumps(
            dict(
                keys=info.get("keys", []),
                seconds=time.time() - t0,
                reused=bool(info.get("reused")),
            )
        )
    )
    return True, f"{time.time() - t0:.0f}s" + (
        " from existing checkpoints" if info.get("reused") else ""
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Produce and probe perturbation checkpoints in bounded batches.\n"
            "\n"
            "A batch contains one cell, split, and layer group. GPU workers stream\n"
            "checkpoints under a disk budget while CPU workers fit probes. Temporary\n"
            "checkpoints are released after probing.\n"
            "\n"
            "Resume from finished batches, reuse compatible previous probe results,\n"
            "or link complete checkpoints that already exist. The scheduler supports\n"
            "within-split strategies because each batch contains one split. The merged\n"
            "probe results feed `probe_perturbations --stage analyze`.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument(
        "--clean-work-dir",
        default=None,
        help="default {exp}/results (holdout/cvfolds/MSA source)",
    )
    ap.add_argument(
        "--protocols",
        nargs="+",
        default=["sites", "points"],
        choices=["sites", "points"],
        help="sites = protocol A (run_noise_ablation), points = protocol B (run_noise_points)",
    )
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument(
        "--layers", type=int, nargs="+", default=[7, 15, 23, 31, 39, 47, 55, 63]
    )
    ap.add_argument(
        "--last-layer",
        type=int,
        default=63,
        help="index of the last Pairformer layer (protocol A keys)",
    )
    ap.add_argument(
        "--layers-per-group",
        type=int,
        default=None,
        help="protocol B: layers per unit (all passes)",
    )
    ap.add_argument("--recycling-steps", type=int, default=1)
    ap.add_argument(
        "--sites",
        nargs="*",
        default=None,
        help="protocol A: PASS:LAYER sites (default: all)",
    )
    ap.add_argument(
        "--points", nargs="+", default=["msa", "embed", "p0_l31", "p0_end", "p1_l31"]
    )
    ap.add_argument(
        "--noise-mode",
        default="gaussian",
        choices=["gaussian", "mean", "shuffle"],
        help="protocol A",
    )
    ap.add_argument(
        "--tensor-mode",
        default="gaussian",
        choices=["gaussian", "mean", "shuffle"],
        help="protocol B",
    )
    ap.add_argument(
        "--msa-mode",
        default="col_shuffle",
        choices=["col_shuffle", "row_drop"],
        help="protocol B",
    )
    ap.add_argument(
        "--noise-target", default="pair", choices=["pair", "single", "both"]
    )
    ap.add_argument(
        "--noise-scale",
        default="per_channel",
        choices=["per_channel", "global"],
        help="protocol A",
    )
    ap.add_argument(
        "--calibration",
        default=None,
        help="protocol A; default {exp}/results_noise/noise_calibration.npz",
    )
    ap.add_argument(
        "--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0]
    )
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--sampling-steps", type=int, default=None)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument(
        "--record-dtype", default="float16", choices=["float16", "bfloat16", "float32"]
    )
    ap.add_argument("--layer-attr-path", default=None)
    ap.add_argument(
        "--msa", default=None, help="same value as the clean run, or 'auto'"
    )
    ap.add_argument("--use-msa-server", action="store_true")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument(
        "--gpus",
        type=int,
        nargs="*",
        default=None,
        help="one GPU worker process per id",
    )
    ap.add_argument("--cpus", type=int, default=None, help="total CPU budget")
    ap.add_argument(
        "--probe-workers",
        type=int,
        default=1,
        help="concurrent boltz_probing.experiments.fit_probes jobs",
    )
    ap.add_argument(
        "--assembly-workers",
        type=int,
        default=2,
        help="npz assembly processes per GPU worker",
    )
    ap.add_argument("--gpu-threads", type=int, default=4)
    ap.add_argument("--chunk-structures", type=int, default=20)
    ap.add_argument("--pair-dim", type=int, default=128)
    ap.add_argument(
        "--disk-budget-gb",
        type=float,
        required=True,
        help="max GB of checkpoint files on disk at once",
    )
    ap.add_argument(
        "--compress-ratio",
        type=float,
        default=1.0,
        help="final npz bytes / uncompressed float32 bytes",
    )
    ap.add_argument("--no-compress", action="store_true")
    ap.add_argument(
        "--gpu-ram-gb", type=float, default=16.0, help="chunk RAM budget per GPU worker"
    )
    ap.add_argument(
        "--probe-ram-gb",
        type=float,
        default=30.0,
        help="peak RAM of one run_probe_stage job",
    )
    ap.add_argument(
        "--ram-total-gb", type=float, default=None, help="default: physical RAM"
    )
    ap.add_argument("--skip-resource-check", action="store_true")
    ap.add_argument(
        "--skip-analyses",
        nargs="+",
        default=[],
        metavar="NAME",
        help="analyses the probe stage should skip; 'aligned' is always included",
    )
    ap.add_argument("--no-spearman", action="store_true")
    ap.add_argument("--standardize-logit", action="store_true")
    ap.add_argument("--no-fast-ols", action="store_true")
    ap.add_argument("--no-probe-timing", action="store_true")
    ap.add_argument(
        "--adopt-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse probe results already present in the cell directories (default on)",
    )
    ap.add_argument(
        "--adopt-workers",
        type=int,
        default=None,
        help="processes scanning existing CSVs (default: cpus, max 8)",
    )
    ap.add_argument(
        "--delete-adopted-reps",
        action="store_true",
        help="delete old reps/*.npz of adopted units",
    )
    ap.add_argument(
        "--reuse-existing-reps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="probe units whose npz files already exist in the cell, without running Boltz (default on)",
    )
    ap.add_argument(
        "--delete-existing-reps",
        action="store_true",
        help="delete the reused npz files after a successful probe (frees disk; default: keep)",
    )
    ap.add_argument(
        "--keep-predictions",
        action="store_true",
        help="keep Boltz chunk outputs (structures)",
    )
    ap.add_argument(
        "--keep-units",
        action="store_true",
        help="keep unit dirs (logs, per-unit CSVs) after a cell",
    )
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--probe-script", default=str(HERE / "fit_probes.py"))
    ap.add_argument(
        "--producer-module",
        default="boltz_probing.core.unit_producer",
        help=argparse.SUPPRESS,
    )
    ap.add_argument("--seed", type=int, default=42, help="dry-run subset seed")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="5 structures/split, first site/point, <root>/dryrun",
    )
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument(
        "--probe-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="LAST option: everything after it is forwarded to boltz_probing.experiments.fit_probes",
    )
    a = ap.parse_args(argv)
    for bad in ("--cpus", "--work-dir", "--exp-dir"):
        if bad in a.probe_args:
            raise SystemExit(
                f"{bad} is managed by this script; remove it from --probe-args"
            )
    a.cpus = a.cpus or _detect_cpu_count()
    exp = Path(a.exp_dir)
    a.clean_work_dir = a.clean_work_dir or str(exp / "results")
    a.calibration = a.calibration or str(
        exp / "results_noise" / "noise_calibration.npz"
    )
    a.ram_total_gb = a.ram_total_gb or _total_ram_gb()
    a.adopt_workers = a.adopt_workers or min(8, a.cpus)
    if a.sampling_steps is None:
        try:
            from boltz_probing.core.cli_bootstrap import DEFAULT_SAMPLING_STEPS

            a.sampling_steps = DEFAULT_SAMPLING_STEPS
        except Exception:
            a.sampling_steps = 20
    return a


def main(argv=None):
    a = parse_args(argv)
    cfg = vars(a).copy()
    cfg["probe_args"] = list(a.probe_args)
    opts = probe_options_from_args(a)
    cfg["probe_options"] = opts
    cfg["probe_env"] = probe_env(opts)
    n_gpu = len(a.gpus) if a.gpus else 1
    if not a.skip_resource_check:
        need = n_gpu * a.gpu_ram_gb + a.probe_workers * a.probe_ram_gb
        if need > 0.95 * a.ram_total_gb:
            raise SystemExit(
                f"RAM plan {n_gpu} x {a.gpu_ram_gb:g} (GPU chunks) + {a.probe_workers} x "
                f"{a.probe_ram_gb:g} (probe jobs) = {need:g} GB exceeds 95% of --ram-total-gb "
                f"{a.ram_total_gb:g}. Reduce --probe-workers / --gpu-ram-gb / --chunk-structures."
            )
    from boltz_probing.experiments.calibrate_perturbations import load_manifests

    print(
        f"[pipeline] probe options: skip={opts['skip']} spearman={opts['spearman']} standardize_logit="
        f"{opts['standardize']} fast_ols={opts['fast_ols']}"
    )
    cells = build_all_cells(a)
    manifests = load_manifests(cfg)
    splits = [s for s, m in manifests.items() if m]
    groups = make_layer_groups(a.layers, a.layers_per_group)
    units = plan_units(cells, splits, groups)
    by_cell = {}
    for u in units:
        by_cell.setdefault(u["cell"]["name"] + "|" + u["cell"]["root"], []).append(u)

    # cell-level resume
    todo_cells, done_cells, redo = {}, 0, 0
    for key, us in by_cell.items():
        cell_dir = Path(us[0]["cell_dir"])
        if not a.no_resume and (cell_dir / "_pipeline_done.json").exists():
            stored, stored_opts = stored_probe_state(cell_dir)
            if (stored is None or stored == a.probe_args) and options_compatible(
                stored_opts, opts
            ):
                done_cells += 1
                continue
            redo += 1
            os.replace(
                cell_dir / "_pipeline_done.json",
                backup_path(cell_dir / "_pipeline_done.json"),
            )
            for old_csv in sorted(
                cell_dir.glob("probe_*.csv")
            ):  # keep the old results as *.prev, never adopt them
                os.replace(old_csv, backup_path(old_csv))
            shutil.rmtree(cell_dir / "_adopted", ignore_errors=True)
            shutil.rmtree(cell_dir / "_units", ignore_errors=True)
            print(
                f"[resume] {us[0]['cell']['name']}: probe arguments/options changed since it finished -> redoing "
                f"(old CSVs kept as *.prev)"
            )
        todo_cells[key] = us

    # adoption of earlier probe results
    adopted_ids, adopted_info = set(), {}
    if a.adopt_existing and not a.no_resume and todo_cells:
        tasks = []
        for key, us in todo_cells.items():
            cell_dir = Path(us[0]["cell_dir"])
            if (
                not any((cell_dir / n).exists() for n in required_csvs(a.probe_args))
                and not (cell_dir / "_adopted" / "_manifest.json").exists()
            ):
                continue
            tasks.append(
                dict(
                    cell=us[0]["cell"]["name"],
                    cell_dir=str(cell_dir),
                    probe_args=list(a.probe_args),
                    options=opts,
                    required=required_csvs(a.probe_args),
                    delete_reps=a.delete_adopted_reps,
                    units=[
                        dict(
                            id=u["id"],
                            split=u["split"],
                            keys=expected_unit_keys(u, a.recycling_steps, a.last_layer),
                        )
                        for u in us
                    ],
                )
            )
        if tasks:
            print(
                f"[resume] scanning existing probe results of {len(tasks)} cell(s) with {a.adopt_workers} "
                f"worker(s) (required: {required_csvs(a.probe_args)})"
            )
            with ProcessPoolExecutor(
                max_workers=min(a.adopt_workers, len(tasks)), mp_context=_SPAWN
            ) as ex:
                for res in ex.map(adopt_cell, tasks):
                    for au in res["units"]:
                        adopted_ids.add(au["id"])
                        adopted_info[au["id"]] = au
                    flag = (
                        ""
                        if res.get("verified_args", True) or not res["units"]
                        else " (UNVERIFIED: no record of the earlier probe arguments)"
                    )
                    print(f"[resume] {res['cell']}: {res['note']}{flag}")

    todo = [u for us in todo_cells.values() for u in us]
    print(
        f"[pipeline] {len(cells)} cell(s) ({done_cells} already done, {redo} redone), {len(todo)} unit(s) "
        f"({len(adopted_ids)} adopted) to handle; {len(splits)} split(s), {len(groups)} layer group(s)/split for "
        f"protocol B; disk budget {a.disk_budget_gb:g} GB; gpus={a.gpus or 'default'}; probe workers={a.probe_workers}"
    )
    if not todo:
        return
    credit = DiskCredit(a.disk_budget_gb * 2**30)
    cpus_per_probe = max(
        1, (a.cpus - n_gpu * (a.assembly_workers + 1)) // max(1, a.probe_workers)
    )
    cfg["assembly_workers"] = a.assembly_workers
    print(
        f"[pipeline] cpus: {cpus_per_probe} per probe job, {a.assembly_workers} assembly worker(s) per GPU worker"
    )

    # classify the remaining units (order: adopted > done > produced > existing checkpoints > produce)
    task_q, ready_q = _SPAWN.Queue(), _SPAWN.Queue()
    local_jobs, to_produce, n_reused = [], [], 0
    for u in todo:
        ud = Path(u["unit_dir"])
        if u["id"] in adopted_ids:
            local_jobs.append(("done", u, adopted_info[u["id"]]))
            continue
        if not a.no_resume and (ud / "_unit_done.json").exists():
            local_jobs.append(("done", u, {}))
            continue
        if (
            not a.no_resume
            and (ud / "_produced.json").exists()
            and any((ud / u["split"] / "reps").glob("*.npz"))
        ):
            local_jobs.append(
                ("probe", u, json.loads((ud / "_produced.json").read_text()))
            )
            continue
        if a.reuse_existing_reps and not a.no_resume:
            paths = existing_reps(
                u, expected_unit_keys(u, a.recycling_steps, a.last_layer)
            )
            if paths:
                local_jobs.append(("probe", u, stage_existing(u, paths)))
                n_reused += 1
                continue
        shutil.rmtree(ud, ignore_errors=True)
        to_produce.append(u)
    if n_reused:
        print(
            f"[resume] {n_reused} unit(s) already have complete checkpoints on disk -> probing them WITHOUT Boltz"
            f"{' and deleting them afterwards' if a.delete_existing_reps else ' (originals kept)'}"
        )
    for u in to_produce:
        task_q.put(u)
    procs = []
    if to_produce:
        gl = a.gpus if a.gpus else [None]
        for g in gl:
            task_q.put(None)
            procs.append(
                _SPAWN.Process(target=gpu_proc, args=(g, task_q, ready_q, credit, cfg))
            )
        for p in procs:
            p.start()
    else:
        print("[pipeline] nothing to produce on the GPU")

    state = dict(
        lock=threading.Lock(),
        ok=0,
        failed=[],
        remaining={k: len(v) for k, v in todo_cells.items()},
    )
    total = len(todo)
    pool = ThreadPoolExecutor(max_workers=a.probe_workers)

    def unit_finished(u, ok, msg, final_bytes):
        key = u["cell"]["name"] + "|" + u["cell"]["root"]
        with state["lock"]:
            if ok:
                state["ok"] += 1
            else:
                state["failed"].append((u["id"], msg))
            state["remaining"][key] -= 1
            cell_ready = state["remaining"][key] == 0
            cell_ok = not any(
                f[0].startswith(u["cell"]["name"] + "/") for f in state["failed"]
            )
        credit.release(final_bytes)
        print(f"[probe] {u['id']}: {'ok' if ok else 'FAILED'} ({msg})", flush=True)
        if cell_ready and cell_ok:
            finalize_cell(u["cell"], todo_cells[key], cfg)
            print(f"[cell] {u['cell']['name']}: merged and finalized", flush=True)

    def run_probe(u, info, final_bytes):
        try:
            ok, msg = probe_unit(u, cfg, cpus_per_probe, info)
        except Exception:  # noqa: BLE001
            ok, msg = False, traceback.format_exc()
        unit_finished(u, ok, msg, final_bytes)

    for kind, u, info in local_jobs:
        if kind == "done":
            unit_finished(
                u,
                True,
                "adopted from earlier probes"
                if u["id"] in adopted_ids
                else "already done",
                0.0,
            )
        else:
            fb = (
                0
                if info.get("reused")
                else sum(
                    f.stat().st_size
                    for f in (Path(u["unit_dir"]) / u["split"] / "reps").glob("*.npz")
                )
            )
            credit.force(fb)
            pool.submit(run_probe, u, info, fb)

    produced_pending = len(to_produce)
    last_status = time.time()
    while produced_pending > 0:
        try:
            msg = ready_q.get(timeout=5)
        except queue.Empty:
            if procs and not any(p.is_alive() for p in procs):
                print(
                    "[pipeline] all GPU workers exited with units unresolved",
                    flush=True,
                )
                break
            if time.time() - last_status > 60:
                last_status = time.time()
                with state["lock"]:
                    print(
                        f"[status] units ok={state['ok']}/{total} failed={len(state['failed'])} "
                        f"disk in use={credit.used / 2**30:.0f}/{credit.budget / 2**30:.0f} GiB",
                        flush=True,
                    )
            continue
        produced_pending -= 1
        u = msg["unit"]
        if msg["kind"] == "ready":
            pool.submit(run_probe, u, msg["info"], msg["final_bytes"])
        else:
            print(f"[produce] {u['id']} FAILED:\n{msg['error']}", flush=True)
            unit_finished(u, False, "production failed", 0.0)
    pool.shutdown(wait=True)
    for p in procs:
        p.join(timeout=60)
    print(
        f"[pipeline] finished: {state['ok']}/{total} unit(s) ok, {len(state['failed'])} failed"
    )
    if state["failed"]:
        for uid, msg in state["failed"][:10]:
            print(f"  FAILED {uid}: {msg[:200]}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
