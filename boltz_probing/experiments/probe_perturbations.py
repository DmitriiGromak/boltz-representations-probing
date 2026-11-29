#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_SPAWN = mp.get_context("spawn")

CELL_A = re.compile(
    r"^(?P<mode>gaussian|mean|shuffle)_p(?P<p>\d+)_l(?P<l>\d+)_a(?P<alpha>[0-9.eE+-]+?)_d(?P<draw>\d+)"
    r"(?:_t(?P<target>pair|single|both))?$"
)
CELL_B = re.compile(
    r"^pt-(?P<point>.+?)_(?P<mode>gaussian|mean|shuffle|col_shuffle|row_drop)_a(?P<alpha>[0-9.eE+-]+?)"
    r"_d(?P<draw>\d+)(?:_t(?P<target>pair|single|both))?$"
)
KEY_COLS = [
    "split",
    "source_split",
    "target_split",
    "recycle",
    "layer",
    "analysis",
    "split_strategy",
    "target",
    "seqsep_bin",
]
FAMILY_COLS = [c for c in KEY_COLS if c != "analysis"]
SUFF = ["sum_y", "sum_yy", "sum_p", "sum_pp", "sum_py", "sse"]
STR_COLS = {
    "structure_id": str,
    "seqsep_bin": str,
    "split": str,
    "source_split": str,
    "target_split": str,
    "analysis": str,
    "target": str,
    "metric": str,
    "split_strategy": str,
}
CSV_KINDS = ("probe_cv_by_structure.csv", "probe_results_macro_by_structure.csv")
HIGHER_BETTER = {"r2", "pearson_r", "spearman_r", "pr_auc", "poisson_pseudo_r2"}


def _detect_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def parse_cell(name: str):
    for protocol, rx in (("A", CELL_A), ("B", CELL_B)):
        m = rx.match(name)
        if not m:
            continue
        g = m.groupdict()
        alpha_str = g["alpha"]
        point = g.get("point") or f"p{g['p']}_l{g['l']}"
        cond = re.sub(r"_d\d+(?=$|_t(?:pair|single|both)$)", "", name)
        ref = re.sub(
            r"_a" + re.escape(alpha_str) + r"(?=$|_t(?:pair|single|both)$)", "_a0", cond
        )
        return dict(
            protocol=protocol,
            point=point,
            mode=g["mode"],
            alpha=float(alpha_str),
            draw=int(g["draw"]),
            target=g.get("target") or "pair",
            cond=cond,
            ref_cond=ref,
        )
    return None


def discover_cells(roots, include, exclude):
    cells, skipped = [], []
    inc = re.compile(include) if include else None
    exc = re.compile(exclude) if exclude else None
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            info = parse_cell(d.name)
            if (
                info is None
                or (inc and not inc.search(d.name))
                or (exc and exc.search(d.name))
            ):
                continue
            split_dirs = [s for s in d.iterdir() if (s / "reps").is_dir()]
            if not split_dirs or any(
                not (s / "_complete.json").exists() for s in split_dirs
            ):
                skipped.append(d.name)
                continue
            cells.append(dict(info, name=d.name, dir=str(d)))
    if skipped:
        print(
            f"[discover] skipped {len(skipped)} incomplete cell(s), e.g. {skipped[:3]}"
        )
    return cells


def _probe_cell(args):
    cell_dir, exp_dir, script, forwarded, cpus, resume = args
    cell_dir = Path(cell_dir)
    h = hashlib.sha1(json.dumps([exp_dir, forwarded]).encode()).hexdigest()
    marker = cell_dir / "_probe_done.json"
    if resume and marker.exists():
        try:
            if json.loads(marker.read_text()).get("hash") == h:
                return cell_dir.name, "skipped", 0.0
        except Exception:
            pass
    cmd = [
        sys.executable,
        str(script),
        "--exp-dir",
        str(exp_dir),
        "--work-dir",
        str(cell_dir),
        "--cpus",
        str(cpus),
        *forwarded,
    ]
    t0 = time.time()
    with open(cell_dir / "run_noise_probe_stage.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        return (
            cell_dir.name,
            f"FAILED (exit {rc}, see {cell_dir / 'run_noise_probe_stage.log'})",
            time.time() - t0,
        )
    marker.write_text(json.dumps(dict(hash=h, cmd=cmd, seconds=time.time() - t0)))
    return cell_dir.name, "done", time.time() - t0


def stage_probe(a, cells):
    forwarded = list(a.probe_args or [])
    if "--cpus" in forwarded or "--work-dir" in forwarded or "--exp-dir" in forwarded:
        raise SystemExit(
            "--cpus/--work-dir/--exp-dir are managed by this script; remove them from --probe-args"
        )
    per = max(1, a.cpus // a.parallel_cells)
    print(
        f"[probe] {len(cells)} cell(s), {a.parallel_cells} at a time x {per} cpu(s); forwarded: {forwarded}"
    )
    jobs = [
        (c["dir"], a.exp_dir, a.probe_script, forwarded, per, not a.no_resume)
        for c in cells
    ]
    failed = []
    with ThreadPoolExecutor(max_workers=a.parallel_cells) as ex:
        for name, status, secs in ex.map(_probe_cell, jobs):
            print(f"[probe] {name}: {status} ({secs:.0f}s)")
            if status.startswith("FAILED"):
                failed.append(name)
    if failed:
        raise SystemExit(f"[probe] {len(failed)} cell(s) failed: {failed[:5]}")


def _chunks(path, chunksize=1_000_000):
    return pd.read_csv(
        path,
        keep_default_na=False,
        na_values=["", "nan", "NaN"],
        dtype=STR_COLS,
        chunksize=chunksize,
    )


def merge_stream(sources, out_csv: Path, cfg: dict, labels: dict):
    """sources: [(csv_path, draw, role)] role in {'noisy','ref'}. Returns (rows_written, draw-aggregate DataFrame)."""
    keep_an = set(cfg["analyses"])
    first_cols, wrote, aggs = None, 0, []
    for path, draw, role in sources:
        if not Path(path).exists():
            continue
        for ch in _chunks(path):
            if cfg["strategies"]:
                ch = ch[ch["split_strategy"].isin(cfg["strategies"])]
            if cfg["targets"]:
                ch = ch[ch["target"].isin(cfg["targets"])]
            ch = ch[ch["analysis"].isin(keep_an)]
            if role == "noisy":
                ch = ch[ch["analysis"] != "seq_position_only"]
            elif draw != 0:
                ch = ch[ch["analysis"] != "seq_position_only"]
            if ch.empty:
                continue
            ch = ch.copy()
            is_seq = ch["analysis"] == "seq_position_only"
            ch.loc[~is_seq, "analysis"] = (
                ch.loc[~is_seq, "analysis"] + "@" + labels[role]
            )
            if "repeat" not in ch.columns:
                ch["repeat"] = 0
            if "fold" not in ch.columns:
                ch["fold"] = -1
            ch["repeat"] = ch["repeat"].astype(int) + int(draw) * cfg["draw_stride"]
            ch["draw"] = int(draw)
            if first_cols is None:
                first_cols = list(ch.columns)
            ch = ch.reindex(columns=first_cols)
            ch.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            wrote += len(ch)
            if role == "noisy":
                m = ch[~ch["metric"].isin(SUFF)]
                if len(m):
                    aggs.append(
                        m.groupby(
                            FAMILY_COLS + ["analysis", "metric", "draw"], dropna=False
                        )["value"]
                        .agg(["sum", "count"])
                        .reset_index()
                    )
    agg = pd.concat(aggs, ignore_index=True) if aggs else pd.DataFrame()
    if len(agg):
        agg = (
            agg.groupby(FAMILY_COLS + ["analysis", "metric", "draw"], dropna=False)[
                ["sum", "count"]
            ]
            .sum()
            .reset_index()
        )
    return wrote, agg


def analyze_condition(task):
    cond, noisy, refs, cfg, cpus = task
    tmp = Path(cfg["out_dir"]) / "bootstrap" / cond
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("*.csv"):
        f.unlink()
    ref_cond = refs[0]["cond"] if refs else None
    labels = dict(noisy=cond, ref=ref_cond)
    merged, aggs = [], []
    for kind in CSV_KINDS:
        out = tmp / f"merged_{kind}"
        sources = [(Path(c["dir"]) / kind, c["draw"], "noisy") for c in noisy] + [
            (Path(c["dir"]) / kind, c["draw"], "ref") for c in refs
        ]
        n, agg = merge_stream(sources, out, cfg, labels)
        if n:
            merged.append(str(out))
        if len(agg):
            aggs.append(agg)
    if not merged:
        return cond, "no probe rows after filtering"
    pairs = []
    for an in cfg["paired_analyses"]:
        pairs.append(f"{an}@{cond}:{an}@{ref_cond}")
        if "seq_position_only" in cfg["analyses"]:
            pairs.append(f"{an}@{cond}:seq_position_only")
    cmd = [
        sys.executable,
        str(cfg["bootstrap_script"]),
        "--csv",
        *merged,
        "--out-csv",
        str(tmp / "ci.csv"),
        "--paired-out-csv",
        str(tmp / "ci_paired.csv"),
        "--n-boot",
        str(cfg["n_boot"]),
        "--alpha",
        str(cfg["ci_alpha"]),
        "--cpus",
        str(cpus),
        "--seed",
        str(cfg["boot_seed"]),
        "--paired",
        *pairs,
    ]
    with open(tmp / "bootstrap.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        return cond, f"bootstrap_ci FAILED (exit {rc}, see {tmp / 'bootstrap.log'})"
    if aggs:
        agg = pd.concat(aggs, ignore_index=True)
        agg["mean"] = agg["sum"] / agg["count"]
        g = agg.groupby(FAMILY_COLS + ["analysis", "metric"], dropna=False)["mean"]
        var = (
            g.agg(["mean", "std", "count"])
            .reset_index()
            .rename(columns={"mean": "draw_mean", "std": "draw_sd", "count": "n_draws"})
        )
        var["condition"] = cond
        var.to_csv(tmp / "draw_variability.csv", index=False)
    for f in merged:
        if cfg["delete_merged"]:
            Path(f).unlink(missing_ok=True)
    return cond, "ok"


def _concat(files, out: Path, dedupe=True):
    dfs = [
        pd.read_csv(
            f, keep_default_na=False, na_values=["", "nan", "NaN"], dtype=STR_COLS
        )
        for f in files
        if Path(f).exists() and Path(f).stat().st_size > 0
    ]
    if not dfs:
        return None
    df = pd.concat(dfs, ignore_index=True)
    if dedupe:
        df = df.drop_duplicates()
    df.to_csv(out, index=False)
    return df


def build_dose_response(
    paired: pd.DataFrame, var: pd.DataFrame | None, cells_by_cond: dict
) -> pd.DataFrame:
    base = paired.copy()
    base["cond"] = base["analysis_a"].str.split("@", n=1).str[1]
    base["analysis_base"] = base["analysis_a"].str.split("@", n=1).str[0]
    dmg = base[base["analysis_b"].str.contains("@")].copy()
    floor = base[base["analysis_b"] == "seq_position_only"].copy()
    join = FAMILY_COLS + ["metric", "stat", "analysis_a"]
    out = dmg.merge(
        floor[join + ["estimate_b"]].rename(columns={"estimate_b": "est_floor"}),
        on=join,
        how="left",
    )
    out = out.rename(
        columns={
            "estimate_a": "est_noisy",
            "estimate_b": "est_ref",
            "diff": "damage_noisy_minus_ref",
        }
    )
    hb = out["metric"].isin(HIGHER_BETTER)
    denom = out["est_ref"] - out["est_floor"]
    out["retained_fraction"] = np.where(
        hb & (denom.abs() > 1e-12),
        (out["est_noisy"] - out["est_floor"]) / denom,
        np.nan,
    )
    # Keep the perturbed activation separate from the probe target.
    meta = pd.DataFrame(
        [
            {
                ("noise_target" if k == "target" else k): v
                for k, v in c.items()
                if k in ("cond", "protocol", "point", "mode", "alpha", "target")
            }
            for c in cells_by_cond.values()
        ]
    ).drop_duplicates("cond")
    out = out.merge(meta, on="cond", how="left")
    if var is not None and len(var):
        v = var[var["analysis"].str.contains("@")].rename(
            columns={"analysis": "analysis_a"}
        )
        out = out.merge(
            v[FAMILY_COLS + ["metric", "analysis_a", "draw_sd", "n_draws"]],
            on=FAMILY_COLS + ["metric", "analysis_a"],
            how="left",
        )
    cols = (
        ["protocol", "point", "mode", "alpha", "noise_target", "cond", "analysis_base"]
        + FAMILY_COLS
        + [
            "metric",
            "stat",
            "est_noisy",
            "est_ref",
            "est_floor",
            "damage_noisy_minus_ref",
            "ci_lo",
            "ci_hi",
            "p_boot",
            "retained_fraction",
            "n_structures",
            "n_draws",
            "draw_sd",
        ]
    )
    return out[[c for c in cols if c in out.columns]].sort_values(
        ["protocol", "point", "mode", "alpha", "recycle", "layer", "target", "metric"],
        kind="stable",
    )


def stage_analyze(a, cells):
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_cond = {}
    for c in cells:
        by_cond.setdefault(c["cond"], []).append(c)
    tasks, per = [], max(1, a.cpus // a.parallel_conds)
    cfg = dict(
        out_dir=str(out_dir),
        analyses=a.analyses,
        paired_analyses=a.paired_analyses,
        strategies=a.strategies,
        targets=a.targets,
        n_boot=a.n_boot,
        ci_alpha=a.ci_alpha,
        boot_seed=a.boot_seed,
        draw_stride=a.draw_stride,
        bootstrap_script=str(a.bootstrap_script),
        delete_merged=not a.keep_merged,
    )
    for cond, noisy in sorted(by_cond.items()):
        if noisy[0]["alpha"] == 0:
            continue
        ref_cond = noisy[0]["ref_cond"]
        refs = by_cond.get(ref_cond)
        if not refs:
            alts = [
                k
                for k, v in by_cond.items()
                if v[0]["alpha"] == 0
                and v[0]["protocol"] == noisy[0]["protocol"]
                and v[0]["mode"] == noisy[0]["mode"]
                and (noisy[0]["protocol"] == "B")
            ]
            if alts:
                refs = by_cond[sorted(alts)[0]]
                print(
                    f"[analyze] {cond}: reference {ref_cond} missing -> using {refs[0]['cond']}"
                )
            else:
                print(f"[analyze] {cond}: no alpha=0 reference cell found, skipping")
                continue
        tasks.append(
            (
                cond,
                sorted(noisy, key=lambda c: c["draw"]),
                sorted(refs, key=lambda c: c["draw"]),
                cfg,
                per,
            )
        )
    print(
        f"[analyze] {len(tasks)} condition(s); {a.parallel_conds} at a time x {per} cpu(s); n_boot={a.n_boot}"
    )
    problems = []
    with ProcessPoolExecutor(max_workers=a.parallel_conds, mp_context=_SPAWN) as ex:
        for i, (cond, status) in enumerate(ex.map(analyze_condition, tasks), 1):
            print(f"[analyze] ({i}/{len(tasks)}) {cond}: {status}")
            if status != "ok":
                problems.append((cond, status))
    conds = [t[0] for t in tasks]
    _concat(
        [out_dir / "bootstrap" / c / "ci.csv" for c in conds], out_dir / "noise_ci.csv"
    )
    paired = _concat(
        [out_dir / "bootstrap" / c / "ci_paired.csv" for c in conds],
        out_dir / "noise_ci_paired.csv",
    )
    var = _concat(
        [out_dir / "bootstrap" / c / "draw_variability.csv" for c in conds],
        out_dir / "noise_draw_variability.csv",
    )
    if paired is not None:
        meta = {t[0]: t[1][0] for t in tasks}
        dr = build_dose_response(paired, var, meta)
        dr.to_csv(out_dir / "noise_dose_response.csv", index=False)
        print(
            f"[analyze] wrote {len(dr)} dose-response row(s) -> {out_dir / 'noise_dose_response.csv'}"
        )
    if problems:
        print(f"[analyze] {len(problems)} condition(s) with problems: {problems[:5]}")
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Fit probes for perturbation cells and compare them with matched controls.\n"
            "\n"
            "`probe` uses the clean run's holdouts and folds for each complete cell.\n"
            "`analyze` pairs each nonzero dose with its zero-dose reference and the\n"
            "sequence-position baseline. It averages draws within structure before\n"
            "bootstrapping and reports variation across draws separately.\n"
            "\n"
            "Pass probe settings after `--probe-args`. The runner manages CPU\n"
            "allocation and output paths.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--stage", choices=["probe", "analyze", "all"], default="all")
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument(
        "--roots",
        nargs="*",
        default=None,
        help="default: {exp}/results_noise {exp}/results_noise_points",
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="use <root>/dryrun and <out>/dryrun"
    )
    ap.add_argument(
        "--out-dir", default=None, help="default {exp}/noise_probe_analysis"
    )
    ap.add_argument("--include", default=None, help="regex on cell names")
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--cpus", type=int, default=None, help="total CPU budget")
    ap.add_argument("--parallel-cells", type=int, default=1)
    ap.add_argument("--parallel-conds", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--probe-script", default=str(HERE / "fit_probes.py"))
    ap.add_argument(
        "--bootstrap-script",
        default=str(HERE.parent / "analysis" / "bootstrap_scores.py"),
    )
    ap.add_argument("--analyses", nargs="+", default=["aligned", "seq_position_only"])
    ap.add_argument("--paired-analyses", nargs="+", default=["aligned"])
    ap.add_argument("--strategies", nargs="*", default=None)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--ci-alpha", type=float, default=0.05)
    ap.add_argument("--boot-seed", type=int, default=123)
    ap.add_argument(
        "--draw-stride",
        type=int,
        default=1000,
        help="repeat id = repeat + draw * stride (> cv repeats)",
    )
    ap.add_argument(
        "--keep-merged", action="store_true", help="keep the per-condition merged CSVs"
    )
    ap.add_argument(
        "--probe-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="LAST option: everything after it is forwarded to boltz_probing.experiments.fit_probes",
    )
    a = ap.parse_args(argv)
    a.cpus = a.cpus or _detect_cpu_count()
    exp = Path(a.exp_dir)
    roots = (
        a.roots
        if a.roots
        else [str(exp / "results_noise"), str(exp / "results_noise_points")]
    )
    a.out_dir = a.out_dir or str(exp / "noise_probe_analysis")
    if a.dry_run:
        roots = [str(Path(r) / "dryrun") for r in roots]
        a.out_dir = str(Path(a.out_dir) / "dryrun")
    cells = discover_cells(roots, a.include, a.exclude)
    if not cells:
        raise SystemExit(f"No complete ablation cells under {roots}")
    n_cond = len({c["cond"] for c in cells})
    print(f"[discover] {len(cells)} cell(s) in {n_cond} condition(s) under {roots}")
    if a.stage in ("probe", "all"):
        stage_probe(a, cells)
    if a.stage in ("analyze", "all"):
        stage_analyze(a, cells)


if __name__ == "__main__":
    main()
