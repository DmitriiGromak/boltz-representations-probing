from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import multiprocessing as mp
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from boltz_probing.analysis.measure_perturbation_damage import (
    BINS,
    FAMILIES,
    SPLITS,
    affected,
    build_ref,
    load_family,
    parse_cell,
    to_array,
)

ROW = ["point", "mode", "tensor", "alpha"]
COL = ["family", "target", "bin"]
POINT_ORDER = ["msa", "embed", "p0_l31", "p0_end", "p1_l31"]


def detect_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def cell_task(args):
    ref, cell_dir, cell, fam, aligned, bins = args
    df = load_family(Path(cell_dir) / FAMILIES[fam]["file"], fam, {aligned}, bins)
    keys_mi = pd.MultiIndex.from_tuples(ref["keys"])
    cl, nz = [], []
    for sp in SPLITS:
        S = len(ref["structs"][sp])
        sidx = {s: i for i, s in enumerate(ref["structs"][sp])}
        Ln = to_array(df[df["split"] == sp], keys_mi, sidx, S, ref["sign"])
        Lc = ref["L"][sp]
        m = ~np.isnan(Lc) & ~np.isnan(Ln)
        with np.errstate(invalid="ignore", divide="ignore"):
            n = m.sum(1)
            cl.append(np.where(n > 0, np.where(m, Lc, 0).sum(1) / n, np.nan))
            nz.append(np.where(n > 0, np.where(m, Ln, 0).sum(1) / n, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cl, nz = np.nanmean(np.stack(cl), axis=0), np.nanmean(np.stack(nz), axis=0)
    k = pd.DataFrame(ref["keys"], columns=["target", "bin", "recycle", "layer"])
    k["family"] = fam
    k["sign"] = k["target"].map(ref["sign"])
    k["loss_clean"], k["loss_noisy"] = cl, nz
    k["point"], k["mode"], k["alpha"], k["draw"], k["tensor"] = (
        cell["point"],
        cell["mode"],
        cell["alpha"],
        cell["draw"],
        cell["target"],
    )
    return k


def settle(r, pos, ip, tol, sustained):
    """-> (index of the checkpoint where the tolerance is reached, layers, steps) or None."""
    n = len(r)
    if not np.isfinite(r[ip]):
        return None
    if r[ip] <= tol:
        return ip, 0.0, 0.0
    cand = None
    for k in range(ip + 1, n):
        ok = (
            np.isfinite(r[k:]).all() and (r[k:] <= tol).all()
            if sustained
            else (np.isfinite(r[k]) and r[k] <= tol)
        )
        if ok:
            cand = k
            break
    if cand is None:
        return None
    k, pv = cand, cand - 1
    f = (r[pv] - tol) / (r[pv] - r[k]) if np.isfinite(r[pv]) and r[pv] > r[k] else 1.0
    return k, (pos[pv] - pos[ip]) + f * (pos[k] - pos[pv]), (pv - ip) + f


def group_task(args):
    key, g, last_layer, min_age, tol, sustained, delta_on = args
    g = g[g["affected"]].sort_values(["recycle", "layer"])
    out = dict(zip(ROW + COL, key))
    rec, lay = g["recycle"].to_numpy(int), g["layer"].to_numpy(int)
    Ln, Lc = g["loss_noisy"].to_numpy(float), g["loss_clean"].to_numpy(float)
    gap = Ln - Lc
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(Lc) > 1e-9, np.abs(gap) / np.abs(Lc), np.nan)
    pos = rec * (last_layer + 1) + lay
    n = len(g)
    ser = gap if delta_on == "gap" else Ln
    best = None
    for i in range(max(1, min_age), n):
        if rec[i] != rec[i - 1]:
            continue
        if np.isfinite(ser[i - 1]) and np.isfinite(ser[i]):
            d = ser[i - 1] - ser[i]
            if best is None or d > best[1]:
                best = (i, d)
    out.update(
        n_checkpoints=n,
        delta_step=np.nan,
        delta_value=np.nan,
        conv_status="too_short",
        conv_layers=np.nan,
        conv_steps=np.nan,
        conv_layers_from_injection=np.nan,
        conv_checkpoint=np.nan,
        peak_rel_err=np.nan,
        peak_checkpoint=np.nan,
        final_gap=np.nan,
        final_rel_err=np.nan,
    )
    if best:
        i = best[0]
        out["delta_step"] = f"{rec[i - 1]}:{lay[i - 1]}→{rec[i]}:{lay[i]}"
        out["delta_value"] = best[1]
    if n >= 2 and np.isfinite(rel).any():
        ip = int(np.nanargmax(rel))
        out.update(
            peak_rel_err=rel[ip],
            peak_checkpoint=f"{rec[ip]}:{lay[ip]}",
            final_gap=gap[-1],
            final_rel_err=rel[-1],
        )
        s = settle(rel, pos, ip, tol, sustained)
        if s is None:
            out["conv_status"] = "not_reached"
        else:
            k, layers, steps = s
            out.update(
                conv_status="within_at_peak" if layers == 0 else "reached",
                conv_layers=layers,
                conv_steps=steps,
                conv_checkpoint=f"{rec[k]}:{lay[k]}",
                conv_layers_from_injection=(pos[ip] - pos[0]) + layers,
            )
    rows = pd.DataFrame(
        dict(
            zip(ROW + COL, [[v] * n for v in key]),
            recycle=rec,
            layer=lay,
            metric_noisy=g["sign"].to_numpy(float) * Ln,
            metric_clean=g["sign"].to_numpy(float) * Lc,
            gap=gap,
            rel_err=rel,
        )
    )
    return out, rows


def wide(res, value):
    t = res.set_index(ROW + COL)[value].unstack(COL)
    t.columns = [":".join(map(str, c)) for c in t.columns]
    return t


def fmt(v):
    return "n/a" if not np.isfinite(v) else f"{v:.3g}"


def heat_task(args):
    summ, kind, fam, b, tol, path = args
    sub = summ[(summ["family"] == fam) & (summ["bin"] == b)]
    if sub.empty:
        return None
    rows = sorted(
        {tuple(x) for x in sub[ROW].itertuples(index=False, name=None)},
        key=lambda r: (
            POINT_ORDER.index(r[0]) if r[0] in POINT_ORDER else 99,
            r[1],
            r[2],
            r[3],
        ),
    )
    cols = sorted(sub["target"].unique())
    R, C = len(rows), len(cols)
    V = np.full((R, C), np.nan)
    main = np.full((R, C), "", dtype=object)
    subt = np.full((R, C), "", dtype=object)
    special = np.zeros((R, C), dtype=bool)
    ri = {r: i for i, r in enumerate(rows)}
    ci = {c: j for j, c in enumerate(cols)}
    for r in sub.itertuples(index=False):
        i, j = ri[(r.point, r.mode, r.tensor, r.alpha)], ci[r.target]
        if kind == "delta":
            V[i, j] = r.delta_value
            main[i, j], subt[i, j] = (
                fmt(r.delta_value),
                (r.delta_step if isinstance(r.delta_step, str) else ""),
            )
        elif kind == "conv":
            if r.conv_status in ("reached", "within_at_peak"):
                V[i, j] = r.conv_layers
                main[i, j] = fmt(r.conv_layers)
                subt[i, j] = (
                    "within at peak"
                    if r.conv_status == "within_at_peak"
                    else f"→ {r.conv_checkpoint}"
                )
            elif r.conv_status == "not_reached":
                main[i, j], subt[i, j], special[i, j] = (
                    "n/r",
                    f"final {r.final_rel_err:.0%}",
                    True,
                )
            else:
                main[i, j] = "–"
        else:
            V[i, j] = r.final_gap
            main[i, j] = fmt(r.final_gap)
            subt[i, j] = (
                f"{r.final_rel_err:.1%} of ref" if np.isfinite(r.final_rel_err) else ""
            )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        colmax = np.nanmax(np.abs(V), axis=0)
    colmax = np.where(np.isfinite(colmax) & (colmax > 0), colmax, 1.0)
    N = V / colmax
    if kind == "delta":
        cmap, vmin, vmax, M = plt.get_cmap("RdYlGn").copy(), -1, 1, N
    else:
        cmap, vmin, vmax, M = plt.get_cmap("YlOrRd").copy(), 0, 1, np.abs(N)
    cmap.set_bad("#d9d9d9")
    fig, ax = plt.subplots(figsize=(1.35 * C + 4.2, 0.62 * R + 2.2))
    ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(R):
        for j in range(C):
            dark = np.isfinite(M[i, j]) and abs(M[i, j]) > 0.75 and kind != "delta"
            col = "white" if dark else "black"
            ax.text(
                j,
                i - 0.13,
                main[i, j],
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color=col,
            )
            ax.text(
                j,
                i + 0.22,
                subt[i, j],
                ha="center",
                va="center",
                fontsize=5.5,
                color=col,
            )
    ax.set_xticks(range(C))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(R))
    ax.set_yticklabels(
        [
            f"{p} [{m}] a={a:g}" + ("" if t == "pair" else f" ({t})")
            for p, m, t, a in rows
        ],
        fontsize=7,
    )
    title = {
        "delta": "biggest quality improvement of a step (metric units); subtitle = step previous→current checkpoint",
        "conv": f"layers from the peak error until within {tol:.0%} of the reference; subtitle = checkpoint reached "
        f"(n/r = not reached, shows the final relative error)",
        "gap": "gap to the native curve at the last checkpoint (metric units); subtitle = relative to the reference",
    }[kind]
    ax.set_title(
        f"{fam}, bin {b}: {title}\ncolours are normalised per column; numbers are in metric units",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--noise-root", required=True)
    p.add_argument("--clean-cell", default="pt-embed_gaussian_a0_d0")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--aligned-analysis", default="aligned")
    p.add_argument(
        "--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES)
    )
    p.add_argument("--bins", nargs="+", default=BINS)
    p.add_argument("--last-layer", type=int, default=63)
    p.add_argument("--min-age", type=int, default=2)
    p.add_argument(
        "--tol",
        type=float,
        default=0.05,
        help="convergence = relative error to the reference <= tol",
    )
    p.add_argument(
        "--first-crossing",
        action="store_true",
        help="first time within tol instead of staying within it",
    )
    p.add_argument("--delta-on", choices=["raw", "gap"], default="raw")
    p.add_argument("--alphas", type=float, nargs="*", default=None)
    p.add_argument("--no-heatmaps", action="store_true")
    p.add_argument("--cpus", type=int, default=None)
    a = p.parse_args()
    cpus = a.cpus or detect_cpus()
    if cpus < 1 or a.min_age < 1 or not 0 < a.tol < 1:
        p.error("--cpus >= 1, --min-age >= 1, 0 < --tol < 1 required")
    out = Path(a.out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    root = Path(a.noise_root)
    cells = [
        c
        for c in (parse_cell(d.name) for d in sorted(root.iterdir()) if d.is_dir())
        if c and c["alpha"] > 0
    ]
    if a.alphas:
        cells = [c for c in cells if c["alpha"] in set(a.alphas)]
    refs = {
        f: build_ref(root / a.clean_cell, f, a.aligned_analysis, a.bins)
        for f in a.families
    }
    jobs = [
        (refs[f], str(root / c["name"]), c, f, a.aligned_analysis, a.bins)
        for c in cells
        for f in a.families
    ]
    print(f"[cells] {len(jobs)} (cell, family) task(s) on {cpus} process(es)")
    parts = []
    with ProcessPoolExecutor(
        max_workers=min(cpus, len(jobs)), mp_context=mp.get_context("spawn")
    ) as pool:
        futs = [pool.submit(cell_task, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            parts.append(fu.result())
            if i % 10 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}")
    df = pd.concat(parts, ignore_index=True)
    gk = COL + ROW[:3] + ["alpha", "recycle", "layer"]
    df = df.groupby(gk, as_index=False).agg(
        sign=("sign", "first"),
        loss_clean=("loss_clean", "mean"),
        loss_noisy=("loss_noisy", "mean"),
        n_draws=("draw", "nunique"),
    )
    df["affected"] = [
        affected(pt, r, l, a.last_layer)
        for pt, r, l in zip(df["point"], df["recycle"], df["layer"])
    ]
    tasks = [
        (k, g, a.last_layer, a.min_age, a.tol, not a.first_crossing, a.delta_on)
        for k, g in df.groupby(ROW + COL, sort=True)
    ]
    print(f"[groups] {len(tasks)} trajectory x metric group(s)")
    with ProcessPoolExecutor(
        max_workers=min(cpus, max(len(tasks), 1)), mp_context=mp.get_context("spawn")
    ) as pool:
        res = list(
            pool.map(group_task, tasks, chunksize=max(1, len(tasks) // (cpus * 8)))
        )
    summ = pd.DataFrame([r[0] for r in res])
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(
        out / "raw_metric_by_checkpoint.csv", index=False
    )
    summ.to_csv(out / "raw_summary_long.csv", index=False)
    print(
        "[convergence] "
        + ", ".join(f"{k}: {v}" for k, v in summ["conv_status"].value_counts().items())
    )
    tabs = {
        "1_biggest_delta_where": wide(summ, "delta_step"),
        "2_biggest_delta_value": wide(summ, "delta_value"),
        "3_convergence_layers": wide(summ, "conv_layers"),
        "4_convergence_final_gap": wide(summ, "final_gap"),
    }
    for n, t in tabs.items():
        t.to_csv(out / "tables" / f"{n}.csv")
        print(f"[table] {n}: {t.shape[0]} rows x {t.shape[1]} columns")
    try:
        with pd.ExcelWriter(out / "tables.xlsx") as xw:
            for n, t in tabs.items():
                t.to_excel(xw, sheet_name=n[:31])
    except ImportError:
        print("[note] openpyxl not installed; xlsx skipped")
    if not a.no_heatmaps:
        hj = [
            (
                summ,
                kind,
                fam,
                b,
                a.tol,
                str(out / "figures" / f"heatmap_{kind}_{fam}_bin_{b}.png"),
            )
            for kind in ("delta", "conv", "gap")
            for fam in a.families
            for b in a.bins
        ]
        with ProcessPoolExecutor(
            max_workers=min(cpus, len(hj)), mp_context=mp.get_context("spawn")
        ) as pool:
            done = [r for r in pool.map(heat_task, hj) if r]
        print(f"[heatmaps] {len(done)} figure(s) in {out / 'figures'}")
    print("[done]")


if __name__ == "__main__":
    main()
