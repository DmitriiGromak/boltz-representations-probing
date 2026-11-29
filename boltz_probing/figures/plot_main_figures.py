#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPLIT_ORDER = ["similar_both", "seq_novel_but_struct_hit", "novel_both"]
SPLIT_LABEL = {
    "similar_both": "Homologous",
    "seq_novel_but_struct_hit": "Remote-Fold",
    "novel_both": "Novel-Fold",
}

BIN_ORDER = ["0-7", "7-12", "12+", "all"]
BIN_LABEL = {
    "0-7": "Short-range",
    "7-12": "Medium-range",
    "12+": "Long-range",
    "all": "All",
    "n/a": "All",
}
BIN_COLORS = {
    "0-7": "#1f77b4",
    "7-12": "#ff7f0e",
    "12+": "#2ca02c",
    "all": "#222222",
}

ANALYSIS_ORDER = [
    "aligned",
    "seq_position_only",
    "single_concat",
    "single_repr",
    "geom_baseline",
    "aligned+geom",
    "oracle_baseline",
    "frame_oracle",
    "aligned+oracle",
    "aligned+frame_oracle",
]
ANALYSIS_LABEL = {
    "aligned": r"Pair rep. ($z_{ij}$)",
    "seq_position_only": "Seq. + Sep.",
    "single_concat": r"Single rep. ($s_i, s_j$)",
    "single_repr": r"Single rep. ($s_i$)",
    "geom_baseline": r"$B_1$ (Seq. + Dist.)",
    "aligned+geom": r"$z_{ij} + B_1$",
    "oracle_baseline": r"$B_2$ ($B_1$ + Frame)",
    "frame_oracle": r"$B_2$ ($B_1$ + Frame)",
    "aligned+oracle": r"$z_{ij} + B_2$",
    "aligned+frame_oracle": r"$z_{ij} + B_2$",
}
ANALYSIS_COLOR = {
    "aligned": "#1f77b4",
    "seq_position_only": "#ff7f0e",
    "single_concat": "#2ca02c",
    "single_repr": "#2ca02c",
    "geom_baseline": "#ff7f0e",
    "aligned+geom": "#2ca02c",
    "oracle_baseline": "#d62728",
    "frame_oracle": "#d62728",
    "aligned+oracle": "#9467bd",
    "aligned+frame_oracle": "#9467bd",
}

POINT_ORDER = ["msa", "embed", "p0_l31", "p0_end", "p1_l31"]
POINT_LABEL = {
    "msa": "MSA input",
    "embed": "Embedder output",
    "p0_l31": "Recycle 0 mid (L31)",
    "p0_end": "Recycle 0 end (L63)",
    "p1_l31": "Recycle 1 mid (L31)",
}
POINT_COLOR = {
    "msa": "#1f77b4",
    "embed": "#ff7f0e",
    "p0_l31": "#2ca02c",
    "p0_end": "#d62728",
    "p1_l31": "#9467bd",
}

# (legend label, injection point, alpha, color, linestyle, draw CI band)
NOISE_COMPACT_SEL = [
    ("MSA shuffle, $\\alpha=1.0$", "msa", 1.0, "#d62728", "-", True),
    ("MSA shuffle, $\\alpha=0.5$", "msa", 0.5, "#d62728", "--", False),
    (
        "Gaussian, $\\alpha=1.0$ (Recycle 0 mid, L31)",
        "p0_l31",
        1.0,
        "#1f77b4",
        "-",
        True,
    ),
    (
        "Gaussian, $\\alpha=1.0$ (Recycle 1 mid, L31)",
        "p1_l31",
        1.0,
        "#7fb3d5",
        "-",
        True,
    ),
]

METRIC_YLABEL = {
    "pr_auc": "PR-AUC",
    "rmse": r"RMSE ($\mathrm{\AA}$)",
    "r2": r"$R^2$",
    "pearson_r": "Pearson $r$",
    "nll_bits": "NLL (bits)",
    "top1_hit": "Top-1 Hit Rate",
}

DUN_STYLE = {
    "dun_map": ("#555555", "--", "Dunbrack MAP"),
    "dun_mix_med": ("#111111", "-", "Dunbrack Med."),
}

CELL_RE = re.compile(
    r"^pt-(?P<point>.+?)_(?P<mode>gaussian|mean|shuffle|col_shuffle|row_drop)_a(?P<alpha>[0-9.]+)_d(?P<draw>\d+)$"
)


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "figure.dpi": 150,
        }
    )


def detect_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def read_ci_or_results(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        keep_default_na=False,
        na_values=["", "nan", "NaN"],
        dtype={
            "split": str,
            "source_split": str,
            "target_split": str,
            "analysis": str,
            "split_strategy": str,
            "target": str,
            "seqsep_bin": str,
            "metric": str,
            "stat": str,
            "agg": str,
        },
    )
    df["seqsep_bin"] = df["seqsep_bin"].fillna("n/a")
    if "target_split" not in df.columns and "split" in df.columns:
        df["target_split"] = df["split"]
    if "estimate" not in df.columns and "value" in df.columns:
        df["estimate"] = pd.to_numeric(df["value"], errors="coerce")
        df["ci_lo"] = np.nan
        df["ci_hi"] = np.nan
        df["stat"] = (
            df["agg"].replace({"point": "macro_mean", "mean": "macro_mean"})
            if "agg" in df.columns
            else "macro_mean"
        )
    for c in ("recycle", "layer", "estimate", "ci_lo", "ci_hi"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def get_coords(df: pd.DataFrame):
    pts = sorted({(int(r), int(l)) for r, l in zip(df["recycle"], df["layer"])})
    pos = {p: i for i, p in enumerate(pts)}
    labels = [str(l) for _, l in pts]
    borders, centers, cursor = [], [], 0
    for rc in sorted({r for r, _ in pts}):
        cnt = sum(1 for r, _ in pts if r == rc)
        centers.append((cursor + (cnt - 1) / 2.0, rc))
        cursor += cnt
        if cursor < len(pts):
            borders.append(cursor - 0.5)
    return pts, pos, labels, borders, centers


def decorate_ax(ax, borders, centers, labels, show_recycle: bool, show_xlabel: bool):
    for b in borders:
        ax.axvline(b, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    if show_recycle:
        for c, rc in centers:
            ax.text(
                c,
                1.03,
                f"Recycle {rc}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
                color="#444444",
            )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    if show_xlabel:
        ax.set_xlabel("Pairformer Layer")


def save_pub_fig(fig, out_base: Path, handles: dict, ncol: int = 4):
    """Save publication figure with no suptitle and dynamically spaced bottom legend."""
    w, h = fig.get_size_inches()
    n_items = len(handles)
    n_rows = math.ceil(n_items / max(1, ncol)) if n_items else 0
    extra_in = 0.28 * n_rows + (0.14 if n_rows else 0.0)
    new_h = h + extra_in
    fig.set_size_inches(w, new_h)
    bottom = (extra_in + 0.08) / new_h if n_rows else 0.02

    if handles:
        fig.legend(
            list(handles.values()),
            list(handles.keys()),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=min(ncol, n_items),
            frameon=False,
            handlelength=2.0,
            columnspacing=1.3,
            labelspacing=0.4,
        )
    fig.tight_layout(rect=[0.0, bottom, 1.0, 0.99])
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06
    )
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return str(out_base.with_suffix(".png"))


def band(ax, x, lo, hi, color, alpha=0.16):
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=alpha, linewidth=0)


def metric_label(target: str, metric: str) -> str:
    if metric == "mae":
        return r"MAE ($\mathrm{\AA}$)" if target.endswith("dsc") else "MAE (deg)"
    return METRIC_YLABEL.get(metric, metric)


def _draw_baseline_row(
    axes_row,
    df,
    no_msa_df,
    rand_df,
    target,
    metric,
    bin_key,
    splits,
    pos,
    labels,
    borders,
    centers,
    show_top: bool,
    show_bottom: bool,
    handles: dict,
    panel_tag: str | None = None,
    ylabel_override: str | None = None,
):
    sub = df[
        (df["target"] == target)
        & (df["metric"] == metric)
        & (df["seqsep_bin"] == bin_key)
    ].copy()
    if (sub["stat"] == "macro_mean").any():
        sub = sub[sub["stat"] == "macro_mean"]
    analyses = [a for a in ANALYSIS_ORDER if a in set(sub["analysis"])]
    sub["x"] = [pos[(int(r), int(l))] for r, l in zip(sub["recycle"], sub["layer"])]

    for si, sp in enumerate(splits):
        ax = axes_row[si]
        cell = sub[sub["target_split"] == sp]
        for an in analyses:
            line = cell[cell["analysis"] == an].sort_values("x")
            if line.empty:
                continue
            col = ANALYSIS_COLOR.get(an, "#333333")
            lab = ANALYSIS_LABEL.get(an, an)
            band(
                ax,
                line["x"].to_numpy(),
                line["ci_lo"].to_numpy(),
                line["ci_hi"].to_numpy(),
                col,
            )
            (h,) = ax.plot(
                line["x"],
                line["estimate"],
                "-o",
                color=col,
                markersize=3.0,
                linewidth=1.4,
                label=lab,
            )
            handles.setdefault(lab, h)
        if rand_df is not None:
            for ran in ("aligned", "single_concat", "single_repr"):
                ex = rand_df[
                    (rand_df["target"] == target)
                    & (rand_df["metric"] == metric)
                    & (rand_df["seqsep_bin"] == bin_key)
                    & (rand_df["target_split"] == sp)
                    & (rand_df["analysis"] == ran)
                ].copy()
                if (ex["stat"] == "macro_mean").any():
                    ex = ex[ex["stat"] == "macro_mean"]
                if ex.empty:
                    continue
                ex = ex[
                    ex.apply(
                        lambda r: (int(r["recycle"]), int(r["layer"])) in pos, axis=1
                    )
                ]
                ex["x"] = [
                    pos[(int(r), int(l))] for r, l in zip(ex["recycle"], ex["layer"])
                ]
                ex = ex.drop_duplicates("x").sort_values("x")
                col = ANALYSIS_COLOR[ran]
                rlab = f"{ANALYSIS_LABEL[ran]} (Random)"
                band(
                    ax,
                    ex["x"].to_numpy(),
                    ex["ci_lo"].to_numpy(),
                    ex["ci_hi"].to_numpy(),
                    col,
                    alpha=0.10,
                )
                (h,) = ax.plot(
                    ex["x"],
                    ex["estimate"],
                    linestyle="--",
                    marker="o",
                    color=col,
                    alpha=0.65,
                    markersize=2.6,
                    linewidth=1.2,
                    label=rlab,
                )
                handles.setdefault(rlab, h)
        if no_msa_df is not None:
            ex = no_msa_df[
                (no_msa_df["target"] == target)
                & (no_msa_df["metric"] == metric)
                & (no_msa_df["seqsep_bin"] == bin_key)
                & (no_msa_df["target_split"] == sp)
                & (no_msa_df["analysis"] == "aligned")
            ].copy()
            if (ex["stat"] == "macro_mean").any():
                ex = ex[ex["stat"] == "macro_mean"]
            if not ex.empty:
                ex = ex[
                    ex.apply(
                        lambda r: (int(r["recycle"]), int(r["layer"])) in pos, axis=1
                    )
                ]
                ex["x"] = [
                    pos[(int(r), int(l))] for r, l in zip(ex["recycle"], ex["layer"])
                ]
                ex = ex.drop_duplicates("x").sort_values("x")
                nlab = r"Pair rep. ($z_{ij}$, No MSA)"
                band(
                    ax,
                    ex["x"].to_numpy(),
                    ex["ci_lo"].to_numpy(),
                    ex["ci_hi"].to_numpy(),
                    "#9467bd",
                    alpha=0.12,
                )
                (h,) = ax.plot(
                    ex["x"],
                    ex["estimate"],
                    linestyle=":",
                    marker="s",
                    color="#9467bd",
                    markersize=2.8,
                    linewidth=1.5,
                    label=nlab,
                )
                handles.setdefault(nlab, h)
        if show_top:
            ax.set_title(SPLIT_LABEL.get(sp, sp), pad=18)
        decorate_ax(
            ax, borders, centers, labels, show_recycle=show_top, show_xlabel=show_bottom
        )
        if si == 0:
            ax.set_ylabel(ylabel_override or metric_label(target, metric))
            if panel_tag:
                ax.text(
                    -0.12,
                    1.04,
                    panel_tag,
                    transform=ax.transAxes,
                    fontsize=11,
                    fontweight="bold",
                    va="bottom",
                    ha="left",
                )


def plot_fig1_combined(df, no_msa_df, rand_df, bin_key: str, out_base: Path) -> str:
    """Combined 2-row x 3-col Figure 1: (a) C-alpha contact PR-AUC, (b) Min heavy-atom dist RMSE."""
    apply_pub_style()
    sub0 = df[
        (df["target"] == "contact")
        & (df["metric"] == "pr_auc")
        & (df["seqsep_bin"] == bin_key)
    ]
    splits = [s for s in SPLIT_ORDER if s in set(sub0["target_split"])]
    if sub0.empty or not splits:
        return f"[skip] {out_base.name} (no rows)"
    pts, pos, labels, borders, centers = get_coords(sub0)

    fig, axes = plt.subplots(
        2, len(splits), figsize=(4.2 * len(splits), 5.4), sharex=True, squeeze=False
    )
    for ri in range(2):
        for si in range(1, len(splits)):
            axes[ri, si].sharey(axes[ri, 0])
            axes[ri, si].tick_params(labelleft=False)
    handles = {}
    _draw_baseline_row(
        axes[0],
        df,
        no_msa_df,
        rand_df,
        "contact",
        "pr_auc",
        bin_key,
        splits,
        pos,
        labels,
        borders,
        centers,
        show_top=True,
        show_bottom=False,
        handles=handles,
        panel_tag="a",
        ylabel_override=r"C$\alpha$ Contact PR-AUC",
    )
    _draw_baseline_row(
        axes[1],
        df,
        no_msa_df,
        rand_df,
        "min_atom_distance",
        "rmse",
        bin_key,
        splits,
        pos,
        labels,
        borders,
        centers,
        show_top=False,
        show_bottom=True,
        handles=handles,
        panel_tag="b",
        ylabel_override=r"Min. Heavy-Atom RMSE ($\mathrm{\AA}$)",
    )
    return save_pub_fig(fig, out_base, handles, ncol=3)


def plot_cv_by_bin(df: pd.DataFrame, target: str, metric: str, out_base: Path) -> str:
    apply_pub_style()
    sub = df[
        (df["target"] == target)
        & (df["metric"] == metric)
        & (df["analysis"] == "aligned")
    ].copy()
    if (sub["stat"] == "macro_mean").any():
        sub = sub[sub["stat"] == "macro_mean"]
    splits = [s for s in SPLIT_ORDER if s in set(sub["target_split"])]
    if sub.empty or not splits:
        return f"[skip] {out_base.name} (no rows)"
    bins = [b for b in BIN_ORDER if b in set(sub["seqsep_bin"])] or ["n/a"]
    pts, pos, labels, borders, centers = get_coords(sub)
    sub["x"] = [pos[(int(r), int(l))] for r, l in zip(sub["recycle"], sub["layer"])]

    fig, axes = plt.subplots(
        1, len(splits), figsize=(4.2 * len(splits), 3.1), sharey=True, squeeze=False
    )
    handles = {}
    for si, sp in enumerate(splits):
        ax = axes[0, si]
        cell = sub[sub["target_split"] == sp]
        for b in bins:
            line = cell[cell["seqsep_bin"] == b].sort_values("x")
            if line.empty:
                continue
            col = BIN_COLORS.get(b, "#1f77b4")
            lab = BIN_LABEL.get(b, b)
            band(
                ax,
                line["x"].to_numpy(),
                line["ci_lo"].to_numpy(),
                line["ci_hi"].to_numpy(),
                col,
            )
            (h,) = ax.plot(
                line["x"],
                line["estimate"],
                "-o",
                color=col,
                markersize=3.0,
                linewidth=1.4,
                label=lab,
            )
            handles.setdefault(lab, h)
        ax.set_title(SPLIT_LABEL.get(sp, sp), pad=18)
        decorate_ax(ax, borders, centers, labels, show_recycle=True, show_xlabel=True)
        if si == 0:
            ax.set_ylabel(metric_label(target, metric))
    return save_pub_fig(fig, out_base, handles, ncol=4)


def plot_cv_baselines(
    df, no_msa_df, rand_df, target: str, metric: str, bin_key: str, out_base: Path
) -> str:
    apply_pub_style()
    sub0 = df[
        (df["target"] == target)
        & (df["metric"] == metric)
        & (df["seqsep_bin"] == bin_key)
    ]
    splits = [s for s in SPLIT_ORDER if s in set(sub0["target_split"])]
    if sub0.empty or not splits:
        return f"[skip] {out_base.name} (no rows)"
    pts, pos, labels, borders, centers = get_coords(sub0)

    fig, axes = plt.subplots(
        1, len(splits), figsize=(4.2 * len(splits), 3.1), sharey=True, squeeze=False
    )
    handles = {}
    _draw_baseline_row(
        axes[0],
        df,
        no_msa_df,
        rand_df,
        target,
        metric,
        bin_key,
        splits,
        pos,
        labels,
        borders,
        centers,
        show_top=True,
        show_bottom=True,
        handles=handles,
    )
    return save_pub_fig(fig, out_base, handles, ncol=3)


def plot_orient_panel(
    df_lin, df_mlp, dun, target: str, bin_key: str, out_base: Path
) -> str:
    apply_pub_style()
    runs = [("Linear", "-", "o", df_lin)]
    if df_mlp is not None:
        runs.append(("MLP", "--", "s", df_mlp))
    sub0 = df_lin[(df_lin["target"] == target) & (df_lin["seqsep_bin"] == bin_key)]
    splits = [s for s in SPLIT_ORDER if s in set(sub0["target_split"])]
    if sub0.empty or not splits:
        return f"[skip] {out_base.name} (no rows)"
    pts, pos, labels, borders, centers = get_coords(sub0)

    analyses = ["aligned", "geom_baseline", "aligned+geom"]
    if target == "orient_tau":
        analyses += ["oracle_baseline", "aligned+oracle"]

    fig, axes = plt.subplots(
        1, len(splits), figsize=(4.3 * len(splits), 3.2), sharey=True, squeeze=False
    )
    handles = {}
    for si, sp in enumerate(splits):
        ax = axes[0, si]
        for rname, ls, mk, rdf in runs:
            cell = rdf[
                (rdf["target"] == target)
                & (rdf["seqsep_bin"] == bin_key)
                & (rdf["target_split"] == sp)
            ]
            if (cell["stat"] == "macro_mean").any():
                cell = cell[cell["stat"] == "macro_mean"]
            cell = cell.copy()
            cell["x"] = [
                pos[(int(r), int(l))] for r, l in zip(cell["recycle"], cell["layer"])
            ]
            for an in analyses:
                line = cell[cell["analysis"] == an].sort_values("x")
                if line.empty:
                    continue
                col = ANALYSIS_COLOR[an]
                lab = (
                    f"{ANALYSIS_LABEL[an]} ({rname})"
                    if df_mlp is not None
                    else ANALYSIS_LABEL[an]
                )
                band(
                    ax,
                    line["x"].to_numpy(),
                    line["ci_lo"].to_numpy(),
                    line["ci_hi"].to_numpy(),
                    col,
                    alpha=0.13,
                )
                (h,) = ax.plot(
                    line["x"],
                    line["estimate"],
                    linestyle=ls,
                    marker=mk,
                    color=col,
                    markersize=3.0,
                    linewidth=1.3,
                    label=lab,
                )
                handles.setdefault(lab, h)
        if dun is not None and target == "orient_tau":
            for pred, (col, ls, lab) in DUN_STYLE.items():
                r = dun[
                    (dun["split"] == sp)
                    & (dun["seqsep_bin"] == bin_key)
                    & (dun["predictor"] == pred)
                ]
                if r.empty:
                    continue
                r = r.iloc[0]
                h = ax.axhline(
                    r["mae_macro"], color=col, linestyle=ls, linewidth=1.6, label=lab
                )
                handles.setdefault(lab, h)
                if np.isfinite(r["ci_lo"]) and np.isfinite(r["ci_hi"]):
                    ax.axhspan(
                        r["ci_lo"], r["ci_hi"], color=col, alpha=0.10, linewidth=0
                    )
        ax.set_title(SPLIT_LABEL.get(sp, sp), pad=18)
        decorate_ax(ax, borders, centers, labels, show_recycle=True, show_xlabel=True)
        if si == 0:
            ax.set_ylabel(metric_label(target, "mae"))
    return save_pub_fig(fig, out_base, handles, ncol=3)


def plot_noise_panel(
    noise_df, ref_df, target: str, metric: str, bin_key: str, out_base: Path
) -> str:
    """Appendix: full alpha (rows) x split (cols) grid, one line per injection point."""
    apply_pub_style()
    sub = noise_df[
        (noise_df["target"] == target)
        & (noise_df["metric"] == metric)
        & (noise_df["seqsep_bin"] == bin_key)
    ]
    ref = ref_df[
        (ref_df["target"] == target)
        & (ref_df["metric"] == metric)
        & (ref_df["seqsep_bin"] == bin_key)
    ]
    alphas = sorted(sub["alpha"].unique())
    splits = [s for s in SPLIT_ORDER if s in set(sub["target_split"])]
    if sub.empty or not alphas or not splits:
        return f"[skip] {out_base.name} (no rows)"
    pts_order = [p for p in POINT_ORDER if p in set(sub["point"])]
    pts, pos, labels, borders, centers = get_coords(sub)

    fig, axes = plt.subplots(
        len(alphas),
        len(splits),
        figsize=(4.1 * len(splits), 2.3 * len(alphas) + 0.4),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    handles = {}
    for ri, alpha in enumerate(alphas):
        for si, sp in enumerate(splits):
            ax = axes[ri, si]
            rline = ref[ref["target_split"] == sp].copy()
            if not rline.empty:
                rline["x"] = [
                    pos[(int(r), int(l))]
                    for r, l in zip(rline["recycle"], rline["layer"])
                ]
                rline = rline.sort_values("x")
                band(
                    ax,
                    rline["x"].to_numpy(),
                    rline["ci_lo"].to_numpy(),
                    rline["ci_hi"].to_numpy(),
                    "#111111",
                    alpha=0.10,
                )
                (h,) = ax.plot(
                    rline["x"],
                    rline["estimate"],
                    color="#111111",
                    linestyle="--",
                    linewidth=1.6,
                    label="Unperturbed",
                )
                handles.setdefault("Unperturbed", h)
            cell = sub[(sub["alpha"] == alpha) & (sub["target_split"] == sp)].copy()
            cell["x"] = [
                pos[(int(r), int(l))] for r, l in zip(cell["recycle"], cell["layer"])
            ]
            for pt in pts_order:
                line = cell[cell["point"] == pt].sort_values("x")
                if line.empty:
                    continue
                col = POINT_COLOR.get(pt, "#333333")
                lab = POINT_LABEL.get(pt, pt)
                band(
                    ax,
                    line["x"].to_numpy(),
                    line["ci_lo"].to_numpy(),
                    line["ci_hi"].to_numpy(),
                    col,
                    alpha=0.14,
                )
                (h,) = ax.plot(
                    line["x"],
                    line["estimate"],
                    "-o",
                    color=col,
                    markersize=2.6,
                    linewidth=1.3,
                    label=lab,
                )
                handles.setdefault(lab, h)
            if ri == 0:
                ax.set_title(SPLIT_LABEL.get(sp, sp), pad=18)
            decorate_ax(
                ax,
                borders,
                centers,
                labels,
                show_recycle=(ri == 0),
                show_xlabel=(ri == len(alphas) - 1),
            )
            if si == 0:
                ax.set_ylabel(f"$\\alpha = {alpha:g}$\n{metric_label(target, metric)}")
    return save_pub_fig(fig, out_base, handles, ncol=3)


def _draw_noise_compact_row(
    axes_row,
    noise,
    ref,
    target,
    metric,
    bin_key,
    splits,
    pos,
    labels,
    borders,
    centers,
    show_top,
    show_bottom,
    handles,
    tag,
    ylabel,
):
    sub = noise[
        (noise["target"] == target)
        & (noise["metric"] == metric)
        & (noise["seqsep_bin"] == bin_key)
    ]
    rf = ref[
        (ref["target"] == target)
        & (ref["metric"] == metric)
        & (ref["seqsep_bin"] == bin_key)
    ]
    for si, sp in enumerate(splits):
        ax = axes_row[si]
        r = rf[rf["target_split"] == sp].copy()
        r = r[[(int(a), int(b)) in pos for a, b in zip(r["recycle"], r["layer"])]]
        if not r.empty:
            r["x"] = [pos[(int(a), int(b))] for a, b in zip(r["recycle"], r["layer"])]
            r = r.sort_values("x").drop_duplicates("x")
            band(
                ax,
                r["x"].to_numpy(),
                r["ci_lo"].to_numpy(),
                r["ci_hi"].to_numpy(),
                "#111111",
                alpha=0.08,
            )
            (h,) = ax.plot(
                r["x"],
                r["estimate"],
                color="#111111",
                linestyle=":",
                linewidth=1.6,
                label="Unperturbed",
            )
            handles.setdefault("Unperturbed", h)
        for lab, pt, alpha, col, ls, use_band in NOISE_COMPACT_SEL:
            ln = sub[
                (sub["point"] == pt)
                & np.isclose(sub["alpha"], alpha)
                & (sub["target_split"] == sp)
            ].copy()
            ln = ln[
                [(int(a), int(b)) in pos for a, b in zip(ln["recycle"], ln["layer"])]
            ]
            if ln.empty:
                continue
            ln["x"] = [
                pos[(int(a), int(b))] for a, b in zip(ln["recycle"], ln["layer"])
            ]
            ln = ln.sort_values("x").drop_duplicates("x")
            if use_band:
                band(
                    ax,
                    ln["x"].to_numpy(),
                    ln["ci_lo"].to_numpy(),
                    ln["ci_hi"].to_numpy(),
                    col,
                    alpha=0.14,
                )
            (h,) = ax.plot(
                ln["x"],
                ln["estimate"],
                linestyle=ls,
                marker="o",
                color=col,
                markersize=2.6,
                linewidth=1.4,
                label=lab,
            )
            handles.setdefault(lab, h)
        if show_top:
            ax.set_title(SPLIT_LABEL.get(sp, sp), pad=18)
        decorate_ax(
            ax, borders, centers, labels, show_recycle=show_top, show_xlabel=show_bottom
        )
        if si == 0:
            ax.set_ylabel(ylabel)
            ax.text(
                -0.12,
                1.04,
                tag,
                transform=ax.transAxes,
                fontsize=11,
                fontweight="bold",
                va="bottom",
                ha="left",
            )


def plot_noise_compact(ncv, rcv, nor, ror, bin_key: str, out_base: Path) -> str:
    """Main-text perturbation figure: (a) min heavy-atom contact PR-AUC, (b) side-chain tau MAE."""
    apply_pub_style()
    s0 = ncv[
        (ncv["target"] == "min_atom_contact")
        & (ncv["metric"] == "pr_auc")
        & (ncv["seqsep_bin"] == bin_key)
    ]
    splits = [s for s in SPLIT_ORDER if s in set(s0["target_split"])]
    if s0.empty or not splits or nor is None or nor.empty:
        return f"[skip] {out_base.name} (no rows)"
    for lab, pt, alpha, *_ in NOISE_COMPACT_SEL:
        if s0[(s0["point"] == pt) & np.isclose(s0["alpha"], alpha)].empty:
            print(
                f"[warning] compact noise figure: no cv rows for point={pt} alpha={alpha:g}",
                flush=True,
            )
    pts, pos, labels, borders, centers = get_coords(s0)
    fig, axes = plt.subplots(
        2, len(splits), figsize=(4.2 * len(splits), 5.4), sharex=True, squeeze=False
    )
    for ri in range(2):
        for si in range(1, len(splits)):
            axes[ri, si].sharey(axes[ri, 0])
            axes[ri, si].tick_params(labelleft=False)
    handles = {}
    _draw_noise_compact_row(
        axes[0],
        ncv,
        rcv,
        "min_atom_contact",
        "pr_auc",
        bin_key,
        splits,
        pos,
        labels,
        borders,
        centers,
        True,
        False,
        handles,
        "a",
        "Heavy-atom contact\nPR-AUC",
    )
    _draw_noise_compact_row(
        axes[1],
        nor,
        ror,
        "orient_tau",
        "mae",
        bin_key,
        splits,
        pos,
        labels,
        borders,
        centers,
        False,
        True,
        handles,
        "b",
        r"Side-chain $\tau$" + "\nMAE (deg)",
    )
    return save_pub_fig(fig, out_base, handles, ncol=3)


def run_job(job):
    kind, args = job
    return {
        "fig1_comb": plot_fig1_combined,
        "cv_bin": plot_cv_by_bin,
        "cv_base": plot_cv_baselines,
        "orient": plot_orient_panel,
        "noise": plot_noise_panel,
        "noise_compact": plot_noise_compact,
    }[kind](*args)


def load_noise_cis(noise_root: Path, ci_name: str) -> pd.DataFrame:
    frames = []
    if not noise_root.exists():
        return pd.DataFrame()
    for cell_dir in sorted(noise_root.iterdir()):
        m = CELL_RE.match(cell_dir.name) if cell_dir.is_dir() else None
        if not m:
            continue
        ci_path = cell_dir / ci_name
        if not ci_path.exists():
            continue
        df = read_ci_or_results(ci_path)
        df = df[(df["analysis"] == "aligned") & (df["stat"] == "macro_mean")].copy()
        df["point"] = m.group("point")
        df["mode"] = m.group("mode")
        df["alpha"] = float(m.group("alpha"))
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.groupby(
        [
            "point",
            "mode",
            "alpha",
            "target_split",
            "target",
            "metric",
            "seqsep_bin",
            "recycle",
            "layer",
        ],
        as_index=False,
    )[["estimate", "ci_lo", "ci_hi"]].mean()


def main():
    ap = argparse.ArgumentParser(
        description="Render the main and appendix figures as PDF and PNG.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--dunbrack-csv", type=Path, default=None)
    ap.add_argument("--orient-mlp-ci", type=Path, default=None)
    ap.add_argument("--no-msa-csv", type=Path, default=None)
    ap.add_argument("--random-csv", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("paper_figures"))
    ap.add_argument(
        "--cpus",
        type=int,
        default=None,
        help="worker processes (default: all available)",
    )
    a = ap.parse_args()

    cpus = max(1, a.cpus or detect_cpus())
    res_dir = a.exp_dir / "results"
    noise_dir = a.exp_dir / "results_noise_points"
    no_msa_df = (
        read_ci_or_results(a.no_msa_csv)
        if (a.no_msa_csv and a.no_msa_csv.exists())
        else None
    )
    rand_df = (
        read_ci_or_results(a.random_csv)
        if (a.random_csv and a.random_csv.exists())
        else None
    )
    jobs = []

    cv_path = res_dir / "probe_ci.csv"
    if cv_path.exists():
        cv = read_ci_or_results(cv_path)
        cv = cv[cv["split_strategy"] == "cv"]
        jobs.append(
            (
                "fig1_comb",
                (
                    cv,
                    no_msa_df,
                    rand_df,
                    "12+",
                    a.out_dir
                    / "fig1_pair_geometry"
                    / "fig1_contact_and_min_atom_dist_12+",
                ),
            )
        )
        for tg, mt in (
            ("contact", "pr_auc"),
            ("min_atom_contact", "pr_auc"),
            ("distance", "rmse"),
            ("min_atom_distance", "rmse"),
        ):
            if tg in set(cv["target"]):
                jobs.append(
                    (
                        "cv_bin",
                        (
                            cv,
                            tg,
                            mt,
                            a.out_dir / "fig1_pair_geometry" / f"{tg}_{mt}_by_bin",
                        ),
                    )
                )
                for b in ("all", "0-7", "7-12", "12+"):
                    jobs.append(
                        (
                            "cv_base",
                            (
                                cv,
                                no_msa_df,
                                rand_df,
                                tg,
                                mt,
                                b,
                                a.out_dir
                                / "appendix"
                                / "pair_geometry"
                                / f"{tg}_{mt}_baselines_{b}",
                            ),
                        )
                    )

    odf = None
    orient_path = next(
        (
            p
            for p in (res_dir / "probe_orient_ci.csv", res_dir / "orient_ci.csv")
            if p.exists()
        ),
        None,
    )
    if orient_path:
        odf = read_ci_or_results(orient_path)
        mdf = (
            read_ci_or_results(a.orient_mlp_ci)
            if (a.orient_mlp_ci and a.orient_mlp_ci.exists())
            else None
        )
        dun = (
            pd.read_csv(a.dunbrack_csv)
            if (a.dunbrack_csv and a.dunbrack_csv.exists())
            else None
        )
        if dun is not None and "variant" in dun.columns:
            dun = dun[dun["variant"] == "probe"]
        for tg in ("orient_omega", "orient_tau"):
            for b in ("12+", "all", "0-7", "7-12"):
                sub_dir = "fig2_orientation" if b == "12+" else "appendix/orientation"
                jobs.append(
                    (
                        "orient",
                        (odf, mdf, dun, tg, b, a.out_dir / sub_dir / f"{tg}_{b}"),
                    )
                )

    chem_path = next(
        (
            p
            for p in (res_dir / "probe_chem_ci.csv", res_dir / "chem_ci.csv")
            if p.exists()
        ),
        None,
    )
    if chem_path:
        cdf = read_ci_or_results(chem_path)
        for mt in ("nll_bits", "top1_hit"):
            jobs.append(
                (
                    "cv_bin",
                    (
                        cdf,
                        "chem_all",
                        mt,
                        a.out_dir / "fig3_chemical_modes" / f"chem_all_{mt}_by_bin",
                    ),
                )
            )
            for b in ("12+", "all", "0-7", "7-12"):
                sub_dir = (
                    "fig3_chemical_modes" if b == "12+" else "appendix/chemical_modes"
                )
                jobs.append(
                    (
                        "cv_base",
                        (
                            cdf,
                            None,
                            None,
                            "chem_all",
                            mt,
                            b,
                            a.out_dir / sub_dir / f"chem_all_{mt}_baselines_{b}",
                        ),
                    )
                )

    if noise_dir.exists() and cv_path.exists():
        ndf_cv = load_noise_cis(noise_dir, "probe_ci.csv")
        if not ndf_cv.empty:
            ref_cv = read_ci_or_results(cv_path)
            ref_cv = ref_cv[
                (ref_cv["analysis"] == "aligned") & (ref_cv["stat"] == "macro_mean")
            ]
            for tg, mt in (("contact", "pr_auc"), ("distance", "rmse")):
                for b in ("12+", "all"):
                    jobs.append(
                        (
                            "noise",
                            (
                                ndf_cv,
                                ref_cv,
                                tg,
                                mt,
                                b,
                                a.out_dir
                                / "appendix"
                                / "noise"
                                / f"noise_{tg}_{mt}_{b}",
                            ),
                        )
                    )
            if orient_path is not None:
                ndf_or = load_noise_cis(noise_dir, orient_path.name)
                ref_or = odf[
                    (odf["analysis"] == "aligned") & (odf["stat"] == "macro_mean")
                ]
                jobs.append(
                    (
                        "noise_compact",
                        (
                            ndf_cv,
                            ref_cv,
                            ndf_or,
                            ref_or,
                            "12+",
                            a.out_dir
                            / "fig4_noise_perturbation"
                            / "noise_min_atom_contact_and_tau_alpha1_12+",
                        ),
                    )
                )
            else:
                print("[warning] no orient CI file found: compact noise figure skipped")

    t0 = time.time()
    print(
        f"[make_paper_figures] rendering {len(jobs)} figure(s) (no suptitles, PNG 300 DPI + PDF) using {cpus} CPU(s)..."
    )
    with ProcessPoolExecutor(
        max_workers=cpus, mp_context=mp.get_context("spawn")
    ) as pool:
        for f in as_completed([pool.submit(run_job, j) for j in jobs]):
            print(f"  [ok] {f.result()}")
    print(
        f"[DONE] {len(jobs)} publication figure(s) -> {a.out_dir} in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
