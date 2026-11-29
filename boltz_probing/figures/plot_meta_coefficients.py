#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

BETAS = ["beta_0", "beta_1", "beta_2", "beta_3", "beta_4", "beta_5"]
LABELS = [
    "Intercept",
    "TM-score",
    "Global identity",
    "log(Neff)",
    "Modeled length",
    "Resolution",
]
FIELDS = ["coefficient", "se_hc3", "p_hc3_normal", "q_bh", "ci95_low", "ci95_high"]


def csv_input(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path, keep_default_na=False, na_values=["", "nan", "NaN", "null"]
    )


def bin_order(items) -> list[str]:
    def key(label):
        label = str(label)
        if label == "all":
            return (-1, 0, label)
        if label == "n/a":
            return (2, 0, label)
        match = re.match(r"^(\d+)(?:-|\+)", label)
        return (0, int(match.group(1)), label) if match else (1, 0, label)

    return sorted(map(str, items), key=key)


def safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    values = np.asarray(pvals, dtype=float)
    result = np.full(values.size, np.nan)
    good = np.flatnonzero(np.isfinite(values) & (values >= 0) & (values <= 1))
    if not good.size:
        return result
    sorted_ids = good[np.argsort(values[good])]
    count = len(sorted_ids)
    adjusted = np.minimum.accumulate(
        (values[sorted_ids] * count / np.arange(1, count + 1))[::-1]
    )[::-1]
    result[sorted_ids] = np.minimum(adjusted, 1)
    return result


def p_string(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return f"{value:.1e}" if value < 0.0001 else f"{value:.3g}"


def make_one(job: tuple) -> tuple[str, int]:
    target, metric, coefficients, diagnostics, out_dir, recycle, layer, analysis = job
    bins = bin_order(set(coefficients["seqsep_bin"]) | set(diagnostics["seqsep_bin"]))
    idx = pd.Index(BETAS, name="coefficient")
    cols = pd.Index(bins, name="seqsep_bin")
    matrices = {f: pd.DataFrame(np.nan, index=idx, columns=cols) for f in FIELDS}
    for row in coefficients.itertuples(index=False):
        for field in FIELDS:
            matrices[field].loc[row.beta, row.seqsep_bin] = getattr(row, field)
    stem = f"{safe(target)}__{safe(metric)}"
    for field, matrix in matrices.items():
        suffix = "coefficients" if field == "coefficient" else field
        matrix.to_csv(out_dir / f"{stem}__{suffix}.csv")
    stats = diagnostics.set_index("seqsep_bin").reindex(bins)[
        ["n_total", "n_used", "meta_r2", "adjusted_meta_r2", "status"]
    ]
    stats.index.name = "seqsep_bin"
    stats.to_csv(out_dir / f"{stem}__model_stats.csv")

    raw = matrices["coefficient"].to_numpy(float)
    colors = np.ma.masked_all(raw.shape, dtype=float)
    for i, values in enumerate(raw):
        good = np.isfinite(values)
        if good.sum() == 1:
            colors[i, good] = 0.5
        elif good.sum() > 1:
            low, high = values[good].min(), values[good].max()
            colors[i, good] = (
                (values[good] - low) / (high - low)
                if high > low
                else np.full(good.sum(), 0.5)
            )
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#dedede")

    # Keep the colorbar in its own column to align the heatmap with the table rows.
    fig = plt.figure(figsize=(max(8.5, 1.8 * len(bins) + 3.7), 8.5))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.52, 6, 1.2],
        width_ratios=[24, 0.65],
        hspace=0.015,
        wspace=0.08,
    )
    ax = fig.add_subplot(grid[1, 0])
    header = fig.add_subplot(grid[0, 0], sharex=ax)
    footer = fig.add_subplot(grid[2, 0], sharex=ax)
    cax = fig.add_subplot(grid[1, 1])
    fig.add_subplot(grid[0, 1]).axis("off")
    fig.add_subplot(grid[2, 1]).axis("off")

    im = ax.imshow(colors, cmap=cmap, norm=Normalize(0, 1), aspect="auto")
    fig.colorbar(im, cax=cax, label="Relative value within each beta row (min→max)")
    ax.set_xlim(-0.5, len(bins) - 0.5)
    ax.set_ylim(len(BETAS) - 0.5, -0.5)
    ax.set_yticks(
        np.arange(len(BETAS)), [f"{b}: {label}" for b, label in zip(BETAS, LABELS)]
    )
    ax.set_xticks([])
    ax.set_ylabel("Regression coefficient")
    ax.set_xticks(np.arange(-0.5, len(bins), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(BETAS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)

    pval = matrices["p_hc3_normal"].to_numpy(float)
    qval = matrices["q_bh"].to_numpy(float)
    se = matrices["se_hc3"].to_numpy(float)
    for i in range(len(BETAS)):
        for j in range(len(bins)):
            if not np.isfinite(raw[i, j]):
                ax.text(
                    j,
                    i,
                    "no fit",
                    ha="center",
                    va="center",
                    color="#555555",
                    fontsize=8,
                )
                continue
            text = f"{raw[i, j]:.3g} ± {se[i, j]:.2g}\np={p_string(pval[i, j])}"
            if i:
                text += f"; q={p_string(qval[i, j])}"
            fg = "white" if colors[i, j] < 0.16 or colors[i, j] > 0.89 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color=fg)

    for panel in (header, footer):
        panel.set_xlim(-0.5, len(bins) - 0.5)
        panel.set_ylim(0, 1)
        panel.set_xticks([])
        panel.set_yticks([])
        panel.spines[["left", "right", "top"]].set_visible(False)
    header.set_facecolor("#f0f0f0")
    header.spines["bottom"].set_linewidth(1.2)
    for j, label in enumerate(bins):
        header.text(
            j, 0.5, label, ha="center", va="center", fontsize=10, fontweight="bold"
        )
        if j:
            header.axvline(j - 0.5, color="white", linewidth=1.2)
    footer.spines["bottom"].set_visible(False)
    for j, label in enumerate(bins):
        row = stats.loc[label]
        if row["status"] == "ok":
            text = (
                f"n={int(row['n_used'])}/{int(row['n_total'])}\n"
                f"R²={row['meta_r2']:.3g}; adj={row['adjusted_meta_r2']:.3g}"
            )
        else:
            count = (
                f"n={int(row['n_used'])}/{int(row['n_total'])}"
                if pd.notna(row["n_used"])
                else ""
            )
            text = f"NO FIT\n{count}"
        footer.text(j, 0.55, text, ha="center", va="center", fontsize=8)
    fig.suptitle(
        f"{target} / {metric} | recycle={recycle}, layer={layer}, {analysis}\n"
        "Raw estimate ± HC3 SE; p = coefficient test, q = exploratory BH across slopes",
        fontsize=11,
        y=0.98,
    )
    fig.subplots_adjust(top=0.87, bottom=0.045, left=0.22, right=0.92)
    fig.savefig(out_dir / f"{stem}__heatmap.png", dpi=180)
    plt.close(fig)
    return stem, len(bins)


def main():
    p = argparse.ArgumentParser(
        description=(
            "Plot HC3 coefficient estimates and diagnostics by sequence-separation bin.\n"
            "\n"
            "Colors are scaled within each coefficient row. The displayed BH\n"
            "adjustment covers finite slope tests across targets, metrics, and bins\n"
            "for the selected analysis and checkpoint. Intercepts are excluded.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--coefficients-csv", type=Path, required=True)
    p.add_argument(
        "--diagnostics-csv",
        type=Path,
        help="Defaults to meta_diagnostics.csv beside coefficients CSV",
    )
    p.add_argument("--out-dir", type=Path, default=Path("coefficient_plots"))
    p.add_argument("--analysis", default="aligned")
    p.add_argument("--recycle", type=int)
    p.add_argument("--layer", type=int)
    p.add_argument("--cpus", type=int, default=1)
    a = p.parse_args()
    if a.cpus < 1 or (a.recycle is None) != (a.layer is None):
        p.error("--cpus must be >=1; pass both --recycle and --layer")
    diagnostics_path = a.diagnostics_csv or a.coefficients_csv.with_name(
        "meta_diagnostics.csv"
    )
    if not diagnostics_path.exists():
        p.error(f"Missing diagnostics CSV: {diagnostics_path}")
    coef = csv_input(a.coefficients_csv)
    diag = csv_input(diagnostics_path)
    req_coef = {
        "target",
        "metric",
        "analysis",
        "seqsep_bin",
        "recycle",
        "layer",
        "beta",
        "coefficient",
        "se_hc3",
        "p_hc3_normal",
        "ci95_low",
        "ci95_high",
        "n_used",
    }
    req_diag = {
        "target",
        "metric",
        "analysis",
        "seqsep_bin",
        "recycle",
        "layer",
        "status",
        "n_total",
        "n_used",
        "meta_r2",
    }
    if req_coef - set(coef) or req_diag - set(diag):
        p.error(
            f"Missing columns: coefficients={sorted(req_coef - set(coef))}, "
            f"diagnostics={sorted(req_diag - set(diag))}"
        )
    for frame in (coef, diag):
        for field in ["recycle", "layer", "n_used"]:
            frame[field] = pd.to_numeric(frame[field], errors="coerce")
    for field in ["coefficient", "se_hc3", "p_hc3_normal", "ci95_low", "ci95_high"]:
        coef[field] = pd.to_numeric(coef[field], errors="coerce")
    for field in ["n_total", "meta_r2"]:
        diag[field] = pd.to_numeric(diag[field], errors="coerce")
    coef = coef[coef["analysis"] == a.analysis].copy()
    diag = diag[diag["analysis"] == a.analysis].copy()
    if diag.empty:
        p.error("No diagnostics for selected analysis")
    if a.recycle is None:
        last = (
            diag[["recycle", "layer"]]
            .drop_duplicates()
            .sort_values(["recycle", "layer"])
            .iloc[-1]
        )
        recycle, layer = int(last["recycle"]), int(last["layer"])
    else:
        recycle, layer = a.recycle, a.layer
    coef = coef[(coef["recycle"] == recycle) & (coef["layer"] == layer)].copy()
    diag = diag[(diag["recycle"] == recycle) & (diag["layer"] == layer)].copy()
    if diag.empty:
        p.error("No diagnostics for selected checkpoint")
    key_cols = ["target", "metric", "analysis", "seqsep_bin", "recycle", "layer"]
    for frame, keys in [(coef, key_cols + ["beta"]), (diag, key_cols)]:
        if frame.duplicated(keys).any():
            raise ValueError(
                f"Duplicate keys: {frame.loc[frame.duplicated(keys), keys].head().to_dict('records')}"
            )
    if set(coef["beta"]) - set(BETAS):
        raise ValueError("Unexpected beta labels in coefficients")
    if not set(map(tuple, coef[key_cols].itertuples(index=False, name=None))).issubset(
        set(map(tuple, diag[key_cols].itertuples(index=False, name=None)))
    ):
        raise ValueError("Some coefficients lack matching diagnostics")
    coef["q_bh"] = np.nan
    slope = coef["beta"].isin(BETAS[1:])
    coef.loc[slope, "q_bh"] = bh_adjust(coef.loc[slope, "p_hc3_normal"].to_numpy(float))
    diag["adjusted_meta_r2"] = np.where(
        (diag["status"] == "ok") & (diag["n_used"] > 6),
        1 - (1 - diag["meta_r2"]) * (diag["n_used"] - 1) / (diag["n_used"] - 6),
        np.nan,
    )
    a.out_dir.mkdir(parents=True, exist_ok=True)
    coef.to_csv(a.out_dir / "model_tests_with_fdr.csv", index=False)
    diag.to_csv(a.out_dir / "all_model_stats.csv", index=False)
    jobs = []
    for (target, metric), sub in diag.groupby(["target", "metric"], sort=True):
        group = coef[(coef["target"] == target) & (coef["metric"] == metric)]
        jobs.append(
            (
                target,
                metric,
                group.copy(),
                sub.copy(),
                a.out_dir,
                recycle,
                layer,
                a.analysis,
            )
        )
    if a.cpus == 1:
        results = [make_one(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=a.cpus) as executor:
            results = list(executor.map(make_one, jobs))
    print(
        f"Wrote {len(results)} aligned-header plots/tables at recycle={recycle}, layer={layer} "
        f"to {a.out_dir}. BH family: {int((slope & np.isfinite(coef['p_hc3_normal'])).sum())} "
        "finite slope tests."
    )


if __name__ == "__main__":
    main()
