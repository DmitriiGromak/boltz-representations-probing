from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from boltz_probing.figures.export_appendix_results import (
    EXP,
    FIG,
    RESULTS,
    ROOT,
    SPLITS,
    SUP,
    save,
)
from boltz_probing.figures.plot_main_figures import ANALYSIS_COLOR, BIN_COLORS

POINTS = {(r, l): 8 * r + i for r in range(2) for i, l in enumerate(range(7, 64, 8))}
STYLE = {
    "aligned": ("Pair representation", ANALYSIS_COLOR["aligned"]),
    "geom_baseline": (r"$B_1$", ANALYSIS_COLOR["geom_baseline"]),
    "aligned+geom": (r"$[z_{ij}, B_1]$", ANALYSIS_COLOR["aligned+geom"]),
}
BINS = {"0-7": "Short", "7-12": "Medium", "12+": "Long", "all": "All"}


def grid(name, data, panels, series, key):
    fig, axes = plt.subplots(
        len(panels),
        3,
        figsize=(9.0, 1.48 * len(panels) + 1.15),
        sharex=True,
        sharey="row",
        layout="constrained",
    )
    for row, (target, metric, label) in enumerate(panels):
        for col, (split, title) in enumerate(SPLITS.items()):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(title, fontsize=11)
            if col == 0:
                ax.set_ylabel(label, fontsize=9)
                ax.text(
                    -0.22,
                    1.04,
                    chr(97 + row),
                    transform=ax.transAxes,
                    fontweight="bold",
                    fontsize=12,
                )
            selected = data[
                (data.target == target)
                & (data.metric == metric)
                & (data.split == split)
            ]
            for value, (legend, color) in series.items():
                points = selected[selected[key] == value].copy()
                points["x"] = [
                    POINTS.get((r, l), np.nan)
                    for r, l in zip(points.recycle, points.layer)
                ]
                points = points.dropna(subset=["x"]).sort_values("x")
                if len(points) != 16 or points.x.nunique() != 16:
                    raise ValueError((name, split, target, value, len(points)))
                x = points.x.to_numpy()
                ax.plot(
                    x,
                    points.estimate,
                    color=color,
                    linewidth=1.35,
                    marker=".",
                    markersize=3,
                )
                ax.fill_between(
                    x, points.ci_lo, points.ci_hi, color=color, alpha=0.12, linewidth=0
                )
            ax.axvline(7.5, color="#888888", linestyle=":", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if row == len(panels) - 1:
                ax.set(
                    xticks=[0, 3, 7, 8, 11, 15],
                    xticklabels=["7", "31", "63", "7", "31", "63"],
                    xlabel="Layer (Recycle 0 / Recycle 1)",
                )
    fig.legend(
        handles=[Line2D([0], [0], color=c, label=l) for l, c in series.values()],
        loc="outside lower center",
        ncols=len(series),
        frameon=False,
    )
    save(fig, FIG / f"{name}.pdf")


def main():
    clean = pd.read_csv(SUP / "pair_geometry_checkpoint_ci.csv").query(
        'analysis=="aligned" and stat=="macro_mean" and split_strategy=="cv"'
    )
    grid(
        "pair_geometry_shared_legend",
        clean,
        [
            ("contact", "pr_auc", "Cα contact\nPR-AUC"),
            ("min_atom_contact", "pr_auc", "Heavy-atom contact\nPR-AUC"),
            ("distance", "rmse", "Cα distance\nRMSE (Å)"),
            ("min_atom_distance", "rmse", "Min. heavy-atom\ndistance RMSE (Å)"),
        ],
        {k: (v, BIN_COLORS[k]) for k, v in BINS.items()},
        "seqsep_bin",
    )
    orientation = pd.read_csv(SUP / "orientation_linear_checkpoint_ci.csv").query(
        'seqsep_bin=="12+" and stat=="macro_mean"'
    )
    grid(
        "backbone_orientation_shared_legend",
        orientation,
        [
            ("orient_theta_ij", "mae", r"$\theta_{ij}$ MAE (°)"),
            ("orient_theta_ji", "mae", r"$\theta_{ji}$ MAE (°)"),
            ("orient_phi_ij", "mae", r"$\phi_{ij}$ MAE (°)"),
            ("orient_phi_ji", "mae", r"$\phi_{ji}$ MAE (°)"),
        ],
        STYLE,
        "analysis",
    )
    grid(
        "sidechain_orientation_shared_legend",
        orientation,
        [
            ("orient_dsc", "mae", r"$d_{\rm sc}$ MAE (Å)"),
            ("orient_thsc_ij", "mae", r"$\theta^{\rm sc}_{ij}$ MAE (°)"),
            ("orient_thsc_ji", "mae", r"$\theta^{\rm sc}_{ji}$ MAE (°)"),
        ],
        STYLE,
        "analysis",
    )
    controls = pd.read_csv(SUP / "pair_controls_long_range_ci.csv")
    random = controls[controls["mode"].eq("Random weights")].copy()
    baseline = (
        pd.read_csv(SUP / "pair_geometry_checkpoint_ci.csv")
        .query(
            'seqsep_bin=="12+" and analysis=="seq_position_only" and stat=="macro_mean" and split_strategy=="cv"'
        )
        .assign(mode="Seq.+Sep.")
    )
    panels = [
        ("contact", "pr_auc", "Cα contact\nPR-AUC"),
        ("min_atom_distance", "rmse", "Min. heavy-atom\ndistance RMSE (Å)"),
    ]
    grid(
        "random_weights_detail",
        pd.concat([random, baseline]),
        panels,
        {
            "Random weights": ("Random weights", "#6b4c90"),
            "Seq.+Sep.": ("Sequence + separation", "#535353"),
        },
        "mode",
    )
    summary = (
        random.groupby(["target", "split"]).estimate.agg(["min", "max"]).reset_index()
    )
    summary.to_csv(SUP / "random_weight_checkpoint_ranges.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
