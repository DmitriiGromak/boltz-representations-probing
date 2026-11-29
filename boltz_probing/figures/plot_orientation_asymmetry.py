from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from boltz_probing.figures.export_appendix_results import FIG, RESULTS, SPLITS, save


def main():
    source = pd.read_csv(RESULTS / "orient_ci.csv").query(
        'seqsep_bin == "12+" and analysis == "aligned" and stat == "macro_mean" and metric == "mae"'
    )
    fig, axes = plt.subplots(
        3, 3, figsize=(9.0, 5.5), sharex=True, sharey="row", layout="constrained"
    )
    labels = {"theta": r"$\theta$", "phi": r"$\phi$", "thsc": r"$\theta^{\rm sc}$"}
    for r, (target, label) in enumerate(labels.items()):
        for c, (split, title) in enumerate(SPLITS.items()):
            ax = axes[r, c]
            for direction, color in (("ij", "#245381"), ("ji", "#d27925")):
                key = f"orient_{target}_{direction}"
                data = source[
                    (source.target == key) & (source.split == split)
                ].sort_values(["recycle", "layer"])
                assert len(data) == 16
                x = np.arange(len(data))
                ax.plot(
                    x,
                    data.estimate,
                    marker=".",
                    linewidth=1.2,
                    color=color,
                    label=direction,
                )
                ax.fill_between(x, data.ci_lo, data.ci_hi, alpha=0.12, color=color)
            ax.axvline(7.5, color="grey", linestyle=":", linewidth=0.8)
            if c == 0:
                ax.text(
                    -0.22, 1.04, chr(97 + r), transform=ax.transAxes, fontweight="bold"
                )
                ax.set_ylabel(label + " MAE (deg)")
            if r == 0:
                ax.set_title(title)
            if r == 2:
                ax.set(
                    xticks=[0, 3, 7, 8, 11, 15],
                    xticklabels=["7", "31", "63", "7", "31", "63"],
                    xlabel="Layer (Recycle 0 / Recycle 1)",
                )
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, ncols=2, frameon=False, loc="outside lower center")
    save(fig, FIG / "orientation_directional_long_range.pdf")


if __name__ == "__main__":
    main()
