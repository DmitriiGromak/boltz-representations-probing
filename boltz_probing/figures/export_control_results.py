import shutil
import sys

import numpy as np
import pandas as pd

from boltz_probing.figures.export_appendix_results import (
    EXP,
    RESULTS,
    ROOT,
    SPLITS,
    SUP,
    TAB,
)
from boltz_probing.figures.plot_main_figures import (
    plot_fig1_combined,
    read_ci_or_results,
)

STAGE = EXP / "paper_final"
CROSS = STAGE / "cross_12plus"
METRICS = {
    "contact": "pr_auc",
    "min_atom_contact": "pr_auc",
    "distance": "rmse",
    "min_atom_distance": "rmse",
}
TARGET_NAMES = {
    "contact": r"C$\alpha$ contact (PR-AUC)",
    "min_atom_contact": "Heavy-atom contact (PR-AUC)",
    "distance": r"C$\alpha$ distance (RMSE)",
    "min_atom_distance": "Min. heavy-atom distance (RMSE)",
}
PAPER_POINTS = {(recycle, layer) for recycle in (0, 1) for layer in range(7, 64, 8)}


def table(path, data, caption, label, layout):
    data = data.rename(columns=SPLITS)
    path.write_text(
        "\\begin{table}[htbp]\n\\centering\\small\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        + data.to_latex(index=False, escape=False, column_format=layout)
        + "\\end{table}\n"
    )


def with_intervals(data):
    data = data.copy()
    data["value"] = data.apply(
        lambda r: f"{r.estimate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", axis=1
    )
    return data


def probe_modes(random_ci):
    clean = read_ci_or_results(RESULTS / "probe_ci.csv")
    no_msa = read_ci_or_results(RESULTS / "no_msa_cv" / "probe_ci.csv")
    data = {"Pretrained": clean, "No-MSA": no_msa}
    if random_ci is not None:
        data["Random weights"] = read_ci_or_results(random_ci)
    selected = {}
    for mode, frame in data.items():
        subset = frame.query(
            'seqsep_bin == "12+" and split_strategy == "cv" and '
            'stat == "macro_mean" and analysis == "aligned"'
        )
        subset = subset[
            subset.apply(
                lambda r: (
                    (r.recycle, r.layer) in PAPER_POINTS
                    and METRICS.get(r.target) == r.metric
                ),
                axis=1,
            )
        ].copy()
        keys = ["target", "target_split", "recycle", "layer"]
        if subset.duplicated(keys).any() or len(subset) != 4 * 3 * 16:
            raise ValueError(
                f"{mode}: unequal or incomplete coverage ({len(subset)} rows)"
            )
        selected[mode] = subset
    combined = pd.concat([frame.assign(mode=mode) for mode, frame in selected.items()])
    combined.to_csv(SUP / "pair_controls_long_range_ci.csv", index=False)
    plot_fig1_combined(
        clean[clean.split_strategy.eq("cv")],
        selected["No-MSA"],
        selected.get("Random weights"),
        "12+",
        ROOT
        / "paper_figures"
        / "fig1_pair_geometry"
        / "fig1_contact_and_min_atom_dist_12+",
    )
    last = with_intervals(combined.query("recycle == 1 and layer == 63"))
    report = last.pivot(
        index=["target", "mode"], columns="target_split", values="value"
    )
    report = report.reindex(columns=list(SPLITS)).reset_index()
    report["target"] = report.target.map(TARGET_NAMES)
    report = report.rename(columns={"target": "Target", "mode": "Trunk"})
    table(
        TAB / "representation_controls.tex",
        report,
        "Final-checkpoint long-range pair probe scores under matched structure-level CV. "
        "Brackets give 95\\% structure-bootstrap intervals.",
        "tab:rep-controls",
        "llccc",
    )
    if random_ci is not None:
        selected["Random weights"].to_csv(
            SUP / "random_weight_checkpoint_ci.csv", index=False
        )
        final = selected["Random weights"].query("recycle == 1 and layer == 63")
        bounds = {
            target: (
                final[final.target.eq(target)].estimate.min(),
                final[final.target.eq(target)].estimate.max(),
            )
            for target in ("contact", "min_atom_distance")
        }
        xmin, xmax = bounds["contact"]
        dmin, dmax = bounds["min_atom_distance"]
        (TAB / "random_control_result.tex").write_text(
            rf"At that checkpoint, random-weight pair representations give long-range C$\alpha$ contact "
            rf"PR-AUC of {xmin:.3f}--{xmax:.3f} and minimum heavy-atom distance RMSE of "
            rf"{dmin:.2f}--{dmax:.2f}\,\AA\ (Table~\ref{{tab:rep-controls}})." + "\n"
        )


def transfer():
    frame = pd.read_csv(CROSS / "transfer.csv")
    cos = pd.read_csv(CROSS / "weight_cosines.csv")
    if len(frame) != 36 or len(cos) != 36 or not np.isfinite(frame.estimate).all():
        raise ValueError("Incomplete transfer outputs")
    for name in ("transfer.csv", "weight_cosines.csv", "per_structure.csv"):
        shutil.copy2(CROSS / name, SUP / f"cross_12plus_{name}")
    pivot = with_intervals(frame).pivot(
        index=["target", "source"], columns="destination", values="value"
    )
    pivot = pivot.reindex(columns=list(SPLITS)).reset_index()
    pivot["target"] = pivot.target.map(TARGET_NAMES)
    pivot["source"] = pivot.source.map(SPLITS)
    pivot = pivot.rename(columns={"target": "Target", "source": "Source regime"})
    for (target, dest), group in frame.groupby(["target", "destination"]):
        if group.n.nunique() != 1:
            raise ValueError(f"Different denominators for {target}/{dest}")
    table(
        TAB / "cross_holdout.tex",
        pivot,
        "Long-range transfer at Recycle 1, Layer 63. Rows denote training regimes and columns denote "
        "held-out test regimes. Brackets give 95\\% structure-bootstrap intervals.",
        "tab:long-transfer",
        "llccc",
    )
    calpha = frame[frame.target.eq("contact")]
    across_source = (
        calpha.groupby("destination").estimate.agg(lambda v: v.max() - v.min()).max()
    )
    diagonal = calpha[calpha.source.eq(calpha.destination)].estimate
    cos_contact = cos[
        (cos.target == "contact") & cos.source.ne(cos.other_source)
    ].cosine
    source_effect = frame.groupby(["target", "destination"]).estimate.agg(
        lambda v: v.max() - v.min()
    )
    effects = source_effect.groupby("target").max()
    (TAB / "cross_result.tex").write_text(
        rf"At the final checkpoint, holding the destination regime fixed and varying the source regime "
        rf"changes long-range C$\alpha$ contact PR-AUC by at most {across_source:.3f}. The three within-regime "
        rf"values span {diagonal.min():.3f}--{diagonal.max():.3f}. Off-diagonal coefficient cosines "
        rf"for this target span {cos_contact.min():.3f}--{cos_contact.max():.3f} "
        r"(Appendix~\ref{app:cv}). "
        rf"The other maximum within-destination changes are {effects['min_atom_contact']:.3f} PR-AUC "
        rf"for heavy-atom contacts, {effects['distance']:.4f}\,\AA\ RMSE for C$\alpha$ distances, and "
        rf"{effects['min_atom_distance']:.3f}\,\AA\ RMSE for minimum heavy-atom distances."
        + "\n"
    )
    print(
        "Transfer C-alpha:",
        across_source,
        diagonal.min(),
        diagonal.max(),
        cos_contact.min(),
        cos_contact.max(),
    )


if __name__ == "__main__":
    if "--cross" in sys.argv:
        transfer()
    elif "--random" in sys.argv:
        probe_modes(STAGE / "random_aligned_long_range_ci.csv")
    else:
        probe_modes(None)
