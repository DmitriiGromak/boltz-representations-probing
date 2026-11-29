from pathlib import Path

import numpy as np
import pandas as pd

from boltz_probing.figures.export_appendix_results import (
    BINS,
    EXP,
    RESULTS,
    ROOT,
    SITES,
    SPLITS,
    SUP,
    TAB,
    table,
)

TARGET_LABELS = {
    "distance": r"C$\alpha$ distance",
    "min_atom_distance": "Minimum heavy-atom distance",
}
KEY = ["split", "structure_id", "target", "seqsep_bin"]


def load_final(path, targets, metric):
    pieces = []
    cols = KEY + ["metric", "analysis", "recycle", "layer", "value", "n", "fold"]
    for chunk in pd.read_csv(path, usecols=cols, chunksize=400_000, low_memory=False):
        rows = chunk[
            (chunk.recycle == 1)
            & (chunk.layer == 63)
            & chunk.analysis.eq("aligned")
            & chunk.target.isin(targets)
            & chunk.metric.isin(metric)
        ]
        pieces.append(rows[KEY + ["metric", "fold", "value", "n"]])
    result = pd.concat(pieces, ignore_index=True)
    if result.empty or result.duplicated(KEY + ["metric"]).any():
        raise ValueError(f"{path}: missing results or duplicate structure rows")
    return result


def compare():
    inputs = {
        "native": RESULTS / "probe_cv_both.csv",
        "No-MSA": RESULTS / "no_msa_cv" / "probe_cv_by_structure.csv",
        "relaxed": RESULTS / "probe_results_relaxed_cv_by_structure.csv",
    }
    random = EXP / "results_random_cv" / "random_weights"
    if (EXP / "paper_final" / "random_bootstrap_verified").exists():
        inputs["random"] = random / "probe_cv_by_structure.csv"
    points = EXP / "results_noise_points"
    inputs.update(
        {
            f"noise_{p.name}": p / "probe_cv_by_structure.csv"
            for p in points.iterdir()
            if p.is_dir()
            and (p / "probe_cv_by_structure.csv").exists()
            and p.name.startswith("pt-")
        }
    )
    outputs, paired = [], []
    clean = load_final(inputs.pop("native"), TARGET_LABELS, ["rmse"])
    for name, path in inputs.items():
        other = load_final(path, TARGET_LABELS, ["rmse"])
        check = clean.merge(
            other,
            on=KEY + ["metric"],
            how="outer",
            suffixes=("_native", "_mode"),
            indicator=True,
        )
        for (split, target, bin_name), rows in check.groupby(
            ["split", "target", "seqsep_bin"]
        ):
            shared = rows[rows._merge.eq("both")]
            score = shared[
                np.isfinite(shared.value_native) & np.isfinite(shared.value_mode)
            ]
            outputs.append(
                dict(
                    mode=name,
                    split=split,
                    target=target,
                    bin=bin_name,
                    shared_structures=len(shared),
                    only_native=rows._merge.eq("left_only").sum(),
                    only_mode=rows._merge.eq("right_only").sum(),
                    different_folds=shared.fold_native.ne(shared.fold_mode).sum(),
                    different_pair_counts=shared.n_native.ne(shared.n_mode).sum(),
                )
            )
            if name == "relaxed" and bin_name in ("all", "12+"):
                paired.append(
                    dict(
                        split=split,
                        target=target,
                        bin=bin_name,
                        shared_structures=len(score),
                        native_rmse=score.value_native.mean(),
                        relaxed_rmse=score.value_mode.mean(),
                    )
                )
    out = pd.DataFrame(outputs)
    out.to_csv(SUP / "distance_final_checkpoint_support_by_mode.csv", index=False)
    print(
        out.groupby("mode")[
            ["only_native", "only_mode", "different_folds", "different_pair_counts"]
        ].sum(),
        flush=True,
    )
    paired = pd.DataFrame(paired)
    paired.to_csv(SUP / "relaxed_distance_common_structures.csv", index=False)
    displayed = paired.assign(
        Regime=paired.split.map(SPLITS),
        Target=paired.target.map(TARGET_LABELS),
        Bin=paired.bin.map(BINS),
        N=paired.shared_structures,
        Native=paired.native_rmse.map("{:.3f}".format),
        Relaxed=paired.relaxed_rmse.map("{:.3f}".format),
    )
    tex = displayed[["Regime", "Target", "Bin", "N", "Native", "Relaxed"]].to_latex(
        index=False, escape=False, column_format="lllrrr"
    )
    (TAB / "relaxed_comparison.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\\small\n"
        "\\caption{Final-checkpoint macro RMSE (\\AA) for native and relaxed labels on shared "
        "structures with finite scores in both runs. Pair eligibility is evaluated separately in each run.}\n"
        "\\label{tab:relaxed-comparison}\n" + tex + "\\end{table}\n"
    )


def perturbation_tables():
    for family, target, metric, suffix, label, title in (
        (
            "probe",
            "contact",
            "pr_auc",
            ROOT / "paper_tables" / "table4_perturbation_recovery_r1_l63",
            "tab:perturbation_recovery_r1_l63",
            r"C$\alpha$ contact PR-AUC",
        ),
        (
            "orient",
            "orient_tau",
            "mae",
            TAB / "tableA3_perturbation_tau_r1_l63",
            "tab:perturbation_tau_r1_l63",
            r"side-chain $\tau$ MAE (degrees)",
        ),
    ):
        data = pd.read_csv(SUP / f"noise_{family}_checkpoint_ci.csv").query(
            'recycle == 1 and layer == 63 and seqsep_bin == "12+" and target == @target and metric == @metric'
        )
        data = data[(data.alpha > 0) | (data.point == "embed")].copy()
        data["site"] = data.point.map(SITES).where(data.alpha.gt(0), "Unperturbed")
        data["value"] = data.apply(
            lambda r: f"{r.estimate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", axis=1
        )
        order = ["Unperturbed", *SITES.values()]
        report = data.pivot(
            index=["site", "alpha"], columns="target_split", values="value"
        )
        report = report.reset_index()
        report["order"] = report.site.map(order.index)
        report = report.sort_values(["order", "alpha"]).rename(
            columns={"site": "Site", "alpha": r"$\alpha$", **SPLITS}
        )
        report = report[["Site", r"$\alpha$", *SPLITS.values()]]
        report.to_csv(suffix.with_suffix(".csv"), index=False)
        suffix.with_suffix(".tex").write_text(
            "\\begin{table}[htbp]\n\\centering\\small\n"
            f"\\caption{{Final-checkpoint long-range {title} under targeted perturbation. Brackets give 95\\% structure-bootstrap intervals.}}\n"
            f"\\label{{{label}}}\n"
            + report.to_latex(index=False, escape=False, column_format="lcccc")
            + "\\end{table}\n"
        )


if __name__ == "__main__":
    perturbation_tables()
    compare()
