from pathlib import Path

import numpy as np
import pandas as pd

from boltz_probing.figures.export_appendix_results import (
    BINS,
    EXP,
    RESULTS,
    ROOT,
    SUP,
    TAB,
)
from boltz_probing.figures.plot_meta_coefficients import bh_adjust

SOURCES = {
    "meta_cv": ("contact", "min_atom_contact", "distance", "min_atom_distance"),
    "meta_orient": ("orient_omega", "orient_tau"),
    "meta_chem": ("chem_all",),
    "meta_chem_top1": ("chem_all",),
}
TARGETS = {
    ("contact", "pr_auc"): r"C$\alpha$ contact (PR-AUC)",
    ("min_atom_contact", "pr_auc"): "Heavy-atom contact (PR-AUC)",
    ("distance", "rmse"): r"C$\alpha$ distance (RMSE, \AA)",
    ("min_atom_distance", "rmse"): r"Min.\ heavy-atom distance (RMSE, \AA)",
    ("orient_omega", "mae"): r"Backbone $\omega$ (MAE, deg)",
    ("orient_tau", "mae"): r"Side-chain $\tau$ (MAE, deg)",
    ("chem_all", "nll_bits"): "Atom-type contacts (NLL, bits)",
    ("chem_all", "top1_hit"): "Atom-type contacts (Top-1 hit)",
}
PREDICTORS = {
    "struct_tmscore": "TM-score",
    "best_seq_identity": "Seq. identity",
    "log_neff": r"$\ln N_{\mathrm{eff}}$",
    "length": "Length",
    "resolution": "Resolution",
}


def format_coef(coef, q):
    stars = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""
    return f"{coef:+.3g}" + (f"$^{{{stars}}}$" if stars else "")


def write_summary(coefs, bins, caption, label, base):
    rows = []
    for (target, metric), name in TARGETS.items():
        for b in bins:
            scores = coefs.query(
                "target == @target and metric == @metric and seqsep_bin == @b"
            ).set_index("predictor")
            if len(scores) != 6:
                raise ValueError(
                    f"{target}/{metric}/{b}: expected six coefficients, got {len(scores)}"
                )
            first = scores.iloc[0]
            row = {"Target (metric)": name}
            if len(bins) > 1:
                row["Bin"] = BINS[b]
            row.update(
                {r"$N$": int(first.n_used), r"Meta $R^2$": f"{first.meta_r2:.3f}"}
            )
            for predictor, header in PREDICTORS.items():
                row[header] = format_coef(
                    scores.at[predictor, "coefficient"],
                    scores.at[predictor, "paper_q_bh"],
                )
            rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(base.with_suffix(".csv"), index=False)
    col_format = ("ll" if len(bins) > 1 else "l") + "r" * 7
    tex = data.to_latex(index=False, escape=False, column_format=col_format)
    float_type, placement = ("table*", "t") if len(bins) == 1 else ("table", "!htbp")
    base.with_suffix(".tex").write_text(
        f"\\begin{{{float_type}}}[{placement}]\n\\centering\\footnotesize\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        "\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n"
        + tex
        + f"}}\n\\end{{{float_type}}}\n"
    )


def main():
    pieces = []
    for directory, targets in SOURCES.items():
        path = RESULTS / directory / "model_tests_with_fdr.csv"
        if not path.exists():
            path = path.with_name("meta_coefficients.csv")
        data = pd.read_csv(path)
        data = data.query(
            'recycle == 1 and layer == 63 and analysis == "aligned" and status == "ok"'
        )
        data = data[
            data.target.isin(targets)
            & data.apply(lambda r: (r.target, r.metric) in TARGETS, axis=1)
        ]
        data["source"] = directory
        pieces.append(data)
    coefs = pd.concat(pieces, ignore_index=True)
    keys = ["target", "metric", "seqsep_bin", "predictor"]
    if coefs.duplicated(keys).any():
        raise ValueError(
            coefs.loc[coefs.duplicated(keys, keep=False), keys + ["source"]].to_string(
                index=False
            )
        )
    slopes = coefs.predictor.isin(PREDICTORS)
    if slopes.sum() != len(TARGETS) * len(BINS) * len(PREDICTORS):
        raise ValueError("Unexpected multiplicity family size")
    coefs["paper_q_bh"] = np.nan
    coefs.loc[slopes, "paper_q_bh"] = bh_adjust(
        coefs.loc[slopes, "p_hc3_normal"].to_numpy(float)
    )
    coefs.to_csv(SUP / "paper_meta_regressions.csv", index=False)
    note = r" HC3 SEs and full coefficients appear in the supplement. Stars denote BH-adjusted $q<0.05$, $0.01$, and $0.001$, respectively."
    write_summary(
        coefs,
        ["12+"],
        r"Structure-level OLS at Recycle 1, Layer 63 for long-range pairs." + note,
        "tab:meta_regression_r1_l63",
        ROOT / "paper_tables" / "table5_meta_regression_r1_l63",
    )
    write_summary(
        coefs,
        list(BINS),
        r"Structure-level OLS across sequence-separation bins at Recycle 1, Layer 63."
        + note,
        "tab:meta_regression_all_bins",
        TAB / "tableA4_meta_regression_all_bins",
    )
    show = coefs[(coefs.seqsep_bin == "12+") & slopes]
    print(
        show[
            [
                "target",
                "metric",
                "min_test_rows",
                "predictor",
                "coefficient",
                "paper_q_bh",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
