#!/usr/bin/env python3
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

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

POINT_ORDER = ["msa", "embed", "p0_l31", "p0_end", "p1_l31"]
POINT_LABEL = {
    "msa": "MSA input",
    "embed": "Embedder output",
    "p0_l31": "Recycle 0 mid (L31)",
    "p0_end": "Recycle 0 end (L63)",
    "p1_l31": "Recycle 1 mid (L31)",
}

CELL_RE = re.compile(
    r"^pt-(?P<point>.+?)_(?P<mode>gaussian|mean|shuffle|col_shuffle|row_drop)_a(?P<alpha>[0-9.]+)_d(?P<draw>\d+)$"
)


def detect_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def read_ci(path: Path) -> pd.DataFrame:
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
        },
    )
    df["seqsep_bin"] = df["seqsep_bin"].fillna("n/a")
    if "target_split" not in df.columns and "split" in df.columns:
        df["target_split"] = df["split"]
    for c in ("recycle", "layer", "estimate", "ci_lo", "ci_hi"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fmt_ci(est: float, lo: float, hi: float, nd: int = 3) -> str:
    if not np.isfinite(est):
        return "--"
    if np.isfinite(lo) and np.isfinite(hi):
        return f"{est:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
    return f"{est:.{nd}f}"


def pick_cell(
    df: pd.DataFrame | None,
    split: str,
    target: str,
    metric: str,
    analysis: str,
    bin_key: str = "all",
    recycle: int = 1,
    layer: int = 63,
    nd: int = 3,
) -> str:
    if df is None or df.empty:
        return "--"
    sub = df[
        (df["target_split"] == split)
        & (df["target"] == target)
        & (df["metric"] == metric)
        & (df["analysis"] == analysis)
        & (df["recycle"] == recycle)
        & (df["layer"] == layer)
    ]
    if bin_key in set(sub["seqsep_bin"]):
        sub = sub[sub["seqsep_bin"] == bin_key]
    elif "n/a" in set(sub["seqsep_bin"]):
        sub = sub[sub["seqsep_bin"] == "n/a"]
    if (sub["stat"] == "macro_mean").any():
        sub = sub[sub["stat"] == "macro_mean"]
    if sub.empty:
        return "--"
    r = sub.iloc[0]
    return fmt_ci(float(r["estimate"]), float(r["ci_lo"]), float(r["ci_hi"]), nd=nd)


def write_latex_table(
    df: pd.DataFrame,
    out_base: Path,
    caption: str,
    label: str,
    col_fmt: str | None = None,
) -> str:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_base.with_suffix(".csv"), index=False)
    if col_fmt is None:
        col_fmt = "l" + "c" * (len(df.columns) - 1)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
        " & ".join(df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row.values) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    out_base.with_suffix(".tex").write_text("\n".join(lines) + "\n")
    return str(out_base.with_suffix(".tex"))


def build_table1(exp_dir: Path, out_dir: Path) -> str:
    sf_path = next(
        (
            p
            for p in (
                exp_dir / "results" / "meta_cv" / "structure_features.csv",
                exp_dir / "results" / "meta" / "structure_features.csv",
            )
            if p.exists()
        ),
        None,
    )
    if sf_path is None:
        return "[skip] table1_dataset_summary (structure_features.csv not found)"
    df = pd.read_csv(sf_path)
    split_col = next(
        (c for c in ("tested_on", "split", "target_split") if c in df.columns), None
    )
    if split_col is None:
        return f"[skip] table1_dataset_summary (no split column in {sf_path.name})"
    rows = []
    for sp in SPLIT_ORDER:
        sub = df[df[split_col] == sp]
        if sub.empty:
            continue
        r = {"Novelty Regime": SPLIT_LABEL[sp], r"$N$": str(len(sub))}
        for col, name, nd in (
            ("length", "Length (aa)", 0),
            ("resolution", r"Resolution (\AA)", 2),
            ("neff", r"MSA $N_{\text{eff}}$", 0),
            ("msa_depth", "MSA Depth", 0),
        ):
            if col in sub.columns:
                v = pd.to_numeric(sub[col], errors="coerce").dropna()
                if len(v):
                    q25, q50, q75 = np.percentile(v, [25, 50, 75])
                    r[name] = f"{q50:.{nd}f} [{q25:.{nd}f}, {q75:.{nd}f}]"
                else:
                    r[name] = "--"
        rows.append(r)
    return write_latex_table(
        pd.DataFrame(rows),
        out_dir / "table1_dataset_summary",
        caption="Dataset summary across the three structural novelty regimes. Values report median [25th--75th percentile] across structures.",
        label="tab:dataset_summary",
    )


def _build_pair_geom(
    exp_dir: Path,
    no_msa_csv: Path | None,
    random_csv: Path | None,
    out_base: Path,
    bins: list[str],
    caption: str,
    label: str,
) -> str:
    cv_path = exp_dir / "results" / "probe_ci.csv"
    if not cv_path.exists():
        return f"[skip] {out_base.name} (probe_ci.csv not found)"
    cv = read_ci(cv_path)
    cv = cv[cv["split_strategy"] == "cv"]
    no_msa = read_ci(no_msa_csv) if (no_msa_csv and no_msa_csv.exists()) else None
    rand = read_ci(random_csv) if (random_csv and random_csv.exists()) else None

    specs = [
        ("contact", "pr_auc", r"C$\alpha$ Contact (PR-AUC)", 3),
        ("min_atom_contact", "pr_auc", "Heavy-Atom Contact (PR-AUC)", 3),
        ("distance", "rmse", r"C$\alpha$ Distance (RMSE, \AA)", 2),
        ("min_atom_distance", "rmse", r"Min Heavy-Atom Dist. (RMSE, \AA)", 2),
        ("atom_contact_count", "pearson_r", r"Residue Contact Count ($r$)", 3),
    ]
    rows = []
    for tg, mt, tname, nd in specs:
        single_an = (
            "single_repr" if tg in ("burial", "atom_contact_count") else "single_concat"
        )
        use_bins = ["all"] if tg == "atom_contact_count" else bins
        for bkey in use_bins:
            for plab, src, an in (
                (r"Pair rep. ($z_{ij}$)", cv, "aligned"),
                ("Seq. + Sep.", cv, "seq_position_only"),
                ("Single rep.", cv, single_an),
                (r"No MSA ($z_{ij}$)", no_msa, "aligned"),
                (r"Random weights ($z_{ij}$)", rand, "aligned"),
            ):
                if src is None:
                    continue
                vals = [
                    pick_cell(src, sp, tg, mt, an, bin_key=bkey, nd=nd)
                    for sp in SPLIT_ORDER
                ]
                if all(v == "--" for v in vals):
                    continue
                row = {"Target": tname}
                if len(bins) > 1:
                    row["Bin"] = BIN_LABEL.get(bkey, bkey)
                row["Probe"] = plab
                for sp, v in zip(SPLIT_ORDER, vals):
                    row[SPLIT_LABEL[sp]] = v
                rows.append(row)
    col_fmt = "lllccc" if len(bins) > 1 else "llccc"
    return write_latex_table(
        pd.DataFrame(rows), out_base, caption=caption, label=label, col_fmt=col_fmt
    )


def build_table2(
    exp_dir: Path, no_msa_csv: Path | None, random_csv: Path | None, out_dir: Path
) -> str:
    return _build_pair_geom(
        exp_dir,
        no_msa_csv,
        random_csv,
        out_dir / "table2_pair_geometry_r1_l63",
        ["12+"],
        caption=r"Final-layer (Recycle 1, Layer 63) long-range ($|i-j| \ge 12$) 5-fold CV probe performance with 95\% bootstrap CIs over structures.",
        label="tab:pair_geometry_r1_l63",
    )


def build_table2_app(
    exp_dir: Path, no_msa_csv: Path | None, random_csv: Path | None, out_dir: Path
) -> str:
    return _build_pair_geom(
        exp_dir,
        no_msa_csv,
        random_csv,
        out_dir / "table2_appendix_all_bins_r1_l63",
        BIN_ORDER,
        caption=r"Final-layer (Recycle 1, Layer 63) 5-fold CV pair-geometry probe performance across all sequence-separation bins (95\% bootstrap CIs).",
        label="tab:pair_geometry_all_bins",
    )


def _build_orient_chem(
    exp_dir: Path,
    orient_mlp_ci: Path | None,
    dunbrack_csv: Path | None,
    out_base: Path,
    bins: list[str],
    caption: str,
    label: str,
) -> str:
    res = exp_dir / "results"
    opath = next(
        (p for p in (res / "probe_orient_ci.csv", res / "orient_ci.csv") if p.exists()),
        None,
    )
    cpath = next(
        (p for p in (res / "probe_chem_ci.csv", res / "chem_ci.csv") if p.exists()),
        None,
    )
    if opath is None and cpath is None:
        return f"[skip] {out_base.name} (no orient/chem CI CSVs)"
    odf = read_ci(opath) if opath else None
    mdf = read_ci(orient_mlp_ci) if (orient_mlp_ci and orient_mlp_ci.exists()) else None
    cdf = read_ci(cpath) if cpath else None
    dun = (
        pd.read_csv(dunbrack_csv) if (dunbrack_csv and dunbrack_csv.exists()) else None
    )
    if dun is not None and "variant" in dun.columns:
        dun = dun[dun["variant"] == "probe"]

    rows = []
    if odf is not None:
        an_map = {
            "geom_baseline": r"$B_1$",
            "oracle_baseline": r"$B_2$",
            "aligned": r"$z_{ij}$",
            "aligned+geom": r"$z_{ij}+B_1$",
            "aligned+oracle": r"$z_{ij}+B_2$",
        }
        for tg, tname, analyses in (
            (
                "orient_omega",
                r"Backbone $\omega$ (MAE, deg)",
                ["geom_baseline", "aligned", "aligned+geom"],
            ),
            (
                "orient_tau",
                r"Side-Chain $\tau$ (MAE, deg)",
                ["geom_baseline", "oracle_baseline", "aligned", "aligned+oracle"],
            ),
        ):
            for bkey in bins:
                if tg == "orient_tau" and dun is not None:
                    for pred, plab in (
                        ("dun_map", "Dunbrack MAP"),
                        ("dun_mix_med", "Dunbrack Med."),
                    ):
                        row = {"Target": tname}
                        if len(bins) > 1:
                            row["Bin"] = BIN_LABEL.get(bkey, bkey)
                        row["Model"] = plab
                        for sp in SPLIT_ORDER:
                            r = dun[
                                (dun["split"] == sp)
                                & (dun["seqsep_bin"] == bkey)
                                & (dun["predictor"] == pred)
                            ]
                            row[SPLIT_LABEL[sp]] = (
                                fmt_ci(
                                    float(r.iloc[0]["mae_macro"]),
                                    float(r.iloc[0]["ci_lo"]),
                                    float(r.iloc[0]["ci_hi"]),
                                    nd=2,
                                )
                                if not r.empty
                                else "--"
                            )
                        rows.append(row)
                for an in analyses:
                    for mname, src in (("Linear", odf), ("MLP", mdf)):
                        if src is None:
                            continue
                        vals = [
                            pick_cell(src, sp, tg, "mae", an, bin_key=bkey, nd=2)
                            for sp in SPLIT_ORDER
                        ]
                        if all(v == "--" for v in vals):
                            continue
                        row = {"Target": tname}
                        if len(bins) > 1:
                            row["Bin"] = BIN_LABEL.get(bkey, bkey)
                        row["Model"] = f"{an_map[an]} ({mname})"
                        for sp, v in zip(SPLIT_ORDER, vals):
                            row[SPLIT_LABEL[sp]] = v
                        rows.append(row)
    if cdf is not None:
        an_map = {
            "geom_baseline": r"$B_1$",
            "oracle_baseline": r"$B_2$",
            "frame_oracle": r"$B_2$",
            "aligned": r"$z_{ij}$",
            "aligned+oracle": r"$z_{ij}+B_2$",
            "aligned+frame_oracle": r"$z_{ij}+B_2$",
        }
        present = [
            a
            for a in (
                "geom_baseline",
                "oracle_baseline",
                "frame_oracle",
                "aligned",
                "aligned+oracle",
                "aligned+frame_oracle",
            )
            if a in set(cdf["analysis"])
        ]
        for mt, mtitle in (
            ("nll_bits", "Atom-Pair Chemistry (NLL, bits)"),
            ("top1_hit", "Atom-Pair Chemistry (Top-1 Hit)"),
        ):
            for bkey in bins:
                for an in present:
                    vals = [
                        pick_cell(cdf, sp, "chem_all", mt, an, bin_key=bkey, nd=3)
                        for sp in SPLIT_ORDER
                    ]
                    if all(v == "--" for v in vals):
                        continue
                    row = {"Target": mtitle}
                    if len(bins) > 1:
                        row["Bin"] = BIN_LABEL.get(bkey, bkey)
                    row["Model"] = an_map[an]
                    for sp, v in zip(SPLIT_ORDER, vals):
                        row[SPLIT_LABEL[sp]] = v
                    rows.append(row)
    col_fmt = "lllccc" if len(bins) > 1 else "llccc"
    return write_latex_table(
        pd.DataFrame(rows), out_base, caption=caption, label=label, col_fmt=col_fmt
    )


def build_table3(
    exp_dir: Path, orient_mlp_ci: Path | None, dunbrack_csv: Path | None, out_dir: Path
) -> str:
    return _build_orient_chem(
        exp_dir,
        orient_mlp_ci,
        dunbrack_csv,
        out_dir / "table3_orient_chem_r1_l63",
        ["12+"],
        caption=r"Final-layer (Recycle 1, Layer 63) long-range ($|i-j| \ge 12$) orientation and 64-class atom-pair chemistry probing beyond geometric baselines (95\% bootstrap CIs).",
        label="tab:orient_chem_r1_l63",
    )


def build_table3_app(
    exp_dir: Path, orient_mlp_ci: Path | None, dunbrack_csv: Path | None, out_dir: Path
) -> str:
    return _build_orient_chem(
        exp_dir,
        orient_mlp_ci,
        dunbrack_csv,
        out_dir / "table3_appendix_all_bins_r1_l63",
        BIN_ORDER,
        caption=r"Final-layer (Recycle 1, Layer 63) orientation and 64-class atom-pair chemistry probing across all sequence-separation bins (95\% bootstrap CIs).",
        label="tab:orient_chem_all_bins",
    )


def _build_perturbation(
    exp_dir: Path,
    out_base: Path,
    ci_name: str,
    ref_candidates: list[Path],
    target: str,
    metric: str,
    nd: int,
    caption: str,
    label: str,
) -> str:
    noise_root = exp_dir / "results_noise_points"
    ref_path = next((p for p in ref_candidates if p.exists()), None)
    if not noise_root.exists() or ref_path is None:
        return f"[skip] {out_base.name} (noise dir or reference CI not found)"
    ref = read_ci(ref_path)
    if "split_strategy" in ref.columns and (ref["split_strategy"] == "cv").any():
        ref = ref[ref["split_strategy"] == "cv"]
    ref = ref[ref["analysis"] == "aligned"]
    frames = []
    for cell in sorted(noise_root.iterdir()):
        m = CELL_RE.match(cell.name) if cell.is_dir() else None
        if not m:
            continue
        ci_p = cell / ci_name
        if not ci_p.exists():
            continue
        d = read_ci(ci_p)
        d = d[
            (d["analysis"] == "aligned")
            & (d["recycle"] == 1)
            & (d["layer"] == 63)
            & (d["target"] == target)
            & (d["metric"] == metric)
            & (d["seqsep_bin"] == "12+")
        ].copy()
        if (d["stat"] == "macro_mean").any():
            d = d[d["stat"] == "macro_mean"]
        d["point"] = m.group("point")
        d["alpha"] = float(m.group("alpha"))
        frames.append(d)
    if not frames:
        return f"[skip] {out_base.name} (no noise {ci_name} rows found)"
    ndf = pd.concat(frames, ignore_index=True)
    ndf = ndf.groupby(["point", "alpha", "target_split"], as_index=False)[
        ["estimate", "ci_lo", "ci_hi"]
    ].mean()

    rows = []
    unp = {"Perturbation Site": "Unperturbed", r"$\alpha$": "0"}
    for sp in SPLIT_ORDER:
        unp[SPLIT_LABEL[sp]] = pick_cell(
            ref, sp, target, metric, "aligned", bin_key="12+", nd=nd
        )
    rows.append(unp)
    for pt in POINT_ORDER:
        sub_pt = ndf[ndf["point"] == pt]
        for al in sorted(sub_pt["alpha"].unique()):
            row = {"Perturbation Site": POINT_LABEL.get(pt, pt), r"$\alpha$": f"{al:g}"}
            for sp in SPLIT_ORDER:
                r = sub_pt[(sub_pt["alpha"] == al) & (sub_pt["target_split"] == sp)]
                row[SPLIT_LABEL[sp]] = (
                    fmt_ci(
                        float(r.iloc[0]["estimate"]),
                        float(r.iloc[0]["ci_lo"]),
                        float(r.iloc[0]["ci_hi"]),
                        nd=nd,
                    )
                    if not r.empty
                    else "--"
                )
            rows.append(row)
    return write_latex_table(
        pd.DataFrame(rows), out_base, caption=caption, label=label, col_fmt="lcccc"
    )


def build_table4(exp_dir: Path, out_dir: Path) -> str:
    return _build_perturbation(
        exp_dir,
        out_dir / "table4_perturbation_recovery_r1_l63",
        "probe_ci.csv",
        [exp_dir / "results" / "probe_ci.csv"],
        "contact",
        "pr_auc",
        3,
        caption=r"Final-layer (Recycle 1, Layer 63) long-range ($|i-j| \ge 12$) C$\alpha$ contact PR-AUC under targeted noise perturbations (95\% bootstrap CIs).",
        label="tab:perturbation_recovery_r1_l63",
    )


def build_table4_tau(exp_dir: Path, out_dir: Path) -> str:
    return _build_perturbation(
        exp_dir,
        out_dir / "table4_appendix_tau_perturbation_r1_l63",
        "orient_ci.csv",
        [
            exp_dir / "results" / "probe_orient_ci.csv",
            exp_dir / "results" / "orient_ci.csv",
        ],
        "orient_tau",
        "mae",
        2,
        caption=r"Final-layer (Recycle 1, Layer 63) long-range ($|i-j| \ge 12$) side-chain torsion $\tau$ MAE (deg) under targeted noise perturbations (95\% bootstrap CIs).",
        label="tab:tau_perturbation_recovery_r1_l63",
    )


def _sig_stars(q: float) -> str:
    if not np.isfinite(q):
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


def _build_meta(
    exp_dir: Path,
    out_base: Path,
    bins: list[str],
    include_contact_count: bool,
    caption: str,
    label: str,
) -> str:
    cv_specs = [
        ("contact", ("pr_auc",), r"C$\alpha$ Contact (PR-AUC)"),
        ("min_atom_contact", ("pr_auc",), "Heavy-Atom Contact (PR-AUC)"),
        ("distance", ("rmse",), r"C$\alpha$ Distance (RMSE, \AA)"),
        ("min_atom_distance", ("rmse",), r"Min Heavy-Atom Dist. (RMSE, \AA)"),
    ]
    if include_contact_count:
        cv_specs.append(
            ("atom_contact_count", ("pearson_r",), r"Residue Contact Count ($r$)")
        )
    sources = [
        (exp_dir / "results" / "meta_cv" / "model_tests_with_fdr.csv", cv_specs),
        (
            exp_dir / "results" / "meta_orient" / "model_tests_with_fdr.csv",
            [
                ("orient_omega", ("mae",), r"Backbone $\omega$ (MAE, deg)"),
                ("orient_tau", ("mae",), r"Side-Chain $\tau$ (MAE, deg)"),
            ],
        ),
        (
            exp_dir / "results" / "meta_chem" / "model_tests_with_fdr.csv",
            [
                ("chem_all", ("nll_bits",), "Atom-Pair Chemistry (NLL, bits)"),
                (
                    "chem_all",
                    ("top1_hit", "top1", "top1_acc"),
                    "Atom-Pair Chemistry (Top-1 Hit)",
                ),
            ],
        ),
    ]
    preds = [
        ("struct_tmscore", "TM-score"),
        ("best_seq_identity", "Seq. Id."),
        ("log_neff", r"$\ln N_{\text{eff}}$"),
        ("length", "Length"),
        ("resolution", "Res."),
    ]
    rows = []
    for mpath, specs in sources:
        if not mpath.exists():
            continue
        df = pd.read_csv(mpath)
        df = df[
            (df["recycle"] == 1)
            & (df["layer"] == 63)
            & (df["analysis"] == "aligned")
            & (df["status"] == "ok")
        ]
        for tg, mt_cands, tlabel in specs:
            use_bins = ["all"] if tg == "atom_contact_count" else bins
            for bkey in use_bins:
                sub = df[
                    (df["target"] == tg)
                    & (df["metric"].isin(mt_cands))
                    & (df["seqsep_bin"] == bkey)
                ]
                if sub.empty:
                    if len(bins) == 1:
                        avail = sorted(set(zip(df["target"], df["metric"])))
                        print(
                            f"  [warn] {out_base.name}: no row for ({tg}, {mt_cands}, {bkey}) in {mpath.name}; available={avail}"
                        )
                    continue
                r = {"Target (Metric)": tlabel}
                if len(bins) > 1:
                    r["Bin"] = BIN_LABEL.get(bkey, bkey)
                r[r"$N$"] = str(int(sub["n_used"].iloc[0]))
                r[r"Meta $R^2$"] = f"{float(sub['meta_r2'].iloc[0]):.3f}"
                for pcol, pname in preds:
                    pr = sub[sub["predictor"] == pcol]
                    if pr.empty:
                        r[pname] = "--"
                    else:
                        coef = float(pr["coefficient"].iloc[0])
                        q = (
                            float(pr["q_bh"].iloc[0])
                            if pd.notna(pr["q_bh"].iloc[0])
                            else np.nan
                        )
                        nd = 4 if pcol == "length" else 3
                        r[pname] = f"{coef:+.{nd}f}{_sig_stars(q)}"
                rows.append(r)
    if not rows:
        return f"[skip] {out_base.name} (no matching R1-L63 rows)"
    col_fmt = "llccccccc" if len(bins) > 1 else "lccccccc"
    return write_latex_table(
        pd.DataFrame(rows), out_base, caption=caption, label=label, col_fmt=col_fmt
    )


def build_table5(exp_dir: Path, out_dir: Path) -> str:
    return _build_meta(
        exp_dir,
        out_dir / "table5_meta_regression_r1_l63",
        ["12+"],
        include_contact_count=False,
        caption=r"Unified across-structure OLS meta-regression (HC3 robust SEs; BH-FDR $q$: $^{*}q<0.05$, $^{**}q<0.01$, $^{***}q<0.001$) of Recycle 1, Layer 63 probe performance on long-range ($|i-j| \ge 12$) contact/distance, orientation, and 64-class atom-pair chemistry targets. Meta $R^2$ measures across-structure variance explained, not probe accuracy.",
        label="tab:meta_regression_r1_l63",
    )


def build_table5_app(exp_dir: Path, out_dir: Path) -> str:
    return _build_meta(
        exp_dir,
        out_dir / "table5_appendix_meta_all_bins_r1_l63",
        BIN_ORDER,
        include_contact_count=True,
        caption=r"Full across-structure OLS meta-regression (HC3 robust SEs; BH-FDR $q$: $^{*}q<0.05$, $^{**}q<0.01$, $^{***}q<0.001$) of Recycle 1, Layer 63 probe performance across all sequence-separation bins.",
        label="tab:meta_regression_all_bins",
    )


def run_task(task):
    kind, args = task
    return {
        "t1": build_table1,
        "t2": build_table2,
        "t2_app": build_table2_app,
        "t3": build_table3,
        "t3_app": build_table3_app,
        "t4": build_table4,
        "t4_tau": build_table4_tau,
        "t5": build_table5,
        "t5_app": build_table5_app,
    }[kind](*args)


def main():
    ap = argparse.ArgumentParser(
        description="Export LaTeX and CSV tables for the main text and appendix.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--dunbrack-csv", type=Path, default=None)
    ap.add_argument("--orient-mlp-ci", type=Path, default=None)
    ap.add_argument("--no-msa-csv", type=Path, default=None)
    ap.add_argument("--random-csv", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("paper_tables"))
    ap.add_argument("--cpus", type=int, default=None)
    a = ap.parse_args()

    tasks = [
        ("t1", (a.exp_dir, a.out_dir)),
        ("t2", (a.exp_dir, a.no_msa_csv, a.random_csv, a.out_dir)),
        ("t2_app", (a.exp_dir, a.no_msa_csv, a.random_csv, a.out_dir)),
        ("t3", (a.exp_dir, a.orient_mlp_ci, a.dunbrack_csv, a.out_dir)),
        ("t3_app", (a.exp_dir, a.orient_mlp_ci, a.dunbrack_csv, a.out_dir)),
        ("t4", (a.exp_dir, a.out_dir)),
        ("t4_tau", (a.exp_dir, a.out_dir)),
        ("t5", (a.exp_dir, a.out_dir)),
        ("t5_app", (a.exp_dir, a.out_dir)),
    ]
    cpus = max(1, min(len(tasks), a.cpus or detect_cpus()))
    t0 = time.time()
    with ProcessPoolExecutor(
        max_workers=cpus, mp_context=mp.get_context("spawn")
    ) as pool:
        for f in as_completed([pool.submit(run_task, t) for t in tasks]):
            print(f"  [ok] {f.result()}")
    print(
        f"[DONE] {len(tasks)} table(s) written to {a.out_dir} in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
