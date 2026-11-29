import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from boltz_probing.core.probing_filters import _predicted_ca_coords
from boltz_probing.figures.plot_main_figures import (
    load_noise_cis,
    plot_noise_compact,
    plot_orient_panel,
    read_ci_or_results,
)

EXP = Path("exp_1_upd_300")
RESULTS = EXP / "results"
ROOT = Path("paper_latex")
SUP = ROOT / "supplement"
FIG = ROOT / "paper_figures" / "appendix"
TAB = ROOT / "paper_tables" / "appendix"
SPLITS = {
    "similar_both": "Homologous",
    "seq_novel_but_struct_hit": "Remote-Fold",
    "novel_both": "Novel-Fold",
}
COLORS = ("#245381", "#d27925", "#3c8160")
BINS = {"0-7": "Short", "7-12": "Medium", "12+": "Long", "all": "All"}
SITES = {
    "msa": "MSA input",
    "embed": "Embedder output",
    "p0_l31": "Recycle 0, L31",
    "p0_end": "Recycle 0, L63",
    "p1_l31": "Recycle 1, L31",
}
ORIENT_NAMES = {
    "orient_omega": r"$\omega$",
    "orient_theta_ij": r"$\theta_{ij}$",
    "orient_theta_ji": r"$\theta_{ji}$",
    "orient_phi_ij": r"$\phi_{ij}$",
    "orient_phi_ji": r"$\phi_{ji}$",
    "orient_dsc": r"$d_{\rm sc}$",
    "orient_thsc_ij": r"$\theta^{\rm sc}_{ij}$",
    "orient_thsc_ji": r"$\theta^{\rm sc}_{ji}$",
    "orient_tau": r"$\tau$",
}


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def table(name, data, **kwargs):
    data.to_latex(TAB / f"{name}.tex", index=False, escape=False, **kwargs)


def sampling(manifest):
    selected = pd.DataFrame(
        [(split, sid) for split, ids in manifest.items() for sid in ids],
        columns=["split", "structure_id"],
    )
    data = selected.merge(
        pd.read_csv(EXP / "sampling" / "structure_features.csv"),
        on=["split", "structure_id"],
        validate="one_to_one",
    )
    assert len(data) == 900 and data.groupby("split").size().eq(300).all()
    data.to_csv(SUP / "sampling_features.csv", index=False)
    variables = [
        ("length", "Length (residues)"),
        ("rg", r"Radius of gyration ($\AA$)"),
        ("helix_pct", "Helix (%)"),
        ("sheet_pct", "Sheet (%)"),
        ("coil_pct", "Coil (%)"),
    ]
    fig, grid = plt.subplots(2, 3, figsize=(11.2, 4.7), layout="constrained")
    fig.get_layout_engine().set(wspace=0.20)
    for panel, (ax, (key, label)) in enumerate(zip(grid.flat, variables)):
        ax.annotate(
            chr(97 + panel),
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(-56, 1),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontweight="bold",
        )
        x = np.linspace(data[key].min(), data[key].max(), 256)
        for (split, title), color in zip(SPLITS.items(), COLORS):
            ax.plot(
                x,
                gaussian_kde(data.loc[data.split.eq(split), key])(x),
                label=title,
                color=color,
            )
        ax.set(xlabel=label, ylabel="Density")
    grid.flat[-1].axis("off")
    grid.flat[-1].legend(
        *grid.flat[0].get_legend_handles_labels(), loc="center", frameon=False
    )
    save(fig, FIG / "sampling_densities.pdf")


def masks_and_counts(manifest):
    contacts, agreement, failures = [], [], []
    for split, ids in manifest.items():
        for sid in ids:
            with np.load(EXP / "geometry" / split / f"{sid}.npz") as geo:
                distance = geo["distance_map"]
                n = len(distance)
                i, j = np.indices((n, n))
                sep = np.abs(i - j)
                bins = {
                    "0-7": (sep > 0) & (sep < 7),
                    "7-12": (sep >= 7) & (sep < 12),
                    "12+": sep >= 12,
                    "all": sep > 0,
                }
                valid = np.isfinite(geo["min_atom_distance"])
                for key in ("contact_map", "min_atom_contact"):
                    label = geo[key]
                    for name, mask in bins.items():
                        usable = mask & np.isfinite(label)
                        contacts.append(
                            (
                                split,
                                sid,
                                key,
                                name,
                                (usable & (label == 1)).sum(),
                                (usable & (label == 0)).sum(),
                                (mask & ~usable).sum(),
                            )
                        )
            try:
                coords = _predicted_ca_coords(str(EXP), split, sid)
                if len(coords) != n:
                    raise ValueError(f"C-alpha length {len(coords)} vs native {n}")
            except (OSError, ValueError) as err:
                failures.append((split, sid, str(err)))
                continue
            predicted = np.linalg.norm(coords[i] - coords[j], axis=-1)
            native_mask = (
                np.isfinite(distance) & valid & (np.abs(predicted - distance) <= 0.001)
            )
            relaxed_file = EXP / "geometry_relaxed" / split / f"{sid}.npz"
            with np.load(relaxed_file) as geo:
                relaxed_dist = geo["distance_map"]
                if relaxed_dist.shape != distance.shape:
                    raise ValueError(f"{split}/{sid}: relaxed residue count changed")
                relaxed_mask = (
                    np.isfinite(geo["min_atom_distance"])
                    & np.isfinite(relaxed_dist)
                    & (np.abs(predicted - relaxed_dist) <= 0.001)
                )
            for name, mask in bins.items():
                agreement.append(
                    (
                        split,
                        sid,
                        name,
                        mask.sum(),
                        (mask & native_mask).sum(),
                        (mask & relaxed_mask).sum(),
                        (mask & native_mask & relaxed_mask).sum(),
                    )
                )
    data = pd.DataFrame(
        contacts,
        columns=[
            "split",
            "structure_id",
            "target",
            "bin",
            "positives",
            "negatives",
            "nonfinite",
        ],
    )
    data.to_csv(SUP / "contact_label_counts_per_structure.csv", index=False)
    sums = (
        data.assign(no_positives=data.positives.eq(0))
        .groupby(["split", "target", "bin"], as_index=False)
        .agg(
            structures=("structure_id", "size"),
            positives=("positives", "sum"),
            negatives=("negatives", "sum"),
            nonfinite=("nonfinite", "sum"),
            no_positives=("no_positives", "sum"),
        )
    )
    sums["positive_fraction"] = sums.positives / (sums.positives + sums.negatives)
    sums.to_csv(SUP / "contact_label_counts.csv", index=False)
    display = sums.assign(
        Regime=sums.split.map(SPLITS),
        Bin=sums.bin.map(BINS),
        Target=sums.target.map(
            {"contact_map": r"C$\alpha$", "min_atom_contact": "Heavy atom"}
        ),
        Positive=sums.positives.map("{:,}".format),
        Negative=sums.negatives.map("{:,}".format),
        Prevalence=sums.positive_fraction.map("{:.2%}".format).str.replace("%", r"\%"),
        Zero=sums.no_positives.rename("Zero"),
    )
    table(
        "contact_label_counts",
        display[
            ["Regime", "Target", "Bin", "Positive", "Negative", "Prevalence", "Zero"]
        ],
        column_format="lllrrrr",
    )
    pd.DataFrame(failures, columns=["split", "structure_id", "reason"]).to_csv(
        SUP / "distance_mask_coordinate_checks.csv", index=False
    )
    pairs = pd.DataFrame(
        agreement,
        columns=[
            "split",
            "structure_id",
            "bin",
            "ordered_pairs",
            "native_pairs",
            "relaxed_pairs_same_reference",
            "shared_pairs_same_reference",
        ],
    )
    pairs.to_csv(SUP / "distance_mask_audit_per_structure.csv", index=False)
    summary = (
        pairs.groupby(["split", "bin"])[list(pairs.columns[3:])].sum().reset_index()
    )
    sizes = (
        pairs.assign(passes=pairs.native_pairs.gt(0))
        .groupby(["split", "bin"], as_index=False)
        .passes.sum()
    )
    summary = summary.merge(sizes, on=["split", "bin"])
    summary.to_csv(SUP / "distance_mask_audit.csv", index=False)
    disp = summary.assign(
        Regime=summary.split.map(SPLITS),
        Bin=summary.bin.map(BINS),
        Ordered=summary.ordered_pairs.map("{:,}".format),
        Eligible=summary.native_pairs.map("{:,}".format),
        Structures=summary.passes,
    )
    table(
        "distance_mask_counts",
        disp[["Regime", "Bin", "Ordered", "Eligible", "Structures"]],
        column_format="llrrr",
    )
    print("Distance coordinate checks:", len(failures), flush=True)


def orientation_and_chemistry():
    ori = read_ci_or_results(RESULTS / "orient_ci.csv")
    mlp = read_ci_or_results(RESULTS / "probe_mlp_angles_ci.csv")
    dun = pd.read_csv(EXP / "tau_dunbrack" / "summary_mae_by_bin.csv").query(
        'variant == "probe"'
    )
    for target in ORIENT_NAMES:
        df = ori[
            (ori.target == target)
            & (ori.seqsep_bin == "12+")
            & (ori.analysis == "aligned")
            & (ori.stat == "macro_mean")
        ]
        assert df.groupby("split").size().eq(16).all() and df.split.nunique() == 3, (
            target
        )
        if target not in ("orient_omega", "orient_tau"):
            plot_orient_panel(
                ori, None, None, target, "12+", FIG / "all_orientation" / target
            )
    ori.to_csv(SUP / "orientation_linear_checkpoint_ci.csv", index=False)
    mlp.to_csv(SUP / "orientation_mlp_checkpoint_ci.csv", index=False)
    dun.to_csv(SUP / "dunbrack_ci_by_bin.csv", index=False)
    chem = pd.read_csv(RESULTS / "chem_ci.csv")
    chem.to_csv(SUP / "chemistry_checkpoint_ci.csv", index=False)
    final = chem.query(
        'recycle == 1 and layer == 63 and seqsep_bin == "12+" and '
        'metric == "nll_bits" and stat == "macro_mean" and target != "chem_all"'
    ).copy()
    final[["atom_i", "atom_j"]] = final.target.str.removeprefix("chem_").str.split(
        "_", expand=True
    )
    final.to_csv(SUP / "chemistry_class_pair_long_range_final.csv", index=False)
    types = ["bbN", "bbO", "bbC", "CB", "scP", "scAr", "scAl", "scS"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    aligned = final[final.analysis.eq("aligned")]
    for ax, (split, title) in zip(axes, SPLITS.items()):
        group = aligned[aligned.split.eq(split)]
        pivot = group.pivot(
            index="atom_i", columns="atom_j", values="estimate"
        ).reindex(index=types, columns=types)
        image = ax.imshow(pivot, vmin=0, vmax=aligned.estimate.max(), cmap="viridis")
        ax.set(
            title=title,
            xlabel="Residue j class",
            xticks=range(8),
            xticklabels=types,
            yticks=range(8),
            yticklabels=types,
        )
        ax.tick_params(axis="x", labelrotation=55)
    axes[0].set_ylabel("Residue i class")
    fig.colorbar(image, ax=axes, label="NLL (bits)", shrink=0.75)
    save(fig, FIG / "chemistry_class_pair_nll.pdf")


def noise_exports():
    noise = EXP / "results_noise_points"
    clean = noise / "pt-embed_gaussian_a0_d0"
    frames = {
        name: load_noise_cis(noise, f"{name}_ci.csv")
        for name in ("probe", "orient", "chem")
    }
    for name, frame in frames.items():
        frame.to_csv(SUP / f"noise_{name}_checkpoint_ci.csv", index=False)
    plot_noise_compact(
        frames["probe"],
        frames["probe"].query('point == "embed" and alpha == 0'),
        frames["orient"],
        frames["orient"].query('point == "embed" and alpha == 0'),
        "12+",
        ROOT
        / "paper_figures"
        / "fig4_noise_perturbation"
        / "noise_min_atom_contact_and_tau_alpha1_12+",
    )
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), layout="constrained", sharex=True)
    for a, (name, target, metric, ylab) in enumerate(
        (
            ("probe", "min_atom_contact", "pr_auc", "Heavy-atom contact PR-AUC"),
            ("orient", "orient_tau", "mae", r"$\tau$ MAE (degrees)"),
        )
    ):
        data = frames[name].query(
            'recycle == 1 and layer == 63 and seqsep_bin == "12+" and target == @target '
            "and metric == @metric"
        )
        for b, (split, title) in enumerate(SPLITS.items()):
            ax = axes[a, b]
            base = data[
                (data.target_split == split)
                & (data.point == "embed")
                & data.alpha.eq(0)
            ].iloc[0]
            for point, site in SITES.items():
                series = data[
                    (data.target_split == split)
                    & (data.point == point)
                    & data.alpha.gt(0)
                ].sort_values("alpha")
                ax.plot(
                    np.r_[0, series.alpha],
                    np.r_[base.estimate, series.estimate],
                    marker=".",
                    label=site,
                )
            ax.set(
                title=title if a == 0 else "",
                ylabel=ylab if b == 0 else "",
                xlabel="Perturbation strength" if a == 1 else "",
            )
    for row in range(2):
        axes[row, 0].text(
            -0.22,
            1.04,
            chr(97 + row),
            transform=axes[row, 0].transAxes,
            fontweight="bold",
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, ncols=5, fontsize=8, loc="outside lower center"
    )
    save(fig, FIG / "final_checkpoint_dose_sweeps.pdf")
    for source in (
        EXP / "noise_damage" / "audc_0_1.csv",
        EXP / "noise_damage" / "weights.csv",
        EXP / "noise_raw" / "raw_summary_long.csv",
        EXP / "noise_raw" / "raw_metric_by_checkpoint.csv",
    ):
        shutil.copy2(source, SUP / source.name)
    data = pd.read_csv(SUP / "audc_0_1.csv").query(
        'norm == "gain" and weights == "novelty" and bin == "12+"'
    )
    data["value"] = data.apply(
        lambda r: f"{r.audc_0_1:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", axis=1
    )
    pivot = (
        data.pivot(index="point", columns="family", values="value")
        .reindex(SITES)
        .rename(index=SITES)
    )
    pivot.columns.name = None
    pivot = pivot[["cv", "orient", "chem"]].set_axis(
        ["Contact/distance", "Orientation", "Atom-type contacts"], axis=1
    )
    table(
        "audc_long_range", pivot.rename_axis("Site").reset_index(), column_format="lccc"
    )


def robustness():
    verdicts = pd.read_csv(RESULTS / "compare_500k" / "report_recycle1_layer63.csv")
    verdicts.to_csv(SUP / "row_cap_final_checkpoint.csv", index=False)
    print("Row-cap final verdicts:", dict(Counter(verdicts.verdict)), flush=True)
    main = pd.read_csv(RESULTS / "probe_ci.csv")
    relaxed = pd.read_csv(RESULTS / "probe_ci_relaxed.csv")
    spec = 'recycle == 1 and layer == 63 and metric == "rmse" and stat == "macro_mean" and '
    for name, data in [("native", main), ("relaxed", relaxed)]:
        data.query(spec + 'target in ["distance", "min_atom_distance"]').to_csv(
            SUP / f"{name}_distance_final_checkpoint.csv", index=False
        )
    for group in (
        "meta_cv",
        "meta_relaxed",
        "meta_orient",
        "meta_chem",
        "meta_chem_top1",
    ):
        for stem in (
            "meta_coefficients.csv",
            "meta_diagnostics.csv",
            "model_tests_with_fdr.csv",
        ):
            src = RESULTS / group / stem
            if src.is_file():
                shutil.copy2(src, SUP / f"{group}_{stem}")
    shutil.copy2(RESULTS / "probe_ci.csv", SUP / "pair_geometry_checkpoint_ci.csv")
    shutil.copy2(
        RESULTS / "no_msa_cv" / "probe_ci.csv", SUP / "no_msa_checkpoint_ci.csv"
    )
    shutil.copy2(EXP / "sampling" / "tvd_diagnostics.csv", SUP)
    shutil.copy2(EXP / "sampling" / "selected_manifest.json", SUP)
    (SUP / "cvfolds").mkdir(exist_ok=True)
    for path in (RESULTS / "cvfolds").glob("*_cvfolds.json"):
        shutil.copy2(path, SUP / "cvfolds")
    (SUP / "holdout").mkdir(exist_ok=True)
    for path in (RESULTS / "holdout").glob("*_holdout.json"):
        shutil.copy2(path, SUP / "holdout")


if __name__ == "__main__":
    SUP.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((EXP / "sampling" / "selected_manifest.json").read_text())
    for export in (
        lambda: sampling(manifest),
        lambda: masks_and_counts(manifest),
        orientation_and_chemistry,
        noise_exports,
        robustness,
    ):
        print("Starting", export.__name__, flush=True)
        export()
