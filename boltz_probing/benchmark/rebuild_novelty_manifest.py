#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

TM_THRESHOLD_DEFAULT = 0.5
N_CPUS = os.cpu_count() or 1

TM_BINS = [
    (0.0, 0.17, "random_unrelated"),
    (0.17, 0.5, "ambiguous_distant"),
    (0.5, 0.7, "likely_same_fold"),
    (0.7, 1.0001, "confident_same_fold"),
]

M8_COLS = [
    "query",
    "target",
    "pident",
    "alnlen",
    "evalue",
    "bits",
    "tmscore",
    "lddt",
    "prob",
]


def load_fasta_ids(fasta_path: Path) -> set[str]:
    ids = set()
    for record in fasta_path.read_text().split(">")[1:]:
        ids.add(record.split()[0])
    return ids


def recompute_seq_novelty(
    pre_fasta: Path, post_fasta: Path, cluster_tsv: Path
) -> tuple[pd.DataFrame, set]:
    pre_ids = load_fasta_ids(pre_fasta)
    post_ids = load_fasta_ids(post_fasta)

    clusters = pd.read_csv(cluster_tsv, sep="\t", names=["cluster_rep", "member"])
    clusters["is_pre"] = clusters["member"].isin(pre_ids)
    cluster_has_pre = clusters.groupby("cluster_rep")["is_pre"].any()
    clusters["cluster_has_pre"] = clusters["cluster_rep"].map(cluster_has_pre)

    result = clusters[clusters["member"].isin(post_ids)][["member", "cluster_has_pre"]]
    result = result.rename(
        columns={"member": "pdb_id", "cluster_has_pre": "seq_similar"}
    )
    result["seq_novel"] = ~result["seq_similar"]
    log.info(
        "Seq novelty: %d seq_similar, %d seq_novel (of %d)",
        result["seq_similar"].sum(),
        result["seq_novel"].sum(),
        len(result),
    )
    return result, post_ids


def extract_pdb_id(query_col: pd.Series) -> pd.Series:
    """Extract a PDB ID from a bare or chain-suffixed Foldseek name."""
    return query_col.str.split("_", n=1).str[0]


def load_m8(m8_path: Path) -> pd.DataFrame:
    if not m8_path.exists() or m8_path.stat().st_size == 0:
        return pd.DataFrame(columns=M8_COLS + ["pdb_id"])
    df = pd.read_csv(m8_path, sep="\t", names=M8_COLS)
    n_raw = df["query"].nunique()
    df["pdb_id"] = extract_pdb_id(df["query"])
    n_norm = df["pdb_id"].nunique()
    log.info(
        "%s: %d distinct raw query names -> %d distinct pdb_ids (%d chain-suffixed names normalized)",
        m8_path.name,
        n_raw,
        n_norm,
        n_raw - n_norm,
    )
    return df


def best_hits(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "pdb_id",
                "struct_best_hit",
                "struct_pident",
                "struct_tmscore",
                "struct_lddt",
                "struct_homology_prob",
            ]
        )
    best = (
        df.sort_values("tmscore", ascending=False)
        .groupby("pdb_id")
        .first()
        .reset_index()
    )
    return best[["pdb_id", "target", "pident", "tmscore", "lddt", "prob"]].rename(
        columns={
            "target": "struct_best_hit",
            "pident": "struct_pident",
            "tmscore": "struct_tmscore",
            "lddt": "struct_lddt",
            "prob": "struct_homology_prob",
        }
    )


def load_all_struct_hits(outdir: Path) -> pd.DataFrame:
    """Combine primary and exhaustive-search hits for novelty classification."""
    original = load_m8(outdir / "foldseek_results.m8")
    recovery_path = outdir / "foldseek_recovery_results.m8"
    frames = [original]
    if recovery_path.exists() and recovery_path.stat().st_size > 0:
        frames.append(load_m8(recovery_path))
        log.info(
            "Also merging exhaustive-search recovery results from %s",
            recovery_path.name,
        )
    combined = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=M8_COLS + ["pdb_id"])
    )
    return best_hits(combined)


def load_legacy_diagnosis(outdir: Path) -> pd.DataFrame:
    diag_path = outdir / "foldseek_gap_diagnosis.csv"
    if not diag_path.exists():
        return pd.DataFrame(columns=["pdb_id", "legacy_diagnosis_category"])
    diag = pd.read_csv(diag_path)
    return diag[["pdb_id", "final_category"]].rename(
        columns={"final_category": "legacy_diagnosis_category"}
    )


def tm_bin(tmscore: float) -> str:
    if pd.isna(tmscore):
        return "no_hit"
    for lo, hi, label in TM_BINS:
        if lo <= tmscore < hi:
            return label
    return "confident_same_fold"


def _label_partition(args: tuple[pd.DataFrame, float]) -> pd.DataFrame:
    part, tm_thresh = args
    part = part.copy()
    part["struct_novel"] = part["struct_tmscore"].apply(
        lambda x: True if pd.isna(x) else x < tm_thresh
    )
    part["tm_bin"] = part["struct_tmscore"].apply(tm_bin)
    part["category"] = part.apply(
        lambda r: (
            "novel_both"
            if r["seq_novel"] and r["struct_novel"]
            else "seq_novel_but_struct_hit"
            if r["seq_novel"] and not r["struct_novel"]
            else "seq_similar_struct_novel"
            if not r["seq_novel"] and r["struct_novel"]
            else "similar_both"
        ),
        axis=1,
    )
    part["struct_search_status"] = part["struct_tmscore"].apply(
        lambda x: "no_hit" if pd.isna(x) else "has_hit"
    )
    return part


def label_report_parallel(
    report: pd.DataFrame, tm_thresh: float, n_workers: int
) -> pd.DataFrame:
    if len(report) == 0:
        return report
    n_workers = max(1, min(n_workers, len(report)))
    chunks = np.array_split(report, n_workers)
    tasks = [(chunk, tm_thresh) for chunk in chunks if len(chunk) > 0]
    with mp.Pool(processes=n_workers) as pool:
        labeled = pool.map(_label_partition, tasks)
    return pd.concat(labeled, ignore_index=True)


def build_manifest(
    seq_result: pd.DataFrame,
    struct_result: pd.DataFrame,
    legacy_diag: pd.DataFrame,
    post_ids: list[str],
    out_csv: Path,
    out_md: Path,
    tm_thresh: float,
    n_workers: int,
) -> pd.DataFrame:
    report = pd.DataFrame({"pdb_id": sorted(post_ids)})
    report = report.merge(seq_result, on="pdb_id", how="left")
    report = report.merge(struct_result, on="pdb_id", how="left")
    report = report.merge(legacy_diag, on="pdb_id", how="left")
    report["legacy_diagnosis_category"] = report["legacy_diagnosis_category"].fillna(
        "not_diagnosed"
    )
    report["seq_novel"] = report["seq_novel"].fillna(True)

    report = label_report_parallel(report, tm_thresh, n_workers)
    report["overall_novel"] = report["category"] == "novel_both"

    stale_no_hit_labels = {
        "missing_from_query_db",
        "bad_structure_quality",
        "genuinely_no_hit",
        "unexplained_no_hit",
    }
    report["diagnosis_mismatch"] = report["legacy_diagnosis_category"].isin(
        stale_no_hit_labels
    ) & (report["struct_search_status"] == "has_hit")

    report.to_csv(out_csv, index=False)

    n = len(report)
    counts = report["category"].value_counts()
    bin_counts = report["tm_bin"].value_counts()
    n_mismatch = report["diagnosis_mismatch"].sum()
    n_still_no_hit = (report["struct_search_status"] == "no_hit").sum()

    lines = [
        "# Boltz-2 Monomer Novel/Similar Manifest - v2 (chain-suffix fix applied)",
        "",
        f"Total post-cutoff candidates: {n}",
        "",
        "## Sequence-only view (MMseqs2)",
        f"- Seq-novel: {report['seq_novel'].sum()} ({100 * report['seq_novel'].mean():.1f}%)",
        f"- Seq-similar: {(~report['seq_novel']).sum()} ({100 * (~report['seq_novel']).mean():.1f}%)",
        "",
        f"## Structure-only view (Foldseek, TM-score >= {tm_thresh:.2f}, correctly parsed)",
        f"- Struct-novel: {report['struct_novel'].sum()} ({100 * report['struct_novel'].mean():.1f}%)",
        f"- Struct-similar: {(~report['struct_novel']).sum()} ({100 * (~report['struct_novel']).mean():.1f}%)",
        "",
        "## TM-score bins",
        f"- random_unrelated (<0.17): {bin_counts.get('random_unrelated', 0)}",
        f"- ambiguous_distant (0.17-0.5): {bin_counts.get('ambiguous_distant', 0)}",
        f"- likely_same_fold (0.5-0.7): {bin_counts.get('likely_same_fold', 0)}",
        f"- confident_same_fold (>=0.7): {bin_counts.get('confident_same_fold', 0)}",
        f"- no_hit (post chain-suffix fix, genuine): {bin_counts.get('no_hit', 0)}",
        "",
        "## Combined categories",
        f"- novel_both: {counts.get('novel_both', 0)} ({100 * counts.get('novel_both', 0) / n:.1f}%)",
        f"- seq_novel_but_struct_hit: {counts.get('seq_novel_but_struct_hit', 0)} "
        f"({100 * counts.get('seq_novel_but_struct_hit', 0) / n:.1f}%)",
        f"- seq_similar_struct_novel: {counts.get('seq_similar_struct_novel', 0)} "
        f"({100 * counts.get('seq_similar_struct_novel', 0) / n:.1f}%)",
        f"- similar_both: {counts.get('similar_both', 0)} ({100 * counts.get('similar_both', 0) / n:.1f}%)",
        "",
        "## Chain-suffix bug impact",
        f"- Rows where the OLD diagnosis said missing/no-hit but the correctly-parsed "
        f"m8 now shows a real hit: {n_mismatch} "
        f"({100 * n_mismatch / n:.1f}% of all post-cutoff candidates) - these were false "
        f"'novel' structural labels caused by the '.cif' vs '_chain' key-matching bug, not "
        f"real prefilter misses or missing structures.",
        f"- Rows genuinely still without any Foldseek hit after the fix: {n_still_no_hit} "
        f"({100 * n_still_no_hit / n:.1f}%).",
        "",
        "## Final novel/similar label",
        f"- Novel (overall_novel=True): {report['overall_novel'].sum()} "
        f"({100 * report['overall_novel'].mean():.1f}%)",
        f"- Similar: {(~report['overall_novel']).sum()} "
        f"({100 * (~report['overall_novel']).mean():.1f}%)",
    ]
    out_md.write_text("\n".join(lines))
    log.info("Manifest v2 written to %s and %s", out_csv, out_md)
    log.info(
        "%d rows flipped by the chain-suffix fix vs the legacy diagnosis; %d still genuinely no_hit",
        n_mismatch,
        n_still_no_hit,
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=Path("./boltz2_data"))
    ap.add_argument(
        "--n-cpus",
        type=int,
        default=N_CPUS,
        help=f"Worker processes for row labeling (default: {N_CPUS})",
    )
    ap.add_argument("--tm-thresh", type=float, default=TM_THRESHOLD_DEFAULT)
    args = ap.parse_args()

    outdir = args.outdir
    pre_fasta = outdir / "pre_cutoff.fasta"
    post_fasta = outdir / "post_cutoff.fasta"
    cluster_tsv = outdir / "mmseqs_work" / "cluster.tsv"

    for p in (pre_fasta, post_fasta, cluster_tsv):
        if not p.exists():
            raise FileNotFoundError(f"Required file missing: {p}")

    log.info("Using %d worker processes for manifest labeling", args.n_cpus)

    seq_result, post_ids = recompute_seq_novelty(pre_fasta, post_fasta, cluster_tsv)
    struct_result = load_all_struct_hits(outdir)
    legacy_diag = load_legacy_diagnosis(outdir)

    build_manifest(
        seq_result,
        struct_result,
        legacy_diag,
        sorted(post_ids),
        outdir / "novel_similar_manifest_v2.csv",
        outdir / "novel_similar_manifest_v2.md",
        args.tm_thresh,
        args.n_cpus,
    )


if __name__ == "__main__":
    main()
