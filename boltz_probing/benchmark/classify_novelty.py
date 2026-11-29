#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

TM_THRESHOLD_DEFAULT = 0.5
MMSEQS_MIN_SEQ_ID = 0.4
FOLDSEEK_EVALUE_DEFAULT = 10.0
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


def run(cmd: list[str]):
    log.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _check_chains_one(cif_path: Path) -> dict:
    from Bio.PDB.MMCIFParser import MMCIFParser

    result = {
        "pdb_id": cif_path.stem,
        "path": str(cif_path),
        "n_models": 0,
        "n_chains": 0,
        "parse_ok": False,
        "error": None,
    }
    try:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure(cif_path.stem, str(cif_path))
        result["n_models"] = len(structure)
        model = next(iter(structure))
        result["n_chains"] = len(list(model))
        result["parse_ok"] = True
    except Exception as e:
        result["error"] = str(e)
    return result


def filter_multichain(
    cif_dir: Path, disregarded_dir: Path, n_workers: int
) -> pd.DataFrame:
    cif_files = list(cif_dir.glob("*.cif"))
    if not cif_files:
        log.warning("No .cif files found in %s", cif_dir)
        return pd.DataFrame(
            columns=["pdb_id", "path", "n_models", "n_chains", "parse_ok", "error"]
        )

    with mp.Pool(processes=n_workers) as pool:
        rows = list(pool.imap_unordered(_check_chains_one, cif_files, chunksize=32))
    df = pd.DataFrame(rows)

    df["disregard"] = (~df["parse_ok"]) | (df["n_chains"] != 1) | (df["n_models"] > 1)
    df["reason"] = df.apply(
        lambda r: (
            "parse_error"
            if not r["parse_ok"]
            else "multi_model"
            if r["n_models"] > 1
            else "multi_chain"
            if r["n_chains"] != 1
            else "ok"
        ),
        axis=1,
    )

    disregarded_dir.mkdir(parents=True, exist_ok=True)
    n_moved = 0
    for _, r in df[df["disregard"]].iterrows():
        src = Path(r["path"])
        if src.exists():
            shutil.move(str(src), str(disregarded_dir / src.name))
            n_moved += 1

    log.info(
        "QC on %s: %d structures checked, %d disregarded (%s), %d kept",
        cif_dir,
        len(df),
        n_moved,
        dict(df.loc[df["disregard"], "reason"].value_counts()),
        len(df) - n_moved,
    )
    return df


def _extract_one(cif_path: Path) -> tuple[str, str | None]:
    from Bio.Data.PDBData import protein_letters_3to1
    from Bio.PDB.MMCIFParser import MMCIFParser
    from Bio.PDB.Polypeptide import is_aa

    try:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure(cif_path.stem, str(cif_path))
        model = next(iter(structure))
        chain = next(iter(model))
        residues = [r for r in chain if is_aa(r, standard=False)]
        seq = "".join(protein_letters_3to1.get(r.get_resname(), "X") for r in residues)
        return cif_path.stem, seq if seq else None
    except Exception as e:
        log.debug("Skipping %s: %s", cif_path.name, e)
        return cif_path.stem, None


def extract_fasta(cif_dir: Path, fasta_path: Path, n_workers: int) -> dict[str, str]:
    cif_files = list(cif_dir.glob("*.cif"))
    seqs = {}
    with mp.Pool(processes=n_workers) as pool:
        for pdb_id, seq in pool.imap_unordered(_extract_one, cif_files, chunksize=32):
            if seq:
                seqs[pdb_id] = seq

    with open(fasta_path, "w") as f:
        for pdb_id, seq in seqs.items():
            f.write(f">{pdb_id}\n{seq}\n")
    log.info(
        "Extracted %d sequences to %s (%d workers)", len(seqs), fasta_path, n_workers
    )
    return seqs


def mmseqs_cluster_novelty(
    pre_fasta: Path,
    post_fasta: Path,
    workdir: Path,
    min_seq_id: float,
    mmseqs_bin: str,
    threads: int,
) -> pd.DataFrame:
    workdir.mkdir(parents=True, exist_ok=True)
    combined = workdir / "combined.fasta"
    combined.write_bytes(pre_fasta.read_bytes() + post_fasta.read_bytes())

    db = workdir / "db"
    cluster_prefix = workdir / "cluster"
    tmp = workdir / "tmp"
    run([mmseqs_bin, "createdb", str(combined), str(db)])
    run(
        [
            mmseqs_bin,
            "cluster",
            str(db),
            str(cluster_prefix),
            str(tmp),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            "0.8",
            "--cov-mode",
            "0",
            "--threads",
            str(threads),
        ]
    )
    tsv = workdir / "cluster.tsv"
    run(
        [
            mmseqs_bin,
            "createtsv",
            str(db),
            str(db),
            str(cluster_prefix),
            str(tsv),
            "--threads",
            str(threads),
        ]
    )

    clusters = pd.read_csv(tsv, sep="\t", names=["cluster_rep", "member"])
    pre_ids = {h.split()[0] for h in pre_fasta.read_text().split(">")[1:]}
    post_ids = {h.split()[0] for h in post_fasta.read_text().split(">")[1:]}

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
    return result


def build_foldseek_db(
    structures_dir: Path, db_path: Path, foldseek_bin: str, threads: int
):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            foldseek_bin,
            "createdb",
            str(structures_dir),
            str(db_path),
            "--threads",
            str(threads),
        ]
    )


def run_foldseek_search(
    query_db: Path,
    target_db: Path,
    out_m8: Path,
    tmp_dir: Path,
    foldseek_bin: str,
    threads: int,
    evalue: float,
    exhaustive: bool,
):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fmt = "query,target,pident,alnlen,evalue,bits,alntmscore,lddt,prob"
    cmd = [
        foldseek_bin,
        "easy-search",
        str(query_db),
        str(target_db),
        str(out_m8),
        str(tmp_dir),
        "--format-output",
        fmt,
        "-e",
        str(evalue),
        "--alignment-type",
        "1",
        "--threads",
        str(threads),
    ]
    if exhaustive:
        cmd += ["--exhaustive-search", "1"]
    run(cmd)


def extract_pdb_id(query_col: pd.Series) -> pd.Series:
    """Extract a PDB ID from a bare or chain-suffixed Foldseek name."""
    return query_col.str.split("_", n=1).str[0]


def foldseek_best_hits(m8_path: Path) -> pd.DataFrame:
    if not m8_path.exists() or m8_path.stat().st_size == 0:
        return pd.DataFrame(columns=["pdb_id"] + M8_COLS)
    df = pd.read_csv(m8_path, sep="\t", names=M8_COLS)
    n_raw = df["query"].nunique()
    df["pdb_id"] = extract_pdb_id(df["query"])
    n_norm = df["pdb_id"].nunique()
    log.info(
        "%d raw query names -> %d distinct pdb_ids (%d chain-suffixed names normalized)",
        n_raw,
        n_norm,
        n_raw - n_norm,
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


def tm_bin(tmscore: float) -> str:
    if pd.isna(tmscore):
        return "no_hit"
    for lo, hi, label in TM_BINS:
        if lo <= tmscore < hi:
            return label
    return "confident_same_fold"


def build_manifest(
    seq_result: pd.DataFrame,
    struct_result: pd.DataFrame,
    post_ids: list[str],
    qc_pre: pd.DataFrame,
    qc_post: pd.DataFrame,
    out_csv: Path,
    out_md: Path,
    tm_thresh: float,
):
    report = pd.DataFrame({"pdb_id": sorted(post_ids)})
    report = report.merge(seq_result, on="pdb_id", how="left")
    report = report.merge(struct_result, on="pdb_id", how="left")

    report["seq_novel"] = report["seq_novel"].fillna(True)
    report["struct_novel"] = report["struct_tmscore"].apply(
        lambda x: True if pd.isna(x) else x < tm_thresh
    )
    report["tm_bin"] = report["struct_tmscore"].apply(tm_bin)
    report["category"] = report.apply(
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
    report["overall_novel"] = report["category"] == "novel_both"
    report.to_csv(out_csv, index=False)

    n = len(report)
    counts = report["category"].value_counts()
    bin_counts = report["tm_bin"].value_counts()

    n_pre_disregarded = int(qc_pre["disregard"].sum()) if len(qc_pre) else 0
    n_post_disregarded = int(qc_post["disregard"].sum()) if len(qc_post) else 0

    lines = [
        "# Boltz-2 Monomer Novel/Similar Manifest (Rebuilt From Scratch)",
        "",
        f"Total post-cutoff candidates (after QC): {n}",
        "",
        "## QC: multi-chain / parse-error structures disregarded",
        f"- Pre-cutoff structures disregarded: {n_pre_disregarded} of {len(qc_pre)}",
        f"- Post-cutoff structures disregarded: {n_post_disregarded} of {len(qc_post)}",
        f"- Pre-cutoff disregard reasons: {dict(qc_pre.loc[qc_pre['disregard'], 'reason'].value_counts()) if len(qc_pre) else {}}",
        f"- Post-cutoff disregard reasons: {dict(qc_post.loc[qc_post['disregard'], 'reason'].value_counts()) if len(qc_post) else {}}",
        "",
        "## Sequence-only view (MMseqs2)",
        f"- Seq-novel: {report['seq_novel'].sum()} ({100 * report['seq_novel'].mean():.1f}%)",
        f"- Seq-similar: {(~report['seq_novel']).sum()} ({100 * (~report['seq_novel']).mean():.1f}%)",
        "",
        f"## Structure-only view (Foldseek, exhaustive search, TM-score >= {tm_thresh:.2f})",
        f"- Struct-novel: {report['struct_novel'].sum()} ({100 * report['struct_novel'].mean():.1f}%)",
        f"- Struct-similar: {(~report['struct_novel']).sum()} ({100 * (~report['struct_novel']).mean():.1f}%)",
        "",
        "## TM-score bins",
        f"- random_unrelated (<0.17): {bin_counts.get('random_unrelated', 0)}",
        f"- ambiguous_distant (0.17-0.5): {bin_counts.get('ambiguous_distant', 0)}",
        f"- likely_same_fold (0.5-0.7): {bin_counts.get('likely_same_fold', 0)}",
        f"- confident_same_fold (>=0.7): {bin_counts.get('confident_same_fold', 0)}",
        f"- no_hit (genuinely no Foldseek match, exhaustive search): {bin_counts.get('no_hit', 0)}",
        "",
        "## Combined categories",
        f"- novel_both: {counts.get('novel_both', 0)} ({100 * counts.get('novel_both', 0) / n:.1f}%)",
        f"- seq_novel_but_struct_hit: {counts.get('seq_novel_but_struct_hit', 0)} "
        f"({100 * counts.get('seq_novel_but_struct_hit', 0) / n:.1f}%)",
        f"- seq_similar_struct_novel: {counts.get('seq_similar_struct_novel', 0)} "
        f"({100 * counts.get('seq_similar_struct_novel', 0) / n:.1f}%)",
        f"- similar_both: {counts.get('similar_both', 0)} ({100 * counts.get('similar_both', 0) / n:.1f}%)",
        "",
        "## Final novel/similar label",
        f"- Novel (overall_novel=True): {report['overall_novel'].sum()} "
        f"({100 * report['overall_novel'].mean():.1f}%)",
        f"- Similar: {(~report['overall_novel']).sum()} "
        f"({100 * (~report['overall_novel']).mean():.1f}%)",
    ]
    out_md.write_text("\n".join(lines))
    log.info("Manifest written to %s and %s", out_csv, out_md)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=Path("./boltz2_data"))
    ap.add_argument(
        "--n-cpus",
        type=int,
        default=N_CPUS,
        help=f"Worker processes/threads for all steps (default: all {N_CPUS} detected cores)",
    )
    ap.add_argument("--tm-thresh", type=float, default=TM_THRESHOLD_DEFAULT)
    ap.add_argument("--mmseqs-min-seq-id", type=float, default=MMSEQS_MIN_SEQ_ID)
    ap.add_argument("--mmseqs-bin", default="mmseqs")
    ap.add_argument("--foldseek-bin", default="foldseek")
    ap.add_argument(
        "--foldseek-evalue",
        type=float,
        default=FOLDSEEK_EVALUE_DEFAULT,
        help="Permissive e-value cutoff; final novelty is decided by TM-score, not this.",
    )
    ap.add_argument(
        "--no-exhaustive",
        action="store_true",
        help="Use the fast k-mer prefilter instead of --exhaustive-search 1 "
        "(faster, but can miss real hits - not recommended).",
    )
    ap.add_argument(
        "--skip-qc-filter",
        action="store_true",
        help="Skip the multi-chain QC filter step (only if already clean).",
    )
    args = ap.parse_args()

    log.info("Using %d worker processes/threads for all steps", args.n_cpus)

    outdir = args.outdir
    pre_dir = outdir / "structures" / "pre_cutoff"
    post_dir = outdir / "structures" / "post_cutoff"
    disregarded_pre = outdir / "structures" / "disregarded" / "pre_cutoff"
    disregarded_post = outdir / "structures" / "disregarded" / "post_cutoff"

    qc_pre = pd.DataFrame(columns=["disregard", "reason"])
    qc_post = pd.DataFrame(columns=["disregard", "reason"])
    if not args.skip_qc_filter:
        log.info(
            "=== Step 0: QC filter - moving multi-chain structures to disregarded/ ==="
        )
        qc_pre = filter_multichain(pre_dir, disregarded_pre, args.n_cpus)
        qc_post = filter_multichain(post_dir, disregarded_post, args.n_cpus)
        qc_pre.to_csv(outdir / "qc_pre_cutoff.csv", index=False)
        qc_post.to_csv(outdir / "qc_post_cutoff.csv", index=False)

    log.info("=== Step 1: FASTA extraction ===")
    pre_fasta = outdir / "pre_cutoff.fasta"
    post_fasta = outdir / "post_cutoff.fasta"
    extract_fasta(pre_dir, pre_fasta, args.n_cpus)
    post_seqs = extract_fasta(post_dir, post_fasta, args.n_cpus)
    post_ids = list(post_seqs.keys())

    log.info("=== Step 2: MMseqs2 clustering (sequence novelty) ===")
    seq_result = mmseqs_cluster_novelty(
        pre_fasta,
        post_fasta,
        outdir / "mmseqs_work",
        args.mmseqs_min_seq_id,
        args.mmseqs_bin,
        args.n_cpus,
    )

    log.info(
        "=== Step 3: Foldseek structural search (exhaustive=%s, e-value=%s) ===",
        not args.no_exhaustive,
        args.foldseek_evalue,
    )
    build_foldseek_db(
        pre_dir,
        outdir / "foldseek_db" / "pre_cutoff_db",
        args.foldseek_bin,
        args.n_cpus,
    )
    build_foldseek_db(
        post_dir,
        outdir / "foldseek_db" / "post_cutoff_db",
        args.foldseek_bin,
        args.n_cpus,
    )
    run_foldseek_search(
        outdir / "foldseek_db" / "post_cutoff_db",
        outdir / "foldseek_db" / "pre_cutoff_db",
        outdir / "foldseek_results.m8",
        outdir / "foldseek_tmp",
        args.foldseek_bin,
        args.n_cpus,
        args.foldseek_evalue,
        exhaustive=not args.no_exhaustive,
    )
    struct_result = foldseek_best_hits(outdir / "foldseek_results.m8")

    log.info("=== Step 4: Building final manifest ===")
    build_manifest(
        seq_result,
        struct_result,
        post_ids,
        qc_pre,
        qc_post,
        outdir / "novel_similar_manifest.csv",
        outdir / "novel_similar_manifest.md",
        args.tm_thresh,
    )


if __name__ == "__main__":
    main()
