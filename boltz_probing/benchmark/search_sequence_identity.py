#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices

_REFERENCE = None
_ALIGNER = None
_ALPHABET = None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fasta(path: Path) -> dict[str, str]:
    result = {}
    for r in SeqIO.parse(str(path), "fasta"):
        if r.id in result:
            raise ValueError(f"Duplicate FASTA ID {r.id} in {path}")
        sequence = str(r.seq).upper().replace("-", "")
        if not sequence:
            raise ValueError(f"Empty FASTA sequence: {r.id}")
        result[r.id] = sequence
    if not result:
        raise ValueError(f"No FASTA sequences found in {path}")
    return result


def query_ids(
    joined: Path | None,
    strategy: str = "traintest",
    cv_csv: Path | None = None,
    selected_manifest: Path | None = None,
    ids_file: Path | None = None,
) -> list[str]:
    """UNION of the PDB IDs of every given source (at least one required)."""
    ids = set()
    if joined is not None:
        frame = pd.read_csv(joined, keep_default_na=False)
        needed = {"pdb_id", "split_strategy"}
        if needed - set(frame):
            raise ValueError(f"Joined CSV missing {sorted(needed - set(frame))}")
        got = set(
            frame.loc[frame["split_strategy"] == strategy, "pdb_id"]
            .dropna()
            .astype(str)
        )
        if not got:
            raise ValueError(f"No '{strategy}' PDB IDs in joined CSV")
        print(f"[ids] {len(got)} from --joined-csv (split_strategy={strategy})")
        ids |= got
    if cv_csv is not None:
        col = pd.read_csv(
            cv_csv, usecols=["structure_id"], dtype=str, keep_default_na=False
        )["structure_id"]
        got = {s.split("::", 1)[-1] for s in col.unique()}
        print(f"[ids] {len(got)} from --cv-csv")
        ids |= got
    if selected_manifest is not None:
        obj = json.loads(Path(selected_manifest).read_text())
        got = {sid for split_map in obj.values() for sid in split_map}
        print(f"[ids] {len(got)} from --selected-manifest")
        ids |= got
    if ids_file is not None:
        got = {
            ln.strip()
            for ln in Path(ids_file).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        }
        print(f"[ids] {len(got)} from --ids-file")
        ids |= got
    if not ids:
        raise ValueError(
            "No query IDs: pass --joined-csv, --cv-csv, --selected-manifest and/or --ids-file"
        )
    print(f"[ids] {len(ids)} distinct query IDs in total")
    return sorted(ids)


def init_worker(pre_path: str, gap_open: float, gap_extend: float) -> None:
    global _REFERENCE, _ALIGNER, _ALPHABET
    raw = fasta(Path(pre_path))
    matrix = substitution_matrices.load("BLOSUM62")
    _ALPHABET = set(matrix.alphabet) - {"*"}
    # Identical reference sequences yield identical alignment results; reuse
    # one representative to save work, but count/report original records too.
    sequence_to_ids = {}
    for sid, seq in raw.items():
        clean = "".join(c if c in _ALPHABET else "X" for c in seq)
        sequence_to_ids.setdefault(clean, []).append(sid)
    _REFERENCE = [(min(ids), seq, len(ids)) for seq, ids in sequence_to_ids.items()]
    _REFERENCE.sort(key=lambda item: item[0])
    _ALIGNER = PairwiseAligner(mode="global")
    _ALIGNER.substitution_matrix = matrix
    _ALIGNER.open_gap_score = gap_open
    _ALIGNER.extend_gap_score = gap_extend


def count_alignment(query: str, reference: str, alignment) -> tuple[int, int, int]:
    """Count non-X exact matches, alignment columns, and gap columns."""
    coords = alignment.coordinates
    matches = columns = gaps = 0
    for i in range(coords.shape[1] - 1):
        qa, qb = map(int, coords[0, i : i + 2])
        ra, rb = map(int, coords[1, i : i + 2])
        nq, nr = qb - qa, rb - ra
        width = max(nq, nr)
        columns += width
        if nq and nr:
            matches += sum(
                a == b and a != "X" for a, b in zip(query[qa:qb], reference[ra:rb])
            )
        else:
            gaps += width
    if columns == 0:
        raise ValueError("Empty global alignment")
    if (
        coords[0, 0] != 0
        or coords[1, 0] != 0
        or coords[0, -1] != len(query)
        or coords[1, -1] != len(reference)
    ):
        raise ValueError("Alignment did not cover both whole sequences")
    return matches, columns, gaps


def align_one_query(job: tuple) -> dict:
    sid, raw_query, checkpoint = job
    started = time.monotonic()
    query = "".join(c if c in _ALPHABET else "X" for c in raw_query)
    best = None
    n_unique = len(_REFERENCE)
    n_records = 0
    for target_id, target, multiplicity in _REFERENCE:
        n_records += multiplicity
        alignment = _ALIGNER.align(query, target)[0]
        matches, columns, gap_columns = count_alignment(query, target, alignment)
        identity = matches / columns
        score = float(alignment.score)
        # Prefer max identity first, then max alignment score, then ID.
        if best is None or (identity, score, -gap_columns) > (
            best["best_seq_identity"],
            best["alignment_score"],
            -best["gap_columns"],
        ):
            best = dict(
                pdb_id=sid,
                best_seq_hit=target_id,
                best_seq_identity=identity,
                alignment_score=score,
                matches=matches,
                alignment_columns=columns,
                gap_columns=gap_columns,
                query_length=len(query),
                target_length=len(target),
            )
    best.update(
        n_pre_cutoff_records=n_records,
        n_unique_reference_sequences=n_unique,
        seconds=time.monotonic() - started,
        alignment_method="global_BLOSUM62_affine",
    )
    target = Path(checkpoint)
    temp = target.with_name(target.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(best, sort_keys=True))
    temp.replace(target)
    return best


def read_checkpoint(path: Path, sid: str, expected_count: int) -> dict | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if (
        data.get("pdb_id") != sid
        or not 0 <= data.get("best_seq_identity", -1) <= 1
        or data.get("n_pre_cutoff_records") != expected_count
    ):
        raise ValueError(f"Invalid/stale checkpoint {path}")
    return data


def refit(
    joined_path: Path,
    results: pd.DataFrame,
    output: Path,
    cpus: int,
    min_n_r2: int,
    min_n_other: int,
) -> None:
    try:
        from boltz_probing.analysis.prepare_meta_covariates import PREDICTORS, fit_job
    except ImportError:  # Both worker names use the same job and result format.
        from boltz_probing.analysis.prepare_meta_covariates import PREDICTORS
        from boltz_probing.analysis.prepare_meta_covariates import model_job as fit_job
    expected = [
        "struct_tmscore",
        "best_seq_identity",
        "log_neff",
        "length",
        "resolution",
    ]
    if list(PREDICTORS) != expected:
        raise ValueError(f"Meta regression predictor schema changed: {PREDICTORS}")
    joined = pd.read_csv(
        joined_path, keep_default_na=False, na_values=["", "nan", "NaN", "null"]
    )
    joined = joined[joined["split_strategy"] == "traintest"].copy()
    joined["pdb_id"] = joined["pdb_id"].astype(str)
    joined = joined.drop(columns=["best_seq_identity", "best_seq_hit"], errors="ignore")
    joined = joined.merge(
        results[
            [
                "pdb_id",
                "best_seq_identity",
                "best_seq_hit",
                "alignment_score",
                "alignment_columns",
            ]
        ],
        on="pdb_id",
        how="left",
        validate="many_to_one",
    )
    if joined["best_seq_identity"].isna().any():
        raise ValueError(
            "Missing global identity for a joined test row; refusing to refit"
        )
    joined.to_csv(output / "global_refreshed_joined.csv", index=False)
    keys = ["recycle", "layer", "target_label", "metric", "analysis", "seqsep_bin"]
    for col in ["value", "n", "recycle", "layer"] + expected:
        joined[col] = pd.to_numeric(joined[col], errors="coerce")
    jobs = [
        (key, part, min_n_r2, min_n_other)
        for key, part in joined.groupby(keys, dropna=False, sort=True)
    ]
    if cpus == 1:
        fits = [fit_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=cpus) as executor:
            fits = list(executor.map(fit_job, jobs))
    pd.DataFrame([r for rows, _, _ in fits for r in rows]).to_csv(
        output / "global_refreshed_meta_coefficients.csv", index=False
    )
    pd.DataFrame([d for _, d, _ in fits]).to_csv(
        output / "global_refreshed_meta_diagnostics.csv", index=False
    )
    pd.concat([audit for _, _, audit in fits], ignore_index=True).to_csv(
        output / "global_refreshed_inclusion_audit.csv", index=False
    )
    print(
        f"Refit {sum(d['status'] == 'ok' for _, d, _ in fits)}/{len(fits)} meta-models; "
        "old outputs left unchanged."
    )


def main():
    p = argparse.ArgumentParser(
        description=(
            "Find each test structure's best global identity to pre-cutoff sequences.\n"
            "\n"
            "Consider every reference sequence. For each query-reference pair, use the\n"
            "first optimal BLOSUM62 alignment with gap penalties of -10 and -0.5,\n"
            "including terminal gaps. Identity counts exact non-X matches over all\n"
            "alignment columns, including gaps. Rank by identity, score, then ID.\n"
            "\n"
            "Completed queries are checkpointed in the output directory. Resume a\n"
            "pilot by rerunning without `--max-queries`. The optional meta-regression\n"
            "refit requires all requested queries to finish and writes new files.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--joined-csv",
        type=Path,
        default=None,
        help="IDs of its split_strategy rows (see --strategy); optional if another ID source is given",
    )
    p.add_argument(
        "--strategy",
        default="traintest",
        help="split_strategy to read from --joined-csv",
    )
    p.add_argument(
        "--cv-csv",
        type=Path,
        default=None,
        help="probe_cv_by_structure.csv: every CV structure",
    )
    p.add_argument(
        "--selected-manifest",
        type=Path,
        default=None,
        help="{exp-dir}/sampling/selected_manifest.json: every selected structure",
    )
    p.add_argument(
        "--ids-file", type=Path, default=None, help="text file with one PDB ID per line"
    )
    p.add_argument("--prep-dir", required=True, type=Path)
    p.add_argument("--out-dir", type=Path, default=Path("meta_global_identity"))
    p.add_argument("--cpus", type=int, default=1)
    p.add_argument("--gap-open", type=float, default=-10.0)
    p.add_argument("--gap-extend", type=float, default=-0.5)
    p.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Pilot: compute at most this many currently-unfinished queries, then exit",
    )
    p.add_argument(
        "--refit-meta",
        action="store_true",
        help="Refit matching-split six-coefficient models ONLY when all queries done",
    )
    p.add_argument("--min-n-r2", type=int, default=20)
    p.add_argument("--min-n-other", type=int, default=10)
    a = p.parse_args()
    if a.cpus < 1 or a.max_queries is not None and a.max_queries < 1:
        p.error("--cpus and --max-queries must be >=1")
    if a.gap_open > 0 or a.gap_extend > 0:
        p.error("gap scores should be penalties (<=0)")
    if a.min_n_r2 < 1 or a.min_n_other < 1:
        p.error("minimum tested-row counts must be positive")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.refit_meta and a.joined_csv is None:
        p.error("--refit-meta needs --joined-csv")
    ids = query_ids(a.joined_csv, a.strategy, a.cv_csv, a.selected_manifest, a.ids_file)
    pre_path, post_path = (
        a.prep_dir / "pre_cutoff.fasta",
        a.prep_dir / "post_cutoff.fasta",
    )
    post = fasta(post_path)
    pre = fasta(pre_path)
    missing = sorted(set(ids) - set(post))
    if missing:
        raise ValueError(
            f"Selected meta IDs absent in post_cutoff.fasta: {missing[:20]}"
        )
    settings = dict(
        ids=ids,
        pre_sha256=sha256(pre_path),
        post_sha256=sha256(post_path),
        matrix="BLOSUM62",
        gap_open=a.gap_open,
        gap_extend=a.gap_extend,
        identity="non-X identical columns / all global alignment columns",
    )
    config = a.out_dir / "run_config.json"
    core = lambda d: {
        k: v for k, v in d.items() if k != "ids"
    }  # ids may GROW; FASTA/scoring may not change
    if config.exists():
        previous = json.loads(config.read_text())
        if core(previous) != core(settings):
            raise ValueError(
                "FASTA/scoring changed; use a NEW --out-dir instead of mixing checkpoints"
            )
        known = set(previous.get("ids", []))
        merged = sorted(known | set(ids))
        if len(merged) != len(known):
            print(
                f"[resume] extending an existing run: {len(known)} known query IDs -> {len(merged)} "
                f"({len(set(ids) - known)} new). Finished checkpoints are reused, not recomputed.",
                flush=True,
            )
            config.write_text(
                json.dumps({**settings, "ids": merged}, indent=2, sort_keys=True)
            )
    else:
        existing = list(a.out_dir.glob("query_*.json"))
        if existing:
            raise ValueError("Query checkpoints without config; use a new --out-dir")
        config.write_text(json.dumps(settings, indent=2, sort_keys=True))
    checkpoints = a.out_dir / "query_checkpoints"
    checkpoints.mkdir(exist_ok=True)
    # A safe filename is based on the ID hash, not the ID itself.
    paths = {
        sid: checkpoints / (hashlib.sha256(sid.encode()).hexdigest() + ".json")
        for sid in ids
    }
    completed = {sid: read_checkpoint(paths[sid], sid, len(pre)) for sid in ids}
    pending = [sid for sid in ids if completed[sid] is None]
    chosen = pending[: a.max_queries] if a.max_queries is not None else pending
    print(
        f"Selected {len(ids)} test structures against {len(pre)} pre-cutoff records: "
        f"{len(ids) * len(pre):,} conceptual pairs. Done={len(ids) - len(pending)}, "
        f"running={len(chosen)}, workers={a.cpus}.",
        flush=True,
    )
    if chosen:
        jobs = [(sid, post[sid], str(paths[sid])) for sid in chosen]
        with ProcessPoolExecutor(
            max_workers=a.cpus,
            initializer=init_worker,
            initargs=(str(pre_path), a.gap_open, a.gap_extend),
        ) as pool:
            futures = {pool.submit(align_one_query, job): job[0] for job in jobs}
            for number, future in enumerate(as_completed(futures), 1):
                sid = futures[future]
                result = future.result()
                print(
                    f"[{number}/{len(chosen)}] {sid}: max identity={result['best_seq_identity']:.4f} "
                    f"hit={result['best_seq_hit']} seconds={result['seconds']:.1f}",
                    flush=True,
                )
                completed[sid] = result
    current = [completed[sid] for sid in ids if completed[sid] is not None]
    pd.DataFrame(current).to_csv(a.out_dir / "global_best_identity.csv", index=False)
    remaining = len(ids) - len(current)
    print(
        f"Finished {len(current)}/{len(ids)} query structures; remaining={remaining}. "
        "global_best_identity.csv is PARTIAL until remaining=0."
    )
    if a.refit_meta:
        if remaining:
            raise ValueError(
                "Cannot refit incomplete identities; rerun without --max-queries to finish"
            )
        refit(
            a.joined_csv,
            pd.DataFrame(current),
            a.out_dir,
            a.cpus,
            a.min_n_r2,
            a.min_n_other,
        )


if __name__ == "__main__":
    main()
