from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

PREDICTORS = ["struct_tmscore", "best_seq_identity", "log_neff", "length", "resolution"]
BETAS = ["beta_0", "beta_1", "beta_2", "beta_3", "beta_4", "beta_5"]
AA = {c: i for i, c in enumerate("-ACDEFGHIKLMNPQRSTVWY")}


def read_msa(path: Path) -> tuple[np.ndarray, str]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "sequence" not in reader.fieldnames:
            raise ValueError("MSA CSV lacks sequence column")
        aligned = []
        for row in reader:
            value = row["sequence"]
            if not value or not value.strip():
                raise ValueError("blank MSA sequence")
            aligned.append("".join(c for c in value.strip() if not c.islower()).upper())
    if not aligned or not aligned[0] or len({len(s) for s in aligned}) != 1:
        raise ValueError(
            "empty MSA or unequal alignment lengths after removing lowercase"
        )
    array = np.asarray([[AA.get(c, 0) for c in row] for row in aligned], dtype=np.int8)
    return array, aligned[0].replace("-", "")


def read_yaml_sequence(path: Path) -> str:
    with path.open() as handle:
        content = yaml.safe_load(handle)
    proteins = [
        entry["protein"] for entry in content["sequences"] if "protein" in entry
    ]
    if len(proteins) != 1 or not proteins[0].get("sequence"):
        raise ValueError(f"Expected exactly one protein sequence in {path}")
    return str(proteins[0]["sequence"]).upper()


def first_msa_query(path: Path) -> tuple[int, str]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "sequence" not in reader.fieldnames:
            raise ValueError("MSA CSV lacks sequence column")
        first = next(reader, None)
        if first is None or not first["sequence"]:
            raise ValueError("empty MSA")
        aligned = "".join(
            c for c in first["sequence"].strip() if not c.islower()
        ).upper()
        return len(aligned), aligned.replace("-", "")


def compute_neff(
    msa: np.ndarray, threshold: float, block: int, ref_block: int
) -> float:
    n, length = msa.shape
    counts = np.zeros(n, dtype=np.int64)
    for i in range(0, n, block):
        subset = msa[i : i + block]
        for j in range(0, n, ref_block):
            other = msa[j : j + ref_block]
            frac = (subset[:, None, :] == other[None, :, :]).sum(2) / length
            counts[i : i + len(subset)] += (frac > threshold).sum(1)
    if np.any(counts < 1):
        raise ValueError("MSA sequence had zero redundancy count")
    return float(np.sum(1.0 / counts))


def msa_job(job: tuple) -> dict:
    (
        split,
        pdb_id,
        old_length,
        old_neff,
        old_log_neff,
        old_msa_length,
        results_dir,
        thr,
        block,
        ref_block,
    ) = job
    root = Path(results_dir) / str(split)
    yaml_path = root / "yaml_inputs" / f"{pdb_id}.yaml"
    msa_path = root / "boltz_results_yaml_inputs" / "msa" / f"{pdb_id}_0.csv"
    out = dict(
        tested_on=split,
        pdb_id=pdb_id,
        fasta_length=old_length,
        length=np.nan,
        msa_length=np.nan,
        msa_n=np.nan,
        neff=np.nan,
        nf=np.nan,
        log_neff=np.nan,
        log_nf=np.nan,
        msa_status="ok",
        msa_path=str(msa_path),
        yaml_path=str(yaml_path),
        neff_source="",
        fasta_minus_modeled=np.nan,
    )
    try:
        modeled = read_yaml_sequence(yaml_path)
        out["length"] = len(modeled)
        out["fasta_minus_modeled"] = old_length - len(modeled)
        msa_len, msa_query = first_msa_query(msa_path)
        out["msa_length"] = msa_len
        if msa_len != len(modeled):
            raise ValueError(
                f"MSA length {msa_len} != Boltz YAML length {len(modeled)}"
            )
        if msa_query != modeled:
            raise ValueError(
                "first MSA query sequence differs from Boltz YAML sequence"
            )
        if (
            np.isfinite(old_log_neff)
            and np.isfinite(old_neff)
            and old_neff > 0
            and np.isfinite(old_msa_length)
            and int(old_msa_length) == msa_len
            and np.isclose(old_log_neff, np.log(old_neff), rtol=1e-8, atol=1e-8)
        ):
            out["neff"] = float(old_neff)
            out["log_neff"] = float(old_log_neff)
            out["neff_source"] = "reused_previous_valid"
        else:
            msa, validated_query = read_msa(msa_path)
            if validated_query != modeled:
                raise ValueError("full MSA parse query differs from Boltz YAML")
            out["msa_n"] = msa.shape[0]
            out["neff"] = compute_neff(msa, thr, block, ref_block)
            out["log_neff"] = math.log(out["neff"])
            out["neff_source"] = "recomputed"
        out["nf"] = out["neff"] / math.sqrt(msa_len)
        out["log_nf"] = math.log(out["nf"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        out["msa_status"] = f"{type(exc).__name__}: {exc}"
        out["neff"] = out["log_neff"] = out["nf"] = out["log_nf"] = np.nan
    return out


def model_job(job: tuple) -> tuple[list[dict], dict, pd.DataFrame]:
    key, df, min_r2, min_other = job
    recycle, layer, target, metric, analysis, bin_label = key
    df = df.copy()
    minimum = min_r2 if metric == "r2" else min_other
    df["exclude_reason"] = "included"
    df.loc[~np.isfinite(df["value"].to_numpy(float)), "exclude_reason"] = (
        "nonfinite_quality"
    )
    low_n = ~np.isfinite(df["n"]) | (df["n"] < minimum)
    df.loc[(df["exclude_reason"] == "included") & low_n, "exclude_reason"] = (
        "too_few_test_rows"
    )
    for predictor in PREDICTORS:
        bad = ~np.isfinite(
            pd.to_numeric(df[predictor], errors="coerce").to_numpy(float)
        )
        df.loc[(df["exclude_reason"] == "included") & bad, "exclude_reason"] = (
            "missing_" + predictor
        )
    kept = df[df["exclude_reason"] == "included"]
    info = dict(
        recycle=recycle,
        layer=layer,
        target=target,
        metric=metric,
        analysis=analysis,
        seqsep_bin=bin_label,
        n_total=len(df),
        n_used=len(kept),
        min_test_rows=minimum,
    )
    coefs = []
    n = len(kept)
    x = np.column_stack([np.ones(n), kept[PREDICTORS].to_numpy(float)])
    y = kept["value"].to_numpy(float)
    rank = np.linalg.matrix_rank(x)
    if n < 20 or rank != 6:
        info.update(status=f"not_estimable: n={n}, rank={rank}/6", meta_r2=np.nan)
    else:
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        resid = y - x @ beta
        xtx_inv = np.linalg.inv(x.T @ x)
        h = ((x @ xtx_inv) * x).sum(axis=1)
        if np.any(h >= 1 - 1e-10):
            info.update(status="not_estimable: HC3 perfect leverage", meta_r2=np.nan)
        else:
            weighted = x * (resid / (1 - h))[:, None]
            se = np.sqrt(
                np.maximum(np.diag(xtx_inv @ (weighted.T @ weighted) @ xtx_inv), 0)
            )
            sst = np.sum((y - y.mean()) ** 2)
            info.update(
                status="ok",
                meta_r2=1 - float(resid @ resid / sst) if sst > 0 else np.nan,
            )
            for i, predictor in enumerate(["intercept"] + PREDICTORS):
                z = beta[i] / se[i] if se[i] else np.nan
                coefs.append(
                    dict(
                        beta=BETAS[i],
                        predictor=predictor,
                        coefficient=float(beta[i]),
                        se_hc3=float(se[i]),
                        ci95_low=float(beta[i] - 1.96 * se[i]),
                        ci95_high=float(beta[i] + 1.96 * se[i]),
                        p_hc3_normal=float(2 * norm.sf(abs(z)))
                        if np.isfinite(z)
                        else np.nan,
                    )
                )
    for reason, count in df["exclude_reason"].value_counts().items():
        info["count_" + reason] = int(count)
    for field, value in info.items():
        df[field] = value
    return [{**info, **row} for row in coefs], info, df


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--joined-csv",
        type=Path,
        required=True,
        help="Existing joined_structure_quality.csv from GLOBAL identity meta run",
    )
    p.add_argument(
        "--identity-csv",
        type=Path,
        required=True,
        help="Complete global_best_identity.csv; prevents old cluster identity reuse",
    )
    p.add_argument("--prep-dir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("meta_quality_corrected"))
    p.add_argument(
        "--tm-no-hit",
        choices=["zero", "drop"],
        default="zero",
        help="zero = operational sentinel for manifest tm_bin=no_hit, NOT measured TM-score",
    )
    p.add_argument("--min-n-r2", type=int, default=20)
    p.add_argument("--min-n-other", type=int, default=10)
    p.add_argument("--msa-identity-thr", type=float, default=0.8)
    p.add_argument("--msa-block", type=int, default=128)
    p.add_argument("--msa-ref-block", type=int, default=512)
    p.add_argument("--cpus", type=int, default=1)
    p.add_argument(
        "--strategy",
        default="traintest",
        help="split_strategy to analyse (traintest, or cv from cv_to_joined.py)",
    )
    a = p.parse_args()
    if a.cpus < 1 or min(a.min_n_r2, a.min_n_other, a.msa_block, a.msa_ref_block) < 1:
        p.error("cpus, min-n and MSA blocks must be positive")
    if not 0 <= a.msa_identity_thr < 1:
        p.error("MSA identity threshold must be in [0,1)")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    joined = pd.read_csv(
        a.joined_csv, keep_default_na=False, na_values=["", "nan", "NaN", "null"]
    )
    required = {
        "split_strategy",
        "tested_on",
        "pdb_id",
        "target_label",
        "target",
        "metric",
        "recycle",
        "layer",
        "analysis",
        "seqsep_bin",
        "n",
        "value",
        "length",
        "neff",
        "log_neff",
        "msa_length",
        "resolution",
    }
    if required - set(joined):
        p.error(f"Joined CSV lacks required columns: {sorted(required - set(joined))}")
    joined = joined[joined["split_strategy"] == a.strategy].copy()
    if joined.empty:
        p.error("No matched-split traintest rows")
    for field in [
        "recycle",
        "layer",
        "n",
        "value",
        "length",
        "neff",
        "log_neff",
        "msa_length",
        "resolution",
    ]:
        joined[field] = pd.to_numeric(joined[field], errors="coerce")
    joined["pdb_id"] = joined["pdb_id"].astype(str)
    selected = sorted(joined["pdb_id"].unique())
    ids = pd.read_csv(a.identity_csv, dtype={"pdb_id": str})
    if (
        not {"pdb_id", "best_seq_identity"}.issubset(ids)
        or ids["pdb_id"].duplicated().any()
    ):
        p.error("Identity file missing columns or has duplicate query IDs")
    if set(ids["pdb_id"]) != set(selected):
        p.error(
            f"Identity file incomplete/mismatched: missing={sorted(set(selected) - set(ids['pdb_id']))[:20]}"
        )
    ids["best_seq_identity"] = pd.to_numeric(ids["best_seq_identity"], errors="coerce")
    if (
        not np.isfinite(ids["best_seq_identity"]).all()
        or not ids["best_seq_identity"].between(0, 1).all()
    ):
        p.error("Identity file contains missing or out-of-range values")
    # Drop any previous identity (it may be cluster-derived) and join global values.
    joined = joined.drop(columns=["best_seq_identity", "best_seq_hit"], errors="ignore")
    joined = joined.merge(
        ids[["pdb_id", "best_seq_identity"]],
        on="pdb_id",
        how="left",
        validate="many_to_one",
    )
    manifest = pd.read_csv(
        a.prep_dir / "novel_similar_manifest_fast.csv", dtype={"pdb_id": str}
    )
    if (
        not {"pdb_id", "tm_bin", "struct_tmscore"}.issubset(manifest)
        or manifest["pdb_id"].duplicated().any()
    ):
        p.error("Manifest must have unique pdb_id and struct_tmscore/tm_bin")
    manifest = manifest[["pdb_id", "tm_bin", "struct_tmscore"]].copy()
    manifest["struct_tmscore"] = pd.to_numeric(
        manifest["struct_tmscore"], errors="coerce"
    )
    manifest["struct_no_hit"] = (
        manifest["tm_bin"].eq("no_hit") & manifest["struct_tmscore"].isna()
    )
    if a.tm_no_hit == "zero":
        manifest.loc[manifest["struct_no_hit"], "struct_tmscore"] = 0.0
    joined = joined.drop(
        columns=["struct_tmscore", "tm_bin", "struct_no_hit"], errors="ignore"
    )
    joined = joined.merge(manifest, on="pdb_id", how="left", validate="many_to_one")
    # Share each test structure's MSA covariate across metrics and bins.
    for field in ("tested_on", "pdb_id"):
        if joined[field].isna().any():
            p.error(f"Missing {field} in joined CSV")
    originals = joined[
        ["tested_on", "pdb_id", "length", "neff", "log_neff", "msa_length"]
    ].drop_duplicates(["tested_on", "pdb_id"])
    jobs = [
        (*row, str(a.results_dir), a.msa_identity_thr, a.msa_block, a.msa_ref_block)
        for row in originals.itertuples(index=False, name=None)
    ]
    if a.cpus == 1:
        msa_rows = [msa_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=a.cpus) as pool:
            msa_rows = list(pool.map(msa_job, jobs))
    msa_df = pd.DataFrame(msa_rows)
    joined = joined.drop(
        columns=[
            "length",
            "neff",
            "nf",
            "log_neff",
            "log_nf",
            "msa_length",
            "msa_n",
            "msa_path",
            "msa_status",
            "fasta_length",
            "fasta_minus_modeled",
            "neff_source",
            "yaml_path",
        ],
        errors="ignore",
    )
    joined = joined.merge(
        msa_df, on=["tested_on", "pdb_id"], how="left", validate="many_to_one"
    )
    print(joined.columns)
    features = joined[
        [
            "tested_on",
            "pdb_id",
            "fasta_length",
            "length",
            "fasta_minus_modeled",
            "msa_length",
            "neff",
            "nf",
            "log_neff",
            "log_nf",
            "msa_status",
            "neff_source",
            "struct_tmscore",
            "struct_no_hit",
            "best_seq_identity",
            "resolution",
        ]
    ].drop_duplicates(["tested_on", "pdb_id"])
    features.to_csv(a.out_dir / "structure_features.csv", index=False)
    joined.to_csv(a.out_dir / "joined_structure_quality.csv", index=False)
    keys = ["recycle", "layer", "target_label", "metric", "analysis", "seqsep_bin"]
    fit_jobs = [
        (key, group, a.min_n_r2, a.min_n_other)
        for key, group in joined.groupby(keys, dropna=False, sort=True)
    ]
    if a.cpus == 1:
        fits = [model_job(job) for job in fit_jobs]
    else:
        with ProcessPoolExecutor(max_workers=a.cpus) as pool:
            fits = list(pool.map(model_job, fit_jobs))
    pd.DataFrame([row for rows, _, _ in fits for row in rows]).to_csv(
        a.out_dir / "meta_coefficients.csv", index=False
    )
    pd.DataFrame([diag for _, diag, _ in fits]).to_csv(
        a.out_dir / "meta_diagnostics.csv", index=False
    )
    pd.concat([audit for _, _, audit in fits], ignore_index=True).to_csv(
        a.out_dir / "inclusion_audit.csv", index=False
    )
    print(
        f"MSA records: {len(msa_df)}, recomputed: {(msa_df['neff_source'] == 'recomputed').sum()}, "
        f"invalid: {(msa_df['msa_status'] != 'ok').sum()}. "
        f"Operational zero-encoded Foldseek no-hits: "
        f"{features['struct_no_hit'].fillna(False).sum() if a.tm_no_hit == 'zero' else 0}. "
        f"Fitted {sum(d['status'] == 'ok' for _, d, _ in fits)}/{len(fits)} models in {a.out_dir}"
    )


if __name__ == "__main__":
    main()
