from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

PREDICTORS = ["struct_tmscore", "best_seq_identity", "log_neff", "length", "resolution"]
BETAS = [f"beta_{i}" for i in range(6)]
KEYS = ["recycle", "layer", "target", "metric", "analysis", "seqsep_bin"]


def model_job(job: tuple) -> tuple[list[dict], dict, pd.DataFrame]:
    key, df, min_n, min_structures = job
    df = df.copy()
    df["exclude_reason"] = "included"
    df.loc[~np.isfinite(df["value"].to_numpy(float)), "exclude_reason"] = (
        "nonfinite_quality"
    )
    low_n = ~np.isfinite(df["n"]) | (df["n"] < min_n)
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
    info = dict(zip(KEYS, key))
    info.update(n_total=len(df), n_used=len(kept), min_test_rows=min_n)
    coefs = []
    n = len(kept)
    x = np.column_stack([np.ones(n), kept[PREDICTORS].to_numpy(float)])
    y = kept["value"].to_numpy(float)
    rank = np.linalg.matrix_rank(x) if n else 0
    if n < min_structures or rank != 6:
        info.update(
            status=f"not_estimable: n={n}, rank={rank}/6",
            meta_r2=np.nan,
            mean_rmse=np.nan,
        )
    else:
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        resid = y - x @ beta
        xtx_inv = np.linalg.inv(x.T @ x)
        h = ((x @ xtx_inv) * x).sum(axis=1)
        if np.any(h >= 1 - 1e-10):
            info.update(
                status="not_estimable: HC3 perfect leverage",
                meta_r2=np.nan,
                mean_rmse=np.nan,
            )
        else:
            weighted = x * (resid / (1 - h))[:, None]
            se = np.sqrt(
                np.maximum(np.diag(xtx_inv @ (weighted.T @ weighted) @ xtx_inv), 0)
            )
            sst = np.sum((y - y.mean()) ** 2)
            info.update(
                status="ok",
                mean_rmse=float(y.mean()),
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
    p.add_argument("--probe-csv", type=Path, required=True)
    p.add_argument(
        "--features-csv",
        type=Path,
        required=True,
        help="structure_features.csv from the corrected meta run",
    )
    p.add_argument(
        "--identity-csv",
        type=Path,
        default=None,
        help="Optional complete global_best_identity.csv (overrides identity)",
    )
    p.add_argument("--out-dir", type=Path, default=Path("meta_rmse"))
    p.add_argument("--metric", default="rmse")
    p.add_argument(
        "--strategy",
        default="traintest",
        help="split_strategy rows to use: traintest, or cv (CV repeats are averaged per structure)",
    )
    p.add_argument(
        "--tested-on-column",
        default="target_split",
        help="probe-file column matched to features' tested_on",
    )
    p.add_argument("--min-n", type=int, default=0, help="min per-row test count n")
    p.add_argument("--min-structures", type=int, default=20)
    p.add_argument(
        "--allow-unmatched",
        action="store_true",
        help="drop probe rows without features instead of failing",
    )
    p.add_argument("--cpus", type=int, default=1)
    a = p.parse_args()
    if a.cpus < 1 or a.min_n < 0 or a.min_structures < 7:
        p.error("cpus>=1, min-n>=0, min-structures>=7 required")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    probe = pd.read_csv(
        a.probe_csv,
        dtype={"structure_id": str},
        keep_default_na=False,
        na_values=["", "nan", "NaN", "null"],
    )
    need = {
        "split_strategy",
        "structure_id",
        "metric",
        "value",
        "n",
        "recycle",
        "layer",
        "analysis",
        "target",
        "seqsep_bin",
        a.tested_on_column,
    }
    if need - set(probe):
        p.error(f"Probe CSV lacks columns: {sorted(need - set(probe))}")
    probe = probe[
        (probe["split_strategy"] == a.strategy) & (probe["metric"] == a.metric)
    ].copy()
    if probe.empty:
        p.error(f"No {a.strategy} rows with metric == {a.metric!r}")
    for f in ["recycle", "layer", "n", "value"]:
        probe[f] = pd.to_numeric(probe[f], errors="coerce")
    probe["pdb_id"] = probe["structure_id"].astype(str)
    probe["tested_on"] = probe[a.tested_on_column].astype(str)
    dup_keys = ["tested_on", "pdb_id"] + KEYS
    if probe.duplicated(dup_keys).any():
        n_before = len(probe)
        extra = [
            c
            for c in probe.columns
            if c not in dup_keys + ["value", "n", "repeat", "fold"]
        ]
        agg = {
            "value": ("value", "mean"),
            "n": ("n", "first"),
            "n_repeats": ("value", "size"),
        }
        agg.update({c: (c, "first") for c in extra})
        probe = (
            probe.groupby(dup_keys, dropna=False, sort=False).agg(**agg).reset_index()
        )
        print(
            f"[{a.strategy}] averaged {n_before} rows over repeats/folds -> {len(probe)} rows "
            f"(one per structure); repeats per row: {sorted(probe['n_repeats'].unique())}"
        )
    if (probe["value"] < 0).any():
        print(
            f"WARNING: {(probe['value'] < 0).sum()} negative RMSE values (kept; check source)."
        )

    feats = pd.read_csv(a.features_csv, dtype={"pdb_id": str, "tested_on": str})
    if set(["tested_on", "pdb_id"] + PREDICTORS) - set(feats):
        p.error("Features CSV lacks required columns")
    if feats.duplicated(["tested_on", "pdb_id"]).any():
        p.error("Duplicate (tested_on, pdb_id) in features CSV")
    feats = feats[["tested_on", "pdb_id"] + PREDICTORS]

    if a.identity_csv is not None:
        ids = pd.read_csv(a.identity_csv, dtype={"pdb_id": str})
        if ids["pdb_id"].duplicated().any():
            p.error("Duplicate pdb_id in identity CSV")
        missing = set(probe["pdb_id"]) - set(ids["pdb_id"])
        if missing:
            p.error(f"Identity file incomplete: missing {sorted(missing)[:20]}")
        ids["best_seq_identity"] = pd.to_numeric(
            ids["best_seq_identity"], errors="coerce"
        )
        if not ids["best_seq_identity"].between(0, 1).all():
            p.error("Identity file has missing/out-of-range values")
        feats = feats.drop(columns="best_seq_identity").merge(
            ids[["pdb_id", "best_seq_identity"]],
            on="pdb_id",
            how="left",
            validate="many_to_one",
        )

    merged = probe.merge(
        feats,
        on=["tested_on", "pdb_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = merged["_merge"] == "left_only"
    if unmatched.any():
        msg = (
            f"{unmatched.sum()} probe rows ({merged.loc[unmatched, 'pdb_id'].nunique()} structures) "
            f"have no features; examples: "
            f"{merged.loc[unmatched, ['tested_on', 'pdb_id']].drop_duplicates().head(10).values.tolist()}"
        )
        if not a.allow_unmatched:
            p.error(
                msg
                + ". Check --tested-on-column or pass --allow-unmatched. For --strategy cv the "
                "features CSV must come from boltz_probing.analysis.prepare_meta_covariates --strategy cv, which "
                "covers every CV structure, not only the held-out ones."
            )
        print("WARNING:", msg)
        merged = merged[~unmatched]
    merged = merged.drop(columns="_merge")
    merged.to_csv(a.out_dir / "joined_rmse_features.csv", index=False)

    jobs = [
        (key, g, a.min_n, a.min_structures)
        for key, g in merged.groupby(KEYS, dropna=False, sort=True)
    ]
    if a.cpus == 1:
        fits = [model_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=a.cpus) as pool:
            fits = list(
                pool.map(model_job, jobs, chunksize=max(1, len(jobs) // (a.cpus * 8)))
            )
    pd.DataFrame([r for rows, _, _ in fits for r in rows]).to_csv(
        a.out_dir / "meta_coefficients.csv", index=False
    )
    pd.DataFrame([d for _, d, _ in fits]).to_csv(
        a.out_dir / "meta_diagnostics.csv", index=False
    )
    pd.concat([audit for _, _, audit in fits], ignore_index=True).to_csv(
        a.out_dir / "inclusion_audit.csv", index=False
    )
    print(
        f"Fitted {sum(d['status'] == 'ok' for _, d, _ in fits)}/{len(fits)} models "
        f"({len(merged)} rows, {merged['pdb_id'].nunique()} structures) in {a.out_dir}"
    )


if __name__ == "__main__":
    main()
