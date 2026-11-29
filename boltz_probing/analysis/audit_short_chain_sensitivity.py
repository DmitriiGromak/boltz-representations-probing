from pathlib import Path

import numpy as np
import pandas as pd


def main():
    EXP = Path("exp_1_upd_300")
    SUP = Path("paper_latex/supplement")
    features = pd.read_csv(EXP / "results/meta_cv/structure_features.csv")
    identity = pd.read_csv(EXP / "identity/global_best_identity.csv")
    join = features.merge(
        identity[["pdb_id", "best_seq_identity"]],
        on="pdb_id",
        suffixes=("_fit", "_reference"),
        how="left",
        validate="one_to_one",
    )
    if not np.allclose(
        join.best_seq_identity_fit, join.best_seq_identity_reference, atol=1e-10
    ):
        raise ValueError(
            "Meta-regression feature export uses an unexpected identity source"
        )
    features[
        [
            "tested_on",
            "pdb_id",
            "length",
            "neff",
            "log_neff",
            "struct_tmscore",
            "struct_no_hit",
            "best_seq_identity",
            "resolution",
        ]
    ].to_csv(SUP / "meta_regression_structure_covariates.csv", index=False)

    lengths = pd.read_csv(SUP / "sampling_features.csv")
    short = set(lengths[lengths.length.lt(50)].structure_id)
    parts = []
    targets = {
        "contact": "pr_auc",
        "min_atom_contact": "pr_auc",
        "distance": "rmse",
        "min_atom_distance": "rmse",
    }
    cols = [
        "split",
        "target",
        "metric",
        "recycle",
        "layer",
        "seqsep_bin",
        "structure_id",
        "analysis",
        "value",
    ]
    for chunk in pd.read_csv(
        EXP / "results/probe_cv_both.csv",
        usecols=cols,
        low_memory=False,
        chunksize=500_000,
    ):
        data = chunk.query(
            'split == "novel_both" and recycle == 1 and layer == 63 and analysis == "aligned"'
        )
        parts.append(data[data.target.map(targets).eq(data.metric)])
    full = pd.concat(parts, ignore_index=True)
    full = full.assign(short=full.structure_id.isin(short))
    rows = []
    for (target, metric, b), group in full.groupby(["target", "metric", "seqsep_bin"]):
        values = group.value.dropna()
        retained = group.loc[~group.short, "value"].dropna()
        rows.append(
            dict(
                target=target,
                metric=metric,
                bin=b,
                native_n=len(values),
                n_at_least_50=len(retained),
                native=values.mean(),
                evaluated_at_least_50=retained.mean(),
                evaluation_only_change=retained.mean() - values.mean(),
            )
        )
    result = pd.DataFrame(rows)
    result.to_csv(SUP / "short_chain_eval_only_sensitivity.csv", index=False)
    print(result[result.bin.eq("12+")].to_string(index=False))


if __name__ == "__main__":
    main()
