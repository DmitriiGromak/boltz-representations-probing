import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd


def verdict(lo, hi, d):
    if lo > -d and hi < d:
        return "equivalent"
    if (lo > 0 or hi < 0) and max(abs(lo), abs(hi)) > d:
        return "different"
    return "inconclusive"


def summarise(item):
    key, g = item
    v = g["verdict"].value_counts()
    return dict(
        zip(["analysis_a", "analysis_b", "target", "metric"], key),
        n_cells=len(g),
        equivalent=int(v.get("equivalent", 0)),
        different=int(v.get("different", 0)),
        inconclusive=int(v.get("inconclusive", 0)),
        mean_diff=g["diff"].mean(),
        max_abs_diff=g["diff"].abs().max(),
        worst_layer=g.loc[g["diff"].abs().idxmax(), "layer"],
    )


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def add_delta(df, delta, delta_rel, delta_min):
    if delta_rel is None:
        df["delta"] = delta
        return df
    grp = [
        "analysis_a",
        "analysis_b",
        "target",
        "metric",
        "stat",
        "recycle",
        "seqsep_bin",
    ]
    rng = df.groupby(grp)["estimate_a"].transform(lambda s: s.max() - s.min())
    df["delta"] = np.maximum(delta_rel * rng, delta_min)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--delta",
        type=float,
        default=0.01,
        help="fixed margin (used if --delta-rel not set)",
    )
    ap.add_argument(
        "--delta-rel",
        type=float,
        default=None,
        help="margin as a fraction of the metric's range across layers (per target/metric/bin)",
    )
    ap.add_argument(
        "--delta-min", type=float, default=1e-3, help="floor for the data-scaled margin"
    )
    ap.add_argument("--stat", default="macro_mean")
    ap.add_argument(
        "--metrics", nargs="+", default=None, help="default: all metrics in the file"
    )
    ap.add_argument("--report-recycle", type=int, default=1)
    ap.add_argument("--report-layer", type=int, default=63)
    ap.add_argument("--cpus", type=int, default=1)
    a = ap.parse_args()
    raw = pd.read_csv(
        a.paired_csv,
        keep_default_na=False,
        na_values=["", "nan", "NaN"],
        dtype={"seqsep_bin": str},
    )
    for c in ["recycle", "layer"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    df = raw[raw["stat"] == a.stat].copy()
    if a.metrics:
        df = df[df["metric"].isin(a.metrics)]
    df = add_delta(df, a.delta, a.delta_rel, a.delta_min)
    df["verdict"] = [
        verdict(l, h, d) for l, h, d in zip(df["ci_lo"], df["ci_hi"], df["delta"])
    ]
    df["p_holm"] = np.nan
    for _, idx in df.groupby(["analysis_a", "analysis_b", "metric"]).groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_boot"].fillna(1.0))

    items = list(df.groupby(["analysis_a", "analysis_b", "target", "metric"]))
    if a.cpus == 1:
        rows = [summarise(i) for i in items]
    else:
        with ProcessPoolExecutor(max_workers=a.cpus) as ex:
            rows = list(
                ex.map(summarise, items, chunksize=max(1, len(items) // (a.cpus * 4)))
            )

    os.makedirs(a.out_dir, exist_ok=True)
    df.to_csv(f"{a.out_dir}/paired_with_verdicts.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{a.out_dir}/paired_summary.csv", index=False)
    df[df["verdict"] == "different"].sort_values(
        "diff", key=abs, ascending=False
    ).to_csv(f"{a.out_dir}/paired_different_cells.csv", index=False)

    rep = df[(df["recycle"] == a.report_recycle) & (df["layer"] == a.report_layer)]
    rep = rep.sort_values(
        ["analysis_a", "analysis_b", "target", "seqsep_bin", "metric"]
    )
    cols = [
        "analysis_a",
        "analysis_b",
        "split",
        "source_split",
        "target_split",
        "split_strategy",
        "target",
        "seqsep_bin",
        "metric",
        "estimate_a",
        "estimate_b",
        "diff",
        "ci_lo",
        "ci_hi",
        "delta",
        "verdict",
        "p_boot",
        "p_holm",
        "n_structures",
    ]
    rep = rep[[c for c in cols if c in rep]].copy()
    rep["diff_signed"] = rep["diff"].map(lambda x: f"{x:+.4f}")
    rep.to_csv(
        f"{a.out_dir}/report_recycle{a.report_recycle}_layer{a.report_layer}.csv",
        index=False,
    )
    if rep.empty:
        print(
            f"No rows for recycle={a.report_recycle}, layer={a.report_layer}; "
            f"available layers: {sorted(raw['layer'].dropna().unique())[:20]} ..."
        )
    else:
        show = [
            "analysis_a",
            "analysis_b",
            "target",
            "seqsep_bin",
            "metric",
            "diff_signed",
            "ci_lo",
            "ci_hi",
            "verdict",
        ]
        print(rep[show].to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
