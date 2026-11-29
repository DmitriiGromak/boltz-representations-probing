from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

KEY_COLS = [
    "split",
    "source_split",
    "target_split",
    "recycle",
    "layer",
    "analysis",
    "split_strategy",
    "target",
    "seqsep_bin",
]
FAMILY_COLS = [c for c in KEY_COLS if c != "analysis"]
SUFF = ["sum_y", "sum_yy", "sum_p", "sum_pp", "sum_py", "sse"]
POOLED = ("r2", "rmse", "pearson_r")
_DEFAULT_PAIRS = [
    "aligned:seq_position_only",
    "aligned:single_concat",
    "aligned:single_repr",
]


def _detect_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def load(paths) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_csv(
            p,
            keep_default_na=False,
            na_values=["", "nan", "NaN"],
            dtype={
                "structure_id": str,
                "seqsep_bin": str,
                "split": str,
                "source_split": str,
                "target_split": str,
                "analysis": str,
                "target": str,
                "metric": str,
                "split_strategy": str,
            },
        )
        if "repeat" not in df.columns:
            df["repeat"] = 0
        if "fold" not in df.columns:
            df["fold"] = -1
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        print(f"[load] dropped {before - len(df)} exact duplicate row(s) (re-runs)")
    return df


def build_group(sub: pd.DataFrame) -> dict:
    sids = np.sort(sub["structure_id"].unique())
    pos = {s: i for i, s in enumerate(sids)}
    S = len(sids)
    macro = {}
    m = sub[~sub["metric"].isin(SUFF)]
    for metric, mm in m.groupby("metric"):
        v = mm.groupby("structure_id")["value"].mean()
        vec = np.full(S, np.nan)
        vec[[pos[s] for s in v.index]] = v.values
        macro[metric] = vec
    A = None
    sf = sub[sub["metric"].isin(SUFF)]
    if len(sf):
        reps = sorted(sf["repeat"].unique())
        rpos = {r: i for i, r in enumerate(reps)}
        A = np.zeros((len(reps), S, 7))
        for j, name in enumerate(SUFF, start=1):
            part = (
                sf[sf["metric"] == name]
                .groupby(["repeat", "structure_id"])["value"]
                .first()
            )
            for (r, s), val in part.items():
                A[rpos[r], pos[s], j] = val
        ncount = (
            sf[sf["metric"] == "sum_y"].groupby(["repeat", "structure_id"])["n"].first()
        )
        for (r, s), val in ncount.items():
            A[rpos[r], pos[s], 0] = val
    return dict(sids=sids, macro=macro, A=A)


def pooled_from_sums(T: np.ndarray) -> dict:
    """T (..., 7) = [n, sum_y, sum_yy, sum_p, sum_pp, sum_py, sse] -> pooled r2 / rmse / pearson_r."""
    n, sy, syy, sp, spp, spy, sse = (T[..., i] for i in range(7))
    with np.errstate(all="ignore"):
        sst = syy - sy**2 / n
        vp = spp - sp**2 / n
        return dict(
            r2=1.0 - sse / sst,
            rmse=np.sqrt(sse / n),
            pearson_r=(spy - sp * sy / n) / np.sqrt(vp * sst),
        )


def _macro_stat(vec, W):
    mask = ~np.isnan(vec)
    v0 = np.where(mask, vec, 0.0)
    with np.errstate(all="ignore"):
        return (W @ v0) / (W @ mask.astype(float))


def _pooled_stat(A, W):
    """A (R, S, 7); W (B, S) -> {metric: (B,)} averaged over repeats."""
    per = [pooled_from_sums(W @ A[r]) for r in range(A.shape[0])]
    return {m: np.nanmean(np.stack([p[m] for p in per]), axis=0) for m in POOLED}


def _ci(boot, alpha):
    b = boot[~np.isnan(boot)]
    if len(b) < 10:
        return float("nan"), float("nan")
    return tuple(np.percentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def _weights(S, n_boot, rng):
    return rng.multinomial(S, np.full(S, 1.0 / S), size=n_boot).astype(np.float64)


def _stats_for(gd, sel, W):
    out = {}
    for metric, vec in gd["macro"].items():
        out[("macro_mean", metric)] = _macro_stat(vec[sel], W)
    if gd["A"] is not None:
        for metric, b in _pooled_stat(gd["A"][:, sel, :], W).items():
            out[("pooled", metric)] = b
    return out


def family_task(args):
    fam_key, subs, pairs, n_boot, alpha, seed = args
    rng = np.random.default_rng(seed)
    gds = {a: build_group(df) for a, df in subs.items()}
    ci_rows, pair_rows = [], []
    famd = dict(zip(FAMILY_COLS, fam_key))

    for a, gd in gds.items():
        S = len(gd["sids"])
        if S < 2:
            continue
        sel = np.arange(S)
        W = _weights(S, n_boot, rng)
        est = _stats_for(gd, sel, np.ones((1, S)))
        boot = _stats_for(gd, sel, W)
        for (stat, metric), b in boot.items():
            lo, hi = _ci(b, alpha)
            ci_rows.append(
                dict(
                    famd,
                    analysis=a,
                    metric=metric,
                    stat=stat,
                    estimate=float(est[(stat, metric)][0]),
                    ci_lo=lo,
                    ci_hi=hi,
                    n_structures=S,
                    n_boot=n_boot,
                )
            )

    for a, b_ in pairs:
        if a not in gds or b_ not in gds:
            continue
        ga, gb = gds[a], gds[b_]
        common, ia, ib = np.intersect1d(ga["sids"], gb["sids"], return_indices=True)
        S = len(common)
        if S < 2:
            continue
        W = _weights(S, n_boot, rng)
        ones = np.ones((1, S))
        ea, eb = _stats_for(ga, ia, ones), _stats_for(gb, ib, ones)
        ba, bb = _stats_for(ga, ia, W), _stats_for(gb, ib, W)
        for k in sorted(set(ba) & set(bb)):
            d = ba[k] - bb[k]
            dv = d[~np.isnan(d)]
            lo, hi = _ci(d, alpha)
            p = (
                float(min(1.0, 2 * min((dv <= 0).mean(), (dv >= 0).mean())))
                if len(dv)
                else float("nan")
            )
            pair_rows.append(
                dict(
                    famd,
                    analysis_a=a,
                    analysis_b=b_,
                    metric=k[1],
                    stat=k[0],
                    estimate_a=float(ea[k][0]),
                    estimate_b=float(eb[k][0]),
                    diff=float(ea[k][0] - eb[k][0]),
                    ci_lo=lo,
                    ci_hi=hi,
                    p_boot=p,
                    n_structures=S,
                    n_boot=n_boot,
                )
            )
    return ci_rows, pair_rows


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--csv",
        nargs="+",
        required=True,
        help="per-structure CSV(s): CV and/or macro_by_structure",
    )
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--paired-out-csv", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument(
        "--alpha", type=float, default=0.05, help="two-sided; 0.05 -> 95%% interval"
    )
    ap.add_argument(
        "--cpus",
        type=int,
        default=None,
        help="worker processes (default: all available)",
    )
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="keep only these split_strategy values",
    )
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="keep only these per-structure metrics "
        "(sufficient statistics are always kept)",
    )
    ap.add_argument(
        "--paired",
        nargs="*",
        default=None,
        help="A:B pairs (diff = A - B); default: aligned vs seq_position_only/single_concat/single_repr",
    )
    a = ap.parse_args()

    df = load(a.csv)
    if a.strategies:
        df = df[df["split_strategy"].isin(a.strategies)]
    if a.targets:
        df = df[df["target"].isin(a.targets)]
    if a.metrics:
        df = df[df["metric"].isin(set(a.metrics) | set(SUFF))]
    pairs = [
        tuple(p.split(":", 1))
        for p in (a.paired if a.paired is not None else _DEFAULT_PAIRS)
    ]
    cpus = a.cpus or _detect_cpu_count()

    tasks = []
    for fam_key, fam in df.groupby(FAMILY_COLS, sort=True, dropna=False):
        subs = {an: g for an, g in fam.groupby("analysis")}
        seed = (zlib.crc32(repr(fam_key).encode()) ^ a.seed) & 0xFFFFFFFF
        tasks.append((fam_key, subs, pairs, a.n_boot, a.alpha, seed))
    print(
        f"[bootstrap_ci] {len(df)} row(s) -> {len(tasks)} famil(ies); n_boot={a.n_boot}, "
        f"{100 * (1 - a.alpha):.0f}% intervals, cpus={cpus}"
    )

    t0 = time.time()
    ci_rows, pair_rows = [], []
    if cpus == 1 or len(tasks) == 1:
        results = map(family_task, tasks)
    else:
        ex = ProcessPoolExecutor(max_workers=min(cpus, len(tasks)))
        results = ex.map(family_task, tasks, chunksize=max(1, len(tasks) // (cpus * 4)))
    for i, (c, p) in enumerate(results, 1):
        ci_rows += c
        pair_rows += p
        if i % 50 == 0 or i == len(tasks):
            print(f"  {i}/{len(tasks)} families ({time.time() - t0:.1f}s)")
    pd.DataFrame(ci_rows).to_csv(a.out_csv, index=False)
    print(f"[bootstrap_ci] wrote {len(ci_rows)} CI row(s) -> {a.out_csv}")
    if a.paired_out_csv:
        pd.DataFrame(pair_rows).to_csv(a.paired_out_csv, index=False)
        print(
            f"[bootstrap_ci] wrote {len(pair_rows)} paired-difference row(s) -> {a.paired_out_csv}"
        )


if __name__ == "__main__":
    main()
