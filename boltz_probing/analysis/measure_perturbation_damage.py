from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import multiprocessing as mp
import re
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import norm as _norm

SPLITS = ["similar_both", "seq_novel_but_struct_hit", "novel_both"]
BINS = ["0-7", "7-12", "12+", "all"]
FAMILIES = {
    "cv": dict(
        file="probe_cv_by_structure.csv", strategy="cv", baseline="seq_position_only"
    ),
    "orient": dict(
        file="probe_orient_by_structure.csv",
        strategy="orient_cv",
        baseline="geom_baseline",
    ),
    "chem": dict(
        file="probe_chem_by_structure.csv", strategy="chem_cv", baseline="geom_baseline"
    ),
}
POINT_ORDER = ["msa", "embed", "p0_l31", "p0_end", "p1_l31"]
NORMS = ("gain", "std")
VARIANTS = ("novelty", "equal")
MEASURES = ("rate", "abs")
CELL_RE = re.compile(
    r"^pt-(msa|embed|p\d+_l\d+|p\d+_end)_(gaussian|mean|shuffle|col_shuffle|row_drop)"
    r"_a([0-9.eE+\-]+)_d(\d+)(?:_t(pair|single|both))?$"
)
USECOLS = [
    "target_split",
    "recycle",
    "layer",
    "analysis",
    "split_strategy",
    "target",
    "seqsep_bin",
    "metric",
    "structure_id",
    "value",
]
MIN_VALID_FRAC = 0.975


def detect_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def parse_cell(name):
    m = CELL_RE.match(name)
    if not m:
        return None
    point, mode, alpha, draw, tgt = m.groups()
    return dict(
        name=name,
        point=point,
        mode=mode,
        alpha=float(alpha),
        draw=int(draw),
        target=tgt or "pair",
    )


def affected(point, recycle, layer, last_layer):
    if point in ("msa", "embed"):
        return True
    m = re.fullmatch(r"p(\d+)_l(\d+)", point)
    if m:
        p, l = int(m.group(1)), int(m.group(2))
        return recycle > p or (recycle == p and layer >= l)
    p = int(re.fullmatch(r"p(\d+)_end", point).group(1))
    return recycle > p or (recycle == p and layer >= last_layer)


def load_family(path, fam, analyses, bins):
    cfg = FAMILIES[fam]
    parts = []
    for ch in pd.read_csv(
        path,
        usecols=USECOLS,
        dtype=str,
        keep_default_na=False,
        na_values=["", "nan", "NaN"],
        chunksize=1_000_000,
    ):
        ch = ch[
            (ch["split_strategy"] == cfg["strategy"])
            & ch["analysis"].isin(analyses)
            & ch["target_split"].isin(SPLITS)
        ]
        if fam == "cv":
            ch = ch[ch["metric"].isin(["pr_auc", "rmse"])]
        elif fam == "orient":
            ch = ch[ch["metric"] == "mae"]
        else:
            ch = ch[(ch["metric"] == "nll_bits") & (ch["target"] == "chem_all")]
        if len(ch):
            parts.append(ch)
    if not parts:
        return pd.DataFrame(
            columns=[
                "split",
                "recycle",
                "layer",
                "analysis",
                "target",
                "bin",
                "structure_id",
                "value",
                "metric",
            ]
        )
    df = pd.concat(parts, ignore_index=True)
    if fam == "cv":
        has_pr = set(df.loc[df["metric"] == "pr_auc", "target"])
        keep = ((df["metric"] == "pr_auc") & df["target"].isin(has_pr)) | (
            (df["metric"] == "rmse") & ~df["target"].isin(has_pr)
        )
        df = df[keep]
    df["bin"] = df["seqsep_bin"].fillna("n/a").replace({"n/a": "all"})
    df = df[df["bin"].isin(bins)]
    for c in ("recycle", "layer", "value"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["recycle", "layer"])
    df["recycle"] = df["recycle"].astype(int)
    df["layer"] = df["layer"].astype(int)
    df = df.rename(columns={"target_split": "split"})
    g = [
        "split",
        "recycle",
        "layer",
        "analysis",
        "target",
        "bin",
        "structure_id",
        "metric",
    ]
    return df.groupby(g, as_index=False, sort=False)["value"].mean()


def to_array(df, keys_mi, sidx, S, sign):
    A = np.full((len(keys_mi), S), np.nan)
    if df.empty:
        return A
    ki = keys_mi.get_indexer(
        pd.MultiIndex.from_arrays([df["target"], df["bin"], df["recycle"], df["layer"]])
    )
    si = df["structure_id"].map(sidx).to_numpy(dtype=float)
    sg = df["target"].map(sign).to_numpy(dtype=float)
    ok = (ki >= 0) & ~np.isnan(si)
    A[ki[ok], si[ok].astype(int)] = (df["value"].to_numpy(float) * sg)[ok]
    return A


def build_ref(clean_dir, fam, aligned, bins):
    cfg = FAMILIES[fam]
    path = Path(clean_dir) / cfg["file"]
    df = load_family(path, fam, {aligned, cfg["baseline"]}, bins)
    al, ba = df[df["analysis"] == aligned], df[df["analysis"] == cfg["baseline"]]
    if al.empty:
        raise SystemExit(f"[{fam}] clean cell has no '{aligned}' rows in {path}")
    metric_of = al.groupby("target")["metric"].first().to_dict()
    sign = {t: (-1.0 if m == "pr_auc" else 1.0) for t, m in metric_of.items()}
    print(
        f"[{fam}] target -> metric: "
        + ", ".join(f"{t}:{m}" for t, m in sorted(metric_of.items()))
    )
    keys = sorted(set(zip(al["target"], al["bin"], al["recycle"], al["layer"])))
    keys_mi = pd.MultiIndex.from_tuples(keys)
    structs, L, base = {}, {}, {}
    bkeys = sorted(set(zip(ba["target"], ba["bin"])))
    bmi = pd.MultiIndex.from_tuples(bkeys) if bkeys else None
    if ba.empty:
        print(
            f"[{fam}] WARNING: no '{cfg['baseline']}' rows in the clean cell -> gain damage unavailable"
        )
    else:
        spread = ba.groupby(["split", "target", "bin", "structure_id"])["value"].agg(
            lambda x: x.max() - x.min()
        )
        if np.nanmax(spread.to_numpy(float)) > 1e-6:
            print(
                f"[{fam}] WARNING: baseline varies across checkpoints (max range {np.nanmax(spread):.3g}); "
                f"its checkpoint mean is used"
            )
    bidx = np.full(len(keys), -1)
    if bmi is not None:
        bset = set(bkeys)
        bidx = np.array(
            [bmi.get_loc((k[0], k[1])) if (k[0], k[1]) in bset else -1 for k in keys]
        )
    for sp in SPLITS:
        s_al = al[al["split"] == sp]
        ids = sorted(set(s_al["structure_id"]))
        structs[sp] = ids
        sidx = {s: i for i, s in enumerate(ids)}
        L[sp] = to_array(s_al, keys_mi, sidx, len(ids), sign)
        if bmi is not None:
            s_ba = (
                ba[ba["split"] == sp]
                .groupby(["target", "bin", "structure_id"], as_index=False)["value"]
                .mean()
            )
            Bm = np.full((len(bkeys), len(ids)), np.nan)
            ki = bmi.get_indexer(
                pd.MultiIndex.from_arrays([s_ba["target"], s_ba["bin"]])
            )
            si = s_ba["structure_id"].map(sidx).to_numpy(dtype=float)
            sg = s_ba["target"].map(sign).to_numpy(dtype=float)
            ok = (ki >= 0) & ~np.isnan(si) & ~np.isnan(sg)
            Bm[ki[ok], si[ok].astype(int)] = (s_ba["value"].to_numpy(float) * sg)[ok]
            base[sp] = Bm
    return dict(
        fam=fam,
        keys=keys,
        sign=sign,
        metric=metric_of,
        structs=structs,
        L=L,
        base=base,
        bidx=bidx,
    )


def make_weights(split, S, B, seed):
    rng = np.random.default_rng(zlib.crc32(f"{seed}|{split}|{S}".encode()))
    W = rng.multinomial(S, np.full(S, 1.0 / S), size=B).astype(np.float64)
    return np.vstack([np.ones((1, S)), W])


def wm(W, A):
    m = ~np.isnan(A)
    num = np.where(m, A, 0.0) @ W.T
    den = m.astype(np.float64) @ W.T
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
    r[den <= 0] = np.nan
    return r


def split_damage(Lc, Ln, Fe, W, std_scale):
    m3 = ~np.isnan(Lc) & ~np.isnan(Ln)
    if Fe is not None:
        m3 &= ~np.isnan(Fe)
    Lc2, Ln2 = np.where(m3, Lc, np.nan), np.where(m3, Ln, np.nan)
    gain = np.full((Lc.shape[0], W.shape[0]), np.nan)
    if Fe is not None:
        Fe2 = np.where(m3, Fe, np.nan)
        C, N, F = wm(W, Lc2), wm(W, Ln2), wm(W, Fe2)
        den = F - C
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (N - C) / den
        g[~(den > 0)] = np.nan
        frac = (den[:, 1:] > 0).mean(1) if den.shape[1] > 1 else np.ones(den.shape[0])
        keep = (den[:, 0] > 0) & (frac >= MIN_VALID_FRAC)
        g[~keep] = np.nan
        gain = g
    D = Ln2 - Lc2
    mu = wm(W, D)
    v = np.maximum(wm(W, D * D) - mu * mu, 0.0)
    if std_scale == "clean":
        sc = np.sqrt(np.maximum(wm(W, Lc2 * Lc2) - wm(W, Lc2) ** 2, 0.0))
    else:
        sc = np.sqrt(v)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = mu / sc
    zero = (sc < 1e-12) & (np.abs(mu) < 1e-12)
    d[zero] = 0.0
    d[(sc < 1e-12) & ~zero] = np.nan
    return gain, d


def damage_task(args):
    ref, cell_dir, cell_name, fam, aligned, bins, B, seed, std_scale, cache = args
    if Path(cache).exists():
        return cache
    df = load_family(Path(cell_dir) / FAMILIES[fam]["file"], fam, {aligned}, bins)
    keys_mi = pd.MultiIndex.from_tuples(ref["keys"])
    gains, stds = [], []
    for sp in SPLITS:
        S = len(ref["structs"][sp])
        sidx = {s: i for i, s in enumerate(ref["structs"][sp])}
        Ln = to_array(df[df["split"] == sp], keys_mi, sidx, S, ref["sign"])
        Fe = None
        if sp in ref["base"]:
            Fe = np.full(Ln.shape, np.nan)
            ok = ref["bidx"] >= 0
            Fe[ok] = ref["base"][sp][ref["bidx"][ok]]
        W = make_weights(sp, S, B, seed)
        g, d = split_damage(ref["L"][sp], Ln, Fe, W, std_scale)
        gains.append(g)
        stds.append(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gain = np.nanmean(np.stack(gains), axis=0)
        std = np.nanmean(np.stack(stds), axis=0)
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, gain=gain.astype(np.float32), std=std.astype(np.float32))
    return cache


def hc3_fit(X, y):
    n, p = X.shape
    if n < max(20, p + 5) or np.linalg.matrix_rank(X) != p:
        return None
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    h = ((X @ xtx_inv) * X).sum(1)
    if np.any(h >= 1 - 1e-10):
        return None
    wgt = X * (res / (1 - h))[:, None]
    V = xtx_inv @ (wgt.T @ wgt) @ xtx_inv
    sst = np.sum((y - y.mean()) ** 2)
    return beta, V, (1 - float(res @ res) / sst) if sst > 0 else np.nan


def load_features(a):
    f = pd.read_csv(a.features_csv, dtype={"pdb_id": str, "tested_on": str})
    need = {"pdb_id", "struct_tmscore", "best_seq_identity"}
    if need - set(f):
        raise SystemExit(f"{a.features_csv} lacks columns {sorted(need - set(f))}")
    key = ["tested_on", "pdb_id"] if "tested_on" in f else ["pdb_id"]
    n0 = len(f)
    f = f.drop_duplicates(key)
    if len(f) < n0:
        print(f"[features] dropped {n0 - len(f)} duplicate {key} row(s)")
    for c in (
        "struct_tmscore",
        "best_seq_identity",
        "log_neff",
        "length",
        "resolution",
    ):
        if c in f:
            f[c] = pd.to_numeric(f[c], errors="coerce")
    if a.identity_csv:
        ids = pd.read_csv(a.identity_csv, dtype={"pdb_id": str})
        ids["best_seq_identity"] = pd.to_numeric(
            ids["best_seq_identity"], errors="coerce"
        )
        f = f.drop(columns="best_seq_identity").merge(
            ids[["pdb_id", "best_seq_identity"]], on="pdb_id", how="left"
        )
        print("[features] best_seq_identity overridden by --identity-csv")
    if "struct_no_hit" in f:
        nohit = f["struct_no_hit"].astype(str).str.lower().isin(["true", "1"])
        how = (
            "their TM-score is set to missing (--tm-no-hit drop)"
            if a.tm_no_hit == "drop"
            else "TM-score used as stored in the file"
        )
        print(
            f"[features] {int(nohit.sum())} structure(s) flagged struct_no_hit; {how}"
        )
        if a.tm_no_hit == "drop":
            f.loc[nohit, "struct_tmscore"] = np.nan
    covs = (
        a.covariates
        if a.covariates is not None
        else [c for c in ("log_neff", "length", "resolution") if c in f]
    )
    miss = [c for c in covs if c not in f]
    if miss:
        raise SystemExit(f"{a.features_csv} lacks covariates {miss}")
    print(
        "[features] predictors: struct_tmscore, best_seq_identity"
        + "".join(f", {c}" for c in covs)
    )
    return f, key, list(covs)


def feature_coverage(refs, feats, key, covariates):
    pred = ["struct_tmscore", "best_seq_identity"] + list(covariates)
    ref = next(iter(refs.values()))
    for sp in SPLITS:
        d = pd.DataFrame({"tested_on": sp, "pdb_id": ref["structs"][sp]}).merge(
            feats[key + pred], on=key, how="left"
        )
        ok = int(np.isfinite(d[pred].to_numpy(float)).all(1).sum())
        print(f"[features] split {sp}: {ok}/{len(d)} structures have all predictors")


def novelty_weights(refs, feats, key, covariates, alpha_w):
    pred = ["struct_tmscore", "best_seq_identity"] + list(covariates)
    rows = []
    for fam, ref in refs.items():
        tb = sorted({(k[0], k[1]) for k in ref["keys"]})
        for t, b in tb:
            idx = [i for i, k in enumerate(ref["keys"]) if k[0] == t and k[1] == b]
            recs = []
            for sp in SPLITS:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    y = np.nanmean(ref["L"][sp][idx], axis=0)
                for sid, v in zip(ref["structs"][sp], y):
                    if np.isfinite(v):
                        recs.append((sp, sid, v))
            d = pd.DataFrame(recs, columns=["tested_on", "pdb_id", "y"])
            row = dict(
                family=fam,
                target=t,
                bin=b,
                metric=ref["metric"].get(t, ""),
                n_rows=len(d),
            )
            d = d.merge(feats[key + pred], on=key, how="left")
            d = d[np.isfinite(d[pred].to_numpy(float)).all(1)]
            y = d["y"].to_numpy(float)
            row["n_used"] = int(len(d))
            fit = None
            if len(d) >= 20:
                Xp = d[pred].to_numpy(float)
                X = np.column_stack([np.ones(len(y)), Xp])
                fit = hc3_fit(X, y)
            if fit is None:
                row.update(status="not_estimable", weight_raw=0.0)
                rows.append(row)
                continue
            beta, V, r2 = fit
            c = np.zeros(len(beta))
            c[1] = np.percentile(Xp[:, 0], 10) - np.percentile(Xp[:, 0], 90)
            c[2] = np.percentile(Xp[:, 1], 10) - np.percentile(Xp[:, 1], 90)
            sdy = float(np.std(y, ddof=1))
            e, se = float(c @ beta) / sdy, float(np.sqrt(max(c @ V @ c, 0.0))) / sdy
            z = e / se if se > 0 else np.nan
            p = float(2 * _norm.sf(abs(z))) if np.isfinite(z) else np.nan
            row.update(
                status="ok",
                meta_r2=r2,
                beta_tm=float(beta[1]),
                se_tm=float(np.sqrt(V[1, 1])),
                beta_identity=float(beta[2]),
                se_identity=float(np.sqrt(V[2, 2])),
                e_joint_sd=e,
                se_e_joint=se,
                p_joint=p,
                weight_raw=e if (e > 0 and p < alpha_w) else 0.0,
            )
            rows.append(row)
    w = pd.DataFrame(rows)
    w["weight_novelty"] = 0.0
    w["fallback_equal"] = 0
    for (fam, b), g in w.groupby(["family", "bin"]):
        tot = g["weight_raw"].sum()
        if tot > 0:
            w.loc[g.index, "weight_novelty"] = g["weight_raw"] / tot
        else:
            w.loc[g.index, "weight_novelty"] = 1.0 / len(g)
            w.loc[g.index, "fallback_equal"] = 1
    w["weight_equal"] = w.groupby(["family", "bin"])["target"].transform(
        lambda s: 1.0 / len(s)
    )
    return w


def _ci(v):
    return (
        np.nanpercentile(v[1:], [2.5, 97.5])
        if np.isfinite(v[1:]).any()
        else (np.nan, np.nan)
    )


def capability_tables(vec, grid, last_layer, alphas_ok, min_age):
    """vec: (fam, norm, variant, bin, point, mode, alpha, recycle, layer) -> bootstrap vector (B+1,) of the family damage.
    -> (long table, top table)."""
    traj = {}
    for (fam, norm, variant, b, point, mode, alpha, r, l), v in vec.items():
        if alphas_ok is not None and alpha not in alphas_ok:
            continue
        if affected(point, r, l, last_layer):
            traj.setdefault((fam, norm, variant, b, point, mode, alpha), []).append(
                ((r, l), v)
            )
    acc = {}
    for (fam, norm, variant, b, point, mode, alpha), lst in traj.items():
        lst.sort(key=lambda x: x[0])
        for i in range(1, len(lst)):
            prev, cur = lst[i - 1][1], lst[i][1]
            okp = prev > 0
            if not (
                np.isfinite(prev[0])
                and prev[0] > 0
                and okp[1:].mean() >= MIN_VALID_FRAC
            ):
                continue
            drop = prev - cur
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = drop / prev
            rate = np.where(okp, rate, np.nan)
            drop = np.where(okp, drop, np.nan)
            ck = lst[i][0]
            for meas, arr in (("rate", rate), ("abs", drop)):
                acc.setdefault(
                    ((fam, norm, variant, b, mode, point, "point"), ck, meas), []
                ).append(arr)
                if i >= min_age:
                    acc.setdefault(
                        ((fam, norm, variant, b, mode, "all", "pooled"), ck, meas), []
                    ).append(arr)
    rows, pooled = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for ((fam, norm, variant, b, mode, point, scope), (r, l), meas), vs in sorted(
            acc.items()
        ):
            v = np.nanmean(np.stack(vs), axis=0)
            lo, hi = _ci(v)
            rows.append(
                dict(
                    family=fam,
                    norm=norm,
                    weights=variant,
                    bin=b,
                    mode=mode,
                    point=point,
                    scope=scope,
                    recycle=r,
                    layer=l,
                    measure=meas,
                    capability=v[0],
                    ci_lo=lo,
                    ci_hi=hi,
                    n_trajectories=len(vs),
                )
            )
            if scope == "pooled":
                pooled.setdefault((fam, norm, variant, b, mode, meas), {})[(r, l)] = v
    prev_of = {c: (grid[i - 1] if i else None) for i, c in enumerate(grid)}
    top = []
    for k, d in sorted(pooled.items()):
        items = sorted(
            ((c, v) for c, v in d.items() if np.isfinite(v[0])), key=lambda x: -x[1][0]
        )
        for rank, (c, v) in enumerate(items[:3], 1):
            lo, hi = _ci(v)
            p = np.nan
            if rank == 1 and len(items) > 1:
                diff = v - items[1][1]
                p = (
                    float(np.mean(diff[1:][np.isfinite(diff[1:])] <= 0))
                    if np.isfinite(diff[1:]).any()
                    else np.nan
                )
            pc = prev_of.get(c)
            top.append(
                dict(
                    zip(["family", "norm", "weights", "bin", "mode", "measure"], k),
                    rank=rank,
                    recycle=c[0],
                    layer=c[1],
                    step=f"{pc[0]}:{pc[1]} -> {c[0]}:{c[1]}" if pc else "",
                    capability=v[0],
                    ci_lo=lo,
                    ci_hi=hi,
                    p_not_better_than_next=p,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(top)


def combine(out_dir, refs, cells, wdf, last_layer, B, imp_alphas, min_age):
    wmap = {}
    for r in wdf.itertuples():
        wmap[(r.family, r.bin, "novelty", r.target)] = r.weight_novelty
        wmap[(r.family, r.bin, "equal", r.target)] = r.weight_equal
    store = {}
    for fam, ref in refs.items():
        keys = ref["keys"]
        groups = {}
        for i, (t, b, r, l) in enumerate(keys):
            groups.setdefault((b, r, l), ([], []))
            groups[(b, r, l)][0].append(i)
            groups[(b, r, l)][1].append(t)
        for c in cells:
            f = Path(out_dir) / "_cache" / f"{c['name']}__{fam}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            for norm in NORMS:
                D = z[norm].astype(np.float64)
                for variant in VARIANTS:
                    for (b, r, l), (rows, targs) in groups.items():
                        w = np.array(
                            [wmap.get((fam, b, variant, t), 0.0) for t in targs]
                        )
                        X = D[rows]
                        ok = ~np.isnan(X)
                        num = np.nansum(w[:, None] * X, axis=0)
                        den = (w[:, None] * ok).sum(0)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            sc = np.where(den > 0, num / den, np.nan)
                        store.setdefault(
                            (
                                fam,
                                norm,
                                variant,
                                b,
                                c["point"],
                                c["mode"],
                                c["alpha"],
                                r,
                                l,
                            ),
                            [],
                        ).append(sc)
    ck, sanity = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vec = {k: np.nanmean(np.stack(v), axis=0) for k, v in store.items()}
        for (fam, norm, variant, b, point, mode, alpha, r, l), v in sorted(vec.items()):
            aff = affected(point, r, l, last_layer)
            lo, hi = _ci(v)
            ck.append(
                dict(
                    family=fam,
                    norm=norm,
                    weights=variant,
                    bin=b,
                    point=point,
                    mode=mode,
                    alpha=alpha,
                    recycle=r,
                    layer=l,
                    affected=int(aff),
                    damage=v[0],
                    ci_lo=lo,
                    ci_hi=hi,
                )
            )
            if not aff and np.isfinite(v[0]):
                sanity.append(
                    dict(
                        family=fam,
                        norm=norm,
                        weights=variant,
                        bin=b,
                        point=point,
                        mode=mode,
                        alpha=alpha,
                        recycle=r,
                        layer=l,
                        abs_damage_upstream=abs(v[0]),
                    )
                )
    out = Path(out_dir)
    ckdf = pd.DataFrame(ck)
    ckdf.to_csv(out / "damage_by_checkpoint.csv", index=False)
    grid = sorted(set(zip(ckdf["recycle"], ckdf["layer"])))
    cap, top = capability_tables(vec, grid, last_layer, imp_alphas, min_age)
    cap.to_csv(out / "capability_by_checkpoint.csv", index=False)
    top.to_csv(out / "capability_top.csv", index=False)
    pooled = cap[cap["scope"] == "pooled"]
    print(
        f"[capability] {len(cap)} row(s); injections behind a pooled point: "
        f"{int(pooled['n_trajectories'].min()) if len(pooled) else 0}..{int(pooled['n_trajectories'].max()) if len(pooled) else 0}"
    )
    sd = pd.DataFrame(sanity)
    sd.to_csv(out / "sanity_upstream.csv", index=False)
    if len(sd) and sd["abs_damage_upstream"].max() > 1e-6:
        print(
            f"[sanity] WARNING: {int((sd['abs_damage_upstream'] > 1e-6).sum())} upstream (unaffected) checkpoint "
            f"value(s) differ from the clean run (max {sd['abs_damage_upstream'].max():.3g}); see sanity_upstream.csv"
        )
    else:
        print("[sanity] upstream checkpoints reproduce the clean run (damage 0)")


MODE_COLORS = {
    "gaussian": "#1f77b4",
    "col_shuffle": "#ff7f0e",
    "mean": "#2ca02c",
    "shuffle": "#9467bd",
    "row_drop": "#8c564b",
}
POINT_STYLES = {
    "msa": "-",
    "embed": "--",
    "p0_l31": ":",
    "p0_end": "-.",
    "p1_l31": (0, (1, 3)),
}


def coordinates(grid):
    pts = sorted(set(map(tuple, grid)))
    pos = {p: i for i, p in enumerate(pts)}
    borders, cursor = [], 0
    for rec in sorted({r for r, _ in pts}):
        n = sum(1 for r, _ in pts if r == rec)
        cursor += n
        if cursor < len(pts):
            borders.append(cursor - 0.5)
    return pts, pos, borders


def plot_capability(df, grid, norm, variant, measure, bins, min_age, overlay, path):
    sub = df[
        (df["norm"] == norm) & (df["weights"] == variant) & (df["measure"] == measure)
    ]
    if sub.empty:
        return
    fams = [f for f in FAMILIES if f in set(sub["family"])]
    bins = [b for b in bins if b in set(sub["bin"])]
    pts, pos, borders = coordinates(grid)
    fig, axes = plt.subplots(
        len(bins),
        len(fams),
        figsize=(5.4 * len(fams), 2.8 * len(bins)),
        squeeze=False,
        sharex=True,
    )
    for bi, b in enumerate(bins):
        for fi, fam in enumerate(fams):
            ax = axes[bi, fi]
            s = sub[(sub["family"] == fam) & (sub["bin"] == b)]
            if overlay:
                for (mode, point), g in s[s["scope"] == "point"].groupby(
                    ["mode", "point"]
                ):
                    g = g.assign(
                        x=[pos[(r, l)] for r, l in zip(g["recycle"], g["layer"])]
                    ).sort_values("x")
                    ax.plot(
                        g["x"],
                        g["capability"],
                        lw=0.8,
                        alpha=0.55,
                        color=MODE_COLORS.get(mode, "gray"),
                        ls=POINT_STYLES.get(point, "-"),
                    )
            for mode, g in s[s["scope"] == "pooled"].groupby("mode"):
                g = g.assign(
                    x=[pos[(r, l)] for r, l in zip(g["recycle"], g["layer"])]
                ).sort_values("x")
                col = MODE_COLORS.get(mode, "gray")
                ax.fill_between(
                    g["x"], g["ci_lo"], g["ci_hi"], color=col, alpha=0.18, linewidth=0
                )
                ax.plot(
                    g["x"],
                    g["capability"],
                    "-o",
                    ms=3.5,
                    lw=1.8,
                    color=col,
                    label=f"{mode} (pooled, age>={min_age})",
                )
            ax.axhline(0, color="k", lw=0.7, ls=":")
            for bd in borders:
                ax.axvline(bd, color="gray", ls="--", lw=0.8, alpha=0.6)
            ax.grid(alpha=0.3)
            if bi == 0:
                ax.set_title(fam)
            if fi == 0:
                ax.set_ylabel(
                    f"bin {b}\n"
                    + (
                        "fraction of present damage removed"
                        if measure == "rate"
                        else "damage removed"
                    ),
                    fontsize=8,
                )
            if bi == len(bins) - 1:
                ax.set_xticks(range(len(pts)))
                ax.set_xticklabels([str(l) for _, l in pts], fontsize=7)
                ax.set_xlabel(
                    "checkpoint layer = end of the step (recycles separated by dashed lines)",
                    fontsize=8,
                )
    axes[0, 0].legend(fontsize=7)
    note = (
        " Thin lines: one per injection point, all step ages (dash style = point)."
        if overlay
        else ""
    )
    fig.suptitle(
        f"noise removal capability per step ({norm} damage, weights={variant}); positive = the step removes "
        f"noise.{note}",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] {path}")


def pretty(point, mode):
    return f"{point} [{mode}]"


def plot_heatmap(df, fam, norm, variant, b, path):
    sub = df[
        (df["family"] == fam)
        & (df["norm"] == norm)
        & (df["weights"] == variant)
        & (df["bin"] == b)
    ]
    if sub.empty:
        return
    alphas = sorted(sub["alpha"].unique())
    ck = sorted(set(zip(sub["recycle"], sub["layer"])))
    rows = sorted(
        {(p, m) for p, m in zip(sub["point"], sub["mode"])},
        key=lambda x: (POINT_ORDER.index(x[0]) if x[0] in POINT_ORDER else 99, x[1]),
    )
    vmax = max(float(np.nanpercentile(np.abs(sub["damage"].to_numpy(float)), 98)), 1e-6)
    fig, axes = plt.subplots(
        1,
        len(alphas),
        figsize=(2.6 + 0.3 * len(ck) * len(alphas) / 2, 0.6 * len(rows) + 2.2),
        squeeze=False,
        sharey=True,
    )
    for ai, a in enumerate(alphas):
        ax = axes[0, ai]
        M = np.full((len(rows), len(ck)), np.nan)
        for r in sub[sub["alpha"] == a].itertuples():
            if r.affected:
                M[rows.index((r.point, r.mode)), ck.index((r.recycle, r.layer))] = (
                    r.damage
                )
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#e8e8e8")
        im = ax.imshow(
            np.ma.masked_invalid(M),
            aspect="auto",
            cmap=cmap,
            norm=TwoSlopeNorm(0, -vmax, vmax),
        )
        ax.set_xticks(range(len(ck)))
        ax.set_xticklabels([f"{r}:{l}" for r, l in ck], rotation=90, fontsize=6)
        ax.set_title(f"alpha = {a:g}", fontsize=9)
        if ai == 0:
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([pretty(*r) for r in rows], fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label=f"damage ({norm})")
    fig.suptitle(
        f"{fam}: damage ({norm}), weights={variant}, bin={b}; x = recycle:layer, grey = upstream",
        fontsize=9,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {path}")


def plot_job(job):
    kind, args = job
    {"cap": plot_capability, "heat": plot_heatmap}[kind](*args)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--noise-root", required=True, help="e.g. exp_1_upd_300/results_noise_points"
    )
    p.add_argument("--clean-cell", default="pt-embed_gaussian_a0_d0")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--features-csv",
        help="structure_features.csv from boltz_probing.analysis.prepare_meta_covariates",
    )
    p.add_argument(
        "--identity-csv",
        default=None,
        help="optional global_best_identity.csv overriding best_seq_identity",
    )
    p.add_argument(
        "--covariates",
        nargs="*",
        default=None,
        help="regression covariates besides TM-score and identity "
        "(default: those of log_neff, length, resolution found in the file; give none to use no covariate)",
    )
    p.add_argument(
        "--tm-no-hit",
        choices=["keep", "drop"],
        default="keep",
        help="keep = use struct_tmscore as stored (no-hit may be zero-encoded); drop = treat struct_no_hit as missing",
    )
    p.add_argument("--weight-alpha", type=float, default=0.05)
    p.add_argument("--aligned-analysis", default="aligned")
    p.add_argument(
        "--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES)
    )
    p.add_argument("--bins", nargs="+", default=BINS)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--std-scale", choices=["paired", "clean"], default="paired")
    p.add_argument(
        "--last-layer",
        type=int,
        default=63,
        help="last Pairformer layer index (for the p<P>_end points)",
    )
    p.add_argument(
        "--min-age",
        type=int,
        default=2,
        help="pooled curves use only steps at least this many steps after the injection (1 = all steps)",
    )
    p.add_argument(
        "--importance-alphas",
        type=float,
        nargs="*",
        default=None,
        help="alphas averaged into the curves (default: all noisy cells)",
    )
    p.add_argument(
        "--no-point-overlay", action="store_true", help="hide the thin per-point lines"
    )
    p.add_argument(
        "--importance-measure", nargs="+", default=["rate"], choices=list(MEASURES)
    )
    p.add_argument(
        "--plot-weights", nargs="+", default=["novelty"], choices=list(VARIANTS)
    )
    p.add_argument(
        "--extra-figures",
        action="store_true",
        help="also draw the damage heatmaps (point x checkpoint)",
    )
    p.add_argument(
        "--stage",
        choices=["all", "weights", "damage", "combine", "plot"],
        default="all",
    )
    p.add_argument("--cpus", type=int, default=None)
    a = p.parse_args()
    cpus = a.cpus or detect_cpus()
    if cpus < 1 or a.min_age < 1:
        p.error("--cpus and --min-age must be >= 1")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.noise_root)
    cells = [
        c
        for c in (parse_cell(d.name) for d in sorted(root.iterdir()) if d.is_dir())
        if c and c["alpha"] > 0
    ]
    print(
        f"[cells] {len(cells)} noisy cell(s): points={sorted({c['point'] for c in cells})}, "
        f"modes={sorted({c['mode'] for c in cells})}, alphas={sorted({c['alpha'] for c in cells})}"
    )
    odd = [c["name"] for c in cells if c["mode"] != "gaussian" and c["alpha"] > 1]
    if odd:
        print(
            f"[note] non-gaussian cells with alpha > 1 ({len(odd)}): the PointSpec validation of boltz_probing.core.noise_points "
            f"rejects alpha > 1 for these modes; col_shuffle at alpha >= 1 selects every column, so they should "
            f"equal alpha = 1 (use --importance-alphas to leave them out)"
        )
    refs = {
        f: build_ref(root / a.clean_cell, f, a.aligned_analysis, a.bins)
        for f in a.families
    }

    if a.stage in ("all", "weights"):
        if not a.features_csv:
            p.error("--features-csv is required for the weights stage")
        feats, fkey, covs = load_features(a)
        feature_coverage(refs, feats, fkey, covs)
        w = novelty_weights(refs, feats, fkey, covs, a.weight_alpha)
        w.to_csv(out / "weights.csv", index=False)
        print(
            f"[weights] {len(w)} (family, target, bin) fit(s); estimable: {(w['status'] == 'ok').sum()}; "
            f"positive & significant: {(w['weight_raw'] > 0).sum()}; fallback to equal in "
            f"{int(w.groupby(['family', 'bin'])['fallback_equal'].max().sum())} (family, bin) group(s)"
        )

    if a.stage in ("all", "damage"):
        jobs = []
        for c in cells:
            for f in a.families:
                cache = out / "_cache" / f"{c['name']}__{f}.npz"
                jobs.append(
                    (
                        refs[f],
                        root / c["name"],
                        c["name"],
                        f,
                        a.aligned_analysis,
                        a.bins,
                        a.n_boot,
                        a.seed,
                        a.std_scale,
                        str(cache),
                    )
                )
        print(f"[damage] {len(jobs)} task(s) on {cpus} process(es)")
        errors = []
        with ProcessPoolExecutor(
            max_workers=min(cpus, len(jobs)), mp_context=mp.get_context("spawn")
        ) as pool:
            futs = {pool.submit(damage_task, j): j for j in jobs}
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    fu.result()
                except Exception as exc:  # noqa: BLE001
                    errors.append((futs[fu][2], futs[fu][3], repr(exc)))
                    print(f"[error] {errors[-1]}")
                if i % 10 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}")
        if errors:
            raise SystemExit(f"{len(errors)} damage task(s) failed; first: {errors[0]}")

    if a.stage in ("all", "combine"):
        wdf = pd.read_csv(
            out / "weights.csv",
            keep_default_na=False,
            na_values=[""],
            dtype={"bin": str},
        )
        ia = set(a.importance_alphas) if a.importance_alphas else None
        combine(out, refs, cells, wdf, a.last_layer, a.n_boot, ia, a.min_age)

    if a.stage in ("all", "plot"):
        ck = pd.read_csv(out / "damage_by_checkpoint.csv", dtype={"bin": str})
        cap = pd.read_csv(out / "capability_by_checkpoint.csv", dtype={"bin": str})
        grid = list(zip(ck["recycle"], ck["layer"]))
        figs = out / "figures"
        figs.mkdir(exist_ok=True)
        jobs = []
        for v in a.plot_weights:
            for norm in NORMS:
                for meas in a.importance_measure:
                    jobs.append(
                        (
                            "cap",
                            (
                                cap,
                                grid,
                                norm,
                                v,
                                meas,
                                a.bins,
                                a.min_age,
                                not a.no_point_overlay,
                                str(figs / f"capability_{meas}_{norm}_{v}.png"),
                            ),
                        )
                    )
                if a.extra_figures:
                    for b in a.bins:
                        for fam in a.families:
                            jobs.append(
                                (
                                    "heat",
                                    (
                                        ck,
                                        fam,
                                        norm,
                                        v,
                                        b,
                                        str(
                                            figs
                                            / f"damage_heatmap_{fam}_{norm}_{v}_bin_{b}.png"
                                        ),
                                    ),
                                )
                            )
        with ProcessPoolExecutor(
            max_workers=min(cpus, len(jobs)), mp_context=mp.get_context("spawn")
        ) as pool:
            list(pool.map(plot_job, jobs))
    print("[done]")


if __name__ == "__main__":
    main()
