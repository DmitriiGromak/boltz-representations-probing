from __future__ import annotations

import time

import numpy as np
from scipy import linalg as sla
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.metrics import average_precision_score, r2_score
from sklearn.model_selection import GroupShuffleSplit

from boltz_probing.core.probing_features import _to_dense
from boltz_probing.core.probing_options import (
    fast_ols,
    spearman_enabled,
    standardize_logit,
)
from boltz_probing.core.probing_runtime import TIMERS

_MIN_STD = 1e-8  # treat near-constant arrays like exactly-constant ones (avoids scipy ConstantInputWarning)


def standardize_per_group(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).copy()
    groups = np.asarray(groups)
    for g in np.unique(groups):
        mask = groups == g
        vals = y[mask]
        mu, sigma = vals.mean(), vals.std()
        y[mask] = (vals - mu) / sigma if sigma > 1e-8 else 0.0
    return y


def _robust_agg(values) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return dict(mean=float("nan"), median=float("nan"), iqr=float("nan"), n_folds=0)
    q75, q25 = np.percentile(values, 75), np.percentile(values, 25)
    return dict(
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        iqr=float(q75 - q25),
        n_folds=int(len(values)),
    )


def macro_mean(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def _stratified_subsample(
    y: np.ndarray, idx: np.ndarray, max_n: int, rng: np.random.Generator
) -> np.ndarray:
    if len(idx) <= max_n:
        return idx
    y_idx = y[idx]
    classes = np.unique(y_idx)
    if len(classes) < 2:
        return rng.choice(idx, max_n, replace=False)

    parts = []
    for c in classes:
        class_idx = idx[y_idx == c]
        class_quota = max(1, int(round(max_n * len(class_idx) / len(idx))))
        class_quota = min(class_quota, len(class_idx))
        parts.append(rng.choice(class_idx, class_quota, replace=False))
    combined = np.concatenate(parts)
    if len(combined) > max_n:
        combined = rng.choice(combined, max_n, replace=False)
    return combined


def group_train_test_split(groups: np.ndarray, test_size: float = 0.2, seed: int = 0):
    groups = np.asarray(groups)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(np.zeros(len(groups)), groups=groups))
    return tr, te


def rmse(y_true, y_pred) -> float:
    return float(
        np.sqrt(
            np.mean(
                (
                    np.asarray(y_true, dtype=np.float64)
                    - np.asarray(y_pred, dtype=np.float64)
                )
                ** 2
            )
        )
    )


def poisson_deviance(y_true, y_pred, eps: float = 1e-9) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), eps, None)
    term = np.where(y_true > 0, y_true * np.log(y_true / y_pred), 0.0)
    return float(2.0 * np.sum(term - (y_true - y_pred)))


def poisson_pseudo_r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    d_model = poisson_deviance(y_true, y_pred)
    d_null = poisson_deviance(y_true, np.full_like(y_true, max(y_true.mean(), 1e-9)))
    return float(1.0 - d_model / d_null) if d_null > 0 else float("nan")


class _FastOLS:
    """OLS with intercept via centred, column-scaled normal equations in float64.

    Same estimator as scikit-learn's LinearRegression; used only when the scaled normal matrix is well conditioned
    (smallest/largest eigenvalue > 1e-8), otherwise it delegates to LinearRegression (exact old behaviour), e.g. for
    one-hot designs that are collinear with the intercept. Supports 1-D and 2-D targets like scikit-learn."""

    _COND_LIMIT = 1e-8

    def __init__(self):
        self._fallback = None
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        X64 = np.array(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        mu = X64.mean(0)
        X64 -= mu
        sd = X64.std(0)
        sd[sd < 1e-12] = 1.0
        X64 /= sd
        A = X64.T @ X64
        ok = False
        try:
            ev = sla.eigvalsh(A)
            ok = bool(ev[0] > 0 and ev[0] > self._COND_LIMIT * ev[-1])
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            self._fallback = LinearRegression().fit(X, y)
            return self
        ym = y64.mean(0)
        cs = sla.solve(A, X64.T @ (y64 - ym), assume_a="pos")
        if cs.ndim == 1:
            coef = cs / sd
            icpt = float(ym - mu @ coef)
        else:
            coef = (cs / sd[:, None]).T
            icpt = ym - mu @ coef.T
        self.coef_, self.intercept_ = coef, icpt
        return self

    def predict(self, X):
        if self._fallback is not None:
            return self._fallback.predict(X)
        X = np.asarray(_to_dense(X), dtype=np.float64)
        return (
            X @ self.coef_.T + self.intercept_
            if self.coef_.ndim == 2
            else X @ self.coef_ + self.intercept_
        )


def make_ols():
    return _FastOLS() if fast_ols() else LinearRegression()


class _StdLogit:
    """Logistic regression fitted on standardised inputs; predicts on raw inputs."""

    def __init__(self, mean, std, clf):
        self.mean, self.std, self.clf = mean, std, clf
        self.classes_ = clf.classes_

    def predict_proba(self, X):
        return self.clf.predict_proba((_to_dense(X) - self.mean) / self.std)


def _fit_regression(X_tr, y_tr, alpha=1.0):
    X_tr = _to_dense(X_tr)
    reg = make_ols()
    reg.fit(X_tr, y_tr)
    return reg


def _fit_poisson(X_tr, y_tr):
    X_tr = _to_dense(X_tr)
    model = PoissonRegressor(alpha=0.0, max_iter=5000)
    model.fit(X_tr, y_tr)
    return model


def _fit_binary(X_tr, y_tr):
    X_tr = _to_dense(X_tr)
    if standardize_logit():
        mean = X_tr.mean(0, dtype=np.float64)
        std = X_tr.std(0, dtype=np.float64)
        std = np.where(std < 1e-6, 1.0, std)
        mean, std = mean.astype(X_tr.dtype), std.astype(X_tr.dtype)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", penalty=None)
        clf.fit((X_tr - mean) / std, y_tr)
        return _StdLogit(mean, std, clf)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", penalty=None)
    clf.fit(X_tr, y_tr)
    return clf


def _group_segments(groups):
    """[(group, row_indices)] for every distinct group in ascending order; indices keep the original row order."""
    groups = np.asarray(groups)
    if len(groups) == 0:
        return []
    order = np.argsort(groups, kind="stable")
    sg = groups[order]
    cuts = np.flatnonzero(sg[1:] != sg[:-1]) + 1
    starts = np.concatenate([[0], cuts])
    stops = np.concatenate([cuts, [len(sg)]])
    return [(sg[a], order[a:b]) for a, b in zip(starts, stops)]


def _per_structure_regression(
    y_true, y_pred, groups, structure_ids=None, kind: str = "regression"
):
    rows = []
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    do_spearman = spearman_enabled()
    for g, idx in _group_segments(groups):
        yt, yp = y_true[idx], y_pred[idx]
        n = int(len(idx))
        sid = (
            structure_ids[g]
            if structure_ids is not None and g < len(structure_ids)
            else str(g)
        )
        row = dict(structure_id=sid, n=n, rmse=rmse(yt, yp) if n >= 1 else float("nan"))
        if kind == "poisson":
            row["poisson_pseudo_r2"] = (
                poisson_pseudo_r2(yt, yp) if n >= 3 else float("nan")
            )
        else:
            row["r2"] = (
                float(r2_score(yt, yp))
                if n >= 3 and np.std(yt) > _MIN_STD
                else float("nan")
            )
        if n >= 3 and np.std(yt) > _MIN_STD and np.std(yp) > _MIN_STD:
            row["pearson_r"] = float(pearsonr(yp, yt)[0])
            if do_spearman:
                t0 = time.perf_counter()
                row["spearman_r"] = float(spearmanr(yp, yt)[0])
                TIMERS.add("spearman", time.perf_counter() - t0)
            else:
                row["spearman_r"] = float("nan")
        else:
            row["pearson_r"] = row["spearman_r"] = float("nan")
        rows.append(row)
    return rows


def _per_structure_binary(y_true, y_prob, groups, structure_ids=None):
    rows = []
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    for g, idx in _group_segments(groups):
        yt, yp = y_true[idx], y_prob[idx]
        n = int(len(idx))
        sid = (
            structure_ids[g]
            if structure_ids is not None and g < len(structure_ids)
            else str(g)
        )
        if len(np.unique(yt)) < 2:
            rows.append(dict(structure_id=sid, pr_auc=float("nan"), n=n))
            continue
        rows.append(
            dict(structure_id=sid, pr_auc=float(average_precision_score(yt, yp)), n=n)
        )
    return rows


ALL_METRICS = {
    "contact": dict(kind="binary", y_key="y_contact", filter=None, residue=False),
    "min_atom_contact": dict(
        kind="binary", y_key="y_min_atom_contact", filter=None, residue=False
    ),
    "distance": dict(
        kind="regression", y_key="y_distance", filter="contacts_only", residue=False
    ),
    "min_atom_distance": dict(
        kind="regression",
        y_key="y_min_atom_distance",
        filter="ca_agreement",
        residue=False,
    ),
    "atom_contact_count": dict(
        kind="regression", y_key="y_residue_contact_count", filter=None, residue=True
    ),
}
ALL_STRATEGIES = ("traintest", "cross")


def parse_metric_strategy_map(
    metrics: list[str], strategy_specs: list[str] | None, default_strategies: list[str]
) -> dict[str, list[str]]:
    result = {m: list(default_strategies) for m in metrics}
    for spec in strategy_specs or []:
        if ":" not in spec:
            raise ValueError(
                f"--metric-strategy entries must be 'metric:strategy1,strategy2', got {spec!r}"
            )
        m, strats = spec.split(":", 1)
        if m not in metrics:
            raise ValueError(
                f"--metric-strategy metric {m!r} not in --metrics {metrics}"
            )
        strat_list = [s.strip() for s in strats.split(",") if s.strip()]
        for s in strat_list:
            if s not in ALL_STRATEGIES:
                raise ValueError(
                    f"Unknown strategy {s!r}; choices are {ALL_STRATEGIES}"
                )
        result[m] = strat_list
    return result
