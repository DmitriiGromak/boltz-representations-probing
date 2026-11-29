from __future__ import annotations

import os

ENV_SKIP = "PROBE_SKIP_ANALYSES"


def _flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off", "")


def skip_analyses() -> frozenset:
    raw = os.environ.get(ENV_SKIP, "")
    return frozenset(x.strip() for x in raw.split(",") if x.strip())


def keep_analysis(name: str) -> bool:
    return name == "aligned" or name not in skip_analyses()


def spearman_enabled() -> bool:
    return _flag("PROBE_SPEARMAN", True)


def standardize_logit() -> bool:
    return _flag("PROBE_STANDARDIZE_LOGIT", False)


def fast_ols() -> bool:
    return _flag("PROBE_FAST_OLS", True)


def timing_enabled() -> bool:
    return _flag("PROBE_TIMING", True)


def describe() -> str:
    return (
        f"skip_analyses={sorted(skip_analyses())} spearman={spearman_enabled()} "
        f"standardize_logit={standardize_logit()} fast_ols={fast_ols()}"
    )
