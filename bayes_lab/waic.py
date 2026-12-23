"""WAIC (widely applicable information criterion), Watanabe (2010).

Input is the pointwise log-likelihood matrix ``loglik`` of shape
(S draws, N observations): loglik[s, i] = log p(y_i | theta_s).

    lppd_i   = log( (1/S) * sum_s exp(loglik[s, i]) )
               (log pointwise predictive density)
    p_waic_i = Var_s(loglik[s, i])     (sample variance, ddof=1;
               the variance form of the effective number of parameters,
               Gelman, Hwang & Vehtari 2014)
    elpd_i   = lppd_i - p_waic_i
    elpd_waic = sum_i elpd_i
    WAIC     = -2 * elpd_waic          (lower is better)

Standard errors treat the N pointwise contributions as independent:
se(elpd) = sqrt(N * Var_i(elpd_i)) with the sample variance (ddof=1),
and se(WAIC) = 2 * se(elpd).  For a difference between two models fitted
to the *same* data, se of the difference uses the pointwise differences
d_i = elpd_i^A - elpd_i^B: se = sqrt(N * Var_i(d_i)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaicResult:
    lppd: float
    p_waic: float
    elpd_waic: float
    waic: float
    se_elpd: float
    se_waic: float
    pointwise_elpd: np.ndarray
    n_obs: int
    n_draws: int


def _validate(loglik) -> np.ndarray:
    arr = np.asarray(loglik, dtype=float)
    if arr.ndim != 2:
        raise ValueError("loglik must be 2-D: (n_draws, n_obs)")
    if arr.shape[0] < 2:
        raise ValueError("need at least 2 posterior draws for p_waic variance")
    if arr.shape[1] < 1:
        raise ValueError("need at least 1 observation")
    if not np.all(np.isfinite(arr)):
        raise ValueError("loglik must contain only finite values")
    return arr


def waic(loglik) -> WaicResult:
    """Compute WAIC from a (draws, observations) log-likelihood matrix."""
    arr = _validate(loglik)
    s, n = arr.shape
    # lppd_i = logsumexp_s(loglik[s, i]) - log(S), computed stably.
    col_max = arr.max(axis=0)
    lppd_i = col_max + np.log(np.exp(arr - col_max).mean(axis=0))
    p_i = arr.var(axis=0, ddof=1)
    elpd_i = lppd_i - p_i
    elpd = float(elpd_i.sum())
    if n > 1:
        se_elpd = float(math.sqrt(n * elpd_i.var(ddof=1)))
    else:
        se_elpd = 0.0
    return WaicResult(
        lppd=float(lppd_i.sum()),
        p_waic=float(p_i.sum()),
        elpd_waic=elpd,
        waic=-2.0 * elpd,
        se_elpd=se_elpd,
        se_waic=2.0 * se_elpd,
        pointwise_elpd=elpd_i,
        n_obs=n,
        n_draws=s,
    )


@dataclass(frozen=True)
class WaicComparison:
    elpd_diff: float   # elpd_A - elpd_B; positive favours A
    se_diff: float
    waic_diff: float   # WAIC_A - WAIC_B; negative favours A


def compare_waic(loglik_a, loglik_b) -> WaicComparison:
    """Compare two models on the same data via pointwise elpd differences."""
    a, b = waic(loglik_a), waic(loglik_b)
    if a.n_obs != b.n_obs:
        raise ValueError("both models must be fitted to the same observations")
    diff_i = a.pointwise_elpd - b.pointwise_elpd
    n = a.n_obs
    se = float(math.sqrt(n * diff_i.var(ddof=1))) if n > 1 else 0.0
    return WaicComparison(elpd_diff=float(diff_i.sum()), se_diff=se,
                          waic_diff=a.waic - b.waic)
