"""Posterior predictive checks (PPC).

For each posterior draw theta_s, simulate a replicated dataset
y_rep ~ p(y | theta_s) of the same size as the observed data, compute a
test statistic T(y_rep), and compare its distribution with T(y_obs).
The Bayesian p-value reported here is Pr(T(y_rep) >= T(y_obs)); values
near 0 or 1 indicate the model cannot reproduce that aspect of the data,
values near 0.5 indicate agreement.  It is a diagnostic, not a
frequentist hypothesis test.
"""
from __future__ import annotations

import numpy as np

from .conjugate import BetaPosterior


def beta_binomial_ppc(posterior: BetaPosterior, successes: int, trials: int,
                      reps: int = 4000, seed: int = 42) -> dict:
    """PPC for the Beta-Binomial model; statistic = number of successes."""
    if reps <= 0 or trials <= 0:
        raise ValueError("need reps > 0 and trials > 0")
    rng = np.random.default_rng(seed)
    p_draws = rng.beta(posterior.alpha, posterior.beta, size=reps)
    y_rep = rng.binomial(trials, p_draws)
    return {
        "statistic": "successes",
        "observed": int(successes),
        "rep_mean": float(y_rep.mean()),
        "rep_sd": float(y_rep.std(ddof=1)),
        "rep_ci_low": float(np.quantile(y_rep, 0.025)),
        "rep_ci_high": float(np.quantile(y_rep, 0.975)),
        "bayes_p_value": float(np.mean(y_rep >= successes)),
        "reps": int(reps),
    }


def normal_ppc(samples: np.ndarray, data, statistic: str = "sd",
               reps: int | None = None, seed: int = 42) -> dict:
    """PPC for the Normal(mu, sigma) model from (mu, log_sigma) samples.

    ``statistic`` is one of "mean", "sd", "max", "min".  One replicated
    dataset is simulated per posterior draw (or per the first ``reps``
    draws if ``reps`` is given).
    """
    stats = {"mean": np.mean, "sd": lambda a: np.std(a, ddof=1),
             "max": np.max, "min": np.min}
    if statistic not in stats:
        raise ValueError(f"statistic must be one of {sorted(stats)}")
    x = np.asarray(data, dtype=float).ravel()
    draws = np.asarray(samples, dtype=float)
    if reps is not None:
        draws = draws[:reps]
    if draws.size == 0:
        raise ValueError("samples must be non-empty")
    rng = np.random.default_rng(seed)
    mu = draws[:, 0][:, None]
    sigma = np.exp(draws[:, 1])[:, None]
    y_rep = rng.normal(mu, sigma, size=(draws.shape[0], x.size))
    if statistic == "mean":
        t_rep = y_rep.mean(axis=1)
    elif statistic == "sd":
        t_rep = y_rep.std(axis=1, ddof=1)
    elif statistic == "max":
        t_rep = y_rep.max(axis=1)
    else:
        t_rep = y_rep.min(axis=1)
    t_obs = float(stats[statistic](x))
    return {
        "statistic": statistic,
        "observed": t_obs,
        "rep_mean": float(t_rep.mean()),
        "rep_sd": float(t_rep.std(ddof=1)),
        "rep_ci_low": float(np.quantile(t_rep, 0.025)),
        "rep_ci_high": float(np.quantile(t_rep, 0.975)),
        "bayes_p_value": float(np.mean(t_rep >= t_obs)),
        "reps": int(draws.shape[0]),
    }
