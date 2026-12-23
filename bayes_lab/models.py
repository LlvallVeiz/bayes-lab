"""Demo models with unnormalised log posteriors for the MCMC sampler.

1. Normal with unknown mean and sd, parameterised as theta = (mu, log_sigma).
   Priors are placed directly on the sampled parameters:
       mu ~ Normal(0, 10),  log_sigma ~ Normal(0, 1)
   Because the prior is defined on log_sigma itself (not on sigma), no
   Jacobian adjustment is needed.  (Had the prior been on sigma, sampling
   in log_sigma would require adding log_sigma to the log density.)
   Log likelihood:
       -n/2 * log(2*pi) - n*log_sigma - sum((x-mu)^2) / (2*sigma^2)

2. Logistic regression, theta = beta (intercept first; the design matrix
   X must already contain the intercept column).
       beta_j ~ Normal(0, 2.5)   weakly informative (Gelman et al. 2008:
       a Cauchy(0, 2.5) was proposed there; a Normal(0, 2.5) with the
       same scale is the common weakly-informative stand-in used here)
       eta = X beta,  p = 1 / (1 + exp(-eta))
       loglik_i = y_i*eta_i - log(1 + exp(eta_i))   [stable form]
"""
from __future__ import annotations

import math

import numpy as np


def _normal_logpdf(x: float, mean: float, sd: float) -> float:
    z = (x - mean) / sd
    return -0.5 * math.log(2.0 * math.pi) - math.log(sd) - 0.5 * z * z


# --------------------------------------------------------------------------
# Normal mean + log-sigma
# --------------------------------------------------------------------------

def normal_log_posterior(data, mu_prior_mean: float = 0.0,
                         mu_prior_sd: float = 10.0,
                         log_sigma_prior_mean: float = 0.0,
                         log_sigma_prior_sd: float = 1.0):
    """Return log_post(theta) for theta = (mu, log_sigma)."""
    x = np.asarray(data, dtype=float).ravel()
    if x.size == 0:
        raise ValueError("data must be non-empty")
    n = x.size

    def log_post(theta: np.ndarray) -> float:
        mu, log_sigma = float(theta[0]), float(theta[1])
        if not (np.isfinite(mu) and np.isfinite(log_sigma)):
            return -np.inf
        sigma = math.exp(log_sigma)
        loglik = (-0.5 * n * math.log(2.0 * math.pi) - n * log_sigma
                  - float(np.sum((x - mu) ** 2)) / (2.0 * sigma ** 2))
        return (loglik
                + _normal_logpdf(mu, mu_prior_mean, mu_prior_sd)
                + _normal_logpdf(log_sigma, log_sigma_prior_mean,
                                 log_sigma_prior_sd))

    return log_post


def normal_pointwise_loglik(samples: np.ndarray, data) -> np.ndarray:
    """Pointwise loglik matrix (draws, obs) for (mu, log_sigma) samples."""
    x = np.asarray(data, dtype=float).ravel()
    mu = samples[:, 0][:, None]
    log_sigma = samples[:, 1][:, None]
    return (-0.5 * math.log(2.0 * math.pi) - log_sigma
            - (x[None, :] - mu) ** 2 / (2.0 * np.exp(2.0 * log_sigma)))


def synthetic_normal_data(n: int = 100, mu: float = 5.0, sigma: float = 2.0,
                          seed: int = 42) -> np.ndarray:
    """Seeded Normal(mu, sigma) data for demos/tests."""
    rng = np.random.default_rng(seed)
    return rng.normal(mu, sigma, size=n)


# --------------------------------------------------------------------------
# Logistic regression
# --------------------------------------------------------------------------

def _sigmoid(eta: np.ndarray) -> np.ndarray:
    # Numerically stable logistic function.
    out = np.empty_like(eta, dtype=float)
    pos = eta >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    exp_eta = np.exp(eta[~pos])
    out[~pos] = exp_eta / (1.0 + exp_eta)
    return out


def logistic_log_posterior(X, y, prior_sd: float = 2.5):
    """Return log_post(beta) with independent Normal(0, prior_sd) priors."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("X must be (n, p) and y must have length n")
    if prior_sd <= 0:
        raise ValueError("prior_sd must be positive")

    def log_post(beta: np.ndarray) -> float:
        beta = np.asarray(beta, dtype=float)
        if beta.size != X.shape[1] or not np.all(np.isfinite(beta)):
            return -np.inf
        eta = X @ beta
        # y*eta - log(1 + exp(eta)); logaddexp(0, eta) is the stable form.
        loglik = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        log_prior = float(np.sum(
            -0.5 * math.log(2.0 * math.pi) - math.log(prior_sd)
            - 0.5 * (beta / prior_sd) ** 2))
        return loglik + log_prior

    return log_post


def logistic_pointwise_loglik(samples: np.ndarray, X, y) -> np.ndarray:
    """Pointwise loglik matrix (draws, obs) for logistic beta samples."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    eta = samples @ X.T                       # (draws, obs)
    return y[None, :] * eta - np.logaddexp(0.0, eta)


def synthetic_logistic_data(n: int = 300,
                            true_beta=(-0.5, 1.2, -0.8),
                            seed: int = 42, noise_feature: bool = False):
    """Seeded logistic data: X = [1, x1, x2] (+ optional pure-noise x3).

    Features are standard Normal; y ~ Bernoulli(sigmoid(X @ true_beta)).
    With ``noise_feature=True`` a fourth column of standard Normal noise
    (true coefficient 0) is appended, for the WAIC comparison demo.
    Returns (X, y, true_beta_array).
    """
    rng = np.random.default_rng(seed)
    beta = np.asarray(true_beta, dtype=float)
    n_features = beta.size - 1
    features = rng.normal(size=(n, n_features))
    X = np.column_stack([np.ones(n), features])
    p = _sigmoid(X @ beta)
    y = (rng.random(n) < p).astype(float)
    if noise_feature:
        X = np.column_stack([X, rng.normal(size=n)])
    return X, y, beta
