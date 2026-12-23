"""MCMC convergence diagnostics: split-R-hat, ESS and MCSE.

Definitions follow Gelman et al., *Bayesian Data Analysis* (3rd ed.,
ch. 11) and Vehtari et al. (2021), "Rank-normalization, folding, and
localization: An improved R-hat for assessing convergence of MCMC"
(rank-normalisation itself is *not* implemented here; this is the classic
split-R-hat on the raw draws, which is documented as a limitation).

Split-R-hat
-----------
Each of the m chains of length n is split into two halves, giving 2m
chains of length n/2.  With W the mean within-chain variance and B the
between-chain variance of the chain means (times the half length),

    var_plus = ((n/2 - 1) / (n/2)) * W + B / (n/2)
    R-hat    = sqrt(var_plus / W)

R-hat near 1 (rule of thumb < 1.01) suggests the chains have mixed;
values well above 1 mean they still describe different distributions.

Effective sample size (ESS)
---------------------------
ESS = N / tau, where N is the total number of draws and the integrated
autocorrelation time is tau = 1 + 2 * sum_{t>=1} rho_t.  The sum is
truncated with Geyer's initial positive sequence: pair sums
P_k = rho_{2k} + rho_{2k+1} are accumulated while they stay positive and
are forced to be monotone non-increasing, which stabilises the estimate.
Autocorrelations are averaged across chains and computed via FFT.
ESS is capped at N (antithetic chains can in principle exceed N; the cap
is a conservative reporting choice, documented here and in the README).

MCSE (Monte Carlo standard error) of the posterior mean is sd / sqrt(ESS).
"""
from __future__ import annotations

import math

import numpy as np


def _as_chain_list(chains) -> list[np.ndarray]:
    """Normalise input to a list of 1-D arrays of equal length."""
    if isinstance(chains, np.ndarray):
        arr = np.asarray(chains, dtype=float)
        if arr.ndim == 1:
            return [arr]
        if arr.ndim == 2:  # (n_chains, n_draws)
            return [row for row in arr]
        raise ValueError("chains array must be 1-D or 2-D (chains, draws)")
    out = [np.asarray(c, dtype=float).ravel() for c in chains]
    if len(out) == 0:
        raise ValueError("need at least one chain")
    lengths = {c.size for c in out}
    if len(lengths) != 1:
        raise ValueError("all chains must have the same length")
    if out[0].size < 4:
        raise ValueError("chains too short for diagnostics (need >= 4 draws)")
    return out


def split_rhat(chains) -> float:
    """Split-R-hat for one scalar parameter across >= 1 chains.

    ``chains`` is a list of 1-D draw arrays (or a 2-D array with one row
    per chain).  With a single chain the split still compares its two
    halves, but >= 2 chains from dispersed starts is strongly preferred.
    """
    chain_list = _as_chain_list(chains)
    halves: list[np.ndarray] = []
    for chain in chain_list:
        half = chain.size // 2
        halves.append(chain[:half])
        halves.append(chain[-half:])
    m = len(halves)
    n = halves[0].size
    chain_means = np.array([h.mean() for h in halves])
    chain_vars = np.array([h.var(ddof=1) for h in halves])
    within = float(chain_vars.mean())                    # W
    between = float(n * chain_means.var(ddof=1))         # B
    if within == 0.0:
        # All halves constant: R-hat is 1 only if they agree exactly.
        return 1.0 if between == 0.0 else float("inf")
    var_plus = ((n - 1.0) / n) * within + between / n
    return float(math.sqrt(var_plus / within))


def gelman_rubin(chains) -> float:
    """Classic (non-split) Gelman-Rubin R-hat, for comparison."""
    chain_list = _as_chain_list(chains)
    if len(chain_list) < 2:
        raise ValueError("classic R-hat needs at least 2 chains")
    m = len(chain_list)
    n = chain_list[0].size
    chain_means = np.array([c.mean() for c in chain_list])
    chain_vars = np.array([c.var(ddof=1) for c in chain_list])
    within = float(chain_vars.mean())
    between = float(n * chain_means.var(ddof=1))
    if within == 0.0:
        return 1.0 if between == 0.0 else float("inf")
    var_plus = ((n - 1.0) / n) * within + between / n
    return float(math.sqrt(var_plus / within))


def _autocorrelation(chain: np.ndarray) -> np.ndarray:
    """Autocorrelation rho_0..rho_{n-1} of one chain, via FFT."""
    n = chain.size
    centered = chain - chain.mean()
    # Zero-pad to the next power of two >= 2n to avoid circular wrap.
    size = 1 << int(math.ceil(math.log2(2 * n)))
    fft = np.fft.rfft(centered, n=size)
    acov = np.fft.irfft(fft * np.conjugate(fft), n=size)[:n]
    acov /= np.arange(n, 0, -1)  # divide by (n - t): unbiased-ish estimate
    if acov[0] == 0.0:
        return np.zeros(n)
    return acov / acov[0]


def effective_sample_size(chains) -> float:
    """ESS via Geyer's initial positive sequence (see module docstring)."""
    chain_list = _as_chain_list(chains)
    n_per_chain = chain_list[0].size
    total = n_per_chain * len(chain_list)
    rho = np.mean([_autocorrelation(c) for c in chain_list], axis=0)
    # Pair sums P_k = rho_{2k} + rho_{2k+1}; truncate at first non-positive
    # pair and enforce monotone decrease (Geyer 1992).
    pair_sums: list[float] = []
    k = 0
    while 2 * k + 1 < rho.size:
        pair = float(rho[2 * k] + rho[2 * k + 1])
        if pair <= 0.0:
            break
        if pair_sums and pair > pair_sums[-1]:
            pair = pair_sums[-1]
        pair_sums.append(pair)
        k += 1
    # tau = 1 + 2*sum_{t>=1} rho_t = -1 + 2*sum_k P_k  (since rho_0 = 1).
    tau = -1.0 + 2.0 * sum(pair_sums) if pair_sums else 1.0
    tau = max(tau, 1.0 / total)  # guard against a degenerate estimate
    ess = total / tau
    return float(min(ess, float(total)))


def mcse(chains) -> float:
    """Monte Carlo standard error of the posterior mean: sd / sqrt(ESS)."""
    chain_list = _as_chain_list(chains)
    pooled = np.concatenate(chain_list)
    ess = effective_sample_size(chain_list)
    if ess <= 0:
        return float("inf")
    return float(pooled.std(ddof=1) / math.sqrt(ess))


def summarise(chains, mass: float = 0.95) -> dict:
    """Posterior summary for one parameter: mean, sd, CI, R-hat, ESS, MCSE."""
    chain_list = _as_chain_list(chains)
    pooled = np.concatenate(chain_list)
    tail = (1.0 - mass) / 2.0
    return {
        "mean": float(pooled.mean()),
        "sd": float(pooled.std(ddof=1)),
        "ci_low": float(np.quantile(pooled, tail)),
        "ci_high": float(np.quantile(pooled, 1.0 - tail)),
        "rhat": split_rhat(chain_list),
        "ess": effective_sample_size(chain_list),
        "mcse": mcse(chain_list),
        "n_draws": int(pooled.size),
    }
