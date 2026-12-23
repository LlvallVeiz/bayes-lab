"""Metropolis-Hastings MCMC with a Gaussian random-walk proposal.

The proposal is symmetric, q(theta' | theta) = Normal(theta, diag(sd^2)),
so the Hastings ratio q(theta | theta') / q(theta' | theta) equals 1 and a
proposal is accepted with probability

    min(1, exp(log_post(theta') - log_post(theta)))

where ``log_post`` is the *unnormalised* log posterior (log prior +
log likelihood); the normalising constant cancels in the ratio.  All
randomness comes from a seeded ``numpy.random.Generator``, so every run
is exactly reproducible for a given seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class MCMCResult:
    """Retained draws from one chain."""

    samples: np.ndarray          # shape (n_retained, dim)
    log_post: np.ndarray         # unnormalised log posterior per draw
    acceptance_rate: float       # over all post-initial iterations
    n_accepted: int
    n_proposed: int

    @property
    def dim(self) -> int:
        return self.samples.shape[1]


def metropolis(log_post: Callable[[np.ndarray], float], x0,
               proposal_sd=0.5, n_samples: int = 5000,
               burn_in: int = 1000, thin: int = 1,
               seed: int = 42) -> MCMCResult:
    """Run one random-walk Metropolis chain.

    Parameters
    ----------
    log_post : callable mapping a 1-D parameter vector to the
        unnormalised log posterior density (``-inf`` outside the support).
    x0 : initial point, scalar or 1-D array-like.
    proposal_sd : scalar or per-dimension Gaussian proposal sd.
    n_samples : number of *retained* draws to return.
    burn_in : iterations discarded before retaining.
    thin : keep every ``thin``-th post-burn-in iteration.
    seed : seed for the RNG (deterministic given the seed).
    """
    if n_samples <= 0 or burn_in < 0 or thin <= 0:
        raise ValueError("need n_samples > 0, burn_in >= 0, thin > 0")
    current = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    dim = current.size
    sd = np.broadcast_to(np.asarray(proposal_sd, dtype=float), (dim,)).copy()
    if np.any(sd <= 0):
        raise ValueError("proposal_sd must be positive")
    current_lp = float(log_post(current))
    if not np.isfinite(current_lp):
        raise ValueError("log_post(x0) must be finite; start inside the support")

    rng = np.random.default_rng(seed)
    total = burn_in + n_samples * thin
    samples = np.empty((n_samples, dim))
    log_posts = np.empty(n_samples)
    accepted = 0
    kept = 0
    for it in range(total):
        proposal = current + rng.normal(0.0, sd)
        proposal_lp = float(log_post(proposal))
        # log(u) < log_post' - log_post  <=>  u < exp(diff); using logs
        # avoids overflow/underflow.  NaN proposals are rejected.
        if np.isfinite(proposal_lp) and math_log_accept(rng, proposal_lp - current_lp):
            current, current_lp = proposal, proposal_lp
            accepted += 1
        if it >= burn_in and (it - burn_in) % thin == 0:
            samples[kept] = current
            log_posts[kept] = current_lp
            kept += 1
    return MCMCResult(samples=samples, log_post=log_posts,
                      acceptance_rate=accepted / total,
                      n_accepted=accepted, n_proposed=total)


def math_log_accept(rng: np.random.Generator, log_ratio: float) -> bool:
    """Accept with probability min(1, exp(log_ratio)), in log space."""
    if log_ratio >= 0.0:
        return True
    return bool(np.log(rng.random()) < log_ratio)


def run_chains(log_post: Callable[[np.ndarray], float], inits,
               proposal_sd=0.5, n_samples: int = 5000,
               burn_in: int = 1000, thin: int = 1,
               seed: int = 42) -> list[MCMCResult]:
    """Run one chain per initial point, with seeds seed, seed+1, ...

    Dispersed starting points are what make split-R-hat meaningful: if
    chains started far apart end up describing the same distribution,
    that is evidence (not proof) of convergence.
    """
    inits = list(inits)
    if len(inits) == 0:
        raise ValueError("need at least one initial point")
    return [
        metropolis(log_post, x0, proposal_sd=proposal_sd,
                   n_samples=n_samples, burn_in=burn_in, thin=thin,
                   seed=seed + i)
        for i, x0 in enumerate(inits)
    ]
