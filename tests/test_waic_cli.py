"""Tests for WAIC and the command-line interface."""
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bayes_lab.cli import main
from bayes_lab.models import (logistic_log_posterior,
                              logistic_pointwise_loglik,
                              synthetic_logistic_data)
from bayes_lab.mcmc import run_chains
from bayes_lab.waic import compare_waic, waic

ROOT = Path(__file__).resolve().parent.parent


class TestWaic(unittest.TestCase):
    def test_hand_computed_example(self):
        # S=2 draws, N=2 observations.
        # Obs 1 logliks (-1, -3): lppd = log((e^-1 + e^-3)/2), p = Var = 2.
        # Obs 2 logliks (-2, -2): lppd = -2, p = 0.
        loglik = np.array([[-1.0, -2.0], [-3.0, -2.0]])
        result = waic(loglik)
        lppd1 = math.log((math.exp(-1) + math.exp(-3)) / 2)
        self.assertAlmostEqual(result.lppd, lppd1 - 2.0, places=10)
        self.assertAlmostEqual(result.p_waic, 2.0, places=10)
        self.assertAlmostEqual(result.elpd_waic, lppd1 - 2.0 - 2.0,
                               places=10)
        self.assertAlmostEqual(result.waic, -2 * result.elpd_waic, places=10)
        elpd_i = np.array([lppd1 - 2.0, -2.0])
        self.assertAlmostEqual(
            result.se_elpd,
            math.sqrt(2 * elpd_i.var(ddof=1)), places=10)
        self.assertAlmostEqual(result.se_waic, 2 * result.se_elpd, places=10)

    def test_constant_loglik_has_zero_p_waic(self):
        loglik = np.tile(np.array([-1.0, -2.0, -3.0]), (50, 1))
        result = waic(loglik)
        self.assertAlmostEqual(result.p_waic, 0.0, places=12)
        self.assertAlmostEqual(result.lppd, -6.0, places=10)
        self.assertAlmostEqual(result.waic, 12.0, places=10)

    def test_better_model_has_higher_elpd(self):
        rng = np.random.default_rng(0)
        good = rng.normal(-0.5, 0.1, size=(500, 100))
        bad = rng.normal(-1.5, 0.1, size=(500, 100))
        cmp_ = compare_waic(good, bad)
        self.assertGreater(cmp_.elpd_diff, 0)
        self.assertLess(cmp_.waic_diff, 0)
        self.assertGreater(cmp_.se_diff, 0)

    def test_compare_requires_same_n_obs(self):
        with self.assertRaises(ValueError):
            compare_waic(np.zeros((10, 5)), np.zeros((10, 6)))

    def test_invalid_loglik_rejected(self):
        with self.assertRaises(ValueError):
            waic(np.zeros(10))                 # not 2-D
        with self.assertRaises(ValueError):
            waic(np.zeros((1, 10)))            # too few draws
        with self.assertRaises(ValueError):
            waic(np.full((10, 5), np.inf))     # non-finite

    def test_p_waic_near_parameter_count_for_logistic(self):
        # For a well-specified model p_waic should be close to the number
        # of parameters (3 here), and adding a noise feature should raise
        # it by roughly one without improving elpd much.
        X_full, y, _ = synthetic_logistic_data(n=300, seed=42,
                                               noise_feature=True)
        results = {}
        for label, X in (("base", X_full[:, :3]), ("noise", X_full)):
            chains = run_chains(logistic_log_posterior(X, y),
                                [np.zeros(X.shape[1])],
                                proposal_sd=0.20, n_samples=3000,
                                burn_in=1000, seed=42)
            loglik = logistic_pointwise_loglik(chains[0].samples, X, y)
            results[label] = waic(loglik)
        self.assertAlmostEqual(results["base"].p_waic, 3.0, delta=1.0)
        self.assertGreater(results["noise"].p_waic,
                           results["base"].p_waic)


class TestCli(unittest.TestCase):
    def _run_cli(self, *argv):
        return subprocess.run(
            [sys.executable, "-m", "bayes_lab", *argv],
            cwd=ROOT, capture_output=True, text=True, timeout=180)

    def test_cli_conjugate_beta(self):
        proc = self._run_cli("conjugate", "beta",
                             "--successes", "7", "--trials", "10")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Beta(8, 4)", proc.stdout)
        self.assertIn("credible interval", proc.stdout)

    def test_cli_conjugate_normal_and_gamma_via_main(self):
        self.assertEqual(main(["conjugate", "normal"]), 0)
        self.assertEqual(main(["conjugate", "gamma"]), 0)

    def test_cli_mcmc_normal_small(self):
        proc = self._run_cli("mcmc", "normal", "--samples", "800",
                             "--burn-in", "300", "--chains", "2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("R-hat", proc.stdout)
        self.assertIn("ESS", proc.stdout)
        self.assertIn("acceptance", proc.stdout)

    def test_cli_mcmc_logistic_small(self):
        proc = self._run_cli("mcmc", "logistic", "--samples", "800",
                             "--burn-in", "300", "--chains", "2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("beta1", proc.stdout)

    def test_cli_compare_small(self):
        proc = self._run_cli("compare", "--samples", "800",
                             "--burn-in", "300", "--chains", "2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("WAIC", proc.stdout)
        self.assertIn("p_waic", proc.stdout)

    def test_cli_plot_writes_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "posterior.png"
            proc = self._run_cli("plot", "--model", "beta",
                                 "--output", str(out),
                                 "--samples", "500", "--chains", "2")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 1000)
            # PNG magic bytes.
            self.assertEqual(out.read_bytes()[:8],
                             b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
