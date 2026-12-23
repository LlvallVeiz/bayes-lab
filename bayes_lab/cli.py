"""Command-line interface: ``python -m bayes_lab <command> ...``.

Commands
--------
conjugate beta|normal|gamma   closed-form conjugate posterior demos
mcmc normal|logistic          Metropolis-Hastings demos with diagnostics
compare                       WAIC: logistic with vs without a noise feature
plot                          posterior histogram + trace plot (PNG)

Every command is seeded, so repeated runs print identical numbers.
"""
from __future__ import annotations

import argparse

import numpy as np

from .conjugate import (beta_binomial_posterior, gamma_poisson_posterior,
                        hdi, normal_normal_posterior)
from .diagnostics import summarise
from .mcmc import run_chains
from .models import (logistic_log_posterior, logistic_pointwise_loglik,
                     normal_log_posterior, synthetic_logistic_data,
                     synthetic_normal_data)
from .predictive import beta_binomial_ppc, normal_ppc
from .waic import compare_waic, waic


# --------------------------------------------------------------------------
# conjugate
# --------------------------------------------------------------------------

def _cmd_conjugate(args) -> int:
    if args.model == "beta":
        post = beta_binomial_posterior(args.alpha, args.beta,
                                       args.successes, args.trials)
        lo, hi = post.credible_interval(args.mass)
        print(f"Beta-Binomial: prior Beta({args.alpha:g}, {args.beta:g}), "
              f"data {args.successes}/{args.trials} successes")
        print(f"posterior Beta({post.alpha:g}, {post.beta:g})")
        print(f"mean {post.mean:.4f}  mode {post.mode:.4f}  sd {post.sd:.4f}")
        print(f"{args.mass:.0%} equal-tailed credible interval "
              f"[{lo:.4f}, {hi:.4f}]")
        h_lo, h_hi = hdi(post.sample(20000, seed=args.seed), args.mass)
        print(f"{args.mass:.0%} HDI (from 20000 seeded draws) "
              f"[{h_lo:.4f}, {h_hi:.4f}]")
        ppc = beta_binomial_ppc(post, args.successes, args.trials,
                                seed=args.seed)
        print(f"posterior predictive check (successes): observed "
              f"{ppc['observed']}, replicated mean {ppc['rep_mean']:.2f}, "
              f"95% rep. interval [{ppc['rep_ci_low']:.0f}, "
              f"{ppc['rep_ci_high']:.0f}], "
              f"Bayesian p-value {ppc['bayes_p_value']:.3f}")
    elif args.model == "normal":
        post = normal_normal_posterior(args.prior_mean, args.prior_var,
                                       sample_mean=args.sample_mean,
                                       n=args.n, sigma=args.sigma)
        lo, hi = post.credible_interval(args.mass)
        print(f"Normal-Normal (known sigma={args.sigma:g}): prior "
              f"N({args.prior_mean:g}, {args.prior_var:g}), data mean "
              f"{args.sample_mean:g} from n={args.n}")
        print(f"posterior N(mean={post.mean:.4f}, var={post.variance:.4f})")
        print(f"sd {post.sd:.4f}  {args.mass:.0%} credible interval "
              f"[{lo:.4f}, {hi:.4f}]")
    else:  # gamma
        post = gamma_poisson_posterior(args.shape, args.rate, args.count,
                                       exposures=args.exposure)
        lo, hi = post.credible_interval(args.mass)
        print(f"Gamma-Poisson: prior Gamma(shape={args.shape:g}, "
              f"rate={args.rate:g}), count {args.count:g} over exposure "
              f"{args.exposure:g}")
        print(f"posterior Gamma(shape={post.shape:g}, rate={post.rate:g})")
        print(f"mean {post.mean:.4f}  mode {post.mode:.4f}  sd {post.sd:.4f}")
        print(f"{args.mass:.0%} credible interval [{lo:.4f}, {hi:.4f}]")
    return 0


# --------------------------------------------------------------------------
# mcmc
# --------------------------------------------------------------------------

def _print_chain_summary(names, results, truths=None) -> None:
    acc = [r.acceptance_rate for r in results]
    print(f"chains {len(results)}  draws/chain {results[0].samples.shape[0]}  "
          f"acceptance rate mean {np.mean(acc):.3f} "
          f"(per chain {', '.join(f'{a:.3f}' for a in acc)})")
    for j, name in enumerate(names):
        chains = [r.samples[:, j] for r in results]
        s = summarise(chains)
        truth = f"  true {truths[j]:.3f}" if truths is not None else ""
        print(f"{name:>10}: mean {s['mean']:.4f}  sd {s['sd']:.4f}  "
              f"95% CI [{s['ci_low']:.4f}, {s['ci_high']:.4f}]  "
              f"R-hat {s['rhat']:.4f}  ESS {s['ess']:.0f}  "
              f"MCSE {s['mcse']:.4f}{truth}")


def _fit_normal(args):
    data = synthetic_normal_data(n=args.n, mu=5.0, sigma=2.0, seed=args.seed)
    log_post = normal_log_posterior(data)
    inits = [[2.0, 0.0], [8.0, 0.5], [5.0, -0.5], [3.0, 1.0]][:args.chains]
    results = run_chains(log_post, inits, proposal_sd=[0.30, 0.10],
                         n_samples=args.samples, burn_in=args.burn_in,
                         seed=args.seed)
    return data, results


def _fit_logistic(X, y, args, seed_offset=0):
    log_post = logistic_log_posterior(X, y, prior_sd=2.5)
    p = X.shape[1]
    rng = np.random.default_rng(args.seed + 1000 + seed_offset)
    inits = [rng.normal(0.0, 0.5, size=p) for _ in range(args.chains)]
    return run_chains(log_post, inits, proposal_sd=0.20,
                      n_samples=args.samples, burn_in=args.burn_in,
                      seed=args.seed + seed_offset)


def _cmd_mcmc(args) -> int:
    if args.model == "normal":
        data, results = _fit_normal(args)
        print(f"MCMC Normal(mu, sigma): n={args.n} synthetic data, "
              f"true mu=5.000, sigma=2.000, sample mean {data.mean():.4f}, "
              f"sample sd {data.std(ddof=1):.4f}")
        pooled = np.vstack([r.samples for r in results])
        sigma_draws = np.exp(pooled[:, 1])
        _print_chain_summary(["mu", "log_sigma"], results,
                             truths=[5.0, float(np.log(2.0))])
        print(f"{'sigma':>10}: mean {sigma_draws.mean():.4f}  "
              f"sd {sigma_draws.std(ddof=1):.4f}  95% CI "
              f"[{np.quantile(sigma_draws, 0.025):.4f}, "
              f"{np.quantile(sigma_draws, 0.975):.4f}]  true 2.000")
        for stat in ("mean", "sd"):
            ppc = normal_ppc(pooled, data, statistic=stat, seed=args.seed)
            print(f"posterior predictive check ({stat}): observed "
                  f"{ppc['observed']:.4f}, replicated mean "
                  f"{ppc['rep_mean']:.4f}, Bayesian p-value "
                  f"{ppc['bayes_p_value']:.3f}")
    else:
        X, y, true_beta = synthetic_logistic_data(n=args.n, seed=args.seed)
        results = _fit_logistic(X, y, args)
        print(f"MCMC logistic regression: n={args.n} synthetic data, "
              f"priors Normal(0, 2.5), true beta "
              f"{np.array2string(true_beta, precision=3)}")
        _print_chain_summary(["intercept", "beta1", "beta2"], results,
                             truths=list(true_beta))
    return 0


# --------------------------------------------------------------------------
# compare (WAIC)
# --------------------------------------------------------------------------

def _cmd_compare(args) -> int:
    X_full, y, true_beta = synthetic_logistic_data(
        n=args.n, seed=args.seed, noise_feature=True)
    X_base = X_full[:, :3]          # intercept + the two real features
    print(f"WAIC comparison on n={args.n} synthetic logistic data "
          f"(true beta {np.array2string(true_beta, precision=3)}; "
          f"the noise feature has true coefficient 0)")
    fits = {}
    for label, X, offset in (("base (2 features)", X_base, 0),
                             ("+ noise feature", X_full, 500)):
        results = _fit_logistic(X, y, args, seed_offset=offset)
        pooled = np.vstack([r.samples for r in results])
        loglik = logistic_pointwise_loglik(pooled, X, y)
        fits[label] = (loglik, waic(loglik))
        w = fits[label][1]
        print(f"{label:>18}: WAIC {w.waic:.2f} (se {w.se_waic:.2f})  "
              f"elpd_waic {w.elpd_waic:.2f} (se {w.se_elpd:.2f})  "
              f"lppd {w.lppd:.2f}  p_waic {w.p_waic:.2f}")
    cmp_ = compare_waic(fits["base (2 features)"][0],
                        fits["+ noise feature"][0])
    print(f"elpd difference (base - noise model) {cmp_.elpd_diff:.2f} "
          f"(se {cmp_.se_diff:.2f}); positive favours the base model")
    print("Note: a difference small relative to its se is not decisive "
          "evidence for either model.")
    return 0


# --------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------

def _cmd_plot(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.model == "beta":
        post = beta_binomial_posterior(args.alpha, args.beta,
                                       args.successes, args.trials)
        draws = post.sample(args.samples * args.chains, seed=args.seed)
        chains = np.array_split(draws, args.chains)
        label = f"p | data ~ Beta({post.alpha:g}, {post.beta:g})"
        truth = None
    else:
        _, results = _fit_normal(args)
        chains = [r.samples[:, 0] for r in results]
        draws = np.concatenate(chains)
        label = "mu | data (Normal model, true mu = 5)"
        truth = 5.0

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(draws, bins=40, color="#3b6ea5", edgecolor="white",
                 linewidth=0.3)
    lo, hi = hdi(draws, 0.95)
    axes[0].axvline(lo, color="#c0392b", linestyle="--", label="95% HDI")
    axes[0].axvline(hi, color="#c0392b", linestyle="--")
    if truth is not None:
        axes[0].axvline(truth, color="black", linestyle=":",
                        label="true value")
    axes[0].set_xlabel(label)
    axes[0].set_ylabel("count")
    axes[0].set_title("Posterior histogram")
    axes[0].legend()
    for i, chain in enumerate(chains):
        axes[1].plot(chain, linewidth=0.5, alpha=0.8, label=f"chain {i + 1}")
    if truth is not None:
        axes[1].axhline(truth, color="black", linestyle=":")
    axes[1].set_xlabel("draw")
    axes[1].set_ylabel(label)
    axes[1].set_title("Trace plot")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=120)
    plt.close(fig)
    print(f"wrote {args.output} ({len(draws)} draws, "
          f"posterior mean {draws.mean():.4f}, 95% HDI [{lo:.4f}, {hi:.4f}])")
    return 0


# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bayes_lab",
        description="Bayesian inference lab: conjugate models, "
                    "Metropolis-Hastings MCMC, diagnostics and WAIC, "
                    "from scratch (numpy + matplotlib only).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("conjugate", help="closed-form conjugate posteriors")
    p.add_argument("model", choices=["beta", "normal", "gamma"])
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--successes", type=int, default=7)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--prior-mean", type=float, default=0.0)
    p.add_argument("--prior-var", type=float, default=10.0)
    p.add_argument("--sample-mean", type=float, default=5.2)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--shape", type=float, default=2.0)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--count", type=float, default=17.0)
    p.add_argument("--exposure", type=float, default=5.0)
    p.add_argument("--mass", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_conjugate)

    p = sub.add_parser("mcmc", help="Metropolis-Hastings demos")
    p.add_argument("model", choices=["normal", "logistic"])
    p.add_argument("--n", type=int, default=100,
                   help="synthetic data size (logistic default demo: use 300)")
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--burn-in", type=int, default=1000)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_mcmc)

    p = sub.add_parser("compare", help="WAIC: logistic +/- noise feature")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--burn-in", type=int, default=1000)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("plot", help="posterior histogram + trace plot PNG")
    p.add_argument("--model", choices=["normal", "beta"], default="normal")
    p.add_argument("--output", default="posterior.png")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--burn-in", type=int, default=1000)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--successes", type=int, default=7)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_plot)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    # Logistic demos need more data for stable recovery at the default.
    if getattr(args, "command", None) == "mcmc" and args.model == "logistic" \
            and args.n == 100:
        args.n = 300
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
