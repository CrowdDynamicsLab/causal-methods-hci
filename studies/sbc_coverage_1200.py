"""Coverage of the HDI in 1,200 simulations of the regression of weight on height (notebook 04b, Section 5).

Notebook 04b checks its sampler with 100 simulations, and 100 simulations detect only large departures from
calibration. This script repeats the check with 1,200: two sets of 600 simulated datasets, each set with its
own random seeds. The model, the simulator and the sampler's settings are those of the notebook:

    alpha ~ Normal(0, 10),  beta ~ Uniform(0, 1),  sigma ~ Uniform(0, 10)
    H_i ~ Uniform(130, 170),  W_i ~ Normal(alpha + beta * H_i, sigma),  i = 1, ..., 100
    NUTS, 2 chains, 500 warmup iterations and 500 draws per chain (S = 1,000 draws per fit)

For each fit the script records, for alpha, beta and sigma, whether the 50%, 89% and 94% HDI of the draws
contains the true value, and how many of the fit's transitions diverged. It then prints the coverage of each
HDI with its standard error under calibration, 100 * sqrt(q (1 - q) / M), and where the divergent fits lie.

The sampler is compiled once and re-run on every dataset, as cs.compiled_fit does in the notebook's
PrairieLearn version; here the compiled function also returns the divergence flags.

Usage, from this folder:    python sbc_coverage_1200.py          about 10 minutes on a laptop
                            python sbc_coverage_1200.py 100      100 simulations per set, for a quick look
"""
import sys
import time

import numpy as np
import numpyro
numpyro.set_host_device_count(2)
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax import random
from numpyro.infer import MCMC, NUTS

sys.path.insert(0, "..")
import cs598_stats as cs  # noqa: E402    the course's helper file: cs.hdi is a true highest density interval

N_PER_SET = int(sys.argv[1]) if len(sys.argv) > 1 else 600
SEEDS = [(7, 42), (11, 2027)]          # (JAX key, NumPy seed) of each set
LEVELS = (0.50, 0.89, 0.94)
PARAMS = ("alpha", "beta", "sigma")
N_OBS, NUM_WARMUP, NUM_SAMPLES = 100, 500, 500


def height_weight_model(height, weight=None):
    """The model of notebook 04b: W ~ Normal(alpha + beta * H, sigma), with height not centered."""
    beta = numpyro.sample('beta', dist.Uniform(0, 1))
    alpha = numpyro.sample('alpha', dist.Normal(0, 10))
    sigma = numpyro.sample('sigma', dist.Uniform(0, 10))
    mu = alpha + beta * height
    with numpyro.plate('obs', len(height)):
        numpyro.sample('weight', dist.Normal(mu, sigma), obs=weight)


@jax.jit
def one_chain(key, data):
    """One chain of NUTS, compiled once as a function of the data; returns the draws and the divergence flags."""
    mcmc = MCMC(NUTS(height_weight_model), num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES,
                num_chains=1, progress_bar=False)
    mcmc.run(key, extra_fields=("diverging",), **data)
    return mcmc.get_samples(), mcmc.get_extra_fields()["diverging"]


def fit(rng_key, **data):
    """Two chains for one dataset: the pooled draws of each parameter, and the number of divergent transitions."""
    chains = [one_chain(key, data) for key in random.split(rng_key, 2)]
    draws = {name: np.asarray(jnp.concatenate([c[0][name] for c in chains])) for name in chains[0][0]}
    return draws, int(sum(int(c[1].sum()) for c in chains))


def one_set(key_seed, numpy_seed, n_sims):
    """n_sims rounds: draw the parameters from the prior, simulate a dataset, fit, and record what we check."""
    np.random.seed(numpy_seed)
    key = random.PRNGKey(key_seed)
    rows = []
    for _ in range(n_sims):
        key, k_alpha, k_beta, k_sigma, k_fit = random.split(key, 5)
        true = {'alpha': float(dist.Normal(0, 10).sample(k_alpha)),
                'beta': float(dist.Uniform(0, 1).sample(k_beta)),
                'sigma': float(dist.Uniform(0, 10).sample(k_sigma))}
        height = np.random.uniform(130, 170, N_OBS)
        weight = true['alpha'] + true['beta'] * height + np.random.normal(0, true['sigma'], N_OBS)
        draws, n_divergent = fit(k_fit, height=jnp.array(height), weight=jnp.array(weight))
        row = {'true': true, 'divergent': n_divergent}
        for param in PARAMS:
            for level in LEVELS:
                lo, hi = cs.hdi(draws[param], prob=level)
                row[param, level] = bool(lo <= true[param] <= hi)
        rows.append(row)
    return rows


def coverage(rows, param, level):
    return 100 * np.mean([row[param, level] for row in rows])


def print_coverage(title, rows):
    m = len(rows)
    print(f"\n{title}: coverage of the HDI in {m} simulations, in percent (deviation in standard errors)")
    print("          " + "".join(f"{int(100 * q)}% HDI".rjust(20) for q in LEVELS))
    for param in PARAMS:
        line = f"  {param:6s}  "
        for q in LEVELS:
            c, se = coverage(rows, param, q), 100 * np.sqrt(q * (1 - q) / m)
            line += f"{c:5.1f} ({(c - 100 * q) / se:+.1f} se)".rjust(20)
        print(line)
    print("  standard error:   " + ", ".join(f"{100 * np.sqrt(q * (1 - q) / m):.1f} points at {int(100 * q)}%" for q in LEVELS))


def print_divergences(title, rows):
    div = [row for row in rows if row['divergent'] > 0]
    near = [row for row in div if min(row['true']['beta'], 1 - row['true']['beta']) < 0.05]
    print(f"\n{title}: {len(div)} of {len(rows)} fits ({100 * len(div) / len(rows):.0f}%) had at least one divergent transition;")
    print(f"  in {len(near)} of the {len(div)}, the true beta lies within 0.05 of a bound of its Uniform(0, 1) prior.")
    if div:
        rest = [row for row in rows if row['divergent'] == 0]
        print(f"  Coverage of the 89% HDI of alpha: {coverage(div, 'alpha', 0.89):.1f}% in the fits with a divergent transition, "
              f"{coverage(rest, 'alpha', 0.89):.1f}% in the other {len(rest)} fits.")


if __name__ == "__main__":
    t0 = time.time()
    sets = []
    for number, (key_seed, numpy_seed) in enumerate(SEEDS, start=1):
        sets.append(one_set(key_seed, numpy_seed, N_PER_SET))
        print(f"set {number} done ({N_PER_SET} fits, {time.time() - t0:.0f} s so far)", flush=True)
    pooled = [row for rows in sets for row in rows]
    for number, rows in enumerate(sets, start=1):
        print_coverage(f"Set {number}", rows)
    print_coverage("Both sets", pooled)
    print_divergences("Both sets", pooled)
    for number, rows in enumerate(sets, start=1):
        print_divergences(f"Set {number}", rows)
    print(f"\nNumPyro {numpyro.__version__}, JAX {jax.__version__}; {len(pooled)} fits in {time.time() - t0:.0f} s")
