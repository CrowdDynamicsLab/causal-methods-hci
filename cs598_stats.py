"""Statistics and plotting helpers shared by the CS 598 notebooks.

Added 25 September 2026, when the course moved to the current stack (ArviZ 1.0,
JAX 0.9, NumPyro 0.20), and updated the same day for ArviZ 1.3, JAX 0.10 and
NumPyro 0.22. Import it from a notebook in any lecture folder with

    import sys
    sys.path.insert(0, "..")
    import cs598_stats as cs

What each helper is for:

hdi        The 89% highest density interval (hdi_dist: of a scipy distribution), the narrowest interval holding 89%
           of the samples. The notebooks used np.percentile(x, [5.5, 94.5]) and
           called the result an HDI, but that is the 89% percentile (equal-tailed)
           interval, which differs from the HDI whenever the posterior is skewed.
waic       WAIC, which ArviZ 1 no longer provides. Computed as ArviZ 0.x did, so
           the results keep their old names (elpd_waic, p_waic, se, waic_i).
loo        PSIS-LOO from ArviZ 1 (az.loo), reported under ArviZ 0.x's names
           (elpd_loo, p_loo, se, pareto_k, loo_i) and scales.
compare    Model comparison by WAIC or LOO with stacking weights, in ArviZ 0.x's
           table layout; ArviZ 1's az.compare uses LOO only.
plot_trace Density and trace panels as a (rows x 2) array of matplotlib axes, as
           ArviZ 0.x returned, so a notebook can restyle each panel. ArviZ 1's
           plot_trace returns its own plot collection instead.

compiled_fit
           A sampler compiled once and re-run on many datasets of the same size, for
           notebooks that fit one model many times (a calibration study, a grid of
           simulated scenarios). Added 27 November 2026 for the PrairieLearn workspaces.
free_memory_after_each_cell
           Frees each sampler's compiled code after every notebook cell, so that a
           notebook with several fits stays inside a workspace's 1 GB of memory.

Summary tables come from ArviZ itself:
az.summary(idata, var_names=[...], ci_prob=0.89, ci_kind="hdi", round_to=2).
(A course summary helper existed for a few hours on 25 September 2026, because
ArviZ 1.0.0 computed the equal-tailed interval under the HDI label; arviz-stats
1.3.3 computes the HDI, so the helper was removed and the notebooks call
az.summary again.)
"""
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize, special, stats

CHAIN_COLORS = ["#13294B", "#CE5E11", "#7CB9E8", "#C19A6B"]   # navy, orange, sky, caramel


# -----------------------------------------------------------------------------
# HDI
# -----------------------------------------------------------------------------

def _hdi_1d(x, prob):
    s = np.sort(np.asarray(x, dtype=float).ravel())
    s = s[np.isfinite(s)]
    n = len(s)
    k = int(np.floor(prob * n))
    if k < 1 or k >= n:
        raise ValueError(f"hdi needs more samples: {n} samples at prob={prob}")
    i = int(np.argmin(s[k:] - s[:n - k]))
    return np.array([s[i], s[i + k]])


def hdi(samples, prob=0.89, axis=None):
    """Highest density interval: the narrowest interval holding `prob` of the samples.

    With axis=None the samples are pooled and the result is array([low, high]).
    With an axis, the interval is taken along it and the result has shape
    (2, ...), the layout np.percentile(x, [5.5, 94.5], axis=axis) returns, so
    `low, high = hdi(x, axis=0)` works as the percentile call did.
    """
    x = np.asarray(samples, dtype=float)
    if axis is None:
        return _hdi_1d(x, prob)
    out = np.apply_along_axis(_hdi_1d, axis, x, prob)
    return np.moveaxis(out, axis, 0)


def hdi_dist(dist, prob=0.89):
    """The HDI of a unimodal scipy distribution, e.g. hdi_dist(scipy.stats.beta(7, 4)).

    Takes the narrowest interval [ppf(a), ppf(a + prob)] over the lower tail mass a.
    The equal-tailed interval [ppf((1 - prob) / 2), ppf((1 + prob) / 2)] is a
    different interval whenever the distribution is skewed.
    """
    res = optimize.minimize_scalar(lambda a: dist.ppf(a + prob) - dist.ppf(a),
                                   bounds=(0.0, 1.0 - prob), method="bounded",
                                   options={"xatol": 1e-10})
    return np.array([dist.ppf(res.x), dist.ppf(res.x + prob)])


# -----------------------------------------------------------------------------
# Pointwise log-likelihood
# -----------------------------------------------------------------------------

def _log_likelihood(data, var_name=None):
    """Pointwise log-likelihood as an array (samples, observations).

    Accepts an ArviZ DataTree (from az.from_numpyro(..., log_likelihood=True)),
    a dict {name: array}, or an array of shape (samples, obs) or (chains, draws, obs).
    """
    if isinstance(data, np.ndarray):
        arr = data
    elif isinstance(data, dict):
        if var_name is None:
            if len(data) != 1:
                raise ValueError(f"several log-likelihoods {list(data)}; pass var_name")
            var_name = next(iter(data))
        arr = np.asarray(data[var_name])
    else:
        try:
            group = data["log_likelihood"]
        except (KeyError, TypeError):
            raise ValueError("no log_likelihood group: create the data with "
                             "az.from_numpyro(mcmc, log_likelihood=True)") from None
        names = list(group.data_vars) if hasattr(group, "data_vars") else list(group)
        if var_name is None:
            if len(names) != 1:
                raise ValueError(f"several log-likelihoods {names}; pass var_name")
            var_name = names[0]
        da = group[var_name]
        arr = np.asarray(da.values if hasattr(da, "values") else da)
        if arr.ndim >= 2:            # (chain, draw, ...) from a DataTree
            arr = arr.reshape(arr.shape[0] * arr.shape[1], -1)
            return arr
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 3:
        arr = arr.reshape(arr.shape[0] * arr.shape[1], -1)
    elif arr.ndim > 3:
        arr = arr.reshape(arr.shape[0] * arr.shape[1], -1)
    return arr.reshape(arr.shape[0], -1)


_SCALE = {"log": 1.0, "negative_log": -1.0, "deviance": -2.0}


class ELPD(pd.Series):
    """A pandas Series whose entries read as attributes (res.elpd_waic, res.se)."""

    @property
    def _constructor(self):
        return ELPD


# -----------------------------------------------------------------------------
# WAIC
# -----------------------------------------------------------------------------

def waic(data, var_name=None, pointwise=False, scale="log"):
    """WAIC, computed as ArviZ 0.x computed it, with the same field meanings.

    lppd_i = log mean_s p(y_i | theta_s), p_i = var_s log p(y_i | theta_s), and
    the pointwise value is scale * (lppd_i - p_i), with scale 1 ("log"),
    -2 ("deviance") or -1 ("negative_log"). se = sqrt(n * var(pointwise)).

    As in ArviZ 0.x, elpd_waic holds the sum ON THE REQUESTED SCALE: with
    scale="deviance" it is -2 x elpd (a positive number, lower is better). waic
    is the same value under a second name. p_waic, se (on the requested scale),
    n_samples, n_data_points, warning and scale follow; with pointwise=True also
    waic_i (requested scale) and elpd_waic_i (log scale). Like ArviZ 0.x, it
    warns when a pointwise variance of the log predictive density exceeds 0.4.
    (Corrected 25 September 2026: the first version kept elpd_waic on the log
    scale whatever the scale argument, which silently changed the meaning of
    elpd_waic in a notebook that asked for scale="deviance".)
    (29 November 2026: computed 128 observations at a time, to hold memory
    down; every value is unchanged.)
    """
    s = _SCALE[scale]
    ll = _log_likelihood(data, var_name)
    n_samples, n_obs = ll.shape
    # A block of observations at a time. logsumexp and var each make temporary arrays the
    # size of their input, which for 8,000 draws and 2,000 observations is several hundred
    # megabytes. Each observation's value depends on its own column only, so the result is
    # the same as for the whole array at once.
    edges = list(range(0, n_obs, 128)) + [n_obs]
    if len(edges) > 2 and edges[-1] - edges[-2] == 1:
        del edges[-2]       # no block of one observation: NumPy sums a lone column in another order
    lppd_blocks, p_blocks = [], []
    for start, stop in zip(edges[:-1], edges[1:]):
        block = np.ascontiguousarray(ll[:, start:stop])
        lppd_blocks.append(special.logsumexp(block, axis=0) - np.log(n_samples))
        p_blocks.append(block.var(axis=0))
    lppd_i = np.concatenate(lppd_blocks)
    p_i = np.concatenate(p_blocks)
    elpd_i = lppd_i - p_i
    scaled_i = s * elpd_i
    if np.any(p_i > 0.4):
        warnings.warn(
            "For one or more samples the posterior variance of the log predictive densities "
            "exceeds 0.4. This could be indication of WAIC starting to fail. \n"
            "See http://arxiv.org/abs/1507.04544 for details", UserWarning, stacklevel=2)
    res = {
        "elpd_waic": float(scaled_i.sum()),
        "waic": float(scaled_i.sum()),
        "se": float(np.sqrt(n_obs * np.var(scaled_i))),
        "p_waic": float(p_i.sum()),
        "n_samples": n_samples,
        "n_data_points": n_obs,
        "warning": bool(np.any(p_i > 0.4)),
        "scale": scale,
    }
    if pointwise:
        res["waic_i"] = scaled_i
        res["elpd_waic_i"] = elpd_i
    return ELPD(res, dtype=object)


# -----------------------------------------------------------------------------
# LOO
# -----------------------------------------------------------------------------

def loo(data, var_name=None, pointwise=False, scale="log"):
    """PSIS-LOO from ArviZ 1 (az.loo), under ArviZ 0.x's names, scales and meanings.

    As in ArviZ 0.x, elpd_loo holds the sum on the requested scale (with
    scale="deviance" it is -2 x elpd); loo is the same value under a second name.
    p_loo, se (on the requested scale), pareto_k (one value per observation, with
    .values), warning and scale follow; with pointwise=True also loo_i (requested
    scale) and elpd_loo_i (log scale). (Corrected 25 September 2026, as for waic.)
    """
    import arviz as az
    s = _SCALE[scale]
    r = az.loo(data, var_name=var_name, pointwise=True)
    elpd_i = np.asarray(r.elpd_i).ravel()
    scaled_i = s * elpd_i
    pk = r.pareto_k
    res = {
        "elpd_loo": float(s * r.elpd),
        "loo": float(s * r.elpd),
        "se": float(abs(s) * r.se),
        "p_loo": float(r.p),
        "n_samples": int(r.n_samples),
        "n_data_points": int(r.n_data_points),
        "warning": bool(np.any(np.asarray(pk) > r.good_k)) if hasattr(r, "good_k") else bool(r.warning),
        "pareto_k": pk,
        "scale": scale,
    }
    if pointwise:
        res["loo_i"] = scaled_i
        res["elpd_loo_i"] = elpd_i
    return ELPD(res, dtype=object)


# -----------------------------------------------------------------------------
# Comparison with stacking weights
# -----------------------------------------------------------------------------

def _stacking_weights(elpd_i):
    """Weights w on the simplex maximizing sum_i log sum_k w_k exp(elpd_ik)."""
    k = elpd_i.shape[1]
    if k == 1:
        return np.array([1.0])

    def neg(z):
        w = special.softmax(np.r_[z, 0.0])
        return -np.sum(special.logsumexp(elpd_i, b=w, axis=1))

    z = optimize.minimize(neg, np.zeros(k - 1), method="BFGS").x
    return special.softmax(np.r_[z, 0.0])


def compare(compare_dict, ic="loo", var_name=None, scale="log"):
    """Compare models by LOO or WAIC in ArviZ 0.x's table layout.

    Columns: rank, elpd_<ic>, p_<ic>, elpd_diff, weight (stacking), se, dse,
    warning, scale. Rows are sorted from the best model down, and elpd_diff and
    dse are taken against the best model.
    """
    fn = {"loo": loo, "waic": waic}[ic]
    names = list(compare_dict)
    res = {n: fn(compare_dict[n], var_name=var_name, pointwise=True, scale="log") for n in names}
    elpd = np.array([res[n][f"elpd_{ic}"] for n in names])
    pw = np.column_stack([res[n][f"elpd_{ic}_i"] for n in names])
    order = np.argsort(-elpd)
    best = order[0]
    weights = _stacking_weights(pw)
    s = _SCALE[scale]
    rows = []
    for rank, j in enumerate(order):
        diff_i = pw[:, best] - pw[:, j]
        rows.append({
            "rank": rank,
            f"elpd_{ic}": s * elpd[j],
            f"p_{ic}": res[names[j]][f"p_{ic}"],
            "elpd_diff": abs(s) * (elpd[best] - elpd[j]),
            "weight": weights[j],
            "se": abs(s) * res[names[j]]["se"],
            "dse": abs(s) * float(np.sqrt(len(diff_i) * np.var(diff_i))) if j != best else 0.0,
            "warning": res[names[j]]["warning"],
            "scale": scale,
        })
    return pd.DataFrame(rows, index=[names[j] for j in order])


# -----------------------------------------------------------------------------
# Trace plots as matplotlib axes
# -----------------------------------------------------------------------------

def plot_trace(data, var_names=None, compact=True, figsize=None, show=None, **_):
    """Density (left) and trace (right) panels, one row per variable, as ArviZ 0.x drew them.

    Returns an array of matplotlib axes of shape (rows, 2), so the notebook can
    restyle each panel. With compact=False, each element of a vector variable
    gets its own row, titled "name\\nindex" as ArviZ 0.x titled it. Chains are
    drawn in the course palette (navy, orange, sky, caramel).
    """
    post = data["posterior"] if not isinstance(data, dict) else data
    if var_names is None:
        var_names = list(post.data_vars) if hasattr(post, "data_vars") else list(post)
    rows = []                                          # (title, array (chain, draw, k))
    for v in var_names:
        arr = np.asarray(post[v].values if hasattr(post[v], "values") else post[v], dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        extra = arr.shape[2:]
        flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
        if compact or flat.shape[2] == 1:
            rows.append((v, flat))
        else:
            for idx in np.ndindex(*extra):
                j = np.ravel_multi_index(idx, extra)
                label = " ".join(str(i) for i in idx)
                rows.append((f"{v}\n{label}", flat[:, :, j:j + 1]))
    fig, axes = plt.subplots(len(rows), 2, figsize=figsize or (12, 2.5 * len(rows)), squeeze=False)
    for (title, a), (ax_d, ax_t) in zip(rows, axes):
        n_chain, n_draw, k = a.shape
        for c in range(n_chain):
            color = CHAIN_COLORS[c % len(CHAIN_COLORS)]
            for j in range(k):
                x = a[c, :, j]
                if np.ptp(x) > 0:
                    grid = np.linspace(x.min(), x.max(), 200)
                    ax_d.plot(grid, stats.gaussian_kde(x)(grid), color=color, lw=1.2)
                ax_t.plot(np.arange(n_draw), x, color=color, lw=0.6, alpha=0.8)
        ax_d.set_title(title)
        ax_t.set_title(title)
        ax_d.set_yticks([])
    fig.tight_layout()
    return axes


# -----------------------------------------------------------------------------
# Many fits, little memory (added 27 November 2026)
# -----------------------------------------------------------------------------

def compiled_fit(model, num_warmup, num_samples, num_chains=4):
    """Compile a NUTS sampler for `model` once, and return a function that re-runs it.

    The returned function, fit(rng_key, **data), gives the posterior draws of all the
    chains for one dataset, as a dict {parameter name: array of draws}.

    Why it exists. MCMC(NUTS(model)).run(...) compiles its sampler again for every fit.
    On one CPU that takes about ten seconds per fit, and each fit keeps tens of megabytes
    until the kernel stops. A notebook that fits one model to a hundred simulated datasets
    then needs many minutes and several gigabytes. Here jax.jit compiles one chain of the
    fit as a function of the data. The first call compiles; every later call on data of
    the same size only samples.

    What you give up. There is no MCMC object afterwards, so these fits show no progress
    bar and have no print_summary(). Use the ordinary MCMC(...) when you fit a model once
    and want to inspect the fit.

    Measured 27 November 2026 at a workspace's limits (0.9 CPU, 1 GB): a regression with
    five parameters on 5,000 observations compiled in 12 s and then took 0.9 s per chain
    (1,000 warmup and 2,000 sampling iterations).
    """
    import jax
    import jax.numpy as jnp
    from jax import random
    from numpyro.infer import MCMC, NUTS

    @jax.jit
    def one_chain(key, data):
        mcmc = MCMC(NUTS(model), num_warmup=num_warmup, num_samples=num_samples,
                    num_chains=1, progress_bar=False)
        mcmc.run(key, **data)
        return mcmc.get_samples()

    def fit(rng_key, **data):
        chains = [one_chain(key, data) for key in random.split(rng_key, num_chains)]
        return {name: jnp.concatenate([chain[name] for chain in chains]) for name in chains[0]}

    return fit


def free_memory_after_each_cell():
    """Free each sampler's compiled code after every notebook cell.

    Call it once, in a notebook's setup cell. JAX keeps the compiled code of every fit
    until the kernel stops, about 30 MB per fit and more for large models; this call
    registers a function that clears that cache when a cell finishes. Results do not
    change. A later cell that re-runs an earlier fit compiles it again, which costs a few
    seconds. Outside a notebook the call does nothing.

    On Linux (a PrairieLearn workspace) the function also asks the C library to hand
    memory it has already freed back to the system (malloc_trim); added 29 November 2026.
    A workspace has 1 GB of RAM, and what does not fit goes to swap, which is slow.
    """
    import ctypes
    import gc
    import sys
    import jax
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        shell = None
    if shell is None:
        return

    trim = None
    if sys.platform.startswith("linux"):
        try:
            trim = ctypes.CDLL("libc.so.6").malloc_trim
        except (OSError, AttributeError):      # a C library without malloc_trim
            trim = None

    def _free_compiled_code(result=None):
        jax.clear_caches()
        gc.collect()
        if trim is not None:
            trim(0)

    for registered in list(shell.events.callbacks["post_run_cell"]):
        if getattr(registered, "_cs598_free_memory", False):      # called twice: keep one
            shell.events.unregister("post_run_cell", registered)
    _free_compiled_code._cs598_free_memory = True
    shell.events.register("post_run_cell", _free_compiled_code)
