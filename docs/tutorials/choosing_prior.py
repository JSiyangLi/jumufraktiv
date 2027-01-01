# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Choosing a prior
#
# A prior says which values of a parameter are plausible before the data are seen. With
# plenty of data about one parameter, most priors lead to nearly the same posterior. The
# choice matters in three cases: when there are few data for each parameter, when the
# data disagree with the prior, and when models are compared by their evidence (the
# probability of the data under a model).
#
# The package has sixteen priors, and four questions narrow the choice. The tables at
# the end of the page list the properties of every prior.
#
# ## Four questions
#
# 1. **What is the parameter?** The prior describes the parameter $\theta$ of the
#    likelihood. For Poisson counts $\theta$ is a rate. For normal data with a known
#    mean it is the precision $1/\sigma^2$. The [front page](../index.rst) lists
#    $\theta$ for each likelihood, under “Before you start”. Sometimes $\theta$ is a
#    factor that multiplies a known rate, such as the effect of one hospital. Such a
#    factor is called a **frailty**, and its prior usually has mean 1.
# 2. **How likely are very large values?** The **upper tail** is the density at large
#    values. A light tail falls exponentially or faster, and a heavy tail falls more
#    slowly. The tail decides how far an extreme observation moves the estimate. Choose
#    from the light or from the heavy tails below.
# 3. **Does the parameter have limits?** Some priors start at a minimum above 0, and the
#    uniform prior also has a maximum. The posterior has the same limits, whatever the
#    data are.
# 4. **Is the evidence needed?** A Bayes factor is the ratio of two evidences. It needs
#    **proper** priors, whose densities integrate to 1. The improper reference priors
#    below are then excluded.
#
# ## The priors by group
#
# The names in quotation marks are the ones to pass to `MGFPrior.from_registry`.
#
# ### A conjugate benchmark
#
# - `"gamma"` is the natural first choice. Its posterior is again a gamma distribution
#   for every likelihood of the package, so each result can be checked by hand.
#
# ### Light upper tails
#
# A result that changes between the gamma and one of these priors depends on the shape
# of the density. With a light tail, the estimate from an extreme observation stays
# below the observation by a fixed fraction or more. The faster the tail falls, the
# larger the difference is.
#
# - `"inverse gaussian"` gives very little probability to values near 0, and suits a
#   factor that is unlikely to be that small.
# - `"generalized inverse gaussian"` adds a third hyperparameter, which sets the power
#   of $\theta$ in the density. With `p = -1/2` it is the inverse Gaussian. For a
#   positive `p` it approaches a gamma as `chi` goes to 0.
# - `"tempered stable"` also contains the inverse Gaussian. With a small index `alpha`
#   it is close to a gamma. At the same mean and variance, a larger `alpha` gives a
#   longer tail.
# - `"truncated normal"` suits a parameter whose value is known as an estimate with a
#   standard error, and that cannot be negative. Its tail falls faster than
#   exponentially.
# - `"weibull"` has a tail that its hyperparameter `shape` controls. With `shape = 1` it
#   is the exponential distribution. Above 1 the tail is lighter than exponential. Below
#   1 it is heavier, and the prior then belongs with the heavy tails.
#
# ### A flexible mixture
#
# - `"gamma mixture"` is a weighted sum of gamma densities. It suits a population with
#   two or more kinds of members, such as a large group of ordinary units and a small
#   group with high rates.
#
# ### Heavy upper tails
#
# These priors are **robust**. An observation that is far enough above the prior mean
# keeps most of its own value. How far that is depends on the prior. A lognormal with a
# small `sigma` needs a much more extreme observation than one with a large `sigma`.
#
# - `"lognormal"` suits a parameter that varies by factors, because $\log\theta$ is
#   normal. Its tail falls more slowly than an exponential and faster than any power.
# - `"beta prime"` behaves like a gamma prior near zero and has a power-law tail. Its
#   shape `b` sets the power.
# - `"burr xii"` also joins a power at small values to a power-law tail. With `k = 1` it
#   is the log-logistic distribution.
# - `"pareto"` is a power law above a known minimum `xi`. It suits quantities such as
#   the brightness of sources above a detection limit.
# - `"broken power law"` is a power law above a minimum `g1` whose slope changes at
#   `g2`. It suits a population with such a change. The density also jumps at `g2`.
#
# ### Limits on both sides
#
# - `"uniform"` has the same density everywhere between `a` and `b`. It suits a
#   parameter with physical limits and no preferred value between them.
#
# ### Improper reference priors
#
# The densities of these priors have an infinite integral. They serve as a reference
# when no scale for $\theta$ is known in advance.
#
# - `"heaviside"` is flat above a minimum `k`, which can be 0.
# - `"power"` is a power of $\theta$. With a small `power` it is close to $1/\theta$.
# - `"truncated log uniform"` is $1/\theta$ above a minimum, which gives equal weight to
#   equal ranges of $\log\theta$.
#
# ## What the tail does
#
# The first figure compares four priors with the same mean, 1. The gamma and the
# lognormal have standard deviation 1. The truncated normal is a half-normal
# distribution, which is highest at 0. The beta-prime has the shape `b = 2`, so its
# density falls as $\theta^{-3}$ at large values.

# %% mystnb={"image": {"alt": "Densities of four priors with mean one, on log axes"}}
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from jumufraktiv import MGFDerivative, MGFPrior, mgfDerivative

from_registry = MGFPrior.from_registry
priors = {
    "truncated normal": from_registry(
        "truncated normal", {"mu": 0.0, "sigma": np.sqrt(np.pi / 2)}
    ),
    "gamma": from_registry("gamma", {"alpha": 1.0, "beta": 1.0}),
    "lognormal": from_registry(
        "lognormal", {"mu": -np.log(2) / 2, "sigma": np.sqrt(np.log(2))}
    ),
    "beta-prime": from_registry("beta prime", {"a": 2.0, "b": 2.0, "scale": 0.5}),
}
styles = dict(
    zip(priors, [("C4", ":"), ("C0", "-"), ("C1", "--"), ("C2", "-.")], strict=True)
)

theta = np.geomspace(0.1, 60.0, 400)
fig, ax = plt.subplots()
for name, prior in priors.items():
    color, line = styles[name]
    ax.loglog(theta, prior.pdf_func(theta), line, color=color)
for name, x, y in [
    ("truncated normal", 0.95, 1e-6),
    ("gamma", 19.0, 1.5e-8),
    ("lognormal", 31.0, 1e-6),
    ("beta-prime", 17.0, 1e-3),
]:
    ax.text(x, y, name, color=styles[name][0])
ax.set(
    xlabel=r"parameter $\theta$",
    ylabel="prior density",
    xlim=(0.1, 60),
    ylim=(1e-8, 3),
)
ax.minorticks_off()
plt.show()

# %% [markdown]
# From a third of the mean to three times the mean, the four densities are within a
# factor of three of each other. At ten times the mean, the beta-prime density is 27
# times the gamma density, and the gamma density is more than a billion times the
# truncated normal density.
#
# The second figure shows the effect on an estimate. One count $y$ is observed with one
# unit of exposure, and it has a Poisson distribution with mean $\theta$. The count
# itself is the estimate from the data alone. The figure gives the posterior mean of
# $\theta$ for counts from 0 to 30, where the prior expects 1.

# %% mystnb={"image": {"alt": "Posterior mean against the observed count"}}
counts = np.arange(31)
posterior_mean = {
    name: np.array(
        [
            MGFDerivative(prior, data=[y], likelihood="poisson").post_raw_moment(
                1, log=False
            )
            for y in counts
        ]
    )
    for name, prior in priors.items()
}

fig, ax = plt.subplots()
ax.plot(counts, counts, color="0.6", lw=1.5)
ax.text(19.5, 21.5, "the count itself", color="0.4", ha="right")
for name, mean in posterior_mean.items():
    color, line = styles[name]
    ax.plot(counts, mean, line, color=color)
    ax.text(30.6, mean[-1], name, color=color, va="center")
ax.set(
    xlabel="observed count $y$",
    ylabel=r"posterior mean of $\theta$",
    xlim=(0, 30),
    ylim=(0, 31),
)
plt.show()

# %% [markdown]
# - With the **gamma** prior the posterior mean is $(y + 1)/2$. The estimate is halfway
#   between the prior mean and the count, for every count.
# - With the **truncated normal** prior the estimate is lower. Its density at high rates
#   is so small that a count of 30 gives an estimate near 6.
# - With the **beta-prime** prior the estimate at a large count is about 2 below the
#   count. The difference approaches the shape `b` as the count grows.
# - With the **lognormal** prior the estimate at a large count is between those of the
#   gamma and the beta-prime.
#
# A light tail suits units that are known to be similar, where an extreme value is
# probably noise. A heavy tail suits a population in which a few members differ greatly
# from the others. Where neither is known, compute the result with a light and with a
# heavy tail and compare. The [coal-mining tutorial](coal_mining.py) does this for three
# priors and three prior means.
#
# ## Four priors in a small model
#
# A hospital unit is expected to have 2.1, 2.4 and 2.0 cases in three years, from the
# rates of all the hospitals in its region. It had 4, 6 and 5. These numbers are
# synthetic. Let the count in each year have a Poisson distribution whose mean is the
# expected number times a factor $\theta$. The same $\theta$ applies to the three years,
# and its prior has mean 1. The argument `scale` holds the expected numbers.

# %%
cases = [4, 6, 5]
expected_cases = [2.1, 2.4, 2.0]
summaries = {}


def summary(prior):
    """Posterior of the factor under a prior with mean 1, and the log evidence."""
    variance = mgfDerivative(2, prior, t=0.0, log=False) - 1
    posterior = MGFDerivative(
        prior, data=cases, likelihood="poisson", scale=expected_cases
    )
    mean = posterior.post_raw_moment(1, log=False)
    low, high = posterior.post_interval(0.95)
    return {
        "prior sd": np.sqrt(variance),
        "posterior mean": mean,
        "95% low": low,
        "95% high": high,
        "log evidence": posterior.evidence(),
    }


print(f"observed / expected = {sum(cases) / sum(expected_cases):.2f}")

# %% [markdown]
# **Beta-prime.** Choose the shapes. `a` sets the behavior near zero, and `b` sets the
# tail. The mean is finite for `b > 1`, and the scale $(b - 1)/a$ makes it 1.

# %%
a, b = 2.0, 3.0
beta_prime = from_registry("beta prime", {"a": a, "b": b, "scale": (b - 1) / a})
summaries["beta-prime"] = summary(beta_prime)

# %% [markdown]
# **Lognormal.** Choose `sigma`, the standard deviation of $\log\theta$. Setting `mu` to
# $-\sigma^2/2$ makes the mean 1. The median is then below 1.

# %%
sigma = 0.6
lognormal = from_registry("lognormal", {"mu": -(sigma**2) / 2, "sigma": sigma})
summaries["lognormal"] = summary(lognormal)

# %% [markdown]
# **Tempered stable.** Choose the index `alpha` between 0 and 1, and the rate `lam` at
# which the tail falls. The value of `delta` below makes the mean 1, and the variance is
# then $(1 - \alpha)/\lambda$.

# %%
alpha, lam = 0.3, 2.0
tempered = from_registry(
    "tempered stable",
    {"alpha": alpha, "lam": lam, "delta": lam ** (1 - alpha) / alpha},
)
summaries["tempered stable"] = summary(tempered)

# %% [markdown]
# **Truncated normal.** Here `mu` and `sigma` are the mean and the standard deviation
# before the negative values are removed. Removing them raises the mean. Choose the
# three hyperparameters for the shape of the density, compute the mean, and divide all
# three by it. The moment of order 1 of a prior is the first derivative of its
# moment-generating function at $t = 0$.

# %%
shape = {"mu": 1.0, "sigma": 0.6, "lower": 0.0}
mean = mgfDerivative(1, from_registry("truncated normal", shape), t=0.0, log=False)
truncated = from_registry(
    "truncated normal", {name: value / mean for name, value in shape.items()}
)
summaries["truncated normal"] = summary(truncated)

# %% [markdown]
# The table has the standard deviation (sd) of each prior, the posterior of the factor
# and the log evidence.

# %%
display(pd.DataFrame(summaries).T.round(2))

# %% [markdown]
# The data alone suggest a factor of 2.3. Every prior moves the estimate toward 1. The
# truncated normal moves it most, because it has the smallest standard deviation and the
# lightest tail. All four intervals lie above 1. The four evidences are close to each
# other, so fifteen cases do not say which prior is better.
#
# The other tutorials use the same kind of model with real data. The [pump
# tutorial](pump_failure.py) has one rate for each pump. The [ship
# tutorial](ship_damage.py) gives each group of ships a factor with an inverse Gaussian
# prior.
#
# ## Improper priors
#
# A flat prior on all positive rates has a density with an infinite integral. The same
# density times 10 describes the same prior. Such a constant cancels in the posterior.
# It does not cancel in the evidence, which would be ten times larger. The package
# therefore gives the posterior results and refuses the evidence.

# %%
flat = from_registry("heaviside", {"k": 0.0})
print(f"is the prior proper? {flat.is_proper}")

posterior = MGFDerivative(flat, data=cases, likelihood="poisson", scale=expected_cases)
mean = posterior.post_raw_moment(1, log=False)
low, high = posterior.post_interval(0.95)
print(f"posterior mean {mean:.2f}, 95% interval {low:.2f} to {high:.2f}")
try:
    posterior.evidence()
except ValueError as error:
    refusal = str(error)
    print(f"evidence: {refusal.split(':')[0]}")

# %% [markdown]
# The posterior must itself be proper. With Poisson counts and any of the three improper
# priors it is, when the total exposure is positive. [Core concepts](../tutorial.rst)
# has more on improper priors.
#
# ## Reference tables
#
# The first table says where each prior puts its probability and which quantities are
# finite. The moment of order $q \ge 0$ is $E[\theta^q]$. $M(t) = E[e^{t\theta}]$ is the
# moment-generating function (MGF). The evidence uses it at $t \le 0$, where it is
# finite for every proper prior. An improper prior has the integral of $e^{t\theta}$
# times its density in place of $M(t)$.
#
# | Prior | Hyperparameters | Support | Finite moments | $M(t)$ is finite for |
# | --- | --- | --- | --- | --- |
# | `gamma` | `alpha`, `beta` | above 0 | all | $t <$ `beta` |
# | `inverse gaussian` | `mu`, `lam` | above 0 | all | $t <$ `lam / (2 * mu**2)` |
# | `generalized inverse gaussian` | `p`, `chi`, `psi` | above 0 | all | $t <$ `psi / 2` |
# | `tempered stable` | `alpha`, `lam`, `delta` | above 0 | all | $t <$ `lam` |
# | `truncated normal` | `mu`, `sigma`, `lower` | above `lower` | all | every $t$ |
# | `weibull` | `shape`, `scale` | above 0 | all | every $t$ |
# | `gamma mixture` | `weights`, `alpha`, `beta` | above 0 | all | $t <$ `min(beta)` |
# | `lognormal` | `mu`, `sigma` | above 0 | all | $t \le 0$ |
# | `beta prime` | `a`, `b`, `scale` | above 0 | $q <$ `b` | $t \le 0$ |
# | `burr xii` | `c`, `k`, `scale` | above 0 | $q <$ `c * k` | $t \le 0$ |
# | `pareto` | `alpha`, `xi` | above `xi` | $q <$ `alpha` | $t \le 0$ |
# | `broken power law` | `gamma1`, `gamma2`, `g1`, `g2` | above `g1` | $q <$ `gamma2` | $t \le 0$ |
# | `uniform` | `a`, `b` | `a` to `b` | all | every $t$ |
# | `heaviside` | `k` | above `k` | none | $t < 0$ |
# | `power` | `power` | above 0 | none | $t < 0$ |
# | `truncated log uniform` | `lower` | above `lower` | none | $t < 0$ |
#
# The Weibull entry is for a `shape` above 1. With `shape = 1` the limit is `1 / scale`,
# and with a smaller shape $M(t)$ is finite for $t \le 0$. For some priors $M(t)$ is
# also finite at the limit itself, as for the inverse Gaussian.
#
# The second table says how the MGF and its derivatives are computed. A *formula* is
# fast and uses special functions where they are needed. An *integral* over the density
# works for every prior. The default method takes the formula where there is one. The
# page on [derivatives](derivative_routes.py) compares the two. The last column gives
# the hyperparameters that make the mean equal to 1. In it, `mean` is the mean that the
# prior has before the change. The improper priors have no mean.
#
# | Prior | $M(t)$ | Derivatives | Mean 1 |
# | --- | --- | --- | --- |
# | `gamma` | formula | formula | `beta = alpha` |
# | `inverse gaussian` | formula | formula | `mu = 1` |
# | `generalized inverse gaussian` | formula | formula | `chi = chi / mean`, `psi = psi * mean` |
# | `tempered stable` | formula | formula | `delta = lam**(1 - alpha) / alpha` |
# | `truncated normal` | formula | integral | `mu = mu / mean`, `sigma = sigma / mean`, `lower = lower / mean` |
# | `weibull` | integral | integral | `scale = 1 / special.gamma(1 + 1 / shape)` |
# | `gamma mixture` | formula | formula | `beta = beta * mean` |
# | `lognormal` | integral | integral | `mu = -(sigma**2) / 2` |
# | `beta prime` | formula | formula | `scale = (b - 1) / a`, for `b > 1` |
# | `burr xii` | integral | integral | `scale = 1 / (k * special.beta(k - 1 / c, 1 + 1 / c))`, for `c * k > 1` |
# | `pareto` | formula | formula | `xi = (alpha - 1) / alpha`, for `alpha > 1` |
# | `broken power law` | formula | formula | `g1 = g1 / mean`, `g2 = g2 / mean`, for `gamma2 > 1` |
# | `uniform` | formula | formula | `b = 2 - a`, for `a < 1` |
# | `heaviside` | formula | formula | no mean |
# | `power` | formula | formula | no mean |
# | `truncated log uniform` | formula | formula | no mean |
#
# Here `special` is `scipy.special`.
#
# The [reference of the built-in priors](../api/priors.rst) has the density of each
# prior and the formulas. A prior that is not in the tables can be [supplied by
# hand](../tutorial.rst).
#
# ## Run it yourself
#
# The source of this page is
# [choosing_prior.py](https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/choosing_prior.py),
# also available as a
# [notebook](https://jsiyangli.github.io/jumufraktiv/tutorials/choosing_prior.ipynb). In
# a checkout of the repository, `pip install -e ".[examples]"` installs what the script
# needs. It runs in a few seconds.
