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
# # Pump failure: a posterior for one rate
#
# Ten pumps at the Farley 1 nuclear plant were watched for different lengths of time,
# and the number of failures of each one was recorded (Gaver and O'Muircheartaigh,
# 1987). How often does a pump fail, and is one failure rate enough for all ten?
#
# The first question needs the posterior of a single positive number, which is the
# basic calculation of `jumufraktiv`. The second needs a check of the model against
# the data, and a comparison of its evidence (the probability of the data under a
# model) with that of an alternative.
#
# **New here:** building a prior, computing the evidence and the posterior, changing
# the prior, and checking the fit with the posterior predictive.

# %% [markdown]
# ## The data
#
# Times are in thousands of hours of operation.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from jumufraktiv import MGFDerivative, MGFPrior

hours = np.array([94.32, 15.72, 62.88, 125.76, 5.24, 31.44, 1.048, 1.048, 2.096, 10.48])
failures = np.array([5, 1, 5, 14, 3, 19, 1, 1, 4, 22])

pumps = pd.DataFrame(
    {"hours": hours, "failures": failures, "failures per 1000 h": failures / hours},
    index=pd.RangeIndex(1, 11, name="pump"),
)
display(pumps.round(3))

# %% [markdown]
# The last column is the obvious estimate of each pump's rate. It runs from 0.05 to 2.1,
# and the highest values belong to pumps that were watched for a short time. A rate
# estimated from one failure in 1,048 hours is uncertain by more than a factor of ten,
# so the spread of this column does not show by itself that the pumps differ.
#
# ## One rate for all the pumps
#
# Suppose first that every pump fails at the same rate $\theta$, in failures per
# thousand hours. Pump $i$, watched for $h_i$ thousand hours, then has a Poisson count
# with mean $\theta h_i$. Multiply the ten probabilities together and collect the
# powers of $\theta$:
#
# $$
# L(\theta; y) = c(y)\,\theta^{a} e^{-b\theta},
# \qquad a = \sum_i y_i, \qquad b = \sum_i h_i .
# $$
#
# The data enter the shape of the likelihood through the total number of failures
# $a$ and the total time $b$. The factor $c(y)$ collects everything that does not
# depend on $\theta$. The evidence is the average of this likelihood over the
# prior, and that average is a derivative of the prior's moment-generating function
# $M(t) = E[e^{t\theta}]$, because each derivative with respect to $t$ brings down one
# factor of $\theta$:
#
# $$
# p(y) = c(y)\, E\!\left[\theta^{a} e^{-b\theta}\right]
#      = c(y)\, \frac{\mathrm{d}^{a} M}{\mathrm{d}t^{a}}\bigg|_{t=-b} .
# $$
#
# The package evaluates that derivative. The [core concepts page](../tutorial.rst)
# states the result of Li, van Dyk and Autenrieth (2026) in general, including
# derivatives of fractional order.
#
# ## A prior, the evidence and the posterior
#
# A gamma prior with shape 0.82 and rate 1.26 has mean 0.65 failures per thousand hours
# and a standard deviation of 0.72, so it allows both reliable and unreliable pumps.
# These two values describe the spread of rates among the ten pumps. They maximize the
# probability of the ten counts when every pump has a rate of its own, and the
# [cake tutorial](cake_baking.py) shows how to find such values.

# %%
gamma_prior = MGFPrior.from_registry("gamma", params={"alpha": 0.82, "beta": 1.26})
posterior = MGFDerivative(gamma_prior, data=failures, likelihood="poisson", scale=hours)

print(f"a = {posterior.a:.0f} failures in b = {posterior.b:.3f} thousand hours")
print(f"log evidence = {posterior.evidence():.4f}")

# %% [markdown]
# `scale` is the exposure of each Poisson count. The object returned is the posterior,
# and its methods return moments, intervals, probabilities and densities. Most of them
# return a logarithm unless they are given `log=False`.

# %%
mean = posterior.post_raw_moment(1, log=False)
sd = np.sqrt(posterior.post_central_moment(2, log=False))
low, high = posterior.post_interval(0.95)
above = 1.0 - posterior.post_cdf(0.25, log=False)

print(f"posterior mean          {mean:.4f}")
print(f"posterior sd            {sd:.4f}")
print(f"95% interval            {low:.4f} to {high:.4f}")
print(f"P(rate > 0.25 | data)   {above:.4f}")

# %% [markdown]
# A gamma prior is conjugate to the Poisson likelihood, so this posterior is known in
# closed form. It is a gamma distribution with shape $0.82 + 75$ and rate
# $1.26 + 350.032$, whose mean is $75.82 / 351.292 = 0.2158$. The closed form makes
# the pump data a good first test of a calculation.
#
# ## Changing the prior
#
# The same call works for a prior that is not conjugate. Suppose that no pump fails less
# often than once in 100,000 hours ($\xi = 0.01$), and that high rates become rarer as a
# power law. A Pareto prior describes this belief. Its shape of 0.5 gives the density a
# long tail. The change is in the line that builds the prior.

# %% mystnb={"image": {"alt": "Posterior density under two priors"}}
pareto_prior = MGFPrior.from_registry("pareto", params={"alpha": 0.5, "xi": 0.01})
pareto_posterior = MGFDerivative(
    pareto_prior, data=failures, likelihood="poisson", scale=hours
)

rate = np.linspace(0.12, 0.35, 400)
fig, ax = plt.subplots()
for post, name, color in [
    (posterior, "gamma prior", "C0"),
    (pareto_posterior, "Pareto prior", "C1"),
]:
    density = post.post_density(rate, log=False)
    ax.plot(rate, density, color=color, label=name)
    inside = (rate >= post.post_quantile(0.025)) & (rate <= post.post_quantile(0.975))
    ax.fill_between(rate[inside], density[inside], color=color, alpha=0.15, lw=0)
ax.set(xlabel="failures per 1000 hours", ylabel="posterior density", ylim=(0, None))
ax.legend()
plt.show()

print(f"log evidence, gamma prior   {posterior.evidence():.3f}")
print(f"log evidence, Pareto prior  {pareto_posterior.evidence():.3f}")

# %% [markdown]
# The shaded regions are the 95% intervals. The two posteriors nearly coincide, because
# 75 failures say much more about $\theta$ than either prior does. The two evidences
# are close as well, so the data do not prefer one of these priors.
#
# ## Does one rate fit?
#
# A posterior can be narrow and still describe a wrong model. A direct check is to ask
# what the fitted model would predict for each pump, and to compare that with the
# count that was observed. The posterior predictive is the distribution of a new count
# with exposure $h_i$, averaged over the posterior of $\theta$.

# %% mystnb={"image": {"alt": "Counts and their predictive intervals"}}
counts = np.arange(0, 80)
band = np.empty((hours.size, 2))
for i, exposure in enumerate(hours):
    mass = posterior.post_predictive(counts, scale=exposure, log=False)
    cumulative = np.cumsum(mass)
    band[i] = np.searchsorted(cumulative, [0.025, 0.975])

fig, ax = plt.subplots()
pump = pumps.index
ax.vlines(pump, band[:, 0], band[:, 1], color="C0", lw=9, alpha=0.3)
ax.plot(pump, failures, "o", color="C1", ms=7)
ax.plot([], [], color="C0", lw=9, alpha=0.3, label="95% predictive interval")
ax.plot([], [], "o", color="C1", ms=7, label="observed")
ax.set(xlabel="pump", ylabel="failures", xticks=pump, ylim=(-1, 48))
ax.legend(loc="upper right")
plt.show()

outside = pump[(failures < band[:, 0]) | (failures > band[:, 1])]
print("outside the 95% interval: pumps", ", ".join(map(str, outside)))

# %% [markdown]
# A model that fits leaves at most about one pump in twenty outside its interval. Pumps
# 1, 3 and 4 failed too rarely for a common rate, and pumps 6, 9 and 10 failed too
# often. Each count was also used to fit the model, which pulls the prediction
# towards it, so this check favors the model, and the model still fails it.
#
# ## A rate for each pump
#
# The natural alternative gives every pump its own rate, drawn from the same gamma
# distribution. The ten pumps are then independent, and the evidence is a product of
# ten one-pump evidences.

# %%
separate = [
    MGFDerivative(gamma_prior, data=[y], likelihood="poisson", scale=h)
    for y, h in zip(failures, hours, strict=True)
]
log_evidence_separate = sum(post.evidence() for post in separate)

print(f"log evidence, one rate        {posterior.evidence():.3f}")
print(f"log evidence, a rate per pump {log_evidence_separate:.3f}")

# %% [markdown]
# The difference of 49.4 in the logarithm means that the data are $e^{49.4}$ times more
# probable when each pump has its own rate. The prior was chosen to suit that model,
# which affects at most 2.7 of the 49.4. A prior concentrated at the best common rate,
# $75 / 350.032$, would give the largest possible evidence for one rate, and its
# logarithm is $-79.0$.

# %% mystnb={"image": {"alt": "Failure rate of each pump"}}
means = np.array([post.post_raw_moment(1, log=False) for post in separate])
intervals = np.array([post.post_interval(0.95) for post in separate])

fig, ax = plt.subplots()
ax.axhspan(low, high, color="C5", alpha=0.25, lw=0)
ax.vlines(pump, intervals[:, 0], intervals[:, 1], color="C0", lw=2)
ax.plot(pump, means, "o", color="C0", ms=7, label="posterior mean, 95% interval")
ax.plot(pump, failures / hours, "x", color="C1", ms=8, mew=2, label="failures / hours")
ax.plot([], [], color="C5", alpha=0.25, lw=9, label="one common rate")
ax.set(xlabel="pump", ylabel="failures per 1000 hours", yscale="log", xticks=pump)
ax.legend(loc="lower right")
plt.show()

# %% [markdown]
# Pumps 1 to 4 fail about once in 10,000 hours. The last four, taken together, fail more
# than twenty times as often. On the logarithmic axis, the length of an interval depends
# on the number of failures. Pumps 2, 7 and 8 had one failure each, and the upper limits
# of their intervals are 28 times the lower limits.
#
# ## Using the data in stages
#
# Records often arrive in batches. `update` uses the posterior of the first batch as
# the prior of the second, and the two evidences multiply to the evidence of all the
# data.

# %%
first = MGFDerivative(
    gamma_prior, data=failures[:5], likelihood="poisson", scale=hours[:5]
)
second = first.update(new_data=failures[5:], scale=hours[5:])

print(f"in two stages  {first.evidence() + second.evidence():.6f}")
print(f"all at once    {posterior.evidence():.6f}")

# %% [markdown]
# ## Where to go next
#
# - [Cake baking](cake_baking.py) estimates the distribution of group effects from the
#   data, and handles all the groups in one object.
# - The methods used above are listed under
#   [MGFDerivative](#jumufraktiv.MGFDerivative) in the API reference.
#
# ## Run it yourself
#
# The source of this page is
# [pump_failure.py](https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/pump_failure.py),
# also available as a
# [notebook](https://jsiyangli.github.io/jumufraktiv/tutorials/pump_failure.ipynb). In a
# checkout of the repository, `pip install -e ".[examples]"` installs what the script
# needs. It uses no random numbers and runs in a few seconds.
#
# ## References
#
# - Gaver, D. P. and O'Muircheartaigh, I. G. (1987). Robust empirical Bayes analyses of
#   event rates. *Technometrics* 29(1), 1–15.
#   [doi:10.1080/00401706.1987.10488178](https://doi.org/10.1080/00401706.1987.10488178)
# - Li, S.-Y., van Dyk, D. A. and Autenrieth, M. (2026). Using fractional derivatives
#   to derive marginal densities. *Biometrika* 113(4), asag069.
#   [doi:10.1093/biomet/asag069](https://doi.org/10.1093/biomet/asag069)
