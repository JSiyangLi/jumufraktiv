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
# # Ship damage: a rate regression with uncertain parameters
#
# Waves damage the forward sections of cargo ships. McCullagh and Nelder (1989) analyze
# counts of damage incidents for five types of ship, labelled A to E, built and operated
# in different periods. Which types are damaged more often, once time at sea and age are
# taken into account?
#
# A Poisson regression answers the question with narrow intervals. The counts may vary
# more than that regression allows, and the intervals become wider when the model allows
# for the extra variation.
#
# **New here:** exposures and covariates in a regression, a random effect for each
# group of ships, the uncertainty of every parameter carried into the comparisons, and
# a predictive check. The [cake tutorial](cake_baking.py) introduces group effects.

# %% [markdown]
# ## The data
#
# Each row counts the incidents of one type of ship, built in one period and operated
# in one period, over the total months that such ships were in service. The counts are
# not part of this package. The script downloads a fixed version of the table from
# [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), which holds the copy in
# the R package MASS. Six combinations had no service, and the script leaves them out.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import stats
from scipy.special import gammaln

from jumufraktiv import MGFLinearModel, MGFPrior
from jumufraktiv.MGFdictionary.inverseGaussianMGF import (
    inverse_gaussian_log_mgf_derivative,
)

table = pd.read_csv(
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/MASS/ships.csv"
).query("service > 0")
built = {60: "1960-64", 65: "1965-69", 70: "1970-74", 75: "1975-79"}
operated = {60: "1960-74", 75: "1975-79"}
ships = pd.DataFrame(
    {
        "type": table["type"],
        "built": table["year"].map(built),
        "operated": table["period"].map(operated),
        "service_months": table["service"],
        "incidents": table["incidents"],
    }
).reset_index(drop=True)
display(ships.head(4))

totals = ships.groupby("type")[["service_months", "incidents"]].sum()
totals["per 1000 months"] = 1000 * totals["incidents"] / totals["service_months"]
display(totals.round(2))

# %% [markdown]
# Service time ranges from 45 to 44,882 months. Type B has most of the incidents,
# because it was at sea far more than the others, and its rate is the lowest. Almost
# half of its service was by ships built in 1960–64, against 2% for type A. Age may
# matter, so the crude rates in the last column are not yet a fair comparison.
#
# ## Poisson regression
#
# Row $i$ has $E_i$ thousand months of service. Its expected count is
#
# $$
# m_i = E_i \exp(x_i \cdot \beta),
# $$
#
# where $x_i$ holds a constant and indicators for the type, the period of construction
# and the period of operation. Type A, built in 1960–64 and operated in 1960–74, is the
# reference. The priors are independent normal distributions, with standard deviation 3
# for the constant and 1 for every other coefficient. A coefficient of 1 is a factor of
# 2.7 in the rate, so these priors allow large effects.

# %%
y = ships["incidents"].to_numpy(dtype=float)
service = ships["service_months"].to_numpy() / 1000.0
covariates = pd.get_dummies(
    ships[["type", "built", "operated"]], drop_first=True, dtype=float
)
x = np.column_stack([np.ones(y.size), covariates])
prior_sd = np.r_[3.0, np.ones(x.shape[1] - 1)]

print(f"{y.size} rows and {x.shape[1]} coefficients:")
print(", ".join(["constant", *covariates.columns]))

# %% [markdown]
# ## A factor for each cohort of ships
#
# Ships of one type and one period of construction form a **cohort**. A cohort may have
# a design fault or a route with rough seas that none of the covariates describe. If so,
# its count differs from $m_i$ in both periods of operation, and by the same factor.
# Give cohort $g$ an unknown multiplier $\Theta_g$ with mean 1:
#
# $$
# Y_i \mid \Theta \sim \text{Poisson}(m_i\,\Theta_{g(i)}), \qquad
# \Theta_g \sim \text{inverse Gaussian}(1, 1/\sigma^2) .
# $$
#
# The standard deviation of the multiplier is $\sigma$. At $\sigma = 0$ every multiplier
# is 1 and the model is the Poisson regression again. The prior of $\sigma$ is
# half-normal with scale 0.5, so multipliers that differ by a factor of two or more are
# possible and very large ones are unlikely. Holla (1967) and Dean, Lawless and Willmot
# (1989) study the mixture of a Poisson with an inverse Gaussian distribution, and the
# second paper uses it for regression.
#
# In `MGFLinearModel` the cohorts are the columns of the design, and the entries are
# the $m_i$.

# %%
cohort_names, cohort = np.unique(
    ships["type"] + " " + ships["built"], return_inverse=True
)
member = (cohort[:, None] == np.arange(cohort_names.size)).astype(float)


def build(beta, sigma):
    """The model for one value of the parameters."""
    expected = service * np.exp(x @ beta)
    prior = MGFPrior.from_registry(
        "inverse gaussian", params={"mu": 1.0, "lam": 1.0 / sigma**2}
    )
    return MGFLinearModel(prior, y, expected[:, None] * member)


example = np.zeros(x.shape[1])
print(f"{cohort_names.size} cohorts")
print(f"log evidence at beta = 0, sigma = 0.3: {build(example, 0.3).evidence():.4f}")

# %% [markdown]
# ## The same evidence for many parameter values at once
#
# The parameters $\beta$ and $\sigma$ are uncertain, and averaging over them needs the
# evidence at tens of thousands of values. Building one model for each would be slow.
# The structure of the problem allows a faster calculation. Given the parameters, the
# cohorts are independent, and cohort $g$ contributes one derivative of order $a_g =
# \sum_i y_i$ at the point $-b_g = -\sum_i m_i$, where the sums run over its own rows
# and $M_\sigma$ is the moment-generating function of the multiplier:
#
# $$
# \log p(y \mid \beta, \sigma) = \sum_i \big(y_i \log m_i - \log y_i!\big)
#   + \sum_g \log \frac{\mathrm{d}^{a_g} M_\sigma}{\mathrm{d}t^{a_g}}(-b_g) .
# $$
#
# For the inverse Gaussian distribution this derivative has a closed form, which the
# package provides as a function of arrays.


# %%
def log_likelihood(beta, sigma=None):
    """Log evidence for each row of beta, shape (draws, coefficients).

    Without sigma it is the log likelihood of the Poisson regression.
    """
    log_expected = np.log(service) + beta @ x.T
    expected = np.exp(log_expected)
    total = log_expected @ y - gammaln(y + 1).sum()
    if sigma is None:
        return total - expected.sum(axis=1)
    derivatives = inverse_gaussian_log_mgf_derivative(
        y @ member, -expected @ member, 1.0, 1.0 / sigma[:, None] ** 2
    )
    return total + derivatives.sum(axis=1)


print(f"through arrays: {log_likelihood(example[None], np.array([0.3]))[0]:.4f}")

# %% [markdown]
# The two routes agree.
#
# ## Averaging over the parameters
#
# **Importance sampling** draws parameters from a convenient distribution and weights
# each draw by the posterior density over the density it was drawn from. The weighted
# draws represent the posterior, and the average weight estimates the evidence of the
# whole model. It works when the convenient distribution covers the posterior. Here
# $\sigma$ is drawn from its own prior, and $\beta$ from a multivariate $t$
# distribution. The first round centers it on the most probable coefficients of the
# Poisson regression and makes it twice as wide as their uncertainty. Two more rounds
# take the center and the width from the weighted draws of the round before.


# %%
def poisson_mode():
    """Most probable beta of the Poisson regression, and its covariance."""
    beta = np.zeros(x.shape[1])
    for _ in range(25):  # Newton's method
        expected = service * np.exp(x @ beta)
        precision = x.T @ (expected[:, None] * x) + np.diag(prior_sd**-2.0)
        gradient = x.T @ (y - expected) - beta / prior_sd**2
        beta = beta + np.linalg.solve(precision, gradient)
    return beta, np.linalg.inv(precision)


def sample_posterior(rng, with_cohorts, draws=40_000, sigma_scale=0.5):
    """Posterior draws of (beta, sigma), the log evidence, and the effective size."""
    center, covariance = poisson_mode()
    width = 4.0 * covariance
    for _ in range(3):
        proposal = stats.multivariate_t(center, width, df=7, seed=rng)
        beta = proposal.rvs(draws)
        sigma = np.abs(rng.normal(0.0, sigma_scale, draws)) if with_cohorts else None
        log_weight = (
            log_likelihood(beta, sigma)
            + stats.norm.logpdf(beta, scale=prior_sd).sum(axis=1)
            - proposal.logpdf(beta)
        )
        weight = np.exp(log_weight - log_weight.max())
        log_evidence = np.log(weight.mean()) + log_weight.max()
        weight /= weight.sum()
        center = weight @ beta
        width = 1.2 * np.cov(beta.T, aweights=weight)
    keep = rng.choice(draws, size=4000, p=weight)
    effective = 1.0 / np.sum(weight**2)
    return beta[keep], sigma[keep] if with_cohorts else None, log_evidence, effective


rng = np.random.default_rng(1989)
beta_poisson, _, evidence_poisson, size_poisson = sample_posterior(rng, False)
beta, sigma, evidence_cohorts, size_cohorts = sample_posterior(rng, True)

print("                     log evidence   effective draws")
print(f"Poisson regression   {evidence_poisson:.2f}         {size_poisson:.0f}")
print(f"with cohort factors  {evidence_cohorts:.2f}         {size_cohorts:.0f}")
low, middle, high = np.quantile(sigma, [0.025, 0.5, 0.975])
print(f"sigma: median {middle:.2f}, 95% interval {low:.2f} to {high:.2f}")

# %% [markdown]
# The effective number of draws is the number of equally weighted draws that would be
# as precise. Thousands of them are enough for the summaries below.
#
# The two evidences differ by 0.8, so the counts alone hardly distinguish the models. A
# standard deviation $\sigma$ near zero remains possible, and so does one of 0.8. An
# analysis that reports the Poisson regression alone has chosen $\sigma = 0$ without
# support from the data.
#
# ## Comparing the types
#
# The exponential of a coefficient is the ratio of a type's rate to that of type A, for
# ships of the same age in the same period.

# %%
types = list("BCDE")
summary = []
for label, draws in [("Poisson", beta_poisson), ("cohorts", beta)]:
    ratio = np.exp(draws[:, 1:5])
    low, middle, high = np.quantile(ratio, [0.025, 0.5, 0.975], axis=0)
    below = (ratio < 1).mean(axis=0)
    summary.append(
        pd.DataFrame(
            {"median": middle, "low": low, "high": high, "P(below A)": below},
            index=pd.MultiIndex.from_product([[label], types]),
        )
    )
rates = pd.concat(summary)
display(rates.round(3))

# %% mystnb={"image": {"alt": "Rate of each ship type relative to type A"}}
fig, ax = plt.subplots()
place = np.arange(4)
for shift, label, color in [(-0.1, "Poisson", "C5"), (0.1, "cohorts", "C0")]:
    part = rates.loc[label]
    ax.vlines(place + shift, part["low"], part["high"], color=color, lw=3)
    name = {"Poisson": "Poisson regression", "cohorts": "with cohort factors"}[label]
    ax.plot(place + shift, part["median"], "o", color=color, ms=8, label=name)
ax.axhline(1.0, color="k", lw=1, ls="--")
ax.set(xlabel="ship type", ylabel="rate relative to type A", yscale="log")
ax.set_xticks(place, types)
ax.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
ax.minorticks_off()
ax.legend(loc="upper left")
plt.show()

# %% [markdown]
# The medians hardly move and the intervals become wider. For types B and C the Poisson
# regression gives intervals that exclude equality with type A. With cohort factors the
# intervals include it.
#
# The cause is the same as for the recipes in the first model of the cake tutorial.
# Types are compared between cohorts, and each type has only four of them. Type B's
# 138,000 months of service reduce the noise in its counts, and they do not add cohorts.

# %% [markdown]
# ## Which cohorts stand out
#
# At fixed parameters, `posterior(g)` is the posterior of the multiplier of cohort $g$.
# The parameters are uncertain, so multipliers are drawn at 200 different draws of
# $(\beta, \sigma)$ and collected.

# %% mystnb={"image": {"alt": "Multiplier of each cohort"}}
values = []
for b, s in zip(beta[:200], sigma[:200], strict=True):
    model = build(b, s)
    uniform = rng.uniform(size=(cohort_names.size, 10))
    values.append([model.posterior(g).post_sample(u=u) for g, u in enumerate(uniform)])
multipliers = np.concatenate(values, axis=1)  # shape (20 cohorts, 2000 draws)

low, high = np.quantile(multipliers, [0.025, 0.975], axis=1)
mean = multipliers.mean(axis=1)
order = np.argsort(mean)
place = np.arange(cohort_names.size)

fig, ax = plt.subplots(figsize=(6.2, 5.2))
ax.axvline(1.0, color="k", lw=1, ls="--")
ax.hlines(place, low[order], high[order], color="C0", lw=2.5, alpha=0.4)
ax.plot(mean[order], place, "o", color="C0", ms=6)
ax.set_yticks(place, [name.replace("-", "–") for name in cohort_names[order]])
ax.set(xlabel="cohort multiplier, mean and 95% interval", xlim=(0, None))
plt.show()

for g in order[-2:]:
    print(f"{cohort_names[g]}: P(multiplier > 1) = {(multipliers[g] > 1).mean():.2f}")

# %% [markdown]
# Ships of type E built in 1965–69 and of type D built in 1970–74 had more incidents
# than their type and age explain, and they are the first cohorts to investigate
# further. Every interval includes 1, so no single cohort is established as unusual.
#
# ## A predictive check
#
# Does each model produce data as irregular as the real data? Measure irregularity by
# the squared distance between the counts and their expected values, each divided by
# the expected value:
#
# $$
# D(y, \beta) = \sum_i \frac{(y_i - m_i)^2}{m_i} .
# $$
#
# For every draw of the parameters, simulate a new set of counts from the model and
# compare its $D$ with that of the real counts (Gelman, Meng and Stern, 1996). If the
# model fits, the simulated $D$ exceeds the real one in a fraction of the draws that is
# not close to 0 or 1. The real counts have a range of values of $D$ too, because $m_i$
# depends on the draw.


# %% mystnb={"image": {"alt": "Real and simulated irregularity"}}
def irregularity(counts, expected):
    """The discrepancy D, for each row of draws."""
    return np.sum((counts - expected) ** 2 / expected, axis=1)


def check(beta, sigma=None):
    """D of the real counts and of simulated ones, at each draw."""
    expected = service * np.exp(beta @ x.T)
    rate = expected
    if sigma is not None:
        shape = (sigma.size, cohort_names.size)
        rate = expected * rng.wald(1.0, 1.0 / sigma[:, None] ** 2, shape)[:, cohort]
    return irregularity(y, expected), irregularity(rng.poisson(rate), expected)


checks = {
    "Poisson regression": check(beta_poisson),
    "with cohort factors": check(beta, sigma),
}
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.2, 3.4))
bins = np.geomspace(8, 2000, 45)
for ax, (title, (real, simulated)) in zip(axes, checks.items(), strict=True):
    ax.hist(simulated, bins, color="C0", alpha=0.5, label="simulated")
    ax.hist(real, bins, color="C1", histtype="step", lw=2, label="real")
    ax.set(title=title, yticks=[], xscale="log")
    ax.set_xticks([10, 100, 1000], ["10", "100", "1000"])
    ax.spines["left"].set_visible(False)
    print(f"P(simulated D > real D), {title}: {np.mean(simulated > real):.3f}")
fig.supxlabel("irregularity $D$", fontsize=12)
axes[1].legend()
plt.show()

# %% [markdown]
# The Poisson regression rarely produces counts as irregular as the real ones. The
# model with cohort factors does so about half of the time. The check and the evidence
# answer different questions. The evidence averages over all the values of $\sigma$ that
# the prior allows, and it is nearly the same for both models. The check asks whether
# the fitted model describes these data, and the Poisson regression describes them less
# well.
#
# ## Conclusions
#
# Types B and C are probably damaged less often than type A, and type E probably more
# often, with probabilities near 0.9. The Poisson regression would make the statements
# about B and C almost certain, with probabilities of 0.999 and 0.99. McCullagh and
# Nelder also found more variation than a Poisson model allows and widened their
# standard errors to account for it. The cohort factors do so with a model of where the
# variation comes from.
#
# Another grouping needs a change in the line that defines `cohort_names` and `cohort`.
# Including the period of operation there gives every row its own factor, which then
# does not persist from one period to the next.
#
# The [coal-mining tutorial](coal_mining.py) averages over a list of models for one set
# of counts. The counts here had no background. The [X-ray tutorial](xray_sources.py)
# adds one, and estimates the distribution of the rates themselves.
#
# ## Run it yourself
#
# The source of this page is
# [ship_damage.py](https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/ship_damage.py),
# also available as a
# [notebook](https://jsiyangli.github.io/jumufraktiv/tutorials/ship_damage.ipynb). In a
# checkout of the repository, `pip install -e ".[examples]"` installs what the script
# needs. It downloads the data. Its random numbers come from a generator with a fixed
# seed, and it runs in about half a minute.
#
# ## References
#
# - Dean, C., Lawless, J. F. and Willmot, G. E. (1989). A mixed Poisson-inverse-Gaussian
#   regression model. *Canadian Journal of Statistics* 17(2), 171–181.
#   [doi:10.2307/3314846](https://doi.org/10.2307/3314846)
# - Gelman, A., Meng, X.-L. and Stern, H. (1996). Posterior predictive assessment of
#   model fitness via realized discrepancies. *Statistica Sinica* 6, 733–807.
# - Holla, M. S. (1967). On a Poisson-inverse Gaussian distribution. *Metrika* 11,
#   115–121. [doi:10.1007/BF02613581](https://doi.org/10.1007/BF02613581)
# - McCullagh, P. and Nelder, J. A. (1989). *Generalized Linear Models*, 2nd edition.
#   Chapman and Hall. The data are in section 6.3.2.
