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
# # Cake baking: group effects and fractional derivatives
#
# Frances Cook baked 270 chocolate cakes for a 1938 thesis on oven temperature. She
# mixed 15 batches of batter for each of three recipes, divided every batch into six
# cakes, and baked the six at temperatures from 175 to 225 °C. For each cake she
# measured the angle to which a slice could be bent before it broke.
#
# Does the recipe matter, and does the temperature? Cakes from one batch share the
# conditions under which it was mixed, so their angles are correlated.
#
# **New here:** a gamma likelihood, whose derivative has fractional order, group effects
# with `MGFLinearModel`, hyperparameters (the parameters of the prior) estimated from
# the data, and a check that leads to a better model. The [pump
# tutorial](pump_failure.py) introduces the evidence and the posterior methods.

# %% [markdown]
# ## The data
#
# The angles are not part of this package. The script downloads a fixed version of the
# table from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), which holds
# the copy in the R package lme4. The temperatures are in degrees Celsius. The help page
# of lme4 gives them in degrees Fahrenheit, but the thesis lists 175 °C as 347 °F.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import stats
from scipy.optimize import minimize

from jumufraktiv import MGFDerivative, MGFLinearModel, MGFPrior

cakes = pd.read_csv(
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/lme4/cake.csv"
).rename(columns={"replicate": "batch"})
table = cakes.pivot(index=["recipe", "batch"], columns="temperature", values="angle")
display(table.head(3))

temperature = table.columns.to_numpy()
angles = table.to_numpy(dtype=float)  # shape (45 batches, 6)
recipe = table.index.get_level_values("recipe").to_numpy()

# %% mystnb={"image": {"alt": "Breaking angle against temperature by recipe"}}
fig, axes = plt.subplots(1, 3, sharey=True, figsize=(6.2, 3.4))
for ax, name in zip(axes, "ABC", strict=True):
    rows = angles[recipe == name]
    ax.plot(temperature, rows.T, color="C5", lw=0.9, alpha=0.7)
    ax.plot(temperature, np.exp(np.log(rows).mean(axis=0)), color="C0", lw=2.5)
    ax.set(title=f"recipe {name}", xticks=[180, 200, 220], yscale="log")
axes[0].set_yticks([20, 30, 40, 60], ["20", "30", "40", "60"])
axes[0].minorticks_off()
axes[0].set_ylabel("breaking angle (degrees)")
axes[1].set_xlabel("baking temperature (°C)")
plt.show()

# %% [markdown]
# Each thin line is one batch, and the thick line is their geometric mean. The angle
# tends to rise with temperature in all three panels. A batch with large angles at
# 175 °C tends to have large angles at 225 °C as well, although the lines cross. This
# is what a common factor for all six angles of a batch would produce on a logarithmic
# scale, with some scatter for each cake.
#
# ## The model
#
# Let $\mu_{bj}$ be the typical angle of cake $j$ of batch $b$, given by its recipe and
# its temperature $T_j$:
#
# $$
# \log \mu_{bj} = \beta_0 + \beta_{\text{B}} + \beta_{\text{C}}
#   + \beta_T\,\frac{T_j - 200}{10} ,
# $$
#
# where $\beta_{\text{B}}$ and $\beta_{\text{C}}$ appear only for those recipes, and
# recipe A is the reference. The batch multiplies this angle by $1/\Theta_b$, and the
# cakes scatter around the product with a gamma distribution of shape $\alpha$:
#
# $$
# Y_{bj} \mid \Theta_b \sim \text{Gamma}\!\left(\text{shape } \alpha,\;
#   \text{rate } \frac{\alpha}{\mu_{bj}}\,\Theta_b\right),
# \qquad E[Y_{bj} \mid \Theta_b] = \frac{\mu_{bj}}{\Theta_b} .
# $$
#
# The coefficient of variation of a cake within its batch is $1/\sqrt{\alpha}$. The
# batch factor needs a distribution with $E[1/\Theta_b] = 1$, and $\Theta_b \sim
# \text{Gamma}(\xi + 1, \xi)$, with shape $\xi + 1$ and rate $\xi$, has this property. A
# large $\xi$ means that batches are alike. This is a hierarchical generalized linear
# model in the sense of Lee and Nelder (1996).
#
# ## Why the derivative is fractional
#
# As a function of $\Theta_b$, the likelihood of one cake is proportional to
# $\Theta_b^{\alpha} e^{-(\alpha / \mu_{bj})\, y_{bj} \Theta_b}$. A batch of six cakes
# therefore has order $a = 6\alpha$. The shape $\alpha$ is estimated from the data and
# is almost never a whole number, so the evidence needs a derivative of fractional
# order. The package uses the definition for which
# $D^{a} e^{t\theta} = \theta^{a} e^{t\theta}$ holds at every $a > 0$ and $\theta > 0$.
# The evidence of the [pump tutorial](pump_failure.py) is then
# $D^{a} M(t) = E[\theta^{a} e^{t\theta}]$ at every order. The
# [core concepts page](../tutorial.rst) gives the definition.
#
# ## Building the model
#
# `MGFLinearModel` takes a **design matrix** with one row per cake and one column per
# batch. Entry $(i, b)$ is the known factor that multiplies $\Theta_b$ in the rate of
# cake $i$. Here the factor is $\alpha / \mu_i$ in the column of the cake's own batch
# and zero elsewhere.

# %%
y = angles.ravel()
batch = np.repeat(np.arange(45), 6)
member = (batch[:, None] == np.arange(45)).astype(float)

# Columns: reference, recipe B, recipe C, temperature in steps of 10 degrees.
fixed = np.column_stack(
    [
        np.ones(y.size),
        np.repeat(recipe == "B", 6),
        np.repeat(recipe == "C", 6),
        np.tile((temperature - 200) / 10, 45),
    ]
)
names = ["reference", "recipe B", "recipe C", "10 °C hotter"]


def batch_prior(xi):
    """Distribution of the batch factors, with E[1 / Theta] = 1."""
    return MGFPrior.from_registry("gamma", params={"alpha": xi + 1.0, "beta": xi})


def build(parameters, groups=member, prior=batch_prior):
    """The model at (beta, log alpha, log xi)."""
    beta, (alpha, xi) = parameters[:-2], np.exp(parameters[-2:])
    rate = alpha / np.exp(fixed @ beta)
    return MGFLinearModel(
        prior(xi), y, rate[:, None] * groups, likelihood="gamma", shape=alpha
    )


# %% [markdown]
# ## Estimating the parameters
#
# The 45 batch factors are integrated out inside `evidence`, which leaves six numbers
# to estimate. Maximizing the evidence over them is called empirical Bayes, or maximum
# marginal likelihood. The curvature at the maximum gives approximate standard errors.


# %%
def curvature(function, x, step=1e-3):
    """Matrix of second derivatives, by central differences."""
    shift = step * np.eye(x.size)
    rows = [
        [
            function(x + u + v) - function(x + u - v)
            - function(x - u + v) + function(x - u - v)
            for v in shift
        ]
        for u in shift
    ]  # fmt: skip
    return np.array(rows) / (4 * step**2)


def fit(negative_log_evidence, start):
    """Estimates, standard errors and the maximized log evidence."""
    result = minimize(negative_log_evidence, start, method="BFGS", jac="3-point",
                      options={"gtol": 1e-3})  # fmt: skip
    if not result.success:
        raise RuntimeError(result.message)
    covariance = np.linalg.inv(curvature(negative_log_evidence, result.x))
    return result.x, np.sqrt(np.diag(covariance)), -result.fun


start = np.r_[np.linalg.lstsq(fixed, np.log(y), rcond=None)[0], np.log([40.0, 40.0])]
estimate, error, log_evidence = fit(lambda p: -build(p).evidence(), start)
alpha, xi = np.exp(estimate[-2:])

print(f"maximized log evidence {log_evidence:.2f}")
print(f"alpha = {alpha:.1f}, so each batch has order 6 alpha = {6 * alpha:.2f}")
print(f"spread between batches {1 / np.sqrt(xi - 1):.1%}")
print(f"spread within a batch  {1 / np.sqrt(alpha):.1%}")

# %% [markdown]
# The spread between batches is the standard deviation of $1/\Theta_b$, which is
# $1/\sqrt{\xi - 1}$ for this distribution. Batches differ from each other more than
# two cakes from the same batch do.
#
# ## What ignoring the batches would do
#
# The same regression without batch factors treats the 270 cakes as independent.
# It is the limit of the model in which every $\Theta_b$ equals 1.


# %%
def ignoring_batches(parameters):
    """Negative log likelihood when every batch factor is 1."""
    mu, shape = np.exp(fixed @ parameters[:-1]), np.exp(parameters[-1])
    return -stats.gamma.logpdf(y, shape, scale=mu / shape).sum()


naive, naive_error, naive_log_likelihood = fit(ignoring_batches, start[:-1])

comparison = pd.DataFrame(
    {
        "with batches": estimate[1:4],
        "error with": error[1:4],
        "without batches": naive[1:4],
        "error without": naive_error[1:4],
    },
    index=names[1:],
)
display(comparison.round(3))
print(f"log likelihood ratio {log_evidence - naive_log_likelihood:.1f}")

# %% [markdown]
# The entries are changes in the logarithm of the angle, so 0.05 is about 5%. The
# batch factors add one parameter and raise the maximized log likelihood by 85.
#
# The standard errors change in opposite directions. Temperatures are compared
# **within** batches, where the batch factor cancels, so the model with batches measures
# the slope more precisely. Ten degrees more adds about 5% to the angle, with an error
# of 0.5%. Recipes are compared **between** batches. In this model a recipe has 15
# independent batches, and its error is twice the one obtained by counting 90 separate
# cakes.
#
# ## Checking the batch factors
#
# The model assumes that the 45 batch factors are independent. `posterior(b)` returns
# the posterior of one of them as an ordinary `MGFDerivative`, so the assumption can be
# checked. The angles of a batch are multiplied by $1/\Theta_b$. The posterior mean of
# $1/\Theta_b$ is the moment of order $-1$ of $\Theta_b$, and the interval comes from
# the quantiles of $\Theta_b$.

# %% mystnb={"image": {"alt": "Batch multipliers against batch number"}}
model = build(estimate)
factors = [model.posterior(b) for b in range(45)]
multiplier = np.array([f.post_raw_moment(-1, log=False) for f in factors])
interval = 1.0 / np.array([f.post_interval(0.95) for f in factors])[:, ::-1]

number = np.arange(1, 16)
fig, ax = plt.subplots()
ax.axhline(1.0, color="k", lw=1, ls="--")
for i, name in enumerate("ABC"):
    rows = recipe == name
    place = number + 0.22 * (i - 1)
    ax.vlines(place, *interval[rows].T, color=f"C{i}", lw=2, alpha=0.4)
    ax.plot(place, multiplier[rows], "o", color=f"C{i}", ms=5, label=f"recipe {name}")
ax.set(xlabel="batch number within the recipe", ylabel="multiplier of the angle")
ax.set_xticks(number)
ax.legend(ncols=3, loc="upper right")
plt.show()

pairs = np.corrcoef(multiplier.reshape(3, 15))[np.triu_indices(3, 1)]
print("correlation between recipes, A-B, A-C, B-C:", pairs.round(2))

# %% [markdown]
# The factors are not independent. Batches 1 to 3 have large angles for every recipe,
# and batches 7 and 8 have small angles for every recipe. The experiment explains the
# pattern. Cook (1938) baked for seven weeks and alternated the recipes, and Cochran and
# Cox (1957) assume that the batches with the same number were made in one round.
# Whatever changed between rounds affected all three recipes.
#
# ## Factors for rounds
#
# A new design matrix gives one factor to each round, shared by its 18 cakes. The number
# of parameters stays the same.

# %%
round_number = np.tile(np.repeat(np.arange(15), 6), 3)
in_round = (round_number[:, None] == np.arange(15)).astype(float)

round_estimate, round_error, round_log_evidence = fit(
    lambda p: -build(p, in_round).evidence(), estimate
)
alpha, xi = np.exp(round_estimate[-2:])

comparison = pd.DataFrame(
    {
        "batches": estimate[1:4],
        "error, batches": error[1:4],
        "rounds": round_estimate[1:4],
        "error, rounds": round_error[1:4],
    },
    index=names[1:],
)
display(comparison.round(3))
print(f"log evidence with batches {log_evidence:.2f}")
print(f"log evidence with rounds  {round_log_evidence:.2f}")
print(f"spread between rounds {1 / np.sqrt(xi - 1):.1%}")

# %% [markdown]
# The logarithm of the evidence rises by 10.8, so the data support rounds over
# independent batches. The slope is the same. The errors of the recipes become one third
# as large. Part of the reduction is real, because the recipes are now compared within a
# round. The rest arises because the model treats the 18 cakes of a round as independent
# given its factor, although two batches of the same round may also differ.
#
# A paired comparison includes the variation between batches. Take the mean logarithm of
# the six angles of each batch, and subtract recipe A from the other recipe in every
# round. The round cancels in the 15 differences, and their scatter includes the
# variation between batches.

# %%
batch_mean = np.log(angles).mean(axis=1).reshape(3, 15)
for i, name in [(1, "B"), (2, "C")]:
    difference = batch_mean[i] - batch_mean[0]
    paired_error = difference.std(ddof=1) / np.sqrt(15)
    print(f"recipe {name} - recipe A: {difference.mean():.3f} ± {paired_error:.3f}")

# %% [markdown]
# Recipes B and C give angles 5% to 6% smaller than recipe A, and each difference is 1.5
# to 1.7 times its standard error. Such a difference is weak evidence for an effect of
# the recipe. The effect of the temperature is about ten times its standard error in
# both models.
#
# ## Predicting a cake
#
# The model gives different predictions for another cake from a known round and for a
# cake from a round that has not been baked yet. The first uses the posterior of that
# round's factor. The second uses the distribution of factors between rounds, and its
# density is the evidence of a single observation.

# %% mystnb={"image": {"alt": "Predictive densities for a known and a new round"}}
grid = np.linspace(12, 80, 300)
profile = np.array([1.0, 0.0, 0.0, (205 - 200) / 10])  # recipe A at 205 °C
scale = alpha / np.exp(profile @ round_estimate[:4])

first_round = build(round_estimate, in_round).posterior(0)
known = first_round.post_predictive(grid, shape=alpha, parameter_scale=scale, log=False)
new = [
    np.exp(MGFDerivative(batch_prior(xi), data=[angle], likelihood="gamma",
                         shape=alpha, parameter_scale=scale).evidence())
    for angle in grid
]  # fmt: skip

fig, ax = plt.subplots()
ax.plot(grid, new, color="C5", label="a new round")
ax.plot(grid, known, color="C0", label="another cake from round 1")
ax.set(xlabel="breaking angle at 205 °C (degrees)", ylabel="predictive density")
ax.set_ylim(0, 0.08)
ax.legend()
plt.show()

# %% [markdown]
# Round 1 had the largest angles, so the prediction for another cake from it is higher
# than the one for an unknown round. Its spread is a smaller fraction of its center,
# because the factor of that round is mostly known.
#
# ## Changing the distribution of the factors
#
# A gamma distribution for the factors was convenient, and for it the evidence has a
# closed form. Nothing in the data requires it. An inverse Gaussian distribution with
# mean $\mu$ and shape $\lambda$ has $E[1/\Theta] = 1/\mu + 1/\lambda$, which equals 1
# for $\mu = \lambda / (\lambda - 1)$. Only the function that builds the prior changes.


# %%
def inverse_gaussian_prior(lam):
    """An inverse Gaussian alternative, also with E[1 / Theta] = 1."""
    return MGFPrior.from_registry(
        "inverse gaussian", params={"mu": lam / (lam - 1.0), "lam": lam}
    )


other, _, other_log_evidence = fit(
    lambda p: -build(p, in_round, inverse_gaussian_prior).evidence(), round_estimate
)
print(f"gamma            {round_log_evidence:.2f}   slope {round_estimate[3]:.4f}")
print(f"inverse Gaussian {other_log_evidence:.2f}   slope {other[3]:.4f}")

# %% [markdown]
# The two maximized evidences differ by 0.5, so the data do not choose between the two
# distributions, and the temperature slope is the same to four decimals.
#
# ## Limits of the analysis
#
# - The predictions use the estimated parameters as if they were known. The
#   [ship tutorial](ship_damage.py) carries their uncertainty through.
# - The predictions leave out the variation between batches of one round.
# - The angles are recorded as whole degrees and are treated as continuous.
#
# ## Run it yourself
#
# The source of this page is
# [cake_baking.py](https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/cake_baking.py),
# also available as a
# [notebook](https://jsiyangli.github.io/jumufraktiv/tutorials/cake_baking.ipynb). In a
# checkout of the repository, `pip install -e ".[examples]"` installs what the script
# needs. It downloads the data, uses no random numbers and runs in about ten seconds.
#
# ## References
#
# - Cook, F. E. (1938). *Chocolate cake: I. Optimum baking temperature*. Master's
#   thesis, Iowa State College.
#   [Scan](https://www.sumsar.net/blog/source-of-the-cake-dataset/cook_1938_chocolate_cake.pdf).
# - Cochran, W. G. and Cox, G. M. (1957). *Experimental Designs*, 2nd edition. Wiley.
#   The table of the 270 angles is on page 300.
# - Lee, Y. and Nelder, J. A. (1996). Hierarchical generalized linear models. *Journal
#   of the Royal Statistical Society B* 58(4), 619–656.
#   [doi:10.1111/j.2517-6161.1996.tb02105.x](https://doi.org/10.1111/j.2517-6161.1996.tb02105.x)
