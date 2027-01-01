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
# # Derivatives by formula and by integral
#
# Every result of the package is built from derivatives of the prior's moment-generating
# function (MGF) $M(t) = E[e^{t\theta}]$. The evidence of a likelihood $c(y)\,\theta^{a}
# e^{-b\theta}$ is $c(y)$ times the derivative of order $a$ at the point $t = -b$. The
# default method has two ways to compute the derivative:
#
# - **By formula** (`"analytic"`). For some priors the derivative of every order is
#   known. The formula can contain special functions.
# - **By integral** (`"numeric"`). The derivative equals the expectation $E[\theta^a
#   e^{t\theta}]$. Integrating over the prior density gives its value for any prior.
#
# It takes the formula where the prior has one, and the integral elsewhere. Ordinary
# work needs no choice between them.
#
# ## Two priors
#
# The gamma prior with shape $\alpha$ and rate $\beta$ has an elementary formula for
# every real order $a \ge 0$ and every $t < \beta$:
#
# $$
# \frac{\mathrm{d}^a}{\mathrm{d}t^a} M(t)
#   = \frac{\Gamma(\alpha + a)}{\Gamma(\alpha)}\,
#     \frac{\beta^{\alpha}}{(\beta - t)^{\alpha + a}} .
# $$
#
# The beta-prime prior has a formula too, for $t < 0$, which contains a special
# function. It is given under “Accuracy” below. The lognormal prior has no formula. All
# three priors have mean 1.

# %%
import timeit

import matplotlib.pyplot as plt
import mpmath
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from jumufraktiv import MGFDerivative, MGFPrior, mgfDerivative

from_registry = MGFPrior.from_registry
priors = {
    "gamma": from_registry("gamma", {"alpha": 2.0, "beta": 2.0}),
    "beta prime": from_registry("beta prime", {"a": 2.0, "b": 3.0, "scale": 1.0}),
    "lognormal": from_registry("lognormal", {"mu": -0.125, "sigma": 0.5}),
}

# %% [markdown]
# ## Which priors have a formula
#
# Two properties of a prior hold its formula, or `None` where there is none.
# `integer_derivative_shortcut` serves whole orders and `fractional_derivative_shortcut`
# serves the others. A prior can have a formula for whole orders alone, so there are two
# properties. `MGFDerivative` has the same two, which show those of its prior.

# %%
available = pd.DataFrame(
    {
        name: {
            "whole orders": prior.integer_derivative_shortcut is not None,
            "fractional orders": prior.fractional_derivative_shortcut is not None,
        }
        for name, prior in priors.items()
    }
).T
display(available.replace({True: "formula", False: "None"}))

# %% [markdown]
# A formula is a function of the order and of $t$. It returns the logarithm of the
# derivative, because the derivative itself can be too large or too small for a
# floating-point number. The first derivative at $t = 0$ is the mean, so its logarithm
# is 0 for these priors. The second call has the fractional order 2.5.

# %%
formula = priors["gamma"].fractional_derivative_shortcut
print(f"log of the mean:                    {formula(1, 0.0):.6f}")
print(f"log of the derivative of order 2.5: {formula(2.5, -3.0):.6f}")

# %% [markdown]
# ## What the default does
#
# The data decide the order. Poisson counts give a whole order, the sum of the counts.
# Gamma data with a known shape of 1.5 give the order 1.5 for each observation, so three
# observations give 4.5.
#
# A derivative of whole order is the ordinary one. A derivative of fractional order is
# the Liouville–Caputo derivative whose lower limit is $-\infty$. It equals the ordinary
# derivative at whole orders. With this definition the derivative of $M(t)$ is
# $E[\theta^a e^{t\theta}]$ at every order $a$.
#
# `derivative_route` names the way in which the evidence was computed. `'analytic'` is
# the formula and `'expectation'` is the integral.


# %%
def whole(prior, **options):
    """Posterior from three Poisson counts."""
    return MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson", **options)


def fractional(prior, **options):
    """Posterior from three gamma observations with shape 1.5."""
    return MGFDerivative(
        prior, data=[0.8, 2.1, 1.4], likelihood="gamma", shape=1.5, **options
    )


routes = pd.DataFrame(
    {
        name: {
            f"order {whole(prior).a:g}": whole(prior).derivative_route,
            f"order {fractional(prior).a:g}": fractional(prior).derivative_route,
        }
        for name, prior in priors.items()
    }
).T
display(routes)

# %% [markdown]
# A formula can lack an accurate value at some point, for example where a term in it is
# too large for a floating-point number. The default then integrates at that point.
#
# ## Asking for one of the two
#
# `method="analytic"` requires the formula, and `method="numeric"` always integrates. A
# method that is asked for is never replaced by the other.

# %%
beta_prime = priors["beta prime"]
for method in ["analytic", "numeric"]:
    posterior = fractional(beta_prime, method=method)
    print(f"{method:9s} {posterior.derivative_route:12s} {posterior.evidence():.10f}")

# %% [markdown]
# The lognormal prior has no formula, so `"analytic"` raises an error.

# %%
try:
    fractional(priors["lognormal"], method="analytic")
except ValueError as error:
    refusal = str(error)
    print(refusal)

# %% [markdown]
# ## Accuracy
#
# The formula and the integral are independent calculations, so their agreement is a
# check of both. The figure compares each with a reference, which evaluates the formulas
# with 30 digits, using `mpmath`. The formula of the gamma prior is above.
#
# The formula of the beta-prime prior contains Tricomi's function $U$. With shapes $p$
# and $q$ and scale $s$, and for $t < 0$, it is
#
# $$
# \frac{\mathrm{d}^a}{\mathrm{d}t^a} M(t)
#   = s^a\, \frac{\Gamma(p + a)\,\Gamma(p + q)}{\Gamma(p)\,\Gamma(q)}\,
#     U(p + a,\; 1 + a - q,\; -s t) .
# $$
#
# The package calls the two shapes `a` and `b`. On this page $a$ and $b$ are the order
# and the rate. In the figure the point is $t = -3$, and the orders run from 0.5 to
# 200.5.


# %%
def reference(name, order, t):
    """Log of the derivative from the formulas, with 30 digits."""
    with mpmath.workdps(30):
        a, t = mpmath.mpf(float(order)), mpmath.mpf(float(t))
        if name == "gamma":
            value = mpmath.rf(2, a) * 2**2 / (2 - t) ** (2 + a)
        else:
            value = 12 * mpmath.gamma(2 + a) * mpmath.hyperu(2 + a, a - 2, -t)
        return float(mpmath.log(value))


orders = np.array([0.5, 1, 2, 3.5, 7, 12.5, 25, 50.5, 100, 200.5])
errors = {}
for name in ["gamma", "beta prime"]:
    exact = np.array([reference(name, order, -3.0) for order in orders])
    for method in ["analytic", "numeric"]:
        value, _ = mgfDerivative(orders, priors[name], t=-3.0, method=method)
        errors[name, method] = np.abs(np.expm1(value - exact))

# %% mystnb={"image": {"alt": "Relative error of the formula and of the integral"}}
fig, axes = plt.subplots(1, 2, figsize=(6.2, 4.0), sharey=True)
rounding = 1.1e-16  # the smallest relative error that float64 resolves
for ax, name in zip(axes, ["gamma", "beta prime"], strict=True):
    for method, label, marker, color, shift in [
        ("analytic", "formula", "o", "C0", 0.9),  # the shift keeps markers apart
        ("numeric", "integral", "D", "C1", 1.1),
    ]:
        shown = np.maximum(errors[name, method], rounding)
        ax.loglog(shift * orders, shown, marker, color=color, label=label)
    ax.axhline(1e-10, color="0.5", lw=1, ls="--")
    ax.axhline(rounding, color="0.5", lw=1, ls=":", zorder=0)
    ax.set(title=f"{name} prior", xlim=(0.3, 400), ylim=(1e-17, 1e-9))
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.minorticks_off()
axes[0].text(0.35, 1.5e-10, "tolerance of the integral", fontsize=11, color="0.35")
axes[0].text(0.35, 2e-17, "rounding error of float64", fontsize=11, color="0.35")
axes[0].set_ylabel("relative error of the derivative")
axes[1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.85))
fig.supxlabel("order of the derivative", fontsize=12)
plt.show()

# %% [markdown]
# Both ways are accurate to more than ten digits at every order in the figure. The
# dashed line is the relative tolerance $10^{-10}$ that the integration aims for, and
# the option `tol` changes it. Errors below the rounding error of a floating-point
# number are drawn on the dotted line.
#
# The errors can grow with the order because the result is a logarithm. The logarithm of
# a derivative of order 200 is near 600, and the last digit of a number of that size
# stands for a relative change of about $10^{-13}$ in the derivative.
#
# ## Time
#
# One call can evaluate many derivatives at once. The table gives the shortest of
# several times for a single derivative and for 1,000 of them, in milliseconds. The
# times were measured while the page was built, and they differ from machine to machine.
# The last column is the time of the integral divided by that of the formula.


# %%
def milliseconds(prior, size, method):
    """Shortest time of three to evaluate derivatives of order 6 at `size` points."""
    points = np.linspace(-5.0, -1.0, size)
    timer = timeit.Timer(lambda: mgfDerivative(6, prior, t=points, method=method))
    return 1000 * min(timer.repeat(3, number=3)) / 3


times = {}
for name in ["gamma", "beta prime"]:
    for size in [1, 1000]:
        by_formula = milliseconds(priors[name], size, "analytic")
        by_integral = milliseconds(priors[name], size, "numeric")
        times[name, size] = {
            "formula (ms)": by_formula,
            "integral (ms)": by_integral,
            "integral / formula": by_integral / by_formula,
        }
times = pd.DataFrame(times).T
times.index.names = ["prior", "derivatives"]
display(times.round(2))

# %% [markdown]
# ## In a model
#
# A search for the hyperparameters with the highest evidence computes the evidence many
# times. The ten pumps of the [pump tutorial](pump_failure.py) are an example. Pump $i$
# failed $y_i$ times in $h_i$ thousand hours, and has a failure rate $\theta_i$ of its
# own. Its count has a Poisson distribution with mean $h_i \theta_i$, so its evidence is
#
# $$
# p(y_i) = \frac{h_i^{y_i}}{y_i!}\,
#          \frac{\mathrm{d}^{y_i} M}{\mathrm{d}t^{y_i}}\bigg|_{t = -h_i} .
# $$
#
# Each pump has an order and a point of its own, both set by its data. The points are
# negative, and there the derivative is finite for every prior.
#
# Give the rates a beta-prime prior with shapes 2 and 3. With these shapes its mean
# equals its scale, and the mean is unknown. The function below returns the log evidence
# of all ten pumps as a function of the mean. One call to `mgfDerivative` takes the ten
# orders and the ten points.

# %%
hours = np.array([94.32, 15.72, 62.88, 125.76, 5.24, 31.44, 1.048, 1.048, 2.096, 10.48])
failures = np.array([5, 1, 5, 14, 3, 19, 1, 1, 4, 22])
log_constant = np.sum(failures * np.log(hours) - gammaln(failures + 1))


def log_evidence(mean, method="auto"):
    """Log evidence of the ten counts when the prior has the given mean."""
    prior = from_registry("beta prime", {"a": 2.0, "b": 3.0, "scale": mean})
    derivatives, _ = mgfDerivative(failures, prior, t=-hours, method=method)
    return log_constant + derivatives.sum()


best = {}
for method in ["analytic", "numeric"]:
    search = minimize_scalar(
        lambda log_mean, method: -log_evidence(np.exp(log_mean), method),
        args=(method,),
        bounds=np.log([0.01, 10.0]),
        method="bounded",
        options={"xatol": 1e-6},
    )
    best[method] = np.exp(search.x), -search.fun
    print(
        f"{method:9s} mean {best[method][0]:.4f}, log evidence {best[method][1]:.6f}, "
        f"{search.nfev} evaluations"
    )

# %% mystnb={"image": {"alt": "Log evidence of the pump data against the prior mean"}}
means = np.geomspace(0.05, 5.0, 80)
curve = np.array([log_evidence(mean) for mean in means])
top_mean, top = best["analytic"]

fig, ax = plt.subplots()
ax.semilogx(means, curve, color="C0")
ax.plot(top_mean, top, "o", color="C1", ms=8)
ax.annotate(
    f"highest evidence\nat mean {top_mean:.2f}",
    (top_mean, top),
    xytext=(0, -26),
    textcoords="offset points",
    ha="center",
    va="top",
    color="C1",
)
ax.set(xlabel="prior mean (failures per 1000 hours)", ylabel="log evidence")
ax.set_xticks(
    [0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"]
)
ax.minorticks_off()
plt.show()

# %% [markdown]
# The two searches find the same mean and the same evidence. The prior mean with the
# highest evidence lies between the lowest and the highest rate of a single pump.
#
# ## When to choose
#
# - Keep the default for ordinary work.
# - Use `"numeric"` to check a result that depends on a formula, and while testing a
#   formula of your own.
# - Use `"analytic"` when a calculation must not integrate without notice, as in a long
#   search.
#
# Each of these also applies to the posterior moments, the posterior MGF and the
# predictive probabilities. The posterior CDF, and with it the quantiles and the
# samples, covers part of the range of $\theta$. The formulas do not apply there, so
# `"analytic"` refuses and the default integrates. [Core concepts](../tutorial.rst)
# lists the other methods, which differentiate the MGF itself, and says how to attach a
# formula to a prior of your own. The page on [choosing a prior](choosing_prior.py)
# lists which priors have a formula.
#
# ## Run it yourself
#
# The source of this page is
# [derivative_routes.py](https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/derivative_routes.py),
# also available as a
# [notebook](https://jsiyangli.github.io/jumufraktiv/tutorials/derivative_routes.ipynb).
# In a checkout of the repository, `pip install -e ".[examples]"` installs what the
# script needs. It runs in a few seconds.
