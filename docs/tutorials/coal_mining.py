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
# # Coal-mining disasters: when did the rate change?
#
# Between March 1851 and March 1962, 191 explosions in British coal mines killed ten or
# more people each. They were more frequent in the nineteenth century than in the
# twentieth. In which year did the rate fall, and by how much?
#
# The year of the change is unknown, and each candidate year defines a model of its own.
# One call for each period gives the evidence of all 111 candidates, and results can be
# averaged over them. The same calculation applies to no change and to two.
#
# **New here:** a posterior over a list of models, results averaged over that list, and
# the comparison of models with different numbers of changes. The [pump
# tutorial](pump_failure.py) introduces the evidence, and explains how a Poisson model
# leads to a derivative of a moment-generating function.

# %% [markdown]
# ## The data
#
# The table lists the date of each disaster as a decimal year. The dates are those of
# Jarrett (1979). They are not part of this package. The script downloads a fixed
# version of the table from
# [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), which holds the copy in
# the R package boot.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.special import gammaln, logsumexp

from jumufraktiv import MGFDerivative, MGFPrior
from jumufraktiv.derivativeDispatch import mgfDerivative

dates = pd.read_csv(
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/boot/coal.csv"
)["date"]
years = np.arange(1851, 1963)
y = np.bincount(dates.astype(int) - 1851, minlength=years.size)
print(f"{y.sum()} disasters in {years.size} years")

# %% mystnb={"image": {"alt": "Disasters in each year"}}
fig, ax = plt.subplots(figsize=(6.2, 3.0))
ax.bar(years, y, width=1.0, color="C5", alpha=0.6)
ax.set(xlabel="year", ylabel="disasters", xlim=(1850, 1963))
plt.show()

# %% [markdown]
# ## One change
#
# The simplest model gives the disasters of every year a Poisson distribution with the
# same rate. A model with one change has the rate $\lambda_1$ up to and including year
# $\tau$, and the rate $\lambda_2$ afterwards. If $\tau$ were known, the data would
# divide into two sets of Poisson counts. Each set enters only through its total count
# $A$ and its number of years $B$. Give both rates the same prior, and write $M^{(A)}$
# for the derivative of order $A$ of its moment-generating function. The evidence is a
# product of two derivatives:
#
# $$
# p(y \mid \tau) = \frac{1}{\prod_t y_t!}\, M^{(A_1)}(-B_1)\, M^{(A_2)}(-B_2) .
# $$
#
# The totals depend on $\tau$, so the formula applies to every candidate in turn.
# `mgfDerivative` takes arrays of orders and points, and returns the logarithm and the
# sign of each derivative. One call for each period covers all the candidates.
#
# The first prior is a gamma distribution with shape 1 and rate 1. Its mean is one
# disaster a year and its standard deviation is also one.

# %%
total = np.r_[0, np.cumsum(y)]  # total[k] is the count of the first k years


def log_period(prior, start, stop):
    """Log evidence of the years from index start up to stop, without factorials."""
    count, length = total[stop] - total[start], np.subtract(stop, start)
    return mgfDerivative(count, prior, t=-length.astype(float))[0]


gamma = MGFPrior.from_registry("gamma", params={"alpha": 1.0, "beta": 1.0})
tau = np.arange(1, y.size)  # number of years before the change
log_factorials = gammaln(y + 1).sum()


def one_change(prior):
    """Log evidence of each candidate year for the change."""
    periods = log_period(prior, 0, tau) + log_period(prior, tau, y.size)
    return periods - log_factorials


log_evidence = one_change(gamma)
print(f"log evidence of a change after 1870: {log_evidence[years[:-1] == 1870][0]:.2f}")
print(f"log evidence of a change after 1891: {log_evidence[years[:-1] == 1891][0]:.2f}")

# %% [markdown]
# A gamma prior is conjugate to the Poisson distribution, so these numbers have a
# textbook formula to compare with. For a gamma prior with shape and rate 1, each
# derivative is $A!\,/\,(1 + B)^{1 + A}$.

# %%
count = np.stack([total[tau], total[-1] - total[tau]])
length = np.stack([tau, y.size - tau])
textbook = (gammaln(1 + count) - (1 + count) * np.log1p(length)).sum(axis=0)
largest = np.abs(textbook - log_factorials - log_evidence).max()
print(f"largest difference from the textbook formula: {largest:.0e}")

# %% [markdown]
# ## The year of the change
#
# Give each of the 111 candidates the same prior probability. The posterior probability
# of a candidate is then its evidence divided by the sum of all of them. The evidences
# are near $e^{-175}$, so the division takes place between logarithms.
#
# A second prior shows how much the choice matters. The inverse Gaussian distribution
# with mean 1 and shape 1 also has standard deviation 1. It is not conjugate, and the
# same function handles it.


# %% mystnb={"image": {"alt": "Posterior probability of the year of the change"}}
def normalize(log_weight):
    """Probabilities proportional to the exponentials of log_weight."""
    return np.exp(log_weight - logsumexp(log_weight))


inverse_gaussian = MGFPrior.from_registry(
    "inverse gaussian", params={"mu": 1.0, "lam": 1.0}
)
probability = normalize(log_evidence)
probability_ig = normalize(one_change(inverse_gaussian))

fig, ax = plt.subplots()
ax.bar(years[:-1], probability, color="C0", alpha=0.6, label="gamma prior")
ax.plot(
    years[:-1], probability_ig, "o", color="C1", ms=5, label="inverse Gaussian prior"
)
ax.set(
    xlabel="last year before the change",
    ylabel="probability",
    xlim=(1881.5, 1899.5),
    xticks=range(1882, 1900, 2),
)
ax.legend()
plt.show()

cumulative = np.cumsum(probability)
low, middle, high = years[np.searchsorted(cumulative, [0.025, 0.5, 0.975])]
print(f"most probable: {years[probability.argmax()]} ({probability.max():.2f})")
print(f"median {middle}, 95% interval {low} to {high}")

# %% [markdown]
# The 95% interval for the last year before the change is 1886 to 1896, and the single
# most probable year is 1891. No year has a probability above one quarter. The two
# priors give almost the same answer, because each period holds many disasters.
#
# ## The rates
#
# A report of the two rates should include the uncertainty about the year. Draw $\tau$
# from its posterior, and then draw the two rates from their posteriors given that
# $\tau$. Each pair is a draw from the joint posterior. `MGFDerivative` holds the
# posterior of one rate, and `post_sample` turns uniform random numbers into draws.

# %%
rng = np.random.default_rng(1851)
draws = rng.multinomial(4000, probability)
pairs = []
for k, n in zip(tau, draws, strict=True):
    if n > 0:
        before = MGFDerivative(gamma, data=y[:k]).post_sample(u=rng.uniform(size=n))
        after = MGFDerivative(gamma, data=y[k:]).post_sample(u=rng.uniform(size=n))
        pairs.append(np.stack([before, after]))
rate_before, rate_after = np.concatenate(pairs, axis=1)

quantities = {
    "rate before (per year)": rate_before,
    "rate after (per year)": rate_after,
    "after / before": rate_after / rate_before,
}
rates = pd.DataFrame(
    {name: np.quantile(x, [0.5, 0.025, 0.975]) for name, x in quantities.items()},
    index=["median", "low", "high"],
).T
display(rates.round(2))

# %% [markdown]
# Disasters became less frequent by a factor of about three.
#
# The expected rate in one particular year follows without random numbers. Given $\tau$,
# the posterior mean of a rate is a ratio of two derivatives,
#
# $$
# E[\lambda \mid y, \tau] = \frac{M^{(A+1)}(-B)}{M^{(A)}(-B)},
# $$
#
# and year $t$ has the first rate with the probability that the change came later.


# %% mystnb={"image": {"alt": "Expected rate in each year with the data"}}
def derivative_ratio(k, extra):
    """M^(A + k)(-B - extra) / M^(A)(-B), averaged over tau, for every year."""
    above, _ = mgfDerivative(count + k, gamma, t=-(length + float(extra)))
    below, _ = mgfDerivative(count, gamma, t=-length.astype(float))
    before, after = np.exp(above - below)
    in_first = np.arange(y.size)[:, None] < tau
    return np.where(in_first, before, after) @ probability


expected = derivative_ratio(1, 0)
fig, ax = plt.subplots()
ax.bar(years, y, width=1.0, color="C5", alpha=0.4)
ax.plot(years, expected, color="C0", lw=2.5)
ax.set(xlabel="year", ylabel="disasters per year", xlim=(1850, 1963))
plt.show()

# %% [markdown]
# The model changes abruptly in one year. Its average over the possible years falls over
# about a decade.
#
# ## Counts of a year like 1870 and a year like 1930
#
# The **posterior predictive** distribution gives the probability of each count in a
# further year with the same rate. It includes the scatter of a Poisson count and the
# uncertainty of $\lambda$ and $\tau$. Given $\tau$, the probability of a count $k$ is
# again a ratio of two derivatives:
#
# $$
# p(k \mid y, \tau) = \frac{1}{k!}\,\frac{M^{(A+k)}(-B-1)}{M^{(A)}(-B)} .
# $$
#
# Both years are far from the change, so the counts of the years around them can be
# compared with it. The comparison uses 1851 to 1885 and 1897 to 1962, on either side of
# the 95% interval for the change.


# %% mystnb={"image": {"alt": "Predicted and observed numbers of years by count"}}
counts = np.arange(9)
predictive = np.array(  # shape (9, 112)
    [derivative_ratio(k, 1) / np.exp(gammaln(k + 1)) for k in counts]
)

fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.2, 3.4))
for ax, year, period in [
    (axes[0], 1870, years < 1886),
    (axes[1], 1930, years > 1896),
]:
    observed = np.bincount(y[period], minlength=counts.size) / period.sum()
    ax.bar(counts, observed, color="C5", alpha=0.4, label="observed")
    ax.plot(counts, predictive[:, years == year], "o", color="C0", label="predicted")
    ax.set(title=f"{years[period][0]}–{years[period][-1]}", xticks=counts[::2])
axes[0].set_ylabel("fraction of years")
axes[1].legend()
fig.supxlabel("disasters in a year", fontsize=12)
plt.show()

for year in (1870, 1930):
    print(
        f"P(no disaster in a year like {year}) = {predictive[0, years == year][0]:.2f}"
    )

# %% [markdown]
# A year without a disaster was rare in the first period, and it is the most probable
# outcome in the second. The differences between predicted and observed fractions are of
# the size expected for 35 and 66 years.
#
# ## None, one or two changes?
#
# The model without a change has one rate for all 112 years. The average of its evidence
# over the possible years of the change is the evidence of the model with one change.
# The difference between two logarithms of evidence is the logarithm of a **Bayes
# factor**, which can be compared here because every prior is a proper distribution.
#
# With two changes the data divide into three periods, and there are 6,105 pairs of
# years. They take one call for each period. All pairs have the same prior probability.


# %%
def two_changes(prior):
    """Log evidence of each pair of candidates, and the later one of the pair."""
    i, j = np.triu_indices(tau.size, 1)
    first, second = tau[i], tau[j]
    periods = (
        log_period(prior, 0, first)
        + log_period(prior, first, second)
        + log_period(prior, second, y.size)
    )
    return periods - log_factorials, second


def average(log_evidence):
    """Logarithm of the mean evidence of a list of models."""
    return logsumexp(log_evidence) - np.log(log_evidence.size)


def gamma_prior(mean, sd):
    shape = (mean / sd) ** 2
    return MGFPrior.from_registry("gamma", {"alpha": shape, "beta": shape / mean})


priors = {
    "gamma, mean 1, sd 1": gamma,
    "inverse Gaussian, mean 1, sd 1": inverse_gaussian,
    "gamma, mean 1, sd 0.5": gamma_prior(1.0, 0.5),
    "gamma, mean 10, sd 10": gamma_prior(10.0, 10.0),
}
rows = {}
for name, prior in priors.items():
    none = log_period(prior, 0, y.size) - log_factorials
    one = one_change(prior)
    two, _ = two_changes(prior)
    rows[name] = (years[one.argmax()], average(one) - none, average(two) - average(one))
comparison = pd.DataFrame.from_dict(
    rows,
    orient="index",
    columns=["probable year", "log BF, one vs none", "log BF, two vs one"],
)
display(comparison.round(1))

# %% [markdown]
# Under each of the four priors, one change is better than none by a factor of more than
# $e^{27}$, and the most probable year is 1891.
#
# The first three priors favor a second change by a factor of three to five, which is
# weak evidence. The last prior expects ten disasters a year, and it slightly favors a
# single change. A further period needs a further rate, and the evidence is lower when
# the prior spreads the rate over values that do not occur.
#
# The posterior of the later year follows from the same evidences.

# %%
two, second = two_changes(gamma)
second_year = np.bincount(second - 1, normalize(two), minlength=years.size)
best = second_year.argmax()
second_low, second_high = years[np.searchsorted(np.cumsum(second_year), [0.025, 0.975])]
print("last year before the second change:")
print(f"most probable {years[best]} ({second_year[best]:.2f})")
print(f"95% interval {second_low} to {second_high}")

# %% [markdown]
# After 1947 there were four disasters in fifteen years, and the rate of the second
# period would give about fourteen. The 95% interval covers 62 years, against ten for
# the first change.
#
# ## Limits of the model
#
# - The first and last years were observed in part, from 15 March 1851 and until 22
#   March 1962. Counting them as fractions of a year moves 1.5% of the posterior
#   probability of the change to other years, and 1891 remains the most probable.
# - An abrupt change is an assumption. The number of people at work underground and the
#   amount of coal are not in the data, and a gradual change in either would also change
#   the rate.
# - Raftery and Akman (1986) study a single change in the exact dates. Carlin, Gelfand
#   and Smith (1992) treat changepoints with Gibbs sampling. Fearnhead (2006) also
#   infers the number of changes in these data, and finds that it depends strongly on
#   the prior of the rates.
#
# ## Conclusions
#
# The rate of disasters fell from about three a year to about one a year. The last year
# at the higher rate was between 1886 and 1896 with a probability of 0.98. The data give
# weak evidence for a second fall, most probably after 1947.
#
# The calculation applies to any list of models that differ in how the data divide into
# groups. A model with other groups needs other totals in `log_period`.
#
# In the examples so far, each count depends on one rate. The [X-ray
# tutorial](xray_sources.py) has counts that are sums of several.
#
# ## Run it yourself
#
# The source of this page is
# [coal_mining.py](https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/coal_mining.py),
# also available as a
# [notebook](https://jsiyangli.github.io/jumufraktiv/tutorials/coal_mining.ipynb). In a
# checkout of the repository, `pip install -e ".[examples]"` installs what the script
# needs. It downloads the data. Its random numbers come from a generator with a fixed
# seed, and it runs in a few seconds.
#
# ## References
#
# - Carlin, B. P., Gelfand, A. E. and Smith, A. F. M. (1992). Hierarchical Bayesian
#   analysis of changepoint problems. *Applied Statistics* 41(2), 389–405.
#   [doi:10.2307/2347570](https://doi.org/10.2307/2347570)
# - Fearnhead, P. (2006). Exact and efficient Bayesian inference for multiple
#   changepoint problems. *Statistics and Computing* 16, 203–213.
#   [doi:10.1007/s11222-006-8450-8](https://doi.org/10.1007/s11222-006-8450-8)
# - Jarrett, R. G. (1979). A note on the intervals between coal-mining disasters.
#   *Biometrika* 66(1), 191–193.
# - Raftery, A. E. and Akman, V. E. (1986). Bayesian analysis of a Poisson process with
#   a change-point. *Biometrika* 73(1), 85–89.
