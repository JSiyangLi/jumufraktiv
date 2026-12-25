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
# # X-ray sources: a population with background and overlapping sources
#
# NGC 2516 is a young, nearby cluster of stars. The Chandra X-ray Observatory observed
# it for about 14 hours in February 2000, and 86 X-ray sources were detected in the
# image. How are their brightnesses distributed, and how bright is each source?
#
# The photons in a small circle around a source come from the source and from the
# diffuse background, and the origin of a single photon is not recorded. Two of the
# circles overlap, so some photons may belong to either of two sources. The brightnesses
# themselves follow a power law, which has no conjugate relation to a Poisson count.
#
# **New here:** a known background as an offset (a constant added to the expected
# count), sources that share photons, a broken power-law prior, and a population fitted
# by nested sampling with [dynesty](https://dynesty.readthedocs.io). The [ship
# tutorial](ship_damage.py) introduces the vectorized evidence that the sampler needs.

# %% [markdown]
# ## The data
#
# The image is divided into 87 segments. A segment is a source's circle, or a part of
# one where two circles overlap. For each segment there is a photon count, an area in
# pixels, and an exposure. The **response matrix** gives the fraction of the photons of
# each source that fall in each segment. Every column adds up to 0.9, because the
# circles were drawn to hold 90% of a source's photons.

# %%
from importlib.resources import files

import dynesty
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import gammaln

from jumufraktiv import MGFLinearModel, MGFPrior
from jumufraktiv.MGFdictionary.brokenPowerLawMGF import (
    broken_power_law_log_mgf_derivative,
)

folder = files("jumufraktiv") / "data" / "ngc2516"

# The rest of the field is the last row of the counts and the first row of the others.
counts = np.loadtxt(folder / "xYroi.txt")[:-1, 1].astype(int)
area = np.loadtxt(folder / "xAroi.txt")[1:, 1]
exposure = np.loadtxt(folder / "xEroi.txt")[1:, 1]
response = np.loadtxt(folder / "xRmat.txt")[1:]

# A region without sources measures the background: 633,307 photons.
background_photons, background_area = 633_307, 60_568_671.65
background = area * background_photons / background_area

print(f"{counts.size} segments, {response.shape[1]} sources, {counts.sum()} photons")
print(f"expected from the background: {background.sum():.0f} photons")

# %% [markdown]
# The background is treated as known and uniform over the image. The 633,307 photons fix
# its rate in their own region to about 0.1%. The data files also list the counts in the
# rest of the field, where the rate per pixel is 2.4 times higher. The files do not say
# whether those counts were selected in the same way, so the uniformity of the
# background is an assumption here.
#
# The files do not state the unit of the exposure. The values are read here as an
# exposure map in cm² s, which already contains the observing time. The median value
# divided by 50,000 s is 227 cm², close to the effective area (the collecting area times
# the fraction of photons detected) of the telescope and its detector at 1 keV.
# Brightness is then a photon flux, in photons per cm² per second.
#
# ## The model for one segment
#
# Source $i$ has flux $\theta_i$. Segment $s$ collects a known multiple of it, plus the
# background $d_s$:
#
# $$
# Y_s \mid \theta \sim \text{Poisson}\Big(d_s + \sum_i R_{si}\,\theta_i\Big),
# \qquad R_{si} = (\text{response})_{si} \times (\text{exposure})_s .
# $$
#
# `MGFLinearModel` accepts this directly, with $R$ as the design and $d$ as the offset.
# The fluxes need a prior.
#
# ## A broken power law
#
# Bright sources are rarer than faint ones. A **power law** says that the number of
# sources brighter than $\theta$ falls in proportion to $\theta^{-\gamma}$. A broken
# power law has slope $\gamma_1$ from a minimum flux $\theta_1$ up to a break
# $\theta_2$, and slope $\gamma_2$ above it. These slopes describe numbers of brighter
# sources. The density of $\theta$ falls with one power more, as
# $\theta^{-(\gamma + 1)}$. The registry calls the two fluxes `g1` and
# `g2`.

# %%
design = response * exposure[:, None]


def population(slope1, slope2, minimum, break_):
    """Broken power-law distribution of the fluxes."""
    return MGFPrior.from_registry(
        "broken power law",
        params={"gamma1": slope1, "gamma2": slope2, "g1": minimum, "g2": break_},
    )


trial = population(0.8, 1.8, 1e-6, 5e-6)
everything = MGFLinearModel(trial, counts, design, offset=background)
print(f"log evidence of all 87 counts: {everything.evidence():.3f}")

# %% [markdown]
# One call has integrated out 86 fluxes, with the background and the overlapping pair
# included. It takes one or two seconds, which is fine for one set of population
# parameters and too slow for the thousands that a sampler asks for.
#
# ## A fast evidence for the sampler
#
# For an isolated source, any number $k$ of its $y$ photons may come from the source
# and the other $y - k$ from the background. The evidence adds up the possibilities:
#
# $$
# p(y) = \sum_{k=0}^{y} \text{Poisson}(y - k;\, d)\;
#   \frac{R^k}{k!}\, \frac{\mathrm{d}^{k} M}{\mathrm{d}t^{k}}(-R) .
# $$
#
# Here $M$ is the moment-generating function of the broken power law. Only the
# derivative depends on the population parameters. The rest can be computed once. The
# sum runs over every $k$ for every one of the 84 isolated sources, and the package
# evaluates all those derivatives in one call. Terms in which the background count is
# essentially impossible are left out.

# %%
blended = np.flatnonzero((response > 0).sum(axis=1) == 2)[0]
pair = np.flatnonzero(response[blended])
pair_segments = np.flatnonzero(response[:, pair].any(axis=1))
isolated = np.setdiff1d(np.arange(counts.size), pair_segments)

y, d = counts[isolated], background[isolated]
r = design[isolated].sum(axis=1)  # each of these rows has one entry

source = np.repeat(np.arange(y.size), y + 1)
k = np.concatenate([np.arange(n + 1) for n in y])
log_background = stats.poisson.logpmf(y[source] - k, d[source])
keep = log_background > -40.0
source, k, log_background = source[keep], k[keep], log_background[keep]
known_part = log_background + k * np.log(r[source]) - gammaln(k + 1)
first = np.searchsorted(source, np.arange(y.size))


def log_moment(order, *parameters):
    """log of E[flux**order p(count | flux)] for each isolated source."""
    terms = known_part + broken_power_law_log_mgf_derivative(
        k + order, -r[source], *parameters
    )
    largest = np.maximum.reduceat(terms, first)
    return largest + np.log(np.add.reduceat(np.exp(terms - largest[source]), first))


def log_evidence(*parameters):
    """Log evidence of the isolated sources."""
    return float(log_moment(0, *parameters).sum())


alone = np.setdiff1d(np.arange(response.shape[1]), pair)
check = MGFLinearModel(trial, y, design[np.ix_(isolated, alone)], offset=d).evidence()
print(f"{isolated.size} isolated sources, {k.size} terms")
print(f"fast sum        {log_evidence(0.8, 1.8, 1e-6, 5e-6):.6f}")
print(f"MGFLinearModel  {check:.6f}")

# %% [markdown]
# ## Fitting the population
#
# The population has four parameters. The slopes get gamma priors with shape 2 and
# rate 1, which put most of their mass between 0.2 and 5. The logarithm of the minimum
# flux is uniform between $10^{-8}$ and $10^{-5}$, and that of the break is uniform
# between the minimum and $10^{-4}$. Nested sampling (Skilling, 2006; Speagle, 2020)
# returns posterior samples and the evidence of the population model. A single power
# law is fitted as well for comparison.


# %%
def broken_prior(u):
    """Map the unit cube to (slope 1, slope 2, log10 minimum, log10 break)."""
    slopes = stats.gamma.ppf(u[:2], 2.0)
    minimum = -8.0 + 3.0 * u[2]
    return np.array([*slopes, minimum, minimum + (-4.0 - minimum) * u[3]])


def single_prior(u):
    """Map the unit square to (slope, log10 minimum)."""
    return np.array([stats.gamma.ppf(u[0], 2.0), -8.0 + 3.0 * u[1]])


def broken_likelihood(p):
    return log_evidence(p[0], p[1], 10 ** p[2], 10 ** p[3])


def single_likelihood(p):  # with equal slopes the break has no effect
    return log_evidence(p[0], p[0], 10 ** p[1], 2 * 10 ** p[1])


def run(likelihood, prior, ndim, nlive, seed):
    sampler = dynesty.NestedSampler(
        likelihood, prior, ndim, nlive=nlive, bootstrap=0, sample="unif",
        rstate=np.random.default_rng(seed),
    )  # fmt: skip
    sampler.run_nested(dlogz=0.1, print_progress=False)
    return sampler.results


broken = run(broken_likelihood, broken_prior, 4, nlive=200, seed=2516)
single = run(single_likelihood, single_prior, 2, nlive=500, seed=2517)

for name, result in [("broken power law", broken), ("single power law", single)]:
    print(f"{name}: log evidence {result.logz[-1]:.2f} ± {result.logzerr[-1]:.2f}")

samples = broken.samples_equal(rstate=np.random.default_rng(1))
for name, column in zip(
    ["slope below the break", "slope above the break", "log10 minimum", "log10 break"],
    samples.T,
    strict=True,
):
    low, middle, high = np.quantile(column, [0.025, 0.5, 0.975])
    print(f"{name:22s} {middle:6.2f}   95% interval {low:.2f} to {high:.2f}")

# %% [markdown]
# The evidences differ by less than one unit in the logarithm, so the data hardly prefer
# either form. The interval of the break spans more than a factor of ten, so the data
# do not locate it well. The slope below the break describes most of the sources and is
# better determined than the slope above it.

# %% mystnb={"image": {"alt": "Number of brighter sources against flux"}}
flux = np.logspace(-6.1, -3.9, 200)


def fraction_brighter(flux, slope1, slope2, minimum, break_):
    """Fraction of the population brighter than each flux."""
    below = np.minimum((flux / minimum) ** -slope1, 1.0)
    above = (break_ / minimum) ** -slope1 * (flux / break_) ** -slope2
    return np.where(flux < break_, below, above)


curves = np.array(
    [fraction_brighter(flux, a, b, 10**m, 10**t) for a, b, m, t in samples[:1000]]
)
low, middle, high = y.size * np.quantile(curves, [0.025, 0.5, 0.975], axis=0)
naive = (y - d) / r

fig, ax = plt.subplots()
ax.fill_between(flux, low, high, color="C0", alpha=0.2, lw=0)
ax.plot(flux, middle, color="C0", label="fitted population")
ax.step(np.sort(naive)[::-1], np.arange(1, y.size + 1), color="C1", lw=1.5,
        where="post", label="counts minus background")  # fmt: skip
ax.set(xscale="log", yscale="log", xlim=(flux[0], flux[-1]), ylim=(0.7, 120))
ax.set(xlabel="flux (photons cm$^{-2}$ s$^{-1}$)", ylabel="number of brighter sources")
ax.legend()
plt.show()

# %% [markdown]
# The band is the 95% interval of the fitted population. The stepped line counts sources
# by a simple estimate of the flux, the photon count minus the expected background,
# divided by the 90% of the exposure that the circle collects. The two agree for bright
# sources and separate at the faint end, where noise spreads the simple estimates.
#
# The curve describes the sources that were **detected**. Fainter stars exist and were
# missed, so the minimum flux reflects the sensitivity of the search as well as the
# stars. An analysis of the whole cluster would need the probability of detecting a
# source of each flux.
#
# ## The flux of each source
#
# The fitted population narrows the posterior of each flux. The posterior mean of a flux
# is a ratio of two sums like the one above, with the order of the derivative raised by
# one in the numerator. It is averaged here over 200 draws of the population.

# %% mystnb={"image": {"alt": "Posterior mean flux against simple estimate"}}
draws = [(a, b, 10**m, 10**t) for a, b, m, t in samples[:200]]
base = [log_moment(0, *p) for p in draws]
mean, square = (
    np.mean(
        [np.exp(log_moment(q, *p) - z) for p, z in zip(draws, base, strict=True)], 0
    )
    for q in (1, 2)
)
sd = np.sqrt(square - mean**2)

fig, ax = plt.subplots()
line = np.array([5e-7, 1e-4])
ax.plot(line, line, color="k", lw=1, ls="--")
shown = naive > line[0]
ax.errorbar(naive[shown], mean[shown], yerr=sd[shown], fmt="o", ms=4, color="C0",
            ecolor="C0", elinewidth=1, alpha=0.8)  # fmt: skip
ax.set(xscale="log", yscale="log", xlim=line, ylim=line)
ax.set(xlabel="counts minus background, as a flux", ylabel="posterior mean flux")
plt.show()

worst = np.argmin(naive)
print(f"hidden from the plot: {np.sum(~shown)} source")
print(f"its count is {y[worst]}, with {d[worst]:.1f} expected from the background")
print(f"simple estimate {naive[worst]:.1e}, posterior mean {mean[worst]:.1e}")

# %% [markdown]
# Bright sources stay on the dashed line. The faintest simple estimates move up, and one
# of them was negative because its circle holds fewer photons than the background alone
# would give. The model never subtracts, so its fluxes are positive. Between about $2
# \times 10^{-6}$ and $10^{-5}$ the estimates move down, by at most about 10%, which is
# less than half of their uncertainty. Faint sources are the most numerous, and a source
# that looks moderately bright is more often a faint one with an upward fluctuation than
# the reverse (Eddington, 1913).
#
# ## The two blended sources
#
# The overlapping circles make three segments, one for each source alone and one that
# both share. `MGFLinearModel` takes the three counts together. The segment that both
# sources feed couples their posteriors, so their joint moments are the natural
# summary. The population parameters are set to their posterior medians.

# %%
median = np.median(samples, axis=0)
typical = population(median[0], median[1], 10 ** median[2], 10 ** median[3])
blend = MGFLinearModel(
    typical,
    counts[pair_segments],
    design[np.ix_(pair_segments, pair)],
    offset=background[pair_segments],
)
first_mean, second_mean = (
    blend.post_raw_moment(q, log=False) for q in ([1, 0], [0, 1])
)
first_sd = np.sqrt(blend.post_raw_moment([2, 0], log=False) - first_mean**2)
second_sd = np.sqrt(blend.post_raw_moment([0, 2], log=False) - second_mean**2)
covariance = blend.post_raw_moment([1, 1], log=False) - first_mean * second_mean

print("photons in the three segments:", counts[pair_segments])
print("expected from the background: ", background[pair_segments].round(1))
print(f"first source   {first_mean:.2e} ± {first_sd:.1e}")
print(f"second source  {second_mean:.2e} ± {second_sd:.1e}")
print(f"correlation    {covariance / (first_sd * second_sd):.2f}")

# %% [markdown]
# The correlation is negative because the shared photons can be assigned to one source
# only at the expense of the other. The two unshared segments constrain each source
# separately, and the fluxes are known to 12% and 16%.
#
# ## Limits of the analysis
#
# - The population was fitted to the 84 isolated sources, and the blended pair was left
#   out of the fit.
# - The background may vary over the image. The model uses one rate for every circle.
# - The unit of the exposure is an interpretation. A different constant
#   would rescale every flux and change nothing else, provided that the priors on the
#   minimum and the break were rescaled with it.
# - A longer version of this analysis, with an uncertain background and the pair
#   included in the fit, is in
#   [examples/ngc2516_xray_bpl.py](https://github.com/JSiyangLi/jumufraktiv/blob/main/examples/ngc2516_xray_bpl.py).
#   That script reads the exposure as an area and multiplies it by the observing time,
#   so its fluxes are 50,000 times smaller than the ones on this page.
#
# ## Run it yourself
#
# The source of this page is
# [xray_sources.py](https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/xray_sources.py),
# also available as a
# [notebook](https://jsiyangli.github.io/jumufraktiv/tutorials/xray_sources.ipynb). In a
# checkout of the repository, `pip install -e ".[examples]"` installs what the script
# needs. Its random numbers come from generators with fixed seeds. It runs in about two
# minutes, most of which is the nested sampling.
#
# ## References
#
# - Eddington, A. S. (1913). On a formula for correcting statistics for the effects of
#   a known probable error of observation. *MNRAS* 73(5), 359–360.
#   [doi:10.1093/mnras/73.5.359](https://doi.org/10.1093/mnras/73.5.359)
# - Skilling, J. (2006). Nested sampling for general Bayesian computation. *Bayesian
#   Analysis* 1(4), 833–859. [doi:10.1214/06-BA127](https://doi.org/10.1214/06-BA127)
# - Speagle, J. S. (2020). dynesty: a dynamic nested sampling package for estimating
#   Bayesian posteriors and evidences. *MNRAS* 493(3), 3132–3158.
#   [doi:10.1093/mnras/staa278](https://doi.org/10.1093/mnras/staa278)
#
# This research has made use of data obtained from the Chandra Data Archive provided by
# the Chandra X-ray Center (CXC). The observation is ObsID 27,
# [doi:10.25574/00027](https://doi.org/10.25574/00027).
