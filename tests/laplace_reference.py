"""Clusters for the Laplace approximation, and their integrals by other means.

`tests/test_laplace_approximation.py` compares the approximation with these integrals,
and `tests/benchmarks/laplace_errors.py` prints the table of errors in
`docs/approximate_clusters.rst` from them. The densities are SciPy's or written out
here, and nothing in this file calls the package.
"""

import itertools
import math

import numpy as np
from scipy import stats
from scipy.special import gammaln


def broken_power_law(gamma1, gamma2, g1, g2):
    lower = stats.pareto(gamma1, scale=g1)
    upper = stats.pareto(gamma2, scale=g2)
    beyond = lower.logsf(g2)

    def logpdf(x):
        return np.where(x < g2, lower.logpdf(x), beyond + upper.logpdf(x))

    def ppf(p):
        rest = np.exp(beyond)
        return np.where(1 - p > rest, lower.ppf(p), upper.isf((1 - p) / rest))

    return logpdf, ppf


def _scipy(frozen):
    return frozen.logpdf, frozen.ppf


#: Name and hyperparameters of each prior, its log density and quantile function, and
#: the points that split its support.
PRIORS = {
    "gamma": (
        {"alpha": 2.0, "beta": 1.0},
        *_scipy(stats.gamma(2.0)),
        (0.0, math.inf),
    ),
    "inverse gaussian": (
        {"mu": 1.5, "lam": 2.0},
        *_scipy(stats.invgauss(0.75, scale=2.0)),
        (0.0, math.inf),
    ),
    "lognormal": (
        {"mu": 0.2, "sigma": 1.0},
        *_scipy(stats.lognorm(1.0, scale=math.exp(0.2))),
        (0.0, math.inf),
    ),
    "truncated normal": (
        {"mu": 1.0, "sigma": 1.0, "lower": 0.5},
        *_scipy(stats.truncnorm(-0.5, math.inf, loc=1.0)),
        (0.5, math.inf),
    ),
    "uniform": (
        {"a": 0.3, "b": 4.0},
        *_scipy(stats.uniform(0.3, 3.7)),
        (0.3, 4.0),
    ),
    "pareto": (
        {"alpha": 1.5, "xi": 0.5},
        *_scipy(stats.pareto(1.5, scale=0.5)),
        (0.5, math.inf),
    ),
    "broken power law": (
        {"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5},
        *broken_power_law(0.7, 2.2, 0.4, 1.5),
        (0.4, 1.5, math.inf),
    ),
}


def overlapping_sources(name, k, exposure, seed):
    """Poisson counts of `k` sources on a line, each seen in its neighbours too.

    Every segment records 0.7 of its own source, 0.15 of each neighbour and a known
    background of 0.1, times `exposure`. The rates are drawn from the prior `name`.

    Returns
    -------
    counts, design, offset : numpy.ndarray
    """
    rng = np.random.default_rng([seed, k])
    rate = PRIORS[name][2](rng.uniform(size=k))
    near = np.eye(k, k=1) + np.eye(k, k=-1)
    design = exposure * (0.7 * np.eye(k) + 0.15 * near)
    offset = np.full(k, 0.1 * exposure)
    return rng.poisson(offset + design @ rate), design, offset


def sources_in_a_field(ppf, seed, k=12):
    """Poisson counts of `k` sources at random places in a square.

    Each source has a region of its own, which records 0.75 of its counts and
    ``0.75 exp(-d**2 / 0.98)`` of those of a source at the distance d, if that is above
    0.01. The sources are 2.2 apart if they are evenly spread. The median source has 20,
    60 or 200 counts in all, and each region has a background of 2 per cent of that. The
    rates have the quantile function `ppf`.

    Returns
    -------
    counts, design, offset : numpy.ndarray
    """
    rng = np.random.default_rng([seed, k])
    place = rng.uniform(0.0, 2.2 * math.sqrt(k), (k, 2))
    square = ((place[:, None] - place) ** 2).sum(axis=-1)
    share = 0.75 * np.exp(-square / 0.98)
    share[share < 0.01] = 0.0
    median = float(rng.choice([20.0, 60.0, 200.0]))
    design, offset = median / ppf(0.5) * share, np.full(k, 0.02 * median)
    rate = ppf(rng.uniform(size=k))
    return rng.poisson(offset + design @ rate), design, offset


def log_poisson(z, counts, design, offset):
    """The Poisson log-likelihood at ``theta = exp(z)``, `z` of shape (n, k).

    The formula holds for a count that is not whole too, as in the gamma likelihood
    with ``c = 1 / Gamma(count + 1)``.
    """
    mean = offset + np.exp(z) @ np.transpose(design)
    return np.log(mean) @ counts - mean.sum(axis=1) - gammaln(counts + 1.0).sum()


def by_quadrature(names, counts, design, offset):
    """The log evidence of two parameters, on a grid in ``log(theta)``.

    Gauss-Legendre panels with the pieces of each support as limits, so a jump lies
    between two panels. The integrand is negligible outside ``exp(-30)`` to ``exp(9)``
    for the clusters in the tests.
    """
    x, w = np.polynomial.legendre.leggauss(12)
    axes = []
    for name in names:
        _, logpdf, _, points = PRIORS[name]
        with np.errstate(divide="ignore"):
            ends = np.clip(np.log(points), -30.0, 9.0)
        edges = np.unique(
            np.concatenate(
                [
                    np.linspace(a, b, max(2, math.ceil((b - a) / 0.39) + 1))
                    for a, b in itertools.pairwise(ends)
                ]
            )
        )
        half = 0.5 * np.diff(edges)
        z = (edges[:-1, None] + half[:, None] * (x + 1.0)).ravel()
        axes.append((z, np.log((half[:, None] * w).ravel()) + logpdf(np.exp(z)) + z))
    (z0, w0), (z1, w1) = axes
    z = np.stack(np.meshgrid(z0, z1, indexing="ij"), axis=-1).reshape(-1, 2)
    log_terms = np.add.outer(w0, w1).ravel() + log_poisson(z, counts, design, offset)
    return float(np.logaddexp.reduce(log_terms))


def shared_total(alpha, own, total, rate, shared_rate):
    """The log evidence of parameters that share one Poisson count, in closed form.

    Parameter i has a Gamma(alpha, alpha) prior and a count ``own[i]`` with the mean
    ``rate * theta[i]``. The mean of the count `total` is `shared_rate` times the sum
    of the parameters. Given their own counts the parameters are independent gamma
    variables with one rate, so their sum is a gamma variable too, and the last count
    is negative binomial.
    """
    own = np.asarray(own, dtype=float)
    shapes, rates = alpha + own, alpha + rate
    log_evidence = alpha * math.log(alpha) - math.lgamma(alpha) + gammaln(shapes)
    log_evidence -= shapes * math.log(rates)
    if rate:
        log_evidence += own * math.log(rate) - gammaln(own + 1.0)
    p = rates / (rates + shared_rate)
    return float(log_evidence.sum() + stats.nbinom.logpmf(total, shapes.sum(), p))


def shared_total_of_mixtures(weights, alpha, beta, own, total, rate, shared_rate):
    """`shared_total` for a gamma mixture prior, as a sum over the parts of the total.

    Given its component and its own count, the part of `total` that parameter i
    contributes is negative binomial. The total is the sum of independent parts, and
    the convolution of their probabilities has positive terms alone.
    """
    alpha, beta = np.asarray(alpha), np.asarray(beta)
    parts = np.arange(total + 1)[:, None]
    chain, log_scale = np.ones(1), 0.0
    for count in own:
        log_terms = np.log(weights)
        if rate:
            log_terms = log_terms + stats.nbinom.logpmf(
                count, alpha, beta / (beta + rate)
            )
        p = (beta + rate) / (beta + rate + shared_rate)
        log_terms = log_terms + stats.nbinom.logpmf(parts, alpha + count, p)
        chain = np.convolve(chain, np.exp(log_terms).sum(axis=1))[: total + 1]
        log_scale += math.log(chain.max())
        chain = chain / chain.max()
    return float(math.log(chain[total]) + log_scale)


def along_a_line(name, counts, design, offset, nodes=14):
    """The log evidence of sources on a line with one prior, by quadrature.

    The count of segment j depends on the parameters j - 1, j and j + 1 alone. The sum
    over parameter j - 1 therefore needs the values of the next two, and the evidence
    is a chain of products of arrays. Each parameter has Gauss-Legendre panels in
    ``log(theta)``, from its lower end or from where a smooth prior has lost its mass,
    to twelve standard deviations above its own count.
    """
    _, logpdf, _, points = PRIORS[name]
    k = len(counts)
    x, w = np.polynomial.legendre.leggauss(nodes)
    axes = []
    for j in range(k):
        # A smooth prior has a long and featureless lower tail.
        low = math.log(points[0]) if points[0] else -2.5
        most = (counts[j] + 12.0 * math.sqrt(counts[j] + 1.0) + 30.0) / design[j, j]
        high = min(math.log(points[-1]), math.log(most), low + 9.0)
        edges = {*np.linspace(low, high, math.ceil(4.0 * (high - low)) + 1)}
        edges |= set() if points[0] else {-16.0, -11.0, -8.0, -6.0, -4.5, -3.4}
        edges |= {math.log(p) for p in points[1:-1] if math.log(p) < high}
        edges = np.array(sorted(edges))
        half = 0.5 * np.diff(edges)
        z = (edges[:-1, None] + half[:, None] * (x + 1.0)).ravel()
        weight = (half[:, None] * w).ravel() * np.exp(logpdf(np.exp(z)) + z)
        axes.append((np.exp(z), weight))

    nothing = (np.zeros(1), np.ones(1))
    chain, log_scale = np.ones((1, axes[0][0].size)), 0.0
    for j in range(k):
        before, weight = axes[j - 1] if j else nothing
        after = axes[j + 1][0] if j + 1 < k else nothing[0]
        left = design[j, j - 1] * before if j else before
        right = design[j, j + 1] * after if j + 1 < k else after
        here = offset[j] + left[:, None] + design[j, j] * axes[j][0]
        new = np.empty((axes[j][0].size, after.size))
        for n, extra in enumerate(right):
            mean = here + extra
            new[:, n] = np.einsum(
                "i,ij,ij->j",
                weight,
                chain,
                np.exp(counts[j] * np.log(mean / max(counts[j], 1)) - mean + counts[j]),
            )
        top = new.max()
        chain = new / top
        log_scale += math.log(top) + counts[j] * math.log(max(counts[j], 1))
        log_scale -= counts[j] + gammaln(counts[j] + 1.0)
    return float(log_scale + math.log(axes[-1][1] @ chain[:, 0]))
