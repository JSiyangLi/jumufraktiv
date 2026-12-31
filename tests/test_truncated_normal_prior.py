"""The truncated normal prior against mpmath.

The references are the closed forms of the MGF and the mean, and integrals over
``y = (theta - lower) / sigma``.
"""

import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from scipy import stats
from scipy.special import gammaln

from jumufraktiv import MGFDerivative, MGFPrior, mgfDerivative
from jumufraktiv.symbols import theta

NAME = "truncated normal"

#: ``mu``, ``sigma`` and ``lower``: the half-normal, a normal with almost nothing cut
#: off, a narrow one, and three with ``mu`` 5, 1e3 and 1e8 times ``sigma`` below
#: ``lower``.
SHAPES = [
    (0.0, 1.0, 0.0),
    (40.0, 1.3, 0.5),
    (2.0, 1e-3, 0.0),
    (-2.0, 0.5, 0.5),
    (-1e3, 1.0, 3.0),
    (-1e8, 1.0, 0.0),
]


def _prior(mu, sigma, lower=0.0):
    return MGFPrior.from_registry(NAME, {"mu": mu, "sigma": sigma, "lower": lower})


def _width(mu, sigma, lower):
    """A length over which the density changes by a factor of a few."""
    return sigma / max(1.0, (lower - mu) / sigma)


def _log_mgf(t, mu, sigma, lower):
    with mp.workdps(60):
        t, mu, sigma, lower = (mp.mpf(float(v)) for v in (t, mu, sigma, lower))
        x, alpha = lower - mu - sigma**2 * t, lower - mu
        ratio = mp.erfc(x / sigma / mp.sqrt(2)) / mp.erfc(alpha / sigma / mp.sqrt(2))
        return float(mu * t + (sigma * t) ** 2 / 2 + mp.log(ratio))


@mp.workdps(25)
def _log_derivative(order, t, mu, sigma, lower):
    """``log E[theta**order exp(t theta)]``, as an integral over y."""
    order, t, mu, sigma, lower = (
        mp.mpf(float(v)) for v in (order, t, mu, sigma, lower)
    )
    alpha = (lower - mu) / sigma
    x = alpha - sigma * t

    def log_integrand(y):
        power = order * mp.log(lower + sigma * y) if order else 0
        return power - x * y - y**2 / 2

    def slope(y):
        return order * sigma / (lower + sigma * y) - x - y

    # The slope falls with y, so the integrand has one peak.
    low, high = mp.mpf("1e-50"), mp.mpf(1)
    while slope(high) > 0:
        high *= 2
    for _ in range(250):
        middle = (low + high) / 2
        low, high = (middle, high) if slope(middle) > 0 else (low, middle)
    top = log_integrand(low)
    curvature = 1 + order * (sigma / (lower + sigma * low)) ** 2
    width = 1 / (mp.sqrt(curvature) + abs(slope(low)))
    ends = [low + sign * width * 2**k for sign in (-1, 1) for k in range(8)]
    points = [mp.mpf(0), *sorted(e for e in [low, *ends] if e > 0)]
    integral = mp.quad(lambda y: mp.exp(log_integrand(y) - top), points)
    whole = mp.sqrt(mp.pi / 2) * mp.exp(alpha**2 / 2) * mp.erfc(alpha / mp.sqrt(2))
    return float(t * lower + top + mp.log(integral / whole))


# ==========================================================================
# The MGF and its derivatives
# ==========================================================================
@pytest.mark.parametrize("shape", SHAPES)
def test_the_cgf(shape):
    """At `t` from 0 to 1e12 lengths of the prior, and on both sides of 0."""
    scaled = np.array([-1e12, -1e4, -30.0, -1.0, -1e-3, -1e-9, 0.0, 1e-3, 0.5, 20.0])
    t = scaled / _width(*shape)
    exact = [_log_mgf(v, *shape) for v in t]
    prior = _prior(*shape)
    np.testing.assert_allclose(prior.cgf(t), exact, rtol=1e-13, atol=1e-13)
    assert prior.mgf(0.0) == 1.0


@pytest.mark.parametrize("shape", SHAPES)
def test_the_derivatives(shape):
    orders = np.array([0.0, 0.3, 2.0, 7.5, 60.0, 1000.0])
    t = np.array([-1e4, -30.0, -1.0, 0.0]) / _width(*shape)
    got, _ = mgfDerivative(orders[:, None], _prior(*shape), t=t)
    exact = [[_log_derivative(a, v, *shape) for v in t] for a in orders]
    np.testing.assert_allclose(got, exact, rtol=1e-14, atol=1e-10)


def test_a_cgf_beyond_the_largest_float_is_nan():
    """``sigma**2 t**2 / 2`` and ``sigma t`` overflow."""
    assert math.isnan(_prior(0.0, 1.0).cgf(1e200))
    assert math.isnan(_prior(0.0, 1e200).cgf(-1e200))


# ==========================================================================
# Moments
# ==========================================================================
def _mean(mu, sigma, lower):
    alpha = (lower - mu) / sigma
    return mu + sigma * math.exp(stats.norm.logpdf(alpha) - stats.norm.logsf(alpha))


@pytest.mark.parametrize(
    ("mu", "sigma", "lower"), [(0.5, 1.0, 0.0), (-3.0, 1.2, 0.4), (9.0, 2.0, 7.0)]
)
def test_the_frailty_has_mean_one(mu, sigma, lower):
    """All three hyperparameters divided by the mean of the docstring's formula."""
    mean = _mean(mu, sigma, lower)
    scaled = _prior(mu / mean, sigma / mean, lower / mean)
    first, second = mgfDerivative(np.array([1, 2]), scaled, t=0.0, log=False)
    assert first == pytest.approx(1.0, rel=1e-12)
    # E[(theta - mu)**2] = sigma**2 (1 + alpha h), with h = (mean - mu) / sigma.
    variance = sigma**2 + (lower - mean) * (mean - mu)
    assert second == pytest.approx(1.0 + variance / mean**2, rel=1e-12)


def test_mu_zero_is_the_half_normal_distribution():
    sigma, orders = 1.7, np.array([0.5, 1.0, 4.0, 11.3])
    prior = MGFPrior.from_registry(NAME, {"mu": 0, "sigma": sigma})
    points = np.array([1e-9, 0.4, 3.0, 40.0])
    reference = stats.halfnorm(scale=sigma)
    np.testing.assert_allclose(prior.logpdf_func(points), reference.logpdf(points))
    moments, _ = mgfDerivative(orders, prior, t=0.0)
    exact = orders * math.log(sigma * math.sqrt(2)) + gammaln((orders + 1) / 2)
    np.testing.assert_allclose(moments, exact - gammaln(0.5), atol=1e-12)


def test_far_below_zero_it_is_the_exponential_distribution():
    """With rate ``-mu / sigma**2``, so the Poisson posterior is a gamma one."""
    prior = _prior(-1e8, 0.5)
    posterior = MGFDerivative(prior, data=[2, 0, 1], likelihood="poisson", scale=1e8)
    exact = stats.gamma(4, scale=1 / 7e8)
    points = exact.ppf([1e-6, 0.3, 0.999])
    np.testing.assert_allclose(
        posterior.post_cdf(points, log=False), exact.cdf(points), rtol=1e-10
    )
    assert posterior.post_quantile(0.9) == pytest.approx(exact.ppf(0.9), rel=1e-7)


# ==========================================================================
# The density
# ==========================================================================
@pytest.mark.parametrize("shape", [(1.0, 0.3, 0.5), (-1e6, 2.0, 0.5)])
def test_the_log_density(shape):
    points = shape[2] + _width(*shape) * np.array([0.0, 1e-3, 1.0, 30.0, 1e5])
    with mp.workdps(60):
        mu, sigma, lower = (mp.mpf(v) for v in shape)
        mass = mp.erfc((lower - mu) / sigma / mp.sqrt(2)) * sigma * mp.sqrt(mp.pi / 2)
        exact = [
            float(-(((mp.mpf(float(x)) - mu) / sigma) ** 2) / 2 - mp.log(mass))
            for x in points
        ]
    prior = _prior(*shape)
    np.testing.assert_allclose(prior.logpdf_func(points), exact, rtol=1e-13)
    symbolic = [float(sp.log(prior.pdf_sym.subs(theta, x)).evalf()) for x in points]
    np.testing.assert_allclose(symbolic, exact, rtol=1e-13)


def test_the_density_outside_its_support():
    prior = _prior(1.0, 0.3, 0.5)
    below = math.nextafter(0.5, 0.0)
    np.testing.assert_array_equal(prior.pdf_func(np.array([-1.0, below, np.inf])), 0.0)
    assert prior.pdf_func(0.5) > 0.0
    assert math.isnan(prior.logpdf_func(math.nan))


# ==========================================================================
# Hyperparameters
# ==========================================================================
@pytest.mark.parametrize(
    ("accepted", "refused", "message"),
    [
        # The width is that of a normal density, and of an exponential one.
        ((5.0, 6e-6, 0.0), (5.0, 4e-6, 0.0), "sigma = 4e-06 is too small"),
        ((-1e5, 1.0, 9.0), (-1e5, 1.0, 11.0), "sigma = 1.0 is too small"),
        # The distance of `mu` from `lower` overflows in units of `sigma`.
        ((-1e300, 1e200, 0.0), (-1e300, 1e-300, 0.0), "sigma = 1e-300 is too small"),
    ],
)
def test_the_limits_of_the_hyperparameters(accepted, refused, message):
    assert _prior(*accepted).mgf(0.0) == 1.0
    with pytest.raises(ValueError, match=f"'{NAME}': {message}"):
        _prior(*refused)
