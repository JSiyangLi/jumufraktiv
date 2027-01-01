"""The improper power and truncated log-uniform priors.

With an order ``a`` and a rate ``b`` the posterior of the power prior is
Gamma(``power + a``, ``b``). The density of the other posterior is
``theta^(a-1) e^(-b theta)`` above ``lower``, whose integrals are upper incomplete
gamma functions, evaluated here by mpmath.
"""

import math

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

from jumufraktiv import MGFDerivative, MGFLinearModel, MGFPrior, mgfDerivative
from jumufraktiv.symbols import theta


def _power(value):
    return MGFPrior.from_registry("power", {"power": value})


def _log_uniform(lower):
    return MGFPrior.from_registry("truncated log uniform", {"lower": lower})


def _upper_gamma(a, lower, rate):
    """``int_lower^inf x^(a-1) e^(-rate x) dx``."""
    return mp.gammainc(a, mp.mpf(rate) * lower) / mp.mpf(rate) ** a


# ==========================================================================
# The closed forms
# ==========================================================================
@pytest.mark.parametrize(
    ("power", "atol"),
    [(1e-300, 1e-11), (1e-9, 1e-11), (0.5, 1e-11), (300.0, 1e-11), (1e5, 2e-10)],
)
def test_the_derivatives_of_the_power_prior(power, atol):
    """At the largest power two terms of 1e6 cancel, which leaves an error of 2e-10."""
    orders = np.array([0.0, 1e-5, 2.5, 1000.0])[:, None]
    points = np.array([-1e-300, -1.3, -1e6, -1e300])

    def exact(a, t):
        total = mp.mpf(a) + mp.mpf(power)
        return float(mp.loggamma(total) - total * mp.log(-mp.mpf(t)))

    with mp.workdps(40):
        expected = [[exact(a, t) for t in points] for a in orders[:, 0]]
    got = _power(power).log_mgf_derivative(orders, points)
    np.testing.assert_allclose(got, expected, rtol=1e-15, atol=atol)


@pytest.mark.parametrize("lower", [1e-200, 0.3, 1e200])
def test_the_derivatives_of_the_log_uniform_prior(lower):
    """From an argument ``s`` near 0, where the transform is ``-log s``, to 700."""
    orders = np.array([0.0, 1e-12, 1e-3, 1.0, 2.5, 1000.0])[:, None]
    points = -np.array([1e-40, 1e-3, 1.9, 2.1, 700.0]) / lower

    with mp.workdps(40):
        expected = [
            [float(mp.log(_upper_gamma(mp.mpf(a), mp.mpf(lower), -t))) for t in points]
            for a in orders[:, 0]
        ]
    got = _log_uniform(lower).log_mgf_derivative(orders, points)
    np.testing.assert_allclose(got, expected, rtol=2e-15, atol=1e-11)


@pytest.mark.parametrize(
    ("prior", "method"),
    [
        *((_power(200.5), method) for method in ("symbolic", "bell", "jax", "scipy")),
        *((_log_uniform(0.3), method) for method in ("symbolic", "bell", "scipy")),
    ],
)
def test_the_methods_that_differentiate(prior, method):
    """The constant ``Gamma(200.5)`` is larger than the largest float64."""
    order = 2.5 if method == "scipy" else 3
    if prior.name == "power":
        exact = mp.loggamma(200.5 + order) - (200.5 + order) * mp.log(2)
    else:
        exact = mp.log(_upper_gamma(mp.mpf(order), mp.mpf(0.3), 2))
    found, sign = mgfDerivative(order, prior, t=-2.0, method=method)
    assert sign == 1
    assert found == pytest.approx(float(exact), abs=1e-10)


def test_the_densities_at_the_ends_of_the_support():
    points = np.array([-1.0, 0.0, 0.25, math.inf, math.nan])
    for power, at_zero in ((0.5, math.inf), (1.0, 0.0), (3.0, -math.inf)):
        logpdf = _power(power).logpdf_func
        np.testing.assert_allclose(
            logpdf(points)[[0, 1, 2, 4]],
            [-math.inf, at_zero, (power - 1) * math.log(0.25), math.nan],
        )
        symbolic = _power(power).pdf_sym.subs(theta, 0.25)
        assert float(symbolic) == pytest.approx(0.25 ** (power - 1))
    points = np.array([-1.0, 0.0, math.nextafter(0.25, 0.0), 0.25, 8.0, math.nan])
    np.testing.assert_allclose(
        _log_uniform(0.25).pdf_func(points), [0, 0, 0, 4, 0.125, math.nan]
    )
    symbolic = _log_uniform(0.25).pdf_sym
    found = [float(symbolic.subs(theta, x)) for x in (0.2, 0.25, 8.0)]
    assert found == pytest.approx([0, 4, 0.125])


# ==========================================================================
# Posteriors
# ==========================================================================
def _check_posterior(post, x, density, cdf, mean, variance):
    """Compare with the exact density, CDF and moments, and check a quantile."""
    assert post.post_density(x, log=False) == pytest.approx(density, rel=1e-9)
    assert post.post_cdf(x, log=False) == pytest.approx(cdf, rel=1e-9)
    assert post.post_quantile(cdf) == pytest.approx(x, rel=1e-8)
    assert post.post_raw_moment(1, log=False) == pytest.approx(mean, rel=1e-10)
    found = post.post_central_moment(2, log=False)
    assert found == pytest.approx(variance, rel=1e-9)


@pytest.mark.parametrize(
    ("power", "data", "options"),
    [
        (0.02, [0], dict(scale=1.3)),
        (0.5, [1, 2, 3], dict(scale=0.4)),
        (40.0, [0.6, 1.1, 0.2], dict(likelihood="halfnormal")),
    ],
)
def test_the_posterior_of_the_power_prior_is_a_gamma_law(power, data, options):
    post = MGFDerivative(_power(power), data, **options)
    exact = stats.gamma(power + post.a, scale=1 / post.b)
    x = exact.ppf([0.2, 0.9])
    _check_posterior(post, x, exact.pdf(x), exact.cdf(x), exact.mean(), exact.var())
    assert post.post_mgf(0.4 * post.b) == pytest.approx(
        -(power + post.a) * math.log(0.6), rel=1e-12
    )

    # The next datum under the posterior, for which the constant has cancelled.
    shape = power + post.a
    following = post.update([2], likelihood="poisson", scale=1.0)
    log_ratio = stats.nbinom(shape, post.b / (post.b + 1)).logpmf(2)
    assert following.evidence() == pytest.approx(log_ratio, abs=1e-10)


@pytest.mark.parametrize("lower", [1e-100, 1e-3, 0.7, 300.0])
@pytest.mark.parametrize("count", [0, 3])
def test_the_posterior_of_the_log_uniform_prior(lower, count):
    rate = 1.3
    post = MGFDerivative(_log_uniform(lower), [count], scale=rate)

    def mass(power, start):
        return _upper_gamma(mp.mpf(count + power), mp.mpf(start), rate)

    with mp.workdps(40):
        whole = mass(0, lower)
        x = np.array([0.5, 2.5]) / rate + 1.01 * lower
        density = [
            float(mp.mpf(y) ** (count - 1) * mp.exp(-mp.mpf(rate) * y) / whole)
            for y in x
        ]
        cdf = [float(1 - mass(0, y) / whole) for y in x]
        mean = mass(1, lower) / whole
        variance = mass(2, lower) / whole - mean**2
    _check_posterior(post, x, density, cdf, float(mean), float(variance))


@pytest.mark.parametrize("prior", [_power(0.5), _log_uniform(0.3)])
def test_a_posterior_needs_exposure_and_the_evidence_is_refused(prior):
    """An order above 0 does not help where ``b = 0``."""
    with pytest.raises(ValueError, match=r"improper at a = 2, b = 0\."):
        MGFDerivative(prior, [1.5, 1.5], "laplace", mean=1.5)

    post = MGFDerivative(prior, [0], "poisson", scale=1e-9)
    assert post.post_raw_moment(1, log=False) > 0
    with pytest.raises(ValueError, match=f"'{prior.name}' is improper"):
        post.evidence()
    with pytest.raises(ValueError, match="diverges at t >= 0"):
        prior.log_mgf_derivative(1.0, 0.0)


@pytest.mark.parametrize("prior", [_power(0.5), _log_uniform(1e-4)])
def test_an_offset_beside_a_density_that_falls(prior):
    """``p(x) e^(-3x) (40 + 2x)^100.5`` falls from its lower end, then peaks near 13."""
    model = MGFLinearModel(prior, [100.5], [[2.0]], offset=40.0, scale=1.5)
    c, lower = (0.5, 0) if prior.name == "power" else (0, mp.mpf(1e-4))

    def total(k):
        # In y = log(x), for which the integrand is bounded.
        start = mp.log(lower) if lower else mp.mpf(-90)
        return mp.quad(
            lambda y: (
                mp.exp((c + k) * y - 3 * mp.exp(y)) * (40 + 2 * mp.exp(y)) ** 100.5
            ),
            [
                start,
                *(v for v in (-40, -20, -8, -4, -2, 0, 1, 2, 2.6, 3, 4) if v > start),
            ],
        )

    assert model.post_raw_moment([1], log=False) == pytest.approx(
        float(total(1) / total(0)), rel=1e-9
    )
