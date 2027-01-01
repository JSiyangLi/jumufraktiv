"""The lognormal and Weibull priors, whose MGFs are integrals of the density.

The references are the closed-form moments, the exponential distribution, and
integrals in ``log(theta)`` by the trapezoidal rule in mpmath. That rule converges
geometrically for these integrands, which are analytic and fall off at both ends.
"""

import math

import mpmath as mp
import numpy as np
import pytest

from jumufraktiv import MGFPrior, mgfDerivative


def _prior(name, **params):
    return MGFPrior.from_registry(name, params=params)


# ==========================================================================
# Derivatives of the MGF
# ==========================================================================
def _log_integral(exponent, slope, step):
    """``log`` of the integral of ``exp(exponent(z))`` for one-peaked exponents.

    `slope` is the derivative of `exponent`, and `step` a length over which
    ``exp(exponent(z))`` is smooth.
    """
    low, high = mp.mpf(-1), mp.mpf(1)
    while slope(low) < 0:
        low *= 2
    while slope(high) > 0:
        high *= 2
    for _ in range(120):
        middle = (low + high) / 2
        low, high = (middle, high) if slope(middle) > 0 else (low, middle)
    top = exponent(low)
    curvature = (slope(low - mp.mpf("1e-9")) - slope(low + mp.mpf("1e-9"))) / 2e-9
    step = min(step, 1 / mp.sqrt(curvature)) / 5

    total = mp.mpf(1)
    for direction in (-step, step):
        k = 1
        while (drop := exponent(low + k * direction) - top) > -60:
            total += mp.exp(drop)
            k += 1
    return top + mp.log(step * total)


@mp.workdps(30)
def _lognormal_log_derivative(order, t, mu, sigma):
    """``log E[theta^order exp(t theta)]``, integrated over ``log(theta) - mu``."""
    order, t, mu, sigma = (mp.mpf(v) for v in (order, t, mu, sigma))
    value = _log_integral(
        lambda z: order * z + t * mp.exp(mu + z) - (z / sigma) ** 2 / 2,
        lambda z: order + t * mp.exp(mu + z) - z / sigma**2,
        step=1,
    )
    return value + order * mu - mp.log(sigma * mp.sqrt(2 * mp.pi))


@mp.workdps(30)
def _weibull_log_derivative(order, t, shape, scale):
    """The same for the Weibull prior, over ``log(theta / scale)``."""
    order, t, shape, scale = (mp.mpf(v) for v in (order, t, shape, scale))
    value = _log_integral(
        lambda z: (order + shape) * z + t * scale * mp.exp(z) - mp.exp(shape * z),
        lambda z: order + shape + t * scale * mp.exp(z) - shape * mp.exp(shape * z),
        step=1 / max(1, shape),
    )
    return value + order * mp.log(scale) + mp.log(shape)


ORDERS = np.array([0.0, 0.3, 2.5, 7.0, 123.45, 1000.0])[:, None]


@pytest.mark.parametrize(
    ("mu", "sigma"), [(0.0, 0.01), (-3.3, 0.1), (12.0, 1.0), (0.4, 10.0)]
)
def test_the_derivatives_of_the_lognormal_mgf(mu, sigma):
    t = -np.array([1e-6, 0.05, 10.0, 1e6]) * math.exp(-mu)
    values, _ = mgfDerivative(ORDERS, _prior("lognormal", mu=mu, sigma=sigma), t=t)
    expected = [
        [float(_lognormal_log_derivative(a, x, mu, sigma)) for x in t]
        for a in ORDERS[:, 0]
    ]
    # An absolute error of the logarithm is a relative one of the derivative. The
    # logarithm itself, up to 1e5 here, is rounded to a relative 1e-16.
    np.testing.assert_allclose(values, expected, rtol=1e-15, atol=1e-12)


@pytest.mark.parametrize(
    ("shape", "scale"),
    [(0.1, 20.0), (0.7, 1e-12), (1.5, 0.3), (10.0, 2.0), (100.0, 4.0)],
)
def test_the_derivatives_of_the_weibull_mgf(shape, scale):
    """At positive `t` as well, where the shape allows it."""
    points = [-1e6, -10.0, -0.05, -1e-6] + ([0.5, 1.0, 10.0] if shape > 1 else [])
    t = np.array(points) / scale
    values, _ = mgfDerivative(ORDERS, _prior("weibull", shape=shape, scale=scale), t=t)
    expected = [
        [float(_weibull_log_derivative(a, x, shape, scale)) for x in t]
        for a in ORDERS[:, 0]
    ]
    np.testing.assert_allclose(values, expected, rtol=1e-14, atol=1e-12)


def test_the_derivatives_at_the_origin_are_the_moments():
    q = np.array([0.0, 0.3, 1.0, 2.5, 6.0, 40.0])
    for mu, sigma in ((0.0, 0.01), (-2.0, 1.3), (5.0, 3.0)):
        values, _ = mgfDerivative(q, _prior("lognormal", mu=mu, sigma=sigma), t=0.0)
        expected = q * mu + (q * sigma) ** 2 / 2
        np.testing.assert_allclose(values, expected, rtol=1e-14, atol=1e-12)
    for shape, scale in ((0.1, 0.4), (0.8, 1e9), (1.0, 2.0), (100.0, 3.0)):
        values, _ = mgfDerivative(q, _prior("weibull", shape=shape, scale=scale), t=0.0)
        expected = [v * math.log(scale) + math.lgamma(1 + v / shape) for v in q]
        np.testing.assert_allclose(values, expected, rtol=1e-13, atol=1e-12)


def test_a_moment_beyond_the_largest_float_is_refused():
    """``E[theta^1000] = exp(5e5)`` comes from ``theta`` near ``exp(1000)``."""
    with pytest.raises(ValueError, match="its mass lies beyond that range"):
        mgfDerivative(1000, _prior("lognormal", mu=0.0, sigma=1.0), t=0.0)


# ==========================================================================
# The domain of the MGF
# ==========================================================================
def test_the_lognormal_mgf_ends_at_the_origin():
    prior = _prior("lognormal", mu=-1.0, sigma=0.1)
    assert prior.mgf_finite_below == 0.0
    assert prior.mgf(0.0) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match="'lognormal': its MGF is finite only"):
        prior.mgf(1e-9)


@pytest.mark.parametrize(
    ("shape", "edge"),
    [
        (0.999, 0.0),
        (1.0, 1 / 1.7),
        (1.001, math.inf),
    ],
)
def test_the_shape_decides_where_the_weibull_mgf_is_finite(shape, edge):
    prior = _prior("weibull", shape=shape, scale=1.7)
    assert prior.mgf_finite_below == edge
    inside = min(edge, 0.59) - 1e-3
    assert prior.cgf(inside) == pytest.approx(
        float(_weibull_log_derivative(0, inside, shape, 1.7)), abs=1e-10
    )
    if edge < math.inf:
        with pytest.raises(ValueError, match="'weibull': its MGF is finite only"):
            prior.mgf(edge + 1e-3)


def test_the_domain_changes_at_shape_one_exactly():
    below, above = math.nextafter(1.0, 0.0), math.nextafter(1.0, 2.0)
    assert _prior("weibull", shape=below, scale=1.7).mgf_finite_below == 0.0
    assert _prior("weibull", shape=above, scale=1.7).mgf_finite_below == math.inf


def test_shape_one_is_the_exponential_distribution():
    """``D^a M(t) = scale^a Gamma(a + 1) (1 - scale t)^(-a - 1)``."""
    scale = 0.6
    t = np.array([-50.0, -1.0, 0.0, 0.9 / scale])
    values, _ = mgfDerivative(ORDERS, _prior("weibull", shape=1, scale=scale), t=t)
    expected = [
        a * math.log(scale) + math.lgamma(a + 1) - (a + 1) * np.log1p(-scale * t)
        for a in ORDERS[:, 0]
    ]
    np.testing.assert_allclose(values, expected, rtol=1e-14, atol=1e-12)


def test_a_result_past_the_range_of_float64_warns_of_nothing():
    """The integrand overflows for a shape just above 1, and the result is refused."""
    with pytest.raises(RuntimeError):
        _prior("weibull", shape=1.1, scale=1.0).cgf(100.0)


@pytest.mark.parametrize(
    ("name", "params", "named"),
    [
        ("lognormal", {"mu": 0.0, "sigma": 1e-13}, "sigma"),
        ("weibull", {"shape": 1e13, "scale": 2.3}, "shape"),
    ],
)
def test_a_density_too_narrow_to_integrate_is_refused(name, params, named):
    with pytest.raises(ValueError, match=f"'{name}': {named} .* few float64 values"):
        _prior(name, **params)


# ==========================================================================
# Mean one
# ==========================================================================
@pytest.mark.parametrize("sigma", [0.05, 0.7, 2.0])
def test_the_lognormal_frailty_has_mean_one(sigma):
    prior = _prior("lognormal", mu=-(sigma**2) / 2, sigma=sigma)
    moments = mgfDerivative(np.array([1, 2]), prior, t=0.0, log=False)
    np.testing.assert_allclose(moments, [1.0, math.exp(sigma**2)], rtol=1e-11)


@pytest.mark.parametrize("shape", [0.4, 1.0, 1.5, 20.0])
def test_the_weibull_frailty_has_mean_one(shape):
    first, second = math.gamma(1 + 1 / shape), math.gamma(1 + 2 / shape)
    prior = _prior("weibull", shape=shape, scale=1 / first)
    moments = mgfDerivative(np.array([1, 2]), prior, t=0.0, log=False)
    np.testing.assert_allclose(moments, [1.0, second / first**2], rtol=1e-11)


# ==========================================================================
# The densities
# ==========================================================================
def test_the_log_densities_far_from_the_mode():
    """They stay finite where the density or ``theta / scale`` underflows."""
    points = np.array([1e-300, 1e-8, 2.0, 1e12, 1e300])
    lognormal = _prior("lognormal", mu=1.5, sigma=0.7).logpdf_func(points)
    weibull = _prior("weibull", shape=0.02, scale=1e20).logpdf_func(points)
    with mp.workdps(30):
        for x, first, second in zip(points, lognormal, weibull, strict=True):
            z = (mp.log(x) - 1.5) / mp.mpf(0.7)
            exact = -(z**2) / 2 - mp.log(mp.mpf(0.7) * x * mp.sqrt(2 * mp.pi))
            assert first == pytest.approx(float(exact), rel=1e-13)
            k, ratio = mp.mpf(0.02), mp.mpf(x) / mp.mpf(1e20)
            exact = mp.log(k / mp.mpf(1e20)) + (k - 1) * mp.log(ratio) - ratio**k
            assert second == pytest.approx(float(exact), rel=1e-13)


def test_the_densities_at_the_ends_of_the_support():
    outside = np.array([-1.0, np.inf])
    lognormal = _prior("lognormal", mu=0.3, sigma=0.8)
    assert lognormal.pdf_func(0.0) == 0.0
    assert math.isnan(lognormal.logpdf_func(math.nan))
    assert np.all(lognormal.pdf_func(outside) == 0.0)

    for shape, at_zero in ((0.6, math.inf), (1.0, 0.5), (1.6, 0.0)):
        weibull = _prior("weibull", shape=shape, scale=2.0)
        assert weibull.pdf_func(0.0) == pytest.approx(at_zero)
        assert math.isnan(weibull.logpdf_func(math.nan))
        assert np.all(weibull.pdf_func(outside) == 0.0)
