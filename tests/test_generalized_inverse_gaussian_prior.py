"""The generalized inverse Gaussian prior against integrals and Bessel functions.

`test_inverse_gaussian_prior.py` checks the same code at ``p = -1/2``.
"""

import functools
import math

import mpmath as mp
import numpy as np
import pytest
from scipy import stats
from scipy.special import gammaln, kve

from jumufraktiv import MGFDerivative, MGFPrior, mgfDerivative
from jumufraktiv.MGFdictionary.generalizedInverseGaussianMGF import (
    _log_bessel_remainder,
)
from jumufraktiv.numeric_expectation import expectationDeriv
from jumufraktiv.symbols import theta

NAME = "generalized inverse gaussian"


def _prior(p, chi, psi):
    return MGFPrior.from_registry(NAME, params={"p": p, "chi": chi, "psi": psi})


# ==========================================================================
# The reference
# ==========================================================================
@functools.cache
def _log_integral(nu, chi, s):
    """``log`` of the integral of ``theta^(nu-1) exp(-(chi/theta + s theta)/2)``.

    The trapezoidal rule in ``log(theta)``, measured from the peak. It converges
    geometrically, because the integrand is analytic and falls off at both ends.
    """
    height = mp.sqrt(nu**2 + chi * s)
    peak = (nu + height) / s if nu > 0 else chi / (height - nu)
    low, high = chi / peak / 2, s * peak / 2
    step = min(mp.mpf(1), 1 / mp.sqrt(height)) / 5
    total = mp.mpf(1)
    for y_step in (-step, step):
        k = 1
        while True:
            y = k * y_step
            drop = nu * y - low * mp.expm1(-y) - high * mp.expm1(y)
            if drop < -60:
                break
            total += mp.exp(drop)
            k += 1
    return nu * mp.log(peak) - low - high + mp.log(step * total)


@mp.workdps(45)
def _exact(order, t_value, p, chi, psi):
    """``log E[theta^order exp(t theta)]``."""
    order, t_value, p, chi, psi = (
        mp.mpf(float(v)) for v in (order, t_value, p, chi, psi)
    )
    top = _log_integral(p + order, chi, psi - 2 * t_value)
    return float(top - _log_integral(p, chi, psi))


# ==========================================================================
# The closed form
# ==========================================================================
@pytest.mark.parametrize(
    ("p", "chi", "psi"),
    [
        (0.0, 1.0, 2.0),
        (1.0, 1e-9, 3e-9),
        (0.7, 1e-3, 1e5),
        (-3.0, 2.0, 1e-8),
        (-63.7, 0.4, 5.0),
        (1000.0, 7.0, 2000.0),
        (-1000.0, 2000.0, 1e-6),
        (-1000.0, 3e3, 1e3),
        (-0.4, 1e9, 1e5),
        (1e12, 1.0, 2e12),
        (-1e12, 2e12, 1.0),
        (0.0, 1e16, 1e16),
        (-2.0, 1e-280, 1e-280),
        (-2.5, 1e-280, 1e-280),
        (-2.0, 1e280, 1e-280),
        (2.0, 1e-280, 1e280),
    ],
)
def test_the_derivative_keeps_its_digits(p, chi, psi):
    """At orders that carry ``p + a`` to 0 and to 1/2, among others."""
    # Points on the scale of theta, whose mean is near `size`.
    size = (p + math.hypot(p, math.sqrt(chi * psi))) / psi
    if p < 0.0:
        size = chi / (math.hypot(p, math.sqrt(chi * psi)) - p)
    order = np.array([0.0, 0.3, 1.0, 64.2, 1000.0, abs(p), abs(p) + 0.5])[:, None]
    t_value = np.array([psi / 2 * (1 - 1e-9), 0.0, -1e-8 / size, -1.0 / size])
    t_value = np.append(t_value, -1e9 / size)

    got = _prior(p, chi, psi).log_mgf_derivative(order, t_value)

    expected = [[_exact(a, t, p, chi, psi) for t in t_value] for a in order[:, 0]]
    # SciPy's Bessel functions have errors near 1e-14, and one ulp in the position of
    # the peak changes the logarithm by `order` ulp.
    allowed = 1e-14 * np.abs(expected) + 1e-15 * (30.0 + order)
    assert np.all(np.abs(got - expected) <= allowed)


@pytest.mark.parametrize(
    ("n", "z"),
    [
        # Either side of hypot(n, z) = 64, where the method changes.
        *[(n, math.sqrt(64.0**2 * f - n**2)) for n in (0, 9.5, 63) for f in (0.99, 1)],
        # Either side of z = 1e-10, below which the limit at 0 is used.
        *[(n, z) for n in (1, 1.5, 3.99, 40) for z in (0.99e-10, 1.01e-10)],
        (0.0, 1e-280),
        (0.99, 1e-280),
        (0.5, 3.0),
        (1.0 + 1e-15, 2.0),
    ],
)
def test_the_bessel_function_keeps_every_digit(n, z):
    with mp.workdps(120):
        order, x = mp.mpf(float(n)), mp.mpf(z)
        h = mp.hypot(order, x)
        leading = mp.log(mp.pi / (2 * h)) / 2 + order * mp.log((order + h) / x) - h
        expected = float(mp.log(mp.besselk(order, x)) - leading)

    assert _log_bessel_remainder(n, z) == pytest.approx(expected, abs=1e-14)


def test_the_domain_ends_at_half_of_psi():
    """The end belongs to it where ``p + a < 0``, by the inverse gamma integral."""
    p, chi, psi = -2.2, 1.7, 0.6
    prior = _prior(p, chi, psi)
    edge = psi / 2
    order = np.array([0.0, 0.7, 2.1])
    expected = (
        gammaln(-(p + order))
        + (p + order) * math.log(chi / 2)
        - float(_log_integral(p, chi, psi))
    )

    np.testing.assert_allclose(
        prior.log_mgf_derivative(order, edge), expected, rtol=1e-13
    )
    # Next to it, the integral up to order 2.1 is the same to seven digits.
    np.testing.assert_allclose(
        prior.log_mgf_derivative(order[:2], math.nextafter(edge, 0.0)),
        expected[:2],
        rtol=1e-13,
    )
    message = r"finite only for t < psi / 2, and for t = psi / 2 where p \+ a < 0"
    for a, t_value in ((0.0, math.nextafter(edge, 1.0)), (2.2, edge), (3.0, edge)):
        with pytest.raises(ValueError, match=message):
            prior.log_mgf_derivative(a, t_value)
    with pytest.raises(ValueError, match=r"not computed at t = 0\.3"):
        mgfDerivative(1, prior, t=edge)


def test_a_point_beyond_float64_gives_nan():
    """``psi - 2 t`` overflows there."""
    assert np.isnan(_prior(1.0, 1.0, 1.0).log_mgf_derivative(1.0, -1.7e308))


# ==========================================================================
# Special cases
# ==========================================================================
def test_the_inverse_gaussian_prior_is_a_special_case():
    mu, lam = 1.3, 3.7
    general = _prior(-0.5, lam, lam / mu**2)
    special = MGFPrior.from_registry("inverse gaussian", {"mu": mu, "lam": lam})
    order = np.array([0.0, 0.5, 2.0, 90.5])[:, None]
    points = np.array([1e-3, 0.4, 1.3, 50.0])

    for form, args in (
        ("log_mgf_derivative", (order, np.array([-30.0, -0.2, 0.0, 1.0]))),
        ("cgf", (np.array([-30.0, 1.0]),)),
        ("logpdf_func", (points,)),
    ):
        np.testing.assert_allclose(
            getattr(general, form)(*args),
            getattr(special, form)(*args),
            rtol=1e-13,
            atol=1e-14,
        )
    posteriors = [MGFDerivative(each, [2, 0, 1]) for each in (general, special)]
    cdf = [post.post_cdf(points, log=False) for post in posteriors]
    np.testing.assert_allclose(*cdf, rtol=1e-10)


@pytest.mark.parametrize(("p", "omega"), [(-0.5, 2.0), (3.0, 0.1), (-8.0, 50.0)])
def test_the_mean_one_form(p, omega):
    """With the variance that the ratios of Bessel functions give."""
    first, second = kve(p + 1, omega) / kve(p, omega), kve(p + 2, omega) / kve(p, omega)
    frailty = _prior(p, omega / first, omega * first)

    moments = np.exp(frailty.log_mgf_derivative([0.0, 1.0, 2.0], 0.0))
    np.testing.assert_allclose(moments, [1.0, 1.0, second / first**2], rtol=1e-13)


# ==========================================================================
# The density, and the quantities that integrate it
# ==========================================================================
@pytest.mark.parametrize(
    ("p", "chi", "psi"),
    [(0.0, 0.3, 2.0), (2.5, 1e-200, 3.0), (-1e12, 2e12, 1.0), (3.0, 1e10, 1e10)],
)
def test_the_density_keeps_its_digits(p, chi, psi):
    """Within a few widths of its peak, and far from it."""
    height = math.hypot(p, math.sqrt(chi * psi))
    peak = (p + height) / psi if p >= 0.0 else chi / (height - p)
    width = min(1.0, 1.0 / math.sqrt(height))
    x = peak * np.exp(np.array([-30.0, -3 * width, 0.0, 0.8 * width, 1.0, 5.0]))
    with mp.workdps(45):
        log_scale = _log_integral(mp.mpf(p), mp.mpf(chi), mp.mpf(psi))
        expected = [
            float((p - 1) * mp.log(v) - (chi / v + psi * v) / 2 - log_scale)
            for v in map(mp.mpf, x)
        ]

    got = _prior(p, chi, psi).logpdf_func(x)

    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-9)


def test_the_symbolic_density_of_a_narrow_prior():
    """``chi / theta`` and ``psi theta`` are 1e8 here, and nearly cancel."""
    prior = _prior(1.2, 1e8, 1e8)
    x = 1.0003
    assert float(prior.pdf_sym.subs(theta, x)) == pytest.approx(
        prior.pdf_func(x), rel=1e-11
    )


def test_the_density_outside_its_support():
    prior = _prior(2.0, 1.0, 1.0)
    assert np.array_equal(prior.pdf_func(np.array([-1.0, 0.0, np.inf])), np.zeros(3))
    assert np.isnan(prior.logpdf_func(np.nan))


@pytest.mark.parametrize(
    ("p", "chi", "psi"),
    [
        (1.2, 0.5, 3.0),
        (-40.0, 90.0, 0.01),
        (0.0, 1e-280, 1e280),
        (0.5, 1e8, 1e8),
        (-1e8, 2e8, 3.0),
        (0.0, 1e14, 3e14),
    ],
)
def test_the_quadrature_agrees_with_the_closed_form(p, chi, psi):
    """`_exact` stands for both, at the origin and where the posterior would be."""
    prior = _prior(p, chi, psi)
    size = math.exp(_exact(1.0, 0.0, p, chi, psi))
    for order, t_value in ((0.0, 0.0), (1.5, 0.0), (4.0, -2.0 / size)):
        got, _ = expectationDeriv(order, prior, t_value)
        assert got == pytest.approx(
            _exact(order, t_value, p, chi, psi), rel=1e-13, abs=1e-9
        )


@pytest.mark.parametrize("method", ["auto", "numeric"])
def test_the_poisson_posterior_is_of_the_same_family(method):
    """Its hyperparameters are ``p + sum(y)``, ``chi`` and ``psi + 2 n scale``."""
    p, chi, psi = -1.3, 2.1, 0.8
    post = MGFDerivative(_prior(p, chi, psi), [3, 1, 4], scale=0.5, method=method)
    new_p, new_psi = p + 8, psi + 3.0
    exact = stats.geninvgauss(
        new_p, math.sqrt(chi * new_psi), scale=math.sqrt(chi / new_psi)
    )
    log_evidence = _exact(8.0, -1.5, p, chi, psi) + 8 * math.log(0.5) - math.log(6 * 24)

    assert post.evidence() == pytest.approx(log_evidence, abs=1e-10)
    assert post.post_raw_moment(1, log=False) == pytest.approx(exact.mean(), rel=1e-10)
    assert post.post_density(2.0) == pytest.approx(exact.logpdf(2.0), rel=1e-9)
    assert post.post_cdf(2.0, log=False) == pytest.approx(exact.cdf(2.0), rel=1e-8)
    updated = post.update([2], likelihood="poisson", scale=0.7)
    log_new = _exact(10.0, -2.2, p, chi, psi) - _exact(8.0, -1.5, p, chi, psi)
    assert updated.evidence() == pytest.approx(
        log_new + 2 * math.log(0.7) - math.log(2), abs=1e-10
    )


@pytest.mark.parametrize(
    ("method", "order"), [("symbolic", 2), ("bell", 2), ("jax", 2), ("scipy", 1.5)]
)
def test_a_method_that_differentiates_is_refused(method, order):
    refusal = (ValueError, NotImplementedError)
    with pytest.raises(refusal, match=f"'{NAME}' provides no .*method='auto'"):
        mgfDerivative(order, _prior(1.0, 1.0, 1.0), method=method, t=-1.0)


# ==========================================================================
# Hyperparameters
# ==========================================================================
@pytest.mark.parametrize(
    ("params", "message"),
    [
        ((1.0, math.nextafter(1e280, math.inf), 1e-280), "chi must lie between"),
        ((1.0, 1.0, math.nextafter(1e-280, 0.0)), "psi must lie between"),
        ((math.nextafter(-1e16, -math.inf), 1.0, 1.0), r"p must be at most 1e\+16"),
        ((0.0, 1e17, 1e17), r"sqrt\(chi \* psi\) must be at most 1e\+16"),
    ],
)
def test_an_extreme_hyperparameter_is_named(params, message):
    """The largest values that are accepted are in the tests above."""
    with pytest.raises(ValueError, match=f"'{NAME}': {message}"):
        _prior(*params)
