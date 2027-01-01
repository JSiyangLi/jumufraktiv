"""The tempered stable prior against convergent series and closed forms in mpmath.

The derivatives of whole order are finite sums of positive terms. The fractional ones
and the density are convergent series, which cancel and are summed with enough digits.
Where a series cancels too much, the reference is an inverse Laplace transform.
`test_closed_form_derivatives.py` and the other tests that run over the registry use
the density at index 1/3, a Bessel function.
"""

import functools
import math

import mpmath as mp
import numpy as np
import pytest

from jumufraktiv import MGFPrior, mgfDerivative
from jumufraktiv.MGFdictionary.temperedStableMGF import _density_table
from jumufraktiv.numeric_expectation import expectationDeriv

NAME = "tempered stable"


def _prior(alpha, lam, delta):
    return MGFPrior.from_registry(
        NAME, params={"alpha": alpha, "lam": lam, "delta": delta}
    )


# ==========================================================================
# References
# ==========================================================================
@functools.cache
def _faa_di_bruno(order, alpha):
    """The numbers ``G_k`` in ``sum_k G_k c**k``, for a whole order.

    That sum is ``s**order exp(c)`` times the derivative of ``exp(-delta s**alpha)``
    of this order, up to its sign, with ``c = delta s**alpha``. It is the complete
    Bell polynomial of the derivatives of the exponent.
    """
    alpha, row = mp.mpf(alpha), [mp.mpf(1)]
    for n in range(order):
        row = [
            (n - alpha * k) * same + alpha * before
            for k, (same, before) in enumerate(
                zip([*row, mp.mpf(0)], [mp.mpf(0), *row], strict=True)
            )
        ]
    return row


def _sum_until_negligible(term):
    """The sum of ``term(k)`` over ``k = 0, 1, ...`` and its largest term."""
    total, largest, small, k = mp.mpf(0), mp.mpf(0), 0, 0
    while small < 5:
        value = term(k)
        total += value
        largest = max(largest, abs(value))
        small = small + 1 if abs(value) <= largest * mp.eps else 0
        k += 1
    return total, largest


def _with_enough_digits(series):
    """``log`` of a cancelling sum, from ``series() = (total, largest term)``."""
    for digits in (50, 100, 200, 400, 800):
        with mp.workdps(digits):
            total, largest = series()
            if total > largest * mp.mpf(10) ** (25 - digits):
                return mp.log(total)
    raise AssertionError("the reference needs more digits")


def _log_scaled_derivative(order, c, alpha):
    """``log(s**order |d^order/ds^order exp(-delta s**alpha)|)``, by two series.

    The first expands the exponential in powers of `c` and differentiates each power
    of `s`. The second is the expansion of ``E[Y**order exp(-Y)]`` in moments. Both
    are needed, because neither function alone is the derivative with lower terminal
    minus infinity.
    """
    order, c, alpha = mp.mpf(order), mp.mpf(c), mp.mpf(alpha)

    def powers(k):
        if k == 0:
            return mp.mpf(0)
        gammas = mp.gammaprod([order - alpha * k], [-alpha * k, k + 1])
        return (-c) ** k * gammas

    def moments(k):
        r = order + k
        gammas = mp.gammaprod([1 - r / alpha], [1 - r, k + 1])
        return (-1) ** k * c ** (r / alpha) * gammas

    def series():
        parts = [_sum_until_negligible(term) for term in (powers, moments)]
        return sum(part[0] for part in parts), max(part[1] for part in parts)

    return _with_enough_digits(series)


@mp.workdps(40)
def _exact(order, t_value, alpha, lam, delta):
    """``log D^order M(t)``."""
    s = mp.mpf(lam) - mp.mpf(t_value)
    c = delta * s ** mp.mpf(alpha)
    log_m = mp.mpf(delta) * mp.mpf(lam) ** mp.mpf(alpha) - c
    if order == 0:
        return float(log_m)
    if order == round(order):
        total = mp.log(mp.polyval(_faa_di_bruno(round(order), alpha)[::-1], c))
    else:
        total = _log_scaled_derivative(order, c, alpha) + c
    return float(log_m + total - order * mp.log(s))


def _exact_logpdf(theta, alpha, lam, delta):
    """The series of the stable density in powers of ``theta**(-alpha)``, tilted."""
    theta, alpha, lam, delta = map(mp.mpf, (theta, alpha, lam, delta))

    def term(k):
        k = k + 1
        size = mp.gammaprod([1 + alpha * k], [k + 1]) * (delta * theta**-alpha) ** k
        return -((-1) ** k) * size * mp.sinpi(alpha * k)

    log_series = _with_enough_digits(lambda: _sum_until_negligible(term))
    with mp.workdps(40):
        tilt = delta * lam**alpha - lam * theta
        return float(log_series - mp.log(mp.pi * theta) + tilt)


def _log_contour_integral(exponent, saddle, curvature):
    """``log`` of ``1 / (2 pi i)`` times the integral of ``exp(exponent(z))``.

    The contour crosses the real axis at the minimum `saddle` of the exponent, whose
    second derivative there is `curvature`, and bends to the left.
    """
    top, width = exponent(saddle), min(saddle, 1 / mp.sqrt(curvature))
    total, step = mp.mpf(0.5), mp.mpf(0.08)
    for k in range(1, 1000):
        u = k * step
        z = saddle + width * (1j * mp.sinh(u) - 0.3 * (mp.cosh(u) - 1))
        slope = mp.cosh(u) + 0.3j * mp.sinh(u)
        value = mp.exp(exponent(z) - top) * slope
        total += value.real
        if abs(value) < 1e-30:
            return top + mp.log(total * step * width / mp.pi)
    raise AssertionError("the reference needs more nodes")


@mp.workdps(40)
def _exact_logpdf_inverted(theta, alpha, lam, delta):
    """The inverse Laplace transform of the stable density, tilted.

    It is for small `theta`, where the series cancels too much.
    """
    theta, alpha, lam, delta = map(mp.mpf, (theta, alpha, lam, delta))
    saddle = (alpha * delta / theta) ** (1 / (1 - alpha))
    stable = _log_contour_integral(
        lambda s: theta * s - delta * s**alpha,
        saddle,
        (1 - alpha) * theta / saddle,
    )
    return float(stable + delta * lam**alpha - lam * theta)


def _log_bessel(order, z):
    """``log K_order(z)``, by the trapezoidal rule on ``exp(order u - z cosh(u))``.

    It converges geometrically, because the integrand is analytic. ``mp.besselk`` takes
    up to 20 seconds for the arguments of this file.
    """
    peak = mp.asinh(order / z)
    step = min(mp.mpf(1), 1 / mp.sqrt(mp.hypot(order, z))) / 5
    top, total = order * peak - z * mp.cosh(peak), mp.mpf(1)
    for direction in (-1, 1):
        for k in range(1, 10000):
            u = peak + direction * k * step
            drop = order * u - z * mp.cosh(u) - top
            total += mp.exp(drop)
            if drop < -60:
                break
    return top + mp.log(step * total / 2)


# ==========================================================================
# The MGF and its derivatives
# ==========================================================================
#: Hyperparameters, and distances ``lam - t`` in units of ``lam``.
CASES = [
    (0.01, 1.0, 0.3, [1e-12, 0.4, 1.0, 30.0, 1e9]),
    (0.37, 2.6, 1.3, [1e-9, 0.4, 1.0, 1e3, 1e9]),
    (0.37, 1e-90, 1e33, [1e-9, 1.0 + 1e-9, 50.0]),
    (0.8, 1e4, 1e-6, [1e-3, 1.0, 70.0, 1e7]),
    (0.99, 0.7, 5e-3, [1e-12, 1.0, 2e3, 1e8]),
    (0.99, 3.0, 50.0, [1e-5, 0.1, 1.0 + 1e-9, 1.9]),
    (0.99, 1.0, 1e-250, [1.0, 1e9]),
]


@pytest.mark.parametrize(("alpha", "lam", "delta", "distances"), CASES)
@pytest.mark.parametrize("order", [0, 1, 2, 40, 300])
def test_whole_orders_are_a_finite_sum(alpha, lam, delta, distances, order):
    points = lam - lam * np.array(distances)

    got = _prior(alpha, lam, delta).log_mgf_derivative(order, points)

    exact = [_exact(order, x, alpha, lam, delta) for x in points]
    np.testing.assert_allclose(got, exact, rtol=5e-15, atol=1e-12)


def test_order_one_thousand():
    alpha, lam, delta = 0.9, 1.1, 2.0
    points = np.array([1.0, -3.0, -2e3, -1e7])

    got = _prior(alpha, lam, delta).log_mgf_derivative(1000, points)

    exact = [_exact(1000, x, alpha, lam, delta) for x in points]
    np.testing.assert_allclose(got, exact, rtol=5e-15, atol=1e-11)


@pytest.mark.parametrize(("alpha", "lam", "delta", "distances"), CASES)
@pytest.mark.parametrize("order", [0.004, 0.371, 2.5, 60.25, 1000.3])
def test_fractional_orders_are_two_series(alpha, lam, delta, distances, order):
    points = lam - lam * np.array(distances)
    points = points[delta * (lam - points) ** alpha < 60.0]  # The series cancel above.

    got = _prior(alpha, lam, delta).log_mgf_derivative(order, points)

    exact = [_exact(order, x, alpha, lam, delta) for x in points]
    np.testing.assert_allclose(got, exact, rtol=5e-15, atol=1e-12)


@pytest.mark.parametrize("c", [1e-6, 0.8, 45.0, 1e3, 3e6, 0.999e7])
def test_the_inverse_gaussian_prior_is_a_special_case(c):
    """At ``alpha = 1/2``, by its density and by Bessel functions of the order."""
    lam = 1.7
    delta = c / math.sqrt(lam)
    prior = _prior(0.5, lam, delta)
    mu, shape = delta / (2.0 * math.sqrt(lam)), delta**2 / 2.0
    order = np.array([0.3, 1.0, 17.6, 1000.0, 10572.0])[:, None]
    points = lam - lam * np.array([1e-3, 1.0, 2.0, 900.0])
    x = mu * np.exp(np.array([-3.0, -1.0, 0.0, 0.5, 2.0]) * min(1.0, 1.0 / c**0.5))

    with mp.workdps(40):
        d, rate = mp.mpf(delta), mp.mpf(lam)

        def derivative(a, t_value):
            s = rate - mp.mpf(t_value)
            z = d * mp.sqrt(s)
            ratio = _log_bessel(a - mp.mpf(0.5), z) - _log_bessel(mp.mpf(0.5), z)
            return float(d * mp.sqrt(rate) - z + a * mp.log(z / (2 * s)) + ratio)

        def logpdf(value):
            square = (value - mu) ** 2 * shape / (2 * mp.mpf(mu) ** 2 * value)
            return float(mp.log(shape / (2 * mp.pi * value**3)) / 2 - square)

        exact = [[derivative(mp.mpf(a), v) for v in points] for a in order[:, 0]]
        density = [logpdf(mp.mpf(v)) for v in x]

    # One point at a time, because a point that needs more steps of Newton's method
    # gives them to the whole array.
    got = np.vectorize(prior.log_mgf_derivative)(order, points)
    np.testing.assert_allclose(got, exact, rtol=5e-15, atol=1e-11)
    np.testing.assert_allclose(prior.logpdf_func(x), density, rtol=1e-14, atol=1e-10)


@mp.workdps(40)
def test_a_large_order_and_a_large_scale():
    """``theta**order`` is an inverse Laplace transform, which gives the reference."""
    order, t_value, alpha, lam, delta = 1155881, -28.7, 0.85, 1.0, 9e6
    index, s = mp.mpf(alpha), lam - mp.mpf(t_value)
    c = delta * s**index

    def slope(w):
        return c * index * (1 - w) ** (index - 1) - (order + 1) / w

    saddle = mp.findroot(slope, (0.001, 0.1), solver="anderson")
    exact = _log_contour_integral(
        lambda w: -c * (1 - w) ** index - (order + 1) * mp.log(w),
        saddle,
        mp.diff(slope, saddle),
    )
    exact += delta + mp.loggamma(order + 1) - order * mp.log(s)

    got = _prior(alpha, lam, delta).log_mgf_derivative(order, t_value)

    assert got == pytest.approx(float(exact), rel=5e-15)


def test_the_end_of_the_domain():
    """``D^a M(lam)`` is a moment of the Lévy distribution at ``alpha = 1/2``."""
    lam, delta = 1.7, 0.9
    prior = _prior(0.5, lam, delta)
    order = np.array([0.0, 0.2, 0.499])
    levy = [
        math.gamma(0.5 - a) / math.gamma(0.5) * (delta / 2) ** (2 * a) for a in order
    ]
    expected = delta * math.sqrt(lam) + np.log(levy)

    got = prior.log_mgf_derivative(order, lam)

    np.testing.assert_allclose(got, expected, rtol=1e-13)
    assert prior.cgf(lam) == pytest.approx(expected[0], rel=1e-15)
    with pytest.raises(ValueError, match=r"every order a >= alpha = 0\.5"):
        prior.log_mgf_derivative(0.5, lam)
    with pytest.raises(ValueError, match="finite only for t <= lam"):
        prior.log_mgf_derivative(0.0, math.nextafter(lam, 2.0))
    with pytest.raises(ValueError, match=r"finite only for t <= 1\.7"):
        mgfDerivative(1, prior, t=lam)
    below = math.nextafter(lam, 0.0)
    assert mgfDerivative(1, prior, t=below)[0] == pytest.approx(
        _exact(1, below, 0.5, lam, delta), rel=1e-14
    )


def test_an_order_without_correct_digits_gives_nan():
    """``log Γ(1e13)`` rounds by more than 1e-2. A nan order stays nan."""
    got = _prior(0.4, 1.0, 1.0).log_mgf_derivative([1e13, np.nan], -1.0)
    np.testing.assert_array_equal(got, np.nan)


@pytest.mark.parametrize(("alpha", "lam"), [(0.02, 0.3), (0.6, 4.0), (0.99, 11.0)])
def test_the_mean_one_form(alpha, lam):
    frailty = _prior(alpha, lam, lam ** (1.0 - alpha) / alpha)

    moments = np.exp(frailty.log_mgf_derivative([0.0, 1.0, 2.0], 0.0))

    expected = [1.0, 1.0, 1.0 + (1.0 - alpha) / lam]
    np.testing.assert_allclose(moments, expected, rtol=1e-13)
    # `log M(t)` keeps its digits where it is small.
    assert frailty.cgf(-1e-13) == pytest.approx(-1e-13, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    ("method", "order"), [("symbolic", 4), ("bell", 9), ("jax", 5), ("scipy", 2.613)]
)
def test_the_methods_that_differentiate(method, order):
    params = (0.45, 1.6, 2.2)
    got, _ = mgfDerivative(order, _prior(*params), method=method, t=-0.7)
    assert got == pytest.approx(_exact(order, -0.7, *params), rel=1e-10)


# ==========================================================================
# The density, and the integrals over it
# ==========================================================================
@pytest.mark.parametrize("alpha", [0.01, 0.2, 0.55, 0.9, 0.99])
def test_the_density(alpha):
    """On every piece of the table and beyond both of its ends."""
    # The points span 480 decades at index 0.01, and the larger scale centres them.
    lam, delta = (1e-250, 55.0) if alpha == 0.01 else (1.3, 0.8)
    slope = alpha / (1.0 - alpha)
    edges, _ = _density_table(alpha)
    log_w = np.concatenate(
        [
            edges[0] - slope * np.array([20.0, 1.0]),
            0.5 * (edges[1:] + edges[:-1]),
            edges[-1:] + 1.0,
        ]
    )
    # W is (1 - alpha) (theta / m)**(-slope), with m = alpha delta**(1 / alpha).
    log_m = math.log(alpha) + math.log(delta) / alpha
    x = np.exp(log_m + (math.log1p(-alpha) - log_w) / slope)

    got = _prior(alpha, lam, delta).logpdf_func(x)

    exact = [
        (_exact_logpdf_inverted if alpha * math.exp(w) > 10.0 else _exact_logpdf)(
            v, alpha, lam, delta
        )
        for v, w in zip(x, log_w, strict=True)
    ]
    # One rounding of theta moves log W by 99 roundings at the largest index.
    np.testing.assert_allclose(got, exact, rtol=1e-14, atol=1e-11)


def test_the_density_outside_its_support():
    prior = _prior(0.3, 1.0, 1.0)
    points = np.array([-1.0, 0.0, 1e-300, np.inf])
    np.testing.assert_array_equal(prior.pdf_func(points), 0.0)
    assert np.isnan(prior.logpdf_func(np.nan))


@pytest.mark.parametrize(
    ("alpha", "lam", "delta"),
    [
        (0.01, 1.0, 0.999e7),
        (0.99, 1.0, 0.999e7),
        (0.01, 1.0, 0.1),
        (0.01, 1e-250, 1e3),
        (0.6, 1e270, 1e-165),
        (0.99, 2.0, 1e-250),
    ],
)
def test_the_quadrature_at_the_ends_of_the_accepted_range(alpha, lam, delta):
    prior = _prior(alpha, lam, delta)
    for order, t_value in ((0, 0.0), (1, 0.0), (3, -lam)):
        got, _ = expectationDeriv(order, prior, t_value)
        exact = _exact(order, t_value, alpha, lam, delta)
        assert got == pytest.approx(exact, rel=1e-14, abs=2e-11)


def test_an_integrand_with_two_modes():
    """A narrow mode at the mean of the tilted density, and a wide one above it."""
    alpha, lam, delta = 0.99, 1.0, 1e-3
    s = (6.0 / delta) ** (1.0 / alpha)  # The narrow mode is near 6 / s.
    prior = _prior(alpha, lam, delta)
    for order in (14, 17, 18, 20):
        got, _ = expectationDeriv(order, prior, lam - s)
        exact = _exact(order, lam - s, alpha, lam, delta)
        assert got == pytest.approx(exact, rel=1e-13, abs=1e-10)


# ==========================================================================
# Hyperparameters
# ==========================================================================
@pytest.mark.parametrize(
    ("params", "message"),
    [
        ((math.nextafter(0.01, 0.0), 1.0, 1.0), r"alpha must lie between 0\.01 and"),
        ((math.nextafter(0.99, 1.0), 1.0, 1.0), r"alpha must lie between 0\.01 and"),
        ((0.5, 4.0, 5.0001e6), r"delta \* lam\*\*alpha must lie between"),
        ((0.99, 1.0, 0.99e-280), r"delta \* lam\*\*alpha must lie between"),
        ((0.01, 1.0, 0.09), "the density for alpha = 0.01"),
        ((0.5, 1e-279, 1e5), "the density for alpha = 0.5"),
    ],
)
def test_an_extreme_hyperparameter_is_named(params, message):
    with pytest.raises(ValueError, match=f"'{NAME}': {message}"):
        _prior(*params)
