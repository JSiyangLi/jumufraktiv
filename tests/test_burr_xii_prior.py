"""The Burr XII prior, whose MGF is an integral of the density.

The references are closed forms at ``t = 0``, where a posterior is again a transformed
beta distribution, and integrals in ``log(theta)`` by the trapezoidal rule in mpmath at
``t < 0``. That rule converges geometrically for these integrands, which are analytic
and fall off at both ends.
"""

import math

import mpmath as mp
import numpy as np
import pytest

from jumufraktiv import MGFDerivative, MGFPrior, mgfDerivative


def _prior(c, k, scale):
    return MGFPrior.from_registry("burr xii", params={"c": c, "k": k, "scale": scale})


@mp.workdps(30)
def _log_derivative(order, t, c, k, scale):
    """``log E[theta^order exp(t theta)]`` at ``t < 0``, over ``log(theta / scale)``."""
    order, t, c, k, scale = (mp.mpf(v) for v in (order, t, c, k, scale))

    def exponent(z):
        bend = (k + 1) * mp.log1p(mp.exp(c * z))
        return (order + c) * z + t * scale * mp.exp(z) - bend

    def slope(z):
        return order + c + t * scale * mp.exp(z) - (k + 1) * c / (1 + mp.exp(-c * z))

    low, high = mp.mpf(-1), mp.mpf(1)
    while slope(low) < 0:
        low *= 2
    while slope(high) > 0:
        high *= 2
    for _ in range(110):
        middle = (low + high) / 2
        low, high = (middle, high) if slope(middle) > 0 else (low, middle)
    top, nearby = exponent(low), mp.mpf("1e-9")
    curvature = (slope(low - nearby) - slope(low + nearby)) / (2 * nearby)
    # The integrand is smooth over a length 1 / c, and over 1 where c < 1.
    step = min(1, 1 / c, 1 / mp.sqrt(curvature)) / 4

    total = mp.mpf(1)
    for direction in (-step, step):
        j = 1
        while (drop := exponent(low + j * direction) - top) > -45:
            total += mp.exp(drop)
            j += 1
    return top + mp.log(step * total * c * k) + order * mp.log(scale)


@mp.workdps(40)
def _log_moment(order, c, k, scale):
    """``log E[theta^order]``."""
    order, c, k, scale = (mp.mpf(v) for v in (order, c, k, scale))
    return order * mp.log(scale) + mp.log(k * mp.beta(k - order / c, 1 + order / c))


# ==========================================================================
# Derivatives of the MGF
# ==========================================================================
@pytest.mark.parametrize(
    ("c", "k", "scale"),
    [
        (0.1, 0.01, 3.0),
        (0.1, 1e4, 1e9),
        (1.0, 1.0, 1e-12),
        (2.5, 30.0, 0.7),
        (100.0, 0.01, 40.0),
        (100.0, 1e4, 1.3),
    ],
)
def test_the_derivatives_of_the_mgf(c, k, scale):
    orders = np.array([0.0, 0.3, 2.5, 7.0, 123.45, 1000.0])[:, None]
    t = -np.array([1e-6, 0.05, 10.0, 1e6]) / scale
    values, _ = mgfDerivative(orders, _prior(c, k, scale), t=t)
    expected = [
        [float(_log_derivative(a, x, c, k, scale)) for x in t] for a in orders[:, 0]
    ]
    # An absolute error of the logarithm is a relative one of the derivative. The
    # logarithm itself, up to 3e4 here, is rounded to a relative 1e-16.
    np.testing.assert_allclose(values, expected, rtol=1e-15, atol=1e-12)


@pytest.mark.parametrize(
    ("c", "k", "scale"),
    [(0.1, 1e4, 20.0), (0.8, 2.0, 1e-9), (3.0, 1.0, 5.0), (100, 9, 2)],
)
def test_the_derivatives_at_the_origin_are_the_moments(c, k, scale):
    prior = _prior(c, k, scale)
    orders = c * k * np.array([0.0, 0.05, 0.5, 0.9, 0.99, 0.998])
    values, _ = mgfDerivative(orders, prior, t=0.0)
    expected = [float(_log_moment(a, c, k, scale)) for a in orders]
    np.testing.assert_allclose(values, expected, rtol=1e-14, atol=1e-11)

    assert prior.max_finite_moment == c * k
    with pytest.raises(ValueError, match=r"'burr xii': E\[Theta\^.* does not exist"):
        mgfDerivative(c * k, prior, t=0.0)


def test_a_moment_carried_by_values_beyond_float64_is_refused():
    """All but a relative 1e-6 of it lies above the largest float64."""
    with pytest.raises(RuntimeError, match="did not converge"):
        mgfDerivative(2.0 * (1.0 - 1e-9), _prior(1.0, 2.0, 1.0), t=0.0)


def test_the_mgf_ends_at_the_origin():
    prior = _prior(5.0, 0.3, 1.7)
    assert prior.mgf(0.0) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match="'burr xii': its MGF is finite only"):
        prior.mgf(math.nextafter(0.0, 1.0))


@pytest.mark.parametrize("c", [1e-5, 1e6])
def test_a_density_that_float64_cannot_resolve_is_refused(c):
    """Just outside the limits, and accepted at them."""
    _prior(c, 1.0, 2.0)
    with pytest.raises(ValueError, match="'burr xii': c must be between"):
        _prior(math.nextafter(c, 0.0 if c < 1 else math.inf), 1.0, 2.0)


# ==========================================================================
# The density
# ==========================================================================
@pytest.mark.parametrize(
    ("c", "k", "scale"),
    [
        (100.0, 0.01, 1e-10),
        (0.05, 1e4, 1e200),
        (1.0, 3.0, 0.2),
        (1e6, 1e-9, 2.0),
        (3.0, 1e200, 1e60),
    ],
)
def test_the_log_density_keeps_its_digits(c, k, scale):
    """Also where ``(theta / scale)^c`` or ``theta / scale`` leaves float64."""
    points = np.array([1e-300, 1e-120, 1e-8, 0.3, 1.9999, 2.0001, 1e12, 1e300])
    with mp.workdps(60):
        ratio = [mp.mpf(x) / mp.mpf(scale) for x in points]
        expected = [
            mp.log(mp.mpf(c) * mp.mpf(k) / mp.mpf(scale))
            + (mp.mpf(c) - 1) * mp.log(r)
            - (mp.mpf(k) + 1) * mp.log1p(r ** mp.mpf(c))
            for r in ratio
        ]
    # The exponential of a logarithm of several hundred loses three digits.
    np.testing.assert_allclose(
        _prior(c, k, scale).logpdf_func(points),
        [float(v) for v in expected],
        rtol=1e-13,
    )


def test_the_density_at_the_ends_of_the_support():
    for c, at_zero in ((0.6, math.inf), (1.0, 1.5), (1.6, 0.0)):
        prior = _prior(c, 3.0, 2.0)
        assert prior.pdf_func(0.0) == pytest.approx(at_zero)
        assert math.isnan(prior.logpdf_func(math.nan))
        assert np.all(prior.pdf_func(np.array([-1.0, np.inf])) == 0.0)


# ==========================================================================
# Mean one
# ==========================================================================
@pytest.mark.parametrize(("c", "k"), [(0.5, 9.0), (3.0, 1.0), (40.0, 0.2)])
def test_the_frailty_has_mean_one(c, k):
    with mp.workdps(30):
        shape, tail = mp.mpf(c), mp.mpf(k)
        scale = 1 / (tail * mp.beta(tail - 1 / shape, 1 + 1 / shape))
        second = scale**2 * tail * mp.beta(tail - 2 / shape, 1 + 2 / shape)
    moments = mgfDerivative(
        np.array([1, 2]), _prior(c, k, float(scale)), t=0.0, log=False
    )
    np.testing.assert_allclose(moments, [1.0, float(second)], rtol=1e-11)


# ==========================================================================
# Posteriors
# ==========================================================================
POSTERIOR_CASES = [(0.4, 20.0, 3.0), (2.5, 3.0, 0.8), (30.0, 0.4, 1e6)]


def _central(raw):
    """Central moments of order 2 to 4 from the raw ones of order 0 to 4."""
    return {
        n: float(
            sum(mp.binomial(n, j) * raw[j] * (-raw[1]) ** (n - j) for j in range(n + 1))
        )
        for n in (2, 3, 4)
    }


@pytest.mark.parametrize(("c", "k", "scale"), POSTERIOR_CASES)
def test_the_posterior_at_zero_exposure(c, k, scale):
    """Two half-normal zeros give ``a = 1`` and ``b = 0``.

    The posterior is ``theta p(theta)`` over the mean, and ``X / (1 + X)`` with
    ``X = (theta / scale)^c`` has a Beta(1 + 1 / c, k - 1 / c) distribution.
    """
    post = MGFDerivative(_prior(c, k, scale), [0.0, 0.0], "halfnormal")

    @mp.workdps(40)
    def tail(x, upper):
        shapes = (1 + 1 / mp.mpf(c), mp.mpf(k) - 1 / mp.mpf(c))
        power = (mp.mpf(x) / mp.mpf(scale)) ** mp.mpf(c)
        if upper:
            args = (*shapes[::-1], 0, 1 / (1 + power))
        else:
            args = (*shapes, 0, power / (1 + power))
        return float(mp.betainc(*args, regularized=True))

    def moment(q):
        return mp.exp(_log_moment(1 + q, c, k, scale) - _log_moment(1, c, k, scale))

    evidence = math.log(2 / math.pi) + float(_log_moment(1, c, k, scale))
    assert post.evidence() == pytest.approx(evidence, abs=1e-12)

    points = scale * np.array([0.01, 0.3, 1.0, 3.0, 50.0])
    cdf = [tail(x, upper=False) for x in points]
    np.testing.assert_allclose(post.post_cdf(points, log=False), cdf, rtol=1e-11)

    low, high = np.array([1e-8, 0.05, 0.5]), np.array([0.97, 1 - 2.0**-20])
    np.testing.assert_allclose(
        [tail(x, upper=False) for x in post.post_quantile(low)], low, rtol=1e-9
    )
    np.testing.assert_allclose(
        [tail(x, upper=True) for x in post.post_quantile(high)], 1 - high, rtol=1e-9
    )
    lower, upper = post.post_interval(0.9)
    assert tail(lower, upper=False) == pytest.approx(0.05, rel=1e-9)
    assert tail(upper, upper=True) == pytest.approx(0.05, rel=1e-9)
    draws = post.post_sample(3, rng=np.random.default_rng(5))
    np.testing.assert_allclose(
        [tail(x, upper=False) for x in draws],
        np.random.default_rng(5).random(3),
        rtol=1e-9,
    )

    # The tail index of the posterior is c k - 1, which is above 4 in every case.
    orders = np.array([0.5, 1.0, 4.0])
    np.testing.assert_allclose(
        post.post_raw_moment(orders, log=False),
        [float(moment(q)) for q in orders],
        rtol=1e-11,
    )
    central = post.post_central_moment([2, 3, 4], log=False)
    assert central == pytest.approx(_central([moment(j) for j in range(5)]), rel=1e-9)

    with (
        pytest.raises(ValueError, match="does not exist"),
        pytest.warns(RuntimeWarning),
    ):
        post.post_raw_moment(c * k - 1)


@pytest.mark.parametrize(("c", "k", "scale"), POSTERIOR_CASES)
@pytest.mark.parametrize("start", ["exposed", "unexposed"])
def test_the_posterior_after_an_exposure(c, k, scale, start):
    """The same counts, on their own and as an update of the zeros above."""
    prior, rate = _prior(c, k, scale), 0.6 / scale
    if start == "unexposed":
        first = MGFDerivative(prior, [0.0, 0.0], "halfnormal")
        post, order = first.update([2, 0], likelihood="poisson", scale=rate), 3
        before = _log_moment(1, c, k, scale)
    else:
        post, order = MGFDerivative(prior, [2, 0], "poisson", scale=rate), 2
        before = 0
    norm = _log_derivative(order, -2 * rate, c, k, scale)

    def expectation(q=0.0, shift=0.0):
        value = _log_derivative(order + q, shift - 2 * rate, c, k, scale)
        return mp.exp(value - norm)

    evidence = math.log(rate**2 / 2) + float(norm - before)
    assert post.evidence() == pytest.approx(evidence, abs=1e-11)

    raw = [expectation(q=j) for j in range(5)]
    np.testing.assert_allclose(
        post.post_raw_moment(np.arange(5), log=False),
        [float(m) for m in raw],
        rtol=1e-11,
    )
    central = post.post_central_moment([2, 3, 4], log=False)
    assert central == pytest.approx(_central(raw), rel=1e-9)

    shifts = np.array([-5.0, 1.9]) * rate
    np.testing.assert_allclose(
        post.post_mgf(shifts, log=False),
        [float(expectation(shift=x)) for x in shifts],
        rtol=1e-11,
    )
    predictive = [
        float(expectation(q=y, shift=-rate) * mp.mpf(rate) ** y / math.factorial(y))
        for y in (0, 3)
    ]
    np.testing.assert_allclose(
        post.post_predictive([0, 3], log=False), predictive, rtol=1e-11
    )
