"""The beta-prime prior against Tricomi's function and beta functions in mpmath.

A posterior at ``b(y) = 0`` is again a beta-prime distribution, with shapes
``a + a(y)`` and ``b - a(y)``, so all its quantities have closed forms.
"""

import math

import mpmath as mp
import numpy as np
import pytest

from jumufraktiv import MGFDerivative, MGFPrior, mgfDerivative


def _prior(a, b, **scale):
    return MGFPrior.from_registry("beta prime", params={"a": a, "b": b, **scale})


def _tricomi(order, t, a, b, scale=1.0):
    """``log D^order M(t)`` for ``t < 0``, as an ``mpf``."""
    q, t, a, b, scale = (mp.mpf(v) for v in (order, t, a, b, scale))
    return (
        q * mp.log(scale)
        + mp.loggamma(a + q)
        + mp.loggamma(a + b)
        - mp.loggamma(a)
        - mp.loggamma(b)
        + mp.log(mp.hyperu(a + q, 1 + q - b, -scale * t))
    )


def _central(raw):
    """Central moments 2 to 4 from raw moments 0 to 4."""
    return {
        k: float(
            sum(mp.binomial(k, j) * raw[j] * (-raw[1]) ** (k - j) for j in range(k + 1))
        )
        for k in (2, 3, 4)
    }


# ==========================================================================
# Derivatives of the MGF
# ==========================================================================
ORDERS = np.array([0.0, 0.3, 2.5, 7.0, 123.45, 1000.0])


@pytest.mark.parametrize(
    ("a", "b", "scale", "unresolved"),
    [
        (0.5, 1.5, 1.0, 0),
        (2.0, 2.5, 0.75, 1),
        (5.0, 10.0, 1.8, 0),
        (0.01, 0.3, 1e12, 6),
        (1e-3, 1e4, 1e-7, 4),
        (3e3, 40.0, 0.013, 0),
        (1e10, 1e10, 1.0, 0),
    ],
)
def test_the_derivatives_of_the_mgf(a, b, scale, unresolved):
    """By the declared function, and by `auto` where that gives ``nan``.

    It does so at `unresolved` of the points, which are at order 0 with a small `a`,
    or at an order next to `b` with a small ``-t * scale``.
    """
    prior = _prior(a, b, scale=scale)
    # mpmath has no value of Tricomi's function for the last prior at -1e6.
    points = -np.array([1e-6, 0.05, 10.0] + [1e6] * (a < 1e9)) / scale
    with mp.workdps(30):
        exact = [[float(_tricomi(q, t, a, b, scale)) for t in points] for q in ORDERS]

    declared = prior.log_mgf_derivative(ORDERS[:, None], points)
    missing = np.isnan(declared)
    values, _ = mgfDerivative(ORDERS[:, None], prior, t=points)

    # An absolute error of the logarithm is a relative one of the derivative.
    assert np.sum(missing) == unresolved
    np.testing.assert_array_equal(values[~missing], declared[~missing])
    np.testing.assert_allclose(values, exact, rtol=2e-15, atol=1e-11)


@pytest.mark.parametrize(
    ("a", "b", "order", "t"),
    [
        (2.0, 3.0, 3.0, -3.6586425575370386e-09),
        (5.0, 10.0, 10.0, -9.786721683521923e-09),
        (0.01, 0.3, 0.0, -2.385298771307821),
    ],
)
def test_two_poor_sums_that_agree_by_chance_are_not_accepted(a, b, order, t):
    """The sums over all nodes and over every second one agree here, 1e-2 off."""
    values, _ = mgfDerivative(order, _prior(a, b), t=t)
    with mp.workdps(40):
        exact = float(_tricomi(order, t, a, b))
    assert np.isnan(_prior(a, b).log_mgf_derivative(order, t))
    assert values == pytest.approx(exact, abs=1e-10)


def test_a_small_tail_index_with_little_exposure():
    """The integrand is almost flat in ``log(theta)`` over a factor of 1e11."""
    got = _prior(67.0, 0.0014).log_mgf_derivative(0.15, -1.3e-12)
    with mp.workdps(40):
        exact = float(_tricomi(0.15, -1.3e-12, 67.0, 0.0014))
    assert got == pytest.approx(exact, abs=1e-12)


def test_orders_and_points_broadcast_across_blocks():
    prior = _prior(1.3, 2.9)
    orders, points = np.arange(3.0)[:, None], -np.linspace(0.2, 9.0, 700)
    values = prior.log_mgf_derivative(orders, points)

    assert values.shape == (3, 700)
    for i, j in ((0, 0), (0, 255), (0, 256), (2, 699)):
        alone = prior.log_mgf_derivative(orders[i, 0], points[j])
        assert isinstance(alone, float)
        assert values[i, j] == pytest.approx(alone, abs=1e-14)
    assert prior.log_mgf_derivative([], -1.0).shape == (0,)


def test_a_product_outside_the_range_of_float64_is_left_out():
    """``-t * scale`` is subnormal, zero or infinite, and its digits are lost."""
    for scale, t in ((1e-200, -1e-121), (1e-200, -1e-200), (1e200, -1e200)):
        assert np.isnan(_prior(2.0, 3.0, scale=scale).log_mgf_derivative(1.0, t))


def test_the_moments():
    """``E[theta^q] = scale^q B(a + q, b - q) / B(a, b)`` for ``q < b``."""
    for a, b, scale in ((2.0, 3.5, 0.7), (1e-3, 0.2, 5.0), (2e7, 1e8, 3.0)):
        prior = _prior(a, b, scale=scale)
        q = np.array([0.0, 0.3 * b, 0.999 * b, math.nextafter(b, 0.0)])
        if b > 1e3:
            q = np.array([0.0, 0.5, 2.0, 1000.0])
        with mp.workdps(40):
            exact = [
                float(
                    mp.mpf(x) * mp.log(scale)
                    + mp.log(mp.beta(a + mp.mpf(x), b - mp.mpf(x)) / mp.beta(a, b))
                )
                for x in q
            ]
        np.testing.assert_allclose(
            prior.log_mgf_derivative(q, 0.0), exact, rtol=1e-15, atol=2e-12
        )
        assert prior.mgf(0.0) == pytest.approx(1.0, abs=1e-12)


def test_the_moment_of_order_b_is_refused():
    prior = _prior(2.0, 3.5)
    with pytest.raises(ValueError, match=r"diverges for a >= b = 3\.5"):
        prior.log_mgf_derivative(3.5, 0.0)
    with pytest.raises(ValueError, match=r"finite only for orders below 3\.5"):
        mgfDerivative(3.5, prior, t=0.0)


# ==========================================================================
# Posteriors
# ==========================================================================
@pytest.mark.parametrize(
    ("a", "b", "count", "exposure"),
    [(0.5, 1.5, 0, 0.01), (0.7, 1.6, 3, 40.0), (2.0, 4.0, 41, 30.0), (5, 10, 300, 90)],
)
def test_the_posterior_of_an_event_rate(a, b, count, exposure):
    """A count with a known exposure, under a prior with mean one."""
    scale = (b - 1) / a
    post = MGFDerivative(_prior(a, b, scale=scale), [count], scale=exposure)
    levels = np.array([1e-4, 0.05, 0.5, 0.975])
    quantiles = post.post_quantile(levels)

    with mp.workdps(40):
        log_raw = [_tricomi(count + k, -exposure, a, b, scale) for k in range(5)]
        evidence = log_raw[0] + count * mp.log(exposure) - mp.loggamma(count + 1)
        raw = [mp.exp(v - log_raw[0]) for v in log_raw]
        central = _central(raw)
        more = _tricomi(count + 2, -exposure - 1.7, a, b, scale) - log_raw[0]
        predictive = more + 2 * mp.log(mp.mpf(1.7)) - mp.log(2)

        def mass(low, high):
            """The integral over ``log(theta)``, relative to the whole."""
            return mp.quad(
                lambda y: mp.exp(
                    (a + count) * (y - mp.log(scale))
                    - (a + b) * mp.log1p(mp.exp(y) / scale)
                    - exposure * mp.exp(y)
                    + count * mp.log(scale)
                    - log_raw[0]
                ),
                mp.linspace(low, high, 12),
            ) / mp.beta(a, b)

        ends = [mp.log(quantiles[0]) - 100 / mp.mpf(a + count)]
        ends += [mp.log(x) for x in quantiles]
        cdf = [float(mass(ends[0], end)) for end in ends[1:]]

    assert post.derivative_route == "analytic"
    assert post.evidence() == pytest.approx(float(evidence), abs=1e-11)
    assert post.post_predictive(2, scale=1.7) == pytest.approx(
        float(predictive), abs=1e-11
    )
    np.testing.assert_allclose(cdf, levels, rtol=1e-9)
    got = post.post_central_moment([2, 3, 4], log=False)
    assert got == pytest.approx(central, rel=1e-9)


def test_the_posterior_without_exposure():
    """Three half-normal observations of 0, so ``a(y) = 3/2`` and ``b(y) = 0``."""
    a, b, scale = 2.0, 6.1, 0.8
    post = MGFDerivative(_prior(a, b, scale=scale), [0.0] * 3, "halfnormal")
    with mp.workdps(40):
        shape, tail = mp.mpf(a) + 1.5, mp.mpf(b) - 1.5
        whole = mp.beta(shape, tail)

        def moment(q):
            return mp.mpf(scale) ** q * mp.beta(shape + q, tail - q) / whole

        def cdf(x):
            ratio = mp.mpf(x) / scale
            return mp.betainc(shape, tail, 0, ratio / (1 + ratio), regularized=True)

        evidence = 1.5 * mp.log(2 * mp.mpf(scale) / mp.pi) + mp.log(
            whole / mp.beta(a, b)
        )
        assert post.evidence() == pytest.approx(float(evidence), abs=1e-12)
        orders = [0.5, 1.0, 3.9]
        np.testing.assert_allclose(
            post.post_raw_moment(orders, log=False),
            [float(moment(mp.mpf(q))) for q in orders],
            rtol=1e-11,
        )
        got = post.post_central_moment([2, 3, 4], log=False)
        assert got == pytest.approx(_central([moment(k) for k in range(5)]), rel=1e-9)

        points = np.array([1e-5, 0.1, 1.0, 30.0, 1e4])
        np.testing.assert_allclose(
            post.post_cdf(points, log=False),
            [float(cdf(x)) for x in points],
            rtol=1e-10,
        )
        levels = np.array([1e-6, 0.5, 1 - 1e-6])
        np.testing.assert_allclose(
            [float(cdf(x)) for x in post.post_quantile(levels)], levels, rtol=1e-10
        )
    with pytest.raises(ValueError, match="finite only for orders below"):
        post.post_raw_moment(4.6)


# ==========================================================================
# Mean one
# ==========================================================================
def test_the_frailty_has_mean_one():
    """Its variance is ``(a + b - 1) / (a (b - 2))``, and infinite for ``b <= 2``."""
    for a, b in ((0.5, 2.5), (3.0, 4.0), (1e5, 1e6)):
        prior = _prior(a, b, scale=(b - 1) / a)
        first, second = mgfDerivative(np.array([1, 2]), prior, t=0.0, log=False)
        assert first == pytest.approx(1.0, abs=1e-12)
        variance = (a + b - 1) / (a * (b - 2))
        assert second == pytest.approx(1.0 + variance, rel=1e-12)

    prior = _prior(2.0, 2.0, scale=0.5)
    assert mgfDerivative(1, prior, t=0.0, log=False) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="finite only for orders below"):
        mgfDerivative(2, prior, t=0.0)


# ==========================================================================
# The density and the hyperparameters
# ==========================================================================
@pytest.mark.parametrize(
    ("a", "b", "scale"), [(0.02, 0.7, 1e-30), (40.0, 2.0, 3.0), (1e9, 3e8, 2.0)]
)
def test_the_log_density(a, b, scale):
    """It stays finite in the tails, and exact where the shapes are large."""
    prior = _prior(a, b, scale=scale)
    mode = scale * a / b
    points = np.array([1e-290, 0.3 * mode, mode, 1.0001 * mode, 9.0 * mode, 1e290])
    with mp.workdps(50):
        exact = [
            float(
                a * mp.log(mp.mpf(x) / scale)
                - (mp.mpf(a) + b) * mp.log1p(mp.mpf(x) / scale)
                - mp.loggamma(a)
                - mp.loggamma(b)
                + mp.loggamma(mp.mpf(a) + b)
                - mp.log(x)
            )
            for x in points
        ]
    np.testing.assert_allclose(prior.logpdf_func(points), exact, rtol=1e-14, atol=1e-11)


def test_the_density_at_the_ends_of_the_support():
    for a, at_zero in ((0.6, math.inf), (1.0, 2.5 / 1.7), (1.4, 0.0)):
        prior = _prior(a, 2.5, scale=1.7)
        assert prior.pdf_func(0.0) == pytest.approx(at_zero)
        assert np.all(prior.pdf_func(np.array([-1.0, np.inf])) == 0.0)
        assert math.isnan(prior.logpdf_func(math.nan))


def test_the_scale_is_one_by_default():
    default, stated = _prior(2.0, 3.0), _prior(2.0, 3.0, scale=1.0)
    for x in (0.4, 2.0):
        assert default.logpdf_func(x) == stated.logpdf_func(x)
        assert default.logpdf_func(x) != _prior(2.0, 3.0, scale=0.8).logpdf_func(x)
    with pytest.raises(ValueError, match=r"'beta prime'.*missing b"):
        MGFPrior.from_registry("beta prime", params={"a": 2.0})


@pytest.mark.parametrize("name", ["a", "b"])
def test_a_shape_outside_the_accurate_range_is_refused(name):
    for beyond in (math.nextafter(1e-5, 0.0), math.nextafter(1e12, 1e13)):
        with pytest.raises(ValueError, match=f"'beta prime': {name} must lie between"):
            _prior(**{"a": 2.0, "b": 2.0, name: beyond})


def test_the_limits_of_the_shapes():
    """With one large shape the prior tends to a gamma or an inverse gamma one.

    With a small one, ``theta`` is near 0 or infinity and ``M`` near 1 or 0.
    """
    for shapes in ((1e-5, 2.0), (2.0, 1e-5), (1e-5, 1e-5), (1e12, 1e12)):
        assert _prior(*shapes).log_mgf_derivative(0.0, 0.0) == 0.0
    for shapes in ((1e-5, 2.0), (2.0, 1e-5), (1e-5, 1e-5), (1e8, 1e8)):
        assert _prior(*shapes).cgf(0.0) == pytest.approx(0.0, abs=1e-10)

    inverse_gamma = float(mp.log(2 * mp.besselk(2, 2)))
    assert _prior(1e12, 2.0, scale=1e-12).cgf(-1.0) == pytest.approx(
        inverse_gamma, abs=1e-10
    )
    assert _prior(2.0, 1e12, scale=1e12).cgf(-1.0) == pytest.approx(
        -2 * math.log(2.0), abs=1e-10
    )
