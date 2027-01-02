"""Posterior quantities whose derivatives have very large logarithms.

A posterior moment is the exponential of a difference of two logarithms. At a large
rate beside a prior that starts above zero, or at a large order, each of them is so
large that its own rounding exceeds the difference.
"""

import math

import mpmath as mp
import numpy as np
import pytest
from canonical import registry_prior

from jumufraktiv import MGFDerivative, MGFLinearModel, MGFPrior
from jumufraktiv.posterior_table import CentredPosterior

#: Hyperparameters, the lower end of the support, and the density up to a constant.
RAISED = {
    "pareto": ({"alpha": 2.5, "xi": 3.0}, 3, lambda x: x ** mp.mpf("-3.5")),
    "uniform": ({"a": 5.0, "b": 9.0}, 5, lambda x: mp.mpf(1)),
    "broken power law": (
        {"gamma1": 0.75, "gamma2": 2.0, "g1": 0.5, "g2": 1.5},
        0.5,
        lambda x: x ** mp.mpf("-1.75"),
    ),
    "truncated normal": (
        {"mu": -4.0, "sigma": 2.0, "lower": 40.0},
        40,
        lambda x: mp.exp((44**2 - (x + 4) ** 2) / 8),
    ),
}


def _near_lower_end(name, order, rate, factor=lambda x: 1, upper=mp.inf):
    """``∫ θ^order e^{-rate (θ - lower)} p(θ) factor(θ) dθ``, for a large rate."""
    _, lower, density = RAISED[name]
    lower, rate = mp.mpf(lower), mp.mpf(rate)
    end = min((mp.mpf(upper) - lower) * rate, 200)

    def integrand(v):
        x = lower + v / rate
        return x**order * density(x) * factor(x) * mp.exp(-v)

    # mpmath stops at an absolute error, so the integrand starts at 1.
    start = integrand(mp.mpf(0))
    breaks = [v for v in (0, 5, 20, 60) if v < end] + [end]
    return start * mp.quad(lambda v: integrand(v) / start, breaks) / rate


def _close(got, exact, tol):
    """Whether the logarithm `got` is that of `exact`, an mpf, within `tol`."""
    assert float(mp.mpf(float(got)) - mp.log(exact)) == pytest.approx(0.0, abs=tol)


@pytest.fixture(autouse=True)
def fifty_digits():
    with mp.workdps(50):
        yield


# ==========================================================================
# A large rate beside a prior that starts above zero
# ==========================================================================
@pytest.mark.parametrize("name", RAISED)
@pytest.mark.parametrize("rate", [1e6, 1e9, 1e12, 1e15, 1e17])
def test_a_large_rate(name, rate):
    params, lower, _ = RAISED[name]
    posterior = MGFDerivative(registry_prior(name, **params), [2], scale=rate)
    mass = _near_lower_end(name, 2, rate)
    rounding = 1e-10

    q = np.array([1.0, 0.5, -1.0, 2.0])
    moments = posterior.post_raw_moment(q)
    for order, got in zip(q, moments, strict=True):
        _close(got, _near_lower_end(name, 2 + mp.mpf(order), rate) / mass, rounding)

    for r in (0.25, -2.0):
        exact = _near_lower_end(name, 2, rate, lambda x, r=r: mp.exp(r * x)) / mass
        _close(posterior.post_mgf(r), exact, rounding)

    for count, scale in ((3, 2.0), (1, 0.5)):
        likelihood = _near_lower_end(
            name,
            2,
            rate,
            lambda x, y=count, s=scale: (s * x) ** y * mp.exp(-s * x) / mp.factorial(y),
        )
        _close(
            posterior.post_predictive(count, scale=scale), likelihood / mass, rounding
        )

    # At the highest rate the posterior is narrower than the spacing of float64.
    point = max(lower + 0.5 / rate, np.nextafter(lower, 99))
    if rate < 1e17:
        below = _near_lower_end(name, 2, rate, upper=point)
        _close(posterior.post_cdf(point), below / mass, 1e-9)
    x, start = mp.mpf(float(point)), mp.mpf(lower)
    density = x**2 * RAISED[name][2](x) * mp.exp(-mp.mpf(rate) * (x - start))
    _close(posterior.post_density(point), density / mass, rounding)


@pytest.mark.parametrize("rate", [1e9, 1e12, 1e15, 1e17])
def test_moments_about_the_mean_and_quantiles_at_a_large_rate(rate):
    """The posterior is exponential to a relative 1 / rate."""
    posterior = MGFDerivative(
        registry_prior("pareto", alpha=2.5, xi=3.0), [2], scale=rate
    )
    moments = posterior.post_central_moment([2, 3, 4], log=False)
    scaled = [moments[k] * rate**k for k in (2, 3, 4)]
    assert scaled == pytest.approx([1.0, 2.0, 9.0], rel=5e-9)

    quantiles = posterior.post_quantile([0.1, 0.5, 0.9])
    exact = 3.0 - np.log1p([-0.1, -0.5, -0.9]) / rate
    np.testing.assert_allclose(quantiles, exact, rtol=6e-16, atol=1e-9 / rate)


@pytest.mark.parametrize("rate", [1e9, 1e13])
def test_a_large_rate_through_two_updates(rate):
    """The evidence of an update is a ratio as well, and so is what comes after it."""
    prior = registry_prior("pareto", alpha=2.5, xi=3.0)
    first = MGFDerivative(prior, [2], scale=rate)
    second = first.update([4], scale=1.5)
    third = second.update([1], scale=rate)

    masses = [
        _near_lower_end("pareto", 2, rate),
        _near_lower_end(
            "pareto",
            2,
            rate,
            lambda x: (1.5 * x) ** 4 * mp.exp(-1.5 * x) / mp.factorial(4),
        ),
    ]
    _close(second.evidence(), masses[1] / masses[0], 1e-10)
    mean = _near_lower_end("pareto", 7, rate, lambda x: x * mp.exp(-1.5 * x))
    _close(
        second.post_raw_moment(2),
        mean / _near_lower_end("pareto", 6, rate, lambda x: mp.exp(-1.5 * x)),
        1e-10,
    )
    # Both large rates are in the exponent of the last one.
    total = mp.mpf(rate) * 2
    ratio = [_near_lower_end("pareto", k, total) for k in (7, 9)]
    _close(third.post_raw_moment(2), ratio[1] / ratio[0], 1e-10)
    assert third.post_central_moment(2, log=False) * (2 * rate) ** 2 == pytest.approx(
        1.0, rel=1e-8
    )

    as_prior = first.to_prior_object()
    _close(
        as_prior.cgf(-0.7),
        _near_lower_end("pareto", 2, rate, lambda x: mp.exp(-0.7 * x)) / masses[0],
        1e-10,
    )


# ==========================================================================
# A large order
# ==========================================================================
@pytest.mark.parametrize("count", [60_000, 10**7, 10**10, 5 * 10**12])
def test_a_large_order(count):
    """Against the conjugate Gamma posterior."""
    alpha, beta, scale = 2.5, 3.0, count / 7.0
    posterior = MGFDerivative(
        registry_prior("gamma", alpha=alpha, beta=beta), [count], scale=scale
    )
    shape, rate = mp.mpf(alpha) + count, mp.mpf(beta) + mp.mpf(scale)

    for q in (1.0, 0.5, -2.0):
        exact = mp.exp(mp.loggamma(shape + q) - mp.loggamma(shape)) / rate**q
        _close(posterior.post_raw_moment(q), exact, 1e-10)
    _close(posterior.post_mgf(0.3), (rate / (rate - mp.mpf(0.3))) ** shape, 1e-10)
    new = [0, 9]
    for y, got in zip(new, posterior.post_predictive(new, scale=2.0), strict=True):
        log_pmf = mp.loggamma(shape + y) - mp.loggamma(shape) - mp.loggamma(y + 1)
        log_pmf += shape * mp.log(rate / (rate + 2)) + y * mp.log(2 / (rate + 2))
        _close(got, mp.exp(log_pmf), 1e-10)


@pytest.mark.parametrize("count", [1e16, 1e17, 1e18, 1e20])
def test_a_count_whose_logarithm_rounds_by_more_than_one(count):
    """The log integrand is near 4e19 at a count of 1e18, and rounds by thousands.

    The search for its peak then stopped many standard deviations away, and the
    variance came out 1e13 times too small.
    """
    posterior = MGFDerivative(registry_prior("pareto", alpha=3.0, xi=1.0), [count])
    # Far above xi the posterior is Gamma(count - alpha, 1), and nearly normal.
    sd = math.sqrt(count)

    assert posterior.post_central_moment(2, log=False) / count == pytest.approx(
        1.0, rel=1e-5
    )
    standardised = (posterior.post_quantile([0.1, 0.5, 0.9]) - count) / sd
    assert standardised == pytest.approx([-1.2815516, 0.0, 1.2815516], abs=1e-5)
    assert posterior.post_cdf(count + sd, log=False) == pytest.approx(
        0.8413447, abs=1e-5
    )


def test_an_order_and_a_rate_whose_logarithms_cancel():
    """``log D^a M(t)`` is small here, and its terms are 200,000 times larger."""
    order, xi = 25_000, mp.mpf(10) ** 40
    rate = float(order * mp.log(xi) / xi)
    prior = registry_prior("pareto", alpha=2.5, xi=float(xi))
    posterior = MGFDerivative(prior, [order], scale=rate)
    assert abs(posterior.log_abs) < 20

    # In units of the scale on which the integrand falls from the lower end.
    drop = mp.mpf(rate) * float(xi)
    fall = drop - order

    def mass(q):
        def integrand(v):
            log_x = mp.log1p(v / fall)
            return mp.exp((order + q - mp.mpf(3.5)) * log_x - drop * v / fall)

        return mp.quad(integrand, [0, 5, 20, 60, 120])

    mean = mp.mpf(float(xi)) * mass(1) / mass(0)
    _close(posterior.post_raw_moment(1), mean, 1e-11)


def test_a_large_order_across_a_jump_in_the_density():
    """Both sides of the jump hold mass, and their relative size matters."""
    order, jump = 10**9, 1.5
    prior = registry_prior("broken power law", gamma1=0.75, gamma2=2.0, g1=0.5, g2=jump)
    rate = order / jump
    posterior = MGFDerivative(prior, [order], scale=rate)

    masses = {}

    def mass(q):
        # Exponents and heights of the two power laws; the second is 8/3 of the
        # first at the jump.
        total = mp.mpf(0)
        for sign, slope, height in ((-1, 0.75, 1), (1, 2.0, mp.mpf(8) / 3)):

            def integrand(v, sign=sign, slope=slope):
                step = sign * v / mp.sqrt(order)
                log_x = mp.log1p(step)
                exponent = (order + q - slope - 1) * log_x - mp.mpf(rate) * jump * step
                return mp.exp(exponent)

            total += height * mp.quad(integrand, [0, 2, 5, 10, 16])
            if q == 0 and sign < 0:
                masses["below"] = total
        return mp.mpf(jump) ** q * total

    for q in (1, 2.5):
        _close(posterior.post_raw_moment(q), mass(mp.mpf(q)) / mass(0), 1e-11)
    _close(posterior.post_cdf(jump), masses["below"] / mass(0), 1e-10)


# ==========================================================================
# Several latent parameters
# ==========================================================================
@pytest.mark.parametrize("offset", [0.0, 0.75])
@pytest.mark.parametrize("counts", [[2, 3], [2, 1_900_000]])
def test_a_joint_moment_of_a_linear_model(offset, counts):
    """One derivative, an expansion or a quadrature, for one latent parameter.

    The second column is a Gamma parameter that shares no observation with it.
    """
    rate = 1e9 if counts[1] < 10 else 1e6
    model = MGFLinearModel(
        [registry_prior("pareto", alpha=2.5, xi=3.0), registry_prior("gamma")],
        [*counts, 4],
        design=[[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]],
        offset=[0.0, offset, 0.0],
        scale=rate,
    )
    methods = {0.0: "derivative", 0.75: "quadrature" if counts[1] > 10 else "expansion"}
    assert model.clusters[0].method == methods[offset]

    def factor(x):
        return ((offset + 2 * x) / (offset + 6)) ** counts[1]

    total = mp.mpf(3) * rate
    mass, first, second, tilted = (
        _near_lower_end(
            "pareto",
            counts[0] + q,
            total,
            lambda x, r=r: factor(x) * mp.exp(r * (x - 3)),
        )
        for q, r in ((0, 0), (1, 0), (-1.5, 0), (0, 0.5))
    )
    shape, slope = mp.mpf(2) + 4, mp.mpf(3) + mp.mpf(rate)
    _close(model.post_raw_moment([1, 0]), first / mass, 1e-10)
    _close(model.post_raw_moment([-1.5, 1]), second / mass * shape / slope, 1e-10)
    _close(model.post_mgf([0.5, 0]), tilted / mass * mp.exp(1.5), 1e-10)


def test_an_expansion_at_a_large_order():
    """Each term of the expansion is a Gamma integral."""
    alpha, beta, count, offset, scale = 2.0, 3.0, 60_000, 0.75, 1e4
    model = MGFLinearModel(
        registry_prior("gamma", alpha=alpha, beta=beta),
        [count, 3],
        design=[[1.0], [2.0]],
        offset=[0.0, offset],
        scale=scale,
    )
    assert model.clusters[0].method == "expansion"
    rate = mp.mpf(beta) + 3 * mp.mpf(scale)

    def moment(q):
        # Relative to the integral of the term of order zero.
        shape = mp.mpf(alpha) + count
        return sum(
            mp.binomial(3, k)
            * mp.mpf(offset) ** (3 - k)
            * (2 / rate) ** k
            * mp.gammaprod([shape + k + q], [shape])
            / rate**q
            for k in range(4)
        )

    for q in (1, -0.5):
        _close(model.post_raw_moment([q]), moment(q) / moment(0), 1e-10)


def test_a_narrow_posterior_as_the_prior_of_a_linear_model():
    """Its density is known to a few digits only, at a rate of 1e12."""
    rate = 1e12
    first = MGFDerivative(registry_prior("pareto", alpha=2.5, xi=3.0), [2], scale=rate)
    for offset in (0.0, 0.75):
        model = MGFLinearModel(
            first.to_prior_object(), [2, 3], design=[[1.0], [2.0]], offset=[0, offset]
        )

        def likelihood(x, offset=offset):
            second = offset + 2 * x
            return x**2 * second**3 * mp.exp(-x - second) / 12

        exact = [_near_lower_end("pareto", 2 + q, rate, likelihood) for q in (0, 1)]
        mass = _near_lower_end("pareto", 2, rate)
        _close(model.evidence(), exact[0] / mass, 1e-10)
        _close(model.post_raw_moment([1]), exact[1] / exact[0], 1e-10)


@pytest.mark.parametrize("offset", [0.0, 0.75])
@pytest.mark.parametrize("count", [10**6, 10**10])
def test_a_posterior_of_many_counts_as_the_prior_of_a_linear_model(count, offset):
    """The peak moves from 5 in the prior to the lower end of the support, 3."""
    first = MGFDerivative(
        registry_prior("pareto", alpha=2.5, xi=3.0), [count], scale=count / 5
    )
    model = MGFLinearModel(
        first.to_prior_object(),
        [count, count // 10],
        design=[[1.0], [2.0]],
        offset=[0, offset],
        scale=count / 5,
    )

    def moment(q, r):
        # The exponent falls by count (x - 3) / 10, or faster, which the helper
        # supplies. The rates of the three counts add up to 8 count / 10.
        def factor(x):
            powers = 2 * mp.log(x / 3) + mp.log((offset + 2 * x) / (offset + 6)) / 10
            return mp.exp(count * (powers - 7 * (x - 3) / 10) + r * x)

        return _near_lower_end("pareto", q, mp.mpf(count) / 10, factor)

    _close(model.post_raw_moment([1]), moment(1, 0) / moment(0, 0), 1e-13)
    _close(model.post_mgf([0.3]), moment(0, mp.mpf(0.3)) / moment(0, 0), 1e-13)


# ==========================================================================
# What is refused, and what is left alone
# ==========================================================================
def test_a_named_method_is_refused():
    prior = registry_prior("pareto", alpha=2.5, xi=3.0)
    named = MGFDerivative(prior, [2], scale=1e12, method="analytic")
    for call in (
        lambda: named.post_mgf(1.0),
        lambda: named.post_predictive(1),
        lambda: named.post_raw_moment(1, numerator_method="analytic"),
        lambda: MGFLinearModel(
            prior, [2], [[1.0]], scale=1e12, method="analytic"
        ).post_raw_moment([1]),
    ):
        with pytest.raises(ValueError, match=r"'analytic' gives.*method='auto'"):
            call()
    with pytest.raises(ValueError, match="method='auto'"):
        named.update([1], method="symbolic")
    symbolic = MGFDerivative(prior, [2], scale=1e12, method="symbolic")
    as_prior = symbolic.to_prior_object()
    assert as_prior.mgf_sym is None and as_prior.pdf_sym is None
    # Here the difference of the two logarithms keeps nine digits.
    usable = MGFDerivative(prior, [10**6], scale=1e5, method="analytic")
    exact = usable.a - mp.mpf("2.5")
    _close(usable.post_raw_moment(1, numerator_method="analytic"), exact / 1e5, 1e-8)


@pytest.mark.parametrize(
    "count, method, tol",
    [(30_000, "analytic", 1e-10), (10**7, "auto", 2e-9), (10**9, "auto", 1e-7)],
)
def test_data_far_from_the_prior(count, method, tol):
    """The rounding of the log density of the prior limits the accuracy.

    The posterior is Gamma(2 + count, 4), and the prior has its mean at 2/3.
    """
    gamma = registry_prior("gamma", alpha=2.0, beta=3.0)
    posterior = MGFDerivative(gamma, [count], method=method)
    shape = mp.mpf(2 + count)
    _close(posterior.post_raw_moment(1), shape / 4, tol)
    _close(posterior.post_mgf(0.3), (4 / (4 - mp.mpf(0.3))) ** shape, tol)
    _close(posterior.to_prior_object().cgf(-0.5), (mp.mpf(8) / 9) ** shape, tol)
    _close(posterior.update([5]).post_raw_moment(1), (shape + 5) / 5, tol)
    model = MGFLinearModel(gamma, [count], [[1.0]], method=method)
    _close(model.post_raw_moment([1]), shape / 4, tol)


def test_offsets_at_a_large_order():
    counts, offset, design = [10**6, 3 * 10**6], [0.5, 1.0], [1, 2]
    model = MGFLinearModel(
        registry_prior("gamma", alpha=2.0, beta=3.0),
        counts,
        design=np.reshape(design, (2, 1)),
        offset=offset,
    )

    def log_density(x):
        powers = [
            y * mp.log(d + r * x)
            for y, d, r in zip(counts, offset, design, strict=True)
        ]
        return mp.log(x) - 6 * x + sum(powers)

    peak = mp.findroot(lambda x: mp.diff(log_density, x), 4e6 / 6)
    nodes = [peak + 333 * k for k in (-20, -8, -3, 0, 3, 8, 20)]

    def mass(factor):
        height = log_density(peak)
        return mp.quad(lambda x: factor(x) * mp.exp(log_density(x) - height), nodes)

    total = mass(lambda x: 1)
    _close(model.post_raw_moment([1]), mass(lambda x: x) / total, 1e-9)
    _close(model.post_mgf([1e-3]), mass(lambda x: mp.exp(x / 1000)) / total, 1e-9)


def test_the_tolerance_is_passed_on():
    """A density with noise of 1e-5 cannot be integrated at the default one."""
    noisy = MGFPrior(
        name="noisy gamma",
        logpdf_func=lambda x: np.log(9 * x) - 3 * x + 1e-5 * np.sin(1e9 * x),
        support=(0.0, np.inf),
        mgf_finite_below=3.0,
    )
    count, options = 10**6, {"scale": 2e5, "method": "expectation", "tol": 1e-4}
    with pytest.raises(RuntimeError, match="raise `tol`"):
        MGFDerivative(noisy, [count], scale=2e5)
    posterior = MGFDerivative(noisy, [count], **options)
    mean = (count + 2) / 200_003
    assert posterior.post_raw_moment(1, log=False) == pytest.approx(mean, rel=1e-4)
    updated = posterior.update([2]).post_raw_moment(1, log=False)
    assert updated == pytest.approx((count + 4) / 400_003, rel=1e-4)
    model = MGFLinearModel(noisy, [count], [[1.0]], **options)
    assert model.post_raw_moment([1], log=False) == pytest.approx(mean, rel=1e-4)


def test_a_result_that_float64_cannot_hold_is_refused():
    gamma = registry_prior("gamma", alpha=2.0, beta=3.0)
    with pytest.raises(RuntimeError, match="cannot be resolved in float64"):
        MGFDerivative(gamma, [1e15]).post_raw_moment(1)


def test_an_ordinary_posterior_keeps_the_closed_form(monkeypatch):
    """One count of a thousand, at a rate at which nothing is lost."""
    monkeypatch.setattr(CentredPosterior, "__init__", None)
    prior = registry_prior("pareto", alpha=2.5, xi=3.0)
    posterior = MGFDerivative(prior, [1000], scale=200.0)
    density = lambda x: mp.exp(1000 * mp.log(x / 5) - 200 * (x - 5)) * x**-3.5  # noqa: E731
    points = [3, 4, 4.7, 5, 5.3, 6, 7, 9]
    exact = mp.quad(lambda x: x * density(x), points) / mp.quad(density, points)
    assert posterior.post_raw_moment(1) == pytest.approx(math.log(exact), abs=1e-11)
    assert posterior.update([3]).post_mgf(0.0) == pytest.approx(0.0, abs=1e-11)


@pytest.mark.parametrize("count,tol", [(10**7, 2e-11), (10**9, 2e-11), (10**12, 1e-10)])
def test_a_large_count_beside_an_offset(count, tol):
    """The mean and MGF where ``(1 + theta)^count`` has the whole weight of the data.

    The rounding of ``theta`` leaves an error that grows as ``sqrt(count)``.
    The count fixes ``1 + theta`` near 2, and the peak without the offset is near 2.
    """
    prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 3.0})
    model = MGFLinearModel(
        prior, [count], design=[[1.0]], offset=[1.0], scale=count / 2
    )
    sd = math.sqrt(8 / count)

    with mp.workdps(40):

        def integral(factor):
            def integrand(u):
                theta = 1 + sd * u
                log = count * (mp.log1p(sd * u / 2) - sd * u / 2) + mp.log(theta)
                return factor(theta) * mp.exp(log - 3 * sd * u)

            return mp.quad(integrand, mp.linspace(-12, 12, 13))

        whole = integral(lambda theta: 1)
        mean = integral(lambda theta: theta) / whole
        mgf = integral(lambda theta: mp.exp(theta / 2)) / whole
    got = model.post_raw_moment([1], log=False), model.post_mgf([0.5], log=False)
    np.testing.assert_allclose(got, [float(mean), float(mgf)], rtol=tol)
