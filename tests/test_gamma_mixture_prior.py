"""The gamma mixture prior against its closed forms in mpmath and SciPy.

A gamma mixture is conjugate to the Poisson likelihood. The posterior is the mixture
of the updated gamma components, each weighted by its own evidence.
"""

import math

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

from jumufraktiv import MGFDerivative, MGFPrior
from jumufraktiv.derivativeDispatch import mgfDerivative
from jumufraktiv.numeric_expectation import expectationDeriv
from jumufraktiv.symbols import theta

NAME = "gamma mixture"


def _prior(weights, alpha, beta):
    return MGFPrior.from_registry(
        NAME, params={"weights": weights, "alpha": alpha, "beta": beta}
    )


def _log_terms(order, t_value, weights, alpha, beta):
    """``log E[theta^a e^{t theta}]`` of each component, weight included."""
    order, t_value = mp.mpf(float(order)), mp.mpf(float(t_value))
    terms = []
    for values in zip(weights, alpha, beta, strict=True):
        w, a, b = (mp.mpf(float(value)) for value in values)
        log_rising = mp.loggamma(a + order) - mp.loggamma(a)
        terms.append(
            mp.log(w) + log_rising + a * mp.log(b) - (a + order) * mp.log(b - t_value)
        )
    return terms


def _log_sum(terms):
    largest = max(terms)
    return largest + mp.log(mp.fsum(mp.exp(term - largest) for term in terms))


def _exact(order, t_value, *mixture):
    with mp.workdps(50):
        return float(_log_sum(_log_terms(order, t_value, *mixture)))


# ==========================================================================
# The closed form of the derivative
# ==========================================================================
@pytest.mark.parametrize(
    "mixture",
    [
        ([0.3, 0.7], [2.0, 5.0], [3.0, 1.0]),
        ([0.9, 0.1], [1e-3, 1e3], [1e-3, 1e2]),
        ([1e-9, 1 - 1e-9], [50.0, 3e4], [1e-4, 3e4]),
        ([0.25, 0.25, 0.5], [0.5, 1e6, 20.0], [0.5, 1e6, 4.0]),
    ],
)
def test_the_derivative_keeps_its_digits(mixture):
    edge = min(mixture[2])
    t_value = np.array([edge * (1 - 1e-9), 0.5 * edge, 0.0, -1e-8, -1.0, -1e9])
    order = np.array([0.0, 0.3, 1.0, 99.5, 1000.0])[:, None]

    got = _prior(*mixture).log_mgf_derivative(order, t_value)

    expected = [[_exact(a, t, *mixture) for t in t_value] for a in order[:, 0]]
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-11)


@pytest.mark.parametrize(
    ("method", "order"),
    [("symbolic", 4), ("bell", 4), ("jax", 12), ("symbolic", 2.5), ("scipy", 2.5)],
)
@pytest.mark.filterwarnings("ignore:Symbolic fractional derivatives")
def test_the_methods_that_differentiate_the_mgf(method, order):
    mixture = [0.35, 0.65], [2.0, 6.0], [4.0, 2.5]
    got, sign = mgfDerivative(order, _prior(*mixture), method=method, t=-1.3, log=True)

    assert sign == 1
    assert got == pytest.approx(_exact(order, -1.3, *mixture), abs=1e-11)


def test_the_jax_method_where_the_mgf_underflows():
    """It differentiates the logarithm of the MGF there."""
    mixture = [0.35, 0.65], [200.0, 600.0], [4.0, 2.5]
    got, _ = mgfDerivative(6, _prior(*mixture), method="jax", t=-1e20, log=True)

    assert got == pytest.approx(_exact(6, -1e20, *mixture), rel=1e-13)


def test_the_symbolic_density_and_the_incomplete_mgf():
    mixture = [0.35, 0.65], [2.0, 6.0], [4.0, 2.5]
    prior = _prior(*mixture)
    parts = np.exp([float(term) for term in _log_terms(0, -1.3, *mixture)])
    tilted = stats.gamma(mixture[1], scale=1.0 / (np.array(mixture[2]) + 1.3))
    density = stats.gamma(mixture[1], scale=1.0 / np.array(mixture[2])).pdf(0.7)
    log_incomplete = math.log(parts @ tilted.cdf(0.8))

    assert float(prior.pdf_sym.subs(theta, 0.7)) == pytest.approx(
        density @ mixture[0], rel=1e-14
    )
    assert prior.logimgf(-1.3, 0.8) == pytest.approx(log_incomplete, abs=1e-14)
    assert float(prior.logimgf_jax(-1.3, 0.8)) == pytest.approx(
        log_incomplete, abs=1e-13
    )
    assert prior.logimgf_jax(-1.3, 0.0) == -np.inf
    assert math.log(prior.imgf_jax(-1.3, 0.8)) == pytest.approx(
        log_incomplete, abs=1e-13
    )


# ==========================================================================
# The quadrature, for components far apart
# ==========================================================================
#: Two components of relative width 0.005 and 0.003, at 1 and 2.
TWO_NARROW = [0.3, 0.7], [4e4, 9e4], [4e4, 4.5e4]
THREE_NARROW = [0.2, 0.3, 0.5], [4e4, 4e4, 4e4], [4e4, 2e4, 1e4]
#: A component of width 0.005 at 2, on the exponential distribution.
ONE_NARROW = [0.5, 0.5], [1.0, 4e4], [1.0, 2e4]
#: A component of width 0.001, whose density stays below that of the other one.
HIDDEN = [0.999, 0.001], [2.0, 1e6], [2.0, 1e6 / 1.37]
FAR_FROM_ONE = [0.3, 0.7], [4e4, 9e4], [4e-2, 4.5e-2]


@pytest.mark.parametrize(
    ("mixture", "count", "exposure"),
    [
        (TWO_NARROW, 0, 1e-6),
        (TWO_NARROW, 1000, 693.7),
        # The components are 100 standard deviations apart and have equal weight.
        (TWO_NARROW, 100_000, 68_044.6),
        (THREE_NARROW, 0, 1e-6),
        (ONE_NARROW, 0, 1e-6),
        # The wide component is below the narrow one, and then above it.
        (ONE_NARROW, 1000, 545.17),
        (ONE_NARROW, 1000, 456.49),
        (ONE_NARROW, 100_000, 50_992.05),
        (HIDDEN, 0, 1e-6),
        (HIDDEN, 1000, 800.0),
        # The components at 1e6 and 2e6.
        (FAR_FROM_ONE, 1000, 693.7e-6),
    ],
)
def test_the_posterior_is_the_conjugate_mixture(mixture, count, exposure):
    post = MGFDerivative(
        _prior(*mixture),
        [count],
        likelihood="poisson",
        scale=exposure,
        method="numeric",
    )

    with mp.workdps(50):
        terms = _log_terms(count, -exposure, *mixture)
        log_sum = _log_sum(terms)
        weights = np.array([float(mp.exp(term - log_sum)) for term in terms])
        log_c = count * mp.log(exposure) - mp.loggamma(count + 1)
        log_evidence = float(log_c + log_sum)
        # A new count of 3 with exposure 2.
        updated = _log_sum(_log_terms(count + 3, -exposure - 2.0, *mixture))
        log_new = float(3 * mp.log(2) - mp.log(6) + updated - log_sum)
    exact = stats.gamma(
        np.array(mixture[1]) + count, scale=1.0 / (np.array(mixture[2]) + exposure)
    )
    mean = weights @ exact.mean()
    variance = weights @ (exact.var() + (exact.mean() - mean) ** 2)
    ends = np.concatenate([exact.ppf(0.1), exact.ppf(0.8), [mean]])
    probability = np.array([0.02, 0.4, 0.95])

    assert post.evidence() == pytest.approx(log_evidence, abs=1e-9)
    assert post.post_raw_moment(1, log=False) == pytest.approx(mean, rel=1e-9)
    assert math.exp(post.post_central_moment(2)[0]) == pytest.approx(variance, rel=1e-8)
    assert post.post_predictive(3, scale=2.0) == pytest.approx(log_new, abs=1e-9)
    np.testing.assert_allclose(
        post.post_cdf(ends, log=False),
        exact.cdf(ends[:, None]) @ weights,
        rtol=1e-9,
    )
    quantiles = np.array(post.post_quantile(probability))
    np.testing.assert_allclose(
        exact.cdf(quantiles[:, None]) @ weights, probability, rtol=1e-8
    )


def test_the_quadrature_of_random_mixtures():
    """Up to six components with shapes from 0.1 to 1e4, at random orders and points."""
    rng = np.random.default_rng(76)
    for _ in range(40):
        size = rng.integers(2, 7)
        alpha = 10 ** rng.uniform(-1, 4, size)
        mean = 10 ** rng.uniform(-1.5, 1.5, size)
        mixture = rng.dirichlet(np.full(size, 0.5)), alpha, alpha / mean
        prior = _prior(*mixture)
        order = 10 ** rng.uniform(-1, 4, 4)
        t_value = -order / 10 ** rng.uniform(-1, 1, 4)
        got = expectationDeriv(order, prior, t_value)[0]

        expected = [
            _exact(*point, *mixture) for point in zip(order, t_value, strict=True)
        ]
        np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-10)


def test_a_shape_below_one_makes_the_density_infinite_at_zero():
    mixture = [0.5, 0.5], [0.1, 3.0], [0.1, 2.0]
    prior = _prior(*mixture)
    post = MGFDerivative(prior, [0, 0], likelihood="poisson")
    weights = np.array([math.exp(v) for v in _log_terms(0, -2, *mixture)])
    points = np.array([1e-60, 1e-5, 0.3])
    each = stats.gamma.cdf(points[:, None], mixture[1], scale=1 / np.array([2.1, 4.0]))

    assert np.array_equal(prior.pdf_func(np.array([0.0, -1.0])), [np.inf, 0.0])
    np.testing.assert_allclose(
        post.post_cdf(points, log=False), each @ weights / weights.sum(), rtol=1e-10
    )


def test_probability_below_the_range_of_float64_is_refused():
    """Below ``theta = 1e-290`` two small shapes are not one power law."""
    post = MGFDerivative(_prior([0.5, 0.5], [1e-3, 1e-2], [1e-3, 1e-2]), [0])
    with pytest.raises(RuntimeError, match="cannot be computed there"):
        post.post_central_moment(2)


# ==========================================================================
# Hyperparameters
# ==========================================================================
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"weights": [0.5, 0.6]}, "weights must sum to 1, got a sum of 1.1"),
        ({"weights": [0.5, 0.5 + 1e-9]}, "weights must sum to 1"),
        ({"weights": [1.5, -0.5]}, "weights must not be negative"),
        ({"alpha": [2.0, 0.0]}, "alpha must be greater than 0"),
        ({"beta": [-1.0, 3.0]}, "beta must be greater than 0"),
        ({"beta": [1.0]}, "one number for each component, got 2, 2 and 1"),
    ],
)
def test_an_invalid_hyperparameter_is_named(changes, message):
    params = {"weights": [0.5, 0.5], "alpha": [2.0, 3.0], "beta": [1.0, 3.0]}
    with pytest.raises(ValueError, match=f"'{NAME}'.*{message}"):
        MGFPrior.from_registry(NAME, params={**params, **changes})


def test_the_sum_of_the_weights_may_be_off_by_rounding():
    assert _prior([0.5, 0.5 + 1e-13], [2.0, 3.0], [1.0, 3.0]).mgf(0.0) == pytest.approx(
        1.0, abs=2e-13
    )


def test_a_component_of_weight_zero_has_no_effect():
    """Its rate is the smallest one and would bound the domain of the MGF."""
    prior = _prior([0.4, 0.0, 0.6], [2.0, 1.0, 5.0], [4.0, 0.5, 3.0])
    mixture = [0.4, 0.6], [2.0, 5.0], [4.0, 3.0]
    without = _prior(*mixture)

    assert prior.mgf_finite_below == 3.0
    assert prior.breakpoints == without.breakpoints
    assert prior.mgf_sym == without.mgf_sym
    for form in ("log_mgf_derivative", "logimgf", "logimgf_jax"):
        assert getattr(prior, form)(1.5, 2.0) == getattr(without, form)(1.5, 2.0)
    assert prior.log_mgf_derivative(1.5, 2.0) == pytest.approx(_exact(1.5, 2, *mixture))


def test_rates_scaled_by_the_mean_give_mean_one():
    weights, alpha, beta = np.array([0.7, 0.3]), np.array([1.5, 8.0]), np.array([5, 2])
    mean = np.sum(weights * alpha / beta)
    second = np.sum(weights * alpha * (alpha + 1) / beta**2)
    frailty = _prior(weights, alpha, mean * beta)

    moments = np.exp(frailty.log_mgf_derivative([1.0, 2.0], 0.0))
    np.testing.assert_allclose(moments, [1.0, second / mean**2], rtol=1e-13)
