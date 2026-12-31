"""Posterior density, CDF, MGF, moments, quantiles and samples in hard regimes.

The regimes are large counts, exposures that put theta many decades from 1, the
far tails, data at the origin ``b = 0``, posteriors with symbolic parts, and a
constructor called with ``log=False``. The references are closed forms, the Gamma
functions of SciPy, and mpmath quadrature of densities written out here.
"""

import math

import mpmath as mp
import numpy as np
import pytest
import scipy.stats as st
import sympy as sp
from canonical import PRIOR_PARAMS, gamma_expressions, registry_prior

from jumufraktiv import root_finding
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.posterior_table import PosteriorTable
from jumufraktiv.symbols import param, u

SHAPE, RATE = 2.5, 1.75
COUNTS = [2, 0, 3]
EXPOSURE = 1.25

#: The conjugate posterior of the problem above.
POST_SHAPE = SHAPE + sum(COUNTS)
POST_RATE = RATE + len(COUNTS) * EXPOSURE
EXACT = st.gamma(POST_SHAPE, scale=1.0 / POST_RATE)


def _gamma_posterior(counts=COUNTS, shape=SHAPE, rate=RATE, scale=EXPOSURE, **kwargs):
    prior = registry_prior("gamma", alpha=shape, beta=rate)
    return MGFDerivative(prior, counts, likelihood="poisson", scale=scale, **kwargs)


def _hand_built_posterior(**params):
    """Its Gamma prior is given as expressions, with the values in `params`."""
    prior = MGFPrior(**gamma_expressions(), params=params).as_MGFPrior()
    return MGFDerivative(prior, COUNTS, scale=EXPOSURE)


def _gamma_central_moments(shape, rate):
    return {
        2: shape / rate**2,
        3: 2.0 * shape / rate**3,
        4: 3.0 * shape * (shape + 2.0) / rate**4,
    }


def _quadrature(density, points):
    """Mass and central moments of an unnormalised density, by mpmath."""
    mp.mp.dps = 30
    mass = mp.quad(density, points)
    mean = mp.quad(lambda x: x * density(x), points) / mass
    moments = {
        k: float(mp.quad(lambda x, k=k: (x - mean) ** k * density(x), points) / mass)
        for k in (2, 3, 4)
    }
    return mass, moments


# ==========================================================================
# The normalising constant
# ==========================================================================
@pytest.mark.parametrize("count", [100, 200, 300])
def test_linear_evidence_survives_large_counts(count):
    """``c(y)`` and ``D^a M(-b)`` leave the range of float64; the product does not."""
    exact = st.nbinom(SHAPE, RATE / (RATE + EXPOSURE)).logpmf(count)

    linear = _gamma_posterior([count], log=False)

    assert float(mp.log(linear.evidence())) == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("likelihood", ["poisson", "halfnormal"])
def test_the_log_argument_of_the_constructor_affects_the_evidence_only(likelihood):
    known = {"scale": EXPOSURE} if likelihood == "poisson" else {}
    prior = registry_prior("gamma", alpha=SHAPE, beta=RATE)
    logged, linear = (
        MGFDerivative(prior, COUNTS, likelihood=likelihood, log=log, **known)
        for log in (True, False)
    )

    for method, argument in [
        ("post_density", 0.7),
        ("post_cdf", 0.7),
        ("post_mgf", 0.4),
        ("post_raw_moment", 1.5),
        ("post_predictive", 2.0),
        ("post_quantile", 0.3),
    ]:
        assert getattr(linear, method)(argument) == getattr(logged, method)(argument)
    assert linear.post_central_moment() == logged.post_central_moment()


@pytest.mark.parametrize(
    "result", [(-np.inf, 1), (np.inf, 1), (np.nan, 1), (0.5, -1)], ids=str
)
def test_an_impossible_normalising_constant_is_refused(result):
    """The constant is a positive, finite expectation for a proper posterior."""
    with pytest.raises(ValueError, match=r"normalising constant|negative"):
        _gamma_posterior()._store_result(result)


# ==========================================================================
# Symbolic arguments
# ==========================================================================
@pytest.mark.parametrize("hand_built", [False, True])
@pytest.mark.parametrize(
    "symbol", [sp.Symbol("x", positive=True), sp.Symbol("theta"), sp.Symbol("r")]
)
def test_any_symbol_may_be_used_for_the_density_and_the_mgf(hand_built, symbol):
    """The result is an expression in the caller's symbol and in no other."""
    post = (
        _hand_built_posterior(alpha=SHAPE, beta=RATE)
        if hand_built
        else _gamma_posterior()
    )
    mgf_at = lambda r: (POST_RATE / (POST_RATE - r)) ** POST_SHAPE  # noqa: E731

    density = post.post_density(symbol, log=False)
    mgf = post.post_mgf(symbol, log=False)

    assert density.free_symbols == mgf.free_symbols == {symbol}
    assert float(density.subs(symbol, 0.8)) == pytest.approx(EXACT.pdf(0.8), rel=1e-12)
    assert float(mgf.subs(symbol, 0.8)) == pytest.approx(mgf_at(0.8), rel=1e-12)


def test_an_expression_may_be_used_for_the_density():
    x = sp.Symbol("x", positive=True)

    log_density = _gamma_posterior().post_density(2 * x + 1)

    assert float(log_density.subs(x, 0.1)) == pytest.approx(
        EXACT.logpdf(1.2), rel=1e-12
    )


@pytest.mark.parametrize("symbol", [u, sp.Symbol("x", positive=True)])
def test_a_symbolic_threshold_gives_an_expression_for_the_cdf(symbol):
    cdf = _gamma_posterior().post_cdf(symbol, log=False)

    assert cdf.free_symbols == {symbol}
    assert float(cdf.subs(symbol, 1.1)) == pytest.approx(EXACT.cdf(1.1), rel=1e-10)


def test_a_number_with_free_hyperparameters_gives_an_expression():
    alpha = param("alpha")
    post = _hand_built_posterior(beta=RATE)

    density = post.post_density(0.8)
    # `r = b`, where the prior's MGF is evaluated at the origin.
    mgf = post.post_mgf(post.b)

    assert density.free_symbols == mgf.free_symbols == {alpha}
    assert float(density.subs(alpha, SHAPE)) == pytest.approx(
        EXACT.logpdf(0.8), rel=1e-12
    )
    assert float(mgf.subs(alpha, SHAPE)) == pytest.approx(
        POST_SHAPE * np.log(POST_RATE / RATE), rel=1e-12
    )


@pytest.mark.parametrize(
    "q", [sp.Symbol("q"), [1, sp.Symbol("q")]], ids=["scalar", "array"]
)
def test_a_symbolic_moment_order_is_refused_by_name(q):
    with pytest.raises(NotImplementedError, match="moment order must be a number"):
        _gamma_posterior().post_raw_moment(q)


# ==========================================================================
# Moments
# ==========================================================================
def test_array_orders_with_a_hand_built_prior_are_posterior_moments():
    """An array takes the same order ``a + q`` as a scalar does."""
    post = _hand_built_posterior(alpha=SHAPE, beta=RATE)
    orders = np.array([0, 1, 2, 3])
    exact = [float(EXACT.moment(int(k))) for k in orders]

    batch = post.post_raw_moment(orders, log=False)

    assert batch == pytest.approx(exact, rel=1e-12)
    assert [post.post_raw_moment(int(k), log=False) for k in orders] == pytest.approx(
        exact, rel=1e-12
    )


def test_array_orders_with_free_hyperparameters():
    expressions = _hand_built_posterior(beta=RATE).post_raw_moment([1, 2], log=False)

    values = [float(e.subs(param("alpha"), SHAPE)) for e in expressions]
    assert values == pytest.approx([EXACT.moment(1), EXACT.moment(2)], rel=1e-12)


@pytest.mark.parametrize("hand_built", [False, True])
def test_central_moments_match_the_closed_forms(hand_built):
    post = (
        _hand_built_posterior(alpha=SHAPE, beta=RATE)
        if hand_built
        else _gamma_posterior()
    )
    exact = _gamma_central_moments(POST_SHAPE, POST_RATE)

    moments = post.post_central_moment([2, 3, 4], log=False)

    for order, value in exact.items():
        assert moments[order] == pytest.approx(value, rel=1e-10)


@pytest.mark.parametrize("count", [1_000, 100_000, 1_000_000])
def test_central_moments_keep_their_digits_at_large_counts(count):
    """The raw moments agree in up to 14 digits here, so they cannot be used."""
    post = _gamma_posterior([count], method="expectation")
    exact = _gamma_central_moments(SHAPE + count, RATE + EXPOSURE)

    moments = post.post_central_moment([2, 3, 4], log=False)

    for order, value in exact.items():
        assert moments[order] == pytest.approx(value, rel=1e-6)


def test_central_moments_from_raw_moments_are_refused_once_they_cancel():
    """A strong prior makes the posterior narrow while the order stays low."""
    post = _gamma_posterior(shape=1e5, rate=1e5)

    with pytest.raises(ValueError, match="cannot be formed from raw moments"):
        post.post_central_moment(3, numerator_method="symbolic")


def test_an_explicit_numerator_method_gives_the_same_central_moments():
    exact = _gamma_central_moments(POST_SHAPE, POST_RATE)

    moments = _gamma_posterior().post_central_moment(
        [2, 3, 4], log=False, numerator_method="symbolic"
    )

    for order, value in exact.items():
        assert moments[order] == pytest.approx(value, rel=1e-10)


def test_central_moments_of_a_prior_with_bounded_support():
    """The posterior is cut off at 1.4 on its rising side."""
    counts = [3, 4]
    post = MGFDerivative(
        registry_prior("uniform", a=0.6, b=1.4), counts, scale=EXPOSURE
    )
    rate = len(counts) * EXPOSURE
    _, exact = _quadrature(lambda x: x**7 * mp.exp(-rate * x), [0.6, 1.0, 1.4])

    moments = post.post_central_moment([2, 3, 4], log=False)

    for order, value in exact.items():
        assert moments[order] == pytest.approx(value, rel=1e-10)
    assert moments[3] < 0


@pytest.mark.parametrize("total", [2, 7])
def test_central_moments_across_a_jump_in_the_prior_density(total):
    """At a total of 7 the posterior peaks at the jump."""
    g1, g2, start, jump = 0.7, 2.2, 0.4, 1.5
    prior = registry_prior("broken power law", gamma1=g1, gamma2=g2, g1=start, g2=jump)
    post = MGFDerivative(prior, [total, 0, 0], scale=EXPOSURE)

    def density(x):
        above = g2 / g1 * mp.mpf(jump) ** (g2 - g1) * x ** (-g2 - 1)
        prior_density = x ** (-g1 - 1) if x < jump else above
        return x**total * mp.exp(-3 * EXPOSURE * x) * prior_density

    _, exact = _quadrature(density, [start, 1.0, jump, 3.0, 8.0, 30.0])
    moments = post.post_central_moment([2, 3, 4], log=False)

    for order, value in exact.items():
        assert moments[order] == pytest.approx(value, rel=1e-10)


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize(("alpha", "order"), [(6.5, 2), (4.01, 2), (6.01, 4)])
def test_central_moments_with_a_power_law_tail(alpha, order, declared):
    """At ``b = 0`` a Pareto prior leaves a Pareto posterior of index alpha - 1."""
    prior = registry_prior("pareto", alpha=alpha, xi=1.0)
    if not declared:
        prior.max_finite_moment = np.inf
    post = MGFDerivative(prior, [0.3], likelihood="laplace", mean=0.3)

    index = alpha - 1.0
    raw = [index / (index - k) for k in range(order + 1)]
    exact = sum(
        math.comb(order, k) * (-raw[1]) ** (order - k) * raw[k]
        for k in range(order + 1)
    )
    assert post.post_central_moment(order, log=False) == pytest.approx(exact, rel=1e-8)


def test_central_moments_carried_by_a_negligible_probability():
    """``theta`` near 1e30 has probability 1e-75 and most of the fourth moment."""
    prior = MGFPrior.from_registry("pareto", params={"alpha": 2.5, "xi": 1.0})
    post = MGFDerivative(prior, data=[0], scale=1e-30)
    with mp.workdps(60):
        rate = mp.mpf(1e-30)
        raw = [
            rate ** (mp.mpf(2.5) - k) * mp.gammainc(k - mp.mpf(2.5), rate)
            for k in range(5)
        ]
        mean = raw[1] / raw[0]
        exact = [
            sum(mp.binomial(k, j) * raw[j] * (-mean) ** (k - j) for j in range(k + 1))
            / raw[0]
            for k in (2, 3, 4)
        ]
    moments = post.post_central_moment([2, 3, 4], log=False)
    np.testing.assert_allclose(
        [moments[k] for k in (2, 3, 4)], [float(x) for x in exact], rtol=1e-11
    )


def test_a_central_moment_that_diverges_is_refused():
    """A half-Cauchy prior with ``b = 0``, whose tail index is not declared."""
    prior = MGFPrior(
        name="half-Cauchy",
        logpdf_func=lambda theta: np.log(2 / np.pi) - np.log1p(theta**2),
    )
    post = MGFDerivative(prior, [1.0], likelihood="normal", mean=1.0)

    with pytest.raises(ValueError, match="does not exist"):
        post.post_central_moment(2)


@pytest.mark.parametrize("count", [3, 90])
def test_central_moments_with_one_narrow_component(count):
    """A mode of relative width 0.003, far from the posterior or under it."""
    shape, scale = 1 / 0.003**2, 3 * 0.003**2

    def log_density(theta):
        return np.logaddexp(
            st.gamma.logpdf(theta, shape, scale=scale), st.gamma.logpdf(theta, 2.0)
        ) - np.log(2.0)

    prior = MGFPrior(
        name="spike and slab",
        logpdf_func=log_density,
        breakpoints=(2.946, 3.0, 3.054),
    )
    post = MGFDerivative(prior, [count], likelihood="poisson", scale=30.0)

    with mp.workdps(40):
        # Each component is conjugate; the weights are their evidences.
        parts = []
        for a, b in ((mp.mpf(shape), 1 / mp.mpf(scale)), (mp.mpf(2), mp.mpf(1))):
            log_weight = a * mp.log(b) - mp.loggamma(a) + mp.loggamma(a + count)
            log_weight -= (a + count) * mp.log(b + 30)
            parts.append((log_weight, (a + count) / (b + 30), a + count, b + 30))
        top = max(part[0] for part in parts)
        weights = [mp.exp(part[0] - top) for part in parts]
        total = sum(weights)
        first = sum(w * p[1] for w, p in zip(weights, parts, strict=True)) / total
        second = sum(
            w * p[2] * (p[2] + 1) / p[3] ** 2
            for w, p in zip(weights, parts, strict=True)
        )
        exact = float(second / total - first**2)
    assert post.post_central_moment(2, log=False) == pytest.approx(exact, rel=1e-8)


@pytest.mark.parametrize("order", [np.int64(3), 3.0, np.array(3)])
def test_a_central_moment_order_may_be_any_whole_number(order):
    post = _gamma_posterior()
    assert post.post_central_moment(order) == post.post_central_moment(3)


def test_the_shape_of_the_moment_orders_is_kept():
    post = _gamma_posterior()
    orders = np.array([[1, 2], [3, 4]])
    exact = np.vectorize(lambda k: EXACT.moment(int(k)))(orders)

    assert post.post_raw_moment(orders, log=False) == pytest.approx(exact, rel=1e-10)
    assert isinstance(post.post_raw_moment(np.array(2)), float)
    assert post.post_central_moment([]) == {}


def test_only_a_high_order_warns(recwarn):
    post = _gamma_posterior()

    post.post_central_moment()
    post.post_raw_moment([0, 0.5, 4])
    assert not recwarn.list

    with pytest.warns(RuntimeWarning, match="high-order"):
        post.post_raw_moment(4.5)


# ==========================================================================
# The posterior MGF
# ==========================================================================
@pytest.mark.parametrize("total", [20, 40, 60])
def test_the_mgf_does_not_cancel_for_a_uniform_prior(total):
    """Substituting into the differentiated MGF gave 21.7 at 60, for 0.59."""
    post = MGFDerivative(registry_prior("uniform", a=0.5, b=2.0), [total])
    mp.mp.dps = 30

    def integral(rate):
        return mp.quad(lambda x: x**total * mp.exp(-rate * x), [0.5, 1.0, 2.0])

    exact = float(mp.log(integral(0.7) / integral(1.0)))
    assert post.post_mgf(0.3) == pytest.approx(exact, rel=1e-10)


@pytest.mark.parametrize(
    ("name", "params", "density", "points"),
    [
        ("uniform", {"a": 0.5, "b": 2.0}, lambda x: 1, [0.5, 2.0]),
        ("pareto", {"alpha": 6.5, "xi": 1.0}, lambda x: x**-7.5, [1, 2, 5, mp.inf]),
    ],
)
def test_the_mgf_and_density_exist_when_b_is_zero(name, params, density, points):
    """Every observation equals the known mean, so the posterior sits at t = 0."""
    post = MGFDerivative(
        registry_prior(name, **params), [1.5, 1.5], likelihood="laplace", mean=1.5
    )
    mass, _ = _quadrature(lambda x: x**2 * density(x), points)
    tilted, _ = _quadrature(lambda x: x**2 * density(x) * mp.exp(-x), points)
    log_mgf = float(mp.log(tilted / mass))
    log_density = float(mp.log(mp.mpf(1.2) ** 2 * density(mp.mpf(1.2)) / mass))
    x = sp.Symbol("x")

    assert post.post_mgf(-1.0) == pytest.approx(log_mgf, rel=1e-9)
    assert float(post.post_mgf(x).subs(x, -1.0)) == pytest.approx(log_mgf, rel=1e-9)
    assert float(post.post_density(x).subs(x, 1.2)) == pytest.approx(
        log_density, rel=1e-9
    )


def test_the_jax_backend_returns_numpy_arrays_on_both_scales():
    post = _gamma_posterior([1, 0, 1], method="jax")
    shape = SHAPE + 2
    points = np.array([-0.5, 1.5])
    exact = shape * np.log(POST_RATE / (POST_RATE - points))

    for log, expected in ((True, exact), (False, np.exp(exact))):
        values = post.post_mgf(points, log=log)
        assert type(values) is np.ndarray
        assert values == pytest.approx(expected, rel=1e-10)
    moments = post.post_raw_moment([1, 2], log=False, numerator_method="jax")
    assert moments == pytest.approx(
        [shape / POST_RATE, shape * (shape + 1) / POST_RATE**2], rel=1e-10
    )


# ==========================================================================
# The posterior CDF
# ==========================================================================
def test_the_cdf_is_zero_below_the_support_on_the_symbolic_route():
    """The Pareto expression continues below xi, where it is negative."""
    prior = registry_prior("pareto", alpha=2.5, xi=1.2)
    post = MGFDerivative(prior, [1, 2], method="symbolic")
    mass, _ = _quadrature(lambda x: x**-0.5 * mp.exp(-2 * x), [1.2, 2, 5, 40])
    below, _ = _quadrature(lambda x: x**-0.5 * mp.exp(-2 * x), [1.2, 1.7])

    cdf = post.post_cdf([0.7, 1.2, 1.7], log=False)

    assert cdf[0] == 0.0
    assert cdf[1] == pytest.approx(0.0, abs=1e-14)
    assert cdf[2] == pytest.approx(float(below / mass), rel=1e-10)


@pytest.mark.parametrize("method", ["post_cdf", "post_density", "post_mgf"])
@pytest.mark.parametrize("points", [np.nan, [0.5, np.nan]], ids=["scalar", "array"])
def test_nan_points_are_refused(method, points):
    with pytest.raises(ValueError, match="NaN"):
        getattr(_gamma_posterior(), method)(points)


@pytest.mark.parametrize("method", ["post_quantile", "post_interval"])
@pytest.mark.parametrize("points", [np.nan, [0.5, np.nan]], ids=["scalar", "array"])
def test_nan_probabilities_are_refused(method, points):
    with pytest.raises(ValueError, match=r"must be"):
        getattr(_gamma_posterior(), method)(points)


def test_the_density_is_zero_at_infinity():
    density = _gamma_posterior().post_density([np.inf, 1.0], log=False)
    assert density == pytest.approx([0.0, EXACT.pdf(1.0)], rel=1e-12)


# ==========================================================================
# Quantiles, intervals and samples
# ==========================================================================
@pytest.mark.parametrize("p", [1e-20, 1e-12, 1e-8, 0.2, 0.8, 1 - 1e-6, 1 - 1e-9])
def test_quantiles_far_into_both_tails(p):
    # `1 - p` is exact, and `isf` keeps the digits that `ppf` loses.
    exact = EXACT.ppf(p) if p < 0.5 else EXACT.isf(1.0 - p)

    assert _gamma_posterior().post_quantile(p) == pytest.approx(exact, rel=1e-8)


@pytest.mark.parametrize("scale", [1e-6, 1e3, 1e7, 1e9])
def test_intervals_and_samples_do_not_depend_on_the_unit_of_theta(scale):
    post = _gamma_posterior(rate=RATE * scale, scale=EXPOSURE * scale)
    probabilities = np.array([0.02, 0.4, 0.93])

    low, high = post.post_interval(0.9)
    draws = post.post_sample(u=probabilities)

    assert [low * scale, high * scale] == pytest.approx(
        EXACT.ppf([0.05, 0.95]), rel=1e-8
    )
    assert draws * scale == pytest.approx(EXACT.ppf(probabilities), rel=1e-8)


@pytest.mark.parametrize(
    "root_method", ["auto", "bisectioned-newton-np", "bisection-np", "newton-np"]
)
def test_every_root_method_offered_finds_the_quantile(root_method):
    probabilities = np.array([0.03, 0.31, 0.5, 0.77, 0.96])
    post = _gamma_posterior()

    batch = post.post_quantile(probabilities, root_method=root_method)
    single = [post.post_quantile(p, root_method=root_method) for p in probabilities]

    assert batch == pytest.approx(EXACT.ppf(probabilities), rel=1e-7)
    assert single == pytest.approx(EXACT.ppf(probabilities), rel=1e-7)


@pytest.mark.parametrize(
    "root_method", ["bisectioned-newton-jax", "newton-jax", "bisection-jax"]
)
def test_jax_root_methods_are_refused_with_the_reason(root_method):
    with pytest.raises(ValueError, match=f"{root_method}.*traces the function"):
        _gamma_posterior().post_quantile(0.4, root_method=root_method)


def test_a_strong_prior_far_from_the_data():
    """The likelihood alone peaks at 1/2; the posterior is at 25 000."""
    post = _gamma_posterior([0, 1], shape=5e4, rate=1.0, scale=0.5)
    exact = st.gamma(5e4 + 1, scale=0.5)

    p = np.array([1e-6, 0.3, 0.999])
    assert post.post_quantile(p) == pytest.approx(exact.ppf(p), rel=1e-8)


def test_quantiles_of_a_power_law_tail():
    post = MGFDerivative(
        registry_prior("pareto", alpha=2.5, xi=1.0),
        [2.0],
        likelihood="laplace",
        mean=2.0,
    )
    p = np.array([0.001, 0.5, 0.999, 1 - 1e-7])

    assert post.post_quantile(p) == pytest.approx(st.pareto(1.5).isf(1 - p), rel=1e-8)


def test_quantiles_next_to_the_ends_of_a_bounded_support():
    a, b = 0.5, 2.0
    post = MGFDerivative(registry_prior("uniform", a=a, b=b), [1, 2])
    mass, _ = _quadrature(lambda x: x**3 * mp.exp(-2 * x), [a, b])

    low, high = post.post_quantile([1e-4, 1 - 1e-7])

    below, _ = _quadrature(lambda x: x**3 * mp.exp(-2 * x), [a, low])
    above, _ = _quadrature(lambda x: x**3 * mp.exp(-2 * x), [high, b])
    assert float(below / mass) == pytest.approx(1e-4, rel=1e-7)
    assert float(above / mass) == pytest.approx(1e-7, rel=1e-6)


@pytest.mark.parametrize("bracket", [(2.0, 5.0), (0.01, 0.4), (0.4, 0.01)])
def test_a_bracket_without_the_quantile_is_refused(bracket):
    lower, upper = bracket
    with pytest.raises(ValueError, match=r"does not contain"):
        _gamma_posterior().post_quantile(0.5, lower=lower, upper=upper)


def test_one_end_of_the_bracket_may_be_given_alone():
    post = _gamma_posterior()

    assert post.post_quantile(0.5, lower=0.2) == pytest.approx(EXACT.ppf(0.5))
    assert post.post_quantile(0.5, upper=9.0) == pytest.approx(EXACT.ppf(0.5))
    with pytest.raises(ValueError, match="does not contain"):
        post.post_quantile(0.5, lower=3.0)


def test_running_out_of_iterations_raises():
    with pytest.raises(RuntimeError, match="did not converge in 3 iterations"):
        _gamma_posterior().post_quantile(
            [0.1, 0.6], root_method="bisection-np", lower=0.1, upper=6.0, maxiter=3
        )


def test_an_exception_inside_the_cdf_reaches_the_caller(monkeypatch):
    post = _gamma_posterior()

    def broken(*args, **kwargs):
        raise ZeroDivisionError("inside the CDF")

    monkeypatch.setattr(post, "post_cdf", broken)
    with pytest.raises(ZeroDivisionError, match="inside the CDF"):
        post.post_quantile(0.4)


def test_sampling_costs_few_evaluations_of_the_cdf(monkeypatch):
    """Counted rather than timed: about one threshold per draw, once 79."""
    post = _gamma_posterior()
    evaluated = []
    original = post.post_cdf

    def counting(u_val, *args, **kwargs):
        evaluated.append(np.size(u_val))
        return original(u_val, *args, **kwargs)

    monkeypatch.setattr(post, "post_cdf", counting)
    uniforms = np.random.default_rng(3).random(40)
    draws = post.post_sample(40, rng=np.random.default_rng(3))

    assert draws == pytest.approx(EXACT.ppf(uniforms), rel=1e-8)
    assert sum(evaluated) <= 3 * draws.size


def test_two_dimensional_levels_are_refused():
    with pytest.raises(ValueError, match="one-dimensional"):
        _gamma_posterior().post_interval([[0.5, 0.9]])


# ==========================================================================
# The table behind them
# ==========================================================================
def test_the_table_refuses_a_density_that_is_noise():
    noise = np.random.default_rng(0)

    with pytest.raises(RuntimeError, match="cannot be resolved"):
        PosteriorTable(
            MGFPrior(logpdf_func=lambda x: noise.normal(size=np.shape(x))), 1.0, -1.0
        )


def test_the_table_finds_a_support_that_its_scan_misses():
    low, high = 1.01, 1.02

    def log_density(x):
        return np.where((x >= low) & (x <= high), 0.0, -np.inf)

    table = PosteriorTable(MGFPrior(logpdf_func=log_density), 3.0, -2.0)
    _, exact = _quadrature(lambda x: x**3 * mp.exp(-2 * x), [low, high])

    assert table.moments_about_mean(2)[2] == pytest.approx(exact[2], rel=1e-10)


def test_the_table_reports_a_moment_lost_to_rounding():
    """At a shape of 1e11 the density is known to 1e-4, and the skewness is 6e-6."""
    exact = st.gamma(1e11, scale=1e-11)
    table = PosteriorTable(MGFPrior(logpdf_func=exact.logpdf), 1.0, 0.0)

    assert table.moments_about_mean(2)[2] == pytest.approx(1e-11, rel=1e-3)
    with pytest.raises(ValueError, match="too narrow"):
        table.moments_about_mean(3)


# ==========================================================================
# The solvers on their own
# ==========================================================================
@pytest.mark.parametrize(
    "solver", ["bisectioned_newton_np", "bisectioned_newton_jax"], ids=["numpy", "jax"]
)
def test_safeguarded_newton_from_the_middle_of_the_bracket(solver):
    """The first Newton step leaves the bracket and is replaced by its middle.

    That is where the iteration started, which is not a sign of convergence.
    """
    import jax.numpy as jnp

    xp = np if solver.endswith("np") else jnp
    root = getattr(root_finding, solver)(
        lambda x: xp.tanh(5 * (x - 3)),
        lambda x: 5 / xp.cosh(5 * (x - 3)) ** 2,
        np.array([5.0]),
        np.array([0.0]),
        np.array([10.0]),
    )
    assert np.asarray(root) == pytest.approx([3.0], rel=1e-8)


def test_the_jax_solver_stays_at_a_root_it_has_found():
    """With every step inside a one-sided bracket, 10 steps are ample."""
    root = root_finding.bisectioned_newton_jax(
        lambda x: x**3 - 2,
        lambda x: 3 * x**2,
        np.array([1.3, 2.0]),
        np.array([0.0, 0.0]),
        np.array([3.0, 9.0]),
        maxiter=10,
    )
    assert np.asarray(root) == pytest.approx([2 ** (1 / 3)] * 2, rel=1e-12)


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_the_step_tolerance_is_relative(scale):
    """`tol` is out of reach here, so that the step decides."""
    root = np.array([0.3, 2.0]) * scale
    found = root_finding.bisectioned_newton_np(
        lambda x: np.expm1((x - root) / scale),
        lambda x: np.exp((x - root) / scale) / scale,
        np.array([3.0, 3.0]) * scale,
        np.zeros(2),
        np.array([9.0, 9.0]) * scale,
        tol=0.0,
        rel_tol=1e-6,
    )
    assert found == pytest.approx(root, rel=1e-6, abs=0.0)


def test_every_probability_is_solved_in_few_steps():
    exact = st.gamma(3.7, scale=0.4)
    for p in np.linspace(0.01, 0.99, 99):
        calls = []

        def f(x, p=p, calls=calls):
            calls.append(x)
            return exact.cdf(x) - p

        root = root_finding.bisectioned_newton_np(
            f, exact.pdf, np.array([4.0]), np.array([1e-3]), np.array([8.0])
        )
        assert root == pytest.approx([exact.ppf(p)], rel=1e-6)
        assert len(calls) <= 15


@pytest.mark.parametrize("solver", ["bisection_np", "bisectioned_newton_np"])
@pytest.mark.parametrize("bracket", [(0.0, 1.0), (1.5, 3.0)])
def test_a_bracket_without_a_sign_change_is_refused(solver, bracket):
    lower, upper = (np.array([end]) for end in bracket)
    arguments = [lambda x: x**2 - 2]
    if solver == "bisectioned_newton_np":
        arguments += [lambda x: 2 * x, 0.5 * (lower + upper)]

    with pytest.raises(ValueError, match="does not change sign"):
        getattr(root_finding, solver)(*arguments, lower, upper)


def test_newton_without_a_bracket_reports_divergence():
    with pytest.raises(RuntimeError, match=r"newton_np"):
        root_finding.newton_np(
            np.arctan, lambda x: 1 / (1 + x**2), np.array([3.0]), maxiter=20
        )


@pytest.mark.parametrize(
    ("arguments", "missing"),
    [
        ({"root_method": "bisection-np"}, "lower, upper"),
        ({"root_method": "newton-np", "x0": 1.0}, "df"),
        ({}, "needs a bracket"),
    ],
)
def test_missing_arguments_are_named(arguments, missing):
    with pytest.raises(ValueError, match=missing):
        root_finding.solve_root(lambda x: x - 1.0, **arguments)


def test_auto_uses_what_it_is_given():
    f = lambda x: x**2 - 2  # noqa: E731
    bracket = {"lower": np.array([0.0]), "upper": np.array([2.0])}

    assert root_finding.solve_root(f, **bracket) == pytest.approx([2**0.5])
    assert root_finding.solve_root(f, df=lambda x: 2 * x, x0=1.0) == pytest.approx(
        2**0.5
    )


@pytest.mark.parametrize("root_method", ["auto", "bisection-np", "bisection-jax"])
def test_solve_root_does_not_hide_an_exception(root_method):
    def f(x):
        raise KeyError("inside f")

    with pytest.raises(KeyError, match="inside f"):
        root_finding.solve_root(
            f, lower=np.array([0.0]), upper=np.array([1.0]), root_method=root_method
        )


# ==========================================================================
# The table on priors that are hard to integrate
# ==========================================================================
def test_a_nearly_improper_prior_keeps_its_mass_near_zero():
    """Half of Gamma(0.001, 3.001) lies below the smallest float64."""
    post = MGFDerivative(
        registry_prior("gamma", alpha=0.001, beta=0.001),
        [0, 0, 0],
        likelihood="poisson",
    )
    exact = st.gamma(0.001, scale=1 / 3.001)

    assert post.post_central_moment(2, log=False) == pytest.approx(
        exact.var(), rel=1e-9
    )
    p = np.array([0.9996, 0.9999, 0.99999])
    assert post.post_quantile(p) == pytest.approx(exact.isf(1 - p), rel=1e-8)


def test_central_moments_see_every_declared_mode():
    """Half the mass is a peak of width 1e-3 at 100, the other half is near 2."""

    def log_density(theta):
        return np.logaddexp(
            st.norm.logpdf(theta, 2.0, 0.2), st.norm.logpdf(theta, 100.0, 0.001)
        ) - np.log(2.0)

    prior = MGFPrior(
        name="two modes",
        logpdf_func=log_density,
        pdf_func=lambda theta: np.exp(log_density(theta)),
        support=(1e-6, 1000.0),
        breakpoints=(50.0, 99.9, 100.1),
    )
    post = MGFDerivative(prior, [2.0, 2.0], likelihood="laplace", mean=2.0)

    # b = 0 and a = 2, so the posterior weights are those of E[theta^2].
    raw = [
        [st.norm(mean, sd).expect(lambda x, k=k: x**k) for k in (2, 3, 4)]
        for mean, sd in ((2.0, 0.2), (100.0, 0.001))
    ]
    m2, m3, m4 = np.sum(raw, axis=0)
    expected = m4 / m2 - (m3 / m2) ** 2
    assert post.post_central_moment(2, log=False) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("name", "params", "edge"),
    [
        ("uniform", {"a": 0.5, "b": 2.0}, 0.5),
        ("uniform", {"a": 10.0, "b": 1000.0}, 10.0),
        ("pareto", {"alpha": 2.5, "xi": 1.0}, 1.0),
        ("heaviside", {"k": 0.5}, 0.5),
        ("broken power law", None, 0.4),
    ],
)
def test_quantiles_next_to_the_start_of_the_support(name, params, edge):
    """There ``theta - edge`` is ``p`` over the density at the edge."""
    prior = registry_prior(name, **(params or PRIOR_PARAMS[name]))
    post = MGFDerivative(prior, [1, 2, 3], likelihood="poisson")

    p = np.array([1e-300, 1e-30, 1e-15, 1e-13])
    quantiles = post.post_quantile(p)

    assert np.all(np.diff(quantiles) >= 0.0)
    density = post.post_density(edge * (1 + 1e-9), log=False)
    np.testing.assert_allclose(quantiles, edge + p / density, rtol=1e-12)
    gap = 1e-9 / density
    assert post.post_quantile(1e-9) - edge == pytest.approx(gap, rel=1e-3)
    assert post.post_cdf(edge + gap, log=False) == pytest.approx(1e-9, rel=1e-3)


def test_no_probability_is_added_at_the_end_of_a_cell():
    """A rounding there exceeds the probability of an extreme quantile."""
    for start in np.geomspace(0.01, 1e3, 40):
        params = {"gamma1": 0.5, "gamma2": 2.5, "g1": start, "g2": 3 * start}
        prior = MGFPrior.from_registry("broken power law", params=params)
        post = MGFDerivative(prior, [1, 2, 3], likelihood="poisson", scale=1 / start)
        table = post._posterior_table
        cells = np.arange(table.edges.size - 1)

        below = table._log_tail(table.edges[:-1], cells, upper=False)
        np.testing.assert_array_equal(below, table.log_cdf[:-1])
        above = table._log_tail(table.edges[1:], cells, upper=True)
        np.testing.assert_array_equal(above, table.log_sf[1:])


@pytest.mark.parametrize("name", ["uniform", "heaviside"])
def test_the_symbolic_cdf_within_rounding_of_the_start_of_the_support(name):
    """The differentiated incomplete MGF has no correct digit left there."""
    post = MGFDerivative(registry_prior(name), [1, 2], method="symbolic")
    assert post.post_cdf(np.nextafter(0.5, 1.0)) == -math.inf
