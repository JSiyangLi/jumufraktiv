"""The functions a prior module supplies, one property at a time.

Values are compared with closed forms or quadrature written here in mpmath.
Shapes and refusals are checked over the whole registry.
"""

import math

import jax
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from canonical import registry_prior
from prior_references import PRIOR_REFERENCES, names_where

from conftest import PRIOR_PARAMS
from jumufraktiv.derivativeDispatch import mgfDerivative
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior


# ==========================================================================
# Shapes
# ==========================================================================
@pytest.mark.parametrize("name", sorted(PRIOR_PARAMS))
def test_every_numeric_function_keeps_the_shape_of_its_argument(name):
    prior = registry_prior(name)
    t = np.array([[-1.5, -2.0, -0.3], [-700.0, -1e-6, -4.0]])
    theta = np.array([[0.2, 0.7, 1.0], [1.4, 1.9, 30.0]])

    functions = [
        (prior.mgf, t),
        (prior.cgf, t),
        (prior.pdf_func, theta),
        (prior.logpdf_func, theta),
    ]
    if prior.has_iMGF():
        functions += [
            (lambda v: prior.imgf(v, 1.7), t),
            (lambda v: prior.logimgf(-1.5, v), theta),
        ]
        assert prior.logimgf(t[:, :1], theta[:1]).shape == (2, 3)
    for function, points in functions:
        batch = function(points)
        assert batch.shape == points.shape
        singly = [function(float(v)) for v in points.ravel()]
        assert all(np.ndim(v) == 0 for v in singly)
        np.testing.assert_allclose(batch.ravel(), singly, rtol=1e-14)
        assert function(np.array([])).shape == (0,)


# ==========================================================================
# The ends of the support, and the origin
# ==========================================================================
#: An improper prior has no MGF at the origin.
END_CASES = [
    (name, t)
    for name in names_where(incomplete_mgf=True)
    for t in (0.0, -1e-9, -1.3, -400.0)
    if t < 0.0 or PRIOR_REFERENCES[name].proper
]


@pytest.mark.parametrize(("name", "t"), END_CASES)
def test_the_incomplete_mgf_at_the_ends_of_the_support(name, t):
    """Nothing below the support, and the complete MGF at infinity."""
    prior = registry_prior(name)
    lower = float(PRIOR_REFERENCES[name].points[0])

    assert prior.logimgf(t, lower) == -math.inf
    assert prior.logimgf(t, 0.5 * lower - 0.1) == -math.inf
    assert prior.imgf(t, 0.5 * lower) == 0.0
    assert prior.logimgf(t, math.inf) == pytest.approx(prior.cgf(t), abs=1e-13)


@pytest.mark.parametrize("name", ["broken power law", "gamma", "pareto", "uniform"])
def test_a_proper_prior_has_unit_mass(name):
    prior = registry_prior(name)
    assert prior.cgf(0.0) == 0.0
    assert prior.mgf(0.0) == 1.0


# ==========================================================================
# Pareto
# ==========================================================================
def _pareto_log_mgf(alpha, z):
    """``log E[exp(-z X)]`` for Pareto(alpha, 1), integrated over ``x - 1``."""
    with mp.workdps(30):
        alpha, z = mp.mpf(alpha), mp.mpf(z)
        width = 1 / (alpha + 1 + z)
        cuts = [0, *(width * k for k in (1, 3, 10, 30, 100)), mp.inf]
        total = mp.quad(lambda s: (1 + s) ** (-alpha - 1) * mp.exp(-z * s), cuts)
        return float(mp.log(alpha * total) - z)


@pytest.mark.parametrize("alpha", [0.7, 30.0, 40.0, 50.0, 100.0, 1000.0])
def test_the_pareto_cgf_for_steep_slopes(alpha):
    prior = registry_prior("pareto", alpha=alpha, xi=0.2)
    z = np.array([1e-3, 0.4, 1.0, 5.0, 30.0, 179.0, 300.0, 1e3, 1e5])
    expected = [_pareto_log_mgf(alpha, v) for v in z]
    values = [prior.cgf(float(v)) for v in -z / 0.2]
    np.testing.assert_allclose(values, expected, rtol=1e-13, atol=1e-11)


@pytest.mark.parametrize("method", ["symbolic", "bell"])
@pytest.mark.parametrize(("alpha", "t"), [(50.0, -150.0), (100.0, -300.0)])
def test_the_differentiating_routes_for_a_steep_pareto(method, alpha, t):
    """Order 1 lowers the slope by one: ``M'(t) = alpha/(alpha-1) M_{alpha-1}(t)``."""
    prior = registry_prior("pareto", alpha=alpha, xi=1.0)
    log_abs, sign = mgfDerivative(1, prior, t=t, method=method)
    expected = math.log(alpha / (alpha - 1)) + _pareto_log_mgf(alpha - 1, -t)
    assert sign == 1
    assert log_abs == pytest.approx(expected, abs=1e-9)


def test_the_pareto_incomplete_mgf_just_above_the_scale():
    """``M(t, xi + g)`` is ``alpha / xi * g * exp(t xi)`` to first order."""
    prior = registry_prior("pareto", alpha=2.5, xi=0.2)
    u = 0.2 * (1 + 1e-12)
    gap = u - 0.2
    for t in (0.0, -3.0, -200.0):
        expected = math.log(2.5 / 0.2 * gap) + 0.2 * t
        assert prior.logimgf(t, u) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    ("alpha", "xi", "t", "u"),
    [
        # Steep, where a difference of incomplete gammas is off by 50 nats.
        (50.0, 1.0, -150.0, 1.5),
        # The mass of an interval 2e-13 wide.
        (2.5, 0.2, -4.0, 0.2 * (1 + 1e-12)),
        # The two incomplete gammas are infinite.
        (2.5, 1.0, 0.0, 3.0),
    ],
)
def test_the_symbolic_pareto_incomplete_mgf(alpha, xi, t, u):
    log_abs, _ = mgfDerivative(
        0,
        registry_prior("pareto", alpha=alpha, xi=xi),
        "symbolic",
        t=t,
        u=u,
        complete=False,
    )

    with mp.workdps(40):
        a, low, high = mp.mpf(alpha), mp.mpf(xi), mp.mpf(u)
        # As a fraction of the interval, so that a narrow one is resolved.
        mass = mp.quad(
            lambda v: (
                mp.exp(t * (high - low) * v) * (1 + (high - low) * v / low) ** (-a - 1)
            ),
            [0, 0.05, 0.3, 1],
        )
        expected = mp.log(a * (high - low) / low * mass) + t * low
    assert log_abs == pytest.approx(float(expected), abs=1e-9)


@pytest.mark.parametrize("name", ["broken power law", "gamma", "pareto", "uniform"])
def test_a_nan_truncation_stays_nan(name):
    assert math.isnan(registry_prior(name).logimgf(-1.0, math.nan))


# ==========================================================================
# Uniform and Heaviside
# ==========================================================================
def _uniform_log_mgf(t, a, b):
    with mp.workdps(60):
        t, a, b = mp.mpf(t), mp.mpf(a), mp.mpf(b)
        if t == 0:
            return 0.0
        return float(mp.log((mp.exp(t * b) - mp.exp(t * a)) / (t * (b - a))))


UNIFORM_T = [
    0.0,
    1e-18,
    -1e-18,
    5e-13,
    -1e-12,
    0.9,
    -1.0,
    2.7,
    -2.7,
    40.0,
    -800.0,
    -1e5,
]


@pytest.mark.parametrize(("a", "b"), [(1.0, 2.0), (0.0, 0.3), (1.0, 1.0 + 1e-9)])
def test_the_uniform_cgf_in_both_backends(a, b):
    prior = registry_prior("uniform", a=a, b=b)
    for t in UNIFORM_T:
        expected = _uniform_log_mgf(t, a, b)
        for value in (prior.cgf(t), float(prior.cgf_jax(t))):
            assert value == pytest.approx(expected, rel=1e-13, abs=1e-14)


def test_the_uniform_incomplete_mgf_in_both_backends():
    a, b, u = 1.0, 2.0, 1.4
    prior = registry_prior("uniform", a=a, b=b)
    for t in UNIFORM_T:
        expected = math.log((u - a) / (b - a)) + _uniform_log_mgf(t, a, u)
        for value in (prior.logimgf(t, u), float(prior.logimgf_jax(t, u))):
            assert value == pytest.approx(expected, rel=1e-13)


@pytest.mark.parametrize("t", [0.0, -1e-6, -0.7, -2.1])
@pytest.mark.parametrize("order", [1, 2, 6])
def test_jax_differentiates_the_uniform_mgf_at_and_near_the_origin(order, t):
    """At the origin the derivative is the raw moment."""
    with mp.workdps(40):
        expected = mp.quad(lambda x: x**order * mp.exp(t * x) / 1.5, [0.5, 2.0])
    log_abs, sign = mgfDerivative(order, registry_prior("uniform"), t=t, method="jax")
    assert int(sign) == 1
    assert float(log_abs) == pytest.approx(float(mp.log(expected)), abs=1e-9)


@pytest.mark.parametrize("t", [-1e-6, -1.0, -800.0, -1e5])
def test_the_heaviside_log_functions_in_both_backends(t):
    k, u = 1.0, 1.4
    prior = registry_prior("heaviside", k=k)
    with mp.workdps(60):
        whole = mp.exp(mp.mpf(t) * k) / -t
        part = whole * -mp.expm1(mp.mpf(t) * (mp.mpf(u) - k))
        whole, part = float(mp.log(whole)), float(mp.log(part))
    for value in (prior.cgf(t), float(prior.cgf_jax(t))):
        assert value == pytest.approx(whole, rel=1e-14)
    for value in (prior.logimgf(t, u), float(prior.logimgf_jax(t, u))):
        assert value == pytest.approx(part, rel=1e-13)


# ==========================================================================
# Gamma
# ==========================================================================
def test_the_gamma_incomplete_mgf_where_the_cdf_underflows():
    """``P(300, 3)`` is near 1e-473."""
    prior = registry_prior("gamma", alpha=300.0, beta=1e9)
    for t, u in ((0.0, 3e-9), (-2e9, 3e-9), (0.0, 1e-7)):
        with mp.workdps(40):
            rate = mp.mpf(10) ** 9 - mp.mpf(t)
            tail = mp.gammainc(300, 0, rate * mp.mpf(u), regularized=True)
            expected = float(300 * mp.log(mp.mpf(10) ** 9 / rate) + mp.log(tail))
        assert prior.logimgf(t, u) == pytest.approx(expected, rel=1e-13)
        assert float(prior.logimgf_jax(t, u)) == pytest.approx(expected, rel=1e-13)


def test_jax_differentiates_the_gamma_tail():
    """``d/dt log M(t, u)`` is the mean of ``theta`` given ``theta <= u``."""
    prior = registry_prior("gamma", alpha=300.0, beta=1e9)
    with mp.workdps(40):
        weight = mp.gammainc(301, 0, 3) / mp.gammainc(300, 0, 3) / mp.mpf(10) ** 9
    slope = jax.grad(lambda t: prior.logimgf_jax(t, 3e-9))(0.0)
    assert float(slope) == pytest.approx(float(weight), rel=1e-12)


# ==========================================================================
# Hyperparameters
# ==========================================================================
@pytest.mark.parametrize("name", sorted(PRIOR_PARAMS))
def test_a_missing_or_unknown_hyperparameter_is_named(name):
    first = next(iter(PRIOR_PARAMS[name]))
    others = {key: v for key, v in PRIOR_PARAMS[name].items() if key != first}

    with pytest.raises(ValueError, match=f"'{name}'.*missing {first}"):
        MGFPrior.from_registry(name, params=others)
    with pytest.raises(ValueError, match=f"'{name}'.*unknown extra"):
        MGFPrior.from_registry(name, params={**PRIOR_PARAMS[name], "extra": 1.0})


@pytest.mark.parametrize(
    ("name", "changes", "named"),
    [
        ("beta prime", {"a": 0.0}, "a"),
        ("beta prime", {"b": -3.1}, "b"),
        ("beta prime", {"scale": 0.0}, "scale"),
        ("gamma", {"alpha": -1.0}, "alpha"),
        ("gamma", {"alpha": 0.0}, "alpha"),
        ("gamma", {"beta": -3.0}, "beta"),
        ("gamma", {"beta": 0}, "beta"),
        ("pareto", {"alpha": -0.5}, "alpha"),
        ("pareto", {"xi": 0.0}, "xi"),
        ("uniform", {"a": 2.0, "b": 1.0}, "a and b"),
        ("uniform", {"a": 1.0, "b": 1.0}, "a and b"),
        ("uniform", {"a": -1.0}, "a and b"),
        ("heaviside", {"k": -1.0}, "k"),
        ("power", {"power": 0.0}, "power"),
        ("power", {"power": 9e-301}, "power"),
        ("power", {"power": 1.1e5}, "power"),
        ("truncated log uniform", {"lower": 0.0}, "lower"),
        ("broken power law", {"gamma1": 0.0}, "gamma1"),
        ("broken power law", {"gamma2": -2.0}, "gamma2"),
        ("broken power law", {"g1": 0.0}, "g1"),
        ("broken power law", {"g1": 1.5}, "g1 and g2"),
        ("broken power law", {"g1": 2.0}, "g1 and g2"),
        ("lognormal", {"sigma": 0.0}, "sigma"),
        ("lognormal", {"sigma": -0.8}, "sigma"),
        ("weibull", {"shape": 0.0}, "shape"),
        ("weibull", {"scale": -1.3}, "scale"),
        ("generalized inverse gaussian", {"chi": 0.0}, "chi"),
        ("generalized inverse gaussian", {"psi": -2.6}, "psi"),
        ("truncated normal", {"sigma": 0.0}, "sigma"),
        ("truncated normal", {"lower": -1e-300}, "lower"),
        ("burr xii", {"c": 0.0}, "c"),
        ("burr xii", {"k": -2.5}, "k"),
        ("burr xii", {"scale": 0.0}, "scale"),
        ("tempered stable", {"alpha": 1.0}, "alpha"),
        ("tempered stable", {"lam": 0.0}, "lam"),
        ("tempered stable", {"delta": -2.1}, "delta"),
    ],
)
def test_a_hyperparameter_out_of_range_is_named(name, changes, named):
    with pytest.raises(ValueError, match=f"'{name}': {named} must"):
        MGFPrior.from_registry(name, params={**PRIOR_PARAMS[name], **changes})


@pytest.mark.parametrize("name", ["uniform", "heaviside"])
def test_a_support_starting_at_zero_is_accepted(name):
    lower = {"uniform": "a", "heaviside": "k"}[name]
    prior = registry_prior(name, **{**PRIOR_PARAMS[name], lower: 0})
    assert prior.pdf_func(0.1) > 0.0


@pytest.mark.parametrize("name", sorted(PRIOR_PARAMS))
def test_sympy_numbers_are_accepted_as_hyperparameters(name):
    exact = {
        key: [sp.Rational(str(v)) for v in value]
        if np.ndim(value)
        else sp.Rational(str(value))
        for key, value in PRIOR_PARAMS[name].items()
    }
    assert registry_prior(name, **exact).cgf(-0.9) == registry_prior(name).cgf(-0.9)


def test_a_prior_with_free_hyperparameters_still_goes_through_the_custom_route():
    from jumufraktiv.symbols import param, t, theta

    rate = param("rate")
    prior = MGFPrior(
        mgf_sym=rate / (rate - t), pdf_sym=rate * sp.exp(-rate * theta), params={}
    ).as_MGFPrior()
    expression = mgfDerivative(1, prior, method="symbolic")
    assert sp.simplify(expression - rate / (rate - t) ** 2) == 0


# ==========================================================================
# Through a posterior
# ==========================================================================
@pytest.mark.parametrize("method", ["symbolic", "bell"])
def test_the_posterior_cdf_of_a_broken_power_law_reaches_one(method):
    posterior = MGFDerivative(
        registry_prior("broken power law"),
        data=[1, 2],
        likelihood="poisson",
        scale=0.7,
        method=method,
    )
    assert posterior.post_cdf(math.inf) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("order", [0, 1, 3])
@pytest.mark.parametrize(("b", "rate"), [(1.0, 1e9), (1e3, 1e6), (1e4, 1e5)])
def test_the_jax_uniform_whose_support_starts_at_zero(order, b, rate):
    """``n! / (b rate**(n + 1))``, up to ``exp(-b rate)``."""
    log_abs, _ = mgfDerivative(
        order, registry_prior("uniform", a=0.0, b=b), "jax", t=-rate
    )

    expected = math.lgamma(order + 1) - math.log(b) - (order + 1) * math.log(rate)
    assert log_abs == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("name", "params", "t", "u"),
    [
        ("gamma", {"alpha": 2.0, "beta": 1.0}, 0.0, 1e-6),
        ("gamma", {"alpha": 0.3, "beta": 1.0}, -2.0, 1e-3),
        ("gamma", {"alpha": 50.0, "beta": 3.0}, -10.0, 0.05),
        ("heaviside", {"k": 0.0}, -1e-6, 1.0),
        ("heaviside", {"k": 0.5}, -1.0, 0.501),
    ],
)
@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_jax_derivatives_far_into_the_lower_tail(name, params, t, u, order):
    """Below ``u`` a derivative gains a factor ``u``, and no ``1 / (beta - t)``."""
    prior = registry_prior(name, **params)
    log_abs, _ = mgfDerivative(order, prior, "jax", t=t, u=u, complete=False)

    with mp.workdps(40):
        low = mp.mpf(params.get("k", 0.0))
        power, rate, constant = mp.mpf(order), -mp.mpf(t), mp.mpf(1)
        if name == "gamma":
            alpha, beta = mp.mpf(params["alpha"]), mp.mpf(params["beta"])
            power, rate = power + alpha - 1, rate + beta
            constant = beta**alpha / mp.gamma(alpha)
        # In v = theta**(power + 1), which takes out the singularity at 0.
        n = power + 1
        mass = mp.quad(
            lambda v: mp.exp(-rate * v ** (1 / n)) / n, [low**n, mp.mpf(u) ** n]
        )
        expected = float(mp.log(constant * mass))
    assert log_abs == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("t", [1.5, 4.0, 10.0, 60.0])
def test_the_jax_gamma_incomplete_mgf_beyond_its_rate(t):
    """At ``t > beta`` it is finite; the function gives it, or nan."""
    value = float(registry_prior("gamma", alpha=2.0, beta=1.0).logimgf_jax(t, 1.0))
    with mp.workdps(30):
        expected = float(mp.log(mp.quad(lambda x: x * mp.exp((t - 1) * x), [0, 1])))
    if t < 2.0:
        assert value == pytest.approx(expected, abs=1e-12)
    else:
        assert math.isnan(value)


def test_the_jax_gamma_incomplete_mgf_has_a_gradient_at_zero():
    imgf_jax = registry_prior("gamma", alpha=2.3, beta=1.5).imgf_jax
    assert float(jax.grad(imgf_jax, argnums=1)(-1.0, 0.0)) == 0.0


def test_the_jax_heaviside_incomplete_mgf_without_an_end():
    prior = registry_prior("heaviside", k=0.5)
    assert float(prior.logimgf_jax(-2.0, math.inf)) == pytest.approx(prior.cgf(-2.0))
    assert math.isnan(float(prior.logimgf_jax(0.5, 2.0)))
