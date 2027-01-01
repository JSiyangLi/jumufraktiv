"""Registry priors that leave out some of their closed forms.

A prior module has to supply a numeric density and nothing else. Four throwaway
priors are registered here, each without a different part: a symbolic MGF, both
symbolic forms and the numeric MGF, an incomplete MGF and a symbolic density, and
single numbers as hyperparameters. The Weibull prior of the package joins them, with
a shape at which its density is infinite at 0.

Every reference is an integral of the prior's density, written out in this file
and computed by mpmath or by Gauss-Legendre quadrature.
"""

import functools
import math

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from scipy import stats
from scipy.special import logsumexp

from jumufraktiv import MGFDerivative, MGFLinearModel, MGFPrior, mgfDerivative, registry
from jumufraktiv.derivativeDispatch import (
    mgfDerivative_fractional,
    mgfDerivative_integer,
)
from jumufraktiv.registry import make_prior_spec, read_hyperparameters
from jumufraktiv.symbols import param, r, t, theta, u


# ==========================================================================
# The throwaway priors
# ==========================================================================
def _half_normal(params):
    """A symbolic density and no form of the MGF. The density is not a logarithm."""
    (scale,) = read_hyperparameters("test half normal", params, ("scale",))
    frozen = stats.halfnorm(scale=scale)
    return make_prior_spec(
        pdf_sym=sp.sqrt(2 / sp.pi) / scale * sp.exp(-(theta**2) / (2 * scale**2)),
        pdf_func=frozen.pdf,
        support=(0.0, math.inf),
    )


def _lognormal(params):
    """The logarithm of the density and nothing else."""
    mu, sigma = read_hyperparameters(
        "test lognormal", params, ("mu", "sigma"), positive=False
    )

    def logpdf(x):
        with np.errstate(divide="ignore"):
            log_x = np.log(x)
        z = (log_x - mu) / sigma
        return -0.5 * z**2 - log_x - math.log(sigma * math.sqrt(2 * math.pi))

    return make_prior_spec(
        logpdf_func=logpdf, support=(0.0, math.inf), mgf_finite_below=0.0
    )


def _gamma(params):
    """Every form of the MGF, and neither an incomplete one nor a symbolic density."""
    shape, rate = read_hyperparameters("test gamma", params, ("shape", "rate"))
    return make_prior_spec(
        mgf_sym=(rate / (rate - t)) ** shape,
        mgf=lambda x: (rate / (rate - x)) ** shape,
        cgf=lambda x: shape * (math.log(rate) - np.log(rate - x)),
        mgf_jax=lambda x: (rate / (rate - x)) ** shape,
        cgf_jax=lambda x: shape * (jnp.log(rate) - jnp.log(rate - x)),
        logpdf_func=stats.gamma(shape, scale=1 / rate).logpdf,
        support=(0.0, math.inf),
        mgf_finite_below=rate,
    )


def _mixture(params):
    """Two or more Gamma components, with one entry of each list for each."""
    names = ("weights", "shapes", "rates")
    weights, shapes, rates = read_hyperparameters(
        "test mixture", params, names, sequences=names
    )
    log_weights = np.log(weights)
    parts = [stats.gamma(k, scale=1 / b) for k, b in zip(shapes, rates, strict=True)]

    def logpdf(x):
        columns = [part.logpdf(x) for part in parts]
        return logsumexp(np.stack(columns, axis=-1) + log_weights, axis=-1)

    return make_prior_spec(
        logpdf_func=logpdf, support=(0.0, math.inf), mgf_finite_below=min(rates)
    )


FACTORIES = {
    "test half normal": _half_normal,
    "test lognormal": _lognormal,
    "test gamma": _gamma,
    "test mixture": _mixture,
}
PARAMS = {
    "test half normal": {"scale": 1.7},
    "test lognormal": {"mu": -0.3, "sigma": 0.8},
    "test gamma": {"shape": 2.3, "rate": 1.4},
    "test mixture": {
        "weights": [0.35, 0.65],
        "shapes": [1.5, 9.0],
        "rates": [2.5, 3.0],
    },
    "weibull": {"shape": 0.7, "scale": 1.3},
}


@pytest.fixture(autouse=True)
def _registered(monkeypatch):
    """The four priors, for the length of one test."""
    for name, factory in FACTORIES.items():
        monkeypatch.setitem(registry.PRIOR_REGISTRY, name, factory)


def _prior(name, **changes):
    return MGFPrior.from_registry(name, params={**PARAMS[name], **changes})


# ==========================================================================
# References
# ==========================================================================
def _gamma_density(x, shape, rate):
    return rate**shape / mp.gamma(shape) * x ** (shape - 1) * mp.exp(-rate * x)


DENSITIES = {
    "test half normal": lambda x: (
        mp.sqrt(2 / mp.pi) / mp.mpf(1.7) * mp.exp(-(x**2) / (2 * mp.mpf(1.7) ** 2))
    ),
    "test lognormal": lambda x: (
        mp.exp(-(((mp.log(x) + mp.mpf(0.3)) / mp.mpf(0.8)) ** 2) / 2)
        / (x * mp.mpf(0.8) * mp.sqrt(2 * mp.pi))
    ),
    "test gamma": lambda x: _gamma_density(x, mp.mpf(2.3), mp.mpf(1.4)),
    "test mixture": lambda x: (
        mp.mpf(0.35) * _gamma_density(x, mp.mpf(1.5), mp.mpf(2.5))
        + mp.mpf(0.65) * _gamma_density(x, mp.mpf(9.0), mp.mpf(3.0))
    ),
    "weibull": lambda x: (
        mp.mpf(0.7)
        / mp.mpf(1.3)
        * (x / mp.mpf(1.3)) ** (mp.mpf(0.7) - 1)
        * mp.exp(-((x / mp.mpf(1.3)) ** mp.mpf(0.7)))
    ),
}

WITH_SYMBOLIC_DENSITY = ("test half normal", "weibull")

#: Points between which each integrand is smooth, in ``log(theta)``.
LOG_EDGES = (-60, -25, -12, -6, -3, -1.5, 0, 1, 2, 3, 4, 6)


@functools.cache
def _integral(name, order, rate, upper=math.inf):
    """``E[theta**order exp(-rate theta); theta <= upper]`` by mpmath."""
    top = min(mp.log(upper), LOG_EDGES[-1])
    edges = [e for e in LOG_EDGES if e < top] + [top]

    def integrand(s):
        x = mp.exp(s)
        return x ** (mp.mpf(order) + 1) * mp.exp(-mp.mpf(rate) * x) * DENSITIES[name](x)

    with mp.workdps(25):
        return mp.quad(integrand, edges, method="gauss-legendre")


def _ratio(name, order, rate, *, extra=0.0, shift=0.0, upper=math.inf):
    """``E[theta**extra exp(shift theta); theta <= upper]`` under a posterior."""
    top = _integral(name, order + extra, rate - shift, upper)
    return float(top / _integral(name, order, rate))


#: Data, with the order, the rate and the constant they give. Poisson counts at
#: scale 0.8 make the order whole, and a half-normal sample of 3 makes it 3/2.
def _posterior(name, likelihood, **options):
    if likelihood == "poisson":
        data, known = [1, 2, 3], {"scale": 0.8}
        order, rate = 6.0, 3 * 0.8
        log_c = 6 * math.log(0.8) - math.log(12)
    else:
        data, known = [0.4, 0.9, 1.3], {}
        order, rate = 1.5, sum(y * y for y in data) / 2
        log_c = 1.5 * math.log(2 / math.pi)
    post = MGFDerivative(_prior(name), data, likelihood, **known, **options)
    return post, order, rate, log_c


CASES = [(name, like) for name in sorted(PARAMS) for like in ("poisson", "halfnormal")]
each_case = pytest.mark.parametrize(("name", "likelihood"), CASES)
each_prior = pytest.mark.parametrize("name", sorted(PARAMS))


# ==========================================================================
# The compiled prior
# ==========================================================================
@each_prior
def test_the_mgf_is_that_of_the_density(name):
    """At any shape of `t`, whether the module supplies it or it is integrated."""
    prior = _prior(name)
    points = np.array([[-5.0, -1.3], [-0.2, 0.0]])
    expected = [[float(_integral(name, 0.0, -x)) for x in row] for row in points]

    np.testing.assert_allclose(prior.mgf(points), expected, rtol=1e-10)
    np.testing.assert_allclose(prior.cgf(points), np.log(expected), atol=1e-10)
    assert isinstance(prior.mgf(-1.3), float)
    assert prior.cgf(np.array([])).shape == (0,)
    assert MGFPrior.is_MGFPrior(prior)


@each_prior
def test_each_density_function_follows_from_the_other(name):
    prior = _prior(name)
    points = np.array([1e-3, 0.4, 2.0, 7.0])
    expected = [float(DENSITIES[name](mp.mpf(x))) for x in points]

    np.testing.assert_allclose(prior.pdf_func(points), expected, rtol=1e-12)
    np.testing.assert_allclose(prior.logpdf_func(points), np.log(expected), atol=1e-12)


def test_an_integrated_mgf_refuses_a_point_outside_its_domain():
    for name, edge in (("test lognormal", 0.0), ("test mixture", 2.5)):
        prior = _prior(name)
        for function in (prior.mgf, prior.cgf):
            with pytest.raises(ValueError, match=f"{name}.*finite only for t <"):
                function(np.array([-1.0, edge + 0.1]))


def test_a_stated_cgf_gives_the_mgf(monkeypatch):
    """The two are one function, so the density is not integrated for the other."""
    spec = {**_lognormal(PARAMS["test lognormal"]), "cgf": lambda x: 3.0 * x}
    monkeypatch.setitem(registry.PRIOR_REGISTRY, "test cgf", lambda params: spec)

    assert MGFPrior.from_registry("test cgf").mgf(-2.0) == pytest.approx(math.exp(-6))


def test_a_registry_entry_without_a_density_is_refused(monkeypatch):
    monkeypatch.setitem(
        registry.PRIOR_REGISTRY, "test empty", lambda params: {"mgf": np.exp}
    )
    with pytest.raises(ValueError, match="logpdf_func or pdf_func"):
        MGFPrior.from_registry("test empty")


def test_simplify_accepts_a_missing_expression():
    prior = MGFPrior.from_registry(
        "test half normal", PARAMS["test half normal"], simplify=True
    )
    assert prior.mgf_sym is None
    assert prior.cgf_sym is None
    assert float(prior.pdf_sym.subs(theta, 2.0)) == pytest.approx(
        float(DENSITIES["test half normal"](mp.mpf(2)))
    )


# ==========================================================================
# Every posterior quantity
# ==========================================================================
def _check_every_quantity(name, post, order, rate):
    """Compare a posterior with integrals of ``theta**order exp(-rate theta) p``."""
    ratio = functools.partial(_ratio, name, order, rate)
    points = np.array([0.15, 0.8, 1.6, 3.5])

    norm = _integral(name, order, rate)
    density = [
        float(x**order * mp.exp(-rate * x) * DENSITIES[name](mp.mpf(x)) / norm)
        for x in points
    ]
    np.testing.assert_allclose(post.post_density(points, log=False), density, rtol=1e-9)

    cdf = [ratio(upper=x) for x in points]
    np.testing.assert_allclose(post.post_cdf(points, log=False), cdf, rtol=1e-9)
    assert post.post_cdf(0.0) == -math.inf
    assert post.post_cdf(math.inf) == pytest.approx(0.0, abs=1e-9)

    # A quantile is right where the reference CDF gives its probability back.
    probabilities = np.array([1e-6, 0.1, 0.5, 0.97])
    quantiles = post.post_quantile(probabilities)
    np.testing.assert_allclose(
        [ratio(upper=x) for x in quantiles], probabilities, rtol=1e-7
    )
    lower, upper = post.post_interval(0.9)
    assert ratio(upper=lower) == pytest.approx(0.05, rel=1e-7)
    assert ratio(upper=upper) == pytest.approx(0.95, rel=1e-7)
    draws = post.post_sample(4, rng=np.random.default_rng(5))
    np.testing.assert_allclose(
        [ratio(upper=x) for x in draws], np.random.default_rng(5).random(4), rtol=1e-7
    )

    shifts = np.array([-3.0, 0.0, 0.7])
    mgf = [ratio(shift=x) for x in shifts]
    np.testing.assert_allclose(post.post_mgf(shifts, log=False), mgf, rtol=1e-9)

    orders = np.array([0.5, 1.0, 2.0, 3.0, 4.0])
    raw = [ratio(extra=q) for q in orders]
    np.testing.assert_allclose(post.post_raw_moment(orders, log=False), raw, rtol=1e-9)

    _, m1, m2, m3, m4 = raw
    central = {
        1: 0.0,
        2: m2 - m1**2,
        3: m3 - 3 * m1 * m2 + 2 * m1**3,
        4: m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4,
    }
    got = post.post_central_moment(log=False)
    assert got == pytest.approx(central, rel=1e-8)


@each_case
def test_every_posterior_quantity(name, likelihood):
    post, order, rate, log_c = _posterior(name, likelihood)

    expected = log_c + float(mp.log(_integral(name, order, rate)))
    assert post.evidence() == pytest.approx(expected, abs=1e-9)
    _check_every_quantity(name, post, order, rate)


@each_prior
def test_every_quantity_after_an_update(name):
    """The posterior stands in for the prior, and lacks the same forms."""
    first, order, rate, _ = _posterior(name, "halfnormal")
    second = first.update([2, 0], likelihood="poisson", scale=0.6)

    joint = _integral(name, order + 2, rate + 1.2) / _integral(name, order, rate)
    expected = float(mp.log(joint)) + 2 * math.log(0.6) - math.log(2)
    assert second.evidence() == pytest.approx(expected, abs=1e-9)
    _check_every_quantity(name, second, order + 2, rate + 1.2)


@each_case
def test_the_posterior_as_a_prior_object(name, likelihood):
    post, order, rate, _ = _posterior(name, likelihood)
    prior = post.to_prior_object()
    points = np.array([-2.0, 0.0, 0.7])
    expected = [_ratio(name, order, rate, shift=x) for x in points]

    np.testing.assert_allclose(prior.mgf(points), expected, rtol=1e-9)
    np.testing.assert_allclose(prior.cgf(points), np.log(expected), atol=1e-9)
    assert not prior.has_iMGF()
    assert (prior.pdf_sym is None) == (name not in WITH_SYMBOLIC_DENSITY)


@each_case
def test_the_posterior_predictive(name, likelihood):
    post, order, rate, _ = _posterior(name, likelihood)
    if likelihood == "poisson":
        new = np.array([0, 1, 4])
        expected = [
            _ratio(name, order, rate, extra=float(y), shift=-0.8)
            * 0.8**y
            / math.factorial(y)
            for y in new
        ]
    else:
        new = np.array([0.3, 1.1])
        expected = [
            _ratio(name, order, rate, extra=0.5, shift=-(y**2) / 2)
            * math.sqrt(2 / math.pi)
            for y in new
        ]
    np.testing.assert_allclose(
        post.post_predictive(new, log=False), expected, rtol=1e-9
    )


@pytest.mark.parametrize("name", WITH_SYMBOLIC_DENSITY)
def test_the_symbolic_density_needs_no_symbolic_mgf(name):
    """Before and after an update, at a whole order and at a fractional one."""
    for likelihood in ("poisson", "halfnormal"):
        post, order, rate, _ = _posterior(name, likelihood)
        updated = post.update([2], likelihood="poisson", scale=0.6)
        for each, a, b in ((post, order, rate), (updated, order + 2, rate + 0.6)):
            exact = mp.mpf(1.2) ** a * mp.exp(-b * mp.mpf(1.2)) / _integral(name, a, b)
            exact *= DENSITIES[name](mp.mpf(1.2))
            expression = each.post_density(theta, log=False)
            assert float(expression.subs(theta, 1.2)) == pytest.approx(float(exact))


# ==========================================================================
# Several latent parameters
# ==========================================================================
@each_prior
def test_a_linear_model(name):
    """Counts 1, 3, 0 and 1. The last one has rate ``Theta_0 + Theta_1``."""
    design = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.5], [1.0, 1.0]])
    model = MGFLinearModel(_prior(name), [1, 3, 0, 1], design)

    def joint(q=(0.0, 0.0), r_val=(0.0, 0.0)):
        first = [_integral(name, 4.0 + q[0] + k, 4.0 - r_val[0]) for k in (0, 1)]
        second = [_integral(name, q[1] + k, 2.5 - r_val[1]) for k in (0, 1)]
        return first[1] * second[0] + first[0] * second[1]

    log_c = 3 * math.log(2) - math.log(6)
    expected = log_c + float(mp.log(joint()))
    assert model.evidence() == pytest.approx(expected, abs=1e-9)
    moment = float(joint(q=(1.0, 0.5)) / joint())
    assert model.post_raw_moment([1.0, 0.5], log=False) == pytest.approx(moment)
    mgf = float(joint(r_val=(0.4, -1.0)) / joint())
    assert model.post_mgf([0.4, -1.0], log=False) == pytest.approx(mgf)


def test_an_unobserved_latent_parameter_adds_nothing():
    """``M(0) = 1`` for a proper prior, also where float64 cannot hold its mass.

    At ``sigma = 2000`` three quarters of the probability lies outside float64.
    """
    wide = _prior("test lognormal", sigma=2000.0)
    model = MGFLinearModel([_prior("test gamma"), wide], [2], [[1.0, 0.0]])

    expected = float(mp.log(_integral("test gamma", 2.0, 1.0) / 2))
    assert model.evidence() == pytest.approx(expected, abs=1e-9)


# ==========================================================================
# Refusals
# ==========================================================================
#: The methods that differentiate, and a likelihood whose order each one takes.
DIFFERENTIATING = [
    ("symbolic", "poisson"),
    ("bell", "poisson"),
    ("jax", "poisson"),
    ("scipy", "halfnormal"),
    ("mpmath", "halfnormal"),
    ("symbolic", "halfnormal"),
]
WITHOUT_MGF = sorted(set(PARAMS) - {"test gamma"})
each_differentiating = pytest.mark.parametrize(
    ("method", "likelihood"), DIFFERENTIATING
)


def _refuses(name):
    """A refusal that names the prior and the method that works."""
    return pytest.raises(
        (ValueError, RuntimeError), match=f"'{name}' provides no .*method='auto'"
    )


@each_differentiating
@pytest.mark.parametrize("name", WITHOUT_MGF)
def test_a_differentiating_method_refuses_a_prior_without_a_symbolic_mgf(
    name, method, likelihood
):
    with _refuses(name):
        _posterior(name, likelihood, method=method)

    prior, order = _prior(name), 6 if likelihood == "poisson" else 1.5
    single = mgfDerivative_integer if order == 6 else mgfDerivative_fractional
    for function in (mgfDerivative, single):
        for request in ({}, {"u": 2.0, "complete": False}):
            with _refuses(name):
                function(order, prior, method=method, t=-1.0, **request)

    post, *_ = _posterior(name, likelihood)
    for moment in (post.post_raw_moment, post.post_central_moment):
        with _refuses(name):
            moment(2, numerator_method=method)
    with pytest.raises(ValueError, match=r"provides no .*method='auto'"):
        post.update([1], likelihood="poisson", method=method)
    with _refuses(name):
        if likelihood == "poisson":
            MGFLinearModel(prior, [6, 1], np.eye(2), method=method)
        else:
            shape = {"likelihood": "gamma", "shape": 1.5}
            MGFLinearModel(prior, [0.4, 1.0], np.eye(2), method=method, **shape)


@pytest.mark.parametrize("name", WITHOUT_MGF)
def test_the_inner_methods_of_the_fractional_kernels_refuse_as_well(name):
    for method, options in (
        ("scipy", {"integer_method": "bell"}),
        ("scipy", {"integer_method": "jax"}),
        ("mpmath", {"integer_method": "bell"}),
        ("mpmath", {"use_tan": True}),
        ("mpmath", {"use_tan": True, "integer_method": "bell"}),
    ):
        with _refuses(name):
            mgfDerivative(1.5, _prior(name), method=method, t=-1.0, **options)


@pytest.mark.parametrize("name", WITHOUT_MGF)
def test_the_missing_jax_functions_refuse(name):
    prior = _prior(name)
    for function in (prior.mgf_jax, prior.cgf_jax):
        with pytest.raises(NotImplementedError, match=f"'{name}'.*method='auto'"):
            function(-1.0)


@pytest.mark.parametrize("name", WITHOUT_MGF)
def test_an_expression_without_a_symbolic_mgf_is_refused(name):
    post, *_ = _posterior(name, "poisson")
    with _refuses(name):
        mgfDerivative(2, _prior(name))
    with _refuses(name):
        post.post_mgf(r)
    # After an update the prior is the posterior.
    with pytest.raises(NotImplementedError, match=r"provides no .*method='auto'"):
        post.update([1]).post_mgf(r)


@pytest.mark.parametrize("name", ["test lognormal", "test gamma", "test mixture"])
def test_an_expression_without_a_symbolic_density_is_refused(name):
    post, *_ = _posterior(name, "poisson")
    for each in (post, post.update([1])):
        with pytest.raises(RuntimeError, match="does not provide a symbolic density"):
            each.post_density(theta)


@pytest.mark.parametrize(("method", "likelihood"), DIFFERENTIATING[:-1])
def test_the_methods_that_can_differentiate_still_do(method, likelihood):
    """The Gamma prior has no incomplete MGF, and the evidence needs none."""
    name = "test gamma"
    post, order, rate, log_c = _posterior(name, likelihood, method=method)
    expected = log_c + float(mp.log(_integral(name, order, rate)))
    assert post.evidence() == pytest.approx(expected, abs=1e-8)

    # Without a truncation point there is an answer, and with one there is none.
    for call in (post.post_cdf, post.post_quantile):
        with _refuses(name):
            call(0.4)
    with _refuses(name):
        post.post_interval(0.9)
    with _refuses(name):
        post.post_sample(2)
    with _refuses(name):
        mgfDerivative(order, _prior(name), method=method, t=-1.0, u=2.0, complete=False)


@each_prior
def test_a_symbolic_cdf_needs_the_formula(name):
    post, *_ = _posterior(name, "poisson")
    with _refuses(name):
        post.post_cdf(u)
    with _refuses(name):
        mgfDerivative(2, _prior(name), method="symbolic", complete=False)


# ==========================================================================
# Hyperparameters that hold several values
# ==========================================================================
@pytest.mark.parametrize("kind", [list, tuple, np.array])
def test_a_sequence_is_stored_as_a_tuple_of_floats(kind):
    given = {key: kind(value) for key, value in PARAMS["test mixture"].items()}
    prior = MGFPrior.from_registry("test mixture", params=given)
    before = prior.logpdf_func(1.1)

    for value in given.values():
        if kind is not tuple:
            value[0] = 77.0

    assert prior.params == {k: tuple(v) for k, v in PARAMS["test mixture"].items()}
    assert all(type(v) is float for entry in prior.params.values() for v in entry)
    assert prior.logpdf_func(1.1) == before


def test_the_parameters_of_an_updated_posterior_are_the_same_tuples():
    post, *_ = _posterior("test mixture", "poisson")
    assert post.update([1]).params["weights"] == (0.35, 0.65)


def test_exact_numbers_are_accepted_in_a_sequence():
    exact = [sp.Rational(7, 20), sp.Integer(1) - sp.Rational(7, 20)]
    assert _prior("test mixture", weights=exact).params["weights"] == (0.35, 0.65)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ([0.3, math.nan], ValueError),
        ([0.3, math.inf], ValueError),
        ([0.3, -0.7], ValueError),
        ([0.0, 1.0], ValueError),
        ([], ValueError),
        (np.array([]), ValueError),
        ([[0.3, 0.7]], ValueError),
        ([[0.3], [0.3, 0.7]], ValueError),
        (np.ones((2, 2)), ValueError),
        ([0.3, param("w")], TypeError),
        ([0.3, "a lot"], TypeError),
        ([0.3, None], TypeError),
        (0.3, TypeError),
    ],
)
def test_a_bad_sequence_is_refused_by_name(value, error):
    """Through `from_registry`, and by the factory called on its own."""
    bad = {**PARAMS["test mixture"], "weights": value}
    with pytest.raises(error, match="weights"):
        MGFPrior.from_registry("test mixture", params=bad)
    with pytest.raises(error, match="weights"):
        registry.get_prior("test mixture")(bad)


@pytest.mark.parametrize("value", [[2.0, 3.0], [2.0], np.array([2.0]), (2.0,)])
def test_a_sequence_for_a_single_number_is_refused_by_name(value):
    with pytest.raises(TypeError, match="'gamma': alpha must be a number"):
        MGFPrior.from_registry("gamma", params={"alpha": value, "beta": 3.0})
    with pytest.raises(TypeError, match="'gamma': alpha must be a number"):
        registry.get_prior("gamma")({"alpha": value, "beta": 3.0})


# ==========================================================================
# Priors built by hand
# ==========================================================================
def _exponential_density(x, xp=np, rate=1.4):
    return rate * xp.exp(-rate * x)


HAND_BUILT = {
    "expressions": lambda: MGFPrior(
        mgf_sym=1.4 / (1.4 - t), pdf_sym=1.4 * sp.exp(-1.4 * theta)
    ),
    "functions": lambda: MGFPrior(
        mgf_backend=lambda x, xp, rate: rate / (rate - x),
        pdf_backend=_exponential_density,
        params={"rate": 1.4},
    ),
}


@pytest.mark.parametrize("method", ["auto", "expectation", "numeric"])
@pytest.mark.parametrize("kind", sorted(HAND_BUILT))
def test_a_prior_built_by_hand_has_a_posterior_cdf(kind, method):
    """An exponential prior is a Gamma one, so each posterior here is a Gamma."""
    post = MGFDerivative(
        HAND_BUILT[kind]().as_MGFPrior(), [1, 2, 3], scale=0.8, method=method
    )
    exact = stats.gamma(7, scale=1 / 3.8)
    updated = post.update([2], scale=0.6)

    for each, reference in ((post, exact), (updated, stats.gamma(9, scale=1 / 4.4))):
        assert not each.prior_has_iMGF
        points = np.array([0.01, 0.9, 2.0, 6.0])
        np.testing.assert_allclose(
            each.post_cdf(points), reference.logcdf(points), atol=1e-9
        )
        p = np.array([1e-8, 0.2, 0.5, 1 - 1e-8])
        np.testing.assert_allclose(each.post_quantile(p), reference.ppf(p), rtol=1e-7)
        assert each.post_interval(0.8) == pytest.approx(reference.interval(0.8))
        uniforms = np.array([0.3, 0.6])
        np.testing.assert_allclose(
            each.post_sample(u=uniforms), reference.ppf(uniforms), rtol=1e-7
        )


def test_a_prior_built_by_hand_still_refuses_to_differentiate_a_cdf():
    prior = HAND_BUILT["expressions"]().as_MGFPrior()
    for method in ("symbolic", "bell", "jax"):
        post = MGFDerivative(prior, [1, 2], method=method)
        with pytest.raises(RuntimeError, match=r"incomplete MGF.*method='auto'"):
            post.post_cdf(1.0)
        with pytest.raises(ValueError, match=r"incomplete MGF.*method='auto'"):
            mgfDerivative(2, prior, method=method, t=-1.0, u=1.0, complete=False)
    with pytest.raises(RuntimeError, match=r"incomplete MGF.*method='auto'"):
        MGFDerivative(prior, [1, 2]).post_cdf(u)


def test_the_cdf_is_zero_at_a_lower_end_that_is_not_declared():
    """The density is positive at that point and nowhere below it."""
    prior = MGFPrior(
        mgf_sym=(sp.exp(2 * t) - sp.exp(t / 2)) / (sp.Rational(3, 2) * t),
        pdf_sym=sp.Piecewise(
            (sp.Rational(2, 3), (theta >= 0.5) & (theta <= 2)), (0, True)
        ),
    ).as_MGFPrior()
    cdf = MGFDerivative(prior, [1, 2]).post_cdf(np.linspace(0, 2, 5), log=False)

    def mass(upper):
        return mp.quad(lambda x: x**3 * mp.exp(-2 * x), [0.5, upper])

    expected = [0, 0, *(float(mass(x) / mass(2)) for x in (1, 1.5, 2))]
    np.testing.assert_allclose(cdf, expected, rtol=1e-9)


@pytest.mark.parametrize(
    "density",
    [
        np.vectorize(lambda x: 1.4 * math.exp(-1.4 * x)),
        lambda x: _exponential_density(x) * (np.max(x) > 0),
    ],
)
def test_a_density_that_takes_no_empty_array_is_accepted(density):
    prior = MGFPrior(
        mgf_backend=lambda x, xp: 1.4 / (1.4 - x),
        pdf_backend=lambda x, xp: density(x),
    ).as_MGFPrior()
    exact = stats.gamma.logcdf(0.9, 4, scale=1 / 3.4)
    assert MGFDerivative(prior, [1, 2]).post_cdf(0.9) == pytest.approx(exact)


def test_a_cdf_above_one_points_to_a_mode_that_was_missed():
    """The narrow mode has too little weight to show in the MGF."""
    weight = 1e-9
    prior = MGFPrior(
        mgf_backend=lambda x, xp: (
            (1 - weight) / (1 - x) ** 2 + weight * xp.exp(60 * x + 5e-5 * x**2)
        ),
        pdf_backend=lambda x, xp: (
            (1 - weight) * x * xp.exp(-x)
            + weight * stats.norm.pdf(x, loc=60, scale=0.01)
        ),
    ).as_MGFPrior()
    post = MGFDerivative(prior, [20, 20], scale=0.05)
    with pytest.raises(RuntimeError, match=r"above 1.*breakpoints"):
        post.post_cdf(60.0)


def test_free_hyperparameters_are_refused_for_that_reason():
    rate = param("rate")
    prior = MGFPrior(
        mgf_sym=rate / (rate - t), pdf_sym=rate * sp.exp(-rate * theta), params={}
    ).as_MGFPrior()
    with pytest.raises(ValueError, match="need numeric hyperparameters"):
        MGFDerivative(prior, [1, 2]).post_quantile(0.5)
    with pytest.raises(RuntimeError, match="numeric arguments and hyperparameters"):
        MGFDerivative(prior, [1, 2]).post_cdf(1.0)
