"""The incomplete MGF, and the four methods that cannot work without one.

``post_cdf`` needs ``M(t, u) = int e^{t x} p(x) dx`` truncated at ``u``, and
``post_quantile``, ``post_interval`` and ``post_sample`` are all built on
``post_cdf``. A prior that does not supply one therefore loses four of the
package's public methods at once, on every backend.

The references here are written out by hand and integrated with mpmath. They are
never the package's own answer: for the uniform prior the truncated integral is
elementary, and for the Heaviside prior it is elementary too, so both could be
checked symbolically -- but quadrature on a hand-written integrand is the check
that would survive the closed form being wrong.
"""

import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from canonical import PRIOR_PARAMS, registry_prior

from jumufraktiv.derivativeDispatch import mgfDerivative
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior


def _broken_power_law(x, gamma1, gamma2, g1, g2):
    if x < g2:
        return gamma1 / g1 * (x / g1) ** (-(gamma1 + 1))
    return (g1 / g2) ** gamma1 * gamma2 / g2 * (x / g2) ** (-(gamma2 + 1))


#: For every registry prior, its density at the hyperparameters in
#: `PRIOR_PARAMS`, and the points at which quadrature must split: the ends of
#: the support and any jump. The support matters: outside it the truncated
#: integral captures no new mass, and the CDF must be flat rather than merely
#: close.
PRIORS = {
    "broken power law": (
        lambda x: _broken_power_law(
            x, *(mp.mpf(str(v)) for v in PRIOR_PARAMS["broken power law"].values())
        ),
        (mp.mpf("0.4"), mp.mpf("1.5"), mp.inf),
    ),
    "gamma": (
        lambda x: 3.0**2 * x ** (2 - 1) * mp.e ** (-3 * x) / mp.gamma(2),
        (mp.mpf(0), mp.inf),
    ),
    "uniform": (
        lambda x: mp.mpf(1) / mp.mpf("1.5"),
        (mp.mpf("0.5"), mp.mpf(2)),
    ),
    "pareto": (
        lambda x: mp.mpf("2.5") / x ** mp.mpf("3.5"),
        (mp.mpf(1), mp.inf),
    ),
    "heaviside": (
        lambda x: mp.mpf(1),
        (mp.mpf("0.5"), mp.inf),
    ),
    "inverse gaussian": (
        lambda x: (
            mp.sqrt(4 / (2 * mp.pi * x**3))
            * mp.e ** (-4 * (x - mp.mpf("1.25")) ** 2 / (2 * mp.mpf("1.25") ** 2 * x))
            if x > 0
            else mp.mpf(0)
        ),
        (mp.mpf(0), mp.inf),
    ),
}

#: Poisson data [1, 2, 3] at scale 1 gives a = sum(y) = 6 and b = sum(s) = 3, so
#: the posterior is proportional to `theta**6 * exp(-3*theta) * prior(theta)`.
DATA, SCALE, ORDER, RATE = [1, 2, 3], 1.0, mp.mpf(6), mp.mpf(3)


@pytest.fixture(autouse=True)
def _dps():
    """`tests/conftest.py` puts the precision back."""
    mp.mp.dps = 40


def _integrate(integrand, points, u_value):
    """Integrate up to ``min(u_value, support end)``, split at `points`."""
    upper = min(mp.mpf(u_value), points[-1])
    if upper <= points[0]:
        return mp.mpf(0)
    return mp.quad(integrand, [*(p for p in points if p < upper), upper])


def _exact_imgf(density, points, t_value, u_value):
    """``int_low^min(u, high) e^{t x} p(x) dx``, by quadrature."""
    return _integrate(
        lambda x: mp.e ** (mp.mpf(t_value) * x) * density(x), points, u_value
    )


def _exact_posterior_cdf(density, points, u_value):
    def weight(x):
        return x**ORDER * mp.e ** (-RATE * x) * density(x)

    return _integrate(weight, points, u_value) / _integrate(weight, points, mp.inf)


@pytest.mark.parametrize("name", sorted(PRIOR_PARAMS))
def test_every_registry_prior_supplies_an_incomplete_mgf(name):
    """Two of the four did not, and it was recorded as a fact about the prior.

    "Prior does not support incomplete MGF" reads as a statement about the
    mathematics. For uniform and Heaviside it was a statement about the module:
    both truncated integrals are elementary.
    """
    prior = MGFPrior.from_registry(name, params=PRIOR_PARAMS[name])

    assert prior.has_iMGF()


@pytest.mark.parametrize("name", sorted(PRIOR_PARAMS))
@pytest.mark.parametrize("t_value", [-50.0, -3.0, -0.5, -1e-3])
def test_the_incomplete_mgf_matches_quadrature(name, t_value):
    """Against the integral written out here, not against the package."""
    density, points = PRIORS[name]
    low = points[0]
    prior = MGFPrior.from_registry(name, params=PRIOR_PARAMS[name])

    for u_value in [float(low) - 0.1, float(low), float(low) + 0.25, 1.5, 3.0]:
        if u_value <= 0:
            continue
        expected = _exact_imgf(density, points, t_value, u_value)
        got = float(prior.imgf(t_value, u_value))

        if expected == 0:
            assert got == pytest.approx(0.0, abs=1e-12)
        else:
            assert got == pytest.approx(float(expected), rel=1e-10)


CDF_CASES = [
    (name, method)
    for name in sorted(PRIOR_PARAMS)
    for method in ("auto", "symbolic", "bell")
]


@pytest.mark.slow
@pytest.mark.parametrize(("name", "method"), CDF_CASES)
def test_the_posterior_cdf_is_available_and_right_for_every_prior(name, method):
    """The four methods below all route through this one.

    Parametrised over the backend because a prior can supply an incomplete MGF
    that one backend cannot consume, and that is invisible from the default.
    """
    density, points = PRIORS[name]
    low = points[0]
    prior = MGFPrior.from_registry(name, params=PRIOR_PARAMS[name])
    post = MGFDerivative(
        prior, data=DATA, likelihood="poisson", scale=SCALE, method=method
    )

    for u_value in [float(low) + 0.2, float(low) + 0.6, float(low) + 1.2]:
        expected = float(_exact_posterior_cdf(density, points, u_value))
        got = float(post.post_cdf(u_value, log=False))

        assert got == pytest.approx(expected, rel=1e-8), (
            f"{name}/{method} CDF at u={u_value}"
        )


@pytest.mark.slow
@pytest.mark.parametrize("name", ["uniform", "heaviside"])
def test_the_quantile_methods_work_for_the_newly_supported_priors(name):
    """Inverting a CDF that did not exist is what these could not do.

    The reference inverts the exact CDF by bisection rather than by a root
    finder with its own tolerance, so the comparison is not limited by the
    oracle.
    """
    density, points = PRIORS[name]
    low, high = points[0], points[-1]
    prior = MGFPrior.from_registry(name, params=PRIOR_PARAMS[name])
    post = MGFDerivative(prior, data=DATA, likelihood="poisson", scale=SCALE)

    def exact_quantile(probability):
        lower, upper = low, min(high, mp.mpf(30))
        for _ in range(120):
            middle = (lower + upper) / 2
            if _exact_posterior_cdf(density, points, float(middle)) < probability:
                lower = middle
            else:
                upper = middle
        return float((lower + upper) / 2)

    for probability in [0.05, 0.5, 0.95]:
        assert post.post_quantile(probability) == pytest.approx(
            exact_quantile(probability), rel=1e-6
        )

    lower, upper = post.post_interval(level=0.9)
    assert float(lower) == pytest.approx(exact_quantile(0.05), rel=1e-6)
    assert float(upper) == pytest.approx(exact_quantile(0.95), rel=1e-6)

    draws = post.post_sample(n=20, rng=np.random.default_rng(0))
    assert np.all(draws >= float(low))
    assert np.all(draws <= float(high))


def test_the_uniform_incomplete_mgf_is_flat_above_its_support():
    """Past `b` there is no more mass, so the value must stop changing.

    A `clip` that is missing or applied to the wrong end shows up here and
    nowhere else: inside the support the wrong expression is still increasing,
    so it looks plausible.
    """
    prior = MGFPrior.from_registry("uniform", params={"a": 0.5, "b": 2.0})

    at_upper = float(prior.imgf(-1.0, 2.0))
    assert float(prior.imgf(-1.0, 5.0)) == pytest.approx(at_upper, rel=1e-14)
    assert float(prior.imgf(-1.0, 1e6)) == pytest.approx(at_upper, rel=1e-14)

    # Below the support it captures nothing, and the log of that is -inf rather
    # than a very negative number that happens to look like one.
    assert float(prior.imgf(-1.0, 0.4)) == 0.0
    assert prior.logimgf(-1.0, 0.4) == -math.inf


def test_the_heaviside_incomplete_mgf_refuses_a_non_negative_t():
    """The prior is improper, so its MGF does not exist at or above the origin.

    Returning a number there would make the posterior CDF a ratio of two
    divergent integrals, which is the kind of answer that comes back looking
    fine.
    """
    prior = MGFPrior.from_registry("heaviside", params={"k": 0.5})

    with pytest.raises(ValueError, match="only for t < 0"):
        prior.logimgf(0.0, 1.0)

    with pytest.raises(ValueError, match="only for t < 0"):
        prior.logimgf(1.0, 1.0)


@pytest.mark.parametrize("name", ["uniform", "heaviside"])
def test_the_new_incomplete_mgfs_broadcast(name):
    """The tuple-vectorisation principle applies to `(t, u)` here as elsewhere."""
    prior = MGFPrior.from_registry(name, params=PRIOR_PARAMS[name])

    t_values = np.array([-2.0, -1.0, -0.5])
    u_values = np.array([1.0, 1.5, 1.9])

    batched = np.asarray(prior.logimgf(t_values, u_values))
    assert batched.shape == (3,)

    one_at_a_time = [
        float(prior.logimgf(float(t), float(u)))
        for t, u in zip(t_values, u_values, strict=True)
    ]
    assert batched == pytest.approx(one_at_a_time, rel=1e-14)


# ==========================================================================
# The tuple-vectorisation principle
# ==========================================================================
@pytest.mark.parametrize(
    ("module_name", "function_name", "kernel_name", "args"),
    [
        ("uniformMGF", "uniform_logimgf", "exprel", (0.5, 2.0)),
        ("heavisideMGF", "heaviside_logimgf", "logminus", (0.5,)),
        ("paretoMGF", "pareto_logimgf", "log_upper_gamma_scaled", (2.5, 0.3)),
        ("gammaMGF", "gamma_logimgf", "log_gammainc", (2.0, 3.0)),
    ],
)
def test_the_incomplete_mgf_is_batched_not_looped(
    monkeypatch, module_name, function_name, kernel_name, args
):
    """Cost, not only shape. Counted, not timed.

    Both of these were written with a Python loop over `np.argwhere`, which
    returns correctly shaped answers while doing per-element work in the
    innermost function of the package -- the shape half of the principle
    without the cost half, which no value-based test can see.

    Each function rests on one kernel that broadcasts, so a batched
    implementation calls it a fixed number of times whatever the array length.
    A wall-clock assertion would vary with the machine; a call count is a
    property of the algorithm.
    """
    import importlib

    module = importlib.import_module(f"jumufraktiv.MGFdictionary.{module_name}")
    calls = []
    original = getattr(module, kernel_name)

    def counting_kernel(*kernel_args):
        calls.append(1)
        return original(*kernel_args)

    monkeypatch.setattr(module, kernel_name, counting_kernel)
    function = getattr(module, function_name)

    function(np.full(3, -1.0), *args, np.linspace(0.6, 1.9, 3))
    for_three = len(calls)

    calls.clear()
    function(np.full(60, -1.0), *args, np.linspace(0.6, 1.9, 60))
    for_sixty = len(calls)

    assert for_three > 0
    assert for_three == for_sixty, (
        f"{function_name} called {kernel_name} {for_three} times for 3 points and "
        f"{for_sixty} for 60: it is looping, not broadcasting"
    )


def test_the_jax_and_scipy_incomplete_mgfs_agree_at_the_origin():
    """`t = 0` is reachable, and the JAX path used to return `nan` there.

    `b(y) = 0` whenever every observation sits at the value the likelihood
    subtracts, which puts the evaluation point exactly at the origin. The
    quotient is `0/0` there, so the JAX path has to select the limiting formula
    rather than approach it.
    """
    from jumufraktiv.MGFdictionary.uniformMGF import (
        uniform_logimgf,
        uniform_logimgf_jax,
    )

    for u_value in [0.3, 1.25, 2.0, 5.0]:
        scipy_side = float(uniform_logimgf(0.0, 0.5, 2.0, u_value))
        jax_side = float(uniform_logimgf_jax(0.0, 0.5, 2.0, u_value))

        if scipy_side == -math.inf:
            assert jax_side == -math.inf
        else:
            assert jax_side == pytest.approx(scipy_side, rel=1e-12)


# ==========================================================================
# The Pareto prior, at a fractional and an integer tail index
# ==========================================================================


#: E[e^{tX} 1{X <= u}] for Pareto(alpha=3, xi=1) at t=-1, u=2, by direct
#: quadrature of the density at 40 digits.
PARETO_IMGF_AT_MINUS_ONE = 0.24880390851855957


def test_pareto_numeric_incomplete_mgf_is_finite():
    """`gammaincc(-alpha, z)` is nan, so the value needs another function.

    `scipy.special.gammaincc` is the regularised upper incomplete gamma and needs a
    positive first argument.
    """
    value = registry_prior("pareto", alpha=3.0, xi=1.0).imgf(-1.0, 2.0)

    assert value == pytest.approx(PARETO_IMGF_AT_MINUS_ONE, rel=1e-10)


@pytest.mark.parametrize(
    ("alpha", "t_value", "u_value"),
    [
        (0.5, -0.1, 1.5),
        (2.0, -1.0, 2.0),
        (3.0, -5.0, 10.0),
        (5.5, -1.0, 10.0),
    ],
)
def test_pareto_numeric_incomplete_mgf_matches_quadrature(alpha, t_value, u_value):
    """Against direct quadrature of the density, for a fractional and an integer tail.

    The obvious float64 alternatives fail on one of the two: a downward recurrence on
    the incomplete gamma divides by zero at integer `alpha`, and `scipy.special.expn`
    truncates a real order to an integer.
    """

    def density(theta):
        return mp.e ** (mp.mpf(t_value) * theta) * mp.mpf(alpha) / theta ** (alpha + 1)

    expected = float(mp.quad(density, [1.0, u_value]))
    prior = registry_prior("pareto", alpha=alpha, xi=1.0)

    assert prior.imgf(t_value, u_value) == pytest.approx(expected, rel=1e-12)


def test_pareto_symbolic_incomplete_mgf_is_correct():
    """The expression on its own, evaluated by SymPy."""
    from jumufraktiv.symbols import t as t_sym
    from jumufraktiv.symbols import u as u_sym

    expr = registry_prior("pareto", alpha=3.0, xi=1.0).imgf_sym.subs(
        {t_sym: -1.0, u_sym: 2.0}
    )

    assert float(sp.re(sp.N(expr))) == pytest.approx(
        PARETO_IMGF_AT_MINUS_ONE, rel=1e-10
    )


def test_pareto_complete_mgf_is_finite():
    """The complete MGF needs the same incomplete gamma of negative order."""
    prior = registry_prior("pareto", alpha=3.0, xi=1.0)

    def density(theta):
        return mp.e ** (-theta) * 3 / theta**4

    expected = float(mp.quad(density, [1, mp.inf]))

    assert prior.mgf(-1.0) == pytest.approx(expected, rel=1e-12)
    assert prior.cgf(-1.0) == pytest.approx(float(np.log(expected)), rel=1e-12)
    assert prior.cgf(0.0) == 0.0


def test_pareto_jax_incomplete_mgf_refuses_clearly():
    """JAX cannot express this, and the message says which function is missing.

    It needs `E_{1+alpha}` at real order; `jax.scipy.special` has `expn` at integer
    order only and `gammaincc` for a positive first argument only.
    """
    for method in ("imgf_jax", "logimgf_jax"):
        with pytest.raises(NotImplementedError, match="integer order only"):
            getattr(registry_prior("pareto", alpha=3.0, xi=1.0), method)(-1.0, 2.0)


def test_pareto_jax_complete_mgf_refuses_clearly():
    """JAX cannot express the complete MGF either, for the same reason."""
    for method in ("mgf_jax", "cgf_jax"):
        with pytest.raises(NotImplementedError, match=r"jax\.scipy\.special"):
            getattr(registry_prior("pareto", alpha=3.0, xi=1.0), method)(-1.0)


@pytest.mark.parametrize("method", ["symbolic", "auto", "expectation"])
def test_the_backends_the_pareto_refusal_recommends_actually_work(method):
    """The message names alternatives, so those must work."""
    prior = registry_prior("pareto", alpha=3.0, xi=1.0)

    def integrand(theta):
        return theta * mp.e ** (-theta) * 3 / theta**4

    expected = float(mp.log(mp.quad(integrand, [1, 2])))
    log_abs, sign = mgfDerivative(
        1, prior, method=method, t=-1.0, u=2.0, complete=False, log=True
    )

    assert sign == 1
    assert log_abs == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("order", "cgf_method"), [(0, "auto"), (1, "jet"), (1, "grad")]
)
def test_bell_reaches_the_pareto_jax_gap(order, cgf_method):
    """`bell` needs the JAX function at order 0, or when `cgf_method` asks for it.

    Its symbolic path supplies the derivatives of the incomplete CGF and not its
    value. The refusal does not recommend `bell` for that reason.
    """
    with pytest.raises(NotImplementedError, match="no JAX implementation"):
        mgfDerivative(
            order,
            registry_prior("pareto", alpha=3.0, xi=1.0),
            method="bell",
            t=-1.0,
            u=2.0,
            complete=False,
            log=True,
            cgf_method=cgf_method,
        )


# ==========================================================================
# The uniform prior's CGF
# ==========================================================================


def test_uniform_cgf_works_below_the_origin():
    """Below the origin neither factor of `(e^{bt} - e^{at}) / (t (b - a))` is positive.

    The posterior sits at `t = -b`, so this is the range the package works in.
    """
    prior = registry_prior("uniform")

    for t_value in (-50.0, -5.0, -1.0, -0.5):
        reference = float(
            mp.log(
                mp.quad(
                    lambda th, tv=t_value: mp.e ** (mp.mpf(tv) * th) / mp.mpf("1.5"),
                    [0.5, 2],
                )
            )
        )
        assert prior.cgf(t_value) == pytest.approx(reference, rel=1e-12)

    assert prior.cgf(0.0) == 0.0
