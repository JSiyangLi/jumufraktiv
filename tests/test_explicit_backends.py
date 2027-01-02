"""The backends a caller names with ``method=``, against closed forms.

Every reference is written out here: the Gamma prior's derivatives have a closed
form, and the other priors' are integrals of a hand-written density. A backend
that cannot reach the value must raise and name ``method='auto'``.
"""

import math
import warnings

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from canonical import registry_prior

from jumufraktiv.derivativeDispatch import (
    mgfDerivative,
    mgfDerivative_fractional,
    mgfDerivative_integer,
)
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.numeric_integerDeriv_JAX import integerDeriv_numeric_jax
from jumufraktiv.symbolic_cache import clear_derivative_cache
from jumufraktiv.symbols import param, t, theta

INTEGER_METHODS = ["symbolic", "bell", "jax"]
FRACTIONAL_METHODS = ["scipy", "mpmath"]


def _gamma(alpha=2.0, beta=3.0):
    return registry_prior("gamma", alpha=alpha, beta=beta)


def _uniform(a=0.5, b=2.0):
    return registry_prior("uniform", a=a, b=b)


def _gamma_log(order, t_value, alpha=2.0, beta=3.0, u=None):
    """``log E[theta^a e^{t theta}; theta <= u]`` for theta ~ Gamma(alpha, beta)."""
    with mp.workdps(50):
        shape, rate = mp.mpf(alpha) + order, mp.mpf(beta) - mp.mpf(t_value)
        value = (
            alpha * mp.log(beta)
            - mp.loggamma(alpha)
            + mp.loggamma(shape)
            - shape * mp.log(rate)
        )
        if u is not None:
            value += mp.log(mp.gammainc(shape, 0, rate * u, regularized=True))
        return float(value)


def _uniform_log(order, t_value, a=0.5, b=2.0, u=None):
    """The same expectation for theta ~ Uniform(a, b)."""
    with mp.workdps(50):
        low, high = mp.mpf(a), mp.mpf(b)
        top = high if u is None else min(high, mp.mpf(u))
        # Scaled by the value at the end where the exponential is largest.
        integral = mp.quad(
            lambda x: x**order * mp.exp(mp.mpf(t_value) * (x - low)), [low, top]
        )
        return float(mp.log(integral / (high - low)) + mp.mpf(t_value) * low)


# ==========================================================================
# Requests that have no answer
# ==========================================================================
@pytest.mark.parametrize(
    ("order", "method"),
    [(2, "auto"), (1.5, "auto")]
    + [(2, m) for m in INTEGER_METHODS]
    + [(1.5, m) for m in FRACTIONAL_METHODS],
)
@pytest.mark.parametrize(
    ("request_", "message"),
    [
        ({"t": math.nan}, "t must be finite"),
        ({"t": -math.inf}, "t must be finite"),
        ({"t": [-1.0, math.nan]}, "t must be finite"),
        ({"t": -1.0, "u": 0.7}, "u must be None"),
        ({"t": -1.0, "complete": False}, "u must be provided"),
        ({"t": -1.0, "u": math.nan, "complete": False}, "must not be nan"),
        ({"t": 3.0}, "is not computed at t = 3"),
        ({"t": [-1.0, 4.0]}, "diverges at t = 4"),
    ],
)
def test_an_invalid_request_is_refused_on_every_route(order, method, request_, message):
    with pytest.raises(ValueError, match=message):
        mgfDerivative(order, _gamma(), method=method, **request_)


@pytest.mark.parametrize("order", [math.nan, math.inf, [1.5, math.nan], [math.inf, 2]])
def test_an_order_that_is_not_finite_is_refused(order):
    with pytest.raises(ValueError, match="order must be finite"):
        mgfDerivative(order, _gamma(), t=-1.0)


def test_a_heavy_tailed_prior_diverges_above_the_origin():
    """Pareto(2.5, 1.2) has a finite mean and no MGF at any positive t."""
    prior = registry_prior("pareto", alpha=2.5, xi=1.2)

    with pytest.raises(ValueError, match="diverges at t = 1e-09"):
        mgfDerivative(1, prior, t=1e-9)

    # E[theta] = alpha xi / (alpha - 1)
    log_abs, _ = mgfDerivative(1, prior, t=0.0)
    assert log_abs == pytest.approx(math.log(2.5 * 1.2 / 1.5), abs=1e-9)


@pytest.mark.parametrize("method", ["symbolic", "bell"])
def test_an_incomplete_request_converges_past_the_mgf_bound(method):
    """Up to a finite u the integral exists at every t, also above beta = 3."""
    t_value, u = 4.0, 0.8
    with mp.workdps(30):
        expected = float(
            mp.log(mp.quad(lambda x: 9 * x**2 * mp.exp((t_value - 3) * x), [0, u]))
        )

    log_abs, _ = mgfDerivative(
        1, _gamma(), method=method, t=t_value, u=u, complete=False
    )

    assert log_abs == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("method", ["auto", *FRACTIONAL_METHODS])
def test_a_fractional_order_without_t_asks_for_one(method):
    with pytest.raises(ValueError, match=r"t must be provided.*method='symbolic'"):
        mgfDerivative(1.5, _gamma(), method=method)


def test_an_array_of_orders_warns_about_a_discarded_option():
    with pytest.warns(UserWarning, match="dps"):
        mgfDerivative([1.5, 2.5], _gamma(), t=-1.0, dps=50)


# ==========================================================================
# Truncation points at the limits
# ==========================================================================
@pytest.mark.parametrize(
    ("order", "method"),
    [(2, m) for m in INTEGER_METHODS] + [(1.5, m) for m in FRACTIONAL_METHODS],
)
def test_the_limits_of_u_are_answered(order, method):
    """Nothing lies below u <= 0, and u = inf is the complete MGF."""
    u = [-math.inf, -1.0, 0.0, math.inf]

    log_abs, sign = mgfDerivative(
        order, _gamma(), method=method, t=-1.0, u=u, complete=False
    )

    assert np.all(np.isneginf(log_abs[:3]))
    assert log_abs[3] == pytest.approx(_gamma_log(order, -1.0), abs=1e-12)
    assert np.all(sign == 1)


@pytest.mark.parametrize("method", INTEGER_METHODS)
def test_a_truncation_below_the_support_captures_nothing(method):
    log_abs, sign = mgfDerivative(
        3, _uniform(), method=method, t=-1.0, u=[0.3, 1.5, 3.0], complete=False
    )

    assert log_abs[0] == -math.inf
    assert log_abs[1] == pytest.approx(_uniform_log(3, -1.0, u=1.5), abs=1e-10)
    assert log_abs[2] == pytest.approx(_uniform_log(3, -1.0), abs=1e-10)
    assert np.all(sign == 1)


# ==========================================================================
# Results known to be wrong are refused
# ==========================================================================
@pytest.mark.parametrize("companion", [0.0, -1e-12, -1e-30])
def test_one_singular_point_does_not_switch_the_guard_off(companion):
    """The point at t = -1 cancels whatever its neighbour does."""
    with pytest.raises(ValueError, match=r"significant digit.*method='auto'"):
        mgfDerivative(30, _uniform(), method="symbolic", t=[-1.0, companion])


def test_a_posterior_refuses_what_its_symbolic_backend_refuses():
    """A Poisson count of 20 against Uniform(0.5, 2) needs the order-20 derivative."""
    with pytest.raises(ValueError, match=r"significant digit.*method='auto'"):
        MGFDerivative(_uniform(), data=[20], likelihood="poisson", method="symbolic")

    served = MGFDerivative(
        _uniform(), data=[4], likelihood="poisson", method="symbolic"
    )
    expected = _uniform_log(4, -1.0) - math.log(24.0)
    assert served.evidence() == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    ("order", "t_value", "a", "b"),
    [
        (7.5, -1e-2, 0.5, 2.0),
        (20.5, -1.0, 0.5, 2.0),
        (7.5, -1e-4, 0.5, 2.0),
        (7.5, -1e-4, 100.0, 101.0),
    ],
)
def test_the_fixed_grid_refuses_a_cancelled_derivative(order, t_value, a, b):
    with pytest.raises(ValueError, match="method='auto'"):
        mgfDerivative(order, _uniform(a, b), method="scipy", t=t_value)


@pytest.mark.parametrize("order", [0.5, 1.5, 6.3])
def test_the_fixed_grid_serves_what_does_not_cancel(order):
    log_abs, sign = mgfDerivative(order, _uniform(), method="scipy", t=-1.0)

    assert (log_abs, sign) == (pytest.approx(_uniform_log(order, -1.0), abs=1e-9), 1)


def _prior_with_a_cancelling_jax_mgf(a, b):
    """Uniform(a, b) as a caller might write it, a difference of exponentials."""

    def mgf(t_value):
        return (jnp.exp(b * t_value) - jnp.exp(a * t_value)) / ((b - a) * t_value)

    return MGFPrior(
        name="caller's uniform",
        mgf_sym=(sp.exp(b * t) - sp.exp(a * t)) / ((b - a) * t),
        mgf_jax=mgf,
        cgf_jax=lambda t_value: jnp.log(mgf(t_value)),
        params={},
    )


@pytest.mark.parametrize("order", [2, 5, 9])
@pytest.mark.parametrize("t_value", [-1e-3, -1e-5])
def test_jax_refuses_a_cancelled_derivative(order, t_value):
    prior = _prior_with_a_cancelling_jax_mgf(0.1, 0.7)

    with pytest.raises(ValueError, match="method='auto'"):
        mgfDerivative(order, prior, method="jax", t=t_value)


@pytest.mark.parametrize("order", [0, 2, 5, 9])
@pytest.mark.parametrize("t_value", [0.0, -1e-5, -1e-3])
def test_jax_is_right_for_the_registry_uniform_near_the_origin(order, t_value):
    log_abs, sign = mgfDerivative(order, _uniform(0.1, 0.7), method="jax", t=t_value)

    expected = _uniform_log(order, t_value, 0.1, 0.7)
    assert (log_abs, sign) == (pytest.approx(expected, abs=1e-12), 1)


@pytest.mark.parametrize(
    ("method", "order"), [("symbolic", 0), ("symbolic", 2), ("bell", 2)]
)
def test_a_removable_singularity_is_refused(method, order):
    """The symbolic form of the uniform MGF reads 0/0 at t = 0."""
    with pytest.raises(ValueError, match="method='auto'"):
        mgfDerivative(order, _uniform(), method=method, t=0.0)


def test_bell_normalises_at_the_origin():
    """Order 0 needs no cumulant, so the singular symbolic form is not used."""
    assert mgfDerivative(0, _uniform(), method="bell", t=0.0) == (0.0, 1)


def test_the_symbolic_backend_refuses_a_cancelled_incomplete_derivative():
    """A lower tail at u = 1e-3 is a small difference of incomplete gammas."""
    with pytest.raises(ValueError, match=r"significant digit.*method='auto'"):
        mgfDerivative(6, _gamma(), method="symbolic", t=-1.0, u=1e-3, complete=False)

    log_abs, _ = mgfDerivative(
        6, _gamma(), method="symbolic", t=-1.0, u=0.5, complete=False
    )
    assert log_abs == pytest.approx(_gamma_log(6, -1.0, u=0.5), abs=1e-9)


def test_the_guard_covers_a_prior_written_with_expint():
    """The order-2 terms at t = -40 partly cancel, so there is a sum to score."""
    from jumufraktiv.symbolic_cache import cached_term_values

    expr = sp.expint(2.5, -t) - sp.expint(1.5, -t) * t
    compiled = cached_term_values(expr, (t,), probe=(np.array([-1.0]),))

    with mp.workdps(30):
        expected = [float(mp.expint(2.5, 2)), float(2 * mp.expint(1.5, 2))]
    got = sorted(float(np.ravel(term)[0]) for term in compiled(np.array([-2.0])))
    assert got == pytest.approx(sorted(expected), rel=1e-12)


# ==========================================================================
# Results that depended on the unit of theta, or left float64's range
# ==========================================================================
@pytest.mark.parametrize("cgf_method", ["auto", "symbolic", "jet", "grad"])
@pytest.mark.parametrize(
    ("order", "t_value", "beta"), [(5, -1e4, 3.0), (6, -1.0, 3e8), (3, -1.0, 3e3)]
)
def test_bell_keeps_small_cumulants(order, t_value, beta, cgf_method):
    """The k-th cumulant scales as theta^k, so none is negligible by its size."""
    log_abs, sign = mgfDerivative(
        order, _gamma(beta=beta), method="bell", t=t_value, cgf_method=cgf_method
    )

    expected = _gamma_log(order, t_value, beta=beta)
    assert (log_abs, sign) == (pytest.approx(expected, abs=1e-9), 1)


@pytest.mark.parametrize(
    ("method", "options"),
    [("jax", {}), ("bell", {}), ("bell", {"cgf_method": "jet"})],
)
@pytest.mark.parametrize(
    ("order", "t_value", "alpha", "beta"),
    [
        (20, -1e17, 2.0, 3.0),
        (5, -1e80, 2.0, 3.0),
        (20, -1e150, 2.0, 3.0),
        (5, -1e40, 0.7, 1e-90),
        (5, -1e-90, 2.0, 1e-90),
        # E[theta^n] is far above the n-th power of the mean.
        (20, -1.0, 1e-20, 1.0),
    ],
)
def test_derivatives_whose_parts_leave_float64(
    order, t_value, alpha, beta, method, options
):
    """The value at ``t = -1e80`` came out 23% too small, without an error."""
    log_abs, sign = mgfDerivative(
        order, _gamma(alpha, beta), method=method, t=t_value, **options
    )

    expected = _gamma_log(order, t_value, alpha, beta)
    assert (log_abs, sign) == (pytest.approx(expected, rel=1e-12, abs=1e-9), 1)


@pytest.mark.parametrize(
    ("order", "t_value", "a", "b"),
    [(5, -1.0, 1e-3, 3e-3), (5, -1e-4, 0.5, 2.0), (7, -1e-3, 0.1, 0.7)],
)
def test_bell_recovers_a_cancelling_cumulant(order, t_value, a, b):
    log_abs, sign = mgfDerivative(order, _uniform(a, b), method="bell", t=t_value)

    expected = _uniform_log(order, t_value, a, b)
    assert (log_abs, sign) == (pytest.approx(expected, abs=1e-9), 1)


def test_cgf_method_is_matched_without_case():
    log_abs, _ = mgfDerivative(4, _gamma(), method="bell", t=-1.0, cgf_method="JET")

    assert log_abs == pytest.approx(_gamma_log(4, -1.0), abs=1e-12)


@pytest.mark.parametrize("order", [0, 1, 3])
def test_jax_uses_the_cgf_where_the_mgf_underflows(order):
    log_abs, sign = mgfDerivative(
        order, _gamma(200.0, 1.0), method="jax", t=[-1.0, -100.0]
    )

    expected = [_gamma_log(order, x, 200.0, 1.0) for x in (-1.0, -100.0)]
    assert log_abs == pytest.approx(expected, abs=1e-9)
    assert np.all(sign == 1)


def test_jax_does_not_differentiate_at_order_zero():
    """A function without a derivative still has a value."""

    def mgf(x):
        return jax.pure_callback(np.exp, jnp.zeros(()), x, vmap_method="expand_dims")

    prior = MGFPrior(mgf_jax=mgf, cgf_jax=lambda x: x)

    log_abs, _ = integerDeriv_numeric_jax(-1.0, prior, 0)
    assert log_abs == pytest.approx(-1.0, abs=1e-12)


@pytest.mark.parametrize("order", [0, 1])
def test_jax_refuses_where_the_cgf_underflows_too(order):
    prior = _prior_with_a_cancelling_jax_mgf(100.0, 101.0)

    with pytest.raises(ValueError, match="method='auto'"):
        mgfDerivative(order, prior, method="jax", t=-20.0)


@pytest.mark.parametrize("order", [0, 1, 5])
def test_jax_is_right_where_the_registry_uniform_mgf_underflows(order):
    log_abs, sign = mgfDerivative(order, _uniform(100.0, 101.0), method="jax", t=-20.0)

    expected = _uniform_log(order, -20.0, 100.0, 101.0)
    assert (log_abs, sign) == (pytest.approx(expected, abs=1e-9), 1)


@pytest.mark.parametrize("beta", [3e-9, 3e-4, 3e6])
@pytest.mark.parametrize("order", [0.02, 0.5, 6.3])
def test_the_fixed_grid_does_not_depend_on_the_unit_of_theta(order, beta):
    t_value = -beta / 3.0

    log_abs, _ = mgfDerivative(order, _gamma(beta=beta), method="scipy", t=t_value)

    assert log_abs == pytest.approx(_gamma_log(order, t_value, beta=beta), abs=1e-9)


def test_the_symbolic_backend_reports_values_near_the_smallest_float():
    """Between 5e-324 and 1e-300 a float64 is non-zero, and so is the value."""
    order, t_value = 3, -float(np.exp(148.0))
    expected = _gamma_log(order, t_value)
    assert -745.0 < expected < math.log(1e-300)

    log_abs, _ = mgfDerivative(order, _gamma(), method="symbolic", t=t_value)

    assert log_abs == pytest.approx(expected, abs=1e-9)


# ==========================================================================
# mpmath
# ==========================================================================
@pytest.mark.parametrize("use_tan", [False, True])
@pytest.mark.parametrize(
    ("order", "t_value", "alpha", "beta"),
    [(40.5, -1000.0, 2.0, 3.0), (0.5, -20.0, 200.0, 10.0), (1.5, -5e2, 100.0, 1.0)],
)
def test_mpmath_is_accurate_for_a_small_value(order, t_value, alpha, beta, use_tan):
    """The quadrature's own stopping rule is absolute, at 10**-dps."""
    log_abs, sign = mgfDerivative(
        order, _gamma(alpha, beta), method="mpmath", t=t_value, dps=30, use_tan=use_tan
    )

    expected = _gamma_log(order, t_value, alpha, beta)
    assert (log_abs, sign) == (pytest.approx(expected, abs=1e-9), 1)


def test_mpmath_recovers_a_cancelling_derivative():
    log_abs, sign = mgfDerivative(
        4.5, _uniform(0.1, 0.7), method="mpmath", t=-1e-2, dps=40
    )

    expected = _uniform_log(4.5, -1e-2, 0.1, 0.7)
    assert (log_abs, sign) == (pytest.approx(expected, abs=1e-12), 1)


def test_mpmath_raises_when_its_quadrature_does_not_converge():
    with pytest.raises(RuntimeError, match="did not converge"):
        mgfDerivative(7.5, _uniform(0.1, 0.7), method="mpmath", t=-1e-2, dps=15)


@pytest.mark.parametrize("use_tan", [False, True])
def test_mpmath_leaves_the_global_precision_alone(use_tan):
    with mp.workdps(17):
        mgfDerivative(1.5, _gamma(), method="mpmath", t=-1.0, dps=25, use_tan=use_tan)

        assert mp.mp.dps == 17


@pytest.mark.parametrize("option", [{"tol": 1e-6}, {"integer_method": "jax"}])
def test_mpmath_reports_an_option_it_does_not_read(option):
    with pytest.warns(UserWarning, match="no effect"):
        mgfDerivative(1.5, _gamma(), method="mpmath", t=-1.0, dps=20, **option)


# ==========================================================================
# Shapes, types and options
# ==========================================================================
@pytest.mark.parametrize("log", [True, False])
@pytest.mark.parametrize(
    ("order", "method"),
    [(0, m) for m in INTEGER_METHODS]
    + [(2, m) for m in INTEGER_METHODS]
    + [(1.5, "scipy"), pytest.param(1.5, "mpmath", marks=pytest.mark.slow)],
)
@pytest.mark.parametrize("u", [None, 0.9])
def test_values_and_types_do_not_depend_on_the_backend(order, method, log, u):
    options = {"complete": u is None, "u": u, "log": log, "method": method}
    if method == "mpmath":
        options["dps"] = 20
    points = [-1.0, -2.0]
    expected = np.array([_gamma_log(order, x, u=u) for x in points])

    scalar = mgfDerivative(order, _gamma(), t=points[0], **options)
    batch = mgfDerivative(order, _gamma(), t=points, **options)

    if log:
        assert (type(scalar[0]), type(scalar[1])) == (float, int)
        assert batch[1].dtype.kind == "i"
        assert scalar[1] == 1 and np.all(batch[1] == 1)
        scalar, batch = scalar[0], batch[0]
    else:
        assert type(scalar) is float
        expected = np.exp(expected)
    assert isinstance(batch, np.ndarray)
    assert scalar == pytest.approx(expected[0], rel=1e-9)
    assert batch == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("method", "option"),
    [
        ("mpmath", {"cgf_method": "jet"}),
        ("symbolic", {"tol": 1e-6}),
        ("scipy", {"dps": 40}),
    ],
)
def test_the_fractional_entry_point_warns_about_a_sibling_option(method, option):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        log_abs, _ = mgfDerivative_fractional(
            1.5, _gamma(), method=method, t=-1.0, **option
        )

    assert any("no effect" in str(w.message) for w in caught)
    assert log_abs == pytest.approx(_gamma_log(1.5, -1.0), abs=1e-9)


def test_bell_keeps_the_symbolic_cgf_where_it_is_short():
    """The choice rests on the size of the expression, never on a clock."""
    from jumufraktiv.numeric_symbolic_decision import suggest_symbolic

    assert suggest_symbolic(sp.log(_gamma().mgf_sym), t, 4)


# ==========================================================================
# A free hyperparameter
# ==========================================================================
def _half_symbolic_gamma():
    """Gamma(alpha, 3) with alpha left symbolic."""
    alpha = param("alpha")
    return alpha, MGFPrior(
        mgf_sym=(3 / (3 - t)) ** alpha,
        pdf_sym=3**alpha * theta ** (alpha - 1) * sp.exp(-3 * theta) / sp.gamma(alpha),
    ).as_MGFPrior()


@pytest.mark.parametrize("log", [True, False])
def test_a_symbolic_result_is_the_derivative_whatever_log_says(log):
    alpha, prior = _half_symbolic_gamma()
    points = [-1.0, -2.0]
    expected = [math.exp(_gamma_log(1, x)) for x in points]

    scalar = mgfDerivative(1, prior, method="symbolic", t=points[0], log=log)
    direct = mgfDerivative_integer(1, prior, t=points[0], log=log)
    batch = mgfDerivative(1, prior, method="symbolic", t=points, log=log)

    assert float(scalar.subs(alpha, 2)) == pytest.approx(expected[0], rel=1e-12)
    assert float(direct.subs(alpha, 2)) == pytest.approx(expected[0], rel=1e-12)
    values = [float(expr.subs(alpha, 2)) for expr in batch]
    assert values == pytest.approx(expected, rel=1e-12)


def test_a_symbolic_posterior_keeps_its_closed_forms():
    """Poisson counts [1, 2, 3] turn Gamma(2, 3) into Gamma(8, 6)."""
    alpha, prior = _half_symbolic_gamma()
    post = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson", scale=1.0)

    def at_two(expr):
        return float(expr.subs(alpha, 2).evalf())

    log_evidence = _gamma_log(6, -3.0) - math.log(12.0)
    log_predictive = _gamma_log(8, -4.0) - math.log(2.0) - _gamma_log(6, -3.0)

    assert math.log(at_two(post.evidence())) == pytest.approx(log_evidence)
    assert at_two(post.post_predictive(2, log=True)) == pytest.approx(log_predictive)
    assert at_two(post.post_raw_moment(1, log=False)) == pytest.approx(8 / 6)


# ==========================================================================
# Priors written by hand
# ==========================================================================
@pytest.mark.parametrize("order", [1, 2])
def test_bell_refuses_once_its_digits_run_out(order):
    """At t = -50 the half-normal's cumulants cancel through 500 digits."""
    prior = MGFPrior(
        mgf_sym=sp.exp(t**2 / 2) * (1 + sp.erf(t / sp.sqrt(2))),
        pdf_sym=sp.sqrt(2 / sp.pi) * sp.exp(-(theta**2) / 2),
    ).as_MGFPrior()
    log_abs, _ = mgfDerivative(order, prior, method="bell", t=-20.0)
    with mp.workdps(30):
        exact = mp.quad(
            lambda x: 2 * mp.npdf(x) * x**order * mp.exp(-20 * x), [0, 0.1, 0.5, 2, 9]
        )
    assert log_abs == pytest.approx(float(mp.log(exact)), abs=1e-9)

    with pytest.raises(ValueError, match="method='auto'"):
        mgfDerivative(order, prior, method="bell", t=-50.0)


@pytest.mark.parametrize("order", [1, 3])
def test_bell_on_a_mixture_with_a_part_that_cancels(order):
    """``1 + erf`` is 0 at 40 and at 80 digits, where the rest looks settled."""
    prior = MGFPrior(
        mgf_sym=(1 / (1 - t) + sp.exp(t**2 / 2) * (1 + sp.erf(t / sp.sqrt(2)))) / 2,
        pdf_sym=(sp.exp(-theta) + sp.sqrt(2 / sp.pi) * sp.exp(-(theta**2) / 2)) / 2,
    ).as_MGFPrior()
    log_abs, _ = mgfDerivative(order, prior, method="bell", t=-20.0)
    with mp.workdps(30):
        exact = mp.quad(
            lambda x: x**order * mp.exp(-20 * x) * (mp.exp(-x) / 2 + mp.npdf(x)),
            [0, 0.1, 0.5, 2, 9],
        )
    assert log_abs == pytest.approx(float(mp.log(exact)), abs=1e-9)


@pytest.mark.parametrize("t_value", [-5e-8, -2.1e-7, -1e-12])
@pytest.mark.parametrize(("method", "order"), [("jax", 0), ("jax", 1), ("bell", 0)])
def test_a_cancelled_value_that_varies_smoothly_is_refused(method, order, t_value):
    """The noise of a difference of exponentials is quantised near the origin."""
    symbolic = (sp.exp(2 * t) - sp.exp(t / 2)) / (sp.Rational(3, 2) * t)
    pdf = sp.Piecewise((sp.Rational(2, 3), (theta >= 0.5) & (theta <= 2)), (0, True))
    prior = MGFPrior(mgf_sym=symbolic, pdf_sym=pdf).as_MGFPrior()

    try:
        log_abs, _ = mgfDerivative(order, prior, method=method, t=t_value)
    except ValueError as error:
        assert "method='auto'" in str(error)
    else:
        assert log_abs == pytest.approx(_uniform_log(order, t_value), abs=1e-6)


def test_a_warning_made_an_error_does_not_disable_the_cancellation_guard():
    """The first call probes the compiled terms at a point that reads 0/0."""
    clear_derivative_cache()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="method='auto'"):
            mgfDerivative(5, _uniform(), method="symbolic", t=0.0)

    with pytest.raises(ValueError, match="significant digit"):
        mgfDerivative(5, _uniform(), method="symbolic", t=-1e-3)


@pytest.mark.parametrize(
    ("name", "params", "edge"),
    [
        ("uniform", {"a": 0.5, "b": 2.0}, 0.5),
        ("pareto", {"alpha": 2.5, "xi": 1.2}, 1.2),
        ("heaviside", {"k": 0.5}, 0.5),
    ],
)
@pytest.mark.parametrize("method", ["symbolic", "bell"])
def test_nothing_lies_below_the_start_of_the_support(name, params, edge, method):
    log_abs, _ = mgfDerivative(
        2,
        registry_prior(name, **params),
        method=method,
        t=-1.0,
        u=[edge, edge + 0.5],
        complete=False,
    )
    assert log_abs[0] == -math.inf
    assert np.isfinite(log_abs[1])


@pytest.mark.parametrize("t_value", [None, -1.0])
def test_a_free_symbol_as_the_order_is_refused(t_value):
    with pytest.raises(NotImplementedError, match="n"):
        mgfDerivative(sp.Symbol("n"), registry_prior("gamma"), t=t_value)


@pytest.mark.parametrize("method", ["auto", "symbolic"])
def test_a_symbolic_number_is_checked_like_a_number(method):
    prior = registry_prior("pareto", alpha=2.5, xi=1.0)
    with pytest.raises(ValueError, match=r"does not exist|exists only"):
        mgfDerivative(sp.Integer(3), prior, method=method, t=0.0)
