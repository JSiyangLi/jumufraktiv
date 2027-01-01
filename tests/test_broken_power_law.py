"""The broken power-law prior against oracles that share no code with it.

Two references, both built from the density written out by hand below:

- ``quad_expectation`` integrates ``theta**a exp(t theta) p(theta)`` with mpmath
  in ``x = log(theta)``, split at the break and around the integrand's peak.
- ``exact_expectation`` is the closed form in upper incomplete gammas at 60
  digits. It is fast enough for grids, and the first test checks it against the
  quadrature so that no other test rests on algebra alone.

Nothing here calls the package to obtain an expected value.
"""

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from jumufraktiv.derivativeDispatch import mgfDerivative
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFdictionary import brokenPowerLawMGF as bpl
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.special import Expint
from jumufraktiv.symbols import t as t_sym
from jumufraktiv.symbols import u as u_sym

# (gamma1, gamma2, g1, g2). The values are not defaults of anything.
ORDINARY = (1.3, 2.7, 0.5, 2.0)
INTEGER = (1.0, 2.0, 0.5, 2.0)
SHALLOW_ABOVE = (2.0, 1.0, 1.0, 100.0)
XRAY = (0.833, 2.245, 2.557e-11, 8.85e-10)
NARROW = (2.0, 3.0, 1.0, 1.05)
PARAMETERS = [ORDINARY, INTEGER, SHALLOW_ABOVE, XRAY, NARROW]

#: The two density pieces next to a very short or very steep first segment.
STEEP = [(6.5, 0.3, 1.0, 3.0), (20.3, 30.7, 1.0, 2.0), (15.5, 3.0, 1.0, 5.0)]


# --------------------------------------------------------------------------
# Oracles
# --------------------------------------------------------------------------
def density(theta, p):
    """The density of the module docstring, in mpmath, written by hand."""
    gamma1, gamma2, g1, g2 = map(mp.mpf, p)
    theta = mp.mpf(theta)
    if theta < g1:
        return mp.mpf(0)
    if theta < g2:
        return gamma1 / g1 * (theta / g1) ** (-(gamma1 + 1))
    return (g2 / g1) ** (-gamma1) * gamma2 / g2 * (theta / g2) ** (-(gamma2 + 1))


def quad_expectation(order, t, p, upper=None):
    """``E[theta**order exp(t theta); theta <= upper]`` by direct quadrature.

    Computed for ``theta / g1`` and scaled back, because ``mp.quad`` stops on an
    absolute error and the X-ray intensities are of order 1e-10.
    """
    with mp.workdps(30):
        unit = mp.mpf(p[2])
        order, t = mp.mpf(order), mp.mpf(t) * unit
        g1, g2 = mp.mpf(1), mp.mpf(p[3]) / unit
        gamma1, gamma2 = mp.mpf(p[0]), mp.mpf(p[1])
        top = mp.inf if upper is None else mp.mpf(upper) / unit

        def below(theta):
            return gamma1 * theta ** (-(gamma1 + 1))

        def above(theta):
            return g2 ** (-gamma1) * gamma2 / g2 * (theta / g2) ** (-(gamma2 + 1))

        def piece(branch, low, high):
            """Integrate one branch in ``log(theta)``, split at its scales."""
            if high <= low:
                return mp.mpf(0)
            high = min(high, low + (order + 200) / -t)
            peak = (order + 1) / -t
            inner = [peak * mp.mpf(s) for s in ("0.1", "0.3", 1, 2, 5, 20)]
            inner += [low + mp.mpf(k) / -t for k in (1, 5, 30)]
            cuts = sorted({low, high, *(q for q in inner if low < q < high)})
            return mp.quad(
                lambda x: mp.exp(x * (order + 1) + t * mp.exp(x)) * branch(mp.exp(x)),
                [mp.log(v) for v in cuts],
            )

        total = piece(below, g1, min(g2, top)) + piece(above, g2, top)
        return total * unit**order


def exact_expectation(order, t, p, upper=None):
    """The same quantity in closed form, at 60 digits.

    ``mp.gammainc`` is wrong at some steep integer slopes, such as
    ``mp.gammainc(-100, 300)``. No test below uses it there.
    """
    with mp.workdps(60):
        order, t = mp.mpf(order), mp.mpf(t)
        gamma1, gamma2, g1, g2 = map(mp.mpf, p)

        def power_integral(n, low, high):
            """``int theta**(n - 1) exp(t theta)`` over ``[low, high]``."""
            if t == 0:
                if high is None:
                    assert n < 0, "the moment diverges"
                    return low**n / -n
                return mp.log(high / low) if n == 0 else (high**n - low**n) / n
            tail = 0 if high is None else mp.gammainc(n, -t * high)
            return (-t) ** (-n) * (mp.gammainc(n, -t * low) - tail)

        top = None if upper is None else mp.mpf(upper)
        if top is not None and top <= g1:
            return mp.mpf(0)
        total = (
            gamma1
            * g1**gamma1
            * power_integral(order - gamma1, g1, g2 if top is None else min(g2, top))
        )
        if top is None or top > g2:
            weight = (g2 / g1) ** (-gamma1) * gamma2 * g2**gamma2
            total += weight * power_integral(order - gamma2, g2, top)
        return +total


def log_exact(order, t, p, upper=None):
    return float(mp.log(exact_expectation(order, t, p, upper)))


def make_prior(p):
    return MGFPrior.from_registry(
        "broken power law",
        params=dict(zip(("gamma1", "gamma2", "g1", "g2"), p, strict=True)),
    )


# --------------------------------------------------------------------------
# The oracle itself
# --------------------------------------------------------------------------
@pytest.mark.parametrize("p", [ORDINARY, INTEGER, XRAY])
@pytest.mark.parametrize("order", [0, 1, 2.5, 6])
@pytest.mark.parametrize("z1", [0.05, 1.0, 20.0])
def test_the_two_oracles_agree(p, order, z1):
    t = -z1 / p[2]
    for upper in (None, 0.5 * (p[2] + p[3]), 3.0 * p[3]):
        by_quadrature = quad_expectation(order, t, p, upper)
        assert abs(by_quadrature / exact_expectation(order, t, p, upper) - 1) < 1e-14


# --------------------------------------------------------------------------
# Density
# --------------------------------------------------------------------------
@pytest.mark.parametrize("p", PARAMETERS)
def test_density_matches_the_formula_and_its_log(p):
    prior = make_prior(p)
    g1, g2 = p[2], p[3]
    theta = np.array([0.5 * g1, g1, np.sqrt(g1 * g2), g2, 1.7 * g2, 1e3 * g2])
    expected = np.array([float(density(v, p)) for v in theta])
    np.testing.assert_allclose(prior.pdf_func(theta), expected, rtol=1e-12)
    np.testing.assert_allclose(
        prior.logpdf_func(theta)[1:], np.log(expected[1:]), rtol=1e-12
    )
    assert prior.logpdf_func(theta)[0] == -np.inf


@pytest.mark.parametrize("p", PARAMETERS)
def test_density_integrates_to_one(p):
    """Gauss-Legendre on the package's own density, in log(theta)."""
    prior = make_prior(p)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    total = 0.0
    top = np.log(p[3]) + 40.0 / p[1]
    for low, high in ((np.log(p[2]), np.log(p[3])), (np.log(p[3]), top)):
        x = 0.5 * (high - low) * nodes + 0.5 * (high + low)
        total += (
            0.5 * (high - low) * np.sum(weights * np.exp(x) * prior.pdf_func(np.exp(x)))
        )
    assert total == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "p",
    [
        (2.0, 200.0, 1.0, 50.0),  # g2 ** (gamma2 - gamma1) overflows
        (40.0, 2.0, 1e-10, 1e-9),  # g1 ** gamma1 underflows
        (8.0, 60.0, 1e-9, 1e-8),
    ],
)
def test_density_is_finite_for_steep_slopes_at_physical_scales(p):
    """The density is an ordinary number; only the unscaled constant is not."""
    prior = make_prior(p)
    for theta in (1.01 * p[2], 1.01 * p[3]):
        expected = density(theta, p)
        assert prior.pdf_func(theta) == pytest.approx(float(expected), rel=1e-10)
        assert prior.logpdf_func(theta) == pytest.approx(
            float(mp.log(expected)), abs=1e-10
        )


# --------------------------------------------------------------------------
# Complete MGF
# --------------------------------------------------------------------------
@pytest.mark.parametrize("p", PARAMETERS)
def test_log_mgf(p):
    """From the power series near the origin to the far exponential tail."""
    z = np.array([1e-10, 1e-4, 0.3, 0.999, 1.999, 2.001, 7.0, 49.0, 400.0, 1e4])
    t = -z / p[2]
    expected = [log_exact(0, v, p) for v in t]
    np.testing.assert_allclose(
        bpl.broken_power_law_cgf(t, *p), expected, rtol=0, atol=1e-10
    )


#: Slopes beside an integer, where the incomplete gammas have poles.
NEAR_INTEGER = [(1.0 + 1e-9, 2.0 - 1e-9, 0.5, 2.0), (2.0 + 1e-6, 3.0 - 1e-6, 1.0, 4.0)]


@pytest.mark.parametrize("p", NEAR_INTEGER + STEEP)
@pytest.mark.parametrize("z1", [2.0, 20.0, 45.0, 49.0])
def test_log_mgf_near_integer_and_steep_slopes(p, z1):
    t = -z1 / p[2]
    assert bpl.broken_power_law_cgf(t, *p) == pytest.approx(
        log_exact(0, t, p), abs=1e-9
    )


def test_equal_slopes_are_a_pareto():
    """With one slope the break vanishes: M(t) = a (-t x)^a Gamma(-a, -t x)."""
    a, x = 1.7, 0.6
    for t in (-0.2, -3.0, -40.0):
        with mp.workdps(40):
            z = -mp.mpf(t) * mp.mpf(x)
            pareto = float(
                mp.log(mp.mpf(a) * z ** mp.mpf(a) * mp.gammainc(-mp.mpf(a), z))
            )
        for g2 in (0.61, 5.0):
            assert bpl.broken_power_law_cgf(t, a, a, x, g2) == pytest.approx(
                pareto, abs=1e-11
            )


def test_mgf_is_scale_equivariant():
    """M(t; g1, g2) depends on t g1 and t g2 alone."""
    for scale in (1e-9, 1e6):
        assert bpl.broken_power_law_cgf(
            -3.0 / scale, 1.3, 2.7, 0.5 * scale, 2.0 * scale
        ) == pytest.approx(bpl.broken_power_law_cgf(-3.0, *ORDINARY), abs=1e-12)


def test_mgf_domain_and_shape():
    prior = make_prior(ORDINARY)
    assert prior.mgf(0.0) == 1.0
    assert prior.mgf_finite_below == 0.0
    assert prior.max_finite_moment == ORDINARY[1]
    with pytest.raises(ValueError, match="t <= 0"):
        prior.mgf(1e-9)
    grid = np.array([[-1.0, -2.0], [0.0, -90.0]])
    out = prior.cgf(grid)
    assert out.shape == grid.shape
    np.testing.assert_array_equal(
        out.ravel(), [prior.cgf(float(v)) for v in grid.ravel()]
    )
    assert prior.mgf(np.array([])).shape == (0,)


# --------------------------------------------------------------------------
# Incomplete MGF
# --------------------------------------------------------------------------
@pytest.mark.parametrize("p", PARAMETERS)
@pytest.mark.parametrize("z1", [0.0, 1e-3, 1.0, 30.0, 200.0])
def test_log_incomplete_mgf(p, z1):
    t = -z1 / p[2]
    g1, g2 = p[2], p[3]
    for upper in (0.5 * (g1 + g2), g2, 1.3 * g2, 1e4 * g2):
        assert bpl.broken_power_law_logimgf(t, upper, *p) == pytest.approx(
            log_exact(0, t, p, upper), abs=1e-9
        )


def test_incomplete_mgf_just_above_the_lower_end():
    """``M(t, u)`` tends to ``p(g1) (u - g1) exp(t g1)``, which is small, not zero."""
    g1 = ORDINARY[2]
    for gap in (1e-8, 1e-12):
        u = g1 * (1 + gap)
        for t in (0.0, -3.0, -80.0):
            assert bpl.broken_power_law_logimgf(t, u, *ORDINARY) == pytest.approx(
                log_exact(0, t, ORDINARY, u), abs=1e-12
            )


# --------------------------------------------------------------------------
# The closed-form derivative
# --------------------------------------------------------------------------
@pytest.mark.parametrize("t", [-0.5, -3.0, -20.0])
@pytest.mark.parametrize("order", [0.0, 0.7, 1.0, 2.5, 6.0])
def test_the_closed_form_derivative_matches_quadrature(order, t):
    p = (0.7, 2.2, 0.4, 1.5)
    expected = float(mp.log(quad_expectation(order, t, p)))
    value = bpl.broken_power_law_log_mgf_derivative(order, t, *p)
    assert value == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("p", PARAMETERS)
def test_log_derivative(p):
    orders = [0, 1, 2, 3, 0.5, p[0], p[1], 20, 300]
    for z1 in (1e-3, 0.7, 12.0, 60.0, 600.0):
        t = -z1 / p[2]
        expected = [log_exact(a, t, p) for a in orders]
        got = bpl.broken_power_law_log_mgf_derivative(orders, t, *p)
        np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-8)


def test_log_derivative_random_slopes():
    """Slopes and break ratios drawn from the example's own hyperprior."""
    rng = np.random.default_rng(20261224)
    for _ in range(150):
        p = (rng.gamma(2.0), rng.gamma(2.0), 1.0, 10.0 ** rng.uniform(0.01, 3.0))
        t = -(10.0 ** rng.uniform(-2.0, 2.5))
        order = int(rng.integers(0, 30))
        assert bpl.broken_power_law_log_mgf_derivative(order, t, *p) == pytest.approx(
            log_exact(order, t, p), abs=1e-6
        )


@pytest.mark.parametrize("z1", [1e-12, 1e-8])
@pytest.mark.parametrize("order", [2.0, 2.7, 3.0, 60.0])
def test_log_derivative_close_to_the_origin(order, z1):
    t = -z1 / ORDINARY[2]
    assert bpl.broken_power_law_log_mgf_derivative(
        order, t, *ORDINARY
    ) == pytest.approx(log_exact(order, t, ORDINARY), abs=1e-8)


def test_log_derivative_when_the_order_equals_an_integer_slope():
    """Gamma(0, z) is E_1(z), which underflows float64 past z = 740."""
    for z1 in (700.0, 800.0, 5000.0):
        t = -z1 / INTEGER[2]
        assert bpl.broken_power_law_log_mgf_derivative(1, t, *INTEGER) == pytest.approx(
            log_exact(1, t, INTEGER), abs=1e-8
        )


@pytest.mark.parametrize("p", [ORDINARY, INTEGER, XRAY])
def test_moments_at_the_origin(p):
    for order in (0.0, 0.5, p[0], 0.5 * (p[0] + p[1])):
        assert bpl.broken_power_law_log_mgf_derivative(order, 0.0, *p) == pytest.approx(
            log_exact(order, 0, p), abs=1e-10
        )
    with pytest.raises(ValueError, match="diverges"):
        bpl.broken_power_law_log_mgf_derivative(p[1], 0.0, *p)


# --------------------------------------------------------------------------
# Symbolic expressions
# --------------------------------------------------------------------------
@pytest.mark.parametrize("p", [ORDINARY, INTEGER, XRAY])
def test_symbolic_expressions(p):
    prior = make_prior(p)
    for z1 in (1e-3, 1.0, 80.0):
        t = -z1 / p[2]
        value = mp.mpf(str(prior.mgf_sym.subs(t_sym, t).evalf(25)))
        assert abs(value / exact_expectation(0, t, p) - 1) < 1e-12
        for upper in (0.5 * (p[2] + p[3]), 2.0 * p[3]):
            value = mp.mpf(str(prior.imgf_sym.subs({t_sym: t, u_sym: upper}).evalf(25)))
            assert abs(value / exact_expectation(0, t, p, upper) - 1) < 1e-10
        assert prior.imgf_sym.subs({t_sym: t, u_sym: 0.5 * p[2]}) == 0


def test_the_symbolic_mgf_is_the_exponential_integral_formula():
    """``rewrite`` returns it, and the steep-slope value survives ``evalf``."""
    prior = make_prior(ORDINARY)
    rewritten = prior.mgf_sym.rewrite(sp.expint)
    assert not rewritten.has(Expint)
    assert float(rewritten.subs(t_sym, -1.3).evalf()) == pytest.approx(
        float(exact_expectation(0, -1.3, ORDINARY)), rel=1e-12
    )

    # Above the break the integrand is below exp(-120) of its value at g1.
    value = make_prior((100.0, 60.5, 1.0, 1.4)).mgf_sym.subs(t_sym, -300.0).evalf()
    with mp.workdps(30):
        cuts = [0, 0.002, 0.008, 0.03, 0.1, 0.4]
        total = mp.quad(lambda s: 100 * (1 + s) ** -101 * mp.exp(-300 * s), cuts)
        expected = float(mp.log(total) - 300)
    assert float(sp.log(value)) == pytest.approx(expected, abs=1e-10)


# --------------------------------------------------------------------------
# Through the dispatcher
# --------------------------------------------------------------------------
def dispatched(order, t, p, method, **kwargs):
    log_abs, sign = mgfDerivative(
        order=order, prior=make_prior(p), t=t, method=method, log=True, **kwargs
    )
    assert sign == 1
    return float(log_abs)


@pytest.mark.parametrize(
    ("p", "method"),
    [
        (p, method)
        for p in PARAMETERS
        for method in ("auto", "expectation", "symbolic", "bell")
    ],
)
@pytest.mark.parametrize("order", [1, 2, 5])
def test_integer_orders(p, order, method):
    t = -0.8 / p[2]
    assert dispatched(order, t, p, method) == pytest.approx(
        log_exact(order, t, p), abs=1e-9
    )


@pytest.mark.parametrize(
    ("order", "t", "p"),
    [
        (2, -0.02, ORDINARY),
        (1, -1.0, NARROW),
        (1.5, -0.01517, (0.5, 1.4999, 1.0, 6.5586)),
    ],
)
def test_the_quadrature_resolves_the_jump_at_the_break(order, t, p):
    """The density jumps by gamma2 / gamma1 at g2, inside the range."""
    assert dispatched(order, t, p, "expectation") == pytest.approx(
        log_exact(order, t, p), abs=1e-9
    )


@pytest.mark.parametrize("method", ["auto", "expectation"])
@pytest.mark.parametrize("g1", [1e-14, 1e13])
def test_the_result_does_not_depend_on_the_unit_of_theta(g1, method):
    p = (0.8, 2.2, g1, 30.0 * g1)
    assert dispatched(1, -1.0 / g1, p, method) == pytest.approx(
        log_exact(1, -1.0 / g1, p), abs=1e-8
    )


@pytest.mark.parametrize("method", ["auto", "expectation", "scipy"])
def test_a_fractional_order(method):
    assert dispatched(1.5, -1.0, ORDINARY, method) == pytest.approx(
        log_exact(1.5, -1.0, ORDINARY), abs=1e-9
    )


@pytest.mark.parametrize(
    ("order", "p"),
    [(2, ORDINARY), (1, (1.0, 3.0, 0.5, 2.0)), (2, (2.0, 3.0, 0.5, 2.0))],
)
@pytest.mark.parametrize("method", ["auto", "expectation", "symbolic", "bell"])
def test_an_integer_moment_between_the_slopes(order, p, method):
    """E[theta**a] is finite for gamma1 <= a < gamma2, and M^(a)(0) is it."""
    assert dispatched(order, 0.0, p, method) == pytest.approx(
        log_exact(order, 0, p), abs=1e-9
    )


@pytest.mark.parametrize(
    ("order", "p", "method"),
    [
        (0.5, (1.0, 3.0, 0.5, 2.0), "scipy"),
        (1.5, ORDINARY, "scipy"),
        pytest.param(1.5, ORDINARY, "mpmath", marks=pytest.mark.slow),
    ],
)
def test_a_fractional_moment_between_the_slopes(order, p, method):
    """Both kernels need ``M^(2)(0)``, whose order also lies between the slopes."""
    assert dispatched(order, 0.0, p, method) == pytest.approx(
        log_exact(order, 0, p), abs=1e-9
    )


def test_scipy_refuses_a_moment_whose_kernel_diverges():
    """Order 2.2 exists. The kernel needs the third moment, which does not."""
    with pytest.raises(ValueError, match=r"M\^\(3\)\(0\)"):
        dispatched(2.2, 0.0, ORDINARY, "scipy")


def test_a_divergent_moment_is_refused():
    with pytest.raises(ValueError, match="2\\.7"):
        dispatched(3, 0.0, ORDINARY, "auto")


@pytest.mark.parametrize("method", ["auto", "symbolic", "bell"])
@pytest.mark.parametrize("upper", [1.0, 3.0])
def test_incomplete_derivative(method, upper):
    assert dispatched(
        2, -1.0, ORDINARY, method, u=upper, complete=False
    ) == pytest.approx(log_exact(2, -1.0, ORDINARY, upper), abs=1e-9)


# --------------------------------------------------------------------------
# A whole posterior
# --------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["auto", "expectation", "symbolic"])
def test_poisson_posterior(method):
    data, scale = [1, 3, 2], 0.7
    a, b = sum(data), scale * len(data)
    posterior = MGFDerivative(
        make_prior(ORDINARY),
        data=data,
        likelihood="poisson",
        scale=scale,
        method=method,
    )
    log_c = a * np.log(scale) - sum(float(mp.log(mp.factorial(y))) for y in data)
    base = log_exact(a, -b, ORDINARY)
    assert posterior.evidence() == pytest.approx(log_c + base, abs=1e-9)
    assert posterior.post_raw_moment(1) == pytest.approx(
        log_exact(a + 1, -b, ORDINARY) - base, abs=1e-9
    )
    assert posterior.post_cdf(1.4) == pytest.approx(
        log_exact(a, -b, ORDINARY, 1.4) - base, abs=1e-9
    )
    new = 4
    predictive = (
        new * np.log(scale)
        - float(mp.log(mp.factorial(new)))
        + log_exact(a + new, -b - scale, ORDINARY)
        - base
    )
    assert posterior.post_predictive(new) == pytest.approx(predictive, abs=1e-9)


# --------------------------------------------------------------------------
# The JAX refusals
# --------------------------------------------------------------------------
def test_jax_entry_points_refuse():
    prior = make_prior(ORDINARY)
    for function, arguments in (
        (prior.mgf_jax, (-1.0,)),
        (prior.cgf_jax, (-1.0,)),
        (prior.imgf_jax, (-1.0, 1.0)),
        (prior.logimgf_jax, (-1.0, 1.0)),
    ):
        with pytest.raises(NotImplementedError, match="no JAX implementation"):
            function(*arguments)
