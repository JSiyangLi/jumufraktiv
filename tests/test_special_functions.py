"""SymPy emits names that SciPy and NumPy do not define.

`lambdify` compiles such a name into a bare global rather than failing to
build, so the compiled function raises ``NameError`` on its first call. The
package probes every compiled expression for exactly that reason, and falls
back to symbolic substitution when the probe fails -- correct, and about eight
times slower per node.

`jumufraktiv.special` supplies the missing names so the fallback is not
reached. These tests hold both halves: the values must be right, and the fast
path must actually be taken. The same module supplies the incomplete gammas the
priors are written with, which are compared with quadrature.
"""

import warnings

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from jumufraktiv.derivativeDispatch import mgfDerivative
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.special import (
    Expint,
    _log_head,
    expint,
    log_gammainc,
    log_upper_gamma_scaled,
)
from jumufraktiv.symbolic_cache import cached_lambdify, clear_derivative_cache

PARETO = {"alpha": 3.0, "xi": 1.0}


@pytest.mark.parametrize("order", [0.5, 1.0, 2.5, 4.0, 4.5])
@pytest.mark.parametrize("argument", [0.05, 0.5, 2.0, 10.0])
def test_expint_matches_mpmath(order, argument):
    """`mpmath.expint` is reliable at these moderate orders."""
    with mp.workdps(40):
        exact = float(mp.expint(mp.mpf(order), mp.mpf(argument)))

    assert expint(order, argument) == pytest.approx(exact, rel=1e-14)


def test_expint_broadcasts_and_keeps_shape():
    """`lambdify` hands it whole arrays, so scalar-only would be useless."""
    orders = np.array([[1.5], [2.5]])
    arguments = np.array([0.5, 1.0, 2.0])

    out = expint(orders, arguments)

    assert out.shape == (2, 3)
    assert out[1, 2] == pytest.approx(expint(2.5, 2.0), rel=1e-14)
    assert np.isscalar(expint(1.5, 1.0)) or np.ndim(expint(1.5, 1.0)) == 0


def _log_integral(a, z, span):
    """``log int_1^(1+span) x^(a-1) e^(-z x) dx`` by quadrature in ``log x``.

    The integrand is divided by its peak and split on the scale on which it
    falls away from it, so that the quadrature's absolute error is a relative
    one.
    """
    with mp.workdps(30):
        a, z = mp.mpf(a), mp.mpf(z)
        end = mp.log1p(mp.mpf(span))
        if mp.isinf(end):
            end = mp.log1p((abs(a) + 1) * 40 / z)

        def exponent(y):
            return a * y - z * mp.expm1(y)

        peak = mp.mpf(0)
        if a > 0:
            peak = min(max(mp.log(a / z), 0), end) if z else end
        slope = abs(a - z * mp.exp(peak))
        width = 1 / (slope + mp.sqrt(abs(a) + z * mp.exp(peak)) + 1 / end)
        steps = [width * s * k for s in (-1, 1) for k in (1, 3, 8, 20, 60, 200)]
        cuts = sorted(
            {mp.mpf(0), peak, end, *(peak + s for s in steps if 0 < peak + s < end)}
        )
        top = exponent(peak)
        total = mp.quad(lambda y: mp.exp(exponent(y) - top), cuts)
        return float(mp.log(total) + top - z)


@pytest.mark.parametrize("a", [-300.4, -7.0, -2.0 + 1e-9, -1e-3, 0.0, 0.6, 5.0, 480.0])
def test_the_scaled_upper_gamma_matches_quadrature(a):
    """Orders of either sign, at and beside the integers.

    The spans run from an interval much narrower than the integrand's own scale
    to one that is unbounded, and `z` from the power-law regime at the origin to
    the far tail.
    """
    z = np.array([1e-7, 0.02, 1.3, 2.7, 60.0, 900.0])[:, None]
    span = np.array([1e-9, 1e-3, 0.7, 12.0, 1e4])
    got = log_upper_gamma_scaled(a, z, span)
    expected = [[_log_integral(a, u, s) for s in span] for u in z[:, 0]]
    np.testing.assert_allclose(got, expected, rtol=2e-14, atol=1e-13)

    complete = log_upper_gamma_scaled(a, z[1:, 0])
    expected = [_log_integral(a, u, np.inf) for u in z[1:, 0]]
    np.testing.assert_allclose(complete, expected, rtol=2e-14, atol=1e-13)


def test_the_scaled_upper_gamma_at_the_origin():
    """A power integral: finite over a bounded interval, and for ``a < 0``."""
    assert log_upper_gamma_scaled(-2.5, 0.0) == pytest.approx(-np.log(2.5), rel=1e-15)
    assert log_upper_gamma_scaled(0.0, 0.0) == np.inf
    assert log_upper_gamma_scaled(1.5, 0.0) == np.inf
    assert log_upper_gamma_scaled(0.0, 0.0, 6.0) == pytest.approx(
        np.log(np.log(7.0)), rel=1e-15
    )
    assert log_upper_gamma_scaled(2.0, 0.0, 6.0) == pytest.approx(
        np.log(24.0), rel=1e-15
    )
    assert log_upper_gamma_scaled(-1.0, 3.0, 0.0) == -np.inf


@pytest.mark.parametrize(("z", "span"), [(-1e-9, 1.0), (1.0, -1e-9)])
def test_the_scaled_upper_gamma_refuses_a_negative_argument(z, span):
    with pytest.raises(ValueError, match="must be >= 0"):
        log_upper_gamma_scaled(-1.5, z, span)


@pytest.mark.parametrize(("a", "x"), [(300.0, 3.0), (1e5, 8.8e4), (2.5, 1e-140)])
def test_log_gammainc_below_the_float64_range(a, x):
    """The series ``x^a e^-x / Gamma(a) sum x^k / (a (a+1) ... (a+k))``."""
    with mp.workdps(30):
        a_mp, x_mp = mp.mpf(a), mp.mpf(x)
        total, term, k = mp.mpf(0), 1 / a_mp, 0
        while term > total * mp.eps:
            total += term
            k += 1
            term *= x_mp / (a_mp + k)
        log_front = a_mp * mp.log(x_mp) - x_mp - mp.loggamma(a_mp)
        expected = float(log_front + mp.log(total))
    assert log_gammainc(a, x) == pytest.approx(expected, rel=1e-13)
    assert log_gammainc(np.array([a, 2.0]), np.array([x, 0.0]))[1] == -np.inf


@pytest.mark.parametrize(
    ("p", "z", "span"),
    [
        (101.0, 300.0, np.inf),  # mpmath.expint is 1e49 times too large here
        (3.0 - 1e-9, 0.4, np.inf),
        (3.0, 0.4, np.inf),
        (0.3, 0.0, 6.0),
        (1.0, 0.0, 6.0),
        (-138.5, 6e-6, 2.1),
        (-138.5, 30.0, 0.9),
        (2.3, 50.0, 1e-8),
    ],
)
def test_the_sympy_function_matches_the_integral(p, z, span):
    value = Expint(p, z, span).evalf(30)
    assert float(sp.log(value)) == pytest.approx(
        _log_integral(1.0 - p, z, span), rel=1e-13, abs=1e-13
    )


@pytest.mark.parametrize(
    ("p", "z", "span"),
    [
        (101, 300, None),
        (3, "2/5", None),
        ("7/2", 2, "1/3"),
        (1, 5, None),
        (3, 0, None),
        (1, 0, 6),
        ("-277/2", 30, "9/10"),
    ],
)
def test_the_sympy_function_evaluates_at_the_precision_asked_for(p, z, span):
    """Exact arguments, because SymPy evaluates a call with float ones at once."""
    exact = [sp.Rational(v) for v in (p, z, span) if v is not None]
    value = Expint(*exact).evalf(30)

    with mp.workdps(45):
        p, z, *rest = (mp.mpf(v.p) / v.q for v in exact)
        unit = 1 / (1 + abs(p) + z)
        end = rest[0] if rest else mp.inf
        inner = (unit * k for k in (1, 4, 12, 40, 120))
        cuts = [0, *(cut for cut in inner if cut < end), end]
        tail = mp.quad(lambda s: (1 + s) ** -p * mp.exp(-z * s), cuts)
        assert abs(mp.mpf(value._mpf_) / (tail * mp.exp(-z)) - 1) < 1e-28


def test_the_sympy_function_vanishes_at_infinity():
    assert Expint(sp.Rational(3, 2), sp.oo, 1).evalf() == 0


def test_the_sympy_function_compiles_without_a_namespace():
    z = sp.Symbol("z")
    expected = float(mp.expint(2.5, 1.5))
    for modules in ("mpmath", "numpy", "scipy"):
        compiled = sp.lambdify(z, Expint(2.5, z), modules)
        assert float(compiled(1.5)) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("deviations", [4.6, 6.0])
@pytest.mark.parametrize("a", [1e6, 1e7, 1e8])
def test_the_lower_incomplete_gamma_at_a_large_order(a, deviations):
    """In the lower tail, where SciPy's series is cut short."""
    x = a - deviations * np.sqrt(a)
    with mp.workdps(30):
        order, point = mp.mpf(a), mp.mpf(x)
        term = total = 1 / order
        k = 0
        while term > total * mp.mpf(10) ** -18:
            k += 1
            term *= point / (order + k)
            total += term
        integral = mp.log(total) - point
        exact = float(order * mp.log(point) + integral - mp.loggamma(order))
    assert log_gammainc(a, x) == pytest.approx(exact, abs=1e-6)
    # The same without its power and gamma function, whose logarithms are 1e8.
    head = _log_head(np.array([a]), np.array([x]))
    assert head[0] == pytest.approx(float(integral), rel=1e-15)


def test_a_short_interval_in_the_lower_tail_at_a_large_order():
    """The lower end lies where SciPy's series is cut short, and the upper does not."""
    a = 1e7
    z, span = a - 4.51 * np.sqrt(a), 0.27 / np.sqrt(a)
    with mp.workdps(30):
        area = mp.quad(
            lambda s: mp.exp((a - 1) * mp.log1p(s) - z * s), [0, mp.mpf(span)]
        )
        exact = float(mp.log(area) - z)
    assert log_upper_gamma_scaled(a, z, span) == pytest.approx(exact, abs=1e-6)


def test_the_sympy_function_differentiates_and_rewrites():
    z, s = sp.symbols("z s", positive=True)
    at = {z: 0.7, s: 1.6}
    p = 1.4
    stopped = Expint(p, z, s)

    assert stopped.diff(z) == -Expint(p - 1, z, s)
    assert float(stopped.diff(s).subs(at)) == pytest.approx(
        2.6**-1.4 * np.exp(-0.7 * 2.6), rel=1e-14
    )
    assert float(stopped.rewrite(sp.expint).subs(at).evalf()) == pytest.approx(
        float(stopped.subs(at).evalf()), rel=1e-13
    )
    assert Expint(p, z, sp.oo) == Expint(p, z)
    assert Expint(p, z, 0) == 0
    assert Expint(0.8, 0) == sp.oo


def test_the_pareto_mgf_now_compiles():
    """The property that makes the speed difference, asserted directly.

    Timing would be the obvious check and a bad one: it varies with the
    machine, so it would be either flaky or too loose to mean anything. Whether
    `cached_lambdify` returns a callable rather than `None` is a property of
    the code, and it is the one that decides which path runs.
    """
    from jumufraktiv.symbols import t as t_sym

    clear_derivative_cache()
    prior = MGFPrior.from_registry("pareto", params=PARETO)

    compiled = cached_lambdify(prior.mgf_sym_out, (t_sym,), probe=(np.array([-1.0]),))

    assert compiled is not None, (
        "the Pareto MGF still has no compiled form, so every quadrature node "
        "falls back to symbolic substitution"
    )
    assert np.isfinite(np.asarray(compiled(np.array([-1.0])), dtype=float)).all()


@pytest.mark.slow
@pytest.mark.parametrize(("order", "t"), [(1.5, -1.0), (0.5, -1.0), (1.95, -0.5)])
def test_the_compiled_path_did_not_change_the_answer(order, t):
    """A fast path may only skip work, never alter a result.

    The oracle integrates the Pareto density written out here, so it is
    independent of the package: `E[theta^a e^{t theta}]` for Pareto(3, 1).
    """
    prior = MGFPrior.from_registry("pareto", params=PARETO)

    with mp.workdps(50):
        alpha, xi = mp.mpf(PARETO["alpha"]), mp.mpf(PARETO["xi"])
        exact = mp.quad(
            lambda th: (
                th ** mp.mpf(order)
                * mp.e ** (mp.mpf(t) * th)
                * alpha
                * xi**alpha
                / th ** (alpha + 1)
            ),
            [xi, mp.inf],
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        log_abs, sign = mgfDerivative(order, prior, method="scipy", t=t, log=True)

    got = float(sign) * float(np.exp(log_abs))
    assert got == pytest.approx(float(exact), rel=1e-12)
