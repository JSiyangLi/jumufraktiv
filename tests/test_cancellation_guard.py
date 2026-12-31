"""When differentiating an MGF cancels away the digits of the answer.

For a prior whose CGF has derivatives of alternating sign, the differentiated MGF
is a sum whose leading digits cancel. The symbolic route measures how many are
left, as ``sum|term| / |sum term|``, and refuses below eight.
"""

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from canonical import registry_prior

from jumufraktiv.derivativeDispatch import _check_cancellation, mgfDerivative
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.symbols import t as t_sym


def _uniform_expectation(order, t):
    """`E[theta^a e^{t theta}]` for Uniform(0.5, 2), at 80 digits.

    The density is written out here and not read from the prior.
    """
    with mp.workdps(80):
        return float(
            mp.quad(
                lambda x: x**order * mp.e ** (mp.mpf(t) * x) / mp.mpf("1.5"),
                [mp.mpf("0.5"), mp.mpf(2)],
            )
        )


@pytest.mark.parametrize("order", [16, 20, 30])
def test_the_symbolic_backend_refuses_an_alternating_cgf_it_cannot_compute(order):
    """`a = sum(y)` for several likelihoods, so order 30 is ordinary use.

    Evaluated in float64, the expression is wrong by 2.0e-06 at order 16, 1.8e-02 at
    20 and a factor of 5.4e+09 at 30.
    """
    with pytest.raises(ValueError, match="significant digits"):
        mgfDerivative(
            order=order,
            prior=registry_prior("uniform"),
            method="symbolic",
            t=-1.0,
            log=True,
            complete=True,
        )


@pytest.mark.parametrize("order", [6, 12])
def test_the_symbolic_backend_still_serves_orders_it_can_compute(order):
    """The refusal must be about the loss, not about the prior.

    At order 6 the terms cancel by a factor of 4.4e+02 and at order 12 by 9.6e+06,
    leaving 13.4 and 9.0 of float64's 16 digits.
    """
    exact = _uniform_expectation(order, -1.0)

    log_abs, sign = mgfDerivative(
        order=order,
        prior=registry_prior("uniform"),
        method="symbolic",
        t=-1.0,
        log=True,
        complete=True,
    )
    got = float(np.atleast_1d(sign)[0]) * float(np.exp(np.atleast_1d(log_abs)[0]))

    assert got == pytest.approx(exact, rel=1e-8)


@pytest.mark.parametrize("method", ["auto", "expectation"])
@pytest.mark.parametrize("order", [6, 12, 16, 20, 30])
def test_two_other_routes_compute_all_of_them(order, method):
    """The refusal must not remove the answer, only the route that fails.

    `method='auto'` uses the prior's closed form, and `method='expectation'`
    integrates `theta^a e^{t theta}` against the density. Both add positive terms.
    """
    exact = _uniform_expectation(order, -1.0)

    log_abs, sign = mgfDerivative(
        order=order,
        prior=registry_prior("uniform"),
        method=method,
        t=-1.0,
        log=True,
        complete=True,
    )
    got = float(np.atleast_1d(sign)[0]) * float(np.exp(np.atleast_1d(log_abs)[0]))

    assert got == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("order", [6, 20, 40])
def test_a_one_signed_cgf_is_never_refused(order):
    """Gamma's terms cannot cancel: the ratio is exactly 1.0 at every order."""
    prior = registry_prior("gamma", alpha=2.0, beta=3.0)

    with mp.workdps(80):
        exact = float(
            mp.gamma(2 + order)
            / mp.gamma(2)
            * mp.mpf(3) ** 2
            / mp.mpf(4) ** (2 + order)
        )

    log_abs, sign = mgfDerivative(
        order=order, prior=prior, method="symbolic", t=-1.0, log=True, complete=True
    )
    got = float(np.atleast_1d(sign)[0]) * float(np.exp(np.atleast_1d(log_abs)[0]))

    assert got == pytest.approx(exact, rel=1e-12)


# ==========================================================================
# The guard on its own
# ==========================================================================
def _cancellation_check(expr, t_values):
    """Call the guard directly.

    The inputs wanted here are a term structure. Reaching total cancellation through
    a registry prior would mean searching for an evaluation point that produces it.
    """
    _check_cancellation(
        expr, np.asarray(t_values, dtype=float), 3, MGFPrior(), "symbolic"
    )


def test_terms_that_cancel_to_exactly_zero_are_refused():
    """Complete cancellation leaves no digit at all.

    `exp(t) - exp(2t)` is 1 - 1 at the origin. The true value cannot be zero, since
    `D^a M(t) = E[theta^a e^(t theta)]` is strictly positive.
    """
    expr = sp.exp(t_sym) - sp.exp(2 * t_sym)

    with pytest.raises(ValueError, match="cancels to exactly zero"):
        _cancellation_check(expr, [0.0])


def test_one_cancelled_point_is_not_excused_by_its_neighbours():
    """The first point cancels completely and the other two are well conditioned."""
    expr = sp.exp(t_sym) - sp.exp(2 * t_sym)

    with pytest.raises(ValueError, match="cancels to exactly zero"):
        _cancellation_check(expr, [0.0, -1.0, -2.0])


def test_terms_that_are_all_zero_are_not_cancellation():
    """Zero terms that sum to zero have lost no digits."""
    _cancellation_check(sp.Integer(0) * t_sym, [0.0, -1.0])
