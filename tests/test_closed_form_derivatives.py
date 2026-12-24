"""The closed forms for `log D^a M(t)` that priors declare.

The reference is mpmath quadrature of ``theta^a e^{t theta} p(theta)``.
"""

import mpmath as mp
import numpy as np
import pytest
from canonical import PRIOR_PARAMS
from test_incomplete_mgf import PRIORS

from jumufraktiv import MGFPrior, list_priors

#: The priors that declare a closed form for `log D^a M(t)`. Their densities are
#: written out in mpmath in `test_incomplete_mgf.py`.
CLOSED_FORMS = {"gamma", "inverse gaussian"}


def _prior(name):
    return MGFPrior.from_registry(name, params=PRIOR_PARAMS[name])


def _exact(name, order, t_value):
    density, _ = PRIORS[name]
    peak = max(1.5, order / -t_value)
    with mp.workdps(30):
        points = [0, 0.1, 1, *(1 + peak * k for k in (0.5, 1, 2, 4, 8)), mp.inf]
        return float(
            mp.log(
                mp.quad(
                    lambda x: x**order * mp.exp(t_value * x) * density(mp.mpf(x)),
                    points,
                )
            )
        )


@pytest.mark.parametrize("name", sorted(CLOSED_FORMS))
@pytest.mark.parametrize("order", [0.0, 0.3, 1.0, 2.7, 6.0, 31.5])
@pytest.mark.parametrize("t_value", [-0.5, -20.0])
def test_a_declared_closed_form_is_the_derivative(name, order, t_value):
    got = float(np.ravel(_prior(name).log_mgf_derivative(order, t_value))[0])

    assert got == pytest.approx(_exact(name, order, t_value), abs=1e-11)


def test_every_declared_closed_form_is_in_the_table():
    declared = {
        name
        for name in list_priors()
        if MGFPrior.from_registry(name, PRIOR_PARAMS[name]).log_mgf_derivative
    }
    assert declared == CLOSED_FORMS


def test_the_gamma_closed_form_next_to_its_edge():
    """`t / beta` rounds there, and `beta - t` does not."""
    alpha, beta = 1e6, 1e6
    prior = MGFPrior.from_registry("gamma", params={"alpha": alpha, "beta": beta})
    t_value = beta * (1 - 1e-6)
    with mp.workdps(50):
        exact = -mp.mpf(alpha) * mp.log((mp.mpf(beta) - mp.mpf(t_value)) / beta)

    assert prior.log_mgf_derivative(0.0, t_value) == pytest.approx(
        float(exact), rel=1e-14
    )


@pytest.mark.parametrize("name", sorted(CLOSED_FORMS))
def test_a_closed_form_refuses_what_it_does_not_cover(name):
    edge = _prior(name).mgf_finite_below
    with pytest.raises(ValueError, match="non-negative"):
        _prior(name).log_mgf_derivative(-0.5, -1.0)
    with pytest.raises(ValueError, match=r"strictly less|finite only"):
        _prior(name).log_mgf_derivative(1.0, 1.01 * edge)


@pytest.mark.parametrize("alpha", [2.0, 99.0, 100.0, 1e6, 1e8, 1e12])
def test_a_concentrated_gamma_prior_keeps_its_digits(alpha):
    prior = MGFPrior.from_registry("gamma", params={"alpha": alpha, "beta": alpha})
    for order in (0.0, 0.5, 3.0):
        with mp.workdps(50):
            a = mp.mpf(alpha)
            exact = (
                mp.loggamma(a + order)
                - mp.loggamma(a)
                + a * mp.log(a)
                - (a + order) * mp.log(a + 1)
            )
        got = float(prior.log_mgf_derivative(order, -1.0))
        assert got == pytest.approx(float(exact), abs=1e-13)
