"""The broken power-law prior against quadrature of its density.

The reference is ``E[theta^a e^{t theta}]`` with the density written out here,
integrated with mpmath and split at the break. Nothing in it comes from the
package.
"""

import mpmath as mp
import pytest

from jumufraktiv.MGFdictionary.brokenPowerLawMGF import (
    broken_power_law_log_mgf_derivative,
)

GAMMA1, GAMMA2, G1, G2 = 0.7, 2.2, 0.4, 1.5


def _log_expectation(order, t):
    """``log E[theta^order e^{t theta}]`` by quadrature on each side of the break."""

    def below(x):
        return GAMMA1 / G1 * (x / G1) ** (-GAMMA1 - 1) * x**order * mp.exp(t * x)

    def above(x):
        mass = (mp.mpf(G1) / G2) ** GAMMA1
        slope = GAMMA2 / G2 * (x / G2) ** (-GAMMA2 - 1)
        return mass * slope * x**order * mp.exp(t * x)

    with mp.workdps(30):
        far = G2 + 10 / abs(t)
        total = mp.quad(below, [G1, G2]) + mp.quad(above, [G2, far, mp.inf])
        return float(mp.log(total))


@pytest.mark.parametrize("t", [-0.5, -3.0, -20.0])
@pytest.mark.parametrize("order", [0.0, 0.7, 1.0, 2.5, 6.0])
def test_the_closed_form_derivative_matches_quadrature(order, t):
    value = broken_power_law_log_mgf_derivative(order, t, GAMMA1, GAMMA2, G1, G2)

    assert value == pytest.approx(_log_expectation(order, t), abs=1e-9)
