"""The broken power-law prior: two power laws, with a jump where they meet."""

import math

import mpmath as mp
import numpy as np

from prior_references._reference import PriorReference


def _density(x):
    gamma1, gamma2, g1, g2 = (mp.mpf(v) for v in ("0.7", "2.2", "0.4", "1.5"))
    if x < g2:
        return gamma1 / g1 * (x / g1) ** (-(gamma1 + 1))
    return (g1 / g2) ** gamma1 * gamma2 / g2 * (x / g2) ** (-(gamma2 + 1))


REFERENCE = PriorReference(
    name="broken power law",
    params={"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5},
    density=_density,
    points=(mp.mpf("0.4"), mp.mpf("1.5"), mp.inf),
    mgf_finite_below=0.0,
    declared=(
        {"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5},
        (0.4, math.inf),
        (1.5,),
    ),
    predictive=(
        {"gamma1": 0.9, "gamma2": 2.4, "g1": 0.3, "g2": 1.6},
        lambda x: (
            0.9 * mp.mpf("0.3") ** 0.9 / x**1.9
            if x < 1.6
            else 2.4 * mp.mpf("1.6") ** 1.5 * mp.mpf("0.3") ** 0.9 / x**3.4
        ),
        [0.3, 0.8, 1.6, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5},
        logpdf=lambda th: np.where(
            th < 1.5,
            np.log(0.7 / 0.4) - 1.7 * np.log(th / 0.4),
            np.log(2.2 / 1.5) - 0.7 * np.log(1.5 / 0.4) - 3.2 * np.log(th / 1.5),
        ),
        # The jump at g2 falls on the 8th of the 41 panel edges.
        log_support=(np.log(0.4), np.log(0.4) + 5.0 * np.log(1.5 / 0.4)),
    ),
    log_mgf_derivative=True,
)
