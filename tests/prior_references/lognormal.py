"""The lognormal prior, whose MGF is finite only for ``t <= 0``."""

import math

import mpmath as mp
import numpy as np

from prior_references._reference import PriorReference


def _density(mu, sigma):
    mu, sigma = mp.mpf(mu), mp.mpf(sigma)

    def density(x):
        if x == 0:
            return mp.mpf(0)
        z = (mp.log(x) - mu) / sigma
        return mp.exp(-(z**2) / 2) / (sigma * x * mp.sqrt(2 * mp.pi))

    return density


REFERENCE = PriorReference(
    name="lognormal",
    params={"mu": -0.3, "sigma": 0.8},
    density=_density(-0.3, 0.8),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=0.0,
    declared=({"mu": -0.3, "sigma": 0.8}, (0.0, math.inf), ()),
    predictive=(
        {"mu": 0.4, "sigma": 0.6},
        _density(0.4, 0.6),
        [0, 0.5, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"mu": 0.2, "sigma": 1.1},
        logpdf=lambda th: (
            -0.5 * ((np.log(th) - 0.2) / 1.1) ** 2
            - np.log(1.1 * th)
            - 0.5 * np.log(2 * np.pi)
        ),
        log_support=(-13.0, 6.0),
    ),
    symbolic_mgf=False,
    incomplete_mgf=False,
)
