"""The generalized inverse Gaussian prior, whose MGF is finite below ``psi / 2``."""

import math

import mpmath as mp
import numpy as np
from scipy.special import kv

from prior_references._reference import PriorReference


def _density(p, chi, psi):
    p, chi, psi = mp.mpf(p), mp.mpf(chi), mp.mpf(psi)
    scale = (psi / chi) ** (p / 2) / (2 * mp.besselk(p, mp.sqrt(chi * psi)))

    def density(x):
        if x == 0:
            return mp.mpf(0)
        return scale * x ** (p - 1) * mp.exp(-(chi / x + psi * x) / 2)

    return density


REFERENCE = PriorReference(
    name="generalized inverse gaussian",
    params={"p": 1.4, "chi": 0.9, "psi": 2.6},
    density=_density(1.4, 0.9, 2.6),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=1.3,
    declared=({"p": 1.4, "chi": 0.9, "psi": 2.6}, (0.0, math.inf), ()),
    predictive=(
        {"p": -1.7, "chi": 2.2, "psi": 0.8},
        _density(-1.7, 2.2, 0.8),
        [0, 0.5, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"p": 0.3, "chi": 0.7, "psi": 1.1},
        logpdf=lambda th: (
            0.15 * np.log(1.1 / 0.7)
            - np.log(2 * kv(0.3, np.sqrt(0.7 * 1.1)))
            - 0.7 * np.log(th)
            - (0.7 / th + 1.1 * th) / 2
        ),
        log_support=(-7.0, 6.0),
    ),
    symbolic_mgf=False,
    incomplete_mgf=False,
    log_mgf_derivative=True,
)
