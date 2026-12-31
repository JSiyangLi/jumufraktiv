"""The Burr XII prior, whose upper tail is a power law of index ``c k``."""

import math

import mpmath as mp
import numpy as np

from prior_references._reference import PriorReference


def _density(c, k, scale):
    c, k, scale = mp.mpf(c), mp.mpf(k), mp.mpf(scale)

    def density(x):
        ratio = x / scale
        return c * k / scale * ratio ** (c - 1) * (1 + ratio**c) ** (-k - 1)

    return density


REFERENCE = PriorReference(
    name="burr xii",
    params={"c": 1.8, "k": 2.5, "scale": 1.3},
    density=_density(1.8, 2.5, 1.3),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=0.0,
    declared=({"c": 0.7, "k": 3.0, "scale": 1.3}, (0.0, math.inf), ()),
    predictive=(
        {"c": 2.2, "k": 1.4, "scale": 0.9},
        _density(2.2, 1.4, 0.9),
        [0, 0.5, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"c": 1.6, "k": 1.9, "scale": 1.7},
        logpdf=lambda th: (
            np.log(1.6 * 1.9 / 1.7)
            + 0.6 * np.log(th / 1.7)
            - 2.9 * np.log1p((th / 1.7) ** 1.6)
        ),
        # Leaves out less than 1e-13 of the mass below.
        log_support=(-20.0, 6.0),
    ),
    symbolic_mgf=False,
    incomplete_mgf=False,
)
