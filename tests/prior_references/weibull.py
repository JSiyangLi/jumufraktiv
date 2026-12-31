"""The Weibull prior, whose shape decides where its MGF is finite."""

import math

import mpmath as mp
import numpy as np

from prior_references._reference import PriorReference


def _density(shape, scale):
    shape, scale = mp.mpf(shape), mp.mpf(scale)

    def density(x):
        ratio = x / scale
        return shape / scale * ratio ** (shape - 1) * mp.exp(-(ratio**shape))

    return density


REFERENCE = PriorReference(
    name="weibull",
    params={"shape": 1.6, "scale": 1.3},
    density=_density(1.6, 1.3),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=math.inf,
    declared=({"shape": 0.7, "scale": 1.3}, (0.0, math.inf), ()),
    predictive=(
        {"shape": 0.7, "scale": 2.1},
        _density(0.7, 2.1),
        [0, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"shape": 0.8, "scale": 1.7},
        logpdf=lambda th: (
            np.log(0.8 / 1.7) - 0.2 * np.log(th / 1.7) - (th / 1.7) ** 0.8
        ),
        # Leaves out less than 1e-13 of the mass below.
        log_support=(-40.0, 6.0),
    ),
    symbolic_mgf=False,
    incomplete_mgf=False,
)
