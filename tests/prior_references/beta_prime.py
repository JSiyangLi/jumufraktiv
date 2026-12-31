"""The beta-prime prior, whose tail is the power ``theta**(-b - 1)``."""

import math

import mpmath as mp
from scipy import stats

from prior_references._reference import PriorReference


def _density(a, b, scale):
    a, b, scale = mp.mpf(a), mp.mpf(b), mp.mpf(scale)

    def density(x):
        ratio = x / scale
        return ratio ** (a - 1) * (1 + ratio) ** (-a - b) / (mp.beta(a, b) * scale)

    return density


REFERENCE = PriorReference(
    name="beta prime",
    params={"a": 2.3, "b": 3.1, "scale": 0.7},
    density=_density(2.3, 3.1, 0.7),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=0.0,
    declared=({"a": 0.6, "b": 1.5, "scale": 1.3}, (0.0, math.inf), ()),
    predictive=(
        {"a": 1.4, "b": 2.2, "scale": 1.9},
        _density(1.4, 2.2, 1.9),
        [0, 0.5, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"a": 1.7, "b": 2.6, "scale": 0.9},
        logpdf=lambda th: stats.betaprime.logpdf(th, 1.7, 2.6, scale=0.9),
        # Leaves out less than 1e-19 of the mass.
        log_support=(-26.0, 6.0),
    ),
    symbolic_mgf=False,
    incomplete_mgf=False,
    log_mgf_derivative=True,
)
