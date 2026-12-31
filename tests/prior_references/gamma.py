"""The Gamma prior, at the shape and rate of the canonical problem."""

import math

import mpmath as mp
from scipy import stats

from prior_references._reference import PriorReference

REFERENCE = PriorReference(
    name="gamma",
    params={"alpha": 2.0, "beta": 3.0},
    density=lambda x: 3.0**2 * x ** (2 - 1) * mp.e ** (-3 * x) / mp.gamma(2),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=3.0,
    declared=({"alpha": 2.0, "beta": 3.0}, (0.0, math.inf), ()),
    predictive=(
        {"alpha": 1.7, "beta": 0.6},
        lambda x: mp.mpf("0.6") ** 1.7 * x**0.7 * mp.exp(-0.6 * x) / mp.gamma(1.7),
        [0, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"alpha": 2.0, "beta": 3.0},
        logpdf=lambda th: stats.gamma.logpdf(th, a=2.0, scale=1.0 / 3.0),
        # Leaves out less than 1e-26 of the mass.
        log_support=(-30.0, 6.0),
    ),
    symbolic_fractional=True,
    log_mgf_derivative=True,
)
