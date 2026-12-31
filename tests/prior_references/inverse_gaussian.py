"""The inverse Gaussian prior, whose MGF is finite below ``lam / (2 mu**2)``."""

import math

import mpmath as mp
from scipy import stats

from prior_references._reference import PriorReference

REFERENCE = PriorReference(
    name="inverse gaussian",
    params={"mu": 1.25, "lam": 4.0},
    density=lambda x: (
        mp.sqrt(4 / (2 * mp.pi * x**3))
        * mp.e ** (-4 * (x - mp.mpf("1.25")) ** 2 / (2 * mp.mpf("1.25") ** 2 * x))
        if x > 0
        else mp.mpf(0)
    ),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=1.28,
    declared=({"mu": 1.25, "lam": 4.0}, (0.0, math.inf), ()),
    predictive=(
        {"mu": 1.3, "lam": 3.7},
        lambda x: (
            mp.sqrt(mp.mpf("3.7") / (2 * mp.pi * x**3))
            * mp.exp(-3.7 * (x - mp.mpf("1.3")) ** 2 / (2 * mp.mpf("1.3") ** 2 * x))
            if x > 0
            else mp.mpf(0)
        ),
        [0, 0.5, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"mu": 1.25, "lam": 4.0},
        logpdf=lambda th: stats.invgauss.logpdf(th, mu=1.25 / 4.0, scale=4.0),
        log_support=(-5.0, 6.0),
    ),
    log_mgf_derivative=True,
)
