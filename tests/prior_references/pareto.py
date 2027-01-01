"""The Pareto prior, whose support starts at its scale."""

import math

import mpmath as mp
import numpy as np
from scipy import stats

from prior_references._reference import PriorReference

REFERENCE = PriorReference(
    name="pareto",
    params={"alpha": 2.5, "xi": 1.0},
    density=lambda x: mp.mpf("2.5") / x ** mp.mpf("3.5"),
    points=(mp.mpf(1), mp.inf),
    mgf_finite_below=0.0,
    declared=({"alpha": 2.5, "xi": 1.3}, (1.3, math.inf), ()),
    predictive=(
        {"alpha": 2.5, "xi": 0.8},
        lambda x: 2.5 * mp.mpf("0.8") ** 2.5 / x**3.5,
        [0.8, 1.5, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"alpha": 2.5, "xi": 0.8},
        logpdf=lambda th: stats.pareto.logpdf(th, b=2.5, scale=0.8),
        log_support=(np.log(0.8), 6.0),
    ),
    log_mgf_derivative=True,
)
