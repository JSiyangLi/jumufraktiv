"""The truncated log-uniform prior: ``1 / theta`` above ``lower``, and improper."""

import math

import mpmath as mp
import numpy as np

from prior_references._reference import PriorReference

REFERENCE = PriorReference(
    name="truncated log uniform",
    params={"lower": 0.4},
    density=lambda x: 1 / x,
    points=(mp.mpf(0.4), mp.inf),
    mgf_finite_below=0.0,
    declared=({"lower": 0.7}, (0.7, math.inf), ()),
    predictive=({"lower": 0.3}, lambda x: 1 / x, [0.3, 1, 4, 16, mp.inf]),
    marginal=dict(
        params={"lower": 0.2},
        logpdf=lambda th: -np.log(th),
        log_support=(np.log(0.2), 6.0),
    ),
    proper=False,
    incomplete_mgf=False,
    log_mgf_derivative=True,
)
