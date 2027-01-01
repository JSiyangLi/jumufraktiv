"""The Heaviside prior: 1 above its threshold, and improper."""

import math

import mpmath as mp
import numpy as np

from prior_references._reference import PriorReference

REFERENCE = PriorReference(
    name="heaviside",
    params={"k": 0.5},
    density=lambda x: mp.mpf(1),
    points=(mp.mpf("0.5"), mp.inf),
    mgf_finite_below=0.0,
    declared=({"k": 0.7}, (0.7, math.inf), ()),
    predictive=({"k": 0.7}, lambda x: mp.mpf(1), [0.7, 1.5, 4, 16, mp.inf]),
    marginal=dict(
        params={"k": 0.5}, logpdf=np.zeros_like, log_support=(np.log(0.5), 6.0)
    ),
    proper=False,
    log_mgf_derivative=True,
)
