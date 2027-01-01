"""The improper power prior, whose density is a power of theta."""

import math

import mpmath as mp
import numpy as np

from prior_references._reference import PriorReference

REFERENCE = PriorReference(
    name="power",
    params={"power": 0.6},
    density=lambda x: x ** mp.mpf(-0.4),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=0.0,
    declared=({"power": 0.4}, (0.0, math.inf), ()),
    predictive=({"power": 1.7}, lambda x: x ** mp.mpf(0.7), [0, 1, 4, 16, mp.inf]),
    marginal=dict(
        params={"power": 1.6},
        logpdf=lambda th: 0.6 * np.log(th),
        # Leaves out less than 1e-20 of the mass.
        log_support=(-30.0, 6.0),
    ),
    proper=False,
    incomplete_mgf=False,
    log_mgf_derivative=True,
)
