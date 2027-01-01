"""The uniform prior, whose support is bounded, so its MGF is finite everywhere."""

import math

import mpmath as mp
import numpy as np

from prior_references._reference import PriorReference

REFERENCE = PriorReference(
    name="uniform",
    params={"a": 0.5, "b": 2.0},
    density=lambda x: mp.mpf(1) / mp.mpf("1.5"),
    points=(mp.mpf("0.5"), mp.mpf(2)),
    mgf_finite_below=math.inf,
    declared=({"a": 0.5, "b": 2.0}, (0.5, 2.0), ()),
    predictive=(
        {"a": 0.4, "b": 3.1},
        lambda x: 1 / mp.mpf("2.7"),
        [0.4, 1.5, 3.1],
    ),
    marginal=dict(
        params={"a": 0.5, "b": 2.0},
        logpdf=lambda th: np.full_like(th, -np.log(1.5)),
        log_support=(np.log(0.5), np.log(2.0)),
    ),
    log_mgf_derivative=True,
)
