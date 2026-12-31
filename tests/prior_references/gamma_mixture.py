"""The gamma mixture prior, whose MGF is finite below its smallest rate."""

import math

import mpmath as mp
import numpy as np
from scipy import stats

from prior_references._reference import PriorReference


def _density(weights, alpha, beta):
    """The mixture density for one ``mpf``, from shapes and rates."""
    components = [
        [mp.mpf(str(value)) for value in component]
        for component in zip(weights, alpha, beta, strict=True)
    ]
    return lambda x: mp.fsum(
        w * b**a / mp.gamma(a) * x ** (a - 1) * mp.exp(-b * x) for w, a, b in components
    )


REFERENCE = PriorReference(
    name="gamma mixture",
    params={"weights": (0.35, 0.65), "alpha": (2.0, 6.0), "beta": (4.0, 2.5)},
    density=_density((0.35, 0.65), (2.0, 6.0), (4.0, 2.5)),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=2.5,
    # The ratio of the two densities is largest at (50 - 2) / (50 - 2).
    declared=(
        {"weights": [0.999, 0.001], "alpha": [2.0, 50.0], "beta": [2.0, 50.0]},
        (0.0, math.inf),
        (1.0,),
    ),
    predictive=(
        {"weights": [0.8, 0.2], "alpha": [1.7, 9.0], "beta": [0.6, 3.0]},
        _density((0.8, 0.2), (1.7, 9.0), (0.6, 3.0)),
        [0, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"weights": [0.25, 0.75], "alpha": [2.0, 4.0], "beta": [3.0, 1.2]},
        logpdf=lambda th: np.logaddexp(
            np.log(0.25) + stats.gamma.logpdf(th, a=2.0, scale=1.0 / 3.0),
            np.log(0.75) + stats.gamma.logpdf(th, a=4.0, scale=1.0 / 1.2),
        ),
        log_support=(-30.0, 6.0),
    ),
    symbolic_fractional=True,
    log_mgf_derivative=True,
)
