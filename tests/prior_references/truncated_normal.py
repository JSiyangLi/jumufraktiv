"""The truncated normal prior, a normal density restricted to ``theta > lower``."""

import math

import mpmath as mp
from scipy import stats

from prior_references._reference import PriorReference


def _density(mu, sigma, lower):
    mu, sigma, lower = mp.mpf(mu), mp.mpf(sigma), mp.mpf(lower)
    mass = mp.erfc((lower - mu) / (sigma * mp.sqrt(2))) / 2

    def density(x):
        height = mp.exp(-(((x - mu) / sigma) ** 2) / 2)
        return height / (sigma * mp.sqrt(2 * mp.pi) * mass)

    return density


REFERENCE = PriorReference(
    name="truncated normal",
    params={"mu": 0.8, "sigma": 1.1, "lower": 0.3},
    density=_density(0.8, 1.1, 0.3),
    points=(mp.mpf(0.3), mp.inf),
    mgf_finite_below=math.inf,
    declared=({"mu": -0.4, "sigma": 1.3, "lower": 0.6}, (0.6, math.inf), ()),
    predictive=(
        {"mu": -0.5, "sigma": 1.6, "lower": 0.2},
        _density(-0.5, 1.6, 0.2),
        [0.2, 1, 2, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"mu": 1.4, "sigma": 0.9, "lower": 0.1},
        logpdf=lambda th: stats.truncnorm.logpdf(
            th, (0.1 - 1.4) / 0.9, math.inf, loc=1.4, scale=0.9
        ),
        log_support=(math.log(0.1), 2.5),
    ),
    symbolic_mgf=False,
    incomplete_mgf=False,
)
