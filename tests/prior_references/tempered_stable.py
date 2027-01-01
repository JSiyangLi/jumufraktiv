"""The tempered stable prior at index 1/3, where its density is a Bessel function."""

import math

import mpmath as mp
import numpy as np
from scipy.special import kve

from prior_references._reference import PriorReference


def _density(lam, delta):
    r"""The tilted density with Laplace transform ``exp(-delta s**(1/3))``.

    Without the tilt and for ``delta = 1`` it is
    :math:`K_{1/3}(2 / \sqrt{27 x}) / (3 \pi x^{3/2})`.
    """
    lam, delta = mp.mpf(lam), mp.mpf(delta)

    def density(theta):
        if theta == 0:
            return mp.mpf(0)
        x = theta / delta**3
        stable = mp.besselk(mp.mpf(1) / 3, 2 / mp.sqrt(27 * x)) / (3 * mp.pi * x**1.5)
        return mp.exp(delta * mp.cbrt(lam) - lam * theta) * stable / delta**3

    return density


def _logpdf(theta, lam=0.7, delta=1.9):
    z = 2.0 / np.sqrt(27.0 * theta / delta**3)
    log_stable = np.log(kve(1.0 / 3.0, z) / (3.0 * np.pi)) - z
    log_stable -= 1.5 * np.log(theta) - 1.5 * math.log(delta)
    return delta * math.cbrt(lam) - lam * theta + log_stable


REFERENCE = PriorReference(
    name="tempered stable",
    params={"alpha": 1 / 3, "lam": 1.3, "delta": 2.1},
    density=_density(1.3, 2.1),
    points=(mp.mpf(0), mp.inf),
    mgf_finite_below=1.3,
    declared=({"alpha": 0.8, "lam": 0.6, "delta": 1.7}, (0.0, math.inf), ()),
    predictive=(
        {"alpha": 1 / 3, "lam": 0.9, "delta": 2.6},
        _density(0.9, 2.6),
        [0, 0.5, 1, 4, 16, mp.inf],
    ),
    marginal=dict(
        params={"alpha": 1 / 3, "lam": 0.7, "delta": 1.9},
        logpdf=_logpdf,
        log_support=(-9.0, 6.0),
    ),
    incomplete_mgf=False,
    log_mgf_derivative=True,
)
