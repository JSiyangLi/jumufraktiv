r"""Lognormal prior density.

The parameter :math:`\theta > 0` has a lognormal distribution when
:math:`\log\theta` is normal with mean :math:`\mu` and standard deviation
:math:`\sigma > 0`. The density is

.. math::

   p(\theta; \mu, \sigma)
       = \frac{1}{\sigma\theta\sqrt{2\pi}}
         \exp\!\left(-\frac{(\log\theta - \mu)^2}{2\sigma^2}\right).

``mu`` is any real number and ``sigma`` is positive. Both are on the scale of
:math:`\log\theta`, so the median of :math:`\theta` is :math:`e^\mu`.

The MGF has no elementary closed form. The module supplies the density, and
the package computes the MGF, its derivatives and the incomplete MGF by
integrating it. A method that differentiates a formula for the MGF
(``"symbolic"``, ``"bell"``, ``"jax"``, ``"scipy"``, ``"mpmath"``) refuses this
prior.

Every moment is finite, :math:`E[\theta^q] = e^{q\mu + q^2\sigma^2/2}`. The MGF
is infinite for every :math:`t > 0`, because the density decreases more slowly
than any exponential.

At :math:`t = 0` the integral for the moment of order :math:`q` is centred at
:math:`\theta = e^{\mu + q\sigma^2}`. The package integrates up to
:math:`\theta = 10^{290}` and refuses an order that needs larger values.

As a multiplicative random effect with mean one (a frailty), take
:math:`\mu = -\sigma^2/2`. The variance is then :math:`e^{\sigma^2} - 1`.

Examples
--------
>>> from jumufraktiv import MGFPrior, mgfDerivative
>>> sigma = 0.5
>>> prior = MGFPrior.from_registry(
...     "lognormal", params={"mu": -(sigma**2) / 2, "sigma": sigma}
... )
>>> print(f"{prior.mgf(-1.0):.6f}")
0.410988
>>> mean = mgfDerivative(1, prior, t=0.0, log=False)
>>> print(f"{mean:.6f}")
1.000000
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.symbols import theta

#: Below this the quadrature cannot resolve the density, and does not notice.
_SMALLEST_SIGMA = 1e-12


def lognormal_logpdf(
    theta_val: ArrayLike, mu_val: float, sigma_val: float
) -> float | np.ndarray:
    """Numeric log density of the lognormal prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s). The density is zero for ``theta_val <= 0``.
    mu_val : float
        Mean of ``log(theta)``.
    sigma_val : float
        Standard deviation of ``log(theta)``.

    Returns
    -------
    float or numpy.ndarray
        ``log p(theta)`` matching the shape of ``theta_val``.
    """
    x = np.asarray(theta_val, dtype=float)
    outside = x <= 0.0  # nan stays nan
    log_x = np.log(np.where(outside, 1.0, x))
    z = (log_x - mu_val) / sigma_val
    out = -0.5 * z**2 - log_x - math.log(sigma_val) - 0.5 * math.log(2.0 * math.pi)
    return np.where(outside, -np.inf, out)[()]


@register_prior("lognormal")
def lognormal_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the lognormal prior.

    Parameters
    ----------
    params : dict
        Must contain ``mu``, any real number, and ``sigma``, positive. They are
        the mean and the standard deviation of ``log(theta)``.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or not finite, or if ``sigma``
        is below 1e-12.
    """
    mu_val, sigma_val = read_hyperparameters(
        "lognormal", params, ("mu", "sigma"), positive=False
    )
    if sigma_val <= 0.0:
        raise ValueError(
            f"Prior 'lognormal': sigma must be greater than 0, got {sigma_val}."
        )
    if sigma_val < _SMALLEST_SIGMA:
        raise ValueError(
            f"Prior 'lognormal': sigma = {sigma_val} is too small. Below "
            f"{_SMALLEST_SIGMA:g} the density is only a few float64 values wide."
        )

    # The values go in directly: the symbols of `param` are positive, and `mu`
    # need not be.
    z = (sp.log(theta) - mu_val) / sigma_val
    return make_prior_spec(
        pdf_sym=sp.exp(-(z**2) / 2) / (sigma_val * theta * sp.sqrt(2 * sp.pi)),
        logpdf_func=lambda x: lognormal_logpdf(x, mu_val, sigma_val),
        max_finite_moment=float("inf"),
        # M(t) diverges at every t > 0. M(0) = 1 is finite.
        mgf_finite_below=0.0,
        support=(0.0, float("inf")),
    )
