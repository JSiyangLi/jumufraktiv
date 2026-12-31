r"""Burr XII prior density.

For shapes :math:`c > 0` and :math:`k > 0` and scale :math:`s > 0`, the
Burr type XII density on :math:`\theta > 0` is

.. math::

   p(\theta; c, k, s)
       = \frac{c k}{s} \left(\frac{\theta}{s}\right)^{c-1}
         \left(1 + \left(\frac{\theta}{s}\right)^c\right)^{-k-1}.

The hyperparameters are named ``c``, ``k`` and ``scale``, and ``c`` must be between
1e-5 and 1e6. The density behaves like :math:`\theta^{c-1}` near zero and falls
like :math:`\theta^{-ck-1}` in the upper tail. Three families are related to it:

- ``k = 1`` is the log-logistic distribution with shape ``c`` and median
  ``scale``.
- ``c = 1`` is the Lomax distribution, a Pareto distribution shifted to start at
  zero.
- For :math:`k \to \infty` with :math:`s\,k^{-1/c}` held fixed, the limit is the
  Weibull distribution with shape :math:`c` and scale :math:`s\,k^{-1/c}`.

The module supplies the density and no formula for the MGF. The package computes
the MGF, its derivatives and the incomplete MGF by integrating the density. A
method that differentiates a formula for the MGF (``"symbolic"``, ``"bell"``,
``"jax"``, ``"scipy"``, ``"mpmath"``) refuses this prior.

The MGF is finite for :math:`t \le 0` and infinite for every :math:`t > 0`. The
moment of order :math:`q \ge 0` exists for :math:`q < ck`, and is

.. math::

   E[\theta^q] = s^q\, k\, B\!\left(k - \frac{q}{c},\, 1 + \frac{q}{c}\right),

where :math:`B` is the beta function. The mean therefore exists for
:math:`ck > 1` and the variance for :math:`ck > 2`. For an order within about
0.001 of :math:`ck`, much of the moment comes from values of :math:`\theta` beyond
the largest float64, and the package can refuse it. At :math:`t < 0` every
derivative exists. For :math:`c` below about 0.03, much of the probability lies
outside the range of float64, and the MGF is refused.

As a multiplicative random effect with mean one (a frailty), take :math:`ck > 1`
and :math:`s = 1 / \left(k\,B(k - 1/c,\, 1 + 1/c)\right)`. For :math:`ck > 2` the
variance is then :math:`s^2\,k\,B(k - 2/c,\, 1 + 2/c) - 1`.

Examples
--------
>>> from scipy.special import beta
>>> from jumufraktiv import MGFPrior, mgfDerivative
>>> c, k = 2.0, 1.5
>>> scale = 1 / (k * beta(k - 1 / c, 1 + 1 / c))
>>> prior = MGFPrior.from_registry("burr xii", params={"c": c, "k": k, "scale": scale})
>>> print(f"{prior.mgf(-1.0):.6f}")
0.461138
>>> mean = mgfDerivative(1, prior, t=0.0, log=False)
>>> print(f"{mean:.6f}")
1.000000
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.symbols import theta

#: Range of ``c`` in which the integrals have relative errors below 1e-10. Above it
#: the density rises within a relative change of theta of 1e-6, and rounding of theta
#: costs digits. Below it almost no probability is within the range of float64. The
#: quadrature does not always notice.
_SMALLEST_C, _LARGEST_C = 1e-5, 1e6


def burr_xii_logpdf(
    theta_val: ArrayLike, c_val: float, k_val: float, scale_val: float
) -> float | np.ndarray:
    """Numeric log density of the Burr XII prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s). The density is zero for ``theta_val < 0``. At
        ``theta_val = 0`` it is infinite for ``c_val < 1``.
    c_val, k_val : float
        Shape parameters.
    scale_val : float
        Scale parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log p(theta)`` matching the shape of ``theta_val``.
    """
    x = np.asarray(theta_val, dtype=float)
    outside = x < 0.0  # nan stays nan
    safe = np.where(outside, 1.0, x)
    log_scale = math.log(scale_val)
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        ratio = safe / scale_val
        # The logarithm of the quotient is the more accurate of the two, unless
        # the quotient leaves float64.
        normal = (ratio >= np.finfo(float).tiny) & (ratio < np.inf)
        log_ratio = np.where(normal, np.log(ratio), np.log(safe) - log_scale)
        log_power = c_val * log_ratio
        # Above the scale, `log_power` is taken out of log(1 + exp(log_power)) and
        # combined with (c - 1) log_ratio. The terms that cancel never appear.
        below = (c_val - 1.0) * log_ratio if c_val != 1.0 else 0.0
        leading = np.where(log_ratio > 0.0, -k_val * log_power - log_ratio, below)
        bend = (k_val + 1.0) * np.log1p(np.exp(-np.abs(log_power)))
    out = math.log(c_val) + math.log(k_val) - log_scale + leading - bend
    return np.where(outside, -np.inf, out)[()]


@register_prior("burr xii")
def burr_xii_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the Burr XII prior.

    Parameters
    ----------
    params : dict
        Must contain ``c``, ``k`` and ``scale``, all positive.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or not positive, or if ``c`` is
        outside 1e-5 to 1e6.
    """
    c_val, k_val, scale_val = read_hyperparameters(
        "burr xii", params, ("c", "k", "scale")
    )
    if not _SMALLEST_C <= c_val <= _LARGEST_C:
        raise ValueError(
            f"Prior 'burr xii': c must be between {_SMALLEST_C:g} and "
            f"{_LARGEST_C:g}, got {c_val}. The density cannot be integrated in "
            "float64 outside that range."
        )

    power = (theta / scale_val) ** c_val
    return make_prior_spec(
        pdf_sym=c_val * k_val * power / theta * (1 + power) ** (-k_val - 1),
        logpdf_func=lambda x: burr_xii_logpdf(x, c_val, k_val, scale_val),
        max_finite_moment=c_val * k_val,
        # M(t) diverges at every t > 0. M(0) = 1 is finite.
        mgf_finite_below=0.0,
        support=(0.0, float("inf")),
    )
