r"""Weibull prior density.

For shape :math:`k > 0` and scale :math:`s > 0`, the Weibull density on
:math:`\theta > 0` is

.. math::

   p(\theta; k, s)
       = \frac{k}{s} \left(\frac{\theta}{s}\right)^{k-1}
         \exp\!\left(-\left(\frac{\theta}{s}\right)^k\right).

The hyperparameters are named ``shape`` and ``scale``. The Weibull likelihood
of the package has the rate :math:`\lambda = s^{-k}` in place of the scale.
Shape 1 is the exponential distribution with rate :math:`1/s`, which is the
``"gamma"`` prior with ``alpha = 1`` and ``beta = 1 / scale``. The gamma prior
has closed forms of the derivatives and of the incomplete MGF.

The MGF has no elementary closed form for a general shape. The module supplies
the density, and the package computes the MGF, its derivatives and the
incomplete MGF by integrating it. A method that differentiates a formula for the
MGF (``"symbolic"``, ``"bell"``, ``"jax"``, ``"scipy"``, ``"mpmath"``) refuses
this prior.

The shape decides where the MGF is finite:

- For ``shape < 1``, at :math:`t \le 0`. The density is infinite at
  :math:`\theta = 0`.
- For ``shape = 1``, at :math:`t < 1/s`.
- For ``shape > 1``, at every :math:`t`. For a shape just above 1 and
  :math:`t > 1/s` the integrand cancels, and results that rounding hides are
  refused.

Every moment is finite, :math:`E[\theta^q] = s^q\,\Gamma(1 + q/k)`.

As a multiplicative random effect with mean one (a frailty), take
:math:`s = 1/\Gamma(1 + 1/k)`. The variance is then
:math:`\Gamma(1 + 2/k) / \Gamma(1 + 1/k)^2 - 1`.

Examples
--------
>>> from math import gamma
>>> from jumufraktiv import MGFPrior, mgfDerivative
>>> shape = 1.5
>>> prior = MGFPrior.from_registry(
...     "weibull", params={"shape": shape, "scale": 1 / gamma(1 + 1 / shape)}
... )
>>> print(f"{prior.mgf(-1.0):.6f}")
0.442602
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
from scipy.special import xlogy

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.symbols import theta

#: Above this the quadrature cannot resolve the density, and does not notice.
_LARGEST_SHAPE = 1e12


def weibull_logpdf(
    theta_val: ArrayLike, shape_val: float, scale_val: float
) -> float | np.ndarray:
    """Numeric log density of the Weibull prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s). The density is zero for ``theta_val < 0``. At
        ``theta_val = 0`` it is infinite for a shape below 1.
    shape_val : float
        Shape parameter.
    scale_val : float
        Scale parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log p(theta)`` matching the shape of ``theta_val``.
    """
    x = np.asarray(theta_val, dtype=float)
    outside = (x < 0.0) | (x == np.inf)  # nan stays nan
    safe = np.where(outside, 1.0, x)
    with np.errstate(over="ignore", under="ignore"):
        power = (safe / scale_val) ** shape_val
    log_scale = math.log(scale_val)
    # The logarithm of the quotient would be infinite where it underflows.
    log_ratio_term = xlogy(shape_val - 1.0, safe) - (shape_val - 1.0) * log_scale
    out = math.log(shape_val) - log_scale + log_ratio_term - power
    return np.where(outside, -np.inf, out)[()]


@register_prior("weibull")
def weibull_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the Weibull prior.

    Parameters
    ----------
    params : dict
        Must contain ``shape`` and ``scale``, both positive.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or not positive, or if
        ``shape`` is above 1e12.
    """
    shape_val, scale_val = read_hyperparameters("weibull", params, ("shape", "scale"))
    if shape_val > _LARGEST_SHAPE:
        raise ValueError(
            f"Prior 'weibull': shape = {shape_val} is too large. Above "
            f"{_LARGEST_SHAPE:g} the density is only a few float64 values wide."
        )

    if shape_val < 1.0:
        mgf_finite_below = 0.0
    elif shape_val == 1.0:
        mgf_finite_below = 1.0 / scale_val
    else:
        mgf_finite_below = float("inf")

    power = (theta / scale_val) ** shape_val
    return make_prior_spec(
        pdf_sym=shape_val * power / theta * sp.exp(-power),
        logpdf_func=lambda x: weibull_logpdf(x, shape_val, scale_val),
        max_finite_moment=float("inf"),
        mgf_finite_below=mgf_finite_below,
        support=(0.0, float("inf")),
    )
