r"""Truncated normal prior density, MGF and CGF.

This is a prior for a positive parameter :math:`\theta`. It is the normal
distribution with location :math:`\mu` and scale :math:`\sigma > 0`,
conditioned on :math:`\theta > \ell` for a lower limit :math:`\ell \ge 0`:

.. math::

   p(\theta; \mu, \sigma, \ell)
       = \frac{1}{\sigma\sqrt{2\pi}\, S(\alpha)}
         \exp\!\left(-\frac{(\theta - \mu)^2}{2\sigma^2}\right),
   \qquad \alpha = \frac{\ell - \mu}{\sigma},

where :math:`S(x)` is the probability that a standard normal variable exceeds
:math:`x`. The hyperparameters are ``mu`` (any real number), ``sigma`` and
``lower``, which is 0 where it is left out. With ``mu = 0`` and ``lower = 0``
this is the half-normal distribution.

``mu`` and ``sigma`` are the mean and the standard deviation before the
truncation. The mean of :math:`\theta` is larger than ``mu``:

.. math::

   E[\theta] = \mu + \sigma\, \frac{e^{-\alpha^2/2}}{\sqrt{2\pi}\, S(\alpha)}.

Every moment is finite, and so is the MGF at every real :math:`t`:

.. math::

   M(t) = \exp\!\left(\mu t + \tfrac{1}{2}\sigma^2 t^2\right)
          \frac{S(\alpha - \sigma t)}{S(\alpha)}.

The module evaluates this formula on the log scale. It declares no closed form
for the derivatives of :math:`M` or for the incomplete MGF, and the package
integrates the density for them. Differentiating the formula gives sums that
cancel, so the methods that differentiate an MGF (``"symbolic"``, ``"bell"``,
``"jax"``, ``"scipy"``, ``"mpmath"``) refuse this prior.

For a multiplicative random effect with mean one (a frailty), choose
:math:`\mu`, :math:`\sigma` and :math:`\ell` for the shape of the density, and
divide all three by the mean. This changes only the unit of :math:`\theta`.

Examples
--------
>>> from jumufraktiv import MGFPrior, mgfDerivative
>>> shape = {"mu": 0.5, "sigma": 1.0, "lower": 0.0}
>>> unscaled = MGFPrior.from_registry("truncated normal", params=shape)
>>> mean = mgfDerivative(1, unscaled, t=0.0, log=False)
>>> print(f"{mean:.6f}")
1.009160
>>> prior = MGFPrior.from_registry(
...     "truncated normal", params={name: v / mean for name, v in shape.items()}
... )
>>> print(f"{mgfDerivative(1, prior, t=0.0, log=False):.6f}")
1.000000
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike
from scipy.special import erfc, erfcx

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.symbols import theta

#: Smallest width of the density relative to theta. Rounding of theta gives the
#: integrals a relative error near 1e-10 there. The error grows as the width falls,
#: and the quadrature does not see it.
_SMALLEST_WIDTH = 1e-6


def _log_tail(x: ArrayLike) -> np.ndarray:
    """``log S(x)``, plus ``x**2 / 2`` where ``x >= 0``, which would underflow."""
    z = np.asarray(x) / math.sqrt(2.0)
    return np.log(0.5 * np.where(z < 0.0, erfc(z), erfcx(np.maximum(z, 0.0))))


def truncated_normal_cgf(
    t_val: ArrayLike, mu_val: float, sigma_val: float, lower_val: float
) -> float | np.ndarray:
    """Numeric CGF ``log M(t)`` of the truncated normal prior (vectorised).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), any real number.
    mu_val, sigma_val : float
        Location and scale of the normal distribution before the truncation.
    lower_val : float
        Lower limit of the support.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t)`` matching the shape of ``t_val``, and ``nan`` where a term
        of it exceeds the largest float64.
    """
    alpha = (lower_val - mu_val) / sigma_val
    with np.errstate(all="ignore"):
        shift = sigma_val * np.asarray(t_val, dtype=float)
        x = alpha - shift
        # (mu - lower) t + sigma**2 t**2 / 2, and the squares that `_log_tail`
        # adds. Term by term they cancel.
        if alpha < 0.0:
            square = np.where(x < 0.0, shift * (0.5 * shift - alpha), -0.5 * alpha**2)
        else:
            square = 0.5 * np.minimum(x, 0.0) ** 2
        out = lower_val * np.asarray(t_val) + square + _log_tail(x) - _log_tail(alpha)
    return np.where(np.isfinite(out), out, np.nan)[()]


# ============================================================
# Density
# ============================================================
def _exponent(theta_val: Any, mu_val: float, sigma_val: float, lower_val: float) -> Any:
    """``(theta - mu)**2 / (2 sigma**2)``, less ``alpha**2 / 2`` where ``alpha >= 0``.

    Far below `lower` both squares are large, and only their difference matters.
    """
    alpha = (lower_val - mu_val) / sigma_val
    if alpha < 0.0:
        return 0.5 * ((theta_val - mu_val) / sigma_val) ** 2
    y = (theta_val - lower_val) / sigma_val
    return y * (alpha + 0.5 * y)


def _log_constant(mu_val: float, sigma_val: float, lower_val: float) -> float:
    """Log of the integral of ``exp(-_exponent(theta))`` over the support."""
    log_root = 0.5 * math.log(2.0 * math.pi)
    alpha = (lower_val - mu_val) / sigma_val
    return math.log(sigma_val) + log_root + float(_log_tail(alpha))


def truncated_normal_logpdf(
    theta_val: ArrayLike, mu_val: float, sigma_val: float, lower_val: float
) -> float | np.ndarray:
    """Numeric log density of the truncated normal prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s). The density is zero for ``theta_val < lower_val``.
    mu_val, sigma_val : float
        Location and scale of the normal distribution before the truncation.
    lower_val : float
        Lower limit of the support.

    Returns
    -------
    float or numpy.ndarray
        ``log p(theta)`` matching the shape of ``theta_val``.
    """
    outside = np.asarray(theta_val) < lower_val  # nan stays nan
    inside = np.where(outside, lower_val, theta_val)
    with np.errstate(over="ignore"):
        exponent = _exponent(inside, mu_val, sigma_val, lower_val)
    log_density = -exponent - _log_constant(mu_val, sigma_val, lower_val)
    return np.where(outside, -np.inf, log_density)[()]


# ============================================================
# Registry factory
# ============================================================
@register_prior("truncated normal")
def truncated_normal_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the truncated normal prior.

    Parameters
    ----------
    params : dict
        Must contain ``mu``, any real number, and ``sigma``, positive. They are
        the location and the scale of the normal distribution before the
        truncation. ``lower``, the lower limit of the support, is non-negative
        and 0 where it is left out.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or out of range, or if the
        density is too narrow for accurate integrals in float64.
    """
    mu_val, sigma_val, lower_val = read_hyperparameters(
        "truncated normal",
        {"lower": 0.0, **params},
        ("mu", "sigma", "lower"),
        positive=False,
    )
    if sigma_val <= 0.0:
        raise ValueError(
            f"Prior 'truncated normal': sigma must be greater than 0, got {sigma_val}."
        )
    if lower_val < 0.0:
        raise ValueError(
            f"Prior 'truncated normal': lower must be at least 0, got {lower_val}."
        )
    alpha = (lower_val - mu_val) / sigma_val
    # Far in the tail the density falls like exp(-alpha y).
    width = sigma_val / max(alpha, 1.0)
    if not width > _SMALLEST_WIDTH * max(mu_val, lower_val, 0.0):
        raise ValueError(
            f"Prior 'truncated normal': sigma = {sigma_val} is too small for "
            f"mu = {mu_val} and lower = {lower_val}. The density is too "
            "narrow for accurate integrals in float64."
        )

    # The values go in directly: the symbols of `param` are positive, and `mu`
    # need not be.
    log_density = -_exponent(theta, mu_val, sigma_val, lower_val) - _log_constant(
        mu_val, sigma_val, lower_val
    )

    return make_prior_spec(
        pdf_sym=sp.Piecewise((sp.exp(log_density), theta >= lower_val), (0, True)),
        logpdf_func=lambda theta_val: truncated_normal_logpdf(
            theta_val, mu_val, sigma_val, lower_val
        ),
        cgf=lambda t_val: truncated_normal_cgf(t_val, mu_val, sigma_val, lower_val),
        # The density decays like exp(-theta**2 / (2 sigma**2)), faster than any
        # exponential grows, so every moment and the MGF at every t are finite.
        max_finite_moment=float("inf"),
        mgf_finite_below=float("inf"),
        support=(lower_val, float("inf")),
    )
