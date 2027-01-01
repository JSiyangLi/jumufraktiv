r"""Improper truncated log-uniform prior: density, unnormalised transform, derivatives.

For a limit ``lower`` :math:`\ell > 0` the density is

.. math::

   p(\theta) = \frac{1}{\theta} \quad \text{for } \theta \ge \ell,

and zero below. It is flat in :math:`\log\theta`. Its integral is infinite, so its
constant factor is arbitrary and is 1 here. In place of an MGF the prior has the
unnormalised Laplace transform

.. math::

   \int_\ell^\infty e^{t\theta}\, p(\theta)\, d\theta = E_1(-t\ell),

which is finite for :math:`t < 0` only. :math:`E_1` is the exponential integral. The
derivative of any real order :math:`a \ge 0` is
:math:`(-t)^{-a}\, \Gamma(a, -t\ell)`, an upper incomplete gamma function.

The truncation is essential. The density :math:`1/\theta` on all of
:math:`\theta > 0` has an infinite integral next to 0, where :math:`e^{t\theta}` is
near 1, so its transform is infinite at every :math:`t`. As :math:`\ell \to 0` the
posterior approaches the gamma distribution with shape :math:`a(y)` and rate
:math:`b(y)` where :math:`a(y) > 0`, and concentrates at 0 where :math:`a(y) = 0`.

The posterior is proper where :math:`b(y) > 0`, for every :math:`a(y) \ge 0`. At
:math:`b(y) = 0` it is improper, and the constructors raise an error.

The prior has no moments. The evidence is refused, because it would contain the
arbitrary constant of the density. That constant cancels in every posterior
quantity.

Examples
--------
>>> from jumufraktiv import MGFDerivative, MGFPrior
>>> prior = MGFPrior.from_registry("truncated log uniform", params={"lower": 0.5})
>>> print(f"{prior.unnormalized_laplace_transform(-2.0):.6f}")   # E_1(1)
0.219384
>>> post = MGFDerivative(prior, data=[1, 0], likelihood="poisson")
>>> print(f"{post.post_raw_moment(1, log=False):.6f}")   # the mean of 0.5 + Exp(2)
1.000000
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.special import Expint, log_power_kernel_derivative
from jumufraktiv.symbols import t, theta


def truncated_log_uniform_logpdf(
    theta_val: ArrayLike, lower_val: float
) -> float | np.ndarray:
    """Numeric log density of the truncated log-uniform prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s). The density is zero for ``theta_val < lower_val``.
    lower_val : float
        Lower limit of the support.

    Returns
    -------
    float or numpy.ndarray
        ``-log(theta_val)`` on the support and ``-inf`` below it, in the shape of
        ``theta_val``.
    """
    outside = np.asarray(theta_val) < lower_val  # nan stays nan
    inside = np.where(outside, lower_val, theta_val)
    return np.where(outside, -np.inf, -np.log(inside))[()]


@register_prior("truncated log uniform")
def truncated_log_uniform_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the truncated log-uniform prior.

    Parameters
    ----------
    params : dict
        Must contain ``lower``, the positive lower limit of the support.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If ``lower`` is missing or not positive, or if another hyperparameter is
        given.
    """
    (lower_val,) = read_hyperparameters("truncated log uniform", params, ("lower",))

    def log_mgf_derivative(order: ArrayLike, t_val: ArrayLike) -> float | np.ndarray:
        return log_power_kernel_derivative(order, t_val, 0.0, lower_val)

    return make_prior_spec(
        mgf_sym=Expint(1, -lower_val * t),
        pdf_sym=sp.Piecewise((1 / theta, theta >= lower_val), (0, True)),
        logpdf_func=lambda theta_val: truncated_log_uniform_logpdf(
            theta_val, lower_val
        ),
        cgf=lambda t_val: log_mgf_derivative(0.0, t_val),
        log_mgf_derivative=log_mgf_derivative,
        # Without exponential decay the integral over (lower, inf) diverges.
        is_proper=False,
        mgf_finite_below=0.0,
        support=(lower_val, math.inf),
    )
