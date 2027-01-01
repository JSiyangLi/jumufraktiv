r"""Improper power-law prior: density, unnormalised transform and its derivatives.

For ``power`` :math:`c > 0` the density on :math:`\theta > 0` is

.. math::

   p(\theta) = \theta^{c - 1}.

Its integral is infinite, so its constant factor is arbitrary and is 1 here. The
case :math:`c = 1` is the flat density, which is also the ``"heaviside"`` prior
at ``k = 0``. This prior is unrelated to the "power prior" that raises the likelihood
of earlier data to a power. In place of an MGF the prior has the unnormalised Laplace
transform

.. math::

   \int_0^\infty e^{t\theta}\, p(\theta)\, d\theta = \Gamma(c)\, (-t)^{-c},

which is finite for :math:`t < 0` only. Its derivative of any real order
:math:`a \ge 0` is :math:`\Gamma(a + c)\, (-t)^{-(a + c)}`.

The posterior is proper where :math:`b(y) > 0`, for every :math:`a(y) \ge 0`. It is
the gamma distribution with shape :math:`c + a(y)` and rate :math:`b(y)`. At
:math:`b(y) = 0` the posterior is improper, and the constructors raise an error.

The prior has no moments. The evidence is refused, because it would contain the
arbitrary constant of the density. That constant cancels in every posterior
quantity.

A ``power`` above 1e5 is refused, because of rounding. At 1e5 the posterior mean has a
relative error near 1e-10, and the third central moment one of 5e-9.

Examples
--------
>>> from jumufraktiv import MGFDerivative, MGFPrior
>>> prior = MGFPrior.from_registry("power", params={"power": 0.5})
>>> print(f"{prior.unnormalized_laplace_transform(-4.0):.6f}")   # sqrt(pi / 4)
0.886227
>>> post = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson")
>>> print(f"{post.post_raw_moment(1, log=False):.6f}")   # the mean of Gamma(6.5, 3)
2.166667
"""

import math
from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
import sympy as sp
from numpy.typing import ArrayLike
from scipy.special import gammaln, xlogy

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.special import log_power_kernel_derivative
from jumufraktiv.symbols import t, theta

#: The range of `power`. SciPy's log-gamma function is infinite at 5e-309. At the
#: upper end rounding of the logarithms gives posterior quantities a relative error
#: near 1e-10, which grows with the power.
_SMALLEST_POWER, _LARGEST_POWER = 1e-300, 1e5


def power_logpdf(theta_val: ArrayLike, power_val: float) -> float | np.ndarray:
    """Numeric log density of the power prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s). The density is zero for ``theta_val < 0``.
    power_val : float
        The exponent plus 1.

    Returns
    -------
    float or numpy.ndarray
        ``(power_val - 1) * log(theta_val)`` in the shape of ``theta_val``. At
        ``theta_val = 0`` it is infinite for ``power_val < 1``.
    """
    theta_arr = np.asarray(theta_val, dtype=float)
    log_density = xlogy(power_val - 1.0, np.maximum(theta_arr, 0.0))
    return np.where(theta_arr < 0.0, -np.inf, log_density)[()]


@register_prior("power")
def power_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the power prior.

    Parameters
    ----------
    params : dict
        Must contain ``power``, between 1e-300 and 1e5.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If ``power`` is missing or out of range, or if another hyperparameter is
        given.
    """
    (power_val,) = read_hyperparameters("power", params, ("power",))
    if not _SMALLEST_POWER <= power_val <= _LARGEST_POWER:
        raise ValueError(
            f"Prior 'power': power must lie between {_SMALLEST_POWER:g} and "
            f"{_LARGEST_POWER:g} for accurate results, got {power_val}."
        )

    def log_mgf_derivative(order: ArrayLike, t_val: ArrayLike) -> float | np.ndarray:
        return log_power_kernel_derivative(order, t_val, power_val, 0.0)

    def cgf_jax(t_val: Any) -> Any:
        return gammaln(power_val) - power_val * jnp.log(-t_val)

    return make_prior_spec(
        mgf_sym=sp.gamma(power_val) * (-t) ** -power_val,
        pdf_sym=theta ** (power_val - 1),
        logpdf_func=lambda theta_val: power_logpdf(theta_val, power_val),
        cgf=lambda t_val: log_mgf_derivative(0.0, t_val),
        cgf_jax=cgf_jax,
        mgf_jax=lambda t_val: jnp.exp(cgf_jax(t_val)),
        log_mgf_derivative=log_mgf_derivative,
        # Without exponential decay the integral over (0, inf) diverges.
        is_proper=False,
        mgf_finite_below=0.0,
        support=(0.0, math.inf),
    )
