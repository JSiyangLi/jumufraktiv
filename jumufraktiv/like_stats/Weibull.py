r"""Weibull likelihood statistics for MGF marginalisation.

For a Weibull distribution with known shape :math:`\rho_i > 0` (scalar or
vector) and unknown rate :math:`\lambda > 0`, the density for :math:`y > 0` is

.. math::

   f(y; \lambda, \rho) = \rho\, \lambda\, y^{\rho - 1} e^{-\lambda y^\rho}
                       = c(y)\, \lambda^{a(y)} e^{-b(y)\, \lambda},

with :math:`a(y) = 1`, :math:`b(y) = y^\rho`, and
:math:`c(y) = \rho y^{\rho - 1}`.

.. note::

   This uses the rate convention :math:`\lambda = \mathrm{scale}^{-\rho}`, so
   :math:`\lambda` appears to the first power rather than the :math:`\rho`-th.
   The alternative convention :math:`\lambda' = 1 / \mathrm{scale}` gives
   :math:`\rho \lambda'^\rho y^{\rho - 1} e^{-\lambda'^\rho y^\rho}`; mixing
   the prefactor of one with the exponential of the other yields a function
   integrating to :math:`\lambda'^{\rho - 1}` rather than 1 and would imply
   :math:`a(y) = \rho` instead of 1.

For a sample of size :math:`n`:

- :math:`a = n`
- :math:`b = \sum_i y_i^{\rho_i}`
- :math:`\log c = \sum_i \big[\log\rho_i + (\rho_i - 1)\log y_i\big]`

The user-facing keyword argument is ``rho``, corresponding to :math:`\rho`.
Scalar values are broadcast to length :math:`n`.
"""

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import _finite_statistics, _known_parameter, _sample


def _inputs(data, rho):
    """Read the inputs and check them; each result has shape ``(n,)``."""
    data_vals = _sample(data)
    rho_vals = _known_parameter(rho, len(data_vals), "rho")
    if np.any(rho_vals <= 0):
        raise ValueError("rho values must be positive.")
    if np.any(data_vals <= 0):
        raise ValueError("data values must be positive for Weibull likelihood.")
    return data_vals, rho_vals


@_finite_statistics("Weibull")
def readyWeibull(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    rho: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Weibull likelihood with known shape.

    Parameterised in the unknown rate ``lambda = scale**(-rho)``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    rho : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive shape parameter(s) ``rho`` (scalar or length ``n``).
    **kwargs
        Additional keyword arguments (ignored).

    Returns
    -------
    dict
        Keys ``'a'``, ``'b'``, and ``'log_c'`` (Python floats).

    Raises
    ------
    ValueError
        If inputs are incompatible, non-finite, or non-positive.
    """
    data_vals, rho_vals = _inputs(data, rho)
    n = len(data_vals)

    # ---- Compute sufficient statistics ----
    a = float(n)
    b = np.sum(data_vals**rho_vals)
    # log_c = Σ ( log(ρ_i) + (ρ_i-1) log(y_i) )
    log_c = np.sum(np.log(rho_vals) + (rho_vals - 1.0) * np.log(data_vals))

    return {"a": a, "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Weibull")
def eachWeibull(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    rho: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Weibull likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    rho : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive shape parameter(s) ``rho`` (scalar or length ``n``).
    **kwargs
        Additional keyword arguments (ignored).

    Returns
    -------
    dict
        Keys ``'a'``, ``'b'``, and ``'log_c'``, each a ``numpy.ndarray`` of
        shape ``(n,)``.

    Raises
    ------
    ValueError
        As :func:`readyWeibull`.
    """
    data_vals, rho_vals = _inputs(data, rho)
    n = len(data_vals)

    # ---- Per-element statistics ----
    a_vals = np.ones(n, dtype=float)
    b_vals = data_vals**rho_vals
    log_c_vals = np.log(rho_vals) + (rho_vals - 1.0) * np.log(data_vals)

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cWeibull() -> sp.Expr:
    r"""Return a symbolic expression for the Weibull normalising constant.

    .. math::

       \prod_{i=1}^{n} \rho_i y_i^{\rho_i - 1}

    Returns
    -------
    sympy.Expr
        Symbolic product expression in ``n``, ``rho``, and ``y``.
    """
    n = sp.Symbol("n", integer=True, positive=True)
    rho = sp.IndexedBase("rho")
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    expr = sp.Product(rho[i] * y[i] ** (rho[i] - 1), (i, 1, n))
    return expr
