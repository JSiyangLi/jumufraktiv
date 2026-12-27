r"""Lévy likelihood statistics for MGF marginalisation.

For a Lévy distribution with known location :math:`\mu_i` (scalar or vector)
and unknown scale :math:`\theta > 0`, the density for :math:`y > \mu` is

.. math::

   f(y; \mu, \theta) = \sqrt{\frac{\theta}{2\pi}}\, (y - \mu)^{-3/2}
                       \exp\!\left(-\frac{\theta}{2(y - \mu)}\right)
                     = c(y)\, \theta^{a(y)} e^{-b(y)\, \theta},

with :math:`a(y) = 1/2`, :math:`b(y) = 1 / [2(y - \mu)]`, and
:math:`c(y) = (2\pi)^{-1/2} (y - \mu)^{-3/2}`. For a sample of size :math:`n`:

- :math:`a = n / 2`
- :math:`b = \sum_i \frac{1}{2(y_i - \mu_i)}`
- :math:`\log c = -\frac{n}{2}\log(2\pi) - \frac{3}{2}\sum_i \log(y_i - \mu_i)`

The user-facing keyword argument is ``location``, corresponding to :math:`\mu`.
Scalar values are broadcast to length :math:`n`.
"""

import math

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import _finite_statistics, _known_parameter, _sample


def _inputs(data, location):
    """Read the inputs, check the support and return ``y - mu``, of shape ``(n,)``."""
    data_vals = _sample(data)
    loc_vals = _known_parameter(location, len(data_vals), "location")
    diff = data_vals - loc_vals
    if np.any(diff <= 0):
        raise ValueError(
            "data values must be strictly greater than location for Lévy likelihood."
        )
    return diff


@_finite_statistics("Lévy")
def readyLevy(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    location: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Lévy likelihood with known location.

    Parameterised in the unknown scale ``theta``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed values, length ``n``, each strictly greater than ``location``.
    location : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known location parameter(s) ``mu`` (scalar or length ``n``).
    **kwargs
        Additional keyword arguments (ignored).

    Returns
    -------
    dict
        Keys ``'a'``, ``'b'``, and ``'log_c'`` (Python floats).

    Raises
    ------
    ValueError
        If inputs are incompatible, non-finite, or violate ``data > location``.
    """
    diff = _inputs(data, location)
    n = len(diff)

    # ---- Compute sufficient statistics ----
    a = n / 2.0
    b = np.sum(1.0 / (2.0 * diff))
    # log_c = -(n/2) * log(2π) - (3/2) * Σ log(diff)
    log_c = -n / 2.0 * math.log(2.0 * math.pi) - 1.5 * np.sum(np.log(diff))

    return {"a": a, "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Lévy")
def eachLevy(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    location: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Lévy likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed values, length ``n``, each strictly greater than ``location``.
    location : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known location parameter(s) ``mu`` (scalar or length ``n``).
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
        As :func:`readyLevy`.
    """
    diff = _inputs(data, location)
    n = len(diff)

    # ---- Per-element statistics ----
    a_vals = np.full(n, 0.5)
    b_vals = 1.0 / (2.0 * diff)
    log_c_vals = -0.5 * np.log(2.0 * np.pi) - 1.5 * np.log(diff)

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cLevy() -> sp.Expr:
    r"""Return a symbolic expression for the Lévy normalising constant.

    .. math::

       \prod_{i=1}^{n} (2\pi)^{-1/2} (y_i - \mu_i)^{-3/2}
       = (2\pi)^{-n/2} \prod_{i=1}^{n} (y_i - \mu_i)^{-3/2}

    Returns
    -------
    sympy.Expr
        Symbolic product expression in ``n``, ``y``, and ``mu``.
    """
    n = sp.Symbol("n", integer=True, positive=True)
    mu = sp.IndexedBase("mu")
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    const = (2 * sp.pi) ** (-n / 2)
    prod = sp.Product((y[i] - mu[i]) ** (-sp.Rational(3, 2)), (i, 1, n))
    return const * prod
