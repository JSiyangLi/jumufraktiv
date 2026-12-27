r"""Laplace likelihood statistics for MGF marginalisation.

For known mean :math:`\mu` and unknown rate :math:`\lambda = 1/\theta > 0`
(the reciprocal of the scale :math:`\theta`), the Laplace density is

.. math::

   L(\lambda; y) = \frac{\lambda}{2}\, e^{-\lambda |y - \mu|}
                 = c(y)\, \lambda^{a(y)} e^{-b(y)\, \lambda},

with :math:`a(y) = 1`, :math:`b(y) = |y - \mu|`, and :math:`c(y) = 1/2`. For a
sample of size :math:`n`:

- :math:`a = n`
- :math:`b = \sum_i |y_i - \mu_i|`
- :math:`\log c = n \log(1/2)`
"""

import math

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import _finite_statistics, _known_parameter, _sample


@_finite_statistics("Laplace")
def readyLaplace(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    mean: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Laplace likelihood with known mean.

    Parameterised in the rate ``lambda = 1 / scale``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed values, length ``n``.
    mean : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known mean ``mu`` (scalar or length ``n``).
    **kwargs
        Additional keyword arguments (ignored).

    Returns
    -------
    dict
        Keys ``'a'``, ``'b'``, and ``'log_c'`` (Python floats).

    Raises
    ------
    ValueError
        If inputs are incompatible or non-finite.
    """
    data_vals = _sample(data)
    n = len(data_vals)

    mean_vals = _known_parameter(mean, n, "mean")

    # ---- Compute sufficient statistics ----
    a = float(n)  # n
    b = np.sum(np.abs(data_vals - mean_vals))  # Σ |y_i - μ|
    log_c = n * math.log(0.5)  # n * log(1/2)

    return {"a": a, "b": float(b), "log_c": log_c}


@_finite_statistics("Laplace")
def eachLaplace(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    mean: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Laplace likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed values, length ``n``.
    mean : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known mean ``mu`` (scalar or length ``n``).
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
        As :func:`readyLaplace`.
    """
    data_vals = _sample(data)
    n = len(data_vals)

    mean_vals = _known_parameter(mean, n, "mean")

    # ---- Per-element statistics ----
    a_vals = np.ones(n, dtype=float)
    b_vals = np.abs(data_vals - mean_vals)
    log_c_vals = np.full(n, -np.log(2.0))  # log(1/2)

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cLaplace() -> sp.Expr:
    """
    Return a symbolic expression for the Laplace normalising constant:

        ∏_{i=1}^{n} (1/2) = (1/2)^n

    where n is a symbolic integer.

    Returns
    -------
    sympy.Expr
        (1/2)^n
    """
    n = sp.Symbol("n", integer=True, positive=True)
    return (sp.Rational(1, 2)) ** n
