r"""Poisson likelihood statistics for MGF marginalisation.

For a Poisson likelihood with unknown rate :math:`\theta > 0` and known
exposure :math:`s_i > 0` (scalar or vector), the probability mass function for
:math:`y_i \ge 0` is

.. math::

   P(Y_i = y_i \mid \theta, s_i) = \frac{(s_i \theta)^{y_i} e^{-s_i \theta}}{y_i!}
                                  = c(y_i, s_i)\, \theta^{a(y_i)} e^{-b(s_i)\, \theta},

with :math:`a(y_i) = y_i`, :math:`b(s_i) = s_i`, and
:math:`c(y_i, s_i) = s_i^{y_i} / y_i!`. For a sample of size :math:`n`:

- :math:`a = \sum_i y_i`
- :math:`b = \sum_i s_i`
- :math:`\log c = \sum_i \big[y_i \log s_i - \log(y_i!)\big]`

The user-facing keyword argument is ``scale``, corresponding to the exposure
:math:`s_i`. Scalar values are broadcast to length :math:`n`.

Examples
--------
>>> data = [1, 2, 3]
>>> stats = readyPoisson(data, scale=1.0)
>>> stats['a']  # sum of y_i
6.0
>>> stats['b']  # sum of s_i
3.0
"""

import numpy as np
import pandas as pd
import sympy as sp
from scipy.special import gammaln

from jumufraktiv.like_stats._common import _finite_statistics, _known_parameter, _sample


def _inputs(data, scale):
    """Read the inputs and check them; each result has shape ``(n,)``."""
    data_vals = _sample(data)
    scale_vals = _known_parameter(scale, len(data_vals), "scale")
    if np.any(scale_vals <= 0):
        raise ValueError("scale values must be positive.")
    if np.any(data_vals < 0):
        raise ValueError("data values must be non-negative for Poisson likelihood.")
    return data_vals, scale_vals


@_finite_statistics("Poisson")
def readyPoisson(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    scale: float | int | pd.DataFrame | pd.Series | list | np.ndarray = 1.0,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Poisson likelihood.

    Parameterised in the unknown rate ``theta``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed non-negative counts, length ``n``.
    scale : float, array-like, pandas.Series, or 1-column pandas.DataFrame, default 1.0
        Known positive exposure(s) ``s`` (scalar or length ``n``).
    **kwargs
        Additional keyword arguments (ignored).

    Returns
    -------
    dict
        Keys ``'a'``, ``'b'``, and ``'log_c'`` (Python floats).

    Raises
    ------
    ValueError
        If inputs are incompatible, non-finite, have negative counts, or have
        non-positive exposures.
    """
    data_vals, scale_vals = _inputs(data, scale)

    # ---- Vectorized sums ----
    a = np.sum(data_vals)
    b = np.sum(scale_vals)
    log_c = np.sum(data_vals * np.log(scale_vals) - gammaln(data_vals + 1.0))

    return {"a": float(a), "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Poisson")
def eachPoisson(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    scale: float | int | pd.DataFrame | pd.Series | list | np.ndarray = 1.0,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Poisson likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed non-negative counts, length ``n``.
    scale : float, array-like, pandas.Series, or 1-column pandas.DataFrame, default 1.0
        Known positive exposure(s) ``s`` (scalar or length ``n``).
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
        As :func:`readyPoisson`.
    """
    data_vals, scale_vals = _inputs(data, scale)

    # ---- Per-element statistics ----
    a_vals = data_vals
    b_vals = scale_vals
    # log(y!) = log Γ(y+1)
    log_c_vals = data_vals * np.log(scale_vals) - gammaln(data_vals + 1.0)

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cPoisson() -> sp.Expr:
    r"""Return a symbolic expression for the Poisson normalising constant.

    .. math::

       \prod_{i=1}^{n} \frac{s_i^{y_i}}{y_i!}

    Returns
    -------
    sympy.Expr
        Symbolic product expression in ``n``, ``y``, and ``s``.
    """
    # Define symbolic variables
    n = sp.Symbol("n", integer=True, positive=True)
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    s = sp.IndexedBase("s")

    # Expression: ∏_{i=1}^{n} s_i^{y_i} / y_i!
    expr = sp.Product(s[i] ** y[i] / sp.factorial(y[i]), (i, 1, n))
    return expr
