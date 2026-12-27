r"""Dagum likelihood statistics for MGF marginalisation.

For known shape :math:`r > 0`, known scale :math:`s > 0`, and unknown shape
:math:`q > 0`, the Dagum density for :math:`y > 0` is

.. math::

   f(y; r, s, q) = \frac{r q}{y}\,
                   \frac{(y/s)^{rq}}{\big((y/s)^r + 1\big)^{q+1}}
                 = c(y)\, q^{a(y)} e^{-b(y)\, q},

with :math:`a(y) = 1`, :math:`b(y) = \log(1 + (y/s)^r) - r\log(y/s)`, and
:math:`c(y) = (r/y) / (1 + (y/s)^r)`. For a sample of size :math:`n`:

- :math:`a = n`
- :math:`b = \sum_i \big[\log(1 + (y_i/s_i)^{r_i}) - r_i\log(y_i/s_i)\big]`
- :math:`\log c = \sum_i \big[\log(r_i / y_i) - \log(1 + (y_i/s_i)^{r_i})\big]`

Scalar known parameters are broadcast to length :math:`n`.
"""

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import (
    _finite_statistics,
    _known_parameter,
    _log1p_power,
    _sample,
)


def _inputs(data, r, s):
    """Read the inputs and check them; each result has shape ``(n,)``."""
    data_vals = _sample(data)
    r_vals = _known_parameter(r, len(data_vals), "r")
    s_vals = _known_parameter(s, len(data_vals), "s")
    if np.any(r_vals <= 0):
        raise ValueError("r values must be positive.")
    if np.any(s_vals <= 0):
        raise ValueError("s values must be positive.")
    if np.any(data_vals <= 0):
        raise ValueError("data values must be positive for Dagum likelihood.")
    return data_vals, r_vals, s_vals


@_finite_statistics("Dagum")
def readyDagum(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    r: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    s: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Dagum likelihood with known ``r`` and ``s``.

    Parameterised in the unknown shape ``q``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    r : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive shape parameter(s) (scalar or length ``n``).
    s : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive scale parameter(s) (scalar or length ``n``).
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
    data_vals, r_vals, s_vals = _inputs(data, r, s)
    n = len(data_vals)

    # ---- Compute log-stable statistics ----
    # log(1 + (y/s)^r)  -- needed for log_c
    log_term = _log1p_power(data_vals, s_vals, r_vals)

    # log(1 + (s/y)^r)  -- needed for b (stable version)
    log_term_inv = _log1p_power(s_vals, data_vals, r_vals)

    a_stat = float(n)
    b_stat = np.sum(log_term_inv)
    log_c = np.sum(np.log(r_vals) - np.log(data_vals) - log_term)

    return {"a": a_stat, "b": float(b_stat), "log_c": float(log_c)}


@_finite_statistics("Dagum")
def eachDagum(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    r: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    s: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Dagum likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    r : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive shape parameter(s) (scalar or length ``n``).
    s : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive scale parameter(s) (scalar or length ``n``).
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
        As :func:`readyDagum`.
    """
    data_vals, r_vals, s_vals = _inputs(data, r, s)
    n = len(data_vals)

    # ---- Per-element computations ----
    log_term = _log1p_power(data_vals, s_vals, r_vals)  # log(1 + (y/s)^r)
    log_term_inv = _log1p_power(s_vals, data_vals, r_vals)  # log(1 + (s/y)^r)

    a_vals = np.ones(n, dtype=float)
    b_vals = log_term_inv
    log_c_vals = np.log(r_vals) - np.log(data_vals) - log_term

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cDagum() -> sp.Expr:
    """
    Return a symbolic expression for the Dagum normalising constant:

        ∏_{i=1}^{n} ( (r_i / y_i) / (1 + (y_i/s_i)^{r_i}) )

    where n, r_i, s_i, and y_i are symbolic.

    Returns
    -------
    sympy.Expr
        ∏ ( r_i / y_i / (1 + (y_i/s_i)^{r_i}) )
    """
    n = sp.Symbol("n", integer=True, positive=True)
    r = sp.IndexedBase("r")
    s = sp.IndexedBase("s")
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    expr = sp.Product((r[i] / y[i]) / (1 + (y[i] / s[i]) ** r[i]), (i, 1, n))
    return expr
