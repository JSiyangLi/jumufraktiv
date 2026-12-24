"""
Dagum.py

Functions for preparing Dagum likelihood statistics for MGF marginalisation.

For a Dagum distribution with known shape r (scalar or vector) and known
scale s (scalar or vector), and unknown shape q, the density for y > 0 is:

    f(y; r, s, q) = (r * q / y) * (y/s)^(r*q) / ( (y/s)^r + 1 )^(q+1)

This can be written as:
    L(q; y) = C(y) * q^{a(y)} * exp(-b(y) q)

with a(y) = 1,
    b(y) = log(1 + (y/s)^r) - r * log(y/s),
    C(y) = (r / y) / (1 + (y/s)^r).

For a sample of size n:
    a_stat = n
    b_stat = Σ [ log(1 + (y_i/s_i)^{r_i}) - r_i * log(y_i/s_i) ]
    log_C = Σ log(r_i / y_i) - Σ log(1 + (y_i/s_i)^{r_i})

If the known parameters are scalars, they are recycled. If they are vectors,
they must have the same length as data.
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
    """
    Compute sufficient statistics for a Dagum likelihood with known r and s.

    The likelihood (in terms of unknown shape q) is:
        L(q; y) = C(y) * q * exp(-q * b(y))

    where:
        b(y) = log(1 + (y/s)^r) - r * log(y/s)
        C(y) = (r / y) / (1 + (y/s)^r)

    Here `r` is the known shape parameter, and `s` is the known scale parameter.

    For a sample of size n:
        a_stat = n
        b_stat = Σ [ log(1 + (y_i/s_i)^{r_i}) - r_i * log(y_i/s_i) ]
        log_C = Σ log(r_i / y_i) - Σ log(1 + (y_i/s_i)^{r_i})

    Parameters
    ----------
    data : pandas DataFrame (1-column), pandas Series, or array-like
        Observed values (must be positive).
    r : numeric scalar or 1-column pandas DataFrame/Series/array-like
        Known shape parameter(s). If scalar, recycled; if vector, same length as data.
    s : numeric scalar or 1-column pandas DataFrame/Series/array-like
        Known scale parameter(s). If scalar, recycled; if vector, same length as data.
    **kwargs : additional arguments (ignored).

    Returns
    -------
    dict
        Keys: 'a', 'b', 'log_c'.

    Raises
    ------
    ValueError
        If inputs are incompatible or contain invalid values.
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
    """
    Compute per-element sufficient statistics for a Dagum likelihood.

    For each observation y_i, known shape r_i, known scale s_i:
        a_i = 1
        b_i = log(1 + (y_i/s_i)^{r_i}) - r_i * log(y_i/s_i)
        log_c_i = log(r_i / y_i) - log(1 + (y_i/s_i)^{r_i})

    Parameters
    ----------
    data : pandas DataFrame (1-column), pandas Series, or array-like
        Observed values (must be positive).
    r : numeric scalar or 1-column pandas DataFrame/Series/array-like
        Known shape parameter(s). If scalar, recycled; if vector, same length as data.
    s : numeric scalar or 1-column pandas DataFrame/Series/array-like
        Known scale parameter(s). If scalar, recycled; if vector, same length as data.
    **kwargs : additional arguments (ignored).

    Returns
    -------
    dict
        Keys: 'a', 'b', 'log_c', each as a numpy array of length n.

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
