"""
Gompertz.py

Functions for preparing Gompertz likelihood statistics for MGF marginalisation.

For a Gompertz distribution with known rate β (scalar or vector) and unknown
shape θ, the density for y > 0 is:

    f(y; θ, β) = β * exp(β*y) * θ * exp(-θ * (exp(β*y) - 1))

This can be written as:
    L(θ; y) = c(y) * θ^{a(y)} * exp(-b(y) θ)

with a(y) = 1, b(y) = exp(β*y) - 1, c(y) = β * exp(β*y).

For a sample of size n:
    a = n
    b = Σ (exp(β_i * y_i) - 1)
    log_c = Σ log(β_i) + Σ β_i * y_i

If β is a scalar, it is recycled. If β is a vector, it must have length n.

The user-facing argument is named `scale`, and it is the rate β, in units of
1/y. `scipy.stats.gompertz` takes the reciprocal, ``scale=1/β``.
"""

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import _finite_statistics, _known_parameter, _sample


def _inputs(data, scale):
    """Read the inputs and check them; each result has shape ``(n,)``."""
    data_vals = _sample(data)
    scale_vals = _known_parameter(scale, len(data_vals), "scale")
    if np.any(scale_vals <= 0):
        raise ValueError("scale values must be positive.")
    if np.any(data_vals <= 0):
        raise ValueError("data values must be positive for Gompertz likelihood.")
    return data_vals, scale_vals


@_finite_statistics("Gompertz")
def readyGompertz(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    scale: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """
    Compute sufficient statistics for a Gompertz likelihood with known rate.

    The likelihood (in terms of shape θ) is:
        L(θ; y) = β * exp(β*y) * θ * exp(-θ * (exp(β*y) - 1))

    For a sample of size n:
        a = n
        b = Σ (exp(β_i * y_i) - 1)
        log_c = Σ log(β_i) + Σ β_i * y_i

    Parameters
    ----------
    data : pandas DataFrame (1-column), pandas Series, or array-like
        Observed values (must be positive).
    scale : numeric scalar or 1-column pandas DataFrame/Series/array-like
        Known rate(s) β, in units of 1/y. If scalar, it is recycled to match
        length of data. If vector, must have same length as data.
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
    data_vals, scale_vals = _inputs(data, scale)
    n = len(data_vals)

    # ---- Compute sufficient statistics ----
    a = float(n)
    b = np.sum(np.expm1(scale_vals * data_vals))
    # log_c = Σ log(β_i) + Σ β_i * y_i
    log_c = np.sum(np.log(scale_vals)) + np.sum(scale_vals * data_vals)

    return {"a": a, "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Gompertz")
def eachGompertz(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    scale: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """
    Compute per-element sufficient statistics for a Gompertz likelihood.

    For each observation y_i and known rate β_i:
        a_i = 1
        b_i = exp(β_i * y_i) - 1
        log_c_i = log(β_i) + β_i * y_i

    Parameters
    ----------
    data : pandas DataFrame (1-column), pandas Series, or array-like
        Observed values (must be positive).
    scale : numeric scalar or 1-column pandas DataFrame/Series/array-like
        Known rate(s) β, in units of 1/y. If scalar, recycled; if vector, same
        length as data.
    **kwargs : additional arguments (ignored).

    Returns
    -------
    dict
        Keys: 'a', 'b', 'log_c', each as a numpy array of length n.

    Raises
    ------
    ValueError
        As :func:`readyGompertz`.
    """
    data_vals, scale_vals = _inputs(data, scale)
    n = len(data_vals)

    # ---- Per-element statistics ----
    a_vals = np.ones(n, dtype=float)
    b_vals = np.expm1(scale_vals * data_vals)
    log_c_vals = np.log(scale_vals) + scale_vals * data_vals

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cGompertz() -> sp.Expr:
    """
    Return a symbolic expression for the Gompertz normalising constant:

        ∏_{i=1}^{n} β_i * exp(β_i * y_i)

    where n, β_i, and y_i are symbolic.

    Returns
    -------
    sympy.Expr
        ∏ (β_i * exp(β_i * y_i))
    """
    n = sp.Symbol("n", integer=True, positive=True)
    beta = sp.IndexedBase("beta")
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    expr = sp.Product(beta[i] * sp.exp(beta[i] * y[i]), (i, 1, n))
    return expr
