r"""Gompertz likelihood statistics for MGF marginalisation.

For known rate :math:`\beta > 0` (scalar or vector) and unknown shape
:math:`\theta > 0`, the Gompertz density for :math:`y > 0` is

.. math::

   f(y; \theta, \beta) = \beta e^{\beta y}\, \theta
                         \exp\!\big(-\theta (e^{\beta y} - 1)\big)
                       = c(y)\, \theta^{a(y)} e^{-b(y)\, \theta},

with :math:`a(y) = 1`, :math:`b(y) = e^{\beta y} - 1`, and
:math:`c(y) = \beta e^{\beta y}`. For a sample of size :math:`n`:

- :math:`a = n`
- :math:`b = \sum_i (e^{\beta_i y_i} - 1)`
- :math:`\log c = \sum_i (\log\beta_i + \beta_i y_i)`

The user-facing argument is named ``scale``, representing the rate
:math:`\beta` in units of ``1/y``. Note that ``scipy.stats.gompertz`` takes the
reciprocal, ``scale=1/beta``.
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
    """Compute sufficient statistics for a Gompertz likelihood with known rate.

    Parameterised in the unknown shape ``theta``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    scale : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive rate(s) ``beta`` in units of ``1/y`` (scalar or length
        ``n``). Note that ``scipy.stats.gompertz`` uses ``scale=1/beta``.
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
    """Compute per-element sufficient statistics for a Gompertz likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    scale : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive rate(s) ``beta`` in units of ``1/y`` (scalar or length
        ``n``).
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
