r"""Pareto likelihood statistics for MGF marginalisation.

For a Pareto distribution with known scale :math:`\sigma_i > 0` (scalar or
vector) and unknown shape :math:`\theta > 0`, the density for
:math:`y \ge \sigma` is

.. math::

   f(y; \theta, \sigma) = \frac{\theta \sigma^\theta}{y^{\theta + 1}}
                        = c(y)\, \theta^{a(y)} e^{-b(y)\, \theta},

with :math:`a(y) = 1`, :math:`b(y) = \log(y / \sigma)`, and
:math:`c(y) = 1 / y`. For a sample of size :math:`n`:

- :math:`a = n`
- :math:`b = \sum_i \log(y_i / \sigma_i)`
- :math:`\log c = -\sum_i \log y_i`

The user-facing keyword argument is ``scale``, corresponding to :math:`\sigma`.
Scalar values are broadcast to length :math:`n`.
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
    if np.any(data_vals < scale_vals):
        raise ValueError("data values must be >= scale for Pareto likelihood.")
    return data_vals, scale_vals


def _log_quotient(data_vals, scale_vals):
    """Return ``log(y / σ)`` for ``y >= σ > 0``, elementwise.

    ``log1p`` of the relative excess keeps its digits near ``y = σ``. The excess
    can overflow where the logarithm does not.
    """
    excess = (data_vals - scale_vals) / scale_vals
    return np.where(
        np.isfinite(excess),
        np.log1p(excess),
        np.log(data_vals) - np.log(scale_vals),
    )


@_finite_statistics("Pareto")
def readyPareto(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    scale: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Pareto likelihood with known scale.

    Parameterised in the unknown shape ``theta``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed values, length ``n``, each satisfying ``data >= scale``.
    scale : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive scale parameter(s) ``sigma`` (scalar or length ``n``).
    **kwargs
        Additional keyword arguments (ignored).

    Returns
    -------
    dict
        Keys ``'a'``, ``'b'``, and ``'log_c'`` (Python floats).

    Raises
    ------
    ValueError
        If inputs are incompatible, non-finite, non-positive, or violate
        ``data >= scale``.
    """
    data_vals, scale_vals = _inputs(data, scale)
    n = len(data_vals)

    # ---- Compute sufficient statistics ----
    a = float(n)
    b = np.sum(_log_quotient(data_vals, scale_vals))
    # log_c = -Σ log(y_i)
    log_c = -np.sum(np.log(data_vals))

    return {"a": a, "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Pareto")
def eachPareto(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    scale: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Pareto likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed values, length ``n``, each satisfying ``data >= scale``.
    scale : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive scale parameter(s) ``sigma`` (scalar or length ``n``).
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
        As :func:`readyPareto`.
    """
    data_vals, scale_vals = _inputs(data, scale)
    n = len(data_vals)

    # ---- Per-element statistics ----
    a_vals = np.ones(n, dtype=float)
    log_data = np.log(data_vals)
    b_vals = _log_quotient(data_vals, scale_vals)
    log_c_vals = -log_data

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cPareto() -> sp.Expr:
    r"""Return a symbolic expression for the Pareto normalising constant.

    .. math::

       \prod_{i=1}^{n} \frac{1}{y_i}

    Returns
    -------
    sympy.Expr
        Symbolic product expression in ``n`` and ``y``.
    """
    n = sp.Symbol("n", integer=True, positive=True)
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    expr = sp.Product(1 / y[i], (i, 1, n))
    return expr
