r"""Inverse-Gamma likelihood statistics for MGF marginalisation.

For known shape :math:`\alpha > 0` (scalar or vector) and unknown scale
:math:`\beta > 0`, the Inverse-Gamma density for :math:`y > 0` is

.. math::

   f(y; \alpha, \beta) = \frac{\beta^\alpha}{\Gamma(\alpha)}\,
                         y^{-\alpha - 1} e^{-\beta / y}
                       = c(y)\, \beta^{a(y)} e^{-b(y)\, \beta},

with :math:`a(y) = \alpha`, :math:`b(y) = 1/y`, and
:math:`c(y) = y^{-\alpha - 1} / \Gamma(\alpha)`. For a sample of size
:math:`n`:

- :math:`a = \sum_i \alpha_i`
- :math:`b = \sum_i 1/y_i`
- :math:`\log c = \sum_i \big[-(\alpha_i + 1)\log y_i - \log\Gamma(\alpha_i)\big]`

Scalar values of ``shape`` are broadcast to length :math:`n`.
"""

import numpy as np
import pandas as pd
import sympy as sp
from scipy.special import gammaln

from jumufraktiv.like_stats._common import _finite_statistics, _known_parameter, _sample


def _inputs(data, shape):
    """Read the inputs and check them; each result has shape ``(n,)``."""
    data_vals = _sample(data)
    shape_vals = _known_parameter(shape, len(data_vals), "shape")
    if np.any(shape_vals <= 0):
        raise ValueError("shape values must be positive.")
    if np.any(data_vals <= 0):
        raise ValueError("data values must be positive for Inverse-Gamma likelihood.")
    return data_vals, shape_vals


@_finite_statistics("Inverse-Gamma")
def readyInverseGamma(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    shape: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for an Inverse-Gamma likelihood with known shape.

    Parameterised in the unknown rate ``beta`` (entering as ``exp(-beta/y)``).

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    shape : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive shape parameter(s) ``alpha`` (scalar or length ``n``).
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
    data_vals, shape_vals = _inputs(data, shape)

    # ---- Vectorized sums ----
    a = np.sum(shape_vals)
    b = np.sum(1.0 / data_vals)
    log_c = np.sum(-(shape_vals + 1.0) * np.log(data_vals) - gammaln(shape_vals))

    return {"a": float(a), "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Inverse-Gamma")
def eachInverseGamma(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    shape: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for an Inverse-Gamma likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    shape : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive shape parameter(s) ``alpha`` (scalar or length ``n``).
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
        As :func:`readyInverseGamma`.
    """
    data_vals, shape_vals = _inputs(data, shape)

    # ---- Per-element statistics ----
    a_vals = shape_vals
    b_vals = 1.0 / data_vals
    log_c_vals = -(shape_vals + 1.0) * np.log(data_vals) - gammaln(shape_vals)

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cInverseGamma() -> sp.Expr:
    """
    Return a symbolic expression for the Inverse-Gamma normalising constant:

        ∏_{i=1}^{n} ( y_i^{-α_i-1} / Γ(α_i) )

    where n and α_i are symbolic.

    Returns
    -------
    sympy.Expr
        ∏ ( y_i^{-α_i-1} / Γ(α_i) )
    """
    n = sp.Symbol("n", integer=True, positive=True)
    alpha = sp.IndexedBase("alpha")
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    expr = sp.Product(y[i] ** (-alpha[i] - 1) / sp.gamma(alpha[i]), (i, 1, n))
    return expr
