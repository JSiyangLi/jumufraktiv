r"""Burr Type XII likelihood statistics for MGF marginalisation.

For known shape :math:`c > 0` (scalar or vector) and unknown shape
:math:`k > 0`, the Burr Type XII density for :math:`y > 0` is

.. math::

   f(y; c, k) = \frac{c\, k\, y^{c-1}}{(1 + y^c)^{k+1}}
              = c(y)\, k^{a(y)} e^{-b(y)\, k},

with :math:`a(y) = 1`, :math:`b(y) = \log(1 + y^c)`, and
:math:`c(y) = c\, y^{c-1} / (1 + y^c)`. For a sample of size :math:`n`:

- :math:`a = n`
- :math:`b = \sum_i \log(1 + y_i^{c_i})`
- :math:`\log c = \sum_i \big[\log c_i + (c_i - 1)\log y_i - \log(1 + y_i^{c_i})\big]`

The user-facing keyword argument is ``known_shape``, corresponding to
:math:`c`. Scalar values are broadcast to length :math:`n`.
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


def _inputs(data, known_shape):
    """Read the inputs and check them; each result has shape ``(n,)``."""
    data_vals = _sample(data)
    c_vals = _known_parameter(known_shape, len(data_vals), "known_shape")
    if np.any(c_vals <= 0):
        raise ValueError("known_shape values must be positive.")
    if np.any(data_vals <= 0):
        raise ValueError("data values must be positive for Burr Type XII likelihood.")
    return data_vals, c_vals


@_finite_statistics("Burr Type XII")
def readyBurrXII(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    known_shape: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Burr Type XII likelihood with known shape.

    Parameterised in the unknown shape ``k``; ``known_shape`` is the known
    shape ``c``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    known_shape : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive shape parameter(s) ``c`` (scalar or length ``n``).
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
    data_vals, c_vals = _inputs(data, known_shape)
    n = len(data_vals)

    # ---- Compute sufficient statistics ----
    a = float(n)
    # b = Σ log(1 + y_i^c)
    log_term = _log1p_power(data_vals, 1.0, c_vals)
    b = np.sum(log_term)
    # log_C = Σ log(c_i) - Σ log(y_i) - Σ log(1 + y_i^{-c_i}), where the terms in
    # c_i log(y_i), which nearly cancel for y_i > 1, do not appear.
    log_c = np.sum(
        np.log(c_vals)
        - np.log(data_vals)
        - np.logaddexp(0.0, -c_vals * np.log(data_vals))
    )

    return {"a": a, "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Burr Type XII")
def eachBurrXII(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    known_shape: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Burr Type XII likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
    known_shape : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known positive shape parameter(s) ``c`` (scalar or length ``n``).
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
        As :func:`readyBurrXII`.
    """
    data_vals, c_vals = _inputs(data, known_shape)
    n = len(data_vals)

    # ---- Compute per-element statistics ----
    log_term = _log1p_power(data_vals, 1.0, c_vals)
    a_vals = np.ones(n, dtype=float)
    b_vals = log_term
    # The form with y^{-c}: the terms in c log(y) nearly cancel for y > 1.
    log_c_vals = (
        np.log(c_vals)
        - np.log(data_vals)
        - np.logaddexp(0.0, -c_vals * np.log(data_vals))
    )

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cBurrXII() -> sp.Expr:
    """
    Return a symbolic expression for the Burr XII normalising constant:

        ∏_{i=1}^{n} ( known_shape_i * y_i^{known_shape_i-1}
                      / (1 + y_i^{known_shape_i}) )

    where n, known_shape_i, and y_i are symbolic.

    Returns
    -------
    sympy.Expr
        ∏ ( known_shape_i * y_i^{known_shape_i-1} / (1 + y_i^{known_shape_i}) )
    """
    n = sp.Symbol("n", integer=True, positive=True)
    known_shape = sp.IndexedBase("known_shape")
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    expr = sp.Product(
        known_shape[i] * y[i] ** (known_shape[i] - 1) / (1 + y[i] ** known_shape[i]),
        (i, 1, n),
    )
    return expr
