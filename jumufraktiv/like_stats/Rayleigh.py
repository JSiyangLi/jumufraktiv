r"""Rayleigh likelihood statistics for MGF marginalisation.

For a Rayleigh distribution with scale :math:`\sigma > 0`, setting the unknown
rate to :math:`\theta = 1 / \sigma^2 > 0` gives the density for :math:`y > 0`:

.. math::

   f(y; \theta) = y\, \theta\, e^{-\theta y^2 / 2}
                = c(y)\, \theta^{a(y)} e^{-b(y)\, \theta},

with :math:`a(y) = 1`, :math:`b(y) = y^2 / 2`, and :math:`c(y) = y`. For a
sample of size :math:`n`:

- :math:`a = n`
- :math:`b = \frac{1}{2} \sum_i y_i^2`
- :math:`\log c = \sum_i \log y_i`
"""

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import _finite_statistics, _sample


def _inputs(data):
    """Read the observations and check them; the result has shape ``(n,)``."""
    data_vals = _sample(data)
    if np.any(data_vals <= 0):
        raise ValueError("data values must be positive for Rayleigh likelihood.")
    return data_vals


@_finite_statistics("Rayleigh")
def readyRayleigh(
    data: pd.DataFrame | pd.Series | list | np.ndarray, **kwargs
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Rayleigh likelihood.

    Parameterised in the unknown rate ``theta = 1 / sigma**2``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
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
    data_vals = _inputs(data)
    n = len(data_vals)

    # ---- Compute sufficient statistics ----
    a = float(n)
    b = np.sum(data_vals**2) / 2.0
    log_c = np.sum(np.log(data_vals))

    return {"a": a, "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Rayleigh")
def eachRayleigh(
    data: pd.DataFrame | pd.Series | list | np.ndarray, **kwargs
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Rayleigh likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed positive values, length ``n``.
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
        As :func:`readyRayleigh`.
    """
    data_vals = _inputs(data)
    n = len(data_vals)

    a_vals = np.ones(n, dtype=float)
    b_vals = data_vals**2 / 2.0
    log_c_vals = np.log(data_vals)

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cRayleigh() -> sp.Expr:
    r"""Return a symbolic expression for the Rayleigh normalising constant.

    .. math::

       \prod_{i=1}^{n} y_i

    Returns
    -------
    sympy.Expr
        Symbolic product expression in ``n`` and ``y``.
    """
    n = sp.Symbol("n", integer=True, positive=True)
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    expr = sp.Product(y[i], (i, 1, n))
    return expr
