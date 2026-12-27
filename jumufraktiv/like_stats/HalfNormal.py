r"""Half-Normal likelihood statistics for MGF marginalisation.

For a Half-Normal distribution with scale :math:`\sigma > 0` and precision
parameter :math:`\theta = 1/\sigma^2`, the density for :math:`y \ge 0` is

.. math::

   f(y; \sigma) = \sqrt{\frac{2}{\pi\sigma^2}}\,
                  \exp\!\left(-\frac{y^2}{2\sigma^2}\right)
                = c(y)\, \theta^{a(y)} e^{-b(y)\, \theta},

with :math:`a(y) = 1/2`, :math:`b(y) = y^2 / 2`, and
:math:`c(y) = \sqrt{2/\pi}`. For a sample of size :math:`n`:

- :math:`a = n / 2`
- :math:`b = \sum_i y_i^2 / 2`
- :math:`\log c = (n / 2)(\log 2 - \log\pi)`
"""

import math

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import _finite_statistics, _sample


def _inputs(data):
    """Read the observations and check them; the result has shape ``(n,)``."""
    data_vals = _sample(data)
    if np.any(data_vals < 0):
        raise ValueError("data values must be non-negative for Half-Normal likelihood.")
    return data_vals


@_finite_statistics("Half-Normal")
def readyHalfNormal(
    data: pd.DataFrame | pd.Series | list | np.ndarray, **kwargs
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Half-Normal likelihood.

    Parameterised in the precision ``theta = 1 / sigma**2``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed non-negative values, length ``n``.
    **kwargs
        Additional keyword arguments (ignored).

    Returns
    -------
    dict
        Keys ``'a'``, ``'b'``, and ``'log_c'`` (Python floats).

    Raises
    ------
    ValueError
        If inputs are incompatible, non-finite, or negative.
    """
    data_vals = _inputs(data)
    n = len(data_vals)

    # ---- Compute sufficient statistics ----
    a = n / 2.0
    b = np.sum(data_vals**2) / 2.0
    log_c = n / 2.0 * (math.log(2.0) - math.log(math.pi))

    return {"a": a, "b": float(b), "log_c": log_c}


@_finite_statistics("Half-Normal")
def eachHalfNormal(
    data: pd.DataFrame | pd.Series | list | np.ndarray, **kwargs
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Half-Normal likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed non-negative values, length ``n``.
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
        As :func:`readyHalfNormal`.
    """
    data_vals = _inputs(data)
    n = len(data_vals)

    a_vals = np.full(n, 0.5)
    b_vals = data_vals**2 / 2.0
    log_c_vals = np.full(n, 0.5 * (np.log(2.0) - np.log(np.pi)))

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cHalfNormal() -> sp.Expr:
    """
    Return a symbolic expression for the Half-Normal normalising constant:

        ∏_{i=1}^{n} √(2/π) = (√(2/π))^n

    where n is a symbolic integer.

    Returns
    -------
    sympy.Expr
        (√(2/π))^n
    """
    n = sp.Symbol("n", integer=True, positive=True)
    const = sp.sqrt(2 / sp.pi)
    return const**n
