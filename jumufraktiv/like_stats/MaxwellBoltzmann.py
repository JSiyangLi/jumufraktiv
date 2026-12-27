r"""Maxwell-Boltzmann likelihood statistics for MGF marginalisation.

For a Maxwell-Boltzmann distribution with scale parameter :math:`s` (or rate
:math:`\theta = 1 / (2 s^2)`), the density for a speed :math:`y > 0` is

.. math::

   f(y; \theta) = \frac{4}{\sqrt{\pi}}\, y^2 \theta^{3/2} e^{-\theta y^2}
                = c(y)\, \theta^{a(y)} e^{-b(y)\, \theta},

with :math:`a(y) = 3/2`, :math:`b(y) = y^2`, and
:math:`c(y) = (4 / \sqrt{\pi})\, y^2`. For a sample of size :math:`n`:

- :math:`a = 3n / 2`
- :math:`b = \sum_i y_i^2`
- :math:`\log c = n \big(\log 4 - \tfrac{1}{2}\log\pi\big) + 2 \sum_i \log y_i`
"""

import math

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import _finite_statistics, _sample


def _inputs(data):
    """Read the observations and check them; the result has shape ``(n,)``."""
    data_vals = _sample(data)
    if np.any(data_vals <= 0):
        raise ValueError(
            "data values must be positive for Maxwell-Boltzmann likelihood."
        )
    return data_vals


@_finite_statistics("Maxwell-Boltzmann")
def readyMaxwellBoltzmann(
    data: pd.DataFrame | pd.Series | list | np.ndarray, **kwargs
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Maxwell-Boltzmann likelihood.

    Parameterised in the unknown rate ``theta = 1 / (2 * scale**2)``.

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
    a = 1.5 * n
    b = np.sum(data_vals**2)
    # log_c = n * (log(4) - 0.5 * log(π)) + 2 * Σ log(y_i)
    log_c = n * (math.log(4.0) - 0.5 * math.log(math.pi)) + 2.0 * np.sum(
        np.log(data_vals)
    )

    return {"a": a, "b": float(b), "log_c": float(log_c)}


@_finite_statistics("Maxwell-Boltzmann")
def eachMaxwellBoltzmann(
    data: pd.DataFrame | pd.Series | list | np.ndarray, **kwargs
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Maxwell-Boltzmann likelihood.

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
        As :func:`readyMaxwellBoltzmann`.
    """
    data_vals = _inputs(data)
    n = len(data_vals)

    a_vals = np.full(n, 1.5)
    b_vals = data_vals**2
    log_c_vals = np.full(n, np.log(4.0) - 0.5 * np.log(np.pi)) + 2.0 * np.log(data_vals)

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cMaxwellBoltzmann() -> sp.Expr:
    r"""Return a symbolic expression for the Maxwell-Boltzmann normalising constant.

    .. math::

       \prod_{i=1}^{n} \frac{4}{\sqrt{\pi}}\, y_i^2

    Returns
    -------
    sympy.Expr
        Symbolic product expression in ``n`` and ``y``.
    """
    n = sp.Symbol("n", integer=True, positive=True)
    i = sp.Idx("i")
    y = sp.IndexedBase("y")
    const = 4 / sp.sqrt(sp.pi)
    expr = sp.Product(const * y[i] ** 2, (i, 1, n))
    return expr
