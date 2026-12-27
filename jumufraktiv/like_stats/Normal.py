r"""Normal likelihood statistics for MGF marginalisation.

For a Normal distribution with known mean :math:`\mu_i` (scalar or vector) and
unknown precision :math:`\theta = 1 / \sigma^2 > 0`, the density is

.. math::

   f(y; \mu, \theta) = \sqrt{\frac{\theta}{2\pi}}\,
                       \exp\!\left(-\frac{\theta (y - \mu)^2}{2}\right)
                     = c(y)\, \theta^{a(y)} e^{-b(y)\, \theta},

with :math:`a(y) = 1/2`, :math:`b(y) = (y - \mu)^2 / 2`, and
:math:`c(y) = (2\pi)^{-1/2}`. For a sample of size :math:`n`:

- :math:`a = n / 2`
- :math:`b = \frac{1}{2} \sum_i (y_i - \mu_i)^2`
- :math:`\log c = -\frac{n}{2}(\log 2 + \log \pi)`

The user-facing keyword argument is ``mean``, corresponding to :math:`\mu`.
Scalar values are broadcast to length :math:`n`.
"""

import math

import numpy as np
import pandas as pd
import sympy as sp

from jumufraktiv.like_stats._common import _finite_statistics, _known_parameter, _sample


@_finite_statistics("Normal")
def readyNormal(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    mean: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, float | int]:
    """Compute sufficient statistics for a Normal likelihood with known mean.

    Parameterised in the unknown precision ``theta = 1 / sigma**2``.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed values, length ``n``.
    mean : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known mean parameter(s) ``mu`` (scalar or length ``n``).
    **kwargs
        Additional keyword arguments (ignored).

    Returns
    -------
    dict
        Keys ``'a'``, ``'b'``, and ``'log_c'`` (Python floats).

    Raises
    ------
    ValueError
        If inputs are incompatible or contain non-finite values.
    """
    data_vals = _sample(data)
    n = len(data_vals)

    mean_vals = _known_parameter(mean, n, "mean")

    # ---- Compute sufficient statistics ----
    a = n / 2.0
    b = np.sum((data_vals - mean_vals) ** 2) / 2.0
    # log_c = -n/2 * log(2π) = -n/2 * (log(2) + log(π))
    log_c = -n / 2.0 * (math.log(2.0) + math.log(math.pi))

    return {"a": a, "b": float(b), "log_c": log_c}


@_finite_statistics("Normal")
def eachNormal(
    data: pd.DataFrame | pd.Series | list | np.ndarray,
    mean: float | int | pd.DataFrame | pd.Series | list | np.ndarray,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute per-element sufficient statistics for a Normal likelihood.

    Parameters
    ----------
    data : array-like, pandas.Series, or 1-column pandas.DataFrame
        Observed values, length ``n``.
    mean : float, array-like, pandas.Series, or 1-column pandas.DataFrame
        Known mean parameter(s) ``mu`` (scalar or length ``n``).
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
        As :func:`readyNormal`.
    """
    data_vals = _sample(data)
    n = len(data_vals)

    mean_vals = _known_parameter(mean, n, "mean")

    # ---- Per-element statistics ----
    a_vals = np.full(n, 0.5)
    b_vals = (data_vals - mean_vals) ** 2 / 2.0
    log_c_vals = np.full(n, -0.5 * (np.log(2.0) + np.log(np.pi)))

    return {"a": a_vals, "b": b_vals, "log_c": log_c_vals}


def cNormal() -> sp.Expr:
    r"""Return a symbolic expression for the Normal normalising constant.

    .. math::

       \prod_{i=1}^{n} (2\pi)^{-1/2} = (2\pi)^{-n/2}

    Returns
    -------
    sympy.Expr
        Symbolic expression in ``n``.
    """
    n = sp.Symbol("n", integer=True, positive=True)
    return (1 / sp.sqrt(2 * sp.pi)) ** n
