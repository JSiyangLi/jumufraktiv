"""Input handling shared by the fourteen likelihood modules.

The functions below are defined here and nowhere else, and no likelihood
module carries its own copy. That is what makes their validation *uniform*:
every ``ready*`` and ``each*`` entry point reads its data with :func:`_sample`
and each known parameter with :func:`_known_parameter`, and both pass the values
through :func:`_extract_1d`, where the dimensionality and finiteness checks
live. :func:`_finite_statistics` wraps each entry point and checks what it
returns.
"""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def _as_float_array(obj: Any, label: str) -> np.ndarray:
    """Copy a scalar, Series, one-column DataFrame or array-like to a float array.

    Raises
    ------
    ValueError
        If ``obj`` is a DataFrame with more than one column, has masked
        entries, or does not hold real numbers. Complex values, dates and
        durations are refused; strings that spell a number are read.
    """
    if isinstance(obj, pd.DataFrame):
        if obj.shape[1] != 1:
            raise ValueError(f"{label} DataFrame must have exactly 1 column.")
        obj = obj.iloc[:, 0]
    # NumPy converts every case below to float without an error: a masked entry
    # becomes the value stored under the mask, a complex number loses its
    # imaginary part, and a date becomes a count of its resolution unit.
    values = obj.values if isinstance(obj, pd.Series) else obj
    if np.ma.is_masked(values):
        raise ValueError(f"{label} has masked entries; remove them first.")
    try:
        dtype = np.asarray(values).dtype
        dated = (np.datetime64, np.timedelta64)
        if dtype.kind in "cMm" or (
            dtype.kind == "O"
            and any(isinstance(value, dated) for value in np.ravel(values))
        ):
            raise TypeError(f"got dtype {dtype}")
        # A copy, so that a returned statistic never shares memory with the input.
        return np.array(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as err:
        raise ValueError(f"{label} must hold real numbers: {err}") from err


def _extract_1d(obj: Any, label: str = "data") -> np.ndarray:
    """Extract a 1-D float array from a Series, one-column DataFrame or array-like.

    Parameters
    ----------
    obj : array-like, pandas.Series or 1-column pandas.DataFrame
        Values to extract.
    label : str, optional
        What ``obj`` represents, used in error messages.

    Returns
    -------
    numpy.ndarray
        A new 1-D float array.

    Raises
    ------
    ValueError
        If ``obj`` is a DataFrame with more than one column, if it has masked
        entries or does not hold real numbers, if it is not one-dimensional, or
        if any value is NaN or infinite.

    Notes
    -----
    *Finiteness.* The returned array is guaranteed finite, and this is the only
    place that guarantee is established. NumPy's ordering comparisons are
    ``False`` for NaN, so ``np.any(values <= 0)`` — the positivity guard every
    likelihood module applies next — passes a NaN straight through, and it
    would then reach ``a``, ``b`` or ``log_c`` and surface much later as an
    error naming something other than the data.

    *Dimensionality.* These are functions of a one-dimensional sample, so a 2-D
    array is a caller error and not a shape to reinterpret. It is refused
    rather than flattened or summed along an axis, because ``a`` is the *order
    of differentiation* and reinterpreting the shape silently changes which
    derivative is taken.
    """
    values = _as_float_array(obj, label)

    if values.ndim != 1:
        raise ValueError(
            f"{label} must be 1-dimensional; got an array with {values.ndim} "
            f"dimensions and shape {values.shape}."
        )

    if values.size and not np.all(np.isfinite(values)):
        kind = "NaN" if np.any(np.isnan(values)) else "infinite"
        raise ValueError(f"{label} contains {kind} values; every entry must be finite.")

    return values


def _sample(data: Any) -> np.ndarray:
    """Extract the observations, which must number at least one.

    Parameters
    ----------
    data : array-like, pandas.Series or 1-column pandas.DataFrame
        Observed values.

    Returns
    -------
    numpy.ndarray
        A 1-D float array of length ``n >= 1``.

    Raises
    ------
    ValueError
        If the sample is empty, or for any reason :func:`_extract_1d` raises.
    """
    values = _extract_1d(data)
    if len(values) == 0:
        raise ValueError("data must be non-empty.")
    return values


def _known_parameter(param: Any, n: int, label: str) -> np.ndarray:
    """Extract a known parameter as one value per observation.

    Parameters
    ----------
    param : scalar, array-like, pandas.Series or 1-column pandas.DataFrame
        The known parameter. A scalar is repeated for every observation.
    n : int
        Number of observations.
    label : str
        Name of the parameter, used in error messages.

    Returns
    -------
    numpy.ndarray
        A 1-D float array of length ``n``.

    Raises
    ------
    ValueError
        If a vector does not have length ``n``, or for any reason
        :func:`_extract_1d` raises.
    """
    values = _as_float_array(param, label)
    if values.ndim == 0:
        values = np.full(n, values)
    values = _extract_1d(values, label)
    if len(values) != n:
        raise ValueError(f"{label} must have same length as data or be scalar.")
    return values


def _log1p_power(
    numerator: np.ndarray, denominator: np.ndarray | float, exponent: np.ndarray
) -> np.ndarray:
    """Return ``log(1 + (numerator / denominator)**exponent)``, elementwise.

    All arguments must be positive. The result is accurate where the power is
    far below 1 and where the power or the quotient is outside the range of a
    float.
    """
    ratio = numerator / denominator
    power = ratio**exponent
    log_power = exponent * (np.log(numerator) - np.log(denominator))
    # The first form is the more accurate one wherever it can be computed: the
    # rounding of `log_power` is multiplied by the exponent.
    representable = (ratio >= np.finfo(float).tiny) & np.isfinite(power)
    return np.where(representable, np.log1p(power), np.logaddexp(0.0, log_power))


def _finite_statistics(likelihood: str) -> Callable:
    """Make a ``ready*`` or ``each*`` function refuse to return NaN or infinity.

    The inputs are finite, so a statistic that is not has overflowed. NumPy's
    overflow and invalid-value warnings are silenced inside the function,
    because the check here reports what they would.

    Parameters
    ----------
    likelihood : str
        Name of the likelihood, used in the error message.

    Returns
    -------
    callable
        A decorator. The decorated function raises ``ValueError`` if any entry
        of ``a``, ``b`` or ``log_c`` is not finite.
    """

    def decorate(func: Callable) -> Callable:
        @functools.wraps(func)
        def checked(*args, **kwargs):
            with np.errstate(over="ignore", invalid="ignore"):
                stats = func(*args, **kwargs)
            for name, value in stats.items():
                if not np.all(np.isfinite(value)):
                    raise ValueError(
                        f"The {likelihood} statistic '{name}' overflows double "
                        "precision for these data and known parameters. Check "
                        "their units, or rescale them."
                    )
            return stats

        return checked

    return decorate
