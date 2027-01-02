"""Compute integer-order derivatives of MGFs using JAX.

This module provides a vectorised JAX-based backend for integer derivatives
of both complete and incomplete MGFs. It uses JAX's ``jet`` (Taylor mode) by
default, with a fallback to nested ``grad`` (reverse mode) when ``jet`` fails
(for example, due to unsupported primitives such as ``igamma``).

:func:`integerDeriv_numeric_jax` follows the tuple-vectorisation principle:
evaluation points are ``(t)`` for complete MGFs and ``(t, u)`` for incomplete
MGFs. If ``t`` or ``u`` are array-like, they are broadcast to a common shape
and evaluated simultaneously via ``jax.vmap``.

The MGF itself is differentiated wherever it is representable. Where it leaves
float64's range the CGF is differentiated instead, and the cumulants are
combined through Bell polynomials.
"""

import logging

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import jet

from jumufraktiv.MGFPrior_class import missing_formula
from jumufraktiv.numeric_integerDeriv_Bell import (
    _in_batch_shape,
    derivative_from_cgf,
    keep_if_smooth,
    probe_points,
    unit_of_theta,
)

logger = logging.getLogger(__name__)

jax.config.update("jax_enable_x64", True)


def _integerDeriv_numeric_jax_scalar(func, t, order):
    """
    Evaluate a derivative of a function at one point using JAX.

    Parameters
    ----------
    func : callable
        The MGF as a JAX function of ``t`` alone.
    t : float
        Evaluation point.
    order : int
        Non-negative derivative order.

    Returns
    -------
    jax.Array
        ``D^order func(t)``, a scalar.

    Notes
    -----
    `jet` (Taylor mode) is tried first, and nested `grad` (reverse mode) only
    where `jet` lacks a primitive.
    """
    if order == 0:
        return func(t)

    try:
        series_in = ((1.0,) + (0.0,) * (order - 1),)
        _, derivatives = jet.jet(func, (t,), series_in)
        return derivatives[order - 1]
    except Exception as e:
        # Fall back to grad only for jet failures
        msg = str(e).lower()

        unsupported = (
            isinstance(e, KeyError)
            or "jet" in msg
            or "primitive" in msg
            or "not implemented" in msg
            or "igamma" in msg
        )

        if not unsupported:
            raise

        logger.debug(
            "jet() failed (%s: %s); using nested grad() instead. "
            "Both compute the same derivatives.",
            type(e).__name__,
            e,
        )

    derivative = func
    for _ in range(order):
        derivative = jax.grad(derivative)
    return derivative(t)


def integerDeriv_numeric_jax(t, prior, order, complete=True, u=None):
    """Evaluate a fixed-order derivative at one or more evaluation points.

    Evaluation points are ``(t)`` for the complete MGF and ``(t, u)`` for the
    incomplete MGF. If either ``t`` or ``u`` is array-like, they are broadcast
    and evaluated as a batch.

    Parameters
    ----------
    t : scalar or array-like
        Evaluation point(s) for ``t``.
    prior : MGFPrior
        Prior whose MGF is differentiated. Supplies ``mgf_jax`` for the
        complete MGF and ``imgf_jax`` for the incomplete one. Where those leave
        float64's range, ``cgf_jax`` or ``logimgf_jax`` is used.
    order : int
        Scalar non-negative derivative order.
    complete : bool, optional
        If True (default), differentiate the complete MGF. If False,
        differentiate the incomplete MGF (requires ``u``).
    u : scalar or array-like, optional
        Upper limit(s) for the incomplete MGF. Broadcast with ``t`` under NumPy
        broadcasting rules.

    Returns
    -------
    tuple of (float, int) or tuple of numpy.ndarray
        ``(log_abs, sign)`` as Python numbers if inputs are scalar, or arrays
        with the broadcast shape otherwise. ``log_abs`` is ``nan`` at any point
        where the result is known to be wrong.

    Raises
    ------
    ValueError
        If ``order`` is negative or not scalar, if ``u`` is missing or
        unexpected, or if the prior provides no JAX-compatible function.
    """
    if np.ndim(order) != 0:
        raise ValueError(
            "integerDeriv_numeric_jax only accepts a scalar order. "
            "Vectorisation over derivative orders is handled by "
            "mgfDerivative()."
        )
    if order < 0:
        raise ValueError("Order must be non-negative.")

    if complete:
        if u is not None:
            raise ValueError("u must be None when complete=True")
        if prior.mgf_jax is None:
            raise ValueError("Prior does not provide a JAX-compatible MGF.")
        t_values = np.asarray(t, dtype=float)
        u_values = None
        points = (jnp.asarray(probe_points(t_values.ravel())),)
        func = prior.mgf_jax
        log_func = prior.cgf_jax
    else:
        if u is None:
            raise ValueError("u must be provided for incomplete MGF")
        if prior.imgf_jax is None:
            raise ValueError(missing_formula(prior, "JAX incomplete MGF"))
        t_values, u_values = np.broadcast_arrays(
            np.asarray(t, dtype=float), np.asarray(u, dtype=float)
        )
        points = (
            jnp.asarray(probe_points(t_values.ravel())),
            jnp.asarray(np.tile(u_values.ravel(), 4)),
        )
        func = prior.imgf_jax
        log_func = prior.logimgf_jax

    def derivatives(t_value, *u_value):
        def derivative(unit, count=order):
            return _integerDeriv_numeric_jax_scalar(
                lambda x: func(t_value + x / unit, *u_value), 0.0, count
            )

        if order == 0:
            return derivative(1.0), 0.0
        size = derivative(1.0, count=2) / derivative(1.0, count=1)
        unit, log_unit = unit_of_theta(jnp.log(jnp.abs(size)))
        return derivative(unit), log_unit

    values, log_unit = map(np.asarray, jax.vmap(derivatives)(*points))
    with np.errstate(divide="ignore"):
        log_abs, sign = keep_if_smooth(
            np.log(np.abs(values)) + order * log_unit, np.where(values >= 0, 1, -1)
        )

    # Outside this range a float64 has overflowed, or is subnormal or zero.
    magnitudes = np.abs(values.reshape(4, -1)[0])
    lost = ~((magnitudes >= 1e-300) & (magnitudes < np.inf))
    if np.any(lost) and log_func is not None:
        log_abs[lost], sign[lost] = derivative_from_cgf(
            log_func,
            t_values.ravel()[lost],
            None if complete else u_values.ravel()[lost],
            order,
        )

    return _in_batch_shape(log_abs, sign, t_values.shape)
