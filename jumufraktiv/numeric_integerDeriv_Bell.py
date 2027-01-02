"""Compute integer derivatives of MGFs via Bell polynomials.

Uses :func:`~jumufraktiv.numeric_symbolic_decision.suggest_symbolic`, a
low-order test, to decide between symbolic (SymPy) and numeric (JAX)
derivatives of the CGF. A symbolic path that exceeds its time budget raises
``TimeoutError``.
"""

import logging
import math
import time

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import sympy as sp
from jax import grad
from jax.experimental import jet

from jumufraktiv.logsum import logminus
from jumufraktiv.MGFPrior_class import MGFPrior, missing_formula
from jumufraktiv.numeric_symbolic_decision import suggest_symbolic
from jumufraktiv.symbolic_cache import (
    cached_diff,
    cached_mpmath_function,
    widen_floats,
)

# Must run before any JAX array is created, not before JAX is imported, so it
# belongs below the import block rather than wedged among the imports.
jax.config.update("jax_enable_x64", True)

logger = logging.getLogger(__name__)


# ===== Helper: CGF derivatives =====
def cgf_derivatives_jet(cgf_func, t, order):
    """Compute derivatives of the CGF using JAX's jet (Taylor mode)."""
    if order == 0:
        return [], []

    series_in = ((1.0,) + (0.0,) * (order - 1),)
    _, derivs = jet.jet(cgf_func, (t,), series_in)

    # No threshold below which a cumulant counts as zero: the k-th scales as
    # theta^k, so its size depends on the unit theta is measured in.
    log_abs = [jnp.log(jnp.abs(val)) for val in derivs[:order]]
    signs = [jnp.where(val >= 0, 1, -1) for val in derivs[:order]]
    return log_abs, signs


def cgf_derivatives_grad(cgf_func, t, order):
    """Compute derivatives of the CGF using nested jax.grad (reverse mode)."""
    log_abs = []
    signs = []
    f = cgf_func
    for _ in range(1, order + 1):
        # Only the iteration count matters: each pass differentiates `f` once
        # more, so the k-th cumulant is the k-th nested gradient.
        f = grad(f)
        val = f(t)
        log_abs.append(jnp.log(jnp.abs(val)))
        signs.append(jnp.where(val >= 0, 1, -1))
    return log_abs, signs


def _cgf_derivatives_jax_scalar(cgf_func, t, order, cgf_mode):
    """
    Scalar core: compute cumulant derivatives for a single t.
    Returns (log_abs_list, sign_list) as Python lists.
    """
    if cgf_mode == "jet":
        return cgf_derivatives_jet(cgf_func, t, order)
    elif cgf_mode == "grad":
        return cgf_derivatives_grad(cgf_func, t, order)
    elif cgf_mode == "auto":
        try:
            return cgf_derivatives_jet(cgf_func, t, order)
        except Exception as e:
            msg = str(e).lower()
            if any(
                key in msg for key in ("jet", "primitive", "not implemented", "igamma")
            ):
                logger.debug(
                    "jet() failed (%s: %s); using nested grad() instead. "
                    "Both compute the same derivatives.",
                    type(e).__name__,
                    e,
                )
                return cgf_derivatives_grad(cgf_func, t, order)
            raise
    else:
        raise ValueError(
            f"Unknown cgf_mode='{cgf_mode}'. Expected 'jet', 'grad', or 'auto'."
        )


# ======================================================================
# Batched Bell polynomial (multiple t values)
# ======================================================================
def bell_polynomial_log_batched(logv, vsign):
    """Compute the Bell polynomials ``B_0..B_n`` for a batch of cumulant vectors.

    Parameters
    ----------
    logv : numpy.ndarray, shape (n, batch_size)
        Log absolute values of cumulants ``kappa_1..kappa_n`` for each batch
        element.
    vsign : numpy.ndarray, shape (n, batch_size)
        Signs of cumulants (``1`` or ``-1``).

    Returns
    -------
    logB, signB : numpy.ndarray, shape (n + 1, batch_size)
        ``log |B_k|`` and its sign for ``k = 0..n``.
    log_error : numpy.ndarray, shape (n + 1, batch_size)
        Log of the accumulated rounding error of ``B_k``, in units of the
        rounding of one operation, for cumulants exact to rounding.
    """
    n, batch = logv.shape
    if logv.shape != vsign.shape:
        raise ValueError("logv and vsign must have same shape.")

    # Initialize logB[0..n] and signB[0..n]
    logB = np.full((n + 1, batch), -np.inf, dtype=float)
    signB = np.ones((n + 1, batch), dtype=int)
    log_error = np.full((n + 1, batch), -np.inf, dtype=float)
    logB[0, :] = 0.0

    for i in range(1, n + 1):
        # Accumulate positive and negative contributions across k
        pos_sum = np.full(batch, -np.inf)
        neg_sum = np.full(batch, -np.inf)

        for k in range(1, i + 1):
            log_coeff = math.lgamma(i) - math.lgamma(k) - math.lgamma(i - k + 1)
            # term_log = log_coeff + logv[k-1] + logB[i-k]
            term_log = log_coeff + logv[k - 1, :] + logB[i - k, :]
            term_sign = vsign[k - 1, :] * signB[i - k, :]

            # Split by sign
            pos_mask = term_sign > 0
            neg_mask = term_sign < 0

            # Update pos_sum and neg_sum element-wise using logaddexp
            pos_sum = np.where(pos_mask, np.logaddexp(pos_sum, term_log), pos_sum)
            neg_sum = np.where(neg_mask, np.logaddexp(neg_sum, term_log), neg_sum)

            # Each term is rounded once and carries the error of B_{i-k}.
            log_error[i] = np.logaddexp(
                log_error[i],
                np.logaddexp(term_log, log_coeff + logv[k - 1] + log_error[i - k]),
            )

        # B_i is the difference of the two sums, with the sign of the larger one.
        negative = neg_sum > pos_sum
        larger = np.where(negative, neg_sum, pos_sum)
        smaller = np.where(negative, pos_sum, neg_sum)
        with np.errstate(invalid="ignore"):
            difference = logminus(larger, smaller)
        logB[i] = np.where(np.isneginf(smaller), larger, difference)
        signB[i] = np.where(negative, -1, 1)

    return logB, signB, log_error


#: Decimal digits a symbolic cumulant is evaluated with, one after the other
#: until two agree. A cancelling one of order k loses about
#: ``k * log10(1 / |t theta|)`` digits.
_CUMULANT_DIGITS = (40, 80, 160, 320, 360)

#: Relative step ``h`` of :func:`probe_points`. Large enough to change how the
#: arithmetic rounds. The third difference of an exact ``log D^n M`` is of order
#: ``h**3`` times the third cumulant of ``t Theta``, far below
#: :data:`_MAX_LOG_NOISE` for a shape parameter up to about 1e7.
_PROBE_STEP = 2.0**-17

#: Rounding noise, in nats, above which a result counts as wrong.
_MAX_LOG_NOISE = 1e-8


def probe_points(t_flat):
    """Return ``t (1 + k h)`` for k = 0, -1, 1, 2, concatenated."""
    steps = 1.0 + _PROBE_STEP * np.array([0.0, -1.0, 1.0, 2.0])
    return np.outer(steps, t_flat).ravel()


def keep_if_smooth(log_abs, sign):
    """Reduce values at :func:`probe_points` to those at ``t``, dropping noise.

    Parameters
    ----------
    log_abs, sign : numpy.ndarray, shape (4 * n_points,)
        A derivative of the MGF at the probe points.

    Returns
    -------
    log_abs, sign : numpy.ndarray, shape (n_points,)
        ``log_abs`` is ``nan`` where the values are not all positive or do not
        lie on a smooth curve, as those of ``E[Theta^n e^{t Theta}]`` do.
    """
    at, before, after, last = np.reshape(log_abs, (4, -1))
    positive = np.all(np.reshape(sign, (4, -1)) > 0, axis=0)
    with np.errstate(invalid="ignore"):
        third_difference = last - 3.0 * after + 3.0 * at - before
        # Independent noise in the four values enters it times sqrt(20).
        smooth = np.abs(third_difference) < math.sqrt(20.0) * _MAX_LOG_NOISE
    log_abs = np.where(np.isneginf(at) | (smooth & positive), at, np.nan)
    return log_abs, np.ones(at.shape, dtype=int)


def unit_of_theta(log_size):
    """Return a unit of ``theta`` that keeps derivatives of high order in float64.

    The derivative of order n scales as ``theta^n``, and leaves float64 at a large
    ``|t|``. Differentiating ``x -> M(t + x / unit)`` at ``x = 0`` divides it by
    ``unit^n``. The unit is a power of 2, so the division adds no rounding.

    Parameters
    ----------
    log_size : JAX array of float
        Log of ``D^2 M(t) / D M(t)``, the mean of ``theta`` with the weight
        ``theta e^(t theta) p(theta)``. The plain mean is far below the ``theta`` that
        matter at a high order if most of the mass is near zero.

    Returns
    -------
    unit, log_unit : JAX array of float
        The power of 2 nearest to the size, and its log.
    """
    log_size = jnp.where(jnp.isfinite(log_size), log_size, 0.0)
    # A unit of 2**-1023 would be subnormal, which JAX takes as 0.
    exponent = jnp.clip(jnp.round(log_size / math.log(2.0)), -1000, 1000)
    return jnp.ldexp(1.0, exponent.astype(int)), exponent * math.log(2.0)


def _combine_cumulants(cgf_t, logv, vsign):
    """
    Return ``D^n M(t)`` from ``log M(t)`` and the cumulants of order 1..n.

    The log is ``nan`` where fewer than eight digits survive the recursion or
    the result is negative. Where ``M(t)`` is zero, so are its derivatives.
    """
    with np.errstate(invalid="ignore"):
        logB, signB, log_error = bell_polynomial_log_batched(logv, vsign)
        relative_error = log_error[-1] - logB[-1] + math.log(np.finfo(float).eps)
        accurate = relative_error < math.log(1e-8)
    log_abs = np.where(accurate & (signB[-1] > 0), cgf_t + logB[-1], np.nan)
    log_abs = np.where(np.isneginf(cgf_t), -np.inf, log_abs)
    return log_abs, np.ones(log_abs.shape, dtype=int)


def derivative_from_cgf(cgf_func, t_flat, u_flat, order, cgf_mode="auto"):
    """Compute ``D^order M`` from a JAX function for ``log M``.

    Parameters
    ----------
    cgf_func : callable
        ``log M`` as a JAX function of ``t``, or of ``(t, u)`` when ``u_flat``
        is given.
    t_flat : numpy.ndarray, shape (n_points,)
        Evaluation points.
    u_flat : numpy.ndarray, shape (n_points,), or None
        Truncation points of the incomplete MGF.
    order : int
        Derivative order.
    cgf_mode : {'auto', 'jet', 'grad'}, optional
        How to differentiate ``cgf_func``.

    Returns
    -------
    log_abs, sign : numpy.ndarray, shape (n_points,)
        ``log_abs`` is ``nan`` where the result is known to be wrong.
    """
    points = (jnp.asarray(probe_points(t_flat)),)
    if u_flat is not None:
        points += (jnp.asarray(np.tile(u_flat, 4)),)

    def scalar_cumulants(t_val, *u_val):
        def cumulants(unit, count=order):
            return _cgf_derivatives_jax_scalar(
                lambda x: cgf_func(t_val + x / unit, *u_val), 0.0, count, cgf_mode
            )

        unit, log_unit = 1.0, 0.0
        if order > 0:
            # D^2 M / D M is the first cumulant plus the ratio of the second to it.
            (first, second), _ = cumulants(1.0, count=2)
            unit, log_unit = unit_of_theta(jnp.logaddexp(first, second - first))
        log_abs, sign = cumulants(unit)
        return cgf_func(t_val, *u_val), log_unit, jnp.array(log_abs), jnp.array(sign)

    # Vectorise over points, then transpose to (order, batch)
    cgf_t, log_unit, logv, vsign = map(np.asarray, jax.vmap(scalar_cumulants)(*points))
    log_abs, sign = _combine_cumulants(cgf_t, logv.T, vsign.T)
    return keep_if_smooth(log_abs + order * log_unit, sign)


def _evaluate_exactly(expr, symbols, points):
    """Evaluate an expression at each point, whatever cancels in it.

    Parameters
    ----------
    expr : sympy.Expr
        Expression whose floats are held to the most of `_CUMULANT_DIGITS`.
    symbols : tuple of sympy.Symbol
        Its arguments.
    points : tuple of numpy.ndarray, each of shape (n_points,)
        Their values.

    Returns
    -------
    numpy.ndarray of object, shape (n_points,)
        mpmath numbers, which can lie outside the range of float64. ``nan`` where
        the digits run out, or the value is no real number.

    Raises
    ------
    ValueError
        If `expr` has a symbol that is not an argument.

    Notes
    -----
    An evaluation with twice the digits shows whether the last one had enough,
    unless a sum cancels entirely in both, which the compiled function refuses.
    SymPy's ``evalf`` chooses its own precision, and can return a wrong number
    without a sign of it: the second cumulant of a half-normal prior at
    ``t = -20`` comes out as 0.99979 in place of 0.00246.
    """
    left = expr.free_symbols - set(symbols)
    if left:
        raise ValueError(f"Free symbols remain: {left}")
    function = cached_mpmath_function(expr, symbols)
    values = np.full(points[0].shape, mp.nan, dtype=object)
    for index, point in enumerate(zip(*points, strict=True)):
        coarse = mp.nan
        for digits in _CUMULANT_DIGITS:
            fine = _in_digits(function, point, digits)
            # Two zeros may both be a sum that cancelled entirely.
            settled = fine != 0 or digits == _CUMULANT_DIGITS[-1]
            if settled and abs(fine - coarse) <= 1e-15 * abs(fine):
                values[index] = fine
                break
            coarse = fine
    return values


def _in_digits(function, point, digits):
    """Call `function` in mpmath arithmetic, or return nan where it has no value.

    That is 0/0, a complex number, or a function that mpmath does not have. A
    denominator can also vanish for want of digits.
    """
    with mp.workdps(digits):
        try:
            value = function(*(mp.mpf(value) for value in point))
        except (ZeroDivisionError, ValueError, TypeError, NameError):
            return mp.nan
    return value if isinstance(value, (mp.mpf, int, float)) else mp.nan


def _in_batch_shape(log_abs, sign, batch_shape):
    """Reshape flat results, and return Python numbers for a scalar request."""
    if batch_shape == ():
        return float(log_abs.item()), int(sign.item())
    return log_abs.reshape(batch_shape), sign.reshape(batch_shape)


# ===== main function =====
def integerDeriv_numeric_bell(
    t,
    prior: MGFPrior,
    order: int,
    symbolic_timeout: float = 600.0,
    cgf_mode: str = "auto",
    complete: bool = True,
    u: float | np.ndarray | None = None,
):
    """Compute the ``order``-th derivative of the MGF via Bell polynomials.

    Differentiates ``M(t)`` (complete MGF, ``complete=True``) or ``imgf(t, u)``
    (incomplete MGF, ``complete=False``). If either ``t`` or ``u`` is
    array-like, they are broadcast to a common shape and evaluated as a batch.

    Parameters
    ----------
    t : scalar or array-like
        Evaluation point(s) for ``t``.
    prior : MGFPrior
        Prior object.
    order : int
        Derivative order (non-negative).
    symbolic_timeout : float, optional
        Time budget in seconds for the symbolic path. It is checked before each
        order, so the order in progress always finishes.
    cgf_mode : {'auto', 'symbolic', 'jet', 'grad'}, optional
        Strategy for differentiating the CGF.
    complete : bool, optional
        If True (default), differentiate the complete MGF; else the incomplete
        MGF.
    u : scalar or array-like, optional
        Upper limit(s) for the incomplete MGF. Must be broadcastable with ``t``
        when both are arrays.

    Returns
    -------
    tuple of (float, int) or tuple of numpy.ndarray
        ``(log_abs, sign)`` as Python scalars when inputs are scalar, or arrays
        with the broadcast shape otherwise. ``log_abs`` is ``nan`` at any point
        where cancellation compromises the result.
    """
    if order < 0:
        raise ValueError("Order must be non-negative.")

    cgf_mode = cgf_mode.lower()
    valid_modes = {"auto", "symbolic", "jet", "grad"}
    if cgf_mode not in valid_modes:
        raise ValueError(f"Invalid cgf_mode. Must be one of {sorted(valid_modes)}.")

    # ------------------------------------------------------------
    # 1. Broadcast t and u to a common batch shape
    # ------------------------------------------------------------
    if complete and u is not None:
        raise ValueError("u must be None when complete=True")
    if not complete and u is None:
        raise ValueError("u must be provided when complete=False")
    t_arr, u_flat = np.asarray(t, dtype=float), None
    if not complete:
        t_arr, u_arr = np.broadcast_arrays(t_arr, np.asarray(u, dtype=float))
        u_flat = u_arr.ravel()
    batch_shape, t_flat = t_arr.shape, t_arr.ravel()
    points = (t_flat,) if complete else (t_flat, u_flat)

    # ------------------------------------------------------------
    # 2. Select symbolic expression and numeric function
    # ------------------------------------------------------------
    if complete:
        cgf_expr = prior.cgf_sym
        if cgf_expr is None:
            raise ValueError(missing_formula(prior, "symbolic CGF"))
        if callable(cgf_expr):
            cgf_expr = cgf_expr()
        if not isinstance(cgf_expr, sp.Expr):
            raise TypeError("cgf_sym must be a SymPy expression.")
        cgf_func = prior.cgf_jax
        if cgf_func is None:
            raise ValueError("Prior does not provide cgf_jax for numeric path.")
    else:
        cgf_expr = None if prior.imgf_sym is None else sp.log(prior.imgf_sym)
        if prior.logimgf_jax is not None:
            cgf_func = prior.logimgf_jax
        elif prior.imgf_jax is not None:

            def cgf_func(t_val, u_val):
                return jnp.log(prior.imgf_jax(t_val, u_val))
        else:
            raise ValueError(missing_formula(prior, "JAX incomplete MGF"))

    # ---- Handle order 0 ----
    if order == 0:
        cgf_vals = np.array([cgf_func(*point) for point in zip(*points, strict=True)])
        return _in_batch_shape(cgf_vals, np.ones(t_flat.size, dtype=int), batch_shape)

    # ------------------------------------------------------------
    # 3. Extract symbol 't' (and 'u' for symbolic)
    # ------------------------------------------------------------
    t_sym = None
    u_sym = None
    if cgf_expr is not None:
        for s in cgf_expr.free_symbols:
            if s.name == "t":
                t_sym = s
            elif s.name == "u":
                u_sym = s
        if t_sym is None:
            raise RuntimeError("No symbol 't' found in the CGF expression.")

    params = prior.params or {}

    # ------------------------------------------------------------
    # 4. Decision: symbolic vs numeric
    # ------------------------------------------------------------
    if cgf_mode == "auto":
        use_symbolic = cgf_expr is not None and suggest_symbolic(cgf_expr, t_sym, order)
    else:
        use_symbolic = cgf_mode == "symbolic"
    logger.debug(
        "cgf_mode=%r: taking the %s path.",
        cgf_mode,
        "symbolic" if use_symbolic else "numeric (JAX)",
    )

    # ------------------------------------------------------------
    # 5. Symbolic path (iterate over points)
    # ------------------------------------------------------------
    if use_symbolic:
        # Pre-substitute hyperparameters once
        subs_dict = {}
        for sym in cgf_expr.free_symbols:
            if sym.name in params:
                subs_dict[sym] = float(params[sym.name])
        cgf_expr_num = cgf_expr.subs(subs_dict)

        # A cumulant of a prior with bounded support is a small difference of
        # large terms at small t. Many digits recover it, if the coefficients
        # carry them through the differentiation.
        cgf_expr_num = widen_floats(cgf_expr_num, _CUMULANT_DIGITS[-1])
        symbols = (t_sym,) if complete else (t_sym, u_sym)

        cumulants = []
        start_time = time.time()

        for k in range(1, order + 1):
            if time.time() - start_time > symbolic_timeout:
                raise TimeoutError(
                    f"Symbolic computation exceeded {symbolic_timeout:.1f} seconds."
                )

            deriv_expr = cached_diff(cgf_expr_num, t_sym, k)
            cumulants.append(_evaluate_exactly(deriv_expr, symbols, points))

        values = np.stack(cumulants)
        logv = np.reshape([float(mp.log(abs(x))) for x in values.flat], values.shape)
        cgf_t = _evaluate_exactly(cgf_expr_num, symbols, points).astype(float)
        log_abs, sign = _combine_cumulants(cgf_t, logv, np.where(values >= 0, 1, -1))

    # ------------------------------------------------------------
    # 6. Numeric (JAX) path -- tuple-vectorised, no Python loops
    # ------------------------------------------------------------
    else:
        log_abs, sign = derivative_from_cgf(cgf_func, t_flat, u_flat, order, cgf_mode)

    return _in_batch_shape(log_abs, sign, batch_shape)
