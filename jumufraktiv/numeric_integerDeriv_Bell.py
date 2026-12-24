"""
numeric_integerDeriv_Bell.py

Compute integer derivatives of MGFs via Bell polynomials.
Uses suggest_symbolic(), a low-order test, to decide between
symbolic (SymPy) and numeric (JAX) derivatives of the CGF. A symbolic path that
exceeds its time budget raises TimeoutError.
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
from jumufraktiv.MGFPrior_class import MGFPrior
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
    """
    Compute the Bell polynomials ``B_0..B_n`` for a batch of cumulant vectors.

    Parameters
    ----------
    logv : np.ndarray, shape (n, batch_size)
        log absolute values of cumulants κ_1..κ_n for each batch element.
    vsign : np.ndarray, shape (n, batch_size)
        signs of cumulants (1 or -1).

    Returns
    -------
    logB, signB : np.ndarray, shape (n + 1, batch_size)
        ``log |B_k|`` and its sign for k = 0..n.
    log_error : np.ndarray, shape (n + 1, batch_size)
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
    """
    Reduce values at :func:`probe_points` to those at ``t``, dropping noise.

    Parameters
    ----------
    log_abs, sign : np.ndarray, shape (4 * n_points,)
        A derivative of the MGF at the probe points.

    Returns
    -------
    log_abs, sign : np.ndarray, shape (n_points,)
        `log_abs` is nan where the values are not all positive or do not lie on
        a smooth curve, as those of ``E[Theta^n e^{t Theta}]`` do.
    """
    at, before, after, last = np.reshape(log_abs, (4, -1))
    positive = np.all(np.reshape(sign, (4, -1)) > 0, axis=0)
    with np.errstate(invalid="ignore"):
        third_difference = last - 3.0 * after + 3.0 * at - before
        # Independent noise in the four values enters it times sqrt(20).
        smooth = np.abs(third_difference) < math.sqrt(20.0) * _MAX_LOG_NOISE
    log_abs = np.where(np.isneginf(at) | (smooth & positive), at, np.nan)
    return log_abs, np.ones(at.shape, dtype=int)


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
    """
    Compute ``D^order M`` from a JAX function for ``log M``.

    Parameters
    ----------
    cgf_func : callable
        ``log M`` as a JAX function of ``t``, or of ``(t, u)`` when `u_flat` is
        given.
    t_flat : np.ndarray, shape (n_points,)
        Evaluation points.
    u_flat : np.ndarray, shape (n_points,), or None
        Truncation points of the incomplete MGF.
    order : int
        Derivative order.
    cgf_mode : {'auto', 'jet', 'grad'}, optional
        How to differentiate `cgf_func`.

    Returns
    -------
    log_abs, sign : np.ndarray, shape (n_points,)
        `log_abs` is nan where the result is known to be wrong.
    """
    points = (jnp.asarray(probe_points(t_flat)),)
    if u_flat is not None:
        points += (jnp.asarray(np.tile(u_flat, 4)),)

    def scalar_cumulants(t_val, *u_val):
        log_abs, sign = _cgf_derivatives_jax_scalar(
            lambda x: cgf_func(x, *u_val), t_val, order, cgf_mode
        )
        return cgf_func(t_val, *u_val), jnp.array(log_abs), jnp.array(sign)

    # Vectorise over points, then transpose to (order, batch)
    cgf_t, logv, vsign = jax.vmap(scalar_cumulants)(*points)
    return keep_if_smooth(
        *_combine_cumulants(np.asarray(cgf_t), np.asarray(logv).T, np.asarray(vsign).T)
    )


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
    numpy.ndarray, shape (n_points,)
        ``nan`` where the digits run out, or the value is no real number.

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
    values = np.full(points[0].shape, np.nan)
    for index, point in enumerate(zip(*points, strict=True)):
        coarse = mp.nan
        for digits in _CUMULANT_DIGITS:
            fine = _in_digits(function, point, digits)
            # Two zeros may both be a sum that cancelled entirely.
            settled = fine != 0 or digits == _CUMULANT_DIGITS[-1]
            if settled and abs(fine - coarse) <= 1e-15 * abs(fine):
                values[index] = float(fine)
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
    """
    Compute the order-th derivative of M(t) or imgf(t,u) using Bell polynomials.

    The evaluation point is:

    - complete MGF: (t)
    - incomplete MGF: (t, u)

    If either t or u is array-like, they are broadcast to a common shape and the
    computation is vectorised over that batch (tuple-vectorisation principle).

    Parameters
    ----------
    t : scalar or array-like
        Evaluation point(s) for t.
    prior : MGFPrior
        Prior object.
    order : int
        Derivative order.
    symbolic_timeout : float, optional
        Time budget in seconds for the symbolic path. It is checked before each
        order, so the order in progress always finishes.
    cgf_mode : str, optional
        'auto', 'jet', 'grad', or 'symbolic'.
    complete : bool, optional
        If True, complete MGF; else incomplete.
    u : scalar or array-like, optional
        Upper limit(s) for the incomplete MGF.  Must be broadcastable with t
        when both are arrays.

    Returns
    -------
    If t and u are scalar::

        (log_abs, sign)  # Python floats

    If either is array-like:
        (log_abs_array, sign_array)  # np.ndarray with broadcasted shape

    `log_abs` is nan at a point where the result is known to be wrong, because
    the cumulants or the recursion that combines them have cancelled.
    """
    if order < 0:
        raise ValueError("Order must be non-negative.")

    cgf_mode = cgf_mode.lower()
    valid_modes = {"auto", "symbolic", "jet", "grad"}
    if cgf_mode not in valid_modes:
        raise ValueError(f"Invalid cgf_mode. Must be one of {valid_modes}.")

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
    n_points = t_flat.size

    # ------------------------------------------------------------
    # 2. Select symbolic expression and numeric function
    # ------------------------------------------------------------
    if complete:
        cgf_expr = prior.cgf_sym
        if cgf_expr is None:
            raise ValueError("Prior does not provide a symbolic CGF (cgf_sym).")
        if callable(cgf_expr):
            cgf_expr = cgf_expr()
        if not isinstance(cgf_expr, sp.Expr):
            raise TypeError("cgf_sym must be a SymPy expression.")
        cgf_func = prior.cgf_jax
        if cgf_func is None:
            raise ValueError("Prior does not provide cgf_jax for numeric path.")
    else:
        if prior.imgf_sym is not None:
            cgf_expr = sp.log(prior.imgf_sym)
        else:
            cgf_expr = None
            logger.debug("Prior has no imgf_sym; taking the numeric (JAX) path.")
        if prior.logimgf_jax is not None:
            cgf_func = prior.logimgf_jax
        elif prior.imgf_jax is not None:

            def cgf_func(t_val, u_val):
                return jnp.log(prior.imgf_jax(t_val, u_val))
        else:
            raise ValueError("Prior does not provide imgf_jax or logimgf_jax for iMGF.")

    # ---- Handle order 0 ----
    if order == 0:
        if complete:
            cgf_vals = np.array([cgf_func(t_flat[i]) for i in range(n_points)])
        else:
            cgf_vals = np.array(
                [cgf_func(t_flat[i], u_flat[i]) for i in range(n_points)]
            )
        return _in_batch_shape(cgf_vals, np.ones(n_points, dtype=int), batch_shape)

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
    if cgf_mode == "symbolic":
        use_symbolic = True
    elif cgf_mode in ("jet", "grad"):
        use_symbolic = False
        logger.debug("cgf_mode=%r forces the numeric (JAX) path.", cgf_mode)
    else:
        if cgf_expr is not None:
            use_symbolic = suggest_symbolic(cgf_expr, t_sym, order)
            logger.debug(
                "Chose the %s path.", "symbolic" if use_symbolic else "numeric (JAX)"
            )
        else:
            use_symbolic = False
            logger.debug("No symbolic CGF available; taking the numeric (JAX) path.")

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
        symbols, points = (t_sym,), (t_flat,)
        if not complete:
            symbols, points = (t_sym, u_sym), (t_flat, u_flat)

        logv_list = []
        vsign_list = []
        start_time = time.time()

        for k in range(1, order + 1):
            if time.time() - start_time > symbolic_timeout:
                raise TimeoutError(
                    f"Symbolic computation exceeded {symbolic_timeout:.1f} seconds."
                )

            deriv_expr = cached_diff(cgf_expr_num, t_sym, k)

            vals_k = _evaluate_exactly(deriv_expr, symbols, points)
            with np.errstate(divide="ignore"):
                logv_list.append(np.log(np.abs(vals_k)))
            vsign_list.append(np.where(vals_k >= 0, 1, -1))

        logv = np.stack(logv_list, axis=0)
        vsign = np.stack(vsign_list, axis=0)

        # Evaluate CGF using pre-substituted expression
        cgf_t = _evaluate_exactly(cgf_expr_num, symbols, points)

        log_abs, sign = _combine_cumulants(cgf_t, logv, vsign)

    # ------------------------------------------------------------
    # 6. Numeric (JAX) path -- tuple-vectorised, no Python loops
    # ------------------------------------------------------------
    else:
        logger.debug("Evaluating on the tuple-vectorised JAX path.")
        log_abs, sign = derivative_from_cgf(cgf_func, t_flat, u_flat, order, cgf_mode)

    return _in_batch_shape(log_abs, sign, batch_shape)
