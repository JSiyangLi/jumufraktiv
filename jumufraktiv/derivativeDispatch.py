"""
derivativeDispatch.py

Unified interface for computing derivatives of moment-generating functions (MGFs).

This module provides the core derivative routines for the package, supporting
both integer and fractional orders, and multiple computational backends.

Main functions:
    - mgfDerivative_integer : integer-order derivatives (symbolic, Bell, JAX)
    - mgfDerivative_fractional : fractional-order derivatives (scipy, mpmath, symbolic)
    - mgfDerivative : unified dispatcher for both integer and fractional orders

Design principles:
    1. **Symbol-numeric principle**: the return type depends only on whether
       unresolved symbols remain; symbolic methods may return `sympy.Expr` or
       numeric values.
    2. **Log principle**: in numeric state, whether to store `(log_abs, sign)`
       or a scalar value depends only on the `log` argument.
    3. **Tuple-vectorisation principle**: evaluation points `(t, u)` are
       broadcast to a common shape, supporting vectorised computation over
       arrays of `t` and/or `u`.

Backends:
    - Symbolic : SymPy, by `sp.diff` for integer orders and by integrating the
      Liouville--Caputo kernel for fractional ones.

    - Bell : Bell polynomials of the CGF's derivatives, which SymPy or JAX
      supplies (integer orders).
    - JAX : JAX `jet` or `grad` (integer orders).
    - Grid : fixed-grid trapezoid on the z = e^u substitution, with exact
      near-integer singularity subtraction (fractional; the `scipy` method).

    - Mpmath : high-precision quadrature (fractional).

Incomplete MGF (iMGF) derivatives are supported via the `complete=False` flag,
which uses the prior's `imgf_sym` or `imgf_jax` functions.

Imports:
    - integerDeriv_symbolic from symbolic_integerDeriv.py
    - integerDeriv_numeric_bell from numeric_integerDeriv_Bell.py
    - integerDeriv_numeric_jax from numeric_integerDeriv_JAX.py
    - fractionalDeriv_grid from numeric_fractionalDeriv_grid.py
    - fractionalDeriv_numeric_mpmath from numeric_fractionalDeriv_mpmath.py

Functions:
    - mgfDerivative_integer(order, prior, method='symbolic', t=None, ...)
    - mgfDerivative_fractional(order, prior, method='scipy', t=None, ...)
    - mgfDerivative(order, prior, method='auto', t=None, ...)
"""

import difflib
import functools
import math
import warnings

import numpy as np
import sympy as sp

from jumufraktiv.numeric_expectation import (
    check_integral_exists,
    expectation_is_available,
)
from jumufraktiv.numeric_integerDeriv_Bell import integerDeriv_numeric_bell
from jumufraktiv.numeric_integerDeriv_JAX import integerDeriv_numeric_jax
from jumufraktiv.symbolic_cache import cached_lambdify
from jumufraktiv.symbolic_integerDeriv import integerDeriv_symbolic
from jumufraktiv.symbols import t as t_sym
from jumufraktiv.symbols import u as u_sym

#: Tuning options the derivative layer understands, and which backend consumes
#: each. This is the authoritative list: :data:`MGFDerivative_class.
#: DERIVATIVE_KWARGS` is built from it rather than restated, so the constructor
#: and the ``mgfDerivative*`` functions cannot disagree about what a valid
#: option is. Both refuse an unrecognised name with a ``TypeError`` and a "did
#: you mean" suggestion; two separate lists would eventually let one entry
#: point raise where the other quietly filtered the name away.
BACKEND_OPTIONS = {
    "tol": "the fixed-grid fractional kernel and the expectation route",
    "dps": "the mpmath fractional kernel",
    "use_tan": "the mpmath fractional kernel",
    "cgf_method": "the Bell integer backend",
    "symbolic_timeout": "the Bell integer backend",
    "timeout_seconds": "the symbolic fractional backend",
}

#: Every option name the derivative layer accepts, including the named
#: parameters of :func:`mgfDerivative` itself that a caller may reasonably set.
DERIVATIVE_OPTIONS = frozenset(BACKEND_OPTIONS) | {"integer_method", "int_tol"}

#: Which tuning options each route actually reads, keyed by
#: ``(order type, backend)``. The expectation route serves either order type,
#: so it is keyed on ``None``.
#:
#: Distinct from :data:`BACKEND_OPTIONS`, and the two must not be merged.
#: That one answers "does *any* backend read this name?", which is what
#: separates an option from a misspelling. This one answers "does *the route
#: about to run* read it?", which is what separates a value that takes effect
#: from one that is discarded. A name can pass the first and fail the second,
#: which is what :func:`_warn_discarded_options` reports.
#:
#: ``int_tol`` appears nowhere because :func:`resolve_backend` consumes it
#: before any route is chosen, so it is never discarded.
ROUTE_OPTIONS = {
    (None, "expectation"): frozenset({"tol"}),
    ("integer", "symbolic"): frozenset(),
    ("integer", "bell"): frozenset({"cgf_method", "symbolic_timeout"}),
    ("integer", "jax"): frozenset(),
    ("fractional", "scipy"): frozenset({"tol", "integer_method"}),
    ("fractional", "mpmath"): frozenset({"dps", "use_tan", "integer_method"}),
    ("fractional", "symbolic"): frozenset({"timeout_seconds"}),
}


def _route_description(order_type, backend):
    """Name a route the way a caller would ask for it."""
    if backend == "expectation":
        return "the direct-expectation route"
    article = "an" if str(order_type)[:1] in "aeiou" else "a"
    return f"method='{backend}' at {article} {order_type} order"


def _warn_discarded_options(requested, order_type, backend, function_name):
    """Warn for options the selected route cannot read.

    Parameters
    ----------
    requested : set of str
        Option names the caller *set*, as opposed to left at their defaults.
    order_type : {'integer', 'fractional'} or None
        As returned by :func:`resolve_backend`.
    backend : str
        The route about to run: a backend name, or ``'expectation'``.
    function_name : str
        Quoted in the message so the caller knows which call to fix.

    Notes
    -----
    A warning rather than an error, so that a caller may carry one tuning
    dictionary across several backends. The message names an alternative
    wherever one exists for this order type, since knowing that ``dps`` was
    ignored is only useful alongside knowing that ``method='mpmath'`` reads it.
    """
    key = (None, backend) if backend == "expectation" else (order_type, backend)
    if key not in ROUTE_OPTIONS:
        # A route this table does not describe -- a symbolic *order*, which
        # raises a few lines further on. Saying nothing beats warning about the
        # tuning of a result the caller is not going to receive.
        return

    discarded = sorted(set(requested) - ROUTE_OPTIONS[key])
    if not discarded:
        return

    lines = []
    for name in discarded:
        here = sorted(
            other_backend
            for (other_type, other_backend), options in ROUTE_OPTIONS.items()
            if name in options and other_type in (None, order_type)
        )
        elsewhere = sorted(
            {
                other_type
                for (other_type, _), options in ROUTE_OPTIONS.items()
                if name in options and other_type is not None
            }
        )
        if here:
            lines.append(
                f"{name} (honoured by "
                + ", ".join(f"method={backend_name!r}" for backend_name in here)
                + ")"
            )
        elif elsewhere:
            lines.append(f"{name} (read only at {' or '.join(elsewhere)} orders)")
        else:
            lines.append(name)

    warnings.warn(
        f"{function_name}() was given tuning option(s) that "
        f"{_route_description(order_type, backend)} does not read, so they had "
        f"no effect: " + "; ".join(lines) + ".",
        UserWarning,
        stacklevel=3,
    )


def _reject_unknown_options(kwargs, function_name):
    """Raise ``TypeError`` for any keyword argument no backend consumes.

    Parameters
    ----------
    kwargs : dict
        Leftover keyword arguments, after the caller's named parameters bind.
    function_name : str
        Name to quote in the message, so the caller knows which call to fix.

    Raises
    ------
    TypeError
        Naming each unrecognised option, what the layer does accept, and a
        close match where one exists.

    Notes
    -----
    Only names that reach *no* backend are refused here. A name that some
    backend understands but the selected one does not -- ``dps`` under
    ``method="scipy"``, say -- is accepted, dropped, and reported by
    :func:`_warn_discarded_options` as a ``UserWarning`` naming a method that
    would read it. The distinction matters under ``filterwarnings = error``,
    where the second case raises and this one does too, but with different
    text.
    """
    unknown = sorted(set(kwargs) - DERIVATIVE_OPTIONS)
    if not unknown:
        return

    parts = []
    for name in unknown:
        close = difflib.get_close_matches(name, sorted(DERIVATIVE_OPTIONS), n=1)
        parts.append(f"'{name}'" + (f" (did you mean '{close[0]}'?)" if close else ""))

    raise TypeError(
        f"{function_name}() got unexpected keyword argument(s): "
        + ", ".join(parts)
        + ". Options the derivative layer accepts: "
        + ", ".join(sorted(DERIVATIVE_OPTIONS))
        + "."
    )


def _check_request(order, prior, t, u, complete) -> None:
    """Reject a request that has no answer, whichever route would serve it.

    Parameters
    ----------
    order : float, array-like or sympy.Basic
        Derivative order(s). Symbolic orders are not checked.
    prior : MGFPrior
        Prior, consulted for its ``mgf_finite_below`` and ``max_finite_moment``.
    t : float, array-like or None
        Evaluation point(s); None asks for an expression.
    u : float, array-like or None
        Truncation point(s).
    complete : bool
        Whether the complete MGF is being differentiated.

    Raises
    ------
    ValueError
        If ``u`` is missing at a numeric ``t`` with ``complete=False`` or is
        given with ``complete=True``, and as :func:`check_integral_exists`.
    """
    if isinstance(order, sp.Basic):
        order = float(order) if order.is_number else 0.0
    if complete and u is not None:
        raise ValueError("u must be None when complete=True")
    if t is None:
        if not np.all(np.isfinite(np.asarray(order, dtype=float))):
            raise ValueError("The derivative order must be finite.")
        return
    if not complete and u is None:
        raise ValueError("u must be provided when complete=False")
    check_integral_exists(order, t, np.inf if complete else u, prior)


def _log_abs_and_sign(evaluated):
    """Return ``(log |x|, sign)`` of a SymPy number, beyond float64's range."""
    value = float(evaluated)
    if 1e-300 < abs(value) < math.inf:
        return math.log(abs(value)), 1 if value > 0 else -1
    if math.isnan(value):
        return math.nan, 1
    if evaluated == 0:
        return -math.inf, 1
    # Only the cast to float left the range: M^(301) of the Gamma MGF at t = -1
    # is a finite SymPy number, and taking the log first keeps it.
    return float(sp.log(sp.Abs(evaluated)).evalf()), 1 if evaluated > 0 else -1


def _in_requested_scale(log_abs, sign, log):
    """Shape a numeric result as the ``log`` argument asks.

    Scalars become Python numbers and arrays NumPy arrays, so that the types do
    not depend on the backend.
    """
    log_abs = np.asarray(log_abs, dtype=float)
    sign = np.asarray(sign).astype(int)
    if log_abs.ndim == 0:
        log_abs, sign = float(log_abs), int(sign)
    if log:
        return log_abs, sign
    value = sign * np.exp(log_abs)
    return float(value) if np.ndim(value) == 0 else value


def _check_result_is_possible(log_abs, sign, order, prior, t, method) -> None:
    """Refuse a value that ``E[Theta^a e^{t Theta}]`` cannot take.

    Parameters
    ----------
    log_abs, sign : float or array-like
        The computed derivative, at points where the prior has mass.
    order, prior, t, method
        The request, quoted in the message.

    Raises
    ------
    ValueError
        If any element is negative, zero, infinite or nan. ``Theta > 0``, so the
        expectation is none of these.
    """
    log_abs, sign, t_values = np.broadcast_arrays(
        np.asarray(log_abs, dtype=float), np.asarray(sign), np.asarray(t, dtype=float)
    )
    impossible = ~np.isfinite(log_abs) | (sign < 0)
    if not np.any(impossible):
        return

    first = tuple(np.argwhere(impossible)[0])
    if np.isfinite(log_abs[first]):
        got = "a negative number"
    elif np.isnan(log_abs[first]):
        got = "no usable number"
    else:
        got = "zero" if log_abs[first] < 0 else "infinity"
    raise ValueError(
        f"method='{method}' cannot compute the order-{order} derivative for "
        f"prior '{getattr(prior, 'name', 'this prior')}' at "
        f"t = {float(t_values[first]):.6g}: it gives {got}, while "
        f"D^a M(t) = E[Theta^a e^(t Theta)] is finite and strictly positive. The "
        f"differentiated MGF has cancelled, has left the range of float64, or has "
        f"a removable singularity at this point. Use method='auto', which "
        f"integrates the density instead of differentiating the MGF."
    )


def _has_mass_below(prior, u):
    """Whether the prior gives positive probability to ``Theta <= u``.

    Returns
    -------
    numpy.ndarray of bool
        In the shape of `u`. A positive `u` counts as having mass below it when
        the prior declares no support and supplies too little to find out.
    """
    u_values = np.asarray(u, dtype=float)
    support = getattr(prior, "support", None)
    if support is not None:
        return np.array(u_values > support[0])
    has_mass = np.array(u_values > 0.0)
    if getattr(prior, "imgf", None) is None or prior.logpdf_func is None:
        return has_mass

    # A positive density at u settles it. Elsewhere u is off the support, on
    # either side, and the incomplete MGF tells which. It is asked at t = -1/u,
    # where e^(t theta) >= 1/e over the whole range and nothing underflows.
    inside = has_mass & np.isfinite(u_values)
    with np.errstate(divide="ignore"):
        log_density = prior.logpdf_func(np.where(inside, u_values, 1.0))
    for index in map(tuple, np.argwhere(inside & np.isneginf(log_density))):
        u_value = float(u_values[index])
        has_mass[index] = float(prior.imgf(-1.0 / u_value, u_value)) > 0.0
    return has_mass


def _answer_at_truncation_limits(evaluate, t, u, has_mass, log):
    """Serve an incomplete request in which some ``u`` captures no mass or all.

    The integral is zero where no mass lies below ``u``, and at ``u = inf`` it is
    the complete MGF. The priors' closed forms need not reproduce either limit.

    Parameters
    ----------
    evaluate : callable
        ``evaluate(t=, u=, complete=, log=True)``, for the remaining points.
    t, u : array-like
        The request, broadcast against each other here.
    has_mass : numpy.ndarray of bool
        :func:`_has_mass_below` of `u`.
    log : bool
        As in :func:`mgfDerivative`.
    """
    t_values, u_values, has_mass = np.broadcast_arrays(
        np.asarray(t, dtype=float), np.asarray(u, dtype=float), has_mass
    )
    log_abs = np.full(t_values.shape, -np.inf)
    sign = np.ones(t_values.shape, dtype=int)
    whole = np.isposinf(u_values)
    for points, complete in ((has_mass & ~whole, False), (whole, True)):
        if not np.any(points):
            continue
        result = evaluate(
            t=t_values[points],
            u=None if complete else u_values[points],
            complete=complete,
            log=True,
        )
        if not isinstance(result, tuple):
            raise ValueError(
                "u must be positive and finite while the prior has free "
                "hyperparameters."
            )
        log_abs[points], sign[points] = result
    return _in_requested_scale(log_abs, sign, log)


def _check_compiled_cancellation(order, prior, method, t, u) -> None:
    """Refuse JAX derivatives of an MGF whose symbolic derivative cancels.

    The registry's priors bring JAX functions of their own. For a prior built by
    hand they are compiled from `mgf_sym`, terms and all, and cancel where the
    symbolic derivative does. The result can be smooth in ``t`` to rounding and
    wrong, which `keep_if_smooth` does not see.

    Raises
    ------
    ValueError
        As :func:`_check_cancellation`.
    """
    from_registry = getattr(prior, "mgf_sym_out", None) is not None
    if u is not None or from_registry or prior.mgf_sym is None:
        return
    expr = integerDeriv_symbolic(order=order, prior=prior)
    if expr.free_symbols == {t_sym}:
        t_values = np.ravel(np.asarray(t, dtype=float))
        _check_cancellation(expr, t_values, order, prior, method)


def mgfDerivative_integer(
    order: int | sp.Expr,
    prior,
    method: str = "symbolic",
    t: float | np.ndarray | list | None = None,
    u: float | np.ndarray | list | None = None,
    simplify: bool = False,
    log: bool = True,
    complete: bool = True,
    symbolic_timeout: float = 600.0,
    cgf_method: str = "auto",
    _intermediate: bool = False,
):
    """
    Compute an integer-order derivative of a prior MGF.

    This function respects the **symbol-numeric principle**: the return type
    depends only on whether unresolved symbols remain.

    - If `t` is `None` or if the substituted expression still contains free
      symbols (e.g., hyperparameters), a symbolic expression is returned.

    - If all symbols are resolved (numeric `t` and `u`), the derivative is
      evaluated numerically.

    The function also supports **tuple-vectorisation**: if `t` or `u` are
    array-like, they are broadcast to a common shape and the derivative is
    evaluated for all points simultaneously.

    Parameters
    ----------
    order : int or sympy.Expr
        Non-negative derivative order. A SymPy order must be integer-valued;
        one that carries free symbols raises `NotImplementedError`.
    prior : MGFPrior
        Prior object providing symbolic and/or backend MGF/PDF representations.
    method : {"symbolic", "bell", "jax"}, optional
        Derivative backend:

        - `"symbolic"`: uses SymPy differentiation.
        - `"bell"`: combines derivatives of the CGF through Bell polynomials.
        - `"jax"`: uses JAX's `jet` or `grad` on the MGF, or on the CGF where
          the MGF leaves float64's range.
    t : float or array-like, optional
        Evaluation point(s) for the canonical variable `t`. Only `"symbolic"`
        can do without one.
    u : float or array-like, optional
        Truncation point(s) for the incomplete MGF (used when `complete=False`).
        If array-like, it is broadcast with `t` to form a batch of evaluation
        points `(t, u)`.
    simplify : bool, optional
        If True, simplify the symbolic derivative expression.
    log : bool, optional
        If True, a numeric result is returned as `(log_abs, sign)`.
        If False, as the ordinary derivative. A symbolic result is the
        derivative itself in both cases.
    complete : bool, optional
        If True (default), differentiate the complete MGF (`prior.mgf_sym`).
        If False, differentiate the incomplete MGF (`prior.imgf_sym`).
    symbolic_timeout : float, optional
        Time budget (seconds) for the symbolic path of the Bell backend. It is
        checked before each order, so the order in progress always finishes.
    cgf_method : str, optional
        Method for CGF derivatives in the Bell backend (`'auto'`, `'jet'`, `'grad'`).
    _intermediate : bool, optional
        Private. Set by the fractional kernels, which call this at order
        `floor(a) + 1` as a step towards the caller's order `a`. It suppresses
        the `t = 0` moment check, which asks whether `E[Theta^order]` exists —
        a question about what the caller requested, not about an internal step.
        `E[Theta^1.5]` is finite for Pareto(alpha=2) even though `E[Theta^2]`
        is not, so checking the intermediate would refuse a computable answer.

    Returns
    -------
    sympy.Expr, tuple (log_abs, sign), or float / np.ndarray
        - If `t` is `None` or free symbols remain: `sympy.Expr`, or a list of
          them for an array of points.
        - If evaluation is numeric:
            - `log=True`: `(log_abs, sign)` (scalars or arrays).
            - `log=False`: numeric value (scalar or array).

    Raises
    ------
    ValueError
        If the request is invalid, or if the backend's result is known to be
        wrong: cancelled, negative, zero, infinite or nan. The message then
        names `method='auto'`.
    NotImplementedError
        If `order` carries free symbols.

    Notes
    -----

    - The canonical symbols `t` and `u` are imported from `jumufraktiv.symbols`.
    - The symbolic method compiles the derivative with `lambdify` and evaluates
      all points at once. Points outside float64's range are evaluated one by
      one with `.subs().evalf()`.

    Examples
    --------
    >>> # Complete MGF, 2nd derivative, symbolic expression
    >>> expr = mgfDerivative_integer(2, prior, method='symbolic')
    >>> # Evaluate at t = -1.0
    >>> log_abs, sign = mgfDerivative_integer(2, prior, method='symbolic',
    ...                                       t=-1.0, log=True)

    >>> # Incomplete MGF derivative for multiple t and u
    >>> t_vals = np.linspace(-1.0, 1.0, 10)
    >>> u_vals = 2.0
    >>> log_abs, sign = mgfDerivative_integer(1, prior, method='jax',
    ...                                       t=t_vals, u=u_vals, complete=False)
    """
    method = method.lower()
    if method not in {"symbolic", "bell", "jax"}:
        raise ValueError("method must be one of {'symbolic','bell','jax'}.")

    # Applied at every public entry point, not only at `mgfDerivative`. The
    # fractional kernels pass `_intermediate=True` because the order they ask
    # for here is floor(a) + 1, an internal step, not what the caller
    # requested -- see the parameter's description above.
    if not _intermediate:
        _check_request(order, prior, t, u, complete)

    requested_options = set()
    if symbolic_timeout != 600.0:
        requested_options.add("symbolic_timeout")
    if cgf_method != "auto":
        requested_options.add("cgf_method")
    _warn_discarded_options(
        requested_options, "integer", method, "mgfDerivative_integer"
    )

    if t is None and method != "symbolic":
        raise ValueError(f"t must be supplied for method='{method}'.")
    if t is not None and not complete and not _intermediate:
        has_mass = _has_mass_below(prior, u)
        if not np.all(has_mass) or np.any(np.isposinf(u)):
            options = (
                {"symbolic_timeout": symbolic_timeout, "cgf_method": cgf_method}
                if method == "bell"
                else {}
            )
            return _answer_at_truncation_limits(
                functools.partial(
                    mgfDerivative_integer,
                    order,
                    prior,
                    method=method,
                    simplify=simplify,
                    **options,
                ),
                t,
                u,
                has_mass,
                log,
            )

    # ---------------------------------------------------------
    # Symbolic differentiation
    # ---------------------------------------------------------
    if method == "symbolic":
        expr = integerDeriv_symbolic(
            order=order, prior=prior, simplify=simplify, complete=complete
        )

        # If no t provided, return symbolic expression
        if t is None:
            return expr

        # ---- Broadcast t and u to a common shape ----
        t_arr, u_flat = np.asarray(t, dtype=float), None
        if not complete:
            t_arr, u_arr = np.broadcast_arrays(t_arr, np.asarray(u, dtype=float))
            u_flat = u_arr.ravel()
        batch_shape, t_flat = t_arr.shape, t_arr.ravel()
        n_points = t_flat.size

        # ---- Prepare result arrays ----
        results_log_abs = np.full(n_points, -np.inf, dtype=float)
        results_sign = np.ones(n_points, dtype=int)
        # Also store symbolic results if any free symbols remain. The flag is
        # tracked rather than rediscovered: `all(r is None for r in
        # results_expr)` is a Python loop over the whole batch, which the
        # fixed-grid kernel makes (n_nodes x n_points) long, to learn something
        # the loop below already knows.
        results_expr = [None] * n_points
        any_symbolic = False

        # ---- Build substitution dictionaries for each point ----
        subs_list = []
        for idx in range(n_points):
            subs_local = {t_sym: t_flat[idx]}
            if not complete:
                subs_local[u_sym] = u_flat[idx]
            subs_list.append(subs_local)

        # ---- Fast path: compile once, evaluate the whole batch -----------
        #
        # The fixed-grid kernel hands this function an (n_nodes x n_points)
        # array of shifted points, so `expr.subs(...).evalf()` taken one point
        # at a time dominates the `scipy` fractional route. `lambdify` compiles
        # the derivative to a NumPy function evaluated on the whole array at
        # once instead.
        #
        # It works in float64, so it cannot represent `M^(301)`; the exact path
        # below still runs, but only for the elements where float64 overflowed,
        # underflowed, or produced a NaN. Each of those takes about 2 ms in SymPy,
        # so a caller that asks for many of them pays for it. The fast path may
        # only skip work, never change an answer.
        pending = list(range(n_points))
        symbols_left = expr.free_symbols - ({t_sym} if complete else {t_sym, u_sym})

        # Before evaluating, ask whether the evaluation can mean anything.
        # `_intermediate` calls come from the fractional kernels, which ask for
        # many nodes of a derivative whose individual values are not the
        # caller's answer.
        if not symbols_left and n_points and not _intermediate:
            _check_cancellation(expr, t_flat, order, prior, method, u_flat)

        if not symbols_left and n_points:
            arg_symbols = (t_sym,) if complete else (t_sym, u_sym)
            # Probe with the caller's own first point, which is in domain by
            # construction. An expression may compile to something that raises,
            # and the only way to find that out is to call it.
            first = (t_flat[:1],) if complete else (t_flat[:1], u_flat[:1])
            compiled = cached_lambdify(expr, arg_symbols, probe=first)
            values = None
            if compiled is not None:
                with np.errstate(all="ignore"):
                    raw = compiled(t_flat) if complete else compiled(t_flat, u_flat)
                values = np.asarray(raw, dtype=float).reshape(n_points)

            if values is not None:
                exact = ~np.isfinite(values) | (np.abs(values) < 1e-300)
                finite = ~exact
                with np.errstate(divide="ignore"):
                    results_log_abs[finite] = np.log(np.abs(values[finite]))
                results_sign[finite] = np.where(values[finite] >= 0, 1, -1)
                # A value that underflowed to zero is not necessarily zero, and
                # one that overflowed to inf is not necessarily infinite. Only
                # those go on to the exact path.
                pending = list(np.flatnonzero(exact))

        # ---- Exact path: whatever float64 could not represent -------------
        for idx in pending:
            val_expr = expr.subs(subs_list[idx])
            if val_expr.free_symbols:
                # If any free symbols remain, we keep the expression
                results_expr[idx] = val_expr
                any_symbolic = True
            else:
                results_log_abs[idx], results_sign[idx] = _log_abs_and_sign(
                    val_expr.evalf()
                )

        if any_symbolic:
            # The derivative itself, whatever `log` says: the log principle
            # governs numeric results.
            derivatives = [
                results_sign[idx] * np.exp(results_log_abs[idx])
                if results_expr[idx] is None
                else results_expr[idx]
                for idx in range(n_points)
            ]
            return derivatives[0] if batch_shape == () else derivatives

        log_abs = results_log_abs.reshape(batch_shape)
        sign = results_sign.reshape(batch_shape)

    elif method == "bell":
        # At order 0, and for a CGF differentiated by JAX, `bell` uses the
        # compiled functions. Otherwise it widens the digits of the expression.
        if order == 0 or cgf_method not in ("auto", "symbolic"):
            _check_compiled_cancellation(order, prior, method, t, u)
        log_abs, sign = integerDeriv_numeric_bell(
            prior=prior,
            t=t,
            order=order,
            symbolic_timeout=symbolic_timeout,
            cgf_mode=cgf_method,
            complete=complete,
            u=u,
        )

    else:
        _check_compiled_cancellation(order, prior, method, t, u)
        log_abs, sign = integerDeriv_numeric_jax(
            prior=prior,
            t=t,
            order=order,
            complete=complete,
            u=u,
        )

    # A single node of a fractional kernel may underflow harmlessly, so the
    # kernels judge these values themselves.
    if not _intermediate:
        _check_result_is_possible(log_abs, sign, order, prior, t, method)
    return _in_requested_scale(log_abs, sign, log)


def mgfDerivative_fractional(
    order: float,
    prior,
    method: str = "scipy",
    t: float | np.ndarray | list | None = None,
    simplify: bool = False,
    complete: bool = True,
    log: bool = True,
    integer_method: str = "symbolic",
    u: float | np.ndarray | list | None = None,
    **kwargs,
):
    """
    Unified interface for fractional derivatives of the MGF.

    This function respects the **symbol-numeric principle**: the return type
    depends only on whether unresolved symbols remain.

    - If `method='symbolic'` and `t` is `None` or the expression still contains
      free symbols, a symbolic expression is returned.

    - If `t` is numeric (scalar or array), the derivative is evaluated numerically
      using either `scipy` or `mpmath` backend.

    The function supports **tuple-vectorisation**: `t` and `u` (for incomplete MGF)
    are broadcast to a common shape, and the derivative is evaluated for all
    points simultaneously.

    Parameters
    ----------
    order : float
        Fractional order (positive).
    prior : MGFPrior
        Prior object providing symbolic and/or backend MGF/PDF representations.
    method : {'scipy', 'mpmath', 'symbolic'}, default 'scipy'
        Computation backend:

        - `'scipy'`: uses the fixed-grid kernel in
          `numeric_fractionalDeriv_grid`.

        - `'mpmath'`: uses `mpmath.quad` (high precision).
        - `'symbolic'`: returns a symbolic expression (may be slow).
    t : float or array-like, optional
        Evaluation point(s) for the canonical variable `t`. Required for numeric
        methods.
    simplify : bool, default False
        If True, simplify the symbolic expression (method='symbolic' only).
    complete : bool, default True
        If True, differentiate the complete MGF (`prior.mgf_sym`).
        If False, differentiate the incomplete MGF (`prior.imgf_sym`).
    log : bool, default True
        If True, numeric output is `(log_abs, sign)` where `log_abs` is the
        natural logarithm of the absolute derivative and `sign` is ±1.
        If False, return the ordinary derivative as a float. A symbolic result
        is the derivative itself in both cases.
    integer_method : str, default 'symbolic'
        Method for integer derivatives inside the fractional integrator:
        `'symbolic'`, `'bell'`, or `'jax'`. Spelled the same way here as in
        `mgfDerivative`.
    u : float or array-like, optional
        Truncation point(s) for the incomplete MGF (used when `complete=False`).
        If array-like, it is broadcast with `t` to form a batch of evaluation
        points `(t, u)`.
    **kwargs : additional keyword arguments passed to the underlying backend.
        Only the names in `BACKEND_OPTIONS` are accepted; anything else raises
        `TypeError` naming it. For `'scipy'`: `tol`. For `'mpmath'`: `dps`,
        `use_tan`. For `'symbolic'`: `timeout_seconds`. An option that only
        another backend reads has no effect and gives a `UserWarning`.

    Returns
    -------
    sympy.Expr, tuple (log_abs, sign), or float / np.ndarray
        - If `method='symbolic'` and `t` is `None` or free symbols remain:
          `sympy.Expr`.

        - If numeric evaluation:
            - `log=True`: `(log_abs, sign)` (scalars or arrays).
            - `log=False`: numeric value (scalar or array).

    Raises
    ------
    ValueError
        If the request is invalid, if a numeric method is given no `t`, or if
        the backend's result is known to be wrong: cancelled, negative, zero,
        infinite or nan. The message then names `method='auto'`.
    NotImplementedError
        If `method='symbolic'` and SymPy finds no closed form.

    Notes
    -----

    - The canonical symbols `t` and `u` are imported from `jumufraktiv.symbols`.
    - For the symbolic path, when `t` is an array, each element is evaluated
      individually using `.subs().evalf()` to preserve accuracy (mpmath).

    - The `scipy` backend uses a fixed-grid trapezoid rule on the `z = e^u`
      substitution, with the range derived from `gamma = floor(order)+1-order`;
      the `mpmath` backend uses `tanh-sinh` quadrature at arbitrary precision.

    - A tuning option the selected backend does not read is accepted and
      warned about rather than refused, since the same option may be valid for
      a sibling backend. See `ROUTE_OPTIONS` for which backend reads what.

    Examples
    --------
    >>> # Fractional derivative of order 1.5 at t = -1.0 (scipy)
    >>> log_abs, sign = mgfDerivative_fractional(1.5, prior, method='scipy',
    ...                                          t=-1.0, log=True)

    >>> # Vectorised evaluation at multiple t values
    >>> t_vals = np.linspace(-2.0, 0.0, 10)
    >>> log_abs, sign = mgfDerivative_fractional(1.5, prior, method='scipy',
    ...                                          t=t_vals, log=True)

    >>> # Incomplete MGF derivative (complete=False)
    >>> log_abs, sign = mgfDerivative_fractional(1.5, prior, method='scipy',
    ...                                          t=-1.0, u=2.0, complete=False)

    >>> # High precision, at a cost of about a second per point
    >>> log_abs, sign = mgfDerivative_fractional(1.5, prior, method='mpmath',
    ...                                          t=-1.0, dps=30)
    >>> print(f"{log_abs:.12f}")
    -1.453832084236

    >>> # Symbolic fractional derivative, which warns that it can be slow
    >>> expr = mgfDerivative_fractional(1.5, prior, method='symbolic')
    """
    _reject_unknown_options(kwargs, "mgfDerivative_fractional")
    method = method.lower()

    # Applied at every public entry point, not only at `mgfDerivative`. They are
    # idempotent, so the extra call when dispatched from there costs nothing.
    _check_request(order, prior, t, u, complete)

    requested_options = set(kwargs)
    if integer_method != "symbolic":
        requested_options.add("integer_method")
    _warn_discarded_options(
        requested_options, "fractional", method, "mgfDerivative_fractional"
    )
    if ("fractional", method) not in ROUTE_OPTIONS:
        raise ValueError(
            f"Unknown method: '{method}'. Choose 'scipy', 'mpmath', or 'symbolic'."
        )
    kwargs = {
        name: value
        for name, value in kwargs.items()
        if name in ROUTE_OPTIONS[("fractional", method)]
    }

    # ---- Numeric paths require t ----
    if t is None and method != "symbolic":
        raise ValueError(
            f"For method '{method}', t must be provided. Only the symbolic "
            f"backend can return an expression in t: pass method='symbolic', "
            f"which finds a closed form for some priors."
        )
    if t is not None and not complete:
        has_mass = _has_mass_below(prior, u)
        if not np.all(has_mass) or np.any(np.isposinf(u)):
            if "integer_method" in ROUTE_OPTIONS[("fractional", method)]:
                kwargs["integer_method"] = integer_method
            return _answer_at_truncation_limits(
                functools.partial(
                    mgfDerivative_fractional,
                    order,
                    prior,
                    method=method,
                    simplify=simplify,
                    **kwargs,
                ),
                t,
                u,
                has_mass,
                log,
            )

    # ---- Symbolic path ----
    if method == "symbolic":
        warnings.warn(
            "Symbolic fractional derivatives can be very slow. "
            "Consider 'scipy' or 'mpmath' instead.",
            UserWarning,
            stacklevel=2,
        )
        from jumufraktiv.symbolic_fractionalDeriv import fractionalDeriv_symbolic

        expr = fractionalDeriv_symbolic(
            order=order, prior=prior, simplify=simplify, complete=complete, **kwargs
        )

        # If t is not provided, return symbolic expression
        if t is None:
            return expr

        # ---- Broadcast t and u to common shape ----
        t_arr = np.asarray(t, dtype=float)
        u_arr = None
        if not complete:
            t_arr, u_arr = np.broadcast_arrays(t_arr, np.asarray(u, dtype=float))
        log_abs = np.full(t_arr.shape, -np.inf)
        sign = np.ones(t_arr.shape, dtype=int)

        for idx in np.ndindex(t_arr.shape):
            point = {t_sym: t_arr[idx]}
            if not complete:
                point[u_sym] = u_arr[idx]
            expr_sub = expr.subs(point)
            # If free symbols remain, we cannot proceed for vector input
            if expr_sub.free_symbols:
                if t_arr.size > 1:
                    raise ValueError(
                        f"Symbolic expression still has free symbols at point "
                        f"{idx}: {expr_sub.free_symbols}. "
                        "Cannot vectorize symbolic evaluation."
                    )
                # Scalar input: return expression
                return expr_sub
            log_abs[idx], sign[idx] = _log_abs_and_sign(expr_sub.evalf())

    # ---- scipy ----
    elif method == "scipy":
        # The same fixed-grid kernel `mgfDerivative` uses. Both public entry
        # points must reach one implementation, or the answer would depend on
        # which of them the caller happened to reach for.
        from jumufraktiv.numeric_fractionalDeriv_grid import fractionalDeriv_grid

        # Only this route truncates the t = 0 tail; `mpmath` below is exact
        # there, so the check sits inside the branch rather than above it.
        _check_fractional_kernel_at_origin(order, prior, t, "scipy")

        log_abs, sign = fractionalDeriv_grid(
            order=order,
            prior=prior,
            t_points=t,
            u_points=u,
            complete=complete,
            integer_method=integer_method,
            log=True,
            **kwargs,
        )

    # ---- mpmath ----
    else:
        from jumufraktiv.numeric_fractionalDeriv_mpmath import (
            fractionalDeriv_numeric_mpmath,
        )

        # Only the removable-singularity case: this route's precision absorbs
        # a divergent E[Theta^(n+1)], and stays exact to ~1e-16 where the
        # fixed grid loses the tail.
        _check_fractional_kernel_at_origin(order, prior, t, "mpmath")

        log_abs, sign = fractionalDeriv_numeric_mpmath(
            order=order,
            prior=prior,
            t=t,
            method=integer_method,
            simplify=simplify,
            return_log=True,
            complete=complete,
            u=u,
            **kwargs,
        )

    _check_result_is_possible(log_abs, sign, order, prior, t, method)
    return _in_requested_scale(log_abs, sign, log)


#: How many significant digits a differentiated-MGF evaluation must retain to
#: be reported rather than refused. float64 carries about 16, and the
#: cancellation ratio says how many were lost, so this is a floor on
#: ``16 − log10(ratio)``.
#:
#: Set to match the 1e-8 line the package's own 240-case backend comparison
#: used to define an unacceptable result. Measured against Uniform(0.5, 2) at
#: ``t = −1`` with the exact value from mpmath at 80 digits, the predicted
#: surviving digits track the observed error closely enough to place the
#: threshold between two orders rather than inside the uncertainty of one:
#: order 12 retains 9.0 digits and errs by 2.2e-10; order 16 retains 5.4 and
#: errs by 2.0e-06; order 20 retains 1.5 and errs by 1.8e-02.
_MIN_SIGNIFICANT_DIGITS = 8.0

#: What float64 starts with.
_FLOAT64_DIGITS = 16.0


def _term_values(expr, t_values, u_values=None):
    """Evaluate each term of a differentiated MGF separately.

    Parameters
    ----------
    expr : sympy.Expr
        The differentiated MGF.
    t_values : numpy.ndarray, shape (n_points,)
        Evaluation points.
    u_values : numpy.ndarray, shape (n_points,), optional
        Truncation points, for a differentiated incomplete MGF.

    Returns
    -------
    numpy.ndarray or None
        Shape ``(n_terms, n_points)``. `None` where the terms cannot be measured
        (other free symbols, or no compiled form) and where there is one term
        and so nothing to cancel. Terms outside float64's range come back as
        ``inf``, ``nan`` or 0.
    """
    from jumufraktiv.symbolic_cache import cached_term_values

    # Probe with the caller's own first point, which is in domain by
    # construction, for the same reason the evaluation path does.
    args = (t_sym,) if u_values is None else (t_sym, u_sym)
    points = (t_values,) if u_values is None else (t_values, u_values)
    compiled = cached_term_values(expr, args, probe=tuple(p[:1] for p in points))
    if compiled is None:
        return None
    with np.errstate(all="ignore"):
        # A term free of `args` comes back as a scalar however many points were
        # asked for, so each is broadcast to the batch before stacking.
        return np.stack(
            [
                np.broadcast_to(np.asarray(term, dtype=float), t_values.shape)
                for term in compiled(*points)
            ]
        )


def _check_cancellation(expr, t_values, order, prior, method, u_values=None) -> None:
    """
    Refuse a differentiated-MGF value that has cancelled away its own digits.

    Parameters
    ----------
    expr : sympy.Expr
        The differentiated MGF about to be evaluated.
    t_values : numpy.ndarray
        The evaluation points, already flattened.
    order : int
        Derivative order, quoted in the message.
    prior : MGFPrior
        Prior, quoted in the message.
    method : str
        The route being served, quoted in the message.
    u_values : numpy.ndarray, optional
        The truncation points, for the incomplete MGF.

    Raises
    ------
    ValueError
        If fewer than :data:`_MIN_SIGNIFICANT_DIGITS` are predicted to survive
        at any evaluation point.

    Notes
    -----
    Differentiating an MGF whose CGF has terms of alternating sign produces a
    sum whose leading digits cancel. The coefficients are stored as float64, so
    evaluating this expression at a higher precision does not recover them; the
    Bell and mpmath backends widen the coefficients before differentiating, and
    do. Against Uniform(0.5, 2) at ``t = −1`` and order 30
    this route returns ``3.60e+16`` where the value is ``6.67e+06``.

    The diagnostic is ``Σ|term| / |Σ term|``, and it is predictive rather than
    indicative: across orders 6 to 30 the digits it says will survive match the
    error actually observed to within about half a digit.

    It is also narrow. A prior whose CGF has one-signed derivatives cannot
    cancel at all, and gamma's ratio is exactly 1.0 at every order tested — so
    this never fires for the priors where the fast symbolic route is the right
    choice.

    Refusing rather than warning follows the same reasoning as the negative
    evidence check in ``MGFDerivative._store_result``: a number this wrong is
    not an answer, and a warning would be filtered while the value flowed on
    into a posterior. An explicit ``method=`` is never silently replaced, so
    the message names the route that works instead.
    """
    if t_values.size == 0:
        return

    values = _term_values(expr, t_values, u_values)
    if values is None:
        return

    # Terms that overflow or all underflow are taken from SymPy and divided by
    # the largest, which leaves the ratio below unchanged. A point is scored on
    # its own terms, so one that cannot be scored does not excuse the others.
    finite = np.all(np.isfinite(values), axis=0)
    unrepresented = np.flatnonzero(~finite | np.all(np.abs(values) < 1e-290, axis=0))
    if unrepresented.size:
        terms = sp.expand(expr).as_ordered_terms()
        for column in unrepresented:
            point = {t_sym: t_values[column]}
            if u_values is not None:
                point[u_sym] = u_values[column]
            exact = [term.subs(point).evalf() for term in terms]
            largest = sp.Max(*[sp.Abs(term) for term in exact])
            if largest.is_finite and largest > 0:
                values[:, column] = [float(term / largest) for term in exact]
            else:
                values[:, column] = 0.0  # singular here, or identically zero

    totals = values.sum(axis=0)
    magnitudes = np.abs(values).sum(axis=0)

    # A total of exactly zero against terms that are not all zero is *complete*
    # cancellation -- every significant digit gone -- and it is the worst case
    # this guard exists for rather than one to wave through. The true value
    # cannot be zero: `D^a M(t) = E[theta^a e^{t theta}]` is strictly positive
    # because `theta > 0`, so a computed zero here is arithmetic, not an answer.
    #
    # Both halves matter. Skipping when *every* point cancels would disable the
    # check exactly where it is most needed, and scoring only the surviving
    # points would mark the cancelled ones as perfectly conditioned -- worse,
    # because a mixed batch would then pass on the strength of its good points.
    all_terms_zero = magnitudes == 0.0
    cancelled = (totals == 0.0) & ~all_terms_zero
    live = (totals != 0.0) & ~all_terms_zero

    ratios = np.ones_like(totals, dtype=float)
    ratios[live] = magnitudes[live] / np.abs(totals[live])
    ratios[cancelled] = np.inf

    with np.errstate(divide="ignore"):
        digits_left = _FLOAT64_DIGITS - np.log10(np.maximum(ratios, 1.0))

    worst = int(np.argmin(digits_left))
    if digits_left[worst] >= _MIN_SIGNIFICANT_DIGITS:
        return

    name = getattr(prior, "name", "this prior")
    if np.isinf(ratios[worst]):
        extent = (
            "its MGF gives a sum that cancels to exactly zero, so no "
            "significant digit survives at all -- and the true value cannot be "
            "zero, since D^a M(t) = E[theta^a e^(t theta)] is strictly positive"
        )
    else:
        extent = (
            f"its MGF gives a sum whose terms cancel by a factor of "
            f"{ratios[worst]:.3g}, leaving about {digits_left[worst]:.1f} of "
            f"float64's {_FLOAT64_DIGITS:.0f} significant digits, below the "
            f"{_MIN_SIGNIFICANT_DIGITS:.0f} this route will report"
        )

    raise ValueError(
        f"method='{method}' cannot compute the order-{order} derivative for "
        f"prior '{name}' at t = {float(t_values[worst]):.6g}: differentiating "
        f"{extent}. Against Uniform(0.5, 2) at t = -1 and order "
        f"30 this route returns 3.60e+16 where the value is 6.67e+06. Use "
        f"method='auto', which computes E[Theta^a e^(t Theta)] directly from "
        f"the density; its integrand is positive and cannot cancel, and it is "
        f"exact to ~7e-15 at the same orders. A prior whose CGF has one-signed "
        f"derivatives, such as gamma, never reaches this check."
    )


def _kernel_derivative_at_origin(order, prior):
    """
    Evaluate ``M^{(n+1)}(0)``, the quantity both fractional kernels need.

    Parameters
    ----------
    order : float
        Derivative order; ``n = floor(order)``.
    prior : MGFPrior
        Prior, read for its MGF expression.

    Returns
    -------
    float or None
        ``M^{(n+1)}(0)``; ``nan`` if the expression exists but cannot be
        evaluated there; ``None`` if the prior has no symbolic MGF at all,
        which is a different situation and must not be reported as one.

    Notes
    -----
    Three outcomes rather than two, because they mean different things and the
    routes survive them differently.

    ``inf`` is a genuine divergence — at the origin ``M^{(k)}(0) = E[Θ^k]``, so
    a heavy-tailed prior has none past its bound. ``nan`` is a removable
    singularity in the *expression*: the uniform MGF carries ``t`` in a
    denominator, so ``(e^{bt} − e^{at})/(t(b−a))`` differentiates to something
    that reads 0/0 at zero even though the function is perfectly finite.

    ``None`` is neither. A prior built from ``mgf_backend``/``pdf_backend``
    carries no expression to differentiate, and neither does a posterior that
    ``to_prior_object`` makes from such a prior. Those cannot use a
    differentiating route at all, at any ``t``, and saying so is that route's
    job — blaming a singularity in an expression the prior does not have would
    send the caller looking for the wrong thing.
    """
    n_plus_1 = math.floor(float(order)) + 1
    expr = getattr(prior, "mgf_sym_out", None) or getattr(prior, "mgf_sym", None)
    if expr is None:
        return None

    from jumufraktiv.symbolic_cache import cached_diff

    try:
        value = complex(cached_diff(expr, t_sym, n_plus_1).subs({t_sym: 0.0}).evalf())
    except (TypeError, ValueError, ZeroDivisionError):
        return float("nan")
    if abs(value.imag) > 1e-12 * max(1.0, abs(value.real)):
        return float("nan")
    return value.real


def _check_fractional_kernel_at_origin(order, prior, t, method) -> None:
    """
    Reject a fractional route at ``t = 0`` when the kernel it needs diverges.

    Parameters
    ----------
    order : float or sympy.Basic
        Derivative order. Symbolic orders are not checked.
    prior : MGFPrior
        Prior whose MGF the kernel differentiates.
    t : float, array-like or None
        Evaluation point(s). Only ``t = 0`` is checked.
    method : {'scipy', 'mpmath'}
        Which route is being served. They survive the two failure modes
        differently, so the check is not the same for both.

    Raises
    ------
    ValueError
        If ``t`` includes 0 and ``M^{(n+1)}(0)`` is not finite in a way this
        route cannot absorb.

    Notes
    -----
    This is narrower than :func:`check_integral_exists` and does not replace
    it. That one rejects an order whose moment does not exist, so no route can
    serve it. This one rejects an order whose moment exists and which *this*
    route cannot compute.

    Both fractional kernels integrate ``M^{(n+1)}`` against the
    fractional-integral weight, so both need that derivative at the evaluation
    point. Two things go wrong at the origin, and they are separable:

    - ``M^{(n+1)}(0) = E[Θ^{n+1}]`` is **infinite** for a heavy-tailed prior
      once ``n+1`` reaches its bound. The fixed grid then has a polynomial tail
      it cannot sum: against Pareto(α=3) it is right to 5e-15 at order 1.95,
      where ``n+1 = 2``, and at order 2.011, where ``n+1 = 3``, its own check
      refuses the result after 16 s. ``mpmath`` carries enough precision to
      absorb this one and stays exact to ~1e-16, so it is not refused for it.

    - ``M^{(n+1)}(0)`` is **nan** when the MGF has a removable singularity at
      the origin, as the uniform prior's does. Both kernels then refuse as well,
      ``mpmath`` after 4 s and with a message about convergence.

    Refusing here is immediate and names the cause.

    ``method='auto'`` is unaffected by either, because the expectation route
    integrates ``θ^a p(θ)`` and never touches the MGF. It is exact to ~1e-16
    in every case above, which is what the error message points at.
    """
    if t is None or isinstance(order, sp.Basic):
        return
    if not np.any(np.asarray(t, dtype=float) == 0.0):
        return

    value = _kernel_derivative_at_origin(order, prior)
    if value is None:
        # No symbolic MGF to differentiate -- a backend-built prior, or a
        # posterior made from one. It cannot use this route at any `t`, so
        # the route's own failure is the accurate report and this guard has
        # nothing to add.
        return
    if np.isfinite(value):
        return

    name = getattr(prior, "name", "this prior")
    n_plus_1 = math.floor(float(order)) + 1

    if np.isnan(value):
        raise ValueError(
            f"method='{method}' cannot be evaluated at t = 0 for prior "
            f"'{name}': the fractional kernel needs the derivative "
            f"M^({n_plus_1})(0), and this prior's MGF has a removable "
            f"singularity at the origin, so that expression reads 0/0 there "
            f"even though the value is finite. Use method='auto', which "
            f"computes E[Theta^a] directly and never touches the MGF. Away from "
            f"t = 0 this route is "
            f"unaffected."
        )

    # Infinite rather than nan: a genuine divergence of E[Theta^(n+1)].
    # `mpmath` absorbs this -- measured exact to 1.4e-16 against Pareto(alpha=3)
    # at order 2.97 -- so it is not refused.
    if method == "mpmath":
        return

    limit = float(getattr(prior, "max_finite_moment", np.inf))
    raise ValueError(
        f"method='{method}' cannot be trusted at t = 0 for prior '{name}' at "
        f"order {float(order)}: the fractional kernel needs M^({n_plus_1})(0) "
        f"= E[Theta^{n_plus_1}], which diverges because this prior's moments "
        f"are finite only below {limit}. The order itself is admissible -- "
        f"E[Theta^{float(order)}] exists -- but this route cannot reach it. Use "
        f"method='auto', which supplies the tail analytically, or "
        f"method='mpmath', which carries the precision to integrate it; both "
        f"are exact to ~1e-16 here. Away from t = 0 this route is unaffected."
    )


# No `prior` argument, deliberately: which backend serves an order is a
# property of the order and the requested method alone. A `prior` parameter was
# accepted here and never read, left over from when the choice between
# differentiating and taking the expectation was to be made at this point. That
# choice is made in `mgfDerivative`, where the evaluation point is known — see
# the comment on the `auto` branch below.
def resolve_backend(
    order,
    method: str = "auto",
    integer_method: str = "symbolic",
    int_tol: float = 1e-12,
):
    """Classify a derivative order and settle which backend will serve it.

    This is the single place where the backend matrix is encoded.
    :func:`mgfDerivative` calls it to dispatch, and callers that need
    to know *how* a request will be served — before serving it — call it for
    that answer rather than re-deriving the rules.

    Parameters
    ----------
    order : float, int or sympy.Basic
        Derivative order. Must be scalar; array-like orders are resolved
        element by element.
    method : str, optional
        Requested backend, or ``'auto'`` to choose one.
    integer_method : str, optional
        Backend used for the integer derivatives taken *inside* a fractional
        computation. Ignored for integer and symbolic orders.
    int_tol : float, optional
        An order counts as an integer when it lies within ``int_tol`` of one.

    Returns
    -------
    order_type : {'symbolic', 'integer', 'fractional'}
        Which row of the backend matrix applies.
    method : str
        The resolved backend, with ``'auto'`` settled and any reinterpretation
        applied.
    integer_method : str
        The resolved inner integer backend.

    Raises
    ------
    ValueError
        If ``method`` or ``integer_method`` is not valid for ``order_type``.

    Notes
    -----
    Requesting ``'bell'`` or ``'jax'`` for a fractional order is not an error:
    neither can take a fractional derivative, so the argument is reinterpreted
    as ``integer_method`` and the fractional backend falls back to ``'scipy'``.
    A warning records that the argument was not used as written.

    Examples
    --------
    >>> resolve_backend(2, 'auto')
    ('integer', 'symbolic', 'symbolic')
    >>> resolve_backend(1.5, 'auto')
    ('fractional', 'scipy', 'symbolic')
    >>> resolve_backend(1.5, 'scipy', integer_method='bell')
    ('fractional', 'scipy', 'bell')

    Backend names are matched case-insensitively and returned canonicalised,
    so callers may compare the result directly:

    >>> resolve_backend(2, 'SYMBOLIC')
    ('integer', 'symbolic', 'symbolic')
    """
    # Canonicalise before anything else. The backends match method names
    # case-insensitively, so 'SYMBOLIC' is a legal spelling; a caller comparing
    # the *returned* name against a lowercase literal would otherwise silently
    # take the wrong branch.
    method = method.lower()
    integer_method = integer_method.lower()

    # ---- Determine order type ----
    if isinstance(order, sp.Basic):
        order_type = "symbolic"
    elif abs(order - round(order)) < int_tol:
        order_type = "integer"
    else:
        order_type = "fractional"

    # ---- Resolve 'auto' ----
    #
    # `auto` chooses a DIFFERENTIATING backend here, because this function
    # decides the derivative's *representation* as well as how it is evaluated.
    # Only the symbolic backend can build a representation before an evaluation
    # point is known, and `MGFDerivative` branches on that to offer
    # `post_density(theta)`, `post_mgf`, `post_cdf(u)` and sequential updating
    # symbolically. Sending `auto` straight to the expectation route from here
    # would leave `_deriv_is_symbolic` permanently False and take all of that
    # away, without any number changing to show it.
    #
    # The expectation route is preferred at the point of NUMERIC EVALUATION
    # instead, in `mgfDerivative` below, where `t` is known. That gets the
    # accuracy without giving up the representation.
    if method == "auto":
        method = "scipy" if order_type == "fractional" else "symbolic"

    # ---- Validate against the row ----
    if order_type == "symbolic":
        if method != "symbolic":
            raise ValueError(
                f"Invalid method '{method}' for symbolic order. "
                "Only 'symbolic' is allowed."
            )

    elif order_type == "integer":
        valid_int_methods = {"symbolic", "bell", "jax", "expectation"}
        if method not in valid_int_methods:
            raise ValueError(
                f"Invalid method '{method}' for integer order. "
                f"Choose from {valid_int_methods}."
            )

    else:
        valid_frac_methods = {"scipy", "mpmath", "symbolic", "expectation"}
        if method in {"jax", "bell"}:
            warnings.warn(
                f"Method '{method}' cannot take a fractional derivative. "
                f"Interpreting it as integer_method='{method}' and using the "
                f"default fractional method 'scipy'. Pass integer_method="
                f"'{method}' explicitly to silence this warning.",
                UserWarning,
                stacklevel=2,
            )
            integer_method = method
            method = "scipy"
        elif method not in valid_frac_methods:
            raise ValueError(
                f"Invalid method '{method}' for fractional order. "
                f"Choose from {valid_frac_methods}."
            )

        valid_int_methods = {"symbolic", "jax", "bell"}
        if integer_method not in valid_int_methods:
            raise ValueError(
                f"Invalid integer_method '{integer_method}'. "
                f"Choose from {valid_int_methods}."
            )

    return order_type, method, integer_method


def _array_orders_can_batch(order_arr, t_arr, u_arr, *, complete, method, prior):
    """Whether a whole array of orders can go to the expectation route at once.

    Parameters
    ----------
    order_arr, t_arr : numpy.ndarray
        The request, already broadcast to a common shape.
    u_arr : numpy.ndarray or None
        Truncation points, or `None` when `complete` is True, in which case
        the caller has none to give.
    complete : bool
        Whether the complete MGF is being differentiated.
    method : str
        The backend as the caller spelled it, before resolution.
    prior : MGFPrior or None
        Consulted only for whether it supplies a density.

    Returns
    -------
    bool
        True if one batched call serves the whole array.

    Notes
    -----
    A predicate rather than an inline condition because it is the part worth
    testing on its own. The batch itself raises before it can be observed: the
    call site passes ``np.asarray(t_arr, dtype=float)``, and an argument
    expression is evaluated before the function it is being passed to, so a
    symbolic ``t`` fails without the batched route ever being entered. A test
    watching for that route could not tell a declined request from a request
    that failed on its way in -- which is what the first attempt at one did,
    passing equally with and without this guard.

    Every element must be a *number*, and ``is not None`` is not that test. A
    SymPy ``Symbol`` for ``t`` is not None, and admitting it here would make
    this fast path a new way to reach a failure that already exists: a
    symbolic ``t`` is unsupported package-wide, a scalar order raising
    identically, since ``t=None`` rather than a free symbol is how a symbolic
    result is requested.
    """

    def is_number(value):
        return value is not None and not isinstance(value, sp.Basic)

    requested = method.lower() if isinstance(method, str) else method
    if requested not in ("auto", "expectation"):
        return False
    if prior is None or not expectation_is_available(prior):
        return False
    if any(isinstance(o, sp.Basic) for o in order_arr.flat):
        return False
    if not all(is_number(tt) for tt in t_arr.flat):
        return False
    return complete or all(is_number(uu) for uu in u_arr.flat)


def mgfDerivative(
    order: float | np.ndarray | list | sp.Basic,
    prior,
    method: str = "auto",
    t: float | np.ndarray | list | None = None,
    simplify: bool = False,
    complete: bool = True,
    log: bool = True,
    integer_method: str = "symbolic",
    int_tol: float = 1e-12,
    u: float | np.ndarray | list | None = None,
    **kwargs,
):
    """
    Unified wrapper for integer or fractional derivatives of the MGF.

    This function respects the **symbol-numeric principle**: the return type
    depends only on whether unresolved symbols remain.

    - If `t` is `None` or the expression still has free symbols, a symbolic
      expression is returned. An `order` that carries free symbols raises
      `NotImplementedError`.

    - If `order`, `t`, and `u` (if applicable) are fully numeric, the derivative
      is evaluated numerically using the selected backend.

    The function supports **tuple-vectorisation**: if `t` or `u` are array-like,
    they are broadcast to a common shape and the derivative is evaluated for
    all points simultaneously.

    If `order` is array-like, the results are returned in the shape of the
    broadcast request. An `order` of shape ``(2, 3)`` against a scalar `t`
    returns arrays of shape ``(2, 3)``; an `order` of shape ``(3,)`` against a
    `t` of shape ``(3,)`` pairs them elementwise and returns shape ``(3,)``.

    How that is *computed* depends on the route, and the difference is one of
    cost rather than of result. When every element is numeric and the request
    reaches the expectation route — `method='auto'` with a concrete `t`, or
    `method='expectation'` — the whole array is one quadrature, because the
    order enters the integrand only through ``order * log(theta)`` and the
    prior's density does not depend on it.
    Otherwise each element is dispatched independently.

    Elements are not coerced. A fractional order stays fractional, `t` may be
    `None` — in which case an array of expressions is returned, per the
    symbol-numeric principle — and `u` is passed through unchanged.

    Parameters
    ----------
    order : float, array-like, or sympy.Basic
        Derivative order(s). An array is evaluated as one batch on the
        expectation route and element by element otherwise; either way the
        answers are the same and are returned in the broadcast shape.
        A SymPy order must be integer-valued.
    prior : MGFPrior
        Prior object providing symbolic and/or backend MGF/PDF representations.
    method : str, optional
        Derivative backend. For integer orders: `'symbolic'`, `'bell'`, `'jax'`.
        For fractional orders: `'scipy'`, `'mpmath'`, `'symbolic'`. For either:
        `'expectation'`, which integrates `theta^a e^{t theta}` against the
        prior's density. `'auto'`, the default, chooses `'expectation'` when `t`
        is given; without `t` it chooses `'symbolic'`, which serves integer
        orders only.
    t : float or array-like, optional
        Evaluation point(s) for the canonical variable `t`.
    simplify : bool, optional
        If True, simplify symbolic expressions.
    complete : bool, optional
        If True, differentiate the complete MGF (`prior.mgf_sym`).
        If False, differentiate the incomplete MGF (`prior.imgf_sym`).
    log : bool, optional
        If True, numeric outputs return `(log_abs, sign)` where `log_abs` is
        the natural logarithm of the absolute derivative and `sign` is ±1.
        If False, return the ordinary derivative as a float. A symbolic result
        is the derivative itself in both cases.
    integer_method : str, optional
        For fractional orders: method for integer derivatives inside the
        fractional integrator (`'symbolic'`, `'bell'`, `'jax'`).
    int_tol : float, optional
        Tolerance for detecting integer order. If `|order - round(order)| < int_tol`,
        the order is treated as an integer.
    u : float or array-like, optional
        Truncation point(s) for the incomplete MGF (used when `complete=False`).
        If array-like, it is broadcast with `t` to form a batch of evaluation
        points `(t, u)`.
    **kwargs : additional keyword arguments passed to the underlying backend.
        Only the names in `BACKEND_OPTIONS` are accepted; anything else raises
        `TypeError`. For `'expectation'` and `'scipy'`: `tol`. For `'mpmath'`:
        `dps`, `use_tan`. For `'bell'`: `symbolic_timeout`, `cgf_method`. For
        `'symbolic'` at a fractional order: `timeout_seconds`. An option that
        only another backend reads has no effect and gives a `UserWarning`.

    Returns
    -------
    sympy.Expr, tuple (log_abs, sign), or float / np.ndarray
        - If `t` is `None` or free symbols remain: `sympy.Expr`, or — for an
          array-like `order` — an object array of `sympy.Expr` in the shape of
          the request.

        - If numeric evaluation:
            - `log=True`: `(log_abs, sign)` (scalars or arrays).
            - `log=False`: numeric value (scalar or array).

        Array results carry the shape of the broadcast request, not a flattened
        or stacked one.

    Raises
    ------
    ValueError
        If the request is invalid: an order, `t` or `u` that is not a number,
        a `t` at which the MGF diverges, or a fractional order without `t`.
        Also if an explicit backend's result is known to be wrong: cancelled,
        negative, zero, infinite or nan. The message then names
        `method='auto'`.
    NotImplementedError
        If `order` carries free symbols, or if `method='symbolic'` finds no
        closed form for a fractional order.
    TypeError
        If a keyword argument is no backend's option.

    Notes
    -----

    - The canonical symbols `t` and `u` are imported from `jumufraktiv.symbols`.
    - An explicit `method` is never replaced. Differentiating an MGF can cancel
      many digits, as it does for the uniform prior at high order; `'auto'`
      integrates a positive function and cannot.

    Examples
    --------
    >>> # Integer derivative (2nd order) at t = -1.0 using symbolic method
    >>> log_abs, sign = mgfDerivative(2, prior, method='symbolic', t=-1.0, log=True)

    >>> # Fractional derivative (order 1.5) using scipy backend
    >>> log_abs, sign = mgfDerivative(1.5, prior, method='scipy', t=-1.0, log=True)

    >>> # Vectorised over t values (complete MGF)
    >>> t_vals = np.linspace(-1.0, 1.0, 10)
    >>> log_abs, sign = mgfDerivative(1.5, prior, method='scipy', t=t_vals, log=True)

    >>> # Incomplete MGF (complete=False) with vectorised (t, u)
    >>> t_vals = np.linspace(-1.0, 1.0, 5)
    >>> log_abs, sign = mgfDerivative(1.5, prior, t=t_vals, u=2.0, complete=False)
    >>> log_abs.shape
    (5,)

    >>> # Multiple orders at once (array-like order). Fractional orders stay
    >>> # fractional; 1.5 gets the order-1.5 derivative, not the order-1 one.
    >>> orders = np.array([1.0, 1.5, 2.0])
    >>> log_abs, sign = mgfDerivative(orders, prior, method='auto', t=-1.0, log=True)
    >>> print(np.round(log_abs, 6))
    [-1.268511 -1.453832 -1.556193]

    >>> # The shape of the request is the shape of the answer
    >>> orders = np.array([[0.5, 1.5], [1.9, 2.5]])
    >>> log_abs, sign = mgfDerivative(orders, prior, method='auto', t=-2.0, log=True)
    >>> log_abs.shape
    (2, 2)
    """
    # Before anything else, so a misspelled option is refused whether the order
    # is scalar or array-valued, and whether the request ends up symbolic.
    _reject_unknown_options(kwargs, "mgfDerivative")

    # What the caller *set*, captured before the pops below empty `kwargs`.
    # `integer_method` counts only when it differs from the default, or the
    # warning would fire on almost every call to say that a value equal to the
    # default was not used.
    requested_options = set(kwargs)
    if integer_method != "symbolic":
        requested_options.add("integer_method")

    # ---- Dispatch for array-like order ----
    if hasattr(order, "__len__") and not isinstance(order, (str, bytes, sp.Basic)):
        # Each element is dispatched on its own, so this block's only job is to
        # broadcast the request, forward each element unchanged, and reassemble
        # the answers in the caller's shape. No coercion belongs here:
        #
        #   int(o)     would turn a fractional order into a whole one and
        #              return the answer for a different derivative. Not a
        #              rounding question -- at order 2.5 both int() and round()
        #              give 2, which is a different derivative either way.
        #   float(tt)  would reject t=None, so an array order could not produce
        #              a symbolic result, violating the symbol-numeric
        #              principle.
        #   float(uu)  would do the same to the incomplete-MGF truncation
        #              point.
        #
        # `order_arr.shape` is the shape of the whole request once broadcast,
        # so reassembling into it preserves the caller's shape instead of
        # flattening it.
        order_arr = np.asarray(order)
        if complete:
            if u is not None:
                raise ValueError("u must be None when complete=True")
            order_arr, t_arr = np.broadcast_arrays(
                order_arr, np.asarray(t, dtype=object)
            )
            u_flat = [None] * order_arr.size
        else:
            if u is None:
                raise ValueError("u must be provided when complete=False")
            order_arr, t_arr, u_arr = np.broadcast_arrays(
                order_arr, np.asarray(t, dtype=object), np.asarray(u, dtype=object)
            )
            u_flat = list(u_arr.flat)

        batch_shape = order_arr.shape

        # ---- One call for the whole array, where the route allows it -----
        #
        # The expectation route takes the order as a broadcast dimension
        # alongside `t` and `u`, so an array of orders is one quadrature
        # rather than one per element. The orders share one scan of the prior's
        # density and every later call to it: eight orders at one point make 11
        # calls and take 2 ms together, against 74 calls and 12 ms one at a time.
        #
        # No grouping by backend is needed here, contrary to what the shape
        # of the problem suggests. The condition below is the same one
        # `mgfDerivative` applies to a scalar order, and it does not mention
        # the order: with `auto` and a concrete `t`, *every* element takes
        # this route whatever its order type. A mixed integer/fractional
        # array is therefore not a mixed-backend array.
        # `u_arr` exists only on the incomplete branch, so it is passed as
        # `None` otherwise rather than referenced. The inline form this
        # replaced short-circuited on `complete` and never touched it; an
        # argument is always evaluated, which is the difference.
        if _array_orders_can_batch(
            order_arr,
            t_arr,
            None if complete else u_arr,
            complete=complete,
            method=method,
            prior=prior,
        ):
            from jumufraktiv.numeric_expectation import DEFAULT_TOL, expectationDeriv

            orders = np.asarray(order_arr, dtype=float)
            t_values = np.asarray(t_arr, dtype=float)
            u_values = None if complete else np.asarray(u_arr, dtype=float)
            _check_request(orders, prior, t_values, u_values, complete)

            _warn_discarded_options(
                requested_options, None, "expectation", "mgfDerivative"
            )
            return expectationDeriv(
                order=orders,
                prior=prior,
                t=t_values,
                u=u_values,
                complete=complete,
                log=log,
                tol=kwargs.get("tol", DEFAULT_TOL),
            )

        results = [
            mgfDerivative(
                order=o.item() if hasattr(o, "item") else o,
                prior=prior,
                method=method,
                t=tt,
                simplify=simplify,
                complete=complete,
                log=log,
                integer_method=integer_method,
                int_tol=int_tol,
                u=uu,
                **kwargs,
            )
            # strict=True is safe and worth having: all three come from the
            # same `np.broadcast_arrays` call above, so unequal lengths
            # would mean the broadcast itself had gone wrong.
            for o, tt, uu in zip(order_arr.flat, t_arr.flat, u_flat, strict=True)
        ]

        # A symbolic element makes the whole result symbolic: the
        # symbol-numeric principle keys the return type on whether unresolved
        # symbols remain, not on how the request was spelled.
        if any(isinstance(r, sp.Basic) for r in results):
            return np.array(results, dtype=object).reshape(batch_shape)

        if log:
            log_abs = np.array([r[0] for r in results]).reshape(batch_shape)
            sign = np.array([r[1] for r in results]).reshape(batch_shape)
            return log_abs, sign

        return np.array(results).reshape(batch_shape)

    # ---- Continue with scalar order ----
    cgf_method = kwargs.pop("cgf_method", "auto")
    symbolic_timeout = kwargs.pop("symbolic_timeout", 600.0)

    _check_request(order, prior, t, u, complete)

    requested_method = method.lower() if isinstance(method, str) else method
    order_type, method, integer_method = resolve_backend(
        order, method, integer_method, int_tol
    )

    # Dispatch
    #
    # The expectation route is preferred for NUMERIC evaluation whenever the
    # prior supplies a density, which every constructible prior does. The
    # condition is `t is not None`: with no evaluation point the caller is
    # asking for a representation, and only a differentiating backend can
    # produce one, so `auto` must not be diverted then.
    #
    # It is preferred because its integrand, `theta^a e^{t theta} p(theta)`, is
    # positive and so cannot cancel, whereas differentiating an alternating CGF
    # does: the Uniform prior at orders 12-30 with `t` near zero cancels
    # through 25-26 digits, losing the sign as well as the magnitude.
    #
    # Time is no reason to choose otherwise. `method='scipy'` takes about two
    # thirds of the time of this route at a single point of a prior whose
    # differentiated MGF is quick to evaluate, such as gamma (1.1 against
    # 1.6 ms), and more than this route in every other case: 6 against 2 ms for
    # ten such points, and 2 ms or more against 0.6 ms for one point of a
    # uniform or Pareto prior.
    #
    # An explicit `method=` is never diverted -- only `auto` is.
    prefer_expectation = (
        requested_method == "auto"
        and t is not None
        and not (isinstance(order, sp.Basic) and order.free_symbols)
        and prior is not None
        and expectation_is_available(prior)
    )
    if method == "expectation" or prefer_expectation:
        from jumufraktiv.numeric_expectation import DEFAULT_TOL, expectationDeriv

        _warn_discarded_options(
            requested_options, order_type, "expectation", "mgfDerivative"
        )
        return expectationDeriv(
            order=float(order),
            prior=prior,
            t=t,
            u=u,
            complete=complete,
            log=log,
            tol=kwargs.get("tol", DEFAULT_TOL),
        )

    _warn_discarded_options(requested_options, order_type, method, "mgfDerivative")

    # Only the Bell backend reads these, so only it is given them: forwarding
    # them regardless would make `mgfDerivative_integer` re-issue the warning
    # above, naming itself for an option passed to this function.
    bell_options = (
        {"symbolic_timeout": symbolic_timeout, "cgf_method": cgf_method}
        if method == "bell"
        else {}
    )

    if order_type == "symbolic":
        # An order carrying free symbols cannot be served: `sympy.diff` needs a
        # concrete number of times to differentiate. `integerDeriv_symbolic`
        # raises NotImplementedError naming those symbols and saying what to do
        # instead, so nothing may warn here about the quality of a result the
        # caller is not going to receive.
        #
        # An order that is integer-valued but not a Python `int` --
        # `sympy.Integer(2)`, which SymPy arithmetic produces routinely -- is
        # classified as symbolic here and is served normally.
        return mgfDerivative_integer(
            order=order,
            prior=prior,
            method="symbolic",
            t=t,
            simplify=simplify,
            complete=complete,
            log=log,
            u=u,
        )

    elif order_type == "integer":
        # `int(...)` is NOT redundant here, whatever RUF046 says: for a
        # SymPy order `round()` returns a `sympy.Integer`, and
        # `mgfDerivative_integer` needs a Python `int`. Dropping the cast is
        # what stops `sp.Integer(2)` behaving like `2`.
        int_order = int(round(order))  # noqa: RUF046
        return mgfDerivative_integer(
            order=int_order,
            prior=prior,
            method=method,
            t=t,
            simplify=simplify,
            complete=complete,
            log=log,
            u=u,
            **bell_options,
        )

    else:
        # Fractional order. The backend and integer_method were settled, and
        # any 'bell'/'jax' reinterpretation applied, by resolve_backend above.

        # Near-integer orders need no special branch here. As the order
        # approaches an integer from below, gamma -> 0 and the answer is
        # computed as (1/Gamma(gamma)) x (a diverging integral), i.e.
        # 0 x infinity. That has an exact fix rather than an interpolated one
        # -- subtracting a function with the same value at z = 0 and a known
        # weighted integral -- and `numeric_fractionalDeriv_grid` applies it.
        # Interpolating in the order instead is neither exact nor cheaper, and
        # takes its sign from an endpoint.
        #
        # Forwarding only what the route reads keeps the warning above from
        # being re-issued there.
        kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ROUTE_OPTIONS[("fractional", method)]
        }
        return mgfDerivative_fractional(
            order=order,
            prior=prior,
            method=method,
            t=t,
            simplify=simplify,
            complete=complete,
            log=log,
            integer_method=(
                integer_method
                if "integer_method" in ROUTE_OPTIONS[("fractional", method)]
                else "symbolic"
            ),
            u=u,
            **kwargs,
        )
