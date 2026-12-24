"""
numeric_fractionalDeriv_mpmath.py

Numerical computation of Liouville-Caputo fractional derivatives of MGFs
using mpmath.quad (arbitrary precision) with the substitution z = e^u.

The main function fractionalDeriv_numeric_mpmath() derives its integration range
from the decay of the integrand (default). With use_tan=True it uses the
tan-transform method (fractionalDeriv_numeric_mpmath_tan), which maps (-∞,∞) to
(-π/2, π/2).

The formula computed is::

    D^α_{(-∞)+} M(t) = 1/Γ(γ) ∫_{-∞}^{∞} e^{γ u} M^{(n+1)}(t - e^{u}) du,

where n = floor(α), γ = n+1-α.

Arithmetic is performed with the precision given by the `dps` argument. The
caller's own `mpmath.mp.dps` is left alone.
"""

import math
import warnings

import numpy as np
import sympy as sp
from mpmath import exp, gamma, log, mp, mpf, pi, quad, tan

from jumufraktiv.derivativeDispatch import mgfDerivative_integer
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.symbolic_cache import cached_diff, widen_floats
from jumufraktiv.symbols import t as _t_sym
from jumufraktiv.symbols import u as _u_sym

#: Relative error, by the quadrature's own estimate, above which its result is
#: refused.
_MAX_RELATIVE_ERROR = 1e-8


def _relative_quad(integrand, points):
    """Integrate with a tolerance relative to the size of the integrand.

    Parameters
    ----------
    integrand : callable
        Function of one ``mpf``.
    points : list of mpf
        Endpoints and interior break points, increasing.

    Returns
    -------
    mpf

    Raises
    ------
    RuntimeError
        If the estimated relative error exceeds :data:`_MAX_RELATIVE_ERROR`.

    Notes
    -----
    :func:`mpmath.quad` stops at an absolute error of about ``10**-dps``, so an
    integrand that is itself that small would be accepted at its first, coarse
    estimate. Dividing by the largest of a few probed values prevents this.
    """
    low, high = points[0], points[-1]
    size = max(abs(integrand(low + (high - low) * k / 64)) for k in range(1, 64))
    if size == 0:
        return mpf(0)
    integral, error = quad(
        lambda x: integrand(x) / size, points, method="tanh-sinh", error=True
    )
    if error > _MAX_RELATIVE_ERROR * abs(integral):
        raise RuntimeError(
            f"mpmath's quadrature did not converge: its relative error estimate is "
            f"{float(error / abs(integral)) if integral else math.inf:.1e} at "
            f"dps={mp.dps}. Raise dps, or use method='auto'."
        )
    return integral * size


def _check_node(log_abs, method) -> None:
    """Refuse an inner derivative that its backend reports as unusable."""
    if not log_abs < math.inf:
        raise RuntimeError(
            f"integer_method='{method}' lost its significant digits inside the "
            f"quadrature. Use method='auto'."
        )


def _at_each_point(evaluate, t, u, complete, dps, return_log):
    """Apply a scalar evaluator to every point of a broadcast request.

    Parameters
    ----------
    evaluate : callable
        ``evaluate(t, u)`` for one point, run at `dps` digits. It returns
        ``(log_abs, sign)`` if `return_log` is True, else a float.
    t, u : float, array-like or None
        The request. `u` is None for the complete MGF.
    complete, dps, return_log
        As in :func:`fractionalDeriv_numeric_mpmath`.

    Returns
    -------
    float, numpy.ndarray or tuple (log_abs, sign)
        In the broadcast shape of `t` and `u`, and Python numbers for scalars.
    """
    if complete and u is not None:
        raise ValueError("u must be None when complete=True")
    if not complete and u is None:
        raise ValueError("u must be provided when complete=False")
    points = np.broadcast(t, 0.0 if complete else u)
    results = []
    for t_value, u_value in points:
        with mp.workdps(dps):
            results.append(
                evaluate(float(t_value), None if complete else float(u_value))
            )
    if points.shape == ():
        return results[0]
    if not return_log:
        return np.array(results, dtype=float).reshape(points.shape)
    log_abs = np.array([log_abs for log_abs, _ in results], dtype=float)
    sign = np.array([sign for _, sign in results], dtype=int)
    return log_abs.reshape(points.shape), sign.reshape(points.shape)


def _over_gamma(integral, gamma_val, return_log):
    """Return ``integral / Gamma(gamma_val)`` in the requested scale."""
    if not return_log:
        return float((1.0 / gamma(gamma_val)) * integral)
    if integral == 0:
        return -math.inf, 1
    log_abs = float(log(abs(integral)) - log(gamma(gamma_val)))
    return log_abs, 1 if integral > 0 else -1


def fractionalDeriv_numeric_mpmath_tan(
    order: float,
    prior: MGFPrior,
    t: float | np.ndarray | list,
    method: str = "symbolic",
    simplify: bool = False,
    complete: bool = True,
    return_log: bool = False,
    margin: float = 1e-12,
    max_u: float = 20.0,
    dps: int = 50,
    u: float | np.ndarray | list | None = None,
):
    """
    Compute fractional derivative using scaled tan-transform with mpmath.
    Supports tuple-vectorisation: t and u are broadcast to a common shape.

    Parameters
    ----------
    order : float
        Fractional order (positive).
    prior : MGFPrior
        Prior object providing the MGF.
    t : float or array-like
        Evaluation point(s) for t.
    method : str, optional
        Method for computing integer derivatives: 'symbolic', 'bell', 'jax'.
    simplify : bool, optional
        Passed on to the symbolic integer derivative where the integrand is
        evaluated in double precision. It does not change the result.
    complete : bool, optional
        If True (default), differentiate the complete MGF.
        If False, differentiate the incomplete MGF.
    return_log : bool, optional
        If True, return (log_abs, sign) instead of ordinary value.
    margin : float
        Offset from the asymptotes to avoid infinities.
    max_u : float
        Maximum absolute value of u after transformation (default 20).
    dps : int
        Number of decimal digits for mpmath (default 50).
    u : float or array-like, optional
        Truncation point(s) for incomplete MGF (used when complete=False).
        If array-like, broadcast with t to form evaluation points (t, u).

    Returns
    -------
    float or tuple (log_abs, sign)
        If t and u are scalar, returns scalar or tuple.
        If either is array, returns array(s) with the broadcasted shape.
    """
    if order <= 0:
        raise ValueError("Fractional order must be positive.")

    # ---- Scalar helper for a single evaluation point (t_val, u_val) ----
    def _scalar_eval(t_val, u_val):
        # Integer order
        if order == int(order):
            log_abs, sign = mgfDerivative_integer(
                order=int(order),
                prior=prior,
                method=method,
                t=t_val,
                simplify=simplify,
                log=True,
                complete=complete,
                u=u_val,
                _intermediate=True,
            )
            if return_log:
                return log_abs, sign
            else:
                if log_abs == -float("inf"):
                    return 0.0
                return sign * float(exp(mpf(log_abs)))

        n = int(mp.floor(order))
        gamma_val = mpf((n + 1) - order)

        def integrand_theta(theta):
            try:
                tan_theta = tan(theta)
                u_var = max_u * tan_theta
                z = exp(u_var)
                y = t_val - z
                log_abs, sign = mgfDerivative_integer(
                    order=n + 1,
                    prior=prior,
                    method=method,
                    t=float(y),
                    simplify=simplify,
                    log=True,
                    complete=complete,
                    u=u_val,
                    _intermediate=True,
                )
                _check_node(log_abs, method)
                if log_abs == -math.inf:
                    return mpf(0.0)
                log_jacobian = log(max_u) + log(1 + tan_theta * tan_theta)
                log_integrand = gamma_val * u_var + mpf(log_abs) + log_jacobian
                return exp(log_integrand) * sign
            except (OverflowError, ValueError, ZeroDivisionError):
                # Only the endpoint overflow is expected, and zero is its
                # correct limit: as theta -> +pi/2, `z = exp(max_u tan theta)`
                # runs away, so `y = t - z` runs to -infinity and
                # `M^{(n+1)}(y)` decays to nothing. Catching `Exception` here
                # instead would turn any genuine failure -- a prior with a
                # broken MGF, a wrong argument type -- into a zero at every
                # node, and the quadrature would return a confident answer
                # built entirely out of them.
                return mpf(0.0)

        a = -pi / 2 + margin
        b = pi / 2 - margin

        try:
            integral = _relative_quad(integrand_theta, [a, b])
        except Exception as e:
            # Raise rather than return NaN. A NaN is not an error: it compares
            # False against everything, so downstream branches take their
            # `else` and the failure surfaces somewhere else entirely, if at
            # all.
            raise RuntimeError(
                f"mpmath tan-transform quadrature failed at t={t_val}, "
                f"u={u_val}, order={order}, dps={mp.dps}: {e}"
            ) from e

        return _over_gamma(integral, gamma_val, return_log)

    return _at_each_point(_scalar_eval, t, u, complete, dps, return_log)


def _mp_integer_derivative(prior, n_plus_1, complete, dps):
    """Return a callable giving ``M^{(n+1)}`` at **arbitrary** precision.

    This is what makes ``dps`` mean something. SymPy evaluates to any precision
    natively, so the derivative expression is built once and evaluated per node
    with ``evalf(dps)``. Substituting the prior's hyperparameters up front keeps
    that per-node work to one substitution and one evaluation.

    Returns ``None`` when no symbolic MGF is available, so the caller can fall
    back rather than fail -- the Bell and JAX backends are float by
    construction and cannot be lifted this way.
    """
    attr = "mgf_sym" if complete else "imgf_sym"
    if getattr(prior, attr, None) is None:
        return None

    # Not a per-node `mgfDerivative_integer` call: that route returns
    # `(log_abs, sign)` as float64 and takes `t` as a Python float, so it would
    # cap this backend at double precision however high `dps` goes.
    expr = getattr(prior, attr)
    params = getattr(prior, "params", None) or {}
    substitutions = {
        sym: params[sym.name] for sym in expr.free_symbols if sym.name in params
    }
    if substitutions:
        expr = expr.subs(substitutions)
    digits = max(2 * dps, 100)
    expr = cached_diff(widen_floats(expr, digits), _t_sym, n_plus_1)

    def evaluate(t_value, u_value):
        point = {_t_sym: sp.Float(t_value, dps)}
        if u_value is not None:
            point[_u_sym] = sp.Float(u_value, dps)
        value = expr.subs(point).evalf(dps, maxn=digits)
        if value.free_symbols:
            raise ValueError(
                "The prior's symbolic MGF still has free symbols after "
                f"substituting its parameters: {sorted(map(str, value.free_symbols))}."
            )
        return mpf(str(value))

    return evaluate


def _right_endpoint(integrand, tol, start=8.0, cap=709.0):
    """Find where the transformed integrand has decayed, by probing it.

    The left endpoint follows from the ``e^{gamma u}`` decay and can be written
    down. The right cannot: the integrand there is governed by how fast
    ``M^{(n+1)}(t - z)`` falls off, which is a property of the prior -- only
    polynomial in ``z`` for the priors here -- and is not exposed. So it is
    measured rather than assumed, by extending until the value at the endpoint
    is below ``tol`` relative to the largest value seen.

    This is a test of the *integrand's* decay.
    """
    u_max = start
    while u_max < cap:
        probes = [u_max * frac for frac in (0.25, 0.5, 0.75, 1.0)]
        values = [abs(integrand(mpf(p))) for p in probes]
        peak = max(values)
        if peak == 0 or values[-1] <= tol * peak:
            return u_max
        u_max *= 2.0
    return cap


def fractionalDeriv_numeric_mpmath(
    order: float,
    prior: MGFPrior,
    t: float | np.ndarray | list,
    method: str = "symbolic",
    complete: bool = True,
    simplify: bool = False,
    return_log: bool = False,
    use_tan: bool = False,
    dps: int = 50,
    u: float | np.ndarray | list | None = None,
):
    """
    Compute the Liouville-Caputo fractional derivative using mpmath.
    Supports tuple-vectorisation: t and u are broadcast to a common shape.

    Parameters
    ----------
    order : float
        Fractional order (positive). If integer, returns ordinary derivative.
    prior : MGFPrior
        Prior object providing the MGF.
    t : float or array-like
        Evaluation point(s) for t.
    method : str, optional
        'symbolic', 'jax', or 'bell' -- method for computing the integer
        derivative. Read when `use_tan` is True or the prior has no symbolic
        MGF. Otherwise the symbolic MGF is differentiated, and naming another
        method gives a warning.
    complete : bool, optional
        If True (default), differentiate the complete MGF.
        If False, differentiate the incomplete MGF.
    simplify : bool, optional
        Passed on to the symbolic integer derivative where the integrand is
        evaluated in double precision. It does not change the result.
    return_log : bool, optional
        If True, return (log_abs, sign) instead of ordinary value.
    use_tan : bool
        If True, directly use the tan-transform method.
    dps : int
        Number of decimal digits for mpmath (default 50). Raise it to ask for
        more digits.
    u : float or array-like, optional
        Truncation point(s) for incomplete MGF (used when complete=False).
        If array-like, broadcast with t to form evaluation points (t, u).

    Returns
    -------
    float or tuple (log_abs, sign)
        If t and u are scalar, returns scalar or tuple.
        If either is array, returns array(s) with the broadcasted shape.

    Raises
    ------
    RuntimeError
        If the quadrature fails or does not converge.

    Notes
    -----
    The truncation range is derived from ``dps`` -- the target is ``10**-dps``
    -- and is not tunable by any argument.
    """
    if order <= 0:
        raise ValueError("Fractional order must be positive.")

    # ---- If use_tan=True, delegate to vectorized tan version ----
    if use_tan:
        # The tan version already handles broadcasting and tuple-vectorisation.
        return fractionalDeriv_numeric_mpmath_tan(
            order=order,
            prior=prior,
            t=t,
            method=method,
            simplify=simplify,
            complete=complete,
            return_log=return_log,
            dps=dps,
            u=u,
        )

    symbolic_mgf = getattr(prior, "mgf_sym" if complete else "imgf_sym", None)
    if method != "symbolic" and symbolic_mgf is not None:
        warnings.warn(
            f"integer_method='{method}' has no effect here: method='mpmath' "
            f"differentiates the prior's symbolic MGF, to keep the requested "
            f"precision.",
            UserWarning,
            stacklevel=2,
        )

    # ---- Scalar helper for a single evaluation point (t_val, u_val) ----
    def _scalar_eval(t_val, u_val):
        # ---- 1. Integer order ----
        if order == int(order):
            log_abs, sign = mgfDerivative_integer(
                order=int(order),
                prior=prior,
                method=method,
                t=t_val,
                simplify=simplify,
                log=True,
                complete=complete,
                u=u_val,
                _intermediate=True,
            )
            if return_log:
                return log_abs, sign
            else:
                if log_abs == -float("inf"):
                    return 0.0
                return sign * float(exp(mpf(log_abs)))

        # ---- 2. Adaptive range method ----
        n = int(mp.floor(order))
        gamma_val = mpf((n + 1) - order)

        # `M^(n+1)` at full precision where the prior allows it. Falling back
        # to the float route rather than failing keeps the Bell and JAX integer
        # methods usable; they are float by construction, so `dps` cannot help
        # them and the fallback says so by warning once.
        mp_derivative = _mp_integer_derivative(prior, n + 1, complete, dps)
        if mp_derivative is None:
            warnings.warn(
                f"No symbolic MGF for prior '{getattr(prior, 'name', '?')}', so the "
                "integrand is evaluated in double precision and `dps` cannot "
                "improve the result beyond about 1e-10. Supply `mgf_sym` to get "
                "the precision this backend advertises.",
                RuntimeWarning,
                stacklevel=2,
            )

        def integrand(u_var):
            u_var = mpf(u_var)
            z = exp(u_var)
            y = t_val - z

            if mp_derivative is not None:
                value = mp_derivative(y, u_val)
                if value == 0:
                    return mpf(0.0)
                return exp(gamma_val * u_var) * value

            log_abs, sign = mgfDerivative_integer(
                order=n + 1,
                prior=prior,
                method=method,
                t=float(y),
                simplify=simplify,
                complete=complete,
                log=True,
                u=u_val,
                _intermediate=True,
            )
            _check_node(log_abs, method)
            if log_abs == -math.inf:
                return mpf(0.0)
            log_integrand = gamma_val * u_var + mpf(log_abs)
            return exp(log_integrand) * sign

        # ---- Derived range -----------------------------------------------
        #
        # The range must NOT be symmetric, because the two tails are nothing
        # alike. The transformed integrand behaves like e^{gamma*u} as
        # u -> -infinity and dies quickly to the right, so the left endpoint
        # needs log(tol)/gamma -- about -64 at gamma = 0.5 -- while the right
        # needs only a small positive u. A range wide enough on both sides is
        # numerically zero across almost all of its width, which defeats
        # tanh-sinh.
        #
        # Deriving both endpoints leaves no stopping rule to be wrong and no
        # non-convergence branch to return an unconverged iterate from.
        #
        # The truncation target is set by `dps`: a coarser one would cap the
        # answer below the precision the caller asked for.
        range_tol = mpf(10) ** (-int(dps))
        u_min = log(range_tol) / mpf(gamma_val)
        u_max = mpf(_right_endpoint(integrand, range_tol))

        try:
            # Two details that decide whether `dps` means anything.
            #
            # The result is NOT cast to float here. Doing so discards every
            # digit past the 16th before the log is taken, which caps the
            # backend at double precision no matter how high `dps` goes.
            #
            # And the interval is split at 0. tanh-sinh clusters its nodes near
            # the endpoints, which is right for endpoint singularities but wrong
            # here: this integrand's mass sits near u = 0 while the interval
            # runs from about -69 to 8, so without the interior point almost
            # all the nodes land where the integrand is numerically zero.
            interior = [u_min, mpf(0), u_max] if u_min < 0 < u_max else [u_min, u_max]
            integral_valid = _relative_quad(integrand, interior)
        except Exception as exc:
            # A genuine quadrature failure must surface as an error rather
            # than as a plausible number.
            raise RuntimeError(
                f"mpmath quadrature failed for order={order}, t={t_val}, "
                f"u={u_val} over the derived range ({float(u_min):.3g}, "
                f"{float(u_max):.3g}): {exc}"
            ) from exc

        return _over_gamma(integral_valid, gamma_val, return_log)

    return _at_each_point(_scalar_eval, t, u, complete, dps, return_log)
