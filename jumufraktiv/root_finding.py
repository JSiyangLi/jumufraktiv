"""Vectorised root-finding methods (NumPy and JAX) for scalar equations.

NumPy implementations:

- :func:`bisection_np`: pure bisection
- :func:`newton_np`: pure Newton
- :func:`bisectioned_newton_np`: Newton with bisection fallback (recommended)

JAX implementations:

- :func:`bisection_jax`: pure bisection
- :func:`newton_jax`: pure Newton
- :func:`bisectioned_newton_jax`: Newton with bisection fallback

The NumPy functions return a root only once it has converged, and raise
otherwise. The JAX functions run a fixed number of iterations and return the
last iterate.

Dispatcher:

- :func:`solve_root`: choose a method based on ``root_method``.
"""

import logging

import jax
import jax.numpy as jnp
import numpy as np

logger = logging.getLogger(__name__)
jax.config.update("jax_enable_x64", True)

_EPS = np.finfo(float).eps


# ======================================================================
# NumPy implementations
# ======================================================================


def _raise_unconverged(name, maxiter, x, residual, unconverged):
    """Report the element with the largest residual among the unconverged ones."""
    worst = np.argmax(np.where(unconverged, np.abs(residual), -np.inf))
    raise RuntimeError(
        f"{name} did not converge in {maxiter} iterations for "
        f"{int(np.sum(unconverged))} of {np.size(x)} roots; the worst is at "
        f"x = {np.ravel(x)[worst]:.6g} with f(x) = {np.ravel(residual)[worst]:.3g}. "
        "Increase `maxiter`, or loosen `tol`."
    )


def _evaluate(f, x):
    """``f(x)`` as a float array, refusing NaN."""
    fx = np.asarray(f(x), dtype=float)
    if np.any(np.isnan(fx)):
        bad = np.ravel(np.broadcast_to(x, fx.shape))[np.argmax(np.isnan(np.ravel(fx)))]
        raise ValueError(f"f(x) is NaN at x = {bad:.6g}.")
    return fx


def _solve_bracketed(f, df, x0, lower, upper, maxiter, tol, rel_tol, name):
    """Bisection, with Newton steps where `df` is given and the step is safe.

    A Newton step is taken when it stays in the bracket and is at most half the
    previous step. Any other step halves the bracket. An element that has
    converged keeps its value while the rest of the batch continues.
    """
    lower = np.array(lower, dtype=float)
    upper = np.array(upper, dtype=float)
    x = np.array(x0, dtype=float)
    if not (lower.shape == upper.shape == x.shape):
        raise ValueError("lower, upper, and x0 must have the same shape.")
    if not np.all((lower <= x) & (x <= upper)):
        raise ValueError("lower <= x0 <= upper must hold for every element.")

    # Whether f has been seen on each side of zero. An end of the caller's
    # bracket is evaluated only for a root that is not found within a few steps
    # and has not had both signs by then.
    seen_below = np.zeros(x.shape, dtype=bool)
    seen_above = np.zeros(x.shape, dtype=bool)
    done = np.zeros(x.shape, dtype=bool)
    last_step = np.full(x.shape, np.inf)
    fx = np.full(x.shape, np.inf)
    root = x

    for iteration in range(maxiter):
        fx = np.where(done, fx, _evaluate(f, x))
        below = fx < 0
        seen_below |= below
        seen_above |= fx > 0
        lower = np.where(~done & below, x, lower)
        upper = np.where(~done & ~below, x, upper)

        middle = lower + 0.5 * (upper - lower)
        if df is None:
            newton = np.zeros(x.shape, dtype=bool)
            candidate = middle
        else:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                candidate = x - fx / np.asarray(df(x), dtype=float)
                newton = (
                    (candidate >= lower)
                    & (candidate <= upper)
                    & (np.abs(candidate - x) <= 0.5 * last_step)
                )
            candidate = np.where(newton, candidate, middle)

        # Besides |f| < tol, an element has converged when its bracket is down to
        # rounding, or when two Newton steps in a row are within rel_tol. One
        # small step is not enough: next to a steep end of the bracket the first
        # step is small whatever f is.
        step = np.abs(candidate - x)
        scale = np.maximum(np.abs(lower), np.abs(upper))
        found = np.abs(fx) < tol
        settled = found | (upper - lower <= 4.0 * _EPS * scale)
        settled |= newton & (np.maximum(step, last_step) <= rel_tol * scale)

        unchecked = ~done & ~found & ~(seen_below & seen_above)
        if np.any(unchecked & (settled | (iteration == 3))):
            end = np.where(seen_below, upper, lower)
            f_end = _evaluate(f, np.where(unchecked, end, x))
            wrong = unchecked & np.where(seen_below, f_end <= -tol, f_end >= tol)
            if np.any(wrong):
                at = np.argmax(wrong)
                raise ValueError(
                    "The bracket does not contain a root: f does not change sign "
                    f"on it, and f(x) = {np.ravel(f_end)[at]:.3g} at its "
                    f"{'upper' if np.ravel(seen_below)[at] else 'lower'} end "
                    f"x = {np.ravel(end)[at]:.6g}."
                )
            seen_below |= unchecked
            seen_above |= unchecked

        # The Newton step from a converged point is already paid for, so it goes
        # into the root. The point where f is evaluated stays put, which lets f
        # skip an element that has not moved.
        root = np.where(~done & (~found | newton), candidate, root)
        done |= settled
        if np.all(done):
            return root
        x = np.where(done, x, candidate)
        last_step = np.where(done, last_step, step)

    _raise_unconverged(name, maxiter, x, fx, ~done)


def bisection_np(
    f,
    lower: np.ndarray,
    upper: np.ndarray,
    maxiter: int = 100,
    tol: float = 1e-8,
) -> np.ndarray:
    """Vectorised bisection method (NumPy).

    Parameters
    ----------
    f : callable
        Function ``f(x)`` whose roots are sought. Must accept and return NumPy
        arrays.
    lower : numpy.ndarray
        Lower bounds of the search intervals (must satisfy ``f(lower) < 0``).
    upper : numpy.ndarray
        Upper bounds of the search intervals (must satisfy ``f(upper) > 0``).
    maxiter : int, optional
        Maximum number of iterations.
    tol : float, optional
        Absolute tolerance for ``|f(x)|``. An element also counts as converged
        when its bracket has shrunk to rounding error.

    Returns
    -------
    numpy.ndarray
        Roots such that ``f(root) ≈ 0``.

    Raises
    ------
    ValueError
        If ``f`` does not change sign on a bracket, or returns ``nan``.
    RuntimeError
        If an element has not converged after ``maxiter`` iterations.
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.shape != upper.shape:
        raise ValueError("lower and upper must have the same shape.")
    middle = lower + 0.5 * (upper - lower)
    return _solve_bracketed(
        f, None, middle, lower, upper, maxiter, tol, 0.0, "bisection_np"
    )


def newton_np(
    f,
    df,
    x0: np.ndarray,
    maxiter: int = 50,
    tol: float = 1e-8,
    rel_tol: float = 1e-8,
) -> np.ndarray:
    """Vectorised pure Newton method (NumPy).

    Parameters
    ----------
    f : callable
        Function ``f(x)`` whose roots are sought.
    df : callable
        Derivative ``f'(x)``.
    x0 : numpy.ndarray
        Initial guesses.
    maxiter : int, optional
        Maximum number of iterations.
    tol : float, optional
        Absolute tolerance for ``|f(x)|``.
    rel_tol : float, optional
        Tolerance for two successive steps, relative to ``|x|``.

    Returns
    -------
    numpy.ndarray
        Roots such that ``f(root) ≈ 0``.

    Raises
    ------
    ValueError
        If ``f`` returns ``nan``.
    RuntimeError
        If a step is not finite, or an element has not converged after
        ``maxiter`` iterations. Nothing keeps the iteration near the root;
        prefer :func:`bisectioned_newton_np` when a bracket is available.
    """
    x = np.array(x0, dtype=float)
    done = np.zeros(x.shape, dtype=bool)
    fx = np.full(x.shape, np.inf)
    last_dx = np.full(x.shape, np.inf)
    for _ in range(maxiter):
        fx = np.where(done, fx, _evaluate(f, x))
        found = np.abs(fx) < tol
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            dx = fx / np.asarray(df(x), dtype=float)
        moves = ~done & ~found
        if not np.all(np.isfinite(dx[moves])):
            raise RuntimeError(
                "newton_np took a step that is not finite: f is infinite or its "
                f"derivative vanishes at x = {x[moves & ~np.isfinite(dx)][0]:.6g}. "
                "Start closer to the root, or use a method with a bracket."
            )
        x = np.where(moves, x - dx, x)
        done |= found | (np.maximum(np.abs(dx), last_dx) <= rel_tol * np.abs(x))
        last_dx = np.abs(dx)
        if np.all(done):
            return x

    _raise_unconverged("newton_np", maxiter, x, fx, ~done)


def bisectioned_newton_np(
    f,
    df,
    x0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    maxiter: int = 50,
    tol: float = 1e-8,
    rel_tol: float = 1e-8,
) -> np.ndarray:
    """Vectorised safeguarded Newton method with bisection fallback (NumPy).

    This is the recommended method for general root finding. It maintains
    brackets ``[lower, upper]`` and uses Newton steps when they stay within
    the bracket and shrink fast enough; otherwise, it falls back to bisection.
    This combines the fast local convergence of Newton with the robustness of
    bisection.

    Parameters
    ----------
    f : callable
        Function ``f(x)`` whose roots are sought.
    df : callable
        Derivative ``f'(x)``.
    x0 : numpy.ndarray
        Initial guesses (must lie within ``[lower, upper]``).
    lower : numpy.ndarray
        Lower bounds of the search intervals (must satisfy ``f(lower) < 0``).
    upper : numpy.ndarray
        Upper bounds of the search intervals (must satisfy ``f(upper) > 0``).
    maxiter : int, optional
        Maximum number of iterations.
    tol : float, optional
        Absolute tolerance for ``|f(x)|``.
    rel_tol : float, optional
        Tolerance for two successive Newton steps, relative to ``|x|``. An
        element also counts as converged when its bracket has shrunk to rounding
        error.

    Returns
    -------
    numpy.ndarray
        Roots such that ``f(root) ≈ 0``.

    Raises
    ------
    ValueError
        If ``f`` does not change sign on a bracket, or returns ``nan``.
    RuntimeError
        If an element has not converged after ``maxiter`` iterations.
    """
    return _solve_bracketed(
        f, df, x0, lower, upper, maxiter, tol, rel_tol, "bisectioned_newton_np"
    )


# ======================================================================
# JAX implementations
# ======================================================================


def bisection_jax(
    f,
    lower,
    upper,
    maxiter=100,
    tol=1e-8,
):
    """JAX vectorised bisection method.

    Parameters
    ----------
    f : callable
        JAX-compatible function.
    lower : array-like
        Lower brackets, ``f(lower) < 0``.
    upper : array-like
        Upper brackets, ``f(upper) > 0``.
    maxiter : int, optional
        Number of bisection steps, always taken in full. This is the only
        control over the result's accuracy; each step halves the bracket, so
        the default of 100 exhausts double precision for any bracket.
    tol : float, optional
        **Accepted and not used.** :func:`solve_root` passes the same arguments
        to every backend, and the NumPy bisection stops early once ``|f(x)|``
        falls below this; the JAX one runs a fixed ``jax.lax.fori_loop``, which
        cannot exit on a data-dependent condition. Tightening it changes
        nothing here; reduce ``maxiter`` to stop sooner.

    Returns
    -------
    jax.Array
        Approximate roots.
    """
    lower = jnp.asarray(lower, dtype=jnp.float64)
    upper = jnp.asarray(upper, dtype=jnp.float64)

    def body(_, state):
        lower, upper = state
        mid = (lower + upper) / 2.0
        fmid = f(mid)
        condition = fmid < 0
        lower = jnp.where(condition, mid, lower)
        upper = jnp.where(~condition, mid, upper)
        return lower, upper

    lower, upper = jax.lax.fori_loop(0, maxiter, body, (lower, upper))
    return (lower + upper) / 2.0


def newton_jax(
    f,
    df,
    x0,
    maxiter=50,
    tol=1e-8,
    rel_tol=1e-8,
):
    """JAX vectorised pure Newton method.

    Parameters
    ----------
    f : callable
        JAX-compatible function whose roots are sought.
    df : callable
        Its derivative.
    x0 : array-like
        Initial guesses, one per element of the batch.
    maxiter : int, optional
        Number of Newton steps, always taken in full. This is the only
        control over the result's accuracy.
    tol, rel_tol : float, optional
        **Accepted and not used.** :func:`solve_root` passes the same arguments
        to every backend, and the NumPy Newton stops early on them; this one
        runs a fixed ``jax.lax.fori_loop``, which cannot exit on a
        data-dependent condition. Adjust ``maxiter`` instead.

    Returns
    -------
    jax.Array
        Approximate roots.

    Notes
    -----
    There is no safeguard against a step leaving a sensible region, and no
    convergence test on the result: a batch element whose derivative is near
    zero is divided by ``1e-300`` and diverges silently. Prefer
    :func:`bisectioned_newton_jax`, which keeps every step inside a bracket.
    """
    x0 = jnp.asarray(x0, dtype=jnp.float64)

    def body(_, x):
        fx = f(x)
        dfx = df(x)
        dfx_safe = jnp.where(jnp.abs(dfx) > 1e-300, dfx, 1e-300)
        dx = fx / dfx_safe
        return x - dx

    return jax.lax.fori_loop(0, maxiter, body, x0)


def bisectioned_newton_jax(
    f,
    df,
    x0,
    lower,
    upper,
    maxiter=50,
    tol=1e-8,
    rel_tol=1e-8,
):
    """JAX vectorised safeguarded Newton method.

    Newton steps are accepted only when they remain inside the bracket;
    otherwise bisection is used.

    Parameters
    ----------
    f : callable
        JAX-compatible function whose roots are sought.
    df : callable
        Its derivative.
    x0 : array-like
        Initial guesses, one per element of the batch.
    lower, upper : array-like
        Brackets, with ``f(lower) < 0 < f(upper)``. A Newton step landing
        outside them, or taken where the derivative underflows, is replaced by
        a bisection step, so the bracket is an invariant rather than a hint.
    maxiter : int, optional
        Number of steps, always taken in full. This is the only control over
        the result's accuracy.
    tol, rel_tol : float, optional
        **Accepted and not used**, for the same reason as in
        :func:`newton_jax`: the loop is a fixed ``jax.lax.fori_loop`` and
        cannot exit on a data-dependent condition. Adjust ``maxiter`` instead.

    Returns
    -------
    jax.Array
        Approximate roots.
    """
    x = jnp.asarray(x0, dtype=jnp.float64)
    lower = jnp.asarray(lower, dtype=jnp.float64)
    upper = jnp.asarray(upper, dtype=jnp.float64)

    def body(_, state):
        x, lower, upper = state
        fx = f(x)
        dfx = df(x)

        # The bracket is tightened before the step, so x is one of its ends. At
        # convergence the step rounds to zero, which has to count as inside:
        # otherwise the iterate jumps to the middle of a one-sided bracket.
        lower = jnp.where(fx < 0, x, lower)
        upper = jnp.where(fx < 0, upper, x)

        dfx_safe = jnp.where(jnp.abs(dfx) > 1e-300, dfx, 1e-300)
        x_newton = x - fx / dfx_safe
        use_newton = (
            (x_newton >= lower) & (x_newton <= upper) & (jnp.abs(dfx) >= 1e-300)
        )
        x = jnp.where(use_newton, x_newton, (lower + upper) / 2.0)
        return x, lower, upper

    x, lower, upper = jax.lax.fori_loop(0, maxiter, body, (x, lower, upper))
    return x


# ======================================================================
# Dispatcher
# ======================================================================
_BRACKET = ("lower", "upper")
_START = ("df", "x0")

#: Each method with the arguments it needs. "auto" takes the first whose
#: arguments are given, which is always a NumPy one.
_SOLVERS = {
    "bisectioned-newton-np": (bisectioned_newton_np, _START + _BRACKET),
    "bisection-np": (bisection_np, _BRACKET),
    "newton-np": (newton_np, _START),
    "bisectioned-newton-jax": (bisectioned_newton_jax, _START + _BRACKET),
    "bisection-jax": (bisection_jax, _BRACKET),
    "newton-jax": (newton_jax, _START),
}


def solve_root(
    f,
    df=None,
    x0=None,
    lower=None,
    upper=None,
    root_method="auto",
    maxiter=100,
    tol=1e-8,
    rel_tol=1e-8,
    verbose=False,
):
    """Unified dispatcher for root finding.

    Parameters
    ----------
    f : callable
        Function ``f(x)`` whose roots are sought.
    df : callable, optional
        Derivative ``f'(x)``. Required for Newton-based methods.
    x0 : array-like, optional
        Initial guesses. Required for Newton-based methods.
    lower : array-like, optional
        Lower brackets. Required for bisection-based methods.
    upper : array-like, optional
        Upper brackets. Required for bisection-based methods.
    root_method : str, optional
        One of:

        - ``"auto"``: the first NumPy method below whose arguments are given.
        - ``"bisectioned-newton-np"``: needs ``df``, ``x0``, ``lower``, and
          ``upper``.
        - ``"bisection-np"``: needs ``lower`` and ``upper``.
        - ``"newton-np"``: needs ``df`` and ``x0``.
        - ``"bisectioned-newton-jax"``
        - ``"bisection-jax"``
        - ``"newton-jax"``

        The JAX methods need ``f`` and ``df`` to be JAX functions, and are used
        only when named.
    maxiter : int, optional
        Maximum iterations.
    tol : float, optional
        Absolute tolerance for ``|f(x)|``.
    rel_tol : float, optional
        Tolerance for the change in ``x``, relative to ``x`` (Newton only).
    verbose : bool, optional
        If True, report which method is used at ``logging.INFO`` on the
        ``jumufraktiv.root_finding`` logger. Nothing is written to stdout;
        configure logging to see it.

    Returns
    -------
    numpy.ndarray or jax.Array
        Roots.

    Raises
    ------
    ValueError
        If ``root_method`` is unknown, or an argument it needs is missing. An
        exception raised by the method, or by ``f`` or ``df``, reaches the
        caller unchanged.
    """
    if root_method != "auto" and root_method not in _SOLVERS:
        raise ValueError(
            f"root_method must be one of {['auto', *_SOLVERS]}, got '{root_method}'."
        )

    # ---- Find the methods whose arguments are given ----
    given = {"df": df, "x0": x0, "lower": lower, "upper": upper}
    missing = {
        name: [arg for arg in needed if given[arg] is None]
        for name, (_, needed) in _SOLVERS.items()
    }
    if root_method == "auto":
        available = [name for name, absent in missing.items() if not absent]
        if not available:
            raise ValueError(
                "Root finding needs a bracket (`lower` and `upper`), or `df` and `x0`."
            )
        root_method = available[0]
    if missing[root_method]:
        raise ValueError(
            f"root_method='{root_method}' needs {', '.join(missing[root_method])}."
        )

    if verbose:
        logger.info("Using root method %s.", root_method)

    # ---- Solve ----
    solver, needed = _SOLVERS[root_method]
    options = {"maxiter": maxiter, "tol": tol}
    if "df" in needed:
        options["rel_tol"] = rel_tol
    return solver(f, **{arg: given[arg] for arg in needed}, **options)
