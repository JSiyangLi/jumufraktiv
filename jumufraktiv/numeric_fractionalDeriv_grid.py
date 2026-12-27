r"""Fixed-grid quadrature for the Liouville--Caputo fractional derivative.

The substitution ``z = e^u`` turns the kernel into an integrand that decays
exponentially on the whole real line. For such an integrand a plain trapezoid
rule on a uniform grid converges geometrically.

The mathematics
---------------
With :math:`n = \lfloor a \rfloor` and :math:`\gamma = n + 1 - a \in (0, 1]`,
the operator with lower terminal :math:`-\infty` is

.. math::

    D^a M(t) = \frac{1}{\Gamma(\gamma)}
               \int_0^\infty z^{\gamma - 1} M^{(n + 1)}(t - z)\, dz

and substituting :math:`z = e^u` gives :math:`dz = e^u\, du`, so
:math:`z^{\gamma - 1}\, dz` becomes :math:`e^{\gamma u}\, du`:

.. math::

    D^a M(t) = \frac{1}{\Gamma(\gamma)}
               \int_{-\infty}^{\infty} e^{\gamma u} M^{(n + 1)}(t - e^u)\, du

Singularity subtraction
-----------------------
As :math:`a` approaches :math:`n + 1` from below, :math:`\gamma \to 0`: the
prefactor :math:`1 / \Gamma(\gamma)` tends to zero while the integral diverges,
so the answer is computed as ``0 x infinity``. Subtracting a function with the
same value at :math:`z = 0` and a known weighted integral removes that exactly,
because :math:`\int_0^\infty z^{\gamma - 1} e^{-z}\, dz = \Gamma(\gamma)`:

.. math::

    D^a M(t) = M^{(n + 1)}(t) + \frac{1}{\Gamma(\gamma)}
        \int_{-\infty}^{\infty} e^{\gamma u}
        \left[ M^{(n + 1)}(t - e^u) - M^{(n + 1)}(t) e^{-e^u} \right] du

This has two effects. The leading term is the exact :math:`\gamma \to 0` limit,
so the near-integer case is right before the integral contributes anything. And
the bracket is :math:`O(z)` as :math:`z \to 0`, so the left tail decays like
:math:`e^{(\gamma + 1) u}`, at least as fast as :math:`e^u` for every
:math:`\gamma`. The unsubtracted integrand decays like :math:`e^{\gamma u}` and
therefore needs a truncation point that runs away as :math:`\gamma \to 0`.

The length scale
----------------
:math:`M^{(n + 1)}(t - z)` falls off over a distance :math:`s` set by the unit
``theta`` is measured in, while the subtracted :math:`e^{-z}` falls off over 1.
The grid therefore works in :math:`z = s e^u`, with :math:`s` read off the
prior at each evaluation point:

.. math::

    D^a M(t) = s^\gamma \left( M^{(n + 1)}(t) + \frac{1}{\Gamma(\gamma)}
        \int_{-\infty}^{\infty} e^{\gamma u}
        \left[ M^{(n + 1)}(t - s e^u) - M^{(n + 1)}(t) e^{-e^u} \right] du \right)

With :math:`s = 1` throughout, a prior whose parameter is large would have its
whole integrand to the left of the grid.

How the range is set
--------------------
The left endpoint is computed from the decay rate above. The right one is where
the integrand has fallen below ``tol`` relative to its largest value. A rule
that compares consecutive iterates underestimates the remaining tail exactly
when convergence is slow, and a test against ``tol * max(1, |prev|)`` is an
absolute test whenever the integral is below 1.
"""

import math
import warnings

import numpy as np

from jumufraktiv.derivativeDispatch import (
    _FLOAT64_DIGITS,
    _MIN_SIGNIFICANT_DIGITS,
    _term_values,
    mgfDerivative_integer,
)
from jumufraktiv.logsum import signed_logsumexp
from jumufraktiv.symbolic_integerDeriv import integerDeriv_symbolic

#: `math.exp` overflows above this, so `z = e^u` cannot be evaluated past it.
#: The right-hand endpoint is clipped here rather than allowed to produce `inf`.
_MAX_U = 709.0

#: Right-hand endpoint tried first. It is doubled until the integrand has
#: decayed there. The integrand falls only polynomially in `z` for the priors
#: here, at a rate that is a property of the prior and is not exposed, so the
#: endpoint is found from the values and not written down.
_FIRST_MAX_U = 8.0

#: Nodes per unit of `u`. The trapezoid rule on an analytic, exponentially
#: decaying integrand converges geometrically in this, so a modest value is
#: already at machine precision; see `tests/test_fixed_grid_kernel.py`, which
#: measures the convergence rather than assuming it.
_NODES_PER_UNIT = 24


def _length_scale(t_arr, u_arr, log_lead, integer_derivative):
    """Distance over which ``M^{(n+1)}(t - z)`` falls by about a factor of e.

    Returns
    -------
    numpy.ndarray
        One scale per evaluation point, right to within a factor of 3.
    """
    z = np.logspace(-30, 30, 121)
    # The derivative falls as z grows, so the last node still near its value at
    # z = 0 is bisected for. Evaluating every node costs far more: about half of
    # them underflow, and each of those is evaluated one at a time in SymPy.
    near = np.zeros(t_arr.shape, dtype=int)
    beyond = np.full(t_arr.shape, z.size)
    while np.any(beyond - near > 1):
        middle = (near + beyond) // 2
        log_m, _ = integer_derivative(t_arr - z[middle], u_arr)
        with np.errstate(invalid="ignore"):
            is_near = np.reshape(log_m, t_arr.shape) >= log_lead - 1.0
        near = np.where(is_near, middle, near)
        beyond = np.where(is_near, beyond, middle)
    return z[near]


def _log_edge_over_peak(contribution):
    """Return how far the integrand has fallen by the last node, in nats.

    Parameters
    ----------
    contribution : numpy.ndarray, shape (n_nodes, ...)
        Log magnitude each node contributes to the integral.

    Returns
    -------
    float
        Log of the largest contribution at the last node over the largest one
        on the grid: ``-inf`` where nothing is left at the end. Relative to the
        peak, so that it measures decay whatever the size of the integral.
    """
    finite = np.where(np.isfinite(contribution), contribution, -np.inf)
    peak = np.max(finite, initial=-np.inf)
    if np.isneginf(peak):
        return -math.inf
    return float(np.max(finite[-1], initial=-np.inf) - peak)


def _has_unusable_nodes(contribution, sign_m):
    """Whether an inner derivative that matters is negative or nan.

    Parameters
    ----------
    contribution : numpy.ndarray, shape (n_nodes, ...)
        Log magnitude each node contributes to the integral.
    sign_m : numpy.ndarray, same shape
        Sign of the inner derivative there. The exact one is always positive.

    Notes
    -----
    Only nodes within eight digits of the largest, and their neighbours, are
    held to this. Far out the inner derivative underflows, which is harmless.
    """
    floor = -_MIN_SIGNIFICANT_DIGITS * math.log(10.0)
    with np.errstate(invalid="ignore"):
        peak = np.max(np.where(np.isnan(contribution), -np.inf, contribution), axis=0)
        matters = contribution > peak + floor
    beside = matters.copy()
    beside[1:] |= matters[:-1]
    beside[:-1] |= matters[1:]
    return bool(np.any(beside & (np.isnan(contribution) | (sign_m < 0))))


def fractionalDeriv_grid(
    order,
    prior,
    t_points,
    u_points=None,
    complete=True,
    integer_method="symbolic",
    tol=1e-14,
    log=True,
):
    """Evaluate ``D^order M(t)`` on a fixed grid, for one or many ``t``.

    Parameters
    ----------
    order : float
        Fractional derivative order. Must be positive and non-integer.
    prior : MGFPrior
        Prior supplying the MGF (or incomplete MGF when ``complete=False``).
    t_points : array-like
        Evaluation point(s). Broadcast against ``u_points``.
    u_points : array-like, optional
        Truncation point(s) for the incomplete MGF.
    complete : bool, optional
        Differentiate the complete MGF (default) or the incomplete one.
    integer_method : str, optional
        Backend used for the inner integer derivative ``M^{(n+1)}``.
    tol : float, optional
        Target accuracy; sets the integration range.
    log : bool, optional
        Return ``(log_abs, sign)`` if True, otherwise the plain value. This
        argument decides the return shape and nothing else, per the log
        principle.

    Returns
    -------
    tuple or numpy.ndarray
        ``(log_abs, sign)`` when ``log`` is True, else the ordinary values.

    Raises
    ------
    ValueError
        If the order is not positive, if the inner integer derivative is
        unusable where the integral needs it, or if rounding leaves fewer than
        eight significant digits.
    """
    if order <= 0:
        raise ValueError("Fractional order must be positive.")

    n = math.floor(order)
    gamma_val = (n + 1) - order
    if gamma_val <= 0 or gamma_val > 1:
        raise ValueError(
            f"gamma = (floor(order) + 1) - order must lie in (0, 1]; got {gamma_val} "
            f"for order {order}."
        )

    t_arr, u_arr = np.asarray(t_points, dtype=float), None
    if u_points is not None:
        t_arr, u_arr = np.broadcast_arrays(t_arr, np.asarray(u_points, dtype=float))
        u_arr = np.atleast_1d(u_arr)
    # A scalar request gets Python numbers back, as from the other backends.
    scalar = t_arr.ndim == 0
    t_arr = np.atleast_1d(t_arr)

    def integer_derivative(at_t, at_u):
        """`M^{(n+1)}` at the given points, as (log_abs, sign)."""
        return mgfDerivative_integer(
            order=n + 1,
            prior=prior,
            method=integer_method,
            t=at_t,
            complete=complete,
            u=at_u,
            log=True,
            _intermediate=True,
        )

    # `M^{(n+1)}` of a prior whose CGF alternates in sign is a sum that cancels,
    # and its rounding error is set by its terms rather than by its value.
    inner_expr = (
        integerDeriv_symbolic(order=n + 1, prior=prior, complete=complete)
        if integer_method == "symbolic"
        else None
    )

    def log_rounding_magnitude(at_t, at_u, log_value):
        """Log of the sum of the magnitudes added to form `log_value`."""
        terms = None
        if inner_expr is not None:
            terms = _term_values(
                inner_expr, at_t.ravel(), None if at_u is None else at_u.ravel()
            )
        if terms is None:
            return log_value
        with np.errstate(divide="ignore", over="ignore"):
            scale = np.log(np.sum(np.abs(terms), axis=0)).reshape(at_t.shape)
        return np.where(np.isfinite(scale), np.maximum(scale, log_value), log_value)

    # ---- The leading term, which is the exact gamma -> 0 limit ----------
    log_lead, sign_lead = integer_derivative(t_arr, u_arr)
    log_lead = np.asarray(log_lead, dtype=float).reshape(t_arr.shape)
    sign_lead = np.asarray(sign_lead, dtype=float).reshape(t_arr.shape)

    # ---- Fixed grid, with the right endpoint found by decay probing -----
    scale = _length_scale(t_arr, u_arr, log_lead, integer_derivative)
    largest_u = _MAX_U - max(math.log(np.max(scale, initial=1.0)), 0.0)
    # With the subtraction the integrand rises like e^{(gamma+1)u} on the left.
    u_min, u_max = math.log(tol) / (gamma_val + 1.0), _FIRST_MAX_U
    column = (-1,) + (1,) * t_arr.ndim
    while True:
        n_nodes = max(math.ceil((u_max - u_min) * _NODES_PER_UNIT) + 1, 33)
        nodes, step = np.linspace(u_min, u_max, n_nodes, retstep=True)
        z_col = np.exp(nodes).reshape(column)
        shifted = t_arr - scale * z_col
        u_shifted = None if u_arr is None else np.broadcast_to(u_arr, shifted.shape)
        log_m, sign_m = integer_derivative(shifted, u_shifted)
        log_kernel = gamma_val * nodes.reshape(column)
        drop = _log_edge_over_peak(log_kernel + log_m)
        if drop < math.log(tol) or u_max >= largest_u:
            break
        u_max = min(u_max * 2.0, largest_u)
    if drop >= math.log(tol):
        warnings.warn(
            "The transformed integrand had not decayed below the requested "
            f"tolerance at the largest usable evaluation point (u = {largest_u:.0f}); "
            f"the endpoint contribution is {drop:.3g} nats below "
            "the peak. The result is a lower bound on the tail rather than a "
            "converged value.",
            RuntimeWarning,
            stacklevel=2,
        )

    name = getattr(prior, "name", "this prior")
    advice = (
        "Use method='auto', which integrates the density instead of "
        "differentiating the MGF."
    )
    if np.any(np.isnan(log_lead) | (sign_lead < 0)) or _has_unusable_nodes(
        log_kernel + log_m, sign_m
    ):
        raise ValueError(
            f"method='scipy' cannot compute the order-{order} derivative for prior "
            f"'{name}': its derivative of order {n + 1}, computed with "
            f"integer_method='{integer_method}', has cancelled or left float64's "
            f"range where the integral needs it. {advice}"
        )

    # The subtracted term: M^{(n+1)}(t) * exp(-z), in log space.
    log_sub = log_lead[None, ...] - z_col
    sign_sub = np.broadcast_to(sign_lead[None, ...], log_sub.shape)

    # bracket = M^{(n+1)}(t - s z) - M^{(n+1)}(t) e^{-z}
    log_bracket, sign_bracket = signed_logsumexp(
        np.stack([log_m, np.broadcast_to(log_sub, log_m.shape)]),
        np.stack([sign_m, -np.asarray(sign_sub, dtype=float)]),
        axis=0,
    )

    # Trapezoid weights, folded in as logs so nothing leaves log space.
    weights = np.full(n_nodes, step)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    with np.errstate(divide="ignore"):
        log_weights = np.log(weights).reshape(column)

    log_terms = log_kernel + log_bracket + log_weights

    log_integral, sign_integral = signed_logsumexp(log_terms, sign_bracket, axis=0)

    # ---- Combine: s^gamma (leading term + integral / Gamma(gamma)) -----
    log_integral = log_integral - math.lgamma(gamma_val)

    log_total, sign_total = signed_logsumexp(
        np.stack([log_lead, log_integral]),
        np.stack([sign_lead, sign_integral]),
        axis=0,
    )

    log_total = np.asarray(log_total + gamma_val * np.log(scale)).reshape(t_arr.shape)
    sign_total = np.asarray(sign_total).reshape(t_arr.shape).astype(int)

    # ---- How many digits survive ----------------------------------------
    #
    # The same accumulation with every magnitude added, which bounds the
    # rounding error in units of float64's. The error in `M^{(n+1)}(t)` itself
    # drops out, because the leading term adds what the subtracted one removes.
    # Only the part of the integral left of the grid does not see that.
    scale_bracket = np.logaddexp(
        log_rounding_magnitude(shifted, u_shifted, log_m), log_sub
    )
    log_magnitude, _ = signed_logsumexp(
        log_kernel + scale_bracket + log_weights, np.ones_like(log_m), axis=0
    )
    left_of_grid = gamma_val * u_min - math.lgamma(gamma_val + 1.0)
    log_magnitude = np.logaddexp.reduce(
        [
            log_magnitude - math.lgamma(gamma_val),
            log_lead,
            log_rounding_magnitude(t_arr, u_arr, log_lead) + left_of_grid,
        ]
    )
    log_magnitude = log_magnitude + gamma_val * np.log(scale)
    digits_left = _FLOAT64_DIGITS - (log_magnitude - log_total) / math.log(10.0)
    if np.any(digits_left < _MIN_SIGNIFICANT_DIGITS):
        worst = np.unravel_index(np.argmin(digits_left), digits_left.shape)
        raise ValueError(
            f"method='scipy' cannot compute the order-{order} derivative for prior "
            f"'{name}' at t = {float(t_arr[worst]):.6g}: the sums it forms cancel "
            f"and leave about {max(digits_left[worst], 0.0):.1f} of float64's "
            f"{_FLOAT64_DIGITS:.0f} significant digits, below the "
            f"{_MIN_SIGNIFICANT_DIGITS:.0f} this route will report. {advice}"
        )

    if scalar:
        log_total, sign_total = float(log_total.item()), int(sign_total.item())
    if log:
        return log_total, sign_total
    with np.errstate(over="ignore"):
        value = sign_total * np.exp(log_total)
    return float(value) if scalar else value
