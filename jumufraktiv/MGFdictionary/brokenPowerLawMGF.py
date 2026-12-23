"""
Broken power-law (double Pareto) MGF and related functions for symbolic and
numeric use.

The two-component broken power-law density on ``(g1, inf)`` is

    p(theta) = (gamma1 / g1) * (theta / g1) ** (-(gamma1 + 1)) * 1{g1 <= theta < g2}
             + (g2 / g1) ** (-gamma1) * (gamma2 / g2)
               * (theta / g2) ** (-(gamma2 + 1)) * 1{theta >= g2},

where ``g1`` is the population minimum, ``g2`` the breakpoint, and
``gamma1, gamma2 > 0`` the two power-law slopes.  It is the mixture of a
Pareto distribution truncated to ``[g1, g2)`` and a Pareto distribution on
``[g2, inf)`` with mixing weight ``(g1 / g2) ** gamma1`` on the second
component.

For ``s = -t > 0`` its MGF is

    M(t) = gamma1 * [E_{1 + gamma1}(s g1) - (g1 / g2) ** gamma1 E_{1 + gamma1}(s g2)]
           + gamma2 * (g1 / g2) ** gamma1 * E_{1 + gamma2}(s g2),

where ``E_n(z) = z ** (n - 1) * Gamma(1 - n, z)`` is the generalised
exponential integral, and ``M(0) = 1``.  Because the upper tail is a power
law, the MGF is finite only for ``t <= 0`` and ``E[Theta ** a]`` is finite
only for ``a < gamma2``.

Symbolic and numeric (SciPy) backends are supported.  JAX has neither an
incomplete gamma at negative order nor an exponential integral at real order,
so the JAX entry points raise ``NotImplementedError`` exactly as the Pareto
prior's do.
"""

import math

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.special import exp1, expn, gammaincc, gammaln
from sympy.functions.special.error_functions import expint

from jumufraktiv.registry import make_prior_spec, register_prior
from jumufraktiv.symbols import param, t, theta, u

# ============================================================
# Canonical symbolic parameters
# ============================================================
gamma1 = param("gamma1")
gamma2 = param("gamma2")
g1 = param("g1")
g2 = param("g2")


# ============================================================
# Negative-order upper incomplete gamma
# ============================================================
def _log_upper_gamma_asymptotic(a, z):
    """``log Gamma(a, z)`` for large ``z``, vectorised.

    Uses the asymptotic expansion

        Gamma(a, z) ~ z ** (a - 1) * exp(-z)
                      * sum_{k >= 0} (a - 1)(a - 2)...(a - k) / z ** k,

    truncated at its smallest term.  For ``z >= 25`` the omitted term is below
    double-precision resolution for the slopes used here.
    """
    z = np.asarray(z, dtype=float)
    a_arr = np.asarray(a, dtype=float)
    term = np.ones_like(z)
    total = np.ones_like(z)
    active = np.ones(z.shape, dtype=bool)
    for k in range(1, 200):
        candidate = term * (a_arr - k) / z
        magnitude = np.abs(candidate)
        previous = np.abs(term)
        keep = active & (magnitude < previous)
        total = np.where(keep, total + candidate, total)
        term = np.where(keep, candidate, term)
        active = keep & (magnitude > 1e-17)
        if not np.any(active):
            break
    return (a_arr - 1.0) * np.log(z) - z + np.log(np.abs(total))


def _log_upper_gamma_negative_order_small(a, z):
    """``log Gamma(a, z)`` for ``a < 0`` and moderate ``z``, vectorised.

    Shifts ``a`` upward to ``b = a + m`` in ``(0, 1]``, evaluates
    ``Gamma(b, z)`` with SciPy's regularised upper incomplete gamma, and
    recurses downward using
    ``Gamma(b - 1, z) = (Gamma(b, z) - z ** (b - 1) exp(-z)) / (b - 1)``.
    The recursion is carried out on ``G = exp(z) Gamma`` so that the
    exponentially small values never underflow.
    """
    z = np.asarray(z, dtype=float)
    if abs(a + round(-a)) < 1e-10 and a <= -1.0:
        n = int(round(-a)) + 1
        return a * np.log(z) + np.log(expn(n, z))
    m = int(np.floor(-a)) + 1
    b = a + m
    log_g = z + np.log(gammaincc(b, z)) + gammaln(b)
    g = np.exp(log_g)
    for j in range(m - 1, -1, -1):
        bj = a + j
        g = (g - z**bj) / bj
    return np.log(g) - z


def _log_upper_gamma_negative_order(a, z):
    """``log Gamma(a, z)`` for ``a < 0``, ``z > 0``, elementwise over ``z``."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    out = np.empty_like(z_arr)
    small = z_arr < 50.0
    if np.any(small):
        out[small] = _log_upper_gamma_negative_order_small(a, z_arr[small])
    if np.any(~small):
        out[~small] = _log_upper_gamma_asymptotic(a, z_arr[~small])
    return float(out[0]) if np.ndim(z) == 0 else out


def _log_expint(order, z):
    """``log E_order(z)`` for ``order > 1`` and ``z > 0``, vectorised."""
    z_arr = np.asarray(z, dtype=float)
    return (order - 1.0) * np.log(z_arr) + _log_upper_gamma_negative_order(
        1.0 - order, z_arr
    )


def _log_mgf_from_expint(t_arr, gamma1_val, gamma2_val, g1_val, g2_val):
    """Fast evaluation of the log MGF for ``t < 0``, vectorised."""
    s = -np.asarray(t_arr, dtype=float)
    z1 = s * g1_val
    z2 = s * g2_val
    log_ratio = gamma1_val * (math.log(g1_val) - math.log(g2_val))

    l_e1a = _log_expint(1.0 + gamma1_val, z1)
    l_e1b = _log_expint(1.0 + gamma1_val, z2) + log_ratio
    larger = np.maximum(l_e1a, l_e1b)
    smaller = np.minimum(l_e1a, l_e1b)
    log_term1 = math.log(gamma1_val) + larger + np.log1p(-np.exp(smaller - larger))
    log_term2 = (
        math.log(gamma2_val) + log_ratio + _log_expint(1.0 + gamma2_val, z2)
    )
    return np.logaddexp(log_term1, log_term2)


def _log_mgf_mpmath_scalar(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """High-precision log MGF at one negative point, used near ``t = 0``."""
    s = -float(t_val)
    with mp.workdps(40):
        s_mp = mp.mpf(s)
        ratio = (mp.mpf(g1_val) / mp.mpf(g2_val)) ** mp.mpf(gamma1_val)
        first = mp.mpf(gamma1_val) * (
            mp.expint(1 + mp.mpf(gamma1_val), s_mp * mp.mpf(g1_val))
            - ratio * mp.expint(1 + mp.mpf(gamma1_val), s_mp * mp.mpf(g2_val))
        )
        second = (
            mp.mpf(gamma2_val)
            * ratio
            * mp.expint(1 + mp.mpf(gamma2_val), s_mp * mp.mpf(g2_val))
        )
        return float(mp.log(first + second))


# ============================================================
# Numeric CGF / MGF
# ============================================================
def broken_power_law_logmgf(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric log-MGF of the broken power-law prior, vectorised.

    Parameters
    ----------
    t_val : float or array
        Evaluation point (must be <= 0).
    gamma1_val, gamma2_val : float
        Power-law slopes (positive).
    g1_val, g2_val : float
        Population minimum and breakpoint (``0 < g1 < g2``).

    Returns
    -------
    float or numpy.ndarray
        ``log M(t)``.
    """
    if np.any(np.asarray(t_val, dtype=float) > 0.0):
        raise ValueError("MGF of broken power law exists only for t <= 0")
    scalar = np.ndim(t_val) == 0
    t_arr = np.atleast_1d(np.asarray(t_val, dtype=float))
    out = np.empty_like(t_arr)
    at_zero = t_arr == 0.0
    out[at_zero] = 0.0
    live = ~at_zero
    if np.any(live):
        s = -t_arr[live]
        z1 = s * g1_val
        z2 = s * g2_val
        # Near the origin the two expint terms nearly cancel; use mpmath there.
        near = np.minimum(z1, z2) < 1.0
        values = np.empty(s.shape, dtype=float)
        if np.any(~near):
            values[~near] = _log_mgf_from_expint(
                t_arr[live][~near], gamma1_val, gamma2_val, g1_val, g2_val
            )
        if np.any(near):
            for idx in np.flatnonzero(near):
                values[idx] = _log_mgf_mpmath_scalar(
                    t_arr[live][idx], gamma1_val, gamma2_val, g1_val, g2_val
                )
        out[live] = values
    return float(out[0]) if scalar else out


def broken_power_law_cgf(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric CGF (``log M(t)``) of the broken power-law prior, vectorised."""
    return broken_power_law_logmgf(t_val, gamma1_val, gamma2_val, g1_val, g2_val)


def broken_power_law_mgf(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric MGF of the broken power-law prior, vectorised."""
    return np.exp(
        broken_power_law_logmgf(t_val, gamma1_val, gamma2_val, g1_val, g2_val)
    )


# ============================================================
# Numeric PDF / log-PDF
# ============================================================
def _broken_power_law_coefficients(gamma1_val, gamma2_val, g1_val, g2_val):
    """Return ``(A, B)`` with ``p(theta) = A theta^{-(gamma1+1)} + B theta^{-(gamma2+1)}``."""
    coeff1 = gamma1_val * g1_val**gamma1_val
    coeff2 = (
        gamma2_val * g2_val ** (gamma2_val - gamma1_val) * g1_val**gamma1_val
    )
    return coeff1, coeff2


def broken_power_law_pdf(theta_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric density of the broken power-law prior, vectorised."""
    theta_arr = np.asarray(theta_val, dtype=float)
    coeff1, coeff2 = _broken_power_law_coefficients(
        gamma1_val, gamma2_val, g1_val, g2_val
    )
    first = (theta_arr >= g1_val) & (theta_arr < g2_val)
    second = theta_arr >= g2_val
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = np.zeros_like(theta_arr)
        out = np.where(first, coeff1 * theta_arr ** (-(gamma1_val + 1.0)), out)
        out = np.where(second, coeff2 * theta_arr ** (-(gamma2_val + 1.0)), out)
    return float(out) if np.ndim(theta_val) == 0 else out


def broken_power_law_logpdf(theta_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric log-density of the broken power-law prior, vectorised."""
    theta_arr = np.asarray(theta_val, dtype=float)
    coeff1, coeff2 = _broken_power_law_coefficients(
        gamma1_val, gamma2_val, g1_val, g2_val
    )
    first = (theta_arr >= g1_val) & (theta_arr < g2_val)
    second = theta_arr >= g2_val
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = np.full_like(theta_arr, -np.inf)
        out = np.where(
            first,
            math.log(coeff1) - (gamma1_val + 1.0) * np.log(theta_arr),
            out,
        )
        out = np.where(
            second,
            math.log(coeff2) - (gamma2_val + 1.0) * np.log(theta_arr),
            out,
        )
    return float(out) if np.ndim(theta_val) == 0 else out


# ============================================================
# Symbolic expressions
# ============================================================
def broken_power_law_mgf_symbolic():
    """Symbolic MGF of the broken power-law prior."""
    ratio = (g1 / g2) ** gamma1
    return (
        gamma1 * (expint(1 + gamma1, -g1 * t) - ratio * expint(1 + gamma1, -g2 * t))
        + gamma2 * ratio * expint(1 + gamma2, -g2 * t)
    )


def broken_power_law_pdf_symbolic():
    """Symbolic density of the broken power-law prior."""
    coeff1 = gamma1 * g1**gamma1
    coeff2 = gamma2 * g2 ** (gamma2 - gamma1) * g1**gamma1
    return sp.Piecewise(
        (
            coeff1 * theta ** (-(gamma1 + 1)),
            sp.And(theta >= g1, theta < g2),
        ),
        (coeff2 * theta ** (-(gamma2 + 1)), theta >= g2),
        (0, True),
    )


def broken_power_law_imgf_symbolic(u_sym):
    """Symbolic upper-truncated MGF ``int_{g1}^{u} exp(t theta) p(theta) dtheta``."""
    ratio = (g1 / g2) ** gamma1
    first_full = gamma1 * (
        expint(1 + gamma1, -g1 * t) - ratio * expint(1 + gamma1, -g2 * t)
    )
    second_full = gamma2 * ratio * expint(1 + gamma2, -g2 * t)
    first_partial = gamma1 * (
        expint(1 + gamma1, -g1 * t)
        - (g1 / u_sym) ** gamma1 * expint(1 + gamma1, -u_sym * t)
    )
    second_partial = gamma2 * ratio * (
        expint(1 + gamma2, -g2 * t)
        - (g2 / u_sym) ** gamma2 * expint(1 + gamma2, -u_sym * t)
    )
    return sp.Piecewise(
        (0, u_sym <= g1),
        (first_partial, u_sym <= g2),
        (first_full + second_partial, True),
    )


# ============================================================
# Numeric incomplete MGF (upper-truncated at u)
# ============================================================
def broken_power_law_logimgf(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric log incomplete MGF of the broken power-law prior, vectorised."""
    if np.any(np.asarray(t_val, dtype=float) > 0.0):
        raise ValueError("MGF of broken power law exists only for t <= 0")
    scalar = np.ndim(t_val) == 0 and np.ndim(u_val) == 0
    t_arr, u_arr = np.broadcast_arrays(
        np.atleast_1d(np.asarray(t_val, dtype=float)),
        np.atleast_1d(np.asarray(u_val, dtype=float)),
    )
    ratio = (g1_val / g2_val) ** gamma1_val

    def cdf(upper):
        out = np.zeros_like(upper, dtype=float)
        middle = (upper > g1_val) & (upper <= g2_val)
        high = upper > g2_val
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(
                middle,
                1.0 - (upper / g1_val) ** (-gamma1_val),
                out,
            )
            out = np.where(
                high,
                1.0 - ratio * (upper / g2_val) ** (-gamma2_val),
                out,
            )
        return out

    result = np.empty(t_arr.shape, dtype=float)
    origin = t_arr == 0.0
    if np.any(origin):
        mass = cdf(u_arr[origin])
        with np.errstate(divide="ignore"):
            result[origin] = np.log(mass)

    live = ~origin
    if np.any(live):
        t_live = t_arr[live]
        u_live = u_arr[live]
        out = np.full(t_live.shape, -np.inf, dtype=float)
        inside = u_live > g1_val
        if np.any(inside):
            t_in = t_live[inside]
            u_in = u_live[inside]
            s = -t_in
            z1 = s * g1_val
            z2 = s * g2_val
            zu = s * u_in

            def log_e(order, z):
                return _log_expint(order, z)

            # First component up to min(u, g2).
            upper_first = np.minimum(u_in, g2_val)
            z_upper_first = s * upper_first
            l_first_a = log_e(1.0 + gamma1_val, z1)
            l_first_b = (
                gamma1_val * (math.log(g1_val) - np.log(upper_first))
                + log_e(1.0 + gamma1_val, z_upper_first)
            )
            larger = np.maximum(l_first_a, l_first_b)
            smaller = np.minimum(l_first_a, l_first_b)
            log_first = (
                math.log(gamma1_val)
                + larger
                + np.log1p(-np.exp(smaller - larger))
            )

            values = log_first
            above_break = u_in > g2_val
            if np.any(above_break):
                s_b = s[above_break]
                z2_b = z2[above_break]
                zub = zu[above_break]
                l_second_a = (
                    math.log(gamma2_val)
                    + gamma1_val * (math.log(g1_val) - math.log(g2_val))
                    + log_e(1.0 + gamma2_val, z2_b)
                )
                l_second_b = (
                    math.log(gamma2_val)
                    + gamma1_val * (math.log(g1_val) - math.log(g2_val))
                    + gamma2_val * (math.log(g2_val) - np.log(u_in[above_break]))
                    + log_e(1.0 + gamma2_val, zub)
                )
                larger_b = np.maximum(l_second_a, l_second_b)
                smaller_b = np.minimum(l_second_a, l_second_b)
                log_second = (
                    larger_b + np.log1p(-np.exp(smaller_b - larger_b))
                )
                values = np.where(above_break, np.logaddexp(values, log_second), values)
            out[inside] = values
        result[live] = out
    return float(result[0]) if scalar else result


def broken_power_law_imgf(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric incomplete MGF of the broken power-law prior, vectorised."""
    return np.exp(
        broken_power_law_logimgf(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val)
    )


# ============================================================
# Derivatives of the MGF
# ============================================================
def _log_upper_gamma_positive_order(a_val, z):
    """``log Gamma(a, z)`` for ``a > 0`` and ``z > 0``, vectorised.

    For ``z > max(a, 25)`` the upper tail is evaluated by its asymptotic
    expansion, which also avoids the underflow of ``gammaincc`` there.  Else
    ``gammaincc`` is at least of order one and is safe to use directly.
    """
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    a_arr = np.broadcast_to(np.asarray(a_val, dtype=float), z_arr.shape)
    with np.errstate(divide="ignore"):
        out = np.log(gammaincc(a_arr, z_arr)) + gammaln(a_arr)
    underflow = ~np.isfinite(out) | (out < -700.0)
    if np.any(underflow):
        out[underflow] = _log_upper_gamma_asymptotic(
            a_arr[underflow], z_arr[underflow]
        )
    return float(out[0]) if np.ndim(z) == 0 else out


def _log_upper_gamma_any_order(a_val, z):
    """``log Gamma(a_val, z)`` for real ``a_val`` and ``z > 0``, vectorised."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    if a_val > 0.0:
        return _log_upper_gamma_positive_order(a_val, z_arr)
    if a_val == 0.0:
        with np.errstate(divide="ignore"):
            out = np.log(exp1(z_arr))
        return float(out[0]) if np.ndim(z) == 0 else out
    return _log_upper_gamma_negative_order(a_val, z_arr)


def broken_power_law_log_mgf_derivative(
    order, t_val, gamma1_val, gamma2_val, g1_val, g2_val
):
    """Log of ``D^order M(t)`` for the broken power-law prior, vectorised.

    For ``t = -c < 0`` the derivative is

        D^a M(-c) = c ** (-a) * {
            gamma1 * z1 ** gamma1 * [Gamma(a - gamma1, z1) - Gamma(a - gamma1, z2)]
            + gamma2 * (g1 / g2) ** gamma1 * z2 ** gamma2 * Gamma(a - gamma2, z2)
        },

    with ``z1 = c g1`` and ``z2 = c g2``.  At ``t = 0`` the value is the
    raw moment ``E[Theta ** a]``, which exists for ``a < gamma2``.

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative.
    t_val : float or array-like
        Evaluation point(s), must be <= 0.  Broadcast with `order`.
    gamma1_val, gamma2_val : float
        Power-law slopes.
    g1_val, g2_val : float
        Population minimum and breakpoint.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)`` with the broadcast shape of `order` and `t_val`.
    """
    scalar = np.ndim(order) == 0 and np.ndim(t_val) == 0
    order_arr, t_arr = np.broadcast_arrays(
        np.atleast_1d(np.asarray(order, dtype=float)),
        np.atleast_1d(np.asarray(t_val, dtype=float)),
    )
    if np.any(order_arr < 0.0):
        raise ValueError("derivative order must be non-negative")
    if np.any(t_arr > 0.0):
        raise ValueError("MGF of broken power law exists only for t <= 0")

    out = np.empty(order_arr.shape, dtype=float)
    at_zero = t_arr == 0.0
    if np.any(at_zero):
        a_zero = order_arr[at_zero]
        if np.any(a_zero >= gamma2_val):
            raise ValueError(
                "E[Theta ** a] diverges for a >= gamma2; derivative at t = 0 "
                "does not exist"
            )
        ratio = (g1_val / g2_val) ** gamma1_val
        with np.errstate(divide="ignore", invalid="ignore"):
            first = np.where(
                a_zero == gamma1_val,
                math.log(g2_val / g1_val),
                (g2_val ** (a_zero - gamma1_val) - g1_val ** (a_zero - gamma1_val))
                / (a_zero - gamma1_val),
            )
            second = g2_val ** (a_zero - gamma2_val) / (gamma2_val - a_zero)
            moment = gamma1_val * g1_val**gamma1_val * first + (
                gamma2_val * g2_val ** (gamma2_val - gamma1_val) * g1_val**gamma1_val
            ) * second
        out[at_zero] = np.log(moment)

    live = ~at_zero
    if np.any(live):
        c = -t_arr[live]
        a = order_arr[live]
        z1 = c * g1_val
        z2 = c * g2_val
        log_ratio = gamma1_val * (math.log(g1_val) - math.log(g2_val))

        def log_upper_diff(gamma_val, z_lower, z_upper):
            aa = a - gamma_val
            l_lower = np.empty_like(aa)
            l_upper = np.empty_like(aa)
            pos = aa > 0.0
            if np.any(pos):
                l_lower[pos] = _log_upper_gamma_positive_order(
                    aa[pos], z_lower[pos]
                )
                l_upper[pos] = _log_upper_gamma_positive_order(aa[pos], z_upper[pos])
            if np.any(~pos):
                for a_val in np.unique(a[~pos]):
                    mask = a == a_val
                    arg = float(a_val - gamma_val)
                    l_lower[mask] = _log_upper_gamma_any_order(arg, z_lower[mask])
                    l_upper[mask] = _log_upper_gamma_any_order(arg, z_upper[mask])
            with np.errstate(divide="ignore", invalid="ignore"):
                return l_lower + np.log(-np.expm1(l_upper - l_lower))

        l_diff1 = log_upper_diff(gamma1_val, z1, z2)
        l_first = math.log(gamma1_val) + gamma1_val * np.log(z1) + l_diff1

        aa2 = a - gamma2_val
        l_g2 = np.empty_like(aa2)
        pos2 = aa2 > 0.0
        if np.any(pos2):
            l_g2[pos2] = _log_upper_gamma_positive_order(aa2[pos2], z2[pos2])
        if np.any(~pos2):
            for a_val in np.unique(a[~pos2]):
                mask = a == a_val
                l_g2[mask] = _log_upper_gamma_any_order(
                    float(a_val - gamma2_val), z2[mask]
                )
        l_second = (
            math.log(gamma2_val) + log_ratio + gamma2_val * np.log(z2) + l_g2
        )
        out[live] = np.logaddexp(l_first, l_second) - a * np.log(c)

    return float(out.ravel()[0]) if scalar else out.reshape(order_arr.shape)


# ============================================================
# JAX versions
# ============================================================
def broken_power_law_cgf_jax(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """JAX-compatible CGF: raises ``NotImplementedError`` (see Notes)."""
    raise NotImplementedError(
        "The broken power-law CGF has no JAX implementation. It requires the "
        "generalised exponential integral E_{1+gamma} at real order, and "
        "jax.scipy.special provides neither that nor an upper incomplete gamma "
        "at negative order. Use method='symbolic' or method='auto' for a "
        "broken power-law prior."
    )


def broken_power_law_mgf_jax(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """JAX-compatible MGF: raises ``NotImplementedError``."""
    return jnp.exp(
        broken_power_law_cgf_jax(t_val, gamma1_val, gamma2_val, g1_val, g2_val)
    )


def broken_power_law_imgf_jax(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """JAX-compatible incomplete MGF: raises ``NotImplementedError``."""
    raise NotImplementedError(
        "The broken power-law incomplete MGF has no JAX implementation; it "
        "requires the same generalised exponential integral as the complete "
        "MGF. Use method='symbolic' or method='auto'."
    )


def broken_power_law_logimgf_jax(
    t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val
):
    """JAX-compatible log incomplete MGF: raises ``NotImplementedError``."""
    raise NotImplementedError(
        "The broken power-law log incomplete MGF has no JAX implementation; "
        "it requires the same generalised exponential integral as the "
        "complete MGF. Use method='symbolic' or method='auto'."
    )


# ============================================================
# Registry factory
# ============================================================
@register_prior("broken power law")
def broken_power_law_factory(params):
    """Build the registry specification for the broken power-law prior.

    Parameters
    ----------
    params : dict
        Must contain ``gamma1``, ``gamma2``, ``g1`` and ``g2`` with
        ``0 < g1 < g2`` and positive slopes.
    """
    gamma1_val = float(params["gamma1"])
    gamma2_val = float(params["gamma2"])
    g1_val = float(params["g1"])
    g2_val = float(params["g2"])

    if gamma1_val <= 0 or gamma2_val <= 0:
        raise ValueError("gamma1 and gamma2 must be positive")
    if g1_val <= 0 or g2_val <= g1_val:
        raise ValueError("g1 and g2 must satisfy 0 < g1 < g2")

    subs_map = {
        gamma1: gamma1_val,
        gamma2: gamma2_val,
        g1: g1_val,
        g2: g2_val,
    }
    mgf_sym = broken_power_law_mgf_symbolic().subs(subs_map)
    pdf_sym = broken_power_law_pdf_symbolic().subs(subs_map)
    imgf_sym = broken_power_law_imgf_symbolic(u).subs(subs_map)
    logimgf_sym = sp.log(imgf_sym)

    return make_prior_spec(
        mgf_sym=mgf_sym,
        cgf_sym=sp.log(mgf_sym),
        pdf_sym=pdf_sym,
        mgf=lambda t_val: broken_power_law_mgf(
            t_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        cgf=lambda t_val: broken_power_law_cgf(
            t_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        mgf_jax=lambda t_val: broken_power_law_mgf_jax(
            t_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        cgf_jax=lambda t_val: broken_power_law_cgf_jax(
            t_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        pdf_func=lambda theta_val: broken_power_law_pdf(
            theta_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        logpdf_func=lambda theta_val: broken_power_law_logpdf(
            theta_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        mgf_finite_below=0.0,
        imgf_sym=imgf_sym,
        logimgf_sym=logimgf_sym,
        imgf=lambda t_val, u_val: broken_power_law_imgf(
            t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        logimgf=lambda t_val, u_val: broken_power_law_logimgf(
            t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        max_finite_moment=gamma2_val,
        imgf_jax=lambda t_val, u_val: broken_power_law_imgf_jax(
            t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        logimgf_jax=lambda t_val, u_val: broken_power_law_logimgf_jax(
            t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val
        ),
        params=params,
    )
