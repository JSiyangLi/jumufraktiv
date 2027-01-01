r"""Uniform prior MGF, CGF, incomplete MGF, and derivatives on :math:`[a, b]`.

For :math:`p(\theta) = 1 / (b - a)` on :math:`[a, b]` (with
:math:`0 \le a < b`), the MGF is

.. math::

   M(t) = \frac{e^{tb} - e^{ta}}{t(b - a)} \quad (t \ne 0), \qquad M(0) = 1.

Numeric routines factor out the dominant exponential via ``exprel`` so values
stay finite and free of cancellation near :math:`t = 0` or for narrow
intervals. Symbolic, NumPy/SciPy, and JAX backends are provided.
"""

import math

import jax.numpy as jnp
import numpy as np
import scipy.stats as stats
import sympy as sp
from scipy.special import exprel

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.special import (
    _log_head,
    log_upper_gamma_scaled,
    product_keeps_its_digits,
)
from jumufraktiv.symbols import param, t, theta, u

# ============================================================
# Canonical symbolic parameters
# ============================================================
a = param("a")
b = param("b")


# ============================================================
# Numeric CGF / MGF
# ============================================================


def uniform_cgf(t_val, a_val, b_val):
    """Numeric CGF for the uniform prior (vectorised).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s).
    a_val : float
        Lower bound.
    b_val : float or array-like
        Upper bound, broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t)``, with ``M(0) = 1``.
    """
    t_arr = np.asarray(t_val, dtype=float)
    end = np.where(t_arr > 0.0, b_val, a_val)
    # exprel(-x) is (1 - exp(-x)) / x, and 1 at x = 0.
    out = t_arr * end + np.log(exprel(-np.abs(t_arr) * (b_val - a_val)))
    return out if out.ndim else float(out)


def uniform_mgf(t_val, a_val, b_val):
    """Numeric MGF, the exponential of :func:`uniform_cgf`.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s).
    a_val : float
        Lower bound.
    b_val : float or array-like
        Upper bound, broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``M(t)`` matching the broadcast shape of ``t_val`` and ``b_val``.
    """
    return np.exp(uniform_cgf(t_val, a_val, b_val))


# ============================================================
# JAX versions
# ============================================================


#: Taylor coefficients of sinh(h)/h in h**2, lowest order first.
_SINHC = [1.0 / math.factorial(2 * k + 1) for k in range(16)]


def uniform_cgf_jax(t_val, a_val, b_val):
    """
    JAX-compatible CGF for the uniform prior.

    Parameters
    ----------
    t_val : float or JAX array
        Evaluation point.
    a_val : float
        Lower bound.
    b_val : float
        Upper bound.

    Returns
    -------
    JAX array
        log M(t).

    Notes
    -----
    With ``h = t (b - a) / 2``, the MGF is ``exp(t (a + b) / 2) sinh(h) / h``. A
    Taylor polynomial of ``sinh(h) / h`` serves ``|h| < 1``, so that the
    derivatives JAX takes are also right at and near the origin. Elsewhere the
    MGF is written about the end where the integrand peaks, since about the
    midpoint the logarithm is a small difference of two terms of size ``|h|``.
    """
    h = t_val * (b_val - a_val) / 2
    small = jnp.abs(h) < 1.0

    # `jnp.where` evaluates both sides, so each gets an argument in its range.
    square = jnp.where(small, h, 0.0) ** 2
    series = _SINHC[-1]
    for coefficient in _SINHC[-2::-1]:
        series = series * square + coefficient

    near = t_val * (a_val + b_val) / 2 + jnp.log(series)

    x = jnp.where(small, 1.0, jnp.abs(h))
    end = jnp.where(t_val > 0, b_val, a_val)
    far = t_val * end + jnp.log(-jnp.expm1(-2.0 * x) / (2.0 * x))
    return jnp.where(small, near, far)


def uniform_mgf_jax(t_val, a_val, b_val):
    """JAX MGF, the exponential of :func:`uniform_cgf_jax`.

    Parameters
    ----------
    t_val : float or jax.Array
        Evaluation point(s).
    a_val : float
        Lower bound.
    b_val : float
        Upper bound.

    Returns
    -------
    jax.Array
        ``M(t)``.
    """
    return jnp.exp(uniform_cgf_jax(t_val, a_val, b_val))


# ============================================================
# Incomplete MGF (upper-truncated at u)
# ============================================================
#
# The incomplete MGF is the same integral as the MGF, stopped at u:
#
#     M(t, u) = int_a^m e^{t x} / (b - a) dx,   m = clip(u, a, b)
#
# which is the mass fraction (m - a) / (b - a) times the MGF of a uniform on
# [a, m]. It is what `post_cdf` and everything built on it -- `post_quantile`,
# `post_interval`, `post_sample` -- need from a prior.


def uniform_imgf_symbolic(u_sym):
    """Symbolic expression for the upper-truncated uniform MGF.

    Parameters
    ----------
    u_sym : sympy.Symbol
        Upper truncation point.

    Returns
    -------
    sympy.Expr
        ``(exp(t * min(u, b)) - exp(t * a)) / (t * (b - a))``, clipped to
        ``[a, b]``.
    """
    m = sp.Min(sp.Max(u_sym, a), b)
    return (sp.exp(t * m) - sp.exp(t * a)) / (t * (b - a))


def uniform_logimgf(t_val, a_val, b_val, u_val):
    """Numeric log incomplete MGF (vectorised, log-space stable).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s).
    a_val, b_val : float
        Support bounds.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``, and
        ``-inf`` where ``u <= a``.
    """
    upper = np.clip(np.asarray(u_val, dtype=float), a_val, b_val)
    with np.errstate(divide="ignore"):
        log_mass = np.log((upper - a_val) / (b_val - a_val))
    out = np.asarray(log_mass + uniform_cgf(t_val, a_val, upper))
    return out if out.ndim else float(out)


def uniform_imgf(t_val, a_val, b_val, u_val):
    """Numeric incomplete MGF on the ordinary scale (vectorised)."""
    return np.exp(uniform_logimgf(t_val, a_val, b_val, u_val))


def uniform_logimgf_jax(t_val, a_val, b_val, u_val):
    """JAX log incomplete MGF.

    Parameters
    ----------
    t_val : float or jax.Array
        Evaluation point(s).
    a_val, b_val : float
        Support bounds.
    u_val : float or jax.Array
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    jax.Array
        ``log M(t, u)``.
    """
    upper = jnp.clip(u_val, a_val, b_val)
    log_mass = jnp.log((upper - a_val) / (b_val - a_val))
    return log_mass + uniform_cgf_jax(t_val, a_val, upper)


def uniform_imgf_jax(t_val, a_val, b_val, u_val):
    """JAX incomplete MGF (ordinary scale)."""
    return jnp.exp(uniform_logimgf_jax(t_val, a_val, b_val, u_val))


# ============================================================
# Derivatives of the MGF
# ============================================================

#: Largest ``t b`` at which the series for ``t > 0`` is summed. Its terms reach
#: ``e^{t b}``, which float64 holds up to 709, and their number grows with it.
_LARGEST_RISE = 500.0

#: Points summed at once, each with up to 750 terms.
_BLOCK = 1000


def _log_falling(power, t_arr, a_val, b_val, span):
    """``log int_a^b theta^(power-1) e^{t theta} dtheta`` for ``t <= 0``."""
    scale = b_val if span == math.inf else a_val
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z = -t_arr * scale
        out = power * math.log(scale) + (
            _log_head(power, z)
            if span == math.inf
            else log_upper_gamma_scaled(power, z, span)
        )
    kept = product_keeps_its_digits(t_arr, a_val) | (span == math.inf)
    return np.where(kept & product_keeps_its_digits(t_arr, b_val), out, np.nan)


def _log_rising(power, t_arr, b_val, span):
    """The same for ``0 < t b <= _LARGEST_RISE``.

    The power series of the exponential, integrated term by term, has positive
    terms only. They are Poisson probabilities times ``e^{t b}`` and a factor
    that falls slowly, so 10 standard deviations past the mean are enough.
    """
    if t_arr.size > _BLOCK:
        blocks = [slice(i, i + _BLOCK) for i in range(0, t_arr.size, _BLOCK)]
        return np.concatenate(
            [_log_rising(power[i], t_arr[i], b_val, span) for i in blocks]
        )
    z = t_arr * b_val
    peak = float(np.max(z))
    k = np.arange(1.0, peak + 10.0 * math.sqrt(peak) + 10.0)[:, None]
    weights = np.vstack([np.ones_like(z), np.cumprod(z / k, axis=0)])
    powers = power + np.arange(len(weights))[:, None]
    # `1 - (a / b)**powers`, which keeps its digits on a narrow interval.
    inside = -np.expm1(-powers * math.log1p(span))
    return power * math.log(b_val) + np.log(np.sum(weights * inside / powers, axis=0))


def uniform_log_mgf_derivative(order, t_val, a_val, b_val):
    r"""Log of ``D^order M(t)`` for the uniform prior (vectorised).

    For :math:`s = -t > 0` and any real order :math:`q \ge 0`,

    .. math::

       D^q M(t) = \frac{1}{b - a} \int_a^b \theta^q e^{t\theta}\, d\theta
                = \frac{\Gamma(q + 1, sa) - \Gamma(q + 1, sb)}{(b - a)\, s^{q + 1}}.

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative.
    t_val : float or array-like
        Evaluation point(s). Broadcast against ``order``.
    a_val : float
        Lower bound.
    b_val : float
        Upper bound.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)`` in the broadcast shape of ``order`` and ``t_val``,
        and ``nan`` where ``t_val * b_val`` exceeds 500, or where
        ``t_val * a_val`` or ``t_val * b_val`` leaves the range of float64.

    Raises
    ------
    ValueError
        If any order is negative.

    Notes
    -----
    The difference of incomplete gamma functions is evaluated as one integral
    over :math:`[a, b]`. For :math:`t > 0`, where the incomplete gamma functions
    have a negative argument, it is a power series with positive terms.
    """
    order, t_arr = np.broadcast_arrays(
        np.asarray(order, dtype=float), np.asarray(t_val, dtype=float)
    )
    if np.any(order < 0.0):
        raise ValueError("derivative order must be non-negative")
    # Infinite also for a lower bound below 1e-308 b, which counts as 0.
    span = (b_val - a_val) / a_val if a_val > 0.0 else math.inf
    power = order + 1.0
    out = np.full(order.shape, np.nan)
    falling = t_arr <= 0.0
    if np.any(falling):
        out[falling] = _log_falling(power[falling], t_arr[falling], a_val, b_val, span)
    # Not as a product, which can overflow.
    rising = ~falling & (t_arr <= _LARGEST_RISE / b_val)
    if np.any(rising):
        out[rising] = _log_rising(power[rising], t_arr[rising], b_val, span)
    return (out - math.log(b_val - a_val))[()]


# ============================================================
# Registry factory
# ============================================================


@register_prior("uniform")
def uniform_factory(params):
    """
    Build the registry specification for the uniform prior.

    Parameters
    ----------
    params : dict
        Must contain ``a`` and ``b`` with ``0 <= a < b``.

    Returns
    -------
    dict
        The specification, as returned by :func:`make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or outside its range.
    """
    a_val, b_val = read_hyperparameters("uniform", params, ("a", "b"), positive=False)
    if not 0.0 <= a_val < b_val:
        raise ValueError(
            f"Prior 'uniform': a and b must satisfy 0 <= a < b, got a = {a_val} "
            f"and b = {b_val}."
        )

    # Build symbolic expressions using the global symbols
    mgf_sym = (sp.exp(t * b) - sp.exp(t * a)) / (t * (b - a))
    pdf_sym = sp.Piecewise((1 / (b - a), (theta >= a) & (theta <= b)), (0, True))
    imgf_sym = uniform_imgf_symbolic(u)

    # PERF: frozen once, not per call; see `make_prior_spec`.
    frozen = stats.uniform(loc=a_val, scale=b_val - a_val)

    # Substitute numeric parameter values into the symbolic expressions
    subs_map = {a: a_val, b: b_val}
    mgf_sym = mgf_sym.subs(subs_map)
    pdf_sym = pdf_sym.subs(subs_map)
    imgf_sym = imgf_sym.subs(subs_map)

    # Return the spec using make_prior_spec
    return make_prior_spec(
        mgf_sym=mgf_sym,
        pdf_sym=pdf_sym,
        # Bounded support, so every moment is finite and no order is
        # inadmissible at t = 0.
        max_finite_moment=float("inf"),
        support=(a_val, b_val),
        # Bounded support, so M(t) = E[e^{t theta}] <= e^{t b} is finite for
        # every real t: the MGF is entire.
        mgf_finite_below=float("inf"),
        mgf=lambda t_val: uniform_mgf(t_val, a_val, b_val),
        cgf=lambda t_val: uniform_cgf(t_val, a_val, b_val),
        mgf_jax=lambda t_val: uniform_mgf_jax(t_val, a_val, b_val),
        cgf_jax=lambda t_val: uniform_cgf_jax(t_val, a_val, b_val),
        imgf_sym=imgf_sym,
        imgf=lambda t_val, u_val: uniform_imgf(t_val, a_val, b_val, u_val),
        logimgf=lambda t_val, u_val: uniform_logimgf(t_val, a_val, b_val, u_val),
        imgf_jax=lambda t_val, u_val: uniform_imgf_jax(t_val, a_val, b_val, u_val),
        logimgf_jax=lambda t_val, u_val: uniform_logimgf_jax(
            t_val, a_val, b_val, u_val
        ),
        pdf_func=frozen.pdf,
        logpdf_func=frozen.logpdf,
        log_mgf_derivative=lambda order, t_val: uniform_log_mgf_derivative(
            order, t_val, a_val, b_val
        ),
        params=params,
    )
