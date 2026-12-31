r"""Pareto prior MGF, CGF, incomplete MGF, and derivatives.

For shape :math:`\alpha > 0` and minimum :math:`\xi > 0`, the Pareto MGF and
incomplete MGF are expressed through the generalised exponential integral
:math:`E_{\alpha+1}(-\xi t)` and the upper incomplete gamma function
:math:`\Gamma(-\alpha, z)` of negative order. Because SciPy's ``gammaincc`` is
defined only for positive first arguments, this module delegates to
:mod:`jumufraktiv.special`.

Log-space functions remain finite where :math:`\Gamma(-\alpha, z)` underflows
float64, and the incomplete MGF evaluates its integral directly over
:math:`[\xi, u]` to avoid cancellation as :math:`u \to \xi`. The derivative of
any real order :math:`a \ge 0` is the same integral with :math:`\alpha - a` in the
exponent. JAX entry points raise ``NotImplementedError`` because JAX lacks
negative-order incomplete gamma functions and real-order exponential integrals.
"""

import math

import numpy as np
import scipy.stats as stats
import sympy as sp

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.special import (
    Expint,
    log_upper_gamma_scaled,
    product_keeps_its_digits,
    refuse_jax,
)
from jumufraktiv.symbols import param, t, theta, u

# ============================================================
# Canonical symbolic parameters
# ============================================================
alpha = param("alpha")
xi = param("xi")


# ============================================================
# The one integral behind every numeric function here
# ============================================================


def _log_expectation(order, t_val, u_val, alpha_val, xi_val):
    """``log E[theta**order e^{t theta}; theta <= u]`` for ``t <= 0``."""
    order = np.asarray(order, dtype=float)
    t_arr = np.asarray(t_val, dtype=float)
    if np.any(t_arr > 0):
        raise ValueError("MGF of Pareto distribution exists only for t <= 0")

    with np.errstate(over="ignore"):
        span = np.maximum((np.asarray(u_val, dtype=float) - xi_val) / xi_val, 0.0)
        z = -xi_val * t_arr
    return (
        math.log(alpha_val)
        + order * math.log(xi_val)
        + log_upper_gamma_scaled(order - alpha_val, z, span)
    )[()]


# ============================================================
# Numeric CGF / MGF (using scipy)
# ============================================================


def pareto_cgf(t_val, alpha_val, xi_val):
    """Numeric CGF for the Pareto distribution (log-space stable, vectorised).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), ``<= 0``.
    alpha_val : float
        Shape (tail-index) parameter.
    xi_val : float
        Scale (minimum) parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t)`` matching the shape of ``t_val``.

    Raises
    ------
    ValueError
        If any ``t_val > 0``.

    Notes
    -----
    Uses ``M(t) = alpha * z**alpha * Gamma(-alpha, z)`` with ``z = -xi * t``
    via :func:`jumufraktiv.special.log_upper_gamma_scaled`.
    """
    return pareto_logimgf(t_val, alpha_val, xi_val, np.inf)


def pareto_mgf(t_val, alpha_val, xi_val):
    """Numeric MGF, the exponential of :func:`pareto_cgf`.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), ``<= 0``.
    alpha_val : float
        Shape (tail-index) parameter.
    xi_val : float
        Scale (minimum) parameter.

    Returns
    -------
    float or numpy.ndarray
        ``M(t)`` matching the shape of ``t_val``.
    """
    return np.exp(pareto_cgf(t_val, alpha_val, xi_val))


# ============================================================
# JAX versions
# ============================================================


def pareto_cgf_jax(t_val, alpha_val, xi_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("Pareto CGF")


def pareto_mgf_jax(t_val, alpha_val, xi_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("Pareto MGF")


# ============================================================
# Incomplete MGF (upper-truncated at u)
# ============================================================


def pareto_imgf_symbolic(u_sym):
    """
    Symbolic expression for the upper-truncated Pareto MGF.

    Parameters
    ----------
    u_sym : sympy.Symbol
        Upper truncation point.

    Returns
    -------
    sympy.Expr
        ∫_xi^u e^{tθ} p(θ) dθ, which is 0 for u <= xi.
    """
    span = sp.Max(u_sym - xi, 0) / xi
    return alpha * Expint(alpha + 1, -xi * t, span)


def pareto_imgf(t_val, alpha_val, xi_val, u_val):
    """Numeric incomplete MGF, the exponential of :func:`pareto_logimgf`.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), ``<= 0``.
    alpha_val : float
        Shape (tail-index) parameter.
    xi_val : float
        Scale (minimum) parameter.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``M(t, u)`` on the ordinary scale (underflows to 0 where the log form
        remains finite).
    """
    return np.exp(pareto_logimgf(t_val, alpha_val, xi_val, u_val))


def pareto_logimgf(t_val, alpha_val, xi_val, u_val):
    r"""Numeric log incomplete MGF for the Pareto distribution.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), ``<= 0``.
    alpha_val : float
        Shape (tail-index) parameter.
    xi_val : float
        Scale (minimum) parameter.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``, and
        ``-inf`` where ``u_val <= xi_val``.

    Raises
    ------
    ValueError
        If any ``t_val > 0``.

    Notes
    -----
    Computes

    .. math::

        \int_\xi^u e^{t\theta} p(\theta)\,d\theta
            = \alpha (s\xi)^{\alpha}
              \left[\Gamma(-\alpha, s\xi) - \Gamma(-\alpha, su)\right],
        \qquad s = -t,

    as a single integral via
    :func:`jumufraktiv.special.log_upper_gamma_scaled` to preserve accuracy as
    :math:`u \to \xi`.
    """
    return _log_expectation(0.0, t_val, u_val, alpha_val, xi_val)


# ---- JAX ----
def pareto_imgf_jax(t_val, alpha_val, xi_val, u_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("Pareto incomplete MGF")


def pareto_logimgf_jax(t_val, alpha_val, xi_val, u_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("Pareto log incomplete MGF")


# ============================================================
# Derivatives of the MGF
# ============================================================


def pareto_log_mgf_derivative(order, t_val, alpha_val, xi_val):
    r"""Log of ``D^order M(t)`` for the Pareto prior, vectorised.

    For :math:`s = -t > 0` and any real :math:`a \ge 0`,

    .. math::

       D^a M(t) = \alpha\, \xi^{\alpha} s^{\alpha - a}\, \Gamma(a - \alpha, s\xi).

    At :math:`t = 0` the value is the raw moment
    :math:`\mathbb{E}[\Theta^a] = \alpha \xi^a / (\alpha - a)`, which exists for
    :math:`a < \alpha`.

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative.
    t_val : float or array-like
        Evaluation point(s), ``<= 0``. Broadcast against ``order``.
    alpha_val : float
        Shape (tail-index) parameter.
    xi_val : float
        Scale (minimum) parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)`` in the broadcast shape of ``order`` and ``t_val``,
        and ``nan`` where ``t_val * xi_val`` leaves the range of float64.

    Raises
    ------
    ValueError
        If any order is negative, if any ``t_val > 0``, or if ``t_val = 0``
        meets an order greater than or equal to ``alpha_val``.
    """
    order = np.asarray(order, dtype=float)
    if np.any(order < 0.0):
        raise ValueError("derivative order must be non-negative")
    if np.any((np.asarray(t_val, dtype=float) == 0.0) & (order >= alpha_val)):
        raise ValueError(
            "E[Theta ** a] diverges for a >= alpha; derivative at t = 0 does not exist"
        )
    out = _log_expectation(order, t_val, np.inf, alpha_val, xi_val)
    kept = product_keeps_its_digits(np.asarray(t_val, dtype=float), xi_val)
    return np.where(kept, out, np.nan)[()]


# ============================================================
# Registry factory
# ============================================================


@register_prior("pareto")
def pareto_factory(params):
    """
    Build the registry specification for the Pareto prior.

    Parameters
    ----------
    params : dict
        Must contain ``alpha`` and ``xi``, both positive.

    Returns
    -------
    dict
        The specification, as returned by :func:`make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or not positive.
    """
    alpha_val, xi_val = read_hyperparameters("pareto", params, ("alpha", "xi"))

    # Build symbolic expressions using global symbols
    mgf_sym = pareto_imgf_symbolic(sp.oo)
    pdf_sym = sp.Piecewise(
        (alpha * xi**alpha / theta ** (alpha + 1), theta >= xi), (0, True)
    )
    imgf_sym = pareto_imgf_symbolic(u)

    # PERF: frozen once, not per call; see `make_prior_spec`.
    frozen = stats.pareto(b=alpha_val, scale=xi_val)

    # `frozen.logpdf` is the log of `frozen.pdf`, which underflows in the tail.
    log_scale = math.log(alpha_val) + alpha_val * math.log(xi_val)

    def logpdf(theta_val):
        theta_val = np.asarray(theta_val, dtype=float)
        inside = ~(theta_val < xi_val)  # nan stays nan
        log_theta = np.log(np.where(inside, theta_val, xi_val))
        return np.where(inside, log_scale - (alpha_val + 1.0) * log_theta, -np.inf)[()]

    # Substitute numeric parameter values
    subs_map = {alpha: alpha_val, xi: xi_val}
    mgf_sym = mgf_sym.subs(subs_map)
    pdf_sym = pdf_sym.subs(subs_map)
    imgf_sym = imgf_sym.subs(subs_map)

    return make_prior_spec(
        mgf_sym=mgf_sym,
        pdf_sym=pdf_sym,
        mgf=lambda t_val: pareto_mgf(t_val, alpha_val, xi_val),
        cgf=lambda t_val: pareto_cgf(t_val, alpha_val, xi_val),
        mgf_jax=lambda t_val: pareto_mgf_jax(t_val, alpha_val, xi_val),
        cgf_jax=lambda t_val: pareto_cgf_jax(t_val, alpha_val, xi_val),
        pdf_func=frozen.pdf,
        logpdf_func=logpdf,
        log_mgf_derivative=lambda order, t_val: pareto_log_mgf_derivative(
            order, t_val, alpha_val, xi_val
        ),
        # Incomplete MGF (truncated at u)
        # A power-law tail beats no exponential growth: int e^{t x} x^{-alpha-1}
        # diverges for every t > 0. M(0) = 1 exists, so the endpoint is
        # attained; anything strictly above it is refused.
        mgf_finite_below=0.0,
        imgf_sym=imgf_sym,
        imgf=lambda t_val, u_val: pareto_imgf(t_val, alpha_val, xi_val, u_val),
        logimgf=lambda t_val, u_val: pareto_logimgf(t_val, alpha_val, xi_val, u_val),
        # E[Theta^a] = alpha xi^a / (alpha - a) converges iff a < alpha, so the
        # bound is the tail index itself. Only consulted at t = 0.
        max_finite_moment=float(alpha_val),
        support=(xi_val, float("inf")),
        imgf_jax=lambda t_val, u_val: pareto_imgf_jax(t_val, alpha_val, xi_val, u_val),
        logimgf_jax=lambda t_val, u_val: pareto_logimgf_jax(
            t_val, alpha_val, xi_val, u_val
        ),
        params=params,
    )
