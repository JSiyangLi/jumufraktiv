"""
Pareto MGF and related functions for symbolic, numeric (SciPy) and JAX use.

This module provides the Pareto distribution in the MGF-marginalisable framework.
The MGF is expressed in terms of the exponential integral E_α(z).

The incomplete MGF (upper-truncated at u) is also provided.

Both the complete and the incomplete MGF need Γ(−α, z), an upper incomplete
gamma of *negative* order — the incomplete one as a difference of two. SciPy's
`gammaincc` is the regularised form and is defined only for a positive first
argument, so it cannot supply it. `jumufraktiv.special` does, for both.

**Numerical notes:**

- `pareto_cgf` and `pareto_logimgf` are computed in log space, so they stay
  finite where Γ(−α, z) itself underflows float64.

- The difference in `pareto_logimgf` is evaluated as one integral over
  `[xi, u]`, which keeps its digits as `u` approaches `xi`.

- JAX has neither an incomplete gamma at negative order nor an exponential
  integral at real order, so every JAX entry point here raises
  `NotImplementedError`. Use a SciPy backend for a Pareto prior.

Symbolic and numeric (SciPy) backends are supported.
"""

import math

import numpy as np
import scipy.stats as stats
import sympy as sp

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.special import Expint, log_upper_gamma_scaled, refuse_jax
from jumufraktiv.symbols import param, t, theta, u

# ============================================================
# Canonical symbolic parameters
# ============================================================
alpha = param("alpha")
xi = param("xi")


# ============================================================
# Numeric CGF / MGF (using scipy)
# ============================================================


def pareto_cgf(t_val, alpha_val, xi_val):
    """
    Numeric CGF for the Pareto distribution (log-space stable, vectorised).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s) (must be <= 0).
    alpha_val : float
        Shape parameter.
    xi_val : float
        Scale parameter.

    Returns
    -------
    float or numpy.ndarray
        log M(t), with the shape of `t_val`.

    Raises
    ------
    ValueError
        If any t > 0.

    Notes
    -----
    ``M(t) = alpha z**alpha Gamma(-alpha, z)`` with ``z = -xi t``, and the
    product of the last two factors is what
    :func:`jumufraktiv.special.log_upper_gamma_scaled` returns.
    """
    return pareto_logimgf(t_val, alpha_val, xi_val, np.inf)


def pareto_mgf(t_val, alpha_val, xi_val):
    """
    Numeric MGF, the exponential of :func:`pareto_cgf`.

    That function documents the arguments.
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
    """
    Numeric incomplete MGF, the exponential of :func:`pareto_logimgf`.

    That function documents the arguments. This one underflows to 0 where the
    logarithm is still finite.
    """
    return np.exp(pareto_logimgf(t_val, alpha_val, xi_val, u_val))


def pareto_logimgf(t_val, alpha_val, xi_val, u_val):
    """
    Numeric log-incomplete MGF for the Pareto distribution.

    Parameters
    ----------
    t_val : float or array
        Evaluation point (must be <= 0).
    alpha_val : float
        Shape parameter.
    xi_val : float
        Scale parameter.
    u_val : float or array
        Upper truncation point.

    Returns
    -------
    float or array
        log of the incomplete MGF.

    Notes
    -----
    The quantity is

    .. math::

        \\int_\\xi^u e^{t\\theta} p(\\theta)\\,d\\theta
            = \\alpha (s\\xi)^{\\alpha}
              \\left[\\Gamma(-\\alpha, s\\xi) - \\Gamma(-\\alpha, su)\\right],
        \\qquad s = -t,

    and ``-inf`` for ``u <= xi``. The two terms approach each other as ``u``
    approaches ``xi``, so the difference is evaluated as one integral; see
    :func:`jumufraktiv.special.log_upper_gamma_scaled`.
    """
    t_arr = np.asarray(t_val, dtype=float)
    if np.any(t_arr > 0):
        raise ValueError("MGF of Pareto distribution exists only for t <= 0")

    with np.errstate(over="ignore"):
        span = np.maximum((np.asarray(u_val, dtype=float) - xi_val) / xi_val, 0.0)
    return math.log(alpha_val) + log_upper_gamma_scaled(
        -alpha_val, -xi_val * t_arr, span
    )


# ---- JAX ----
def pareto_imgf_jax(t_val, alpha_val, xi_val, u_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("Pareto incomplete MGF")


def pareto_logimgf_jax(t_val, alpha_val, xi_val, u_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("Pareto log incomplete MGF")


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
