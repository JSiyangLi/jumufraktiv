r"""Gamma prior MGF, CGF, incomplete MGF, and derivatives.

For rate parameter :math:`\beta > 0` and shape :math:`\alpha > 0`, the Gamma
density on :math:`\theta > 0` is

.. math::

   p(\theta; \alpha, \beta) = \frac{\beta^\alpha}{\Gamma(\alpha)}\,
                              \theta^{\alpha - 1} e^{-\beta\theta}.

Its MGF and CGF for :math:`t < \beta` are
:math:`M(t) = (\beta / (\beta - t))^\alpha` and
:math:`K(t) = \alpha\,(\log\beta - \log(\beta - t))`. The upper-truncated
incomplete MGF is

.. math::

   M_{\mathrm{inc}}(t; \alpha, \beta, u)
       = \left(\frac{\beta}{\beta - t}\right)^\alpha
         \frac{\gamma(\alpha, (\beta - t) u)}{\Gamma(\alpha)},
   \qquad t < \beta,\ u > 0,

provided in symbolic, NumPy/SciPy, and JAX forms. Log-scale routines stay
finite where the ordinary scale underflows float64.
"""

import math

import jax.numpy as jnp
import numpy as np
import sympy as sp
from jax.scipy import special as jsp
from numpy.typing import ArrayLike
from scipy.special import gammaln
from scipy.stats import gamma as scipy_gamma

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.special import log_gammainc, log_gammainc_jax
from jumufraktiv.symbols import param, t, theta, u

# ============================================================
# Canonical symbolic parameters (shared system)
# ============================================================
alpha = param("alpha")
beta = param("beta")


# ============================================================
# Incomplete MGF (upper-truncated at u) for Gamma distribution
# ============================================================

# ---- Symbolic ----


def gamma_imgf_symbolic(u_sym):
    """
    Symbolic expression for the upper-truncated Gamma MGF.

    Parameters
    ----------
    u_sym : sympy.Symbol
        Upper truncation point.

    Returns
    -------
    sympy.Expr
        (β/(β−t))^α * γ(α, (β−t)u) / Γ(α).
    """
    return (beta / (beta - t)) ** alpha * (
        sp.lowergamma(alpha, (beta - t) * u_sym) / sp.gamma(alpha)
    )


# ---- Numeric (SciPy) ----


def gamma_imgf(t_val, alpha_val, beta_val, u_val):
    """Numeric incomplete MGF, the exponential of :func:`gamma_logimgf`.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), strictly less than ``beta_val``.
    alpha_val : float
        Shape parameter.
    beta_val : float
        Rate parameter.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``M(t, u)`` on the ordinary scale (underflows to 0 where the log form
        remains finite).
    """
    return np.exp(gamma_logimgf(t_val, alpha_val, beta_val, u_val))


def gamma_logimgf(t_val, alpha_val, beta_val, u_val):
    """Numeric log incomplete MGF (vectorised, log-space stable).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), strictly less than ``beta_val``.
    alpha_val : float
        Shape parameter.
    beta_val : float
        Rate parameter.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``.

    Raises
    ------
    ValueError
        If any ``t_val >= beta_val``.
    """
    s = beta_val - t_val
    if np.any(s <= 0):
        raise ValueError("t must be strictly less than beta for all elements")
    log_factor = alpha_val * (np.log(beta_val) - np.log(s))
    return log_factor + log_gammainc(alpha_val, s * np.maximum(u_val, 0.0))


# ---- JAX ----


def _near_zero_jax(t_val, alpha_val, beta_val, end):
    """The incomplete MGF for a small ``s u``, with ``s = beta - t``.

    There the closed form is a product of ``s**-alpha`` and a term near
    ``s**alpha``, whose derivatives in ``t`` are far larger than those of the
    result. Here the power is left out, and the rest is the integral of
    ``v**(alpha-1) exp(-s u v)`` over ``0 < v < 1``.

    Returns
    -------
    small : JAX array of bool
        Whether this form applies.
    log_power, integral : JAX array
        The incomplete MGF is ``exp(log_power) * integral``.
    """
    x = (beta_val - t_val) * end
    small = jnp.abs(x) < 1.0
    x = jnp.where(small, x, 0.0)
    integral = 0.0
    for k in range(18, -1, -1):
        integral = integral * -x + 1.0 / (math.factorial(k) * (alpha_val + k))
    # The logarithm of 0 is replaced before it is taken, not after: its
    # derivatives would otherwise be nan.
    inside = end > 0.0
    log_end = jnp.log(jnp.where(inside, beta_val * end, 1.0))
    log_power = jnp.where(
        inside, alpha_val * log_end - jsp.gammaln(alpha_val), -jnp.inf
    )
    return small, log_power, integral


def gamma_imgf_jax(t_val, alpha_val, beta_val, u_val):
    """JAX incomplete MGF on the ordinary scale.

    Parameters
    ----------
    t_val : float or jax.Array
        Evaluation point(s), strictly less than ``beta_val`` (not checked).
    alpha_val : float
        Shape parameter.
    beta_val : float
        Rate parameter.
    u_val : float or jax.Array
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    jax.Array
        ``M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``.
    """
    s = beta_val - t_val
    end = jnp.maximum(u_val, 0.0)
    small, log_power, integral = _near_zero_jax(t_val, alpha_val, beta_val, end)
    body = (beta_val / s) ** alpha_val * jsp.gammainc(alpha_val, s * end)
    return jnp.where(small, jnp.exp(log_power) * integral, body)


def gamma_logimgf_jax(t_val, alpha_val, beta_val, u_val):
    """JAX log incomplete MGF.

    Parameters
    ----------
    t_val : float or jax.Array
        Evaluation point(s), strictly less than ``beta_val`` (not checked).
    alpha_val : float
        Shape parameter.
    beta_val : float
        Rate parameter.
    u_val : float or jax.Array
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    jax.Array
        ``log M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``.
    """
    s = beta_val - t_val
    end = jnp.maximum(u_val, 0.0)
    small, log_power, integral = _near_zero_jax(t_val, alpha_val, beta_val, end)
    log_factor = alpha_val * (jnp.log(beta_val) - jnp.log(s))
    body = log_factor + log_gammainc_jax(alpha_val, s * end)
    return jnp.where(small, log_power + jnp.log(integral), body)


# ============================================================
# Derivatives of the MGF
# ============================================================


def _stirling_correction(x: float | np.ndarray) -> float | np.ndarray:
    """``log Γ(x)`` beyond ``(x - 1/2) log x - x + log(2π)/2``, for ``x >= 100``."""
    return (1.0 - (1.0 - 2.0 / (7.0 * x**2)) / (30.0 * x**2)) / (12.0 * x)


def gamma_log_mgf_derivative(
    order: ArrayLike, t_val: ArrayLike, alpha_val: float, beta_val: float
) -> float | np.ndarray:
    r"""Log of ``D^order M(t)`` for the Gamma prior (vectorised).

    Uses :math:`D^a M(t) = \frac{\Gamma(\alpha + a)}{\Gamma(\alpha)}\,
    \beta^\alpha (\beta - t)^{-(\alpha + a)}` for any real :math:`a \ge 0`.

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative.
    t_val : float or array-like
        Evaluation point(s), strictly less than ``beta_val``. Broadcast against
        ``order``.
    alpha_val : float
        Shape parameter.
    beta_val : float
        Rate parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)`` in the broadcast shape of ``order`` and ``t_val``.

    Raises
    ------
    ValueError
        If any order is negative or any ``t_val >= beta_val``.
    """
    order = np.asarray(order, dtype=float)
    s = beta_val - np.asarray(t_val, dtype=float)
    if np.any(order < 0):
        raise ValueError("derivative order must be non-negative")
    if np.any(s <= 0):
        raise ValueError("t must be strictly less than beta for all elements")
    total = alpha_val + order
    if alpha_val < 100.0:
        log_rising = gammaln(total) - gammaln(alpha_val)
    else:
        # The difference of two large log-Gammas loses the digits they share, so
        # Stirling's series is subtracted term by term. What it omits is below
        # 1e-17 here.
        log_rising = (
            (alpha_val - 0.5) * np.log1p(order / alpha_val)
            + order * (np.log(total) - 1.0)
            + _stirling_correction(total)
            - _stirling_correction(alpha_val)
        )
    # `log1p` for a small t / beta, and the exact difference beta - t near beta.
    ratio = np.asarray(t_val, dtype=float) / beta_val
    log_mgf = -alpha_val * np.where(
        ratio < 0.5, np.log1p(-np.minimum(ratio, 0.5)), np.log(s / beta_val)
    )
    return (log_rising + log_mgf - order * np.log(s))[()]


# ============================================================
# Registry factory
# ============================================================


@register_prior("gamma")
def gamma_factory(params):
    """Build the registry specification for the Gamma prior.

    Parameters
    ----------
    params : dict
        Must contain ``alpha`` (shape) and ``beta`` (rate), both positive.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown, or not positive.
    """
    alpha_val, beta_val = read_hyperparameters("gamma", params, ("alpha", "beta"))

    # Build symbolic expressions using the global symbols
    mgf_sym = (beta / (beta - t)) ** alpha
    pdf_sym = (
        (beta**alpha / sp.gamma(alpha)) * theta ** (alpha - 1) * sp.exp(-beta * theta)
    )
    imgf_sym = gamma_imgf_symbolic(u)

    # PERF: frozen once, not per call; see `make_prior_spec`.
    frozen = scipy_gamma(a=alpha_val, scale=1.0 / beta_val)

    # Substitute numeric parameter values into the symbolic expressions
    subs_map = {alpha: alpha_val, beta: beta_val}
    mgf_sym = mgf_sym.subs(subs_map)
    pdf_sym = pdf_sym.subs(subs_map)
    imgf_sym = imgf_sym.subs(subs_map)

    # Return the spec using make_prior_spec
    return make_prior_spec(
        mgf_sym=mgf_sym,
        pdf_sym=pdf_sym,
        # E[Theta^a] = Gamma(a+alpha)/(beta^a Gamma(alpha)) is finite for every
        # a >= 0, so no order is inadmissible at t = 0.
        max_finite_moment=float("inf"),
        support=(0.0, float("inf")),
        mgf=lambda t_val: np.exp(
            gamma_log_mgf_derivative(0.0, t_val, alpha_val, beta_val)
        ),
        cgf=lambda t_val: gamma_log_mgf_derivative(0.0, t_val, alpha_val, beta_val),
        # Beyond the domain a negative base to a whole power would give a number.
        mgf_jax=lambda t_val: jnp.where(
            t_val < beta_val,
            (beta_val / (beta_val - jnp.asarray(t_val))) ** alpha_val,
            jnp.nan,
        ),
        cgf_jax=lambda t_val: (
            alpha_val * (jnp.log(beta_val) - jnp.log(beta_val - t_val))
        ),
        pdf_func=frozen.pdf,
        logpdf_func=frozen.logpdf,
        log_mgf_derivative=lambda order, t_val: gamma_log_mgf_derivative(
            order, t_val, alpha_val, beta_val
        ),
        # ---- Incomplete MGF (truncated at u) ----
        # M(t) = (beta/(beta-t))**alpha is finite exactly for t < beta; at
        # t = beta the denominator vanishes and the integral diverges.
        mgf_finite_below=beta_val,
        imgf_sym=imgf_sym,
        imgf=lambda t_val, u_val: gamma_imgf(t_val, alpha_val, beta_val, u_val),
        logimgf=lambda t_val, u_val: gamma_logimgf(t_val, alpha_val, beta_val, u_val),
        imgf_jax=lambda t_val, u_val: gamma_imgf_jax(t_val, alpha_val, beta_val, u_val),
        logimgf_jax=lambda t_val, u_val: gamma_logimgf_jax(
            t_val, alpha_val, beta_val, u_val
        ),
        params=params,
    )
