r"""Broken power-law (double Pareto) prior MGF, CGF, iMGF, and derivatives.

On :math:`\theta \ge g_1`, the two-component broken power-law density is

.. math::

   p(\theta) &= \frac{\gamma_1}{g_1}
                \left(\frac{\theta}{g_1}\right)^{-(\gamma_1 + 1)}
                \mathbf{1}\{g_1 \le \theta < g_2\} \\
             &\quad + \left(\frac{g_2}{g_1}\right)^{-\gamma_1}
                      \frac{\gamma_2}{g_2}
                      \left(\frac{\theta}{g_2}\right)^{-(\gamma_2 + 1)}
                      \mathbf{1}\{\theta \ge g_2\},

where :math:`g_1 < g_2` are the minimum and breakpoint and
:math:`\gamma_1, \gamma_2 > 0` are the two tail indices. For :math:`s = -t > 0`,
its MGF is

.. math::

   M(t) = \gamma_1\left[E_{1+\gamma_1}(s g_1)
          - \left(\frac{g_1}{g_2}\right)^{\gamma_1} E_{1+\gamma_1}(s g_2)\right]
          + \gamma_2 \left(\frac{g_1}{g_2}\right)^{\gamma_1} E_{1+\gamma_2}(s g_2),

with :math:`M(0) = 1`. The MGF is finite only for :math:`t \le 0`, and
:math:`\mathbb{E}[\Theta^a]` is finite only for :math:`a < \gamma_2`. The
bracketed integral over :math:`[g_1, g_2]` is represented as a single
:class:`jumufraktiv.special.Expint` to avoid cancellation. JAX entry points
raise ``NotImplementedError`` because JAX lacks negative-order incomplete
gamma functions and real-order exponential integrals.
"""

import math

import numpy as np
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
gamma1 = param("gamma1")
gamma2 = param("gamma2")
g1 = param("g1")
g2 = param("g2")


# ============================================================
# The one integral behind every numeric function here
# ============================================================
def _log_expectation(order, t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """``log E[theta**order e^{t theta}; theta <= u]`` for ``t <= 0``.

    Each piece is a power law over an interval, so it is an incomplete gamma
    scaled by its own lower limit: ``x = theta / g1`` below the break and
    ``x = theta / g2`` above it.
    """
    order = np.asarray(order, dtype=float)
    t_val = np.asarray(t_val, dtype=float)
    u_val = np.asarray(u_val, dtype=float)
    if np.any(t_val > 0.0):
        raise ValueError("MGF of broken power law exists only for t <= 0")

    with np.errstate(over="ignore"):
        span1 = np.maximum((np.minimum(u_val, g2_val) - g1_val) / g1_val, 0.0)
        span2 = np.maximum((u_val - g2_val) / g2_val, 0.0)
        z1, z2 = -t_val * g1_val, -t_val * g2_val

    below = (
        math.log(gamma1_val)
        + order * math.log(g1_val)
        + log_upper_gamma_scaled(order - gamma1_val, z1, span1)
    )
    above = (
        math.log(gamma2_val)
        - gamma1_val * math.log1p((g2_val - g1_val) / g1_val)
        + order * math.log(g2_val)
        + log_upper_gamma_scaled(order - gamma2_val, z2, span2)
    )
    # A nan truncation gives nan, which `logaddexp` would also warn about.
    with np.errstate(invalid="ignore"):
        out = np.logaddexp(below, above)
    return out if out.ndim else float(out)


# ============================================================
# Numeric CGF / MGF
# ============================================================
def broken_power_law_cgf(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric CGF of the broken power-law prior, vectorised.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), ``<= 0``.
    gamma1_val, gamma2_val : float
        Power-law slopes below and above the break.
    g1_val, g2_val : float
        Population minimum and breakpoint.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t)`` matching the shape of ``t_val`` (``0.0`` at ``t = 0``).

    Raises
    ------
    ValueError
        If any ``t_val > 0``, where the MGF diverges.
    """
    out = _log_expectation(0.0, t_val, np.inf, gamma1_val, gamma2_val, g1_val, g2_val)
    out = np.where(np.asarray(t_val) == 0.0, 0.0, out)
    return out if out.ndim else float(out)


def broken_power_law_mgf(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric MGF of the broken power-law prior, vectorised.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), ``<= 0``.
    gamma1_val, gamma2_val : float
        Power-law slopes below and above the break.
    g1_val, g2_val : float
        Population minimum and breakpoint.

    Returns
    -------
    float or numpy.ndarray
        ``M(t)`` matching the shape of ``t_val`` (underflows to 0 where
        :func:`broken_power_law_cgf` remains finite).
    """
    return np.exp(broken_power_law_cgf(t_val, gamma1_val, gamma2_val, g1_val, g2_val))


# ============================================================
# Numeric PDF / log-PDF
# ============================================================
def broken_power_law_logpdf(theta_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric log-density of the broken power-law prior, vectorised.

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s).
    gamma1_val, gamma2_val : float
        Power-law slopes below and above the break.
    g1_val, g2_val : float
        Population minimum and breakpoint.

    Returns
    -------
    float or numpy.ndarray
        Log-density matching the shape of ``theta_val``, and ``-inf`` below
        ``g1_val``.

    Notes
    -----
    Written in ``theta / g1`` and ``theta / g2`` so that unscaled powers such
    as ``g1**gamma1`` do not overflow float64 for steep slopes or small scales.
    """
    theta_arr = np.asarray(theta_val, dtype=float)
    # Points below the support are masked; g1 there only avoids a log warning.
    log_theta = np.log(np.maximum(theta_arr, g1_val))
    log_g1, log_g2 = math.log(g1_val), math.log(g2_val)
    below = math.log(gamma1_val) - log_g1 - (gamma1_val + 1.0) * (log_theta - log_g1)
    above = (
        math.log(gamma2_val)
        - log_g2
        - gamma1_val * (log_g2 - log_g1)
        - (gamma2_val + 1.0) * (log_theta - log_g2)
    )
    out = np.where(theta_arr >= g2_val, above, below)
    out = np.where(theta_arr < g1_val, -np.inf, out)
    return out if out.ndim else float(out)


def broken_power_law_pdf(theta_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric density of the broken power-law prior, vectorised.

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s).
    gamma1_val, gamma2_val : float
        Power-law slopes below and above the break.
    g1_val, g2_val : float
        Population minimum and breakpoint.

    Returns
    -------
    float or numpy.ndarray
        Density matching the shape of ``theta_val``, and ``0`` below
        ``g1_val``.
    """
    return np.exp(
        broken_power_law_logpdf(theta_val, gamma1_val, gamma2_val, g1_val, g2_val)
    )


# ============================================================
# Symbolic expressions
# ============================================================
def broken_power_law_mgf_symbolic():
    """
    Symbolic MGF of the broken power-law prior.

    Returns
    -------
    sympy.Expr
        The formula of the module docstring. The integral between the two
        breaks is one :class:`~jumufraktiv.special.Expint`, so derivatives of
        an order between the slopes have their finite value at ``t = 0``.
    """
    return broken_power_law_imgf_symbolic(sp.oo)


def broken_power_law_pdf_symbolic():
    """
    Symbolic density of the broken power-law prior.

    Returns
    -------
    sympy.Expr
        The density of the module docstring, 0 outside ``theta >= g1``.
    """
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
    """
    Symbolic upper-truncated MGF of the broken power-law prior.

    Parameters
    ----------
    u_sym : sympy.Expr
        Upper truncation point.

    Returns
    -------
    sympy.Expr
        ``int_{g1}^{u} exp(t theta) p(theta) dtheta``, which is 0 for
        ``u <= g1``.
    """
    span1 = sp.Min(sp.Max(u_sym - g1, 0), g2 - g1) / g1
    span2 = sp.Max(u_sym - g2, 0) / g2
    below = gamma1 * Expint(1 + gamma1, -g1 * t, span1)
    above = gamma2 * (g1 / g2) ** gamma1 * Expint(1 + gamma2, -g2 * t, span2)
    return below + above


# ============================================================
# Numeric incomplete MGF (upper-truncated at u)
# ============================================================
def broken_power_law_logimgf(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric log incomplete MGF of the broken power-law prior, vectorised.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), ``<= 0``.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.
    gamma1_val, gamma2_val : float
        Power-law slopes below and above the break.
    g1_val, g2_val : float
        Population minimum and breakpoint.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``
        (``-inf`` where ``u <= g1``, and the CGF at ``u = inf``).

    Raises
    ------
    ValueError
        If any ``t_val > 0``, where the MGF diverges.
    """
    return _log_expectation(0.0, t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val)


def broken_power_law_imgf(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Numeric incomplete MGF of the broken power-law prior, vectorised.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), ``<= 0``.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.
    gamma1_val, gamma2_val : float
        Power-law slopes below and above the break.
    g1_val, g2_val : float
        Population minimum and breakpoint.

    Returns
    -------
    float or numpy.ndarray
        ``M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``.
    """
    return np.exp(
        broken_power_law_logimgf(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val)
    )


# ============================================================
# Derivatives of the MGF
# ============================================================
def broken_power_law_log_mgf_derivative(
    order, t_val, gamma1_val, gamma2_val, g1_val, g2_val
):
    r"""Log of ``D^order M(t)`` for the broken power-law prior, vectorised.

    For :math:`t = -c < 0` the derivative is

    .. math::

       D^a M(-c) = c^{-a} \left\{
           \gamma_1 z_1^{\gamma_1}
           \big[\Gamma(a - \gamma_1, z_1) - \Gamma(a - \gamma_1, z_2)\big]
           + \gamma_2 (g_1 / g_2)^{\gamma_1} z_2^{\gamma_2}
             \Gamma(a - \gamma_2, z_2)
       \right\},

    with :math:`z_1 = c g_1` and :math:`z_2 = c g_2`. At :math:`t = 0` the
    value is the raw moment :math:`\mathbb{E}[\Theta^a]`, which exists for
    :math:`a < \gamma_2`.

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative.
    t_val : float or array-like
        Evaluation point(s), ``<= 0``. Broadcast against ``order``.
    gamma1_val, gamma2_val : float
        Power-law slopes.
    g1_val, g2_val : float
        Population minimum and breakpoint.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)`` in the broadcast shape of ``order`` and ``t_val``,
        and ``nan`` where ``t_val * g1_val`` or ``t_val * g2_val`` leaves the
        range of float64.

    Raises
    ------
    ValueError
        If any order is negative, if any ``t_val > 0``, or if ``t_val = 0``
        meets an order greater than or equal to ``gamma2_val``.
    """
    order = np.asarray(order, dtype=float)
    if np.any(order < 0.0):
        raise ValueError("derivative order must be non-negative")
    if np.any((np.asarray(t_val, dtype=float) == 0.0) & (order >= gamma2_val)):
        raise ValueError(
            "E[Theta ** a] diverges for a >= gamma2; derivative at t = 0 does not exist"
        )
    out = _log_expectation(order, t_val, np.inf, gamma1_val, gamma2_val, g1_val, g2_val)
    t_arr = np.asarray(t_val, dtype=float)
    kept = product_keeps_its_digits(t_arr, g1_val)
    kept &= product_keeps_its_digits(t_arr, g2_val)
    return np.where(kept, out, np.nan)[()]


# ============================================================
# JAX versions
# ============================================================
def broken_power_law_cgf_jax(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("broken power-law CGF")


def broken_power_law_mgf_jax(t_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("broken power-law MGF")


def broken_power_law_imgf_jax(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("broken power-law incomplete MGF")


def broken_power_law_logimgf_jax(t_val, u_val, gamma1_val, gamma2_val, g1_val, g2_val):
    """Refuse: see :func:`jumufraktiv.special.refuse_jax`."""
    refuse_jax("broken power-law log incomplete MGF")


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

    Returns
    -------
    dict
        The specification, as returned by :func:`make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or outside its range.
    """
    values = read_hyperparameters(
        "broken power law", params, ("gamma1", "gamma2", "g1", "g2")
    )
    _, gamma2_val, g1_val, g2_val = values
    if g2_val <= g1_val:
        raise ValueError(
            f"Prior 'broken power law': g1 and g2 must satisfy 0 < g1 < g2, got "
            f"g1 = {g1_val} and g2 = {g2_val}."
        )

    subs_map = dict(zip((gamma1, gamma2, g1, g2), values, strict=True))
    mgf_sym = broken_power_law_mgf_symbolic().subs(subs_map)
    pdf_sym = broken_power_law_pdf_symbolic().subs(subs_map)
    imgf_sym = broken_power_law_imgf_symbolic(u).subs(subs_map)

    return make_prior_spec(
        mgf_sym=mgf_sym,
        pdf_sym=pdf_sym,
        mgf=lambda t_val: broken_power_law_mgf(t_val, *values),
        cgf=lambda t_val: broken_power_law_cgf(t_val, *values),
        mgf_jax=lambda t_val: broken_power_law_mgf_jax(t_val, *values),
        cgf_jax=lambda t_val: broken_power_law_cgf_jax(t_val, *values),
        pdf_func=lambda theta_val: broken_power_law_pdf(theta_val, *values),
        logpdf_func=lambda theta_val: broken_power_law_logpdf(theta_val, *values),
        log_mgf_derivative=lambda order, t_val: broken_power_law_log_mgf_derivative(
            order, t_val, *values
        ),
        mgf_finite_below=0.0,
        imgf_sym=imgf_sym,
        imgf=lambda t_val, u_val: broken_power_law_imgf(t_val, u_val, *values),
        logimgf=lambda t_val, u_val: broken_power_law_logimgf(t_val, u_val, *values),
        max_finite_moment=gamma2_val,
        support=(g1_val, float("inf")),
        # The density jumps here unless the two slopes are equal.
        breakpoints=(g2_val,),
        imgf_jax=lambda t_val, u_val: broken_power_law_imgf_jax(t_val, u_val, *values),
        logimgf_jax=lambda t_val, u_val: broken_power_law_logimgf_jax(
            t_val, u_val, *values
        ),
        params=params,
    )
