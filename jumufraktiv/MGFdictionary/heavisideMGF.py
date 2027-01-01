r"""Improper Heaviside prior MGF, CGF, incomplete MGF, and derivatives.

For threshold :math:`k \ge 0`, the improper flat density is
:math:`p(\theta) = 1` on :math:`\theta \ge k` and zero below. In place of an
MGF and a CGF it has the unnormalised Laplace transform and its logarithm, which
are finite for :math:`t < 0`:

.. math::

   M(t) = \int_k^\infty e^{t\theta}\,d\theta = -\frac{e^{kt}}{t},
   \qquad K(t) = kt - \log(-t).

Its derivative of any real order :math:`a \ge 0` is an upper incomplete gamma
function of order :math:`a + 1`.

The upper-truncated incomplete MGF :math:`\int_k^u e^{tx}\,dx` is finite for
every :math:`u`, so ``post_cdf``, ``post_quantile``, ``post_interval``, and
``post_sample`` are available for proper posteriors built with this prior. The
posterior is proper where :math:`b(y) > 0`. The evidence is refused, because it
is defined only up to the constant chosen for the density.
"""

import math

import jax.numpy as jnp
import numpy as np
import sympy as sp
from scipy.special import gammaln

from jumufraktiv.logsum import logminus
from jumufraktiv.MGFdictionary.uniformMGF import uniform_cgf_jax
from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.special import log_upper_gamma_scaled, product_keeps_its_digits
from jumufraktiv.symbols import param, t, theta, u

# ============================================================
# Canonical symbolic parameters
# ============================================================
k = param("k")


# ============================================================
# Numeric CGF / MGF (log-space stable core)
# ============================================================


def heaviside_cgf(t_val, k_val):
    """
    Numeric CGF for the Heaviside prior (vectorised).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s) (must be negative).
    k_val : float
        Threshold parameter.

    Returns
    -------
    float or numpy.ndarray
        log M(t).

    Raises
    ------
    ValueError
        If any t >= 0.
    """
    t_arr = np.asarray(t_val, dtype=float)
    if np.any(t_arr >= 0):
        raise ValueError("t must be negative for Heaviside MGF.")
    out = k_val * t_arr - np.log(-t_arr)
    return out if out.ndim else float(out)


def heaviside_mgf(t_val, k_val):
    """Numeric MGF, the exponential of :func:`heaviside_cgf`.

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), strictly negative.
    k_val : float
        Threshold parameter.

    Returns
    -------
    float or numpy.ndarray
        ``M(t)`` matching the shape of ``t_val``.
    """
    return np.exp(heaviside_cgf(t_val, k_val))


# ============================================================
# JAX versions
# ============================================================


def heaviside_cgf_jax(t_val, k_val):
    """
    JAX-compatible CGF for the Heaviside prior.

    Parameters
    ----------
    t_val : float or JAX array
        Evaluation point (must be negative).
    k_val : float
        Threshold parameter.

    Returns
    -------
    JAX array
        log M(t).
    """
    return k_val * t_val - jnp.log(-t_val)


def heaviside_mgf_jax(t_val, k_val):
    """JAX MGF, the exponential of :func:`heaviside_cgf_jax`.

    Parameters
    ----------
    t_val : float or jax.Array
        Evaluation point(s), strictly negative.
    k_val : float
        Threshold parameter.

    Returns
    -------
    jax.Array
        ``M(t)``.
    """
    return jnp.exp(heaviside_cgf_jax(t_val, k_val))


# ============================================================
# Numeric density. The prior is improper, so it does not integrate to 1.
# ============================================================


def heaviside_pdf(theta_val, k_val: float):
    """
    Numeric PDF for the Heaviside prior.

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s).
    k_val : float
        Threshold parameter.

    Returns
    -------
    float or numpy.ndarray
        1.0 where theta >= k, else 0.0, with the shape of ``theta_val``.
    """
    # `np.where`, not the Python conditional this trivial density invites.
    # `1.0 if theta_val >= k_val else 0.0` raises "truth value of an array with
    # more than one element is ambiguous" for any array longer than one, and
    # both the quadrature integrand and `prior.pdf_func` are handed vectors of
    # theta.
    return np.where(np.asarray(theta_val) >= k_val, 1.0, 0.0)[()]


def heaviside_logpdf(theta_val, k_val: float):
    """
    Numeric log-PDF for the Heaviside prior.

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s).
    k_val : float
        Threshold parameter.

    Returns
    -------
    float or numpy.ndarray
        0.0 where theta >= k, else -inf, with the shape of ``theta_val``.
    """
    return np.where(np.asarray(theta_val) >= k_val, 0.0, -np.inf)[()]


# ============================================================
# Incomplete MGF (upper-truncated at u)
# ============================================================
#
#     M(t, u) = int_k^u e^{t x} dx = (e^{t u} - e^{t k}) / t,   u >= k
#             = M(t) (1 - e^{t (u - k)}),
#
# which `post_cdf` and the methods built on it need. The prior is improper, but
# the truncated integral is finite for every u, and the ratio M(t, u) / M(t)
# that becomes the posterior CDF is a proper distribution function.
#
# Defined for t < 0 only, like the MGF itself: at t = 0 the denominator
# vanishes and M(t) diverges, so there is no ratio to take.


def heaviside_imgf_symbolic(u_sym):
    """Symbolic expression for the upper-truncated Heaviside MGF.

    Parameters
    ----------
    u_sym : sympy.Symbol
        Upper truncation point.

    Returns
    -------
    sympy.Expr
        ``(exp(t * Max(u, k)) - exp(t * k)) / t``.
    """
    return (sp.exp(t * sp.Max(u_sym, k)) - sp.exp(t * k)) / t


def heaviside_logimgf(t_val, k_val, u_val):
    """Numeric log incomplete MGF (vectorised, log-space stable).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), strictly negative.
    k_val : float
        Lower endpoint of the support.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``, and
        ``-inf`` where ``u <= k``.

    Raises
    ------
    ValueError
        If any ``t_val >= 0``, where the Heaviside MGF diverges.
    """
    t_arr, u_arr = np.broadcast_arrays(
        np.asarray(t_val, dtype=float), np.asarray(u_val, dtype=float)
    )
    if np.any(t_arr >= 0.0):
        raise ValueError(
            "the Heaviside prior's MGF exists only for t < 0; it is improper, "
            "so the integral diverges at and above the origin"
        )

    # `logminus(0, y)` is log(1 - e^y), and `-inf` where y >= 0, which is
    # u <= k.
    out = np.asarray(
        heaviside_cgf(t_arr, k_val) + logminus(0.0, t_arr * (u_arr - k_val))
    )
    return out if out.ndim else float(out)


def heaviside_imgf(t_val, k_val, u_val):
    """Numeric incomplete MGF (ordinary scale, vectorised)."""
    return np.exp(heaviside_logimgf(t_val, k_val, u_val))


def heaviside_logimgf_jax(t_val, k_val, u_val):
    """JAX log incomplete MGF.

    Notes
    -----
    Returns ``nan`` for ``t >= 0`` where the SciPy path raises, because a
    traced JAX computation cannot raise on runtime values.
    """
    # The uniform integral from k to u, whose derivatives are right near t = 0.
    # At u = inf that form is infinity minus infinity.
    bounded = jnp.isfinite(u_val)
    upper = jnp.where(bounded, jnp.maximum(u_val, k_val), k_val + 1.0)
    truncated = jnp.log(upper - k_val) + uniform_cgf_jax(t_val, k_val, upper)
    result = jnp.where(bounded, truncated, heaviside_cgf_jax(t_val, k_val))
    return jnp.where(t_val < 0.0, result, jnp.nan)


def heaviside_imgf_jax(t_val, k_val, u_val):
    """JAX incomplete MGF (ordinary scale)."""
    return jnp.exp(heaviside_logimgf_jax(t_val, k_val, u_val))


# ============================================================
# Derivatives of the MGF
# ============================================================


def heaviside_log_mgf_derivative(order, t_val, k_val):
    r"""Log of ``D^order M(t)`` for the Heaviside prior (vectorised).

    For :math:`s = -t > 0` and any real :math:`a \ge 0`,

    .. math::

       D^a M(t) = \int_k^\infty \theta^a e^{t\theta}\, d\theta
                = s^{-(a + 1)}\, \Gamma(a + 1, sk).

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative.
    t_val : float or array-like
        Evaluation point(s), strictly negative. Broadcast against ``order``.
    k_val : float
        Threshold parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)`` in the broadcast shape of ``order`` and ``t_val``,
        and ``nan`` where ``t_val * k_val`` leaves the range of float64.

    Raises
    ------
    ValueError
        If any order is negative or any ``t_val >= 0``.
    """
    shape = np.asarray(order, dtype=float) + 1.0
    t_arr = np.asarray(t_val, dtype=float)
    if np.any(shape < 1.0):
        raise ValueError("derivative order must be non-negative")
    if np.any(t_arr >= 0.0):
        raise ValueError("t must be negative for Heaviside MGF.")
    if k_val == 0.0:
        return (gammaln(shape) - shape * np.log(-t_arr))[()]
    with np.errstate(over="ignore"):
        z = -t_arr * k_val
    out = shape * math.log(k_val) + log_upper_gamma_scaled(shape, z)
    return np.where(product_keeps_its_digits(t_arr, k_val), out, np.nan)[()]


# ============================================================
# Registry factory
# ============================================================


@register_prior("heaviside")
def heaviside_factory(params):
    """
    Build the registry specification for the Heaviside prior.

    Parameters
    ----------
    params : dict
        Must contain ``k``, which is 0 or positive.

    Returns
    -------
    dict
        The specification, as returned by :func:`make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or outside its range.
    """
    (k_val,) = read_hyperparameters("heaviside", params, ("k",), positive=False)
    if k_val < 0.0:
        raise ValueError(f"Prior 'heaviside': k must be >= 0, got {k_val}.")

    # Build symbolic expressions using the global symbols
    mgf_sym = -sp.exp(k * t) / t
    pdf_sym = sp.Piecewise((1, theta >= k), (0, True))
    imgf_sym = heaviside_imgf_symbolic(u)

    # Substitute numeric parameter values into the symbolic expressions
    subs_map = {k: k_val}
    mgf_sym = mgf_sym.subs(subs_map)
    pdf_sym = pdf_sym.subs(subs_map)
    imgf_sym = imgf_sym.subs(subs_map)

    # Return the spec using make_prior_spec
    return make_prior_spec(
        mgf_sym=mgf_sym,
        pdf_sym=pdf_sym,
        # Without exponential decay the integral over (k, inf) diverges.
        is_proper=False,
        mgf_finite_below=0.0,
        support=(k_val, float("inf")),
        mgf=lambda t_val: heaviside_mgf(t_val, k_val),
        cgf=lambda t_val: heaviside_cgf(t_val, k_val),
        mgf_jax=lambda t_val: heaviside_mgf_jax(t_val, k_val),
        cgf_jax=lambda t_val: heaviside_cgf_jax(t_val, k_val),
        imgf_sym=imgf_sym,
        imgf=lambda t_val, u_val: heaviside_imgf(t_val, k_val, u_val),
        logimgf=lambda t_val, u_val: heaviside_logimgf(t_val, k_val, u_val),
        imgf_jax=lambda t_val, u_val: heaviside_imgf_jax(t_val, k_val, u_val),
        logimgf_jax=lambda t_val, u_val: heaviside_logimgf_jax(t_val, k_val, u_val),
        pdf_func=lambda x: heaviside_pdf(x, k_val),
        logpdf_func=lambda x: heaviside_logpdf(x, k_val),
        log_mgf_derivative=lambda order, t_val: heaviside_log_mgf_derivative(
            order, t_val, k_val
        ),
        params=params,
    )
