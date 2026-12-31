r"""Inverse Gaussian prior MGF, CGF, incomplete MGF, and derivatives.

For mean :math:`\mu > 0` and shape :math:`\lambda > 0`, the inverse Gaussian
density on :math:`\theta > 0` is

.. math::

   p(\theta; \mu, \lambda)
       = \sqrt{\frac{\lambda}{2\pi\theta^3}}
         \exp\!\left(-\frac{\lambda(\theta - \mu)^2}{2\mu^2\theta}\right),

with variance :math:`\mu^3 / \lambda`. Its MGF for
:math:`t \le \lambda / (2\mu^2)` is

.. math::

   M(t) = \exp\!\left(\frac{\lambda}{\mu}\big(1 - r(t)\big)\right),
   \qquad r(t) = \sqrt{1 - \frac{2\mu^2 t}{\lambda}}.

Exponential tilting stays within the inverse Gaussian family with tilted mean
:math:`m = \mu / r(t)` and unchanged shape :math:`\lambda`, yielding closed
forms for fractional derivatives of any real order :math:`a \ge 0` (via
modified Bessel functions) and for the incomplete MGF (via two normal CDFs).
Parameters are named ``mu`` and ``lam`` because ``lambda`` is a Python keyword.
"""

from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp
from jax.scipy.special import log_ndtr as jax_log_ndtr
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike
from scipy.special import kve, log_ndtr

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.symbols import param, t, theta, u

# ============================================================
# Canonical symbolic parameters (shared system)
# ============================================================
mu = param("mu")
lam = param("lam")


def _root(t_val: Any, mu_val: Any, lam_val: Any, xp: ModuleType) -> Any:
    """``r(t)``, for either array module.

    At the edge of the domain its square can round to just below zero, which is
    taken as zero. Further out it stays NaN. NumPy values just above zero are
    taken as zero too, so that the edge is recognised. JAX ones are left alone, so
    that a derivative taken next to the edge keeps its size.
    """
    square = xp.asarray(1.0 - 2.0 * mu_val**2 * t_val / lam_val)
    margin = 4.0 * np.finfo(square.dtype).eps
    at_edge = (square > -margin) & (square < (margin if xp is np else 0.0))
    return xp.sqrt(xp.where(at_edge, 0.0, square))


def _check_domain(t_val: ArrayLike, mu_val: Any, lam_val: Any) -> None:
    """Refuse a ``t`` beyond the MGF's domain, ``t <= λ / (2 μ²)``."""
    with np.errstate(invalid="ignore"):
        root = _root(np.asarray(t_val, dtype=float), mu_val, lam_val, np)
    if np.any(np.isnan(root)):
        raise ValueError(
            "the inverse Gaussian MGF is finite only for t <= lam / (2 mu^2)"
        )


# ============================================================
# CGF and density
# ============================================================
def _cgf(t_val: Any, mu_val: Any, lam_val: Any, xp: ModuleType) -> Any:
    """``log M(t) = 2 μ t / (1 + r(t))``, for either array module.

    Not written as ``(λ/μ)(1 - r)``: that subtracts nearly equal numbers when
    ``t`` is small against ``λ/μ²`` and loses the digits they share.
    """
    root = _root(t_val, mu_val, lam_val, xp)
    return 2.0 * mu_val * t_val / (1.0 + root)


def inverse_gaussian_cgf(
    t_val: ArrayLike, mu_val: float, lam_val: float
) -> float | np.ndarray:
    """Numeric CGF ``log M(t)`` of the inverse Gaussian prior (vectorised).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), at most ``lam_val / (2 * mu_val**2)``.
    mu_val : float
        Mean parameter.
    lam_val : float
        Shape parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t)`` matching the shape of ``t_val``.

    Raises
    ------
    ValueError
        If any ``t_val`` lies beyond the MGF's domain.
    """
    _check_domain(t_val, mu_val, lam_val)
    return _cgf(np.asarray(t_val, dtype=float), mu_val, lam_val, np)[()]


def inverse_gaussian_logpdf(
    theta_val: ArrayLike, mu_val: float, lam_val: float
) -> float | np.ndarray:
    """Numeric log-density of the inverse Gaussian prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s); the density is zero for ``theta_val <= 0``.
    mu_val : float
        Mean parameter.
    lam_val : float
        Shape parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log p(theta)`` matching the shape of ``theta_val``.
    """
    x = np.asarray(theta_val, dtype=float)
    positive = x > 0.0
    safe = np.where(positive, x, 1.0)
    # `safe / mu - 1` before squaring, so that a large `theta` cannot overflow
    # in a square that the division by `theta` would have brought back.
    deviation = safe / mu_val - 1.0
    out = 0.5 * (
        np.log(lam_val) - np.log(2.0 * np.pi) - 3.0 * np.log(safe)
    ) - 0.5 * lam_val * deviation * (deviation / safe)
    return np.where(positive, out, -np.inf)[()]


# ============================================================
# Derivatives of the MGF
# ============================================================
def inverse_gaussian_log_mgf_derivative(
    order: ArrayLike, t_val: ArrayLike, mu_val: ArrayLike, lam_val: ArrayLike
) -> float | np.ndarray:
    """
    Log of ``D^order M(t)`` for the inverse Gaussian prior (vectorised).

    With ``m = μ / r(t)`` and ``z = λ / m``,

        D^a M(t) = M(t) * m^a * K_{a-1/2}(z) / K_{1/2}(z),

    which is ``M(t)`` times the ``a``-th moment of the tilted distribution
    IG(m, λ), and holds for every real ``a >= 0``.

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative and not necessarily integer.
    t_val : float or array-like
        Evaluation point(s), at most ``lam_val / (2 mu_val**2)``. The endpoint
        itself is admissible only at order zero.
    mu_val : float or array-like
        Mean.
    lam_val : float or array-like
        Shape. All four arguments broadcast together, so one call can serve
        many hyperparameter values.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)``, in the broadcast shape of the arguments.

    Raises
    ------
    ValueError
        If any order is negative, or any point is outside the domain.

    Notes
    -----
    The Bessel ratio is built from the fractional part of the order upwards.
    Writing ``R_v = K_{v+1}(z) / K_v(z)``, the three-term recurrence becomes
    ``R_v = 2v/z + 1/R_{v-1}``. Every term is positive for ``v > 0``, so the
    recursion cannot cancel, and working with ratios means that no ``K_v``
    is formed at a large order, where it overflows. Its cost and its rounding
    grow with the order, so orders of 64 and above use Debye's uniform
    expansion of ``K_v`` in powers of ``1/v`` instead (DLMF 10.41.4).
    """
    order, t_arr, mu_arr, lam_arr = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (order, t_val, mu_val, lam_val))
    )
    if not np.all(np.isfinite(order)) or np.any(order < 0.0):
        raise ValueError("derivative order must be finite and non-negative")
    _check_domain(t_arr, mu_arr, lam_arr)

    root = _root(t_arr, mu_arr, lam_arr, np)
    edge = root == 0.0
    if np.any(edge & (order > 0.0)):
        raise ValueError(
            "D^a M(t) diverges at the edge of the MGF's domain, "
            "t = lam / (2 mu^2), for every order a > 0"
        )
    mean = mu_arr / np.where(edge, 1.0, root)
    log_ratio = _log_bessel_ratio(order.ravel(), (lam_arr / mean).ravel())
    log_moment = order * np.log(mean) + log_ratio.reshape(order.shape)
    return (_cgf(t_arr, mu_arr, lam_arr, np) + log_moment)[()]


def _debye_polynomials(count: int) -> list[Polynomial]:
    """``U_0`` to ``U_{count-1}`` of Debye's expansion, by DLMF 10.41.9."""
    polynomials = [Polynomial([1.0])]
    for _ in range(count - 1):
        last = polynomials[-1]
        polynomials.append(
            Polynomial([0.0, 0.0, 0.5, 0.0, -0.5]) * last.deriv()
            + (Polynomial([1.0, 0.0, -5.0]) * last).integ() / 8.0
        )
    return polynomials


#: Orders from which the expansion is used. With nine terms its error is below
#: 1e-15 relative for every argument, already at order 50.
_LARGE_ORDER = 64.0
_DEBYE = _debye_polynomials(9)


def _log_bessel_ratio(order: np.ndarray, z: np.ndarray) -> np.ndarray:
    """``log K_{a-1/2}(z) - log K_{1/2}(z)`` for one-dimensional `order` and `z`."""
    out = np.empty(order.shape)
    large = order >= _LARGE_ORDER
    out[large] = _log_bessel_ratio_expansion(order[large], z[large])
    out[~large] = _log_bessel_ratio_recurrence(order[~large], z[~large])
    return out


def _log_bessel_ratio_expansion(order: np.ndarray, z: np.ndarray) -> np.ndarray:
    """:func:`_log_bessel_ratio` by Debye's expansion, for large orders."""
    nu = order - 0.5
    slope = nu / z
    root = np.hypot(1.0, slope)
    # The factor e^{-z} of K_{1/2}(z) is taken out of the exponent of K_nu(z)
    # algebraically, because z can be far larger than what is left.
    exponent = nu * (np.arcsinh(slope) - slope / (1.0 + root))
    series = sum(
        polynomial(slope / root) / (-nu) ** k for k, polynomial in enumerate(_DEBYE)
    )
    return exponent - 0.5 * np.log(root) + np.log(series)


def _log_bessel_ratio_recurrence(order: np.ndarray, z: np.ndarray) -> np.ndarray:
    """:func:`_log_bessel_ratio` by recurrence, for small orders."""
    # Longest recurrence first, so that the elements still running are always
    # the leading ones.
    longest = np.argsort(-order)
    order, z = order[longest], z[longest]
    steps = np.floor(order)
    nu = order - steps - 0.5  # in [-1/2, 1/2)

    # `kve` carries the factor e^z, which cancels in both ratios.
    k_nu = _kve(np.abs(nu), z)
    out = np.log(k_nu / np.sqrt(np.pi / (2.0 * z)))  # K_{1/2} is elementary
    ratio = _kve(nu + 1.0, z) / k_nu
    for step in range(int(np.max(steps, initial=0.0))):
        running = slice(int(np.searchsorted(-steps, -step)))
        out[running] += np.log(ratio[running])
        ratio = 2.0 * (nu[running] + step + 1.0) / z[running] + 1.0 / ratio[running]
    return out[np.argsort(longest)]


def _kve(nu: np.ndarray, z: np.ndarray) -> np.ndarray:
    """``e^z K_nu(z)`` for ``0 <= nu <= 3/2``, valid at every ``z > 0``.

    `scipy.special.kve` loses its argument reduction above about ``z = 1e9``
    and returns NaN. Two terms of the large-argument expansion are exact to
    double precision from ``z = 1e8``.
    """
    large = z > 1.0e8
    with np.errstate(invalid="ignore"):
        near = kve(nu, np.where(large, 1.0, z))
    far = np.sqrt(np.pi / (2.0 * z)) * (1.0 + (4.0 * nu**2 - 1.0) / (8.0 * z))
    return np.where(large, far, near)


# ============================================================
# Incomplete MGF (upper truncation at u)
# ============================================================

# ---- Symbolic ----


def inverse_gaussian_imgf_symbolic(u_sym: sp.Symbol) -> sp.Expr:
    """
    Symbolic expression for the truncated inverse Gaussian MGF.

    Parameters
    ----------
    u_sym : sympy.Symbol
        Upper truncation point.

    Returns
    -------
    sympy.Expr
        ``∫_0^u e^{tθ} p(θ) dθ``, written with ``erfc``.
    """
    root = sp.sqrt(1 - 2 * mu**2 * t / lam)
    scale = sp.sqrt(lam / (2 * u_sym))
    ratio = u_sym * root / mu
    # The factor e^{(λ/μ)(1 - r)} of M(t) is distributed over the two terms,
    # which turns e^{2λr/μ} into e^{(λ/μ)(1 + r)}.
    lower = sp.exp(lam / mu * (1 - root)) * sp.erfc(-scale * (ratio - 1)) / 2
    upper = sp.exp(lam / mu * (1 + root)) * sp.erfc(scale * (ratio + 1)) / 2
    return lower + upper


# ---- Numeric (SciPy) and JAX ----


def _logimgf(
    t_val: Any,
    mu_val: float,
    lam_val: float,
    u_val: Any,
    xp: ModuleType,
    log_normal_cdf: Callable[[Any], Any],
) -> Any:
    """``log M(t, u)`` for either array module; `t_val` is assumed in domain."""
    root = _root(t_val, mu_val, lam_val, xp)
    inside = u_val > 0.0
    unbounded = u_val == xp.inf
    safe = xp.where(inside & ~unbounded, u_val, 1.0)
    scale = xp.sqrt(lam_val / safe)
    ratio = safe * root / mu_val
    lower = log_normal_cdf(scale * (ratio - 1.0))
    upper = 2.0 * lam_val * root / mu_val + log_normal_cdf(-scale * (ratio + 1.0))
    log_cdf = xp.where(unbounded, 0.0, xp.logaddexp(lower, upper))
    return xp.where(inside, _cgf(t_val, mu_val, lam_val, xp) + log_cdf, -xp.inf)


def inverse_gaussian_logimgf(
    t_val: ArrayLike, mu_val: float, lam_val: float, u_val: ArrayLike
) -> float | np.ndarray:
    """Numeric log incomplete MGF of the inverse Gaussian prior (vectorised).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), at most ``lam_val / (2 * mu_val**2)``.
    mu_val : float
        Mean parameter.
    lam_val : float
        Shape parameter.
    u_val : float or array-like
        Upper truncation point(s), broadcast against ``t_val``.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t, u)`` in the broadcast shape of ``t_val`` and ``u_val``
        (``-inf`` where ``u_val <= 0``).

    Raises
    ------
    ValueError
        If any ``t_val`` lies beyond the MGF's domain.
    """
    _check_domain(t_val, mu_val, lam_val)
    t_arr = np.asarray(t_val, dtype=float)
    u_arr = np.asarray(u_val, dtype=float)
    return _logimgf(t_arr, mu_val, lam_val, u_arr, np, log_ndtr)[()]


# ============================================================
# Registry factory
# ============================================================


@register_prior("inverse gaussian")
def inverse_gaussian_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the inverse Gaussian prior.

    Parameters
    ----------
    params : dict
        Must contain ``mu`` (mean) and ``lam`` (shape), both positive.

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
    mu_val, lam_val = read_hyperparameters("inverse gaussian", params, ("mu", "lam"))

    subs_map = {mu: mu_val, lam: lam_val}
    cgf_sym = (lam / mu * (1 - sp.sqrt(1 - 2 * mu**2 * t / lam))).subs(subs_map)
    pdf_sym = (
        sp.sqrt(lam / (2 * sp.pi * theta**3))
        * sp.exp(-lam * (theta - mu) ** 2 / (2 * mu**2 * theta))
    ).subs(subs_map)
    imgf_sym = inverse_gaussian_imgf_symbolic(u).subs(subs_map)

    def logimgf_jax(t_val: Any, u_val: Any) -> jax.Array:
        t_arr, u_arr = jnp.asarray(t_val), jnp.asarray(u_val)
        return _logimgf(t_arr, mu_val, lam_val, u_arr, jnp, jax_log_ndtr)

    return make_prior_spec(
        mgf_sym=sp.exp(cgf_sym),
        cgf_sym=cgf_sym,
        pdf_sym=pdf_sym,
        # The density decays like e^{-λθ/(2μ²)}, so every moment is finite.
        max_finite_moment=float("inf"),
        support=(0.0, float("inf")),
        mgf_finite_below=lam_val / (2.0 * mu_val**2),
        mgf=lambda t_val: np.exp(inverse_gaussian_cgf(t_val, mu_val, lam_val)),
        cgf=lambda t_val: inverse_gaussian_cgf(t_val, mu_val, lam_val),
        mgf_jax=lambda t_val: jnp.exp(_cgf(t_val, mu_val, lam_val, jnp)),
        cgf_jax=lambda t_val: _cgf(t_val, mu_val, lam_val, jnp),
        pdf_func=lambda x: np.exp(inverse_gaussian_logpdf(x, mu_val, lam_val)),
        logpdf_func=lambda x: inverse_gaussian_logpdf(x, mu_val, lam_val),
        log_mgf_derivative=lambda order, t_val: inverse_gaussian_log_mgf_derivative(
            order, t_val, mu_val, lam_val
        ),
        # ---- Incomplete MGF (truncated at u) ----
        imgf_sym=imgf_sym,
        logimgf_sym=sp.log(imgf_sym),
        imgf=lambda t_val, u_val: np.exp(
            inverse_gaussian_logimgf(t_val, mu_val, lam_val, u_val)
        ),
        logimgf=lambda t_val, u_val: inverse_gaussian_logimgf(
            t_val, mu_val, lam_val, u_val
        ),
        imgf_jax=lambda t_val, u_val: jnp.exp(logimgf_jax(t_val, u_val)),
        logimgf_jax=logimgf_jax,
        params=params,
    )
