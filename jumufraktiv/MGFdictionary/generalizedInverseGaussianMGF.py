r"""Generalized inverse Gaussian prior MGF, CGF, and derivatives.

For any real :math:`p` and for :math:`\chi, \psi > 0`, the generalized inverse
Gaussian density on :math:`\theta > 0` is

.. math::

   p(\theta; p, \chi, \psi)
       = \frac{(\psi/\chi)^{p/2}}{2 K_p(\sqrt{\chi\psi})}\, \theta^{p-1}
         \exp\!\left(-\frac{1}{2}\Big(\frac{\chi}{\theta} + \psi\theta\Big)\right),

where :math:`K_p` is the modified Bessel function of the second kind. Its MGF is
finite for :math:`t < \psi/2`, and there

.. math::

   D^a M(t) = \left(\frac{\psi}{\psi - 2t}\right)^{(p+a)/2}
              \left(\frac{\chi}{\psi}\right)^{a/2}
              \frac{K_{p+a}\big(\sqrt{\chi(\psi - 2t)}\big)}{K_p(\sqrt{\chi\psi})}

for every real order :math:`a \ge 0`. At :math:`t = \psi/2` itself it is finite
where :math:`p + a < 0`.

The incomplete MGF has no elementary form for a general :math:`p`, so the package
integrates the density for the posterior CDF. The MGF is not supplied as a
symbolic expression, because the size of its symbolic derivative triples with each
order. The methods that differentiate an MGF (``"symbolic"``, ``"bell"``,
``"jax"``, ``"scipy"``, ``"mpmath"``) refuse this prior.

The ``"inverse gaussian"`` prior with mean ``mu`` and shape ``lam`` is the case
``p = -1/2``, ``chi = lam``, ``psi = lam / mu**2``. That prior has a closed form of
the incomplete MGF. The gamma distribution with shape :math:`p` and rate
:math:`\psi/2` is the limit :math:`\chi \to 0` for :math:`p > 0`.

Every moment is finite. The mean is
:math:`\sqrt{\chi/\psi}\, K_{p+1}(\omega)/K_p(\omega)` with
:math:`\omega = \sqrt{\chi\psi}`. As a multiplicative random effect with mean one (a
frailty), choose ``p`` and ``omega``, set ``ratio`` to
:math:`K_{p+1}(\omega)/K_p(\omega)`, and take ``chi = omega / ratio`` and
``psi = omega * ratio``.

Examples
--------
>>> from scipy.special import kve
>>> from jumufraktiv import MGFPrior, mgfDerivative
>>> p, omega = 0.7, 2.0
>>> ratio = kve(p + 1, omega) / kve(p, omega)
>>> prior = MGFPrior.from_registry(
...     "generalized inverse gaussian",
...     params={"p": p, "chi": omega / ratio, "psi": omega * ratio},
... )
>>> print(f"{prior.mgf(-1.0):.6f}")
0.431403
>>> mean = mgfDerivative(1, prior, t=0.0, log=False)
>>> print(f"{mean:.6f}")
1.000000
"""

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import sympy as sp
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike
from scipy.special import gamma, kve

from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.symbols import theta


# ============================================================
# Bessel functions
# ============================================================
def _debye_coefficients(count: int) -> list[np.ndarray]:
    """Debye's polynomials ``U_0`` to ``U_{count-1}``, by DLMF 10.41.9.

    ``U_k(x)`` is ``x^k`` times a polynomial in ``x^2``, whose coefficients are
    returned with the sign ``(-1)^k`` that they have in the expansion of ``K``.
    """
    last = Polynomial([1.0])
    coefficients = [last.coef]
    for k in range(1, count):
        last = (
            Polynomial([0.0, 0.0, 0.5, 0.0, -0.5]) * last.deriv()
            + (Polynomial([1.0, 0.0, -5.0]) * last).integ() / 8.0
        )
        coefficients.append((-1) ** k * last.coef[k::2])
    return coefficients


#: Value of ``hypot(n, z)`` from which the expansion is used. With nine terms its
#: error is below 2e-15 relative there.
_LARGE = 64.0
_DEBYE = _debye_coefficients(9)


def _log_bessel_remainder(n: ArrayLike, z: ArrayLike) -> np.ndarray:
    r"""Log of ``K_n(z)`` over its leading term at a large ``n`` or ``z``.

    With :math:`h = \sqrt{n^2 + z^2}` and :math:`n \ge 0`,

    .. math::

        K_n(z) = \sqrt{\frac{\pi}{2h}}
                 \left(\frac{n + h}{z}\right)^{n} e^{-h}\, e^{R(n, z)},

    and this function returns :math:`R`, which stays below ``1 / h`` in size for a
    large ``h``. For ``n > 0`` its limit at ``z = 0`` is finite and is returned there.
    """
    n, z = np.broadcast_arrays(np.asarray(n, dtype=float), np.asarray(z, dtype=float))
    out = np.empty(n.shape)
    h = np.hypot(n, z)
    large = h >= _LARGE
    if np.any(large):
        out[large] = _remainder_expansion(n[large], h[large])
    if not np.all(large):
        out[~large] = _remainder_recurrence(n[~large], z[~large], h[~large])
    return out


def _remainder_expansion(n: np.ndarray, h: np.ndarray) -> np.ndarray:
    """:func:`_log_bessel_remainder` by Debye's expansion (DLMF 10.41.4)."""
    square = (n / h) ** 2
    series = 0.0
    for coefficients in reversed(_DEBYE):
        series = series / h + np.polynomial.polynomial.polyval(square, coefficients)
    return np.log(series)


def _remainder_recurrence(n: np.ndarray, z: np.ndarray, h: np.ndarray) -> np.ndarray:
    """:func:`_log_bessel_remainder` by recurrence in the order, for a small ``h``.

    Writing ``S_v = z K_{v+1}(z) / K_v(z)``, the three-term recurrence becomes
    ``S_v = 2v + z^2 / S_{v-1}``. Every term is positive, so it cannot cancel.
    """
    start = np.where(n < 1.0, n, 1.0 + n % 1.0)
    steps = np.rint(n - start)
    unit, square = n + h, z**2
    k_start = _kve(start, z)
    value = k_start * (z / unit) ** start
    ratio = 2.0 * start
    if np.any(steps):
        ratio += z * _kve(np.abs(start - 1.0), z) / k_start
    # `kve` overflows next to z = 0. The terms left out there have the size of z^2.
    limit = z <= np.where(start < 1.0, 0.0, 1e-10)
    if np.any(limit):
        v = start[limit]
        value[limit] = np.exp(z[limit]) * gamma(v) * 2.0 ** (v - 1.0) / unit[limit] ** v
        ratio[limit] = 2.0 * v
    for step in range(int(np.max(steps))):
        np.multiply(value, ratio / unit, out=value, where=step < steps)
        ratio = 2.0 * (start + step + 1.0) + square / ratio
    return np.log(value * np.sqrt(2.0 * h / np.pi)) + n * (n / (h + z))


def _kve(n: np.ndarray, z: np.ndarray) -> np.ndarray:
    """``e^z K_n(z)``."""
    out = np.sqrt(np.pi / (2.0 * z))
    # PERF: order 1/2 is elementary, and every inverse Gaussian prior has it.
    other = n != 0.5
    out[other] = kve(n[other], z[other])
    return out


# ============================================================
# Derivatives of the MGF
# ============================================================
def _log_quotient(numerator: Any, denominator: Any, difference: Any) -> Any:
    """``log(numerator / denominator)``, given their difference to full accuracy."""
    relative = difference / denominator
    return np.where(
        np.abs(relative) < 0.5,
        np.log1p(relative),
        np.log(numerator) - np.log(denominator),
    )


def _log_tilted_moment(
    order: ArrayLike,
    t_val: ArrayLike,
    p_val: ArrayLike,
    chi: ArrayLike,
    psi: ArrayLike,
) -> np.ndarray:
    r"""Log of ``E[theta^order exp(t theta)]`` for a generalized inverse Gaussian.

    Parameters
    ----------
    order, t_val, p_val, chi, psi : float or array-like
        They broadcast together. ``psi = 2 * t_val`` is admissible where
        ``p_val + order < 0``.

    Returns
    -------
    numpy.ndarray
        The logarithm, and ``nan`` where it is infinite or leaves float64.

    Notes
    -----
    With :math:`\nu = p + a` and :math:`s = \psi - 2t`, the quantity is the ratio of
    two integrals of :math:`\theta^{\nu-1} e^{-(\chi/\theta + s\theta)/2}`. In
    :math:`\log\theta` the integrand has its peak at :math:`m = (\nu + h)/s`, where
    :math:`h = \sqrt{\nu^2 + \chi s}`, and with :math:`R` from
    :func:`_log_bessel_remainder` the logarithm is

    .. math::

        a \log m_2 + p \log\frac{m_2}{m_1} - (h_2 - h_1)
            - \frac{1}{2} \log\frac{h_2}{h_1} + R_2 - R_1,

    where 1 stands for the denominator and 2 for the numerator. Each difference is
    computed from ``order`` and ``t_val``. No large logarithms of ``K`` are
    subtracted, so the result keeps its digits at any size of ``p_val``.
    """
    order, t_val, p_val, chi, psi = (
        np.asarray(x, dtype=float) for x in (order, t_val, p_val, chi, psi)
    )
    with np.errstate(all="ignore"):
        nu, s = p_val + order, psi - 2.0 * t_val
        n1, n2 = np.abs(p_val), np.abs(nu)
        z1, z2 = np.sqrt(chi) * np.sqrt(psi), np.sqrt(chi) * np.sqrt(s)
        h1, h2 = np.hypot(n1, z1), np.hypot(n2, z2)
        # h_2 - h_1, as the difference of their squares over their sum.
        total = h1 + h2
        rise = order * ((2.0 * p_val + order) / total) - 2.0 * t_val * (chi / total)

        # The peak is (nu + h) / s = chi / (h - nu). The form that adds two
        # positive numbers is used at each end.
        log_rate = _log_quotient(s, psi, -2.0 * t_val)
        growth = _log_quotient(
            n2 + h2, n1 + h1, np.where(p_val >= 0.0, order, -order) + rise
        )
        shift = np.select(
            [p_val >= 0.0, nu <= 0.0],
            [growth - log_rate, -growth],
            np.arcsinh(n2 / z2) + np.arcsinh(n1 / z1) - 0.5 * log_rate,
        )
        log_peak = np.where(nu > 0.0, np.log((n2 + h2) / s), np.log(chi / (n2 + h2)))
        out = (
            order * log_peak
            + p_val * shift
            - rise
            - 0.5 * np.log(h2 / h1)
            + _log_bessel_remainder(n2, z2)
            - _log_bessel_remainder(n1, z1)
        )
    return np.where(np.isfinite(out), out, np.nan)


def generalized_inverse_gaussian_log_mgf_derivative(
    order: ArrayLike, t_val: ArrayLike, p_val: float, chi_val: float, psi_val: float
) -> float | np.ndarray:
    """Log of ``D^order M(t)`` for the generalized inverse Gaussian (vectorised).

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative and not necessarily integer.
    t_val : float or array-like
        Evaluation point(s), at most ``psi_val / 2``. The endpoint itself is
        admissible where ``p_val + order < 0``. Broadcast against ``order``.
    p_val : float
        Order of the Bessel function, any real number.
    chi_val, psi_val : float
        Coefficients of ``1 / theta`` and ``theta``, both positive.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)``, in the broadcast shape of ``order`` and ``t_val``,
        and ``nan`` where it cannot be computed in float64.

    Raises
    ------
    ValueError
        If any order is negative, or any point is outside the domain.
    """
    order, t_arr = np.asarray(order, dtype=float), np.asarray(t_val, dtype=float)
    if not np.all(np.isfinite(order)) or np.any(order < 0.0):
        raise ValueError("derivative order must be finite and non-negative")
    edge = psi_val / 2.0
    if np.any((t_arr > edge) | ((t_arr == edge) & (p_val + order >= 0.0))):
        raise ValueError(
            "the generalized inverse Gaussian derivative D^a M(t) is finite only for "
            "t < psi / 2, and for t = psi / 2 where p + a < 0"
        )
    return _log_tilted_moment(order, t_arr, p_val, chi_val, psi_val)[()]


# ============================================================
# Density
# ============================================================
def _log_density(
    p_val: float, chi: float, psi: float
) -> Callable[[ArrayLike], float | np.ndarray]:
    r"""The log density, as a function of ``theta`` that takes arrays.

    With :math:`h = \sqrt{p^2 + \chi\psi}`, the density of :math:`\log\theta` has its
    peak at :math:`m = (p + h)/\psi`. For :math:`p \ge 0` and
    :math:`y = \log(\theta/m)` it is

    .. math::

        \sqrt{\frac{h}{2\pi}}\, e^{-R}
        \exp\!\Big(-2(h - p)\sinh^2\frac{y}{2} - p\,(e^y - 1 - y)\Big),

    with :math:`R` from :func:`_log_bessel_remainder`. Both terms of the exponent have
    the same sign. For :math:`p < 0`, replace :math:`p` by :math:`-p` and :math:`y` by
    :math:`-y`.
    """
    n, omega = abs(p_val), math.sqrt(chi) * math.sqrt(psi)
    h = math.hypot(n, omega)
    peak = (n + h) / psi if p_val >= 0.0 else chi / (n + h)
    # The root of h - n, without the subtraction.
    root = omega / math.sqrt(h + n)
    with np.errstate(all="ignore"):
        remainder = _log_bessel_remainder(n, omega)
    log_scale = 0.5 * math.log(h / (2.0 * math.pi)) - remainder

    def logpdf(theta_val: ArrayLike) -> float | np.ndarray:
        x = np.asarray(theta_val, dtype=float)
        outside = (x <= 0.0) | (x == np.inf)  # nan stays nan
        with np.errstate(all="ignore"):
            y = _log_quotient(x, peak, x - peak)
            away = y if p_val >= 0.0 else -y
            # `root` goes inside the square, which then overflows only where the
            # exponent does.
            exponent = 2.0 * (root * np.sinh(0.5 * y)) ** 2
            exponent += n * (np.expm1(away) - away)
            out = log_scale - np.log(x) - exponent
        return np.where(outside, -np.inf, out)[()]

    return logpdf


# ============================================================
# Registry factory
# ============================================================
#: The density falls off below ``chi`` and above ``1 / psi``. Outside this range
#: one of the two lies where the quadrature does not reach, and it would continue
#: the density as a power law without an error.
_LARGEST_RATE = 1e280

#: The relative width of the density is one over the square root of ``abs(p)`` or
#: ``sqrt(chi * psi)``, whichever is larger. Above 1e16 the rounding of ``theta``
#: gives the quadrature relative errors above 1e-8, and near 1e30 it no longer
#: notices that it has no digits left.
_LARGEST_ORDER = 1e16


@register_prior("generalized inverse gaussian")
def generalized_inverse_gaussian_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the generalized inverse Gaussian prior.

    Parameters
    ----------
    params : dict
        Must contain ``p``, any real number, and ``chi`` and ``psi``, both positive.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or not finite, if ``chi`` or ``psi``
        lies outside ``[1e-280, 1e280]``, or if ``abs(p)`` or ``sqrt(chi * psi)`` is
        above 1e16.
    """
    name = "generalized inverse gaussian"
    p, chi, psi = read_hyperparameters(
        name, params, ("p", "chi", "psi"), positive=False
    )
    for key, value in (("chi", chi), ("psi", psi)):
        if value <= 0.0:
            raise ValueError(
                f"Prior '{name}': {key} must be greater than 0, got {value}."
            )
        if not 1.0 / _LARGEST_RATE <= value <= _LARGEST_RATE:
            raise ValueError(
                f"Prior '{name}': {key} must lie between {1.0 / _LARGEST_RATE:g} and "
                f"{_LARGEST_RATE:g}, got {value}. Rescale theta."
            )
    omega = math.sqrt(chi) * math.sqrt(psi)
    for key, value in (("p", p), ("sqrt(chi * psi)", omega)):
        if abs(value) > _LARGEST_ORDER:
            raise ValueError(
                f"Prior '{name}': {key} must be at most {_LARGEST_ORDER:g} in size, "
                f"got {value}. Beyond it the density is too narrow for float64."
            )

    def log_mgf_derivative(order: ArrayLike, t_val: ArrayLike) -> float | np.ndarray:
        return generalized_inverse_gaussian_log_mgf_derivative(
            order, t_val, p, chi, psi
        )

    # The density relative to its value at one point. SymPy evaluates a Bessel
    # function of two numbers when it is formed, which can take seconds or fail. The
    # values go in directly, because the symbols of `param` are positive and `p` need
    # not be.
    logpdf = _log_density(p, chi, psi)
    centre = math.sqrt(chi) / math.sqrt(psi)
    # `chi / theta + psi theta - 2 omega` is this square over `theta`.
    log_scale, square = float(logpdf(centre)), chi * (theta / centre - 1) ** 2
    return make_prior_spec(
        pdf_sym=(theta / centre) ** (p - 1.0)
        * sp.exp(log_scale - square / (2 * theta)),
        logpdf_func=logpdf,
        cgf=lambda t_val: log_mgf_derivative(0.0, t_val),
        max_finite_moment=float("inf"),
        support=(0.0, float("inf")),
        mgf_finite_below=psi / 2.0,
        log_mgf_derivative=log_mgf_derivative,
        params=params,
    )
