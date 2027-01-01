r"""Tempered positive-stable prior: MGF, density, and derivatives of the MGF.

For an index :math:`\alpha \in (0, 1)`, a tempering rate :math:`\lambda > 0` and
a scale :math:`\delta > 0`, this prior on :math:`\theta > 0` is defined by its MGF

.. math::

   M(t) = \exp\!\big(-\delta\,\big((\lambda - t)^\alpha - \lambda^\alpha\big)\big),
   \qquad t \le \lambda.

The hyperparameters are named ``alpha``, ``lam`` and ``delta``, because ``lambda`` is
a Python keyword. The density is

.. math::

   p(\theta) = e^{\delta\lambda^\alpha - \lambda\theta}\, f(\theta),

where :math:`f` is the density of the positive stable distribution, whose Laplace
transform is :math:`E[e^{-s\theta}] = e^{-\delta s^\alpha}`. It falls off like
:math:`\theta^{-\alpha - 1} e^{-\lambda\theta}` for large :math:`\theta`. The mean is
:math:`\alpha\delta\lambda^{\alpha - 1}`, and the variance is
:math:`(1 - \alpha)/\lambda` times the mean. Every moment is finite.

For any real order :math:`a > 0` and :math:`t < \lambda`, let :math:`s = \lambda - t`
and :math:`c = \delta s^\alpha`. Then

.. math::

   D^a M(t) = \frac{e^{\delta\lambda^\alpha}}{s^a}\,
     \frac{1}{2\pi i} \int \Gamma(a + z)\,
     \frac{\Gamma(1 + z/\alpha)}{\Gamma(1 + z)}\, c^{-z/\alpha}\, dz,

over a line on which the real part of :math:`z` exceeds :math:`-\min(a, \alpha)`. This
follows from the Mellin integral of :math:`e^{-s\theta}` and the moments of the stable
distribution, :math:`\delta^{r/\alpha}\, \Gamma(1 - r/\alpha) / \Gamma(1 - r)` for
:math:`r < \alpha`. The module evaluates the integral numerically, at whole and at
fractional orders.

The density has no elementary form. The module takes it from an integral over an angle
(Zolotarev, 1986), which it tabulates once for each ``alpha``. The package integrates
the density for the incomplete MGF.

For ``alpha = 1/2`` this is the ``"inverse gaussian"`` prior with
``mu = delta / (2 * sqrt(lam))`` and shape ``delta**2 / 2``.

``alpha`` must lie between 0.01 and 0.99, and :math:`\delta\lambda^\alpha` must be at
most :math:`10^7`, because a larger value makes the density too narrow for accurate
integrals. The density must lie within the range of float64. A small
:math:`\delta^{1/\alpha}` can move it out.

For a multiplicative random effect with mean one (a frailty), take
:math:`\delta = \lambda^{1 - \alpha}/\alpha`. The variance is then
:math:`(1 - \alpha)/\lambda`.

References
----------
Zolotarev, V. M. (1986). *One-dimensional Stable Distributions*. Translations of
Mathematical Monographs 65, American Mathematical Society.

Examples
--------
>>> from jumufraktiv import MGFPrior, mgfDerivative
>>> alpha, lam = 0.3, 1.4
>>> prior = MGFPrior.from_registry(
...     "tempered stable",
...     params={"alpha": alpha, "lam": lam, "delta": lam ** (1 - alpha) / alpha},
... )
>>> print(f"{prior.mgf(-1.0):.6f}")
0.440859
>>> mean = mgfDerivative(1, prior, t=0.0, log=False)
>>> print(f"{mean:.6f}")
1.000000
"""

import functools
import math
from collections.abc import Callable, Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
import sympy as sp
from numpy.polynomial import chebyshev, legendre, polynomial
from numpy.typing import ArrayLike
from scipy.special import gammaln, log1p, loggamma, psi, zeta, zetac

from jumufraktiv.MGFdictionary.gammaMGF import _stirling_correction
from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.symbols import t

#: Range of the index in which the derivatives and the density were compared with
#: mpmath.
_SMALLEST_INDEX, _LARGEST_INDEX = 0.01, 0.99
#: Range of ``delta lam**alpha``. A larger value gives a density so narrow that the
#: integrals over it can miss their tolerance, because theta rounds. The largest one
#: has a relative width of 3e-5 for the largest index.
_SMALLEST_C, _LARGEST_C = 1e-280, 1e7
#: Range of theta that must hold the density down to a factor ``exp(-60)``. The
#: package integrates between 1e-290 and 1e290.
_SMALLEST_THETA, _LARGEST_THETA = 1e-280, 1e280

_LOG_ROOT_2_PI = 0.5 * math.log(2.0 * math.pi)


# ============================================================
# MGF and CGF
# ============================================================
def tempered_stable_cgf(
    t_val: ArrayLike, alpha_val: float, lam_val: float, delta_val: float
) -> float | np.ndarray:
    """Numeric CGF ``log M(t)`` of the tempered stable prior (vectorised).

    Parameters
    ----------
    t_val : float or array-like
        Evaluation point(s), at most ``lam_val``.
    alpha_val : float
        Index, between 0 and 1.
    lam_val : float
        Tempering rate.
    delta_val : float
        Scale.

    Returns
    -------
    float or numpy.ndarray
        ``log M(t)`` matching the shape of ``t_val``.

    Raises
    ------
    ValueError
        If any ``t_val`` is greater than ``lam_val``.
    """
    t_arr = np.asarray(t_val, dtype=float)
    if np.any(t_arr > lam_val):
        raise ValueError("the tempered stable MGF is finite only for t <= lam")
    with np.errstate(divide="ignore", over="ignore"):
        # `log1p` for a small t / lam, and the exact difference lam - t near lam.
        ratio = t_arr / lam_val
        log_s = np.where(
            np.abs(ratio) < 0.5,
            np.log1p(-np.clip(ratio, -0.5, 0.5)),
            np.log((lam_val - t_arr) / lam_val),
        )
        return (-delta_val * lam_val**alpha_val * np.expm1(alpha_val * log_s))[()]


# ============================================================
# Derivatives of the MGF
# ============================================================
#: Step of the trapezoidal rule, nodes evaluated together, and largest number of them.
_STEP, _BLOCK, _MOST_NODES = 0.075, 16, 192
#: Ratio of the real to the imaginary part of the contour far from its start. A smaller
#: one has a larger error where poles are close, and a larger one where they are not.
_BEND = 0.45
#: Size of the integrand, relative to its value at the first node, that ends the sum.
_NEGLIGIBLE = 1e-17
#: Largest relative difference between the rule and the one with twice the step. The
#: error of the rule is near the square of the difference, because it falls
#: geometrically with the number of nodes.
_MAX_DIFFERENCE = 1e-5


def _stirling_remainder(x: np.ndarray) -> np.ndarray:
    """``log Γ(x) - (x - 1/2) log x + x - log(2π)/2`` for a complex `x`."""
    large = np.abs(x) >= 100.0
    small = np.where(large, 1.0, x)
    exact = loggamma(small) - (small - 0.5) * np.log(small) + small - _LOG_ROOT_2_PI
    return np.where(large, _stirling_correction(np.where(large, x, 100.0)), exact)


def _log_gammas(
    z: np.ndarray, to_first: np.ndarray, order: np.ndarray, c: np.ndarray, alpha: float
) -> np.ndarray:
    r"""``log(Γ(a + z) Γ(1 + z/α) / Γ(1 + z)) - (z/α) log c + c``.

    `z` is measured from the pole at ``-to_first``, the larger of ``-a`` and ``-α``.
    """
    return (
        loggamma(z + (order - to_first))
        + loggamma((z + (alpha - to_first)) / alpha)
        - loggamma(z + (1.0 - to_first))
        - (z - to_first) / alpha * np.log(c)
        + c
    )


def _log_gammas_large(
    z: np.ndarray, to_first: np.ndarray, order: np.ndarray, c: np.ndarray, alpha: float
) -> np.ndarray:
    r"""`_log_gammas` for a large ``z/α``, without the terms of size `c` that cancel."""
    z = z - to_first
    excess = (z / alpha - c) / c
    return (
        c * ((1.0 + excess) * log1p(excess) - excess)
        + (order - 0.5) * np.log(z + order)
        + (z * log1p(order / z) - order)
        + (_LOG_ROOT_2_PI - 0.5 * math.log(alpha))
        + _stirling_remainder(z / alpha)
        - _stirling_remainder(z)
        + _stirling_remainder(z + order)
    )


def _log_moment(order: np.ndarray, c: np.ndarray, alpha: float) -> np.ndarray:
    """Log of ``E[Θ^order]`` for ``lam = 1`` and ``delta = c``, or ``nan``.

    `order` and `c` are one-dimensional and positive. This is the integral of the
    module docstring by the trapezoidal rule on a hyperbola, which starts next to
    the minimum of the integrand on the real axis and bends towards the poles on its
    left. Any contour that keeps the poles on its left gives the same integral.
    """
    # The poles nearest to the contour are at -a and -alpha. Distances from the
    # nearer one keep their digits next to it.
    to_first = np.minimum(order, alpha)
    log_c = np.log(c)
    log_start = np.log(alpha * c + alpha / (1.0 + np.abs(log_c)))
    for _ in range(40):  # Newton's method for the minimum, in log(distance).
        start = np.exp(log_start)
        first = start + (order - to_first)
        second = (start + (alpha - to_first)) / alpha
        below = start + (1.0 - to_first)
        slope = psi(first) + (psi(second) - log_c) / alpha - psi(below)
        curvature = zeta(2.0, first) + zeta(2.0, second) / alpha**2 - zeta(2.0, below)
        width = 1.0 / np.sqrt(curvature)
        change = np.maximum(-slope / (start * curvature), -3.0)
        log_start = log_start + change
        # Distance from `start` to the minimum, in widths of the integrand. Where it is
        # large, the rules with the two steps can agree on a wrong value.
        distance = np.abs(change) * start / width
        if not np.any(distance > 0.01):
            break
    # A pole that is much closer than the width sets the step.
    scale = np.minimum(width, start)

    out = np.empty(order.shape)
    large = (start - to_first) > 30.0 * alpha
    for chosen, log_integrand in ((large, _log_gammas_large), (~large, _log_gammas)):
        if np.any(chosen):
            out[chosen] = _contour_integral(
                log_integrand,
                *(x[chosen] for x in (start, scale, to_first, order, c)),
                alpha,
            )
    out[~(distance <= 0.01)] = np.nan
    return out


def _contour_integral(
    log_integrand: Callable[..., np.ndarray],
    start: np.ndarray,
    scale: np.ndarray,
    *arguments: Any,
) -> np.ndarray:
    """Log of the integral of ``exp(log_integrand)`` over the hyperbola, or ``nan``.

    The two halves of the contour are complex conjugates, and so is the integrand.
    """
    top = log_integrand(start + 0j, *arguments).real
    total, coarse = np.full(start.shape, -0.5), np.full(start.shape, -0.5)
    for first in range(0, _MOST_NODES, _BLOCK):
        u = _STEP * np.arange(first, first + _BLOCK)[:, None]
        sinh, cosh = np.sinh(u), np.cosh(u)
        z = start + scale * (1j * sinh - _BEND * (cosh - 1.0))
        values = np.exp(log_integrand(z, *arguments) - top) * (cosh + 1j * _BEND * sinh)
        total += np.sum(values.real, axis=0)
        coarse += np.sum(values[::2].real, axis=0)
        if not np.any(np.abs(values[-1]) > _NEGLIGIBLE):
            break
    resolved = np.abs(2.0 * coarse / total - 1.0) < _MAX_DIFFERENCE
    resolved &= np.abs(values[-1]) <= _NEGLIGIBLE
    return top + np.log(np.where(resolved, _STEP * scale / math.pi * total, np.nan))


def tempered_stable_log_mgf_derivative(
    order: ArrayLike,
    t_val: ArrayLike,
    alpha_val: float,
    lam_val: float,
    delta_val: float,
) -> float | np.ndarray:
    r"""Log of ``D^order M(t)`` for the tempered stable prior (vectorised).

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative. Any real order.
    t_val : float or array-like
        Evaluation point(s), at most ``lam_val``. Broadcast against ``order``. The
        end ``lam_val`` itself is admissible at orders below ``alpha_val``.
    alpha_val : float
        Index, between 0 and 1.
    lam_val : float
        Tempering rate.
    delta_val : float
        Scale.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)`` in the broadcast shape of ``order`` and ``t_val``, and
        ``nan`` where the numerical integral does not reach its accuracy.

    Raises
    ------
    ValueError
        If any order is negative, if any ``t_val`` is greater than ``lam_val``, or
        if ``t_val = lam_val`` at an order of ``alpha_val`` or above.

    Notes
    -----
    The module docstring has the integral. At :math:`t = \lambda` the derivative is
    the moment of a stable distribution,

    .. math::

        D^a M(\lambda) = e^{\delta\lambda^\alpha}\, \delta^{a/\alpha}\,
            \frac{\Gamma(1 - a/\alpha)}{\Gamma(1 - a)}, \qquad a < \alpha.
    """
    order, t_arr = np.broadcast_arrays(
        np.asarray(order, dtype=float), np.asarray(t_val, dtype=float)
    )
    if np.any(order < 0.0):
        raise ValueError("derivative order must be non-negative")
    out = np.array(tempered_stable_cgf(t_arr, alpha_val, lam_val, delta_val))
    s = lam_val - t_arr
    at_end = s == 0.0
    if np.any(at_end & (order >= alpha_val)):
        raise ValueError(
            "D^a M(t) diverges at the end of the MGF's domain, t = lam, for every "
            f"order a >= alpha = {alpha_val}"
        )
    a = order[at_end]
    out[at_end] += (
        a / alpha_val * math.log(delta_val)
        + gammaln(1.0 - a / alpha_val)
        - gammaln(1.0 - a)
    )
    inside = ~at_end & (order != 0.0)  # nan stays nan
    if np.any(inside):
        a, s = order[inside], s[inside]
        with np.errstate(all="ignore"):
            c = delta_val * s**alpha_val
            out[inside] += _log_moment(a, c, alpha_val) - a * np.log(s)
    return out[()]


# ============================================================
# Density
# ============================================================
#: Levels of ``W B(phi)`` that divide the integral over the angle, and nodes on each
#: part.
_LEVELS = np.array([-38.0, -14.0, -5.0, -1.5, math.log(4.0), math.log(46.0)])
_NODES, _WEIGHTS = legendre.leggauss(40)

#: Chebyshev nodes on each piece of the table of the density, and the matrix that
#: turns values at the nodes into coefficients.
_POINTS = chebyshev.chebpts1(16)
_TO_COEFFICIENTS = np.linalg.inv(chebyshev.chebvander(_POINTS, _POINTS.size - 1))
#: The first piece of the table has ``x**(-alpha)`` below this, and the last one has
#: ``alpha W`` above that.
_FIRST_PIECE, _LAST_PIECE = 0.3, 40.0


def _log_angle_function(u: np.ndarray, alpha: float) -> np.ndarray:
    r"""``log(A(φ) / A(0))`` at ``φ = π tanh(u / 2)``, a sum of positive terms.

    Zolotarev's function is

    .. math::

        A(\varphi) = \left(\frac{\sin(\alpha\varphi)^\alpha
            \sin((1 - \alpha)\varphi)^{1 - \alpha}}{\sin\varphi}
            \right)^{1/(1 - \alpha)}.

    The logarithm of each sine is expanded in powers of :math:`\varphi^2`. The
    coefficients are zeta functions at even arguments, which tend to 1. The part with
    all of them equal to 1 is summed in closed form, and the rest converges like
    :math:`4^{-k}`.
    """
    beta = 1.0 - alpha
    k = np.arange(1, 28)
    weight = -np.expm1((2 * k + 1) * math.log(max(alpha, beta)))
    weight -= min(alpha, beta) ** (2 * k + 1)
    series = np.append(0.0, zetac(2.0 * k) / k * weight / beta)
    odds = np.sinh(u / 2.0) ** 2  # z / (1 - z), for z = (φ / π)**2
    return (
        alpha / beta * np.log1p(beta * (1.0 + alpha) * odds)
        + np.log1p(alpha * (1.0 + beta) * odds)
        + polynomial.polyval(np.tanh(u / 2.0) ** 2, series)
    )


def _log_angle_integral(log_w: np.ndarray, alpha: float) -> np.ndarray:
    r"""Log of ``x f(x) exp(W)`` for the stable density `f` with ``delta = 1``.

    With :math:`w = x^{-\alpha/(1 - \alpha)}`, :math:`W = w A(0)` and
    :math:`B = A/A(0)`, Zolotarev's integral is

    .. math::

        x f(x) = \frac{\alpha}{(1 - \alpha)\pi}\, e^{-W}
                 \int_0^\pi w A(\varphi)\, e^{-W (B(\varphi) - 1)}\, d\varphi.

    `log_w` is ``log W``, one-dimensional. Gauss-Legendre rules serve the parts
    between fixed levels of :math:`W B`, on which the integrand is smooth.
    """
    grid = np.append(0.0, np.geomspace(1e-6, 60.0, 1500))
    log_b = _log_angle_function(grid, alpha)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        # B - 1 is known at both ends of each part, B at the lower levels and
        # W (B - 1) at the two upper ones.
        level = _LEVELS[:, None] - log_w
        level[:4] += np.log(-np.expm1(-np.maximum(level[:4], 0.0)))
        log_excess = np.maximum(log_b + np.log(-np.expm1(-log_b)), -1e300)
    ends = np.interp(np.maximum(level, -1e300), log_excess, grid)
    ends = np.concatenate([np.zeros((1, log_w.size)), ends])
    half = 0.5 * np.diff(ends, axis=0)[:, None]
    u = ends[:-1, None] + half * (1.0 + _NODES[:, None])
    log_b = _log_angle_function(u, alpha)
    log_wb = log_w + log_b
    height = np.exp(log_wb + np.exp(log_wb) * np.expm1(-log_b))
    jacobian = 0.5 * math.pi / np.cosh(0.5 * u) ** 2
    integral = np.einsum("pnj,n->j", height * jacobian * half, _WEIGHTS)
    return np.log(alpha / (1.0 - alpha) / math.pi * integral)


@functools.lru_cache(maxsize=32)
def _density_table(alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev coefficients of :func:`_log_angle_integral` in ``log W``.

    On the first piece ``log f`` less its limit is a power series in
    ``x**(-alpha)``, and on the last one the integral has an expansion in ``1 / W``.
    Both variables are 0 at infinity, so the two pieces have no outer end.

    Returns
    -------
    edges : numpy.ndarray, shape (n_pieces - 1,)
        Values of ``log W`` that separate the pieces.
    coefficients : numpy.ndarray, shape (16, n_pieces)
        Coefficients on each piece.
    """
    beta = 1.0 - alpha
    # W is w A(0), with A(0) = (1 - α) α^(α / (1 - α)).
    log_smallest_angle = math.log1p(-alpha) + alpha / beta * math.log(alpha)
    first = log_smallest_angle + math.log(_FIRST_PIECE) / beta
    edges = [math.log(_LAST_PIECE / alpha)]
    while edges[-1] > first:
        # The function varies on the scale of 1 near log W = 0 and more slowly below.
        edges.append(edges[-1] - max(1.5, -0.5 * edges[-1]))
    edges[-1] = first
    edges = np.array(edges[::-1])

    unit = 0.5 * (1.0 + _POINTS)[:, None]
    log_w = np.hstack(
        [
            first + np.log(unit) / beta,
            edges[:-1] + np.diff(edges) * unit,
            edges[-1] - np.log(unit),
        ]
    )
    values = _log_angle_integral(log_w.ravel(), alpha).reshape(log_w.shape)
    piece = np.broadcast_to(np.arange(edges.size + 1), log_w.shape)
    values -= _leading_term(log_w, piece, edges, alpha)
    return edges, _TO_COEFFICIENTS @ values


def _leading_term(
    log_w: np.ndarray, piece: np.ndarray, edges: np.ndarray, alpha: float
) -> np.ndarray:
    """What the table leaves out: the behaviour at infinity on the two end pieces."""
    return np.select(
        [piece == 0, piece == edges.size],
        [(1.0 - alpha) * log_w + np.exp(log_w), 0.5 * log_w],
        0.0,
    )


def _log_density_factor(log_w: np.ndarray, alpha: float) -> np.ndarray:
    """:func:`_log_angle_integral` from the table."""
    edges, coefficients = _density_table(alpha)
    piece = np.searchsorted(edges, log_w)
    low, high = np.append(-np.inf, edges)[piece], np.append(edges, np.inf)[piece]
    position = np.select(
        [piece == 0, piece == edges.size],
        [np.exp((1.0 - alpha) * (log_w - high)), np.exp(low - log_w)],
        (log_w - low) / (high - low),
    )
    # Clenshaw's recurrence, with the coefficients of each point's own piece. `chebval`
    # with `tensor=False` takes twice as long for many points.
    x = 2.0 * position - 1.0
    current = previous = np.zeros_like(x)
    for row in coefficients[:0:-1]:
        current, previous = row[piece] + 2.0 * x * current - previous, current
    total = coefficients[0][piece] + x * current - previous
    return total + _leading_term(log_w, piece, edges, alpha)


def tempered_stable_logpdf(
    theta_val: ArrayLike, alpha_val: float, lam_val: float, delta_val: float
) -> float | np.ndarray:
    """Numeric log density of the tempered stable prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s). The density is zero for ``theta_val <= 0``.
    alpha_val : float
        Index, between 0.01 and 0.99.
    lam_val : float
        Tempering rate.
    delta_val : float
        Scale.

    Returns
    -------
    float or numpy.ndarray
        ``log p(theta)`` matching the shape of ``theta_val``.
    """
    theta_arr = np.asarray(theta_val, dtype=float)
    inside = ~((theta_arr <= 0.0) | (theta_arr == np.inf))  # nan stays nan
    safe = np.where(inside, theta_arr, 1.0)
    beta = 1.0 - alpha_val
    c = delta_val * lam_val**alpha_val
    mean = alpha_val * c / lam_val
    with np.errstate(all="ignore"):
        distance = np.log(safe) - math.log(mean)
        near = np.abs(distance) < beta
        distance = np.where(near, np.log(safe / mean), distance)
        # The exponent c - W - lam theta has its maximum, 0, at the mean.
        steep = -alpha_val / beta * distance  # W = beta c exp(steep)
        exponent = -c * np.where(
            near,
            beta * np.expm1(steep) + alpha_val * np.expm1(distance),
            beta * np.exp(steep) + lam_val * safe / c - 1.0,
        )
        log_w = math.log(beta * c) + steep
        out = exponent + _log_density_factor(log_w, alpha_val) - np.log(safe)
    return np.where(inside, out, -np.inf)[()]


# ============================================================
# Registry factory
# ============================================================
def _check_scales(alpha: float, lam: float, delta: float) -> None:
    """Refuse a density that is too narrow for float64 or reaches out of its range."""
    given = f"alpha = {alpha}, lam = {lam} and delta = {delta}"
    log_c = math.log(delta) + alpha * math.log(lam)
    if not math.log(_SMALLEST_C) <= log_c <= math.log(_LARGEST_C):
        raise ValueError(
            "Prior 'tempered stable': delta * lam**alpha must lie between "
            f"{_SMALLEST_C:g} and {_LARGEST_C:g} for accurate results, got {given}."
        )
    # In the exponent c - W - lam theta of the density, one term reaches -60 less the
    # others at each of these.
    log_reach = math.log(math.exp(log_c) + 60.0)
    log_mean = math.log(alpha) + log_c - math.log(lam)
    steepness = alpha / (1.0 - alpha)
    lowest = log_mean - (log_reach - log_c - math.log1p(-alpha)) / steepness
    highest = log_reach - math.log(lam)
    if lowest < math.log(_SMALLEST_THETA) or highest > math.log(_LARGEST_THETA):
        raise ValueError(
            f"Prior 'tempered stable': the density for {given} extends beyond theta = "
            f"{_SMALLEST_THETA:g} or {_LARGEST_THETA:g}. A larger delta raises the "
            "lower end, and a larger lam lowers the upper end."
        )


@register_prior("tempered stable")
def tempered_stable_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the tempered stable prior.

    Parameters
    ----------
    params : dict
        Must contain ``alpha`` (index), ``lam`` (tempering rate) and ``delta``
        (scale), all positive.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or not positive, if ``alpha`` lies
        outside 0.01 to 0.99, if ``delta * lam**alpha`` exceeds 1e7, or if the density
        extends beyond the range of float64.
    """
    alpha, lam, delta = read_hyperparameters(
        "tempered stable", params, ("alpha", "lam", "delta")
    )
    if not _SMALLEST_INDEX <= alpha <= _LARGEST_INDEX:
        raise ValueError(
            f"Prior 'tempered stable': alpha must lie between {_SMALLEST_INDEX} and "
            f"{_LARGEST_INDEX} for accurate results, got {alpha}."
        )
    _check_scales(alpha, lam, delta)

    cgf_sym = delta * lam**alpha - delta * (lam - t) ** alpha

    def cgf_jax(t_val: Any) -> Any:
        return -delta * lam**alpha * jnp.expm1(alpha * jnp.log1p(-t_val / lam))

    return make_prior_spec(
        mgf_sym=sp.exp(cgf_sym),
        logpdf_func=lambda x: tempered_stable_logpdf(x, alpha, lam, delta),
        cgf=lambda t_val: tempered_stable_cgf(t_val, alpha, lam, delta),
        cgf_jax=cgf_jax,
        mgf_jax=lambda t_val: jnp.exp(cgf_jax(t_val)),
        log_mgf_derivative=lambda order, t_val: tempered_stable_log_mgf_derivative(
            order, t_val, alpha, lam, delta
        ),
        # The density decays like exp(-lam theta), so every moment is finite.
        max_finite_moment=float("inf"),
        mgf_finite_below=lam,
        support=(0.0, float("inf")),
    )
