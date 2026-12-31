r"""Beta-prime prior density and derivatives of its MGF.

For shapes :math:`a > 0` and :math:`b > 0` and a scale :math:`s > 0`, the
beta-prime density on :math:`\theta > 0` is

.. math::

   p(\theta; a, b, s)
       = \frac{1}{B(a, b)\, s} \left(\frac{\theta}{s}\right)^{a-1}
         \left(1 + \frac{\theta}{s}\right)^{-a-b},

with :math:`B` the beta function. The hyperparameters are named ``a``, ``b`` and
``scale``, and ``scale`` is 1 where it is left out. The density behaves like
:math:`\theta^{a-1}` near zero and like :math:`\theta^{-b-1}` for large
:math:`\theta`.

The MGF is finite for :math:`t \le 0` only. For :math:`t < 0` and every real
order :math:`q \ge 0`,

.. math::

   D^q M(t) = s^q\, \frac{\Gamma(a+q)\,\Gamma(a+b)}{\Gamma(a)\,\Gamma(b)}\;
              U(a+q,\, 1+q-b,\, -st),

where :math:`U` is Tricomi's confluent hypergeometric function. At :math:`t = 0`
the derivative is the moment

.. math::

   E[\theta^q] = s^q\, \frac{\Gamma(a+q)\,\Gamma(b-q)}{\Gamma(a)\,\Gamma(b)},
   \qquad q < b,

and moments of order :math:`b` and above are infinite.

The module evaluates :math:`U` from its integral representation with a fixed
number of nodes. Where these do not resolve the integrand, for example at order 0
with ``a`` below about 0.3, the derivative is ``nan`` and ``method="auto"``
integrates the density. The incomplete MGF is integrated as well. A method that
differentiates a formula for the MGF (``"symbolic"``, ``"bell"``, ``"jax"``,
``"scipy"``, ``"mpmath"``) refuses this prior.

Both shapes must lie between :math:`10^{-5}` and :math:`10^{12}`. The density is
narrow where both are large. For :math:`1/a + 1/b` below about :math:`10^{-8}` its
integration can fail with an error, and the evidence and the moments remain
available. The symbolic density loses digits at large shapes, a relative
:math:`3 \times 10^{-7}` where both are :math:`10^8`.

As a multiplicative random effect with mean one (a frailty), take :math:`b > 1`
and :math:`s = (b - 1)/a`. The variance is then
:math:`(a + b - 1) / (a\,(b - 2))` for :math:`b > 2`, and infinite for
:math:`b \le 2`.

Examples
--------
>>> from jumufraktiv import MGFPrior, mgfDerivative
>>> a, b = 2.0, 4.0
>>> prior = MGFPrior.from_registry(
...     "beta prime", params={"a": a, "b": b, "scale": (b - 1) / a}
... )
>>> print(f"{prior.mgf(-1.0):.6f}")
0.489658
>>> mean = mgfDerivative(1, prior, t=0.0, log=False)
>>> print(f"{mean:.6f}")
1.000000
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike
from scipy.special import betaln, gammaln, xlogy

from jumufraktiv.MGFdictionary.gammaMGF import _stirling_correction
from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior
from jumufraktiv.symbols import theta

#: Range of the shapes in which the derivatives have relative errors below 1e-10.
#: For smaller ones the density spreads over too many powers of ten to be
#: integrated. Where both are large it is narrow, and its rounding gives the
#: density and the CDF relative errors up to 1e-8 at the upper limit.
_SMALLEST_SHAPE, _LARGEST_SHAPE = 1e-5, 1e12

#: Nodes of the trapezoidal rule, one more than a multiple of 3, and points
#: evaluated together.
_NODES = 241
_BLOCK = 256

#: Candidates for the ends of the rule, in units of the width of the peak. A normal
#: density has fallen by ``exp(-36)`` at the first.
_REACH = 8.5 * 1.15 ** np.arange(22)
#: Size of the integrand at the ends, relative to its peak.
_END = 1e-15

#: Largest relative difference between the rule and the three rules on every third
#: node. The error of the full rule is far smaller, because it falls geometrically
#: with the number of nodes. Two poor sums can agree by chance. Three do not, since
#: their errors are the same oscillation at three phases.
_MAX_DIFFERENCE = 1e-6


def _log_kernel(p: Any, rest: Any, d: Any) -> Any:
    """``p d - log(1 - p + p exp(d))``, for ``rest = 1 - p``.

    With ``p = a / (a + b)`` it is ``log(x**a (1 + x)**(-a - b)) / (a + b)``, less
    its largest value, at a distance `d` in ``log(x)`` from the maximum.
    """
    # The expression is symmetric under p -> 1 - p, d -> -d. The smaller of the
    # two keeps the argument of the logarithm above 1/2.
    p, d = np.minimum(p, rest), np.where(p > rest, -d, d)
    far = d > 500.0  # exp(d) can overflow
    near = np.log1p(p * np.expm1(np.where(far, 0.0, d)))
    return p * d - np.where(far, d + np.log(p), near)


def _stirling_remainder(x: Any) -> Any:
    """``log Γ(x) - (x - 1/2) log x + x - log(2π)/2`` for ``x > 0``."""
    small = np.minimum(x, 100.0)
    exact = gammaln(small) - (small - 0.5) * np.log(small) + small
    return np.where(
        x < 100.0,
        exact - 0.5 * math.log(2.0 * math.pi),
        _stirling_correction(np.maximum(x, 100.0)),
    )


def _log_peak(a: Any, b: Any) -> Any:
    """Largest value of ``log(x p(x))`` at scale 1, which is at ``x = a / b``.

    The logarithm of ``x**a (1 + x)**(-a - b) / B(a, b)`` there, without the
    terms of size ``a + b`` that cancel.
    """
    remainders = (
        _stirling_remainder(a + b) - _stirling_remainder(a) - _stirling_remainder(b)
    )
    return 0.5 * (np.log(a) - np.log1p(a / b) - math.log(2.0 * math.pi)) + remainders


def beta_prime_logpdf(
    theta_val: ArrayLike, a_val: float, b_val: float, scale_val: float
) -> float | np.ndarray:
    """Numeric log density of the beta-prime prior (vectorised).

    Parameters
    ----------
    theta_val : float or array-like
        Evaluation point(s). The density is zero for ``theta_val < 0``.
    a_val, b_val : float
        Shape parameters.
    scale_val : float
        Scale parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log p(theta)`` matching the shape of ``theta_val``. At
        ``theta_val = 0`` it is infinite for ``a_val < 1``.
    """
    x = np.asarray(theta_val, dtype=float)
    inside = ~((x <= 0.0) | (x == np.inf))  # nan stays nan
    log_x = np.log(np.where(inside, x, 1.0))
    total = a_val + b_val
    # Measured from the largest value of `theta p(theta)`, so that a density
    # with large shapes keeps its digits.
    distance = log_x - math.log(scale_val) - math.log(a_val / b_val)
    out = (
        total * _log_kernel(a_val / total, b_val / total, distance)
        + _log_peak(a_val, b_val)
        - log_x
    )
    at_zero = xlogy(a_val - 1.0, 0.0) - betaln(a_val, b_val) - math.log(scale_val)
    return np.where(inside, out, np.where(x == 0.0, at_zero, -np.inf))[()]


def _log_derivative(
    q: np.ndarray, t: np.ndarray, a: float, b: float, scale: float
) -> np.ndarray:
    r"""``log D^q M(t)`` for one-dimensional `q` and `t`, or ``nan``.

    With :math:`x = \theta / s` and :math:`z = -st` it is the integral over
    :math:`y = \log x` of :math:`e^{h(y)}`,
    :math:`h = (a+q)\,y - (a+b) \log(1+x) - zx`, times a constant. The function
    `h` is concave. Because :math:`h' e^h` integrates to zero, so does
    :math:`e^h (1 - w)` with
    :math:`w = \big((a+b)\,x/(1+x) + zx\big) / (a+q)`. The integrand here is
    :math:`w e^h`, which decays at least like :math:`x` near zero, for every
    `a`. It is analytic in a strip around the real line, so the trapezoidal
    rule converges geometrically.
    """
    shape, total = a + q, a + b
    z = -t * scale
    # The root of h' = 0, z x**2 + linear x - shape = 0, without cancellation.
    linear = z + (b - q)
    root = np.sqrt(linear**2 + 4.0 * z * shape)
    peak = np.where(
        linear > 0.0, 2.0 * shape / (linear + root), (root - linear) / (2.0 * z)
    )
    p, rest = peak / (1.0 + peak), 1.0 / (1.0 + peak)
    rate = z * peak

    def integrand(d):
        """``w exp(h)`` at a distance `d` from the peak, where it is 1."""
        ratio = np.exp(d)  # x over its value at the peak
        weight = (total * p / (rest + p * ratio) + rate) * ratio / shape
        exponent = total * _log_kernel(p, rest, d) + rate * (d - np.expm1(d))
        return weight * np.exp(exponent)

    reach = _REACH[:, None] / np.sqrt(total * p * rest + rate)
    left, right = (
        np.take_along_axis(reach, np.argmax(values < _END, axis=0)[None], axis=0)[0]
        for values in (integrand(-reach), integrand(reach))
    )
    step = (left + right) / (_NODES - 1)
    values = integrand(step * np.arange(_NODES)[:, None] - left)
    whole = np.sum(values, axis=0)
    thirds = np.sum(values[:-1].reshape(-1, 3, z.size), axis=0)
    difference = np.max(np.abs(3.0 * thirds / whole - 1.0), axis=0)
    resolved = (difference < _MAX_DIFFERENCE) & (z >= np.finfo(float).tiny)

    log_integral = np.where(resolved, np.log(step * whole), np.nan)
    # At t = 0 the integral is a beta function.
    log_integral = np.where(t == 0.0, -_log_peak(shape, b - q), log_integral)
    log_peak = np.log(peak)
    at_peak = _log_peak(a, b) + total * _log_kernel(
        a / total, b / total, log_peak - math.log(a / b)
    )
    return q * (log_peak + math.log(scale)) - rate + at_peak + log_integral


def beta_prime_log_mgf_derivative(
    order: ArrayLike, t_val: ArrayLike, a_val: float, b_val: float, scale_val: float
) -> float | np.ndarray:
    r"""Log of ``D^order M(t)`` for the beta-prime prior (vectorised).

    Parameters
    ----------
    order : float or array-like
        Derivative order(s), non-negative. Any real order.
    t_val : float or array-like
        Evaluation point(s), at most 0. Broadcast against ``order``.
    a_val, b_val : float
        Shape parameters.
    scale_val : float
        Scale parameter.

    Returns
    -------
    float or numpy.ndarray
        ``log D^order M(t)`` in the broadcast shape of ``order`` and ``t_val``,
        and ``nan`` where the fixed number of nodes does not resolve the
        integral.

    Raises
    ------
    ValueError
        If any order is negative, any ``t_val`` is positive, or ``t_val = 0`` at
        an order of ``b_val`` or above.

    Notes
    -----
    The module docstring has the formula. Tricomi's function is computed from

    .. math::

        \Gamma(A)\, U(A, A + 1 - c, z)
            = \int_0^\infty x^{A-1} (1+x)^{-c}\, e^{-zx}\, dx

    with ``A = a + order`` and ``c = a + b``, by the trapezoidal rule in
    ``log(x)`` around the maximum of the integrand.
    """
    order, t_arr = np.broadcast_arrays(
        np.asarray(order, dtype=float), np.asarray(t_val, dtype=float)
    )
    if np.any(order < 0.0):
        raise ValueError("derivative order must be non-negative")
    if np.any(t_arr > 0.0):
        raise ValueError("the beta-prime MGF is finite only for t <= 0")
    if np.any((t_arr == 0.0) & (order >= b_val)):
        raise ValueError(
            f"D^a M(0) is the moment of order a, which diverges for a >= b = {b_val}"
        )
    out = np.empty(order.size)
    with np.errstate(all="ignore"):
        # PERF: every point has a column of nodes, so many points go in blocks.
        for start in range(0, out.size, _BLOCK):
            part = slice(start, start + _BLOCK)
            out[part] = _log_derivative(
                order.ravel()[part], t_arr.ravel()[part], a_val, b_val, scale_val
            )
    return out.reshape(order.shape)[()]


@register_prior("beta prime")
def beta_prime_factory(params: Mapping[str, float]) -> dict[str, Any]:
    """Build the registry specification for the beta-prime prior.

    Parameters
    ----------
    params : dict
        Must contain the shapes ``a`` and ``b``, and may contain ``scale``, which
        is 1 by default. All are positive.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or not positive, or if ``a`` or
        ``b`` is below 1e-5 or above 1e12.
    """
    a_val, b_val, scale_val = read_hyperparameters(
        "beta prime", {"scale": 1.0, **params}, ("a", "b", "scale")
    )
    for name, value in (("a", a_val), ("b", b_val)):
        if not _SMALLEST_SHAPE <= value <= _LARGEST_SHAPE:
            raise ValueError(
                f"Prior 'beta prime': {name} must lie between {_SMALLEST_SHAPE:g} "
                f"and {_LARGEST_SHAPE:g} for accurate results, got {value}."
            )

    ratio = theta / scale_val
    pdf_sym = ratio ** (a_val - 1) * (1 + ratio) ** (-a_val - b_val)
    return make_prior_spec(
        pdf_sym=pdf_sym * sp.exp(-betaln(a_val, b_val)) / scale_val,
        logpdf_func=lambda x: beta_prime_logpdf(x, a_val, b_val, scale_val),
        log_mgf_derivative=lambda order, t_val: beta_prime_log_mgf_derivative(
            order, t_val, a_val, b_val, scale_val
        ),
        # The tail is theta**(-b - 1), so E[Theta^q] is finite for q < b, and
        # M(t) diverges at every t > 0. M(0) = 1 is finite.
        max_finite_moment=b_val,
        mgf_finite_below=0.0,
        support=(0.0, float("inf")),
    )
