r"""Special functions that SciPy or SymPy lack, or evaluate inaccurately here.

The priors whose density is a power law on an interval need one function: the
exponential integral

.. math::

   E_p(z) = \int_1^\infty x^{-p} e^{-z x}\, dx = z^{p-1}\, \Gamma(1 - p, z)

at real order, together with the same integral stopped at ``x = 1 + span``,
which is what a derivative of the MGF, an incomplete MGF and a power law between
two breaks reduce to.
SciPy has it at integer order only, and its ``gammaincc`` needs a positive
first argument. ``mpmath.expint`` takes a real order but loses every digit at
steep slopes: ``E_101(300)`` comes out ``1e49`` times too large at 30 digits.

Three forms are supplied:

- :func:`log_upper_gamma_scaled`, the logarithm in float64, vectorised;
- :func:`expint`, its exponential;
- :class:`Expint`, the SymPy function, evaluated at any precision.

``sympy.lambdify`` compiles an expression against a stack of modules, and every
name it cannot resolve is left as a bare global, so the compiled function
raises ``NameError`` on its first call. :data:`LAMBDIFY_NAMESPACE` supplies
the names that would otherwise do that.

This module belongs to neither the prior layer nor the dispatch layer in the
sense the architecture rules police. An exponential integral is a mathematical
function and says nothing about which distribution uses it.
"""

import math

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import mpmath as mp
import numpy as np
import sympy as sp
from jax.custom_derivatives import SymbolicZero
from scipy.special import exprel, gammainc, gammaincc, gammaln
from sympy.core.function import ArgumentIndexError

from jumufraktiv.logsum import logminus

#: Below this argument the integral is a power series; above it, a continued
#: fraction. The series cancels by at most exp(2 * _SPLIT).
_SPLIT = 2.0

#: The regularised incomplete gammas are used down to this value. Closer to
#: underflow they lose digits, and the continued fractions take over.
_TINY = 1e-280

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


# ============================================================
# Building blocks, for 1-D float arrays of one shape
#
# Each returns the log of an integral of x^(a-1) e^(-z x).
# ============================================================
def _upper_fraction(a, z):
    """``e^z`` times the integral over ``[1, inf)``, by continued fraction.

    Legendre's fraction for the upper incomplete gamma, evaluated from the
    bottom. The depth reaches float64 precision for ``z >= _SPLIT`` when
    ``a <= 0``, and for any ``a`` in the tail where ``gammaincc`` underflows.
    """
    f = 0.0
    for k in range(int(100.0 / z.min()) + 15, 0, -1):
        f = k * (k - a) / (z + (2 * k + 1 - a) - f)
    return 1.0 / (z + (1.0 - a) - f)


#: Below this a regularised lower incomplete gamma is computed from a continued
#: fraction. For an order near 1e6 and above, SciPy sums a series from 4.5
#: standard deviations below the mean, where the fraction is 3.4e-6, and stops it
#: after 2000 terms, which is too few.
_LOWER_TAIL = 1e-5


def _lower_fraction(a, z, depth):
    """``e^z`` times the integral over ``[0, 1]``, by continued fraction.

    DLMF 8.9.1. For any ``a > 0`` it reaches float64 precision with 7 terms in
    the tail where ``gammainc`` is below `_TINY`, and with 31 where it is below
    `_LOWER_TAIL`.
    """
    f = 0.0
    for k in range(depth - 1, -1, -1):
        f = (a + k) * z / (a + 2 * k + 1 + (k + 1) * z / (a + 2 * k + 2 - f))
    return 1.0 / (a - f)


def _log_series(a, z, width):
    """The integral over ``[1, e^width]`` when ``z e^width <= _SPLIT``.

    Integrates the power series of the exponential. ``exprel`` carries each
    term through ``a + j = 0``, where the power integral becomes a logarithm.
    """
    lift = np.maximum(a, 0.0)
    base = np.exp((a - lift) * width)
    end = z * np.exp(width)
    total = np.zeros_like(z)
    from_start = np.ones_like(z)
    from_end = np.ones_like(z)
    for j in range(30):
        x = (a + j) * width
        total += np.where(x >= 0.0, base * from_end, from_start) * exprel(-np.abs(x))
        from_start *= -z / (j + 1)
        from_end *= -end / (j + 1)
    return lift * width + np.log(width * total)


def _log_tail(a, z):
    """The integral over ``[1, inf)``."""
    out = np.empty_like(z)
    q = np.where(a > 0.0, gammaincc(np.abs(a), z), 0.0)
    body = q > _TINY
    out[body] = np.log(q[body]) + gammaln(a[body]) - a[body] * np.log(z[body])

    far = ~body & (z >= _SPLIT)
    if np.any(far):
        out[far] = np.log(_upper_fraction(a[far], z[far])) - z[far]

    # Only a <= 0 is left. Split at x = _SPLIT / z; both parts are positive.
    near = ~body & (z > 0.0) & ~far
    if np.any(near):
        a_near, z_near = a[near], z[near]
        width = np.log(_SPLIT) - np.log(z_near)
        rest = np.log(_upper_fraction(a_near, np.full_like(z_near, _SPLIT)))
        out[near] = np.logaddexp(
            _log_series(a_near, z_near, width), a_near * width + rest - _SPLIT
        )

    origin = z == 0.0
    if np.any(origin):
        out[origin] = np.where(a[origin] < 0.0, -np.log(np.abs(a[origin])), np.inf)
    out[np.isnan(a) | np.isnan(z)] = np.nan
    return out


def _log_head(a, z):
    """The integral over ``[0, 1]`` for ``a > 0`` and ``z >= 0``."""
    p = gammainc(a, z)
    # In the tail the power and the gamma function would only cancel.
    far = p <= _LOWER_TAIL
    out = np.empty_like(z)
    out[far] = np.log(_lower_fraction(a[far], z[far], 31)) - z[far]
    a, z, p = a[~far], z[~far], p[~far]
    out[~far] = np.log(p) + gammaln(a) - a * np.log(z)
    return out


def _log_narrow(a, z, width):
    """The integral over ``[1, e^width]`` when its integrand varies by O(1)."""
    y = 0.5 * width * (_NODES[:, None] + 1.0)
    mean = 0.5 * _WEIGHTS @ np.exp(a * y - z * np.expm1(y))
    return np.log(width * mean) - z


def _log_between(a, z, span):
    """The integral over ``[1, 1 + span]``, for finite ``span``.

    A difference of two incomplete gammas is accurate only when they differ.
    ``rise`` and ``fall`` are the changes in the log of the integrand from the
    lower limit to its peak and from the peak to the upper limit. They bound
    the log ratio of the lower and of the upper incomplete gammas from below,
    so whichever reaches 1 says which difference is safe. If neither does, the
    integrand is flat enough for a fixed quadrature rule.
    """
    out = np.empty_like(z)
    width = np.log1p(span)
    end = z * (1.0 + span)

    series = end <= _SPLIT
    if np.any(series):
        out[series] = _log_series(a[series], z[series], width[series])

    peak = np.where(a > 0.0, np.clip(np.log(np.abs(a) / z), 0.0, width), 0.0)
    rise = a * peak - z * np.expm1(peak)
    fall = rise - (a * width - z * span)
    upper = ~series & (fall >= np.maximum(rise, 1.0))
    lower = ~series & ~upper & (rise >= 1.0)
    narrow = ~(series | upper | lower)

    # PERF: differencing the regularised functions needs one gammaln and one
    # log per element. The general form below needs two of each.
    mass = np.zeros_like(z)
    regular = upper & (a > 0.0)
    mass[regular] = gammaincc(a[regular], z[regular]) - gammaincc(
        a[regular], end[regular]
    )
    # SciPy's lower tail loses its digits at a large order; see `_LOWER_TAIL`.
    lower_mass = gammainc(a[lower], end[lower])
    mass[lower] = np.where(
        lower_mass > _LOWER_TAIL,
        lower_mass - np.exp(log_gammainc(a[lower], z[lower])),
        0.0,
    )
    done = mass > _TINY
    out[done] = np.log(mass[done]) + gammaln(a[done]) - a[done] * np.log(z[done])
    upper &= ~done
    lower &= ~done

    if np.any(upper):
        a_up = a[upper]
        out[upper] = logminus(
            _log_tail(a_up, z[upper]),
            a_up * width[upper] + _log_tail(a_up, end[upper]),
        )
    if np.any(lower):
        a_low = a[lower]
        out[lower] = logminus(
            a_low * width[lower] + _log_head(a_low, end[lower]),
            _log_head(a_low, z[lower]),
        )
    if np.any(narrow):
        out[narrow] = _log_narrow(a[narrow], z[narrow], width[narrow])
    return out


# ============================================================
# Numeric functions
# ============================================================
def log_upper_gamma_scaled(a, z, span=np.inf):
    r"""Log of an upper incomplete gamma of real order, with its power removed.

    Parameters
    ----------
    a : float or array-like
        Order. Any real number.
    z : float or array-like
        Argument, ``>= 0``.
    span : float or array-like, optional
        If finite, the integral stops at ``x = 1 + span`` instead of infinity.
        Must be ``>= 0``.

    Returns
    -------
    float or numpy.ndarray
        The log of

        .. math::

           \int_1^{1 + \mathrm{span}} x^{a - 1} e^{-z x}\, dx
           = z^{-a} \big[\Gamma(a, z) - \Gamma(a, z (1 + \mathrm{span}))\big],

        with the broadcast shape of the arguments; a float if all are scalar.
        ``-inf`` where ``span = 0``, and ``inf`` where the integral diverges,
        which is at ``z = 0`` with ``a >= 0`` and infinite ``span``.

    Raises
    ------
    ValueError
        If ``z < 0`` or ``span < 0`` anywhere.

    Notes
    -----
    The absolute error of the log is near ``1e-14`` times the larger of 1 and
    the log itself. The scaling keeps the result finite where ``z**-a`` or
    ``Gamma(a, z)`` alone would leave float64's range.

    ``span`` is the distance past the lower limit, so an interval much shorter
    than its distance from the origin keeps its digits.
    """
    a_all, z_all, span_all = np.broadcast_arrays(
        np.asarray(a, dtype=float),
        np.asarray(z, dtype=float),
        np.asarray(span, dtype=float),
    )
    if np.any(z_all < 0.0):
        raise ValueError("the argument z of an upper incomplete gamma must be >= 0")
    if np.any(span_all < 0.0):
        raise ValueError("span must be >= 0")

    shape = a_all.shape
    a_flat, z_flat, span_flat = a_all.ravel(), z_all.ravel(), span_all.ravel()
    bounded = ~np.isposinf(span_flat)  # nan stays nan
    # The branches rely on log(0) = -inf and on inf where a power overflows.
    with np.errstate(all="ignore"):
        if not np.any(bounded):
            out = _log_tail(a_flat, z_flat)
        elif np.all(bounded):
            out = _log_between(a_flat, z_flat, span_flat)
        else:
            out = np.empty(a_flat.shape)
            out[~bounded] = _log_tail(a_flat[~bounded], z_flat[~bounded])
            out[bounded] = _log_between(
                a_flat[bounded], z_flat[bounded], span_flat[bounded]
            )
    return float(out[0]) if shape == () else out.reshape(shape)


def product_keeps_its_digits(t, scale):
    """Whether float64 holds ``t * scale`` to full precision, elementwise.

    A product below 1e-308 is subnormal and has lost digits, and one above
    1e308 is infinite.
    """
    with np.errstate(over="ignore"):
        z = np.abs(t * scale)
    return (t == 0.0) | ((z > 1e-300) & (z < 1e300))


def log_power_kernel_derivative(order, t, power, lower):
    r"""Log of a derivative of the transform of a power law above a lower limit.

    For :math:`s = -t > 0` and any real :math:`a \ge 0`, the derivative of order
    :math:`a` of :math:`\int_\ell^\infty \theta^{c-1} e^{t\theta}\,d\theta` is

    .. math::

       \int_\ell^\infty \theta^{a+c-1} e^{t\theta}\, d\theta
           = s^{-(a+c)}\, \Gamma(a + c, s\ell).

    Parameters
    ----------
    order : float or array-like
        Derivative order(s) :math:`a`, non-negative.
    t : float or array-like
        Evaluation point(s), strictly negative. Broadcast against ``order``.
    power : float
        The constant :math:`c \ge 0`, which must be positive where ``lower`` is 0.
    lower : float
        The limit :math:`\ell \ge 0`.

    Returns
    -------
    float or numpy.ndarray
        The logarithm in the broadcast shape of ``order`` and ``t``, and ``nan``
        where ``t * lower`` leaves the range of float64.

    Raises
    ------
    ValueError
        If any order is negative or any ``t >= 0``.
    """
    order, t = np.asarray(order, dtype=float), np.asarray(t, dtype=float)
    if np.any(order < 0.0):
        raise ValueError("derivative order must be non-negative")
    if np.any(t >= 0.0):
        raise ValueError("t must be negative, because the integral diverges at t >= 0")
    a = order + power
    if lower == 0.0:
        return (gammaln(a) - a * np.log(-t))[()]
    with np.errstate(over="ignore"):
        z = -t * lower
    out = a * math.log(lower) + log_upper_gamma_scaled(a, z)
    return np.where(product_keeps_its_digits(t, lower), out, np.nan)[()]


def log_gammainc(a, x):
    """Log of the regularised lower incomplete gamma function.

    Parameters
    ----------
    a : float or array-like
        Order, ``> 0``.
    x : float or array-like
        Argument, ``>= 0``. Broadcast against ``a``.

    Returns
    -------
    float or numpy.ndarray
        ``log(scipy.special.gammainc(a, x))``, finite where ``gammainc`` itself
        underflows, and ``-inf`` at ``x = 0``.
    """
    a, x = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(x, dtype=float))
    p = np.asarray(gammainc(a, x))
    with np.errstate(divide="ignore"):
        out = np.array(np.log(p))
    far = (p <= _LOWER_TAIL) & (x > 0.0)
    if np.any(far):
        a, x = a[far], x[far]
        out[far] = a * np.log(x) - x - gammaln(a) + np.log(_lower_fraction(a, x, 31))
    return out if out.ndim else float(out)


def _log_lower_tail(a, x):
    """Log of the regularised lower incomplete gamma in its far tail, in JAX."""
    log_gamma = jsp.gammaln(a)
    return a * jnp.log(x) - x - log_gamma + jnp.log(_lower_fraction(a, x, 7))


_log_lower_tail_jax = jax.custom_jvp(_log_lower_tail)


# PERF: the derivative in x is known in closed form. Left to JAX, nested
# gradients through the fraction make `bell` about seven times slower.
def _log_lower_tail_jvp(primals, tangents):
    (a, x), (a_dot, x_dot) = primals, tangents
    out = _log_lower_tail_jax(a, x)
    out_dot = jnp.zeros_like(out)
    if not isinstance(x_dot, SymbolicZero):
        log_slope = (a - 1.0) * jnp.log(x) - x - jsp.gammaln(a) - out
        out_dot = out_dot + jnp.exp(log_slope) * x_dot
    if not isinstance(a_dot, SymbolicZero):
        out_dot = out_dot + jax.jvp(lambda v: _log_lower_tail(v, x), (a,), (a_dot,))[1]
    return out, out_dot


_log_lower_tail_jax.defjvp(_log_lower_tail_jvp, symbolic_zeros=True)


def log_gammainc_jax(a, x):
    """JAX version of :func:`log_gammainc`.

    Parameters
    ----------
    a : float or jax.Array
        Order, ``> 0``.
    x : float or jax.Array
        Argument, ``>= 0``.

    Returns
    -------
    jax.Array
        Log of the regularised lower incomplete gamma function. It can be
        differentiated in both arguments.
    """
    p = jsp.gammainc(a, x)
    far = p <= _TINY
    # `jnp.where` evaluates both sides, so each gets arguments in its range.
    tail = _log_lower_tail_jax(a, jnp.where(far, x, 0.5 * a))
    return jnp.where(far, tail, jnp.log(jnp.where(far, 1.0, p)))


def expint(n, z, span=np.inf):
    """The generalised exponential integral ``E_n(z)``, for real order.

    Parameters
    ----------
    n : float or array-like
        Order. Real, and not restricted to integers.
    z : float or array-like
        Argument, ``>= 0``. Broadcast against ``n``.
    span : float or array-like, optional
        If finite, the integral over ``x`` stops at ``1 + span``.

    Returns
    -------
    float or numpy.ndarray
        ``E_n(z)``, scalar if all inputs are scalar.

    Raises
    ------
    ValueError
        If ``z < 0`` or ``span < 0`` anywhere.

    Notes
    -----
    ``scipy.special.expn`` cannot serve this: it takes an integer order and
    **truncates a real one**, so ``expn(2.5, x)`` silently returns
    ``expn(2, x)``.
    """
    out = log_upper_gamma_scaled(1.0 - np.asarray(n, dtype=float), z, span)
    with np.errstate(over="ignore", under="ignore"):
        result = np.exp(out)
    return float(result) if np.ndim(result) == 0 else result


def refuse_jax(quantity):
    """Raise for a quantity whose JAX form would need :func:`expint`.

    Parameters
    ----------
    quantity : str
        What was asked for, such as ``"Pareto CGF"``.

    Raises
    ------
    NotImplementedError
        Always. ``jax.scipy.special`` has ``expn`` at integer order and
        ``gammaincc`` for a positive first argument, and neither reaches
        ``E_p(z)`` at real ``p``.
    """
    raise NotImplementedError(
        f"The {quantity} has no JAX implementation. It requires the generalised "
        "exponential integral at real order, and jax.scipy.special provides expn "
        "at integer order only and gammaincc for a positive first argument only. "
        "Use method='auto' or method='symbolic'."
    )


# ============================================================
# SymPy function
# ============================================================
_MP_SPLIT = 8


def _mp_fraction(a, z):
    """`_upper_fraction` in mpmath, with ``e^-z`` included."""
    f = mp.mpf(0)
    for k in range(int((mp.mp.prec + 30) ** 2 / (30 * z)) + 15, 0, -1):
        f = k * (k - a) / (z + 2 * k + 1 - a - f)
    return mp.exp(-z) / (z + 1 - a - f)


def _mp_power_series(a, z):
    """`_log_tail` in mpmath, on the ordinary scale, for ``a <= 0`` and small ``z``.

    ``z**-a Gamma(a) - sum_k (-z)**k / (k! (a + k))``. At ``a = -m`` the gamma
    function and the term ``k = m`` have poles that cancel, leaving a logarithm.
    Next to it they are large, so the digits they cancel are added first.
    """
    m = -int(mp.nint(a))
    offset = a + m
    with mp.extraprec(max(0, -mp.mag(offset)) if offset else 0):
        if offset:
            lead = mp.gamma(a) * z**-a
        else:
            lead = (-z) ** m / mp.factorial(m) * (mp.digamma(m + 1) - mp.log(z))
        total, power, k = mp.mpf(0), mp.mpf(1), 0
        while k <= m or abs(power) > mp.eps * abs(total):
            if a + k:
                total += power / (a + k)
            k += 1
            power *= -z / k
        return lead - total


def _mp_tail(a, z):
    """`_log_tail` in mpmath, on the ordinary scale, for ``z > 0``."""
    if a > 0:
        return mp.gammainc(a, z) * z**-a
    return _mp_power_series(a, z) if z < _MP_SPLIT else _mp_fraction(a, z)


def _mp_head(a, z):
    """`_log_head` in mpmath, on the ordinary scale, for ``0 < z < a``."""
    total, term, k = mp.mpf(0), 1 / a, 0
    while term > mp.eps * total:
        total += term
        k += 1
        term *= z / (a + k)
    return mp.exp(-z) * total


def _mp_series(a, z, width):
    """`_log_series` in mpmath, on the ordinary scale."""
    end = z * mp.exp(width)
    total, power, k = mp.mpf(0), mp.mpf(1), 0
    while True:
        n = a + k
        term = power * (mp.expm1(n * width) / n if n else width)
        total += term
        if k > end and abs(term) <= mp.eps * abs(total):
            return total
        k += 1
        power *= -z / k


def _mp_expint(p, z, span):
    """``E_p(z)``, stopped at ``1 + span``, at mpmath's current precision."""
    a = 1 - p
    if mp.isinf(z):
        return mp.mpf(0)
    if mp.isinf(span):
        return _mp_tail(a, z) if z else -1 / a
    if z * (1 + span) <= _MP_SPLIT:
        return _mp_series(a, z, mp.log1p(span))
    # Add the bits that the subtraction cancels, until enough survive.
    extra = 0
    while True:
        with mp.extraprec(extra):
            end = z * (1 + span)
            ratio = mp.exp(a * mp.log1p(span))
            if end < a:
                larger, smaller = ratio * _mp_head(a, end), _mp_head(a, z)
            else:
                larger, smaller = _mp_tail(a, z), ratio * _mp_tail(a, end)
            value = larger - smaller
            lost = mp.mag(larger) - mp.mag(value) if value else mp.mp.prec
        if lost <= extra:
            return +value
        extra = lost + 10


class Expint(sp.Function):
    """``E_p(z)`` as a SymPy function, optionally stopped at ``x = 1 + span``.

    ``Expint(p, z)`` is ``int_1^inf x**(-p) exp(-z x) dx`` and
    ``Expint(p, z, span)`` is the same integral over ``[1, 1 + span]``.

    Notes
    -----
    The complete form is :class:`sympy.expint`, which ``rewrite(sympy.expint)``
    returns. This class differs in two ways.

    Its values are right for any order. ``sympy.expint`` is evaluated by
    ``mpmath.expint``, which is wrong by many orders of magnitude at steep
    slopes.

    The stopped form is one function. Written as
    ``E_p(z) - (1 + span)**(1 - p) * E_p(z (1 + span))`` it is a difference of
    two infinite terms at ``z = 0`` for ``p <= 1``, although the integral over
    a bounded interval is finite there. That is the case of a moment
    ``E[Theta**a]`` whose order lies between the two slopes of a broken power
    law.
    """

    nargs = (2, 3)

    # `lambdify` uses this under every module, so that no namespace is needed.
    @staticmethod
    def _imp_(p, z, span=np.inf):
        if isinstance(z, mp.mpf):
            return _mp_expint(mp.mpf(p), z, mp.mpf(span))
        return expint(p, z, span)

    @classmethod
    def eval(cls, p, z, span=None):
        """Canonicalise trivial cases of ``Expint(p, z, span)``.

        Parameters
        ----------
        p : sympy.Expr
            Order of the exponential integral.
        z : sympy.Expr
            Non-negative argument.
        span : sympy.Expr, optional
            Interval width past ``x = 1``. Infinite ``span`` collapses to the
            two-argument form; zero ``span`` returns ``0``.

        Returns
        -------
        sympy.Expr or None
            Simplified expression for boundary cases, or ``None`` to remain
            unevaluated.
        """
        if span is sp.S.Infinity:
            return cls(p, z)
        if span is not None:
            return sp.S.Zero if span.is_zero else None
        if z.is_zero and p.is_number and p <= 1:
            return sp.S.Infinity
        return None

    def fdiff(self, argindex=1):
        """Return the derivative with respect to argument ``argindex``.

        Parameters
        ----------
        argindex : int, optional
            1-based argument index (``2`` for ``z``, ``3`` for ``span``).

        Returns
        -------
        sympy.Expr
            Partial derivative expression.

        Raises
        ------
        sympy.core.function.ArgumentIndexError
            If ``argindex`` is not ``2`` or ``3`` (no closed-form derivative in
            ``p`` is implemented).
        """
        p, z, *rest = self.args
        if argindex == 2:
            return -self.func(p - 1, z, *rest)
        if argindex == 3:
            end = 1 + rest[0]
            return end**-p * sp.exp(-z * end)
        raise ArgumentIndexError(self, argindex)

    def _eval_evalf(self, prec):
        if not all(arg.is_number for arg in self.args):
            return None
        with mp.workprec(prec + 50):
            # Without `allow_ints=False` a SymPy integer arrives as a Python int,
            # and divisions such as `1 / a` are then done in float64.
            p, z, *rest = (
                arg._to_mpmath(prec + 50, allow_ints=False) for arg in self.args
            )
            span = rest[0] if rest else mp.inf
            if any(mp.im(v) != 0 for v in (p, z, span)) or z < 0 or span < 0:
                return None
            value = _mp_expint(p, z, span)
        return sp.Float._new(value._mpf_, prec)

    def _eval_rewrite_as_expint(self, p, z, span=None, **kwargs):
        whole = sp.expint(p, z)
        if span is None:
            return whole
        end = 1 + span
        return whole - end ** (1 - p) * sp.expint(p, z * end)


#: Passed to :func:`sympy.lambdify` ahead of ``scipy`` and ``numpy``, so these
#: take precedence over anything of the same name in either.
LAMBDIFY_NAMESPACE = {"expint": expint, "Expint": expint}
