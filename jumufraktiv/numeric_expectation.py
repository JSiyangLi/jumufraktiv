"""Compute ``D^a M(t)`` as the expectation it is, rather than by differentiating.

The operator's defining property is

.. math::

    D^a M(t) = \\mathbb{E}\\!\\left[\\Theta^a e^{t\\Theta}\\right]
             = \\int_0^\\infty \\theta^a e^{t\\theta} p(\\theta)\\, d\\theta

so a prior that supplies a density can have the quantity computed directly.
Every other backend takes the derivative of the MGF instead, symbolically or by
quadrature over the fractional-integral kernel.

Why this route exists
---------------------
**The integrand here is positive**, so it cannot cancel. For a prior whose CGF
derivatives alternate in sign, a differentiated MGF does.

Measured against a Uniform(0.5, 2) prior at ``t = -1``, with an mpmath oracle at
80 digits as the reference:

======  ======================  ====================
order   differentiated MGF      this route (float64)
======  ======================  ====================
12      2.2e-10                 6.0e-17
20      1.8e-02                 1.9e-16
30      5.4e+09                 2.0e-15
100     --                      2.0e-15
======  ======================  ====================

The middle column is the symbolic derivative evaluated in float64, whose terms
cancel through 7 digits at order 12 and through more than 25 at order 30.
``method="bell"``, ``"mpmath"`` and, for the registry's priors, ``"jax"`` avoid
the loss with more digits or a rearranged MGF, and take seconds to minutes. This
route never forms the cancelling terms.

How it integrates
-----------------
In ``log(theta)``, over the prior's declared ``support`` split at its
``breakpoints``. On each piece it finds the peak of the integrand, the window
around it that carries the mass, and the part of that window, if any, where
``theta`` or the density is no longer a float64. It then subdivides until every
requested point meets the tolerance on its own. All points of a request go to
the density together. A result that is not known to be right is raised as an
error.

When it is used
---------------
``method="auto"`` prefers this route for **numeric evaluation** where the prior
declares no closed form for the derivative, and for every incomplete MGF. It needs
a density (which is always there, since :class:`MGFPrior` refuses
to construct without one in both its symbolic and its backend mode. An explicit
``method=`` is never diverted.

With ``t=None`` the caller asks for an expression, which only a differentiating
backend can build, so ``auto`` is not diverted then.

:func:`expectation_is_available` reports whether a prior can use this route, so
callers can decide rather than fail.
"""

import contextlib
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np


def expectation_is_available(prior) -> bool:
    """Return True if ``prior`` exposes a density this route can integrate."""
    return (
        getattr(prior, "logpdf_func", None) is not None
        or getattr(prior, "pdf_func", None) is not None
    )


def log_prior_density(prior):
    """Return a callable giving ``log p(theta)``, preferring the log form.

    The result is guaranteed to accept an array of ``theta`` and return one
    value per element (see :func:`_vectorise`, which every caller goes
    through. Downstream code may assume that without checking.
    """
    probe = _probe_points(_support_edges(prior))
    log_pdf = getattr(prior, "logpdf_func", None)
    if log_pdf is not None:
        return _vectorise(lambda theta: np.asarray(log_pdf(theta), dtype=float), probe)

    pdf = prior.pdf_func

    def from_pdf(theta):
        with np.errstate(divide="ignore"):
            return np.log(np.asarray(pdf(theta), dtype=float))

    return _vectorise(from_pdf, probe)


def _vectorise(density, probe):
    """Return ``density`` if it takes an array, else an elementwise adapter.

    Decided **once**, by calling it at `probe`, two points inside the support,
    rather than guarded at each call site. That matters for more than tidiness.

    The registry's priors all take arrays. A caller-supplied one need not: a
    density written as ``0.0 if theta >= k else -inf`` accepts a one-element
    array and raises on anything longer, and one written with ``math`` accepts
    no array at all. Handling that per call site turns a real failure into a
    plausible number, because a per-call fallback catches the ``TypeError`` and
    substitutes ``-inf``, turning "this density cannot be called that way"
    into "the integrand has no mass here".

    Probing once removes that: the adapter is chosen before any evaluation, so
    every point sees the same function, and a density that works under neither
    calling convention raises **the caller's own exception** instead of being
    converted into a number.
    """
    # Two elements, deliberately. A one-element array satisfies a Python `if`,
    # so a shorter probe -- or a guard at each call site -- would make the
    # adapter choice, and hence the answer, depend on the batch size.
    probe = np.asarray(probe, dtype=float)
    try:
        with np.errstate(all="ignore"):
            probed = np.asarray(density(probe), dtype=float)
        if probed.shape == probe.shape:
            return density
    except (ValueError, TypeError, FloatingPointError, ZeroDivisionError):
        # Not a failure: the answer to "does this take an array?" is no.
        pass

    def elementwise(theta):
        values = np.asarray(theta, dtype=float)
        flat = []
        for x in values.ravel():
            try:
                value = density(float(x))
            except (OverflowError, ZeroDivisionError):
                # Python arithmetic raises where NumPy returns `inf`. The scan
                # reaches such points for any density that squares `theta`, and
                # `nan` marks them as unusable.
                value = math.nan
            if type(value) is float:
                flat.append(value)
                continue
            one = np.ravel(np.asarray(value, dtype=float))
            if one.size != 1:
                # Taking `one[0]` here would integrate a density that is
                # answering a different question, and say nothing about it.
                raise ValueError(
                    "A density called with a single theta returned "
                    f"{one.size} values. It must return exactly one; the "
                    "elementwise adapter cannot guess which is meant."
                )
            flat.append(float(one[0]))
        return np.asarray(flat, dtype=float).reshape(values.shape)

    # Confirm the adapter works before promising that it does. If the density
    # cannot be called elementwise either, this raises the caller's exception,
    # which is the honest outcome -- and it happens once, at setup, rather than
    # from inside a quadrature where the traceback says nothing useful.
    elementwise(probe)
    return elementwise


#: Relative tolerance on each requested integral when the caller names none.
#: Tight enough that the accuracy is set by rounding in the density.
DEFAULT_TOL = 1e-10

#: The range of ``theta`` the density is evaluated on. It stops short of the
#: ends of float64 so that a product such as ``beta * theta`` does not overflow
#: inside the density. Mass beyond it is supplied by `_add_tails`.
_THETA_MIN = 1e-290
_THETA_MAX = 1e290

#: Beyond these a density that forms ``theta**2`` or ``1 / theta**2`` leaves
#: float64, so a density that stops here is taken to have overflowed rather
#: than to have reached the end of its support.
_OVERFLOW_LOW = 1e-100
_OVERFLOW_HIGH = 1e100

#: A density that stops where its log is this large has left float64, whose
#: logs end near 709 and -745. The margin allows for a change of units.
_LOG_OVERFLOW = 500.0
#: So is one that stops this far below the largest `theta p(theta)` seen.
_TAIL_DROP = 200.0

#: Density of the first scan for mass: one node per 0.25 in ``log(theta)``
#: between 1e-20 and 1e20 and one per 2 beyond, given as the number of nodes up
#: to each of four values of ``log(theta)``.
_SCAN_LOG_THETA = np.array([-670.0, -46.0, 46.0, 670.0])
_SCAN_COUNT = np.array([0.0, 312.0, 680.0, 992.0])

#: Fewest nodes on a piece of the support, and the number to which the scan is
#: refined while some piece shows no mass.
_SCAN_MINIMUM = 33
_SCAN_LIMIT = 2**17

#: The integration window ends where the log integrand is between one and two
#: of these below its peak; ``exp(-50)`` is 2e-22.
_WINDOW_DROP = 50.0


def _lobatto_rule(count):
    """Return the nodes and weights of the Gauss-Lobatto rule on ``[0, 1]``."""
    polynomial = np.polynomial.Legendre.basis(count - 1)
    interior = np.sort(polynomial.deriv().roots().real)
    nodes = np.concatenate([[-1.0], interior, [1.0]])
    weights = 2.0 / (count * (count - 1) * polynomial(nodes) ** 2)
    return 0.5 * (nodes + 1.0), 0.5 * weights


#: Rule applied to every panel. It has nodes on both ends of the panel, so a
#: narrow peak or a jump close to an end still shows up as a disagreement
#: between a panel and its halves.
RULE_NODES, RULE_WEIGHTS = _lobatto_rule(11)

#: Factor on the difference between a panel and its halves in the error estimate.
#: Around a jump the two can agree by chance far better than either is right.
#: Where the integrand is smooth the factor costs nothing, since one halving
#: reduces the difference by about 1e6.
_ERROR_SAFETY = 100.0

#: Limits on the adaptive subdivision. A jump at an undeclared place needs
#: about 35 rounds of halving to reach 1e-10.
_MAX_ROUNDS = 60
_MAX_PANELS = 4096

#: Largest relative error from rounding in the density that is accepted.
_MAX_ROUNDING = 1e-2

#: Relative tolerance on a panel of its own, and the size relative to the largest
#: panel below which it is left as it is.
_PANEL_TOL = 1e-11
#: Disagreement between a panel and its halves that is taken for rounding once
#: halving no longer reduces it.
_PANEL_NOISE = 1e-6
_NEGLIGIBLE_PANEL = 1e-44

_TAIL_ADVICE = (
    "Part of the mass lies where theta or its density is not a float64, and it "
    "cannot be computed there to the tolerance. If the prior's support ends before "
    "that, declare it with `support`."
)

#: Difference in ``log M(t)`` beyond which a density and the MGF given with it are
#: compared more closely.
_MGF_MISMATCH = 1e-7
#: Points remembered for a prior as compared.
_MAX_COMPARED = 1000

#: Scan nodes held at once. Bounds the memory of a large request by splitting it.
_MAX_SCANNED = 2**20

_EPS = float(np.finfo(float).eps)


@dataclass
class _Pieces:
    """The integrals to compute, one per element and piece of the support.

    Attributes
    ----------
    log_density : callable
        ``log p(theta)``, taking and returning a 1-D array.
    element : numpy.ndarray of int, shape (n_rows,)
        The requested integral each row contributes to.
    order, t : numpy.ndarray, shape (n_rows,)
        Derivative order and evaluation point.
    lower, upper : numpy.ndarray, shape (n_rows,)
        Ends of the row's interval; ``upper`` may be infinite.
    first, last : numpy.ndarray, shape (n_rows,)
        Smallest and largest ``theta`` handed to the density. They lie just
        inside the interval, so a jump at a shared end is seen from its own
        side by each of the two pieces.
    """

    log_density: Callable
    element: np.ndarray
    order: np.ndarray
    t: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    first: np.ndarray
    last: np.ndarray

    def select(self, rows):
        """Return the given rows as a new `_Pieces`."""
        kept = {
            field.name: getattr(self, field.name)[rows]
            for field in fields(self)
            if field.name != "log_density"
        }
        return _Pieces(log_density=self.log_density, **kept)

    def density_at(self, theta, rows):
        """Return ``log p`` at `theta`, shape (n_nodes, len(rows))."""
        inside = np.clip(theta, self.first[rows], self.last[rows])
        return _evaluate(self.log_density, inside)

    def log_integrand(self, theta, rows):
        """Return the log integrand in ``log(theta)``, for locating its mass.

        Parameters
        ----------
        theta : numpy.ndarray, shape (n_nodes, n)
            Evaluation points.
        rows : numpy.ndarray of int, shape (n,)
            The row each column belongs to.

        Returns
        -------
        numpy.ndarray, shape (n_nodes, n)
            ``(a + 1) log(theta) + t theta + log p(theta)``, and ``-inf`` where
            the density is zero, infinite or undefined.
        """
        return self.combine(theta, np.log(theta), self.density_at(theta, rows), rows)

    def combine(self, theta, log_theta, log_density, rows):
        """Assemble the log integrand from its parts, all (n_nodes, n)."""
        with np.errstate(invalid="ignore", over="ignore"):
            values = (
                (self.order[rows] + 1.0) * log_theta
                + self.t[rows] * theta
                + log_density
            )
        return np.where(np.isfinite(values), values, -np.inf)

    def tilt(self, theta, start, rows):
        """Return ``(a + 1) log(theta / start) + t (theta - start)``."""
        return (self.order[rows] + 1.0) * _log_ratio(theta, start) + self.t[rows] * (
            theta - start
        )

    def rise(self, theta, log_density, rows, origin):
        """Return the log integrand above its value at ``theta[origin]``.

        Near the peak of an integral of order 1e18 the log integrand is near 1e19
        and rounds by thousands. Its changes are formed here without that rounding.
        """
        with np.errstate(invalid="ignore", over="ignore"):
            values = self.tilt(theta, theta[origin], rows) + (
                log_density - log_density[origin]
            )
        return np.where(np.isfinite(values), values, -np.inf)


def _evaluate(log_density, theta):
    """Call the density on an array of any shape, without its warnings.

    The scan covers the whole of float64, where an ordinary density overflows
    or divides by zero. The callers look at the values instead.
    """
    with np.errstate(all="ignore"):
        return log_density(np.ravel(theta)).reshape(np.shape(theta))


def _log_ratio(numerator, denominator):
    """Return ``log(numerator / denominator)``, accurate for close arguments."""
    difference = numerator - denominator
    close = np.abs(difference) < 0.5 * denominator
    return np.where(
        close,
        np.log1p(np.where(close, difference, 0.0) / denominator),
        np.log(numerator) - np.log(denominator),
    )


def _spaced(start, stop, count):
    """Return `count` points per column, evenly spaced in ``log(theta)``.

    Parameters
    ----------
    start, stop : numpy.ndarray, shape (n,)
        Ends, in either order. Both are reproduced exactly.
    count : int
        Points per column.

    Returns
    -------
    numpy.ndarray, shape (count, n)
    """
    fraction = np.linspace(0.0, 1.0, count)[:, None]
    # Each half is measured from its own end: over the whole of float64 the
    # ratio of the ends is not itself a float64.
    ratio = _log_ratio(stop, start)
    points = np.where(
        fraction <= 0.5,
        start * np.exp(np.minimum(fraction, 0.5) * ratio),
        stop * np.exp((np.maximum(fraction, 0.5) - 1.0) * ratio),
    )
    points[0], points[-1] = start, stop
    return points


# ----------------------------------------------------------------------
# Support
# ----------------------------------------------------------------------
def _support_edges(prior):
    """Return the ends of the pieces the support is split into, shape (n + 1,).

    A prior that declares nothing gets one piece covering every positive
    ``theta``.

    Raises
    ------
    ValueError
        If an end or a breakpoint lies outside the range that is integrated.
    """
    lower, upper = getattr(prior, "support", None) or (0.0, np.inf)
    interior = getattr(prior, "breakpoints", ())
    edges = np.array([lower, *sorted(interior), upper], dtype=float)

    declared = edges[(edges > 0.0) & np.isfinite(edges)]
    if np.any((declared <= _THETA_MIN) | (declared >= _THETA_MAX)):
        raise ValueError(
            f"Prior '{getattr(prior, 'name', '?')}' declares a support or a "
            f"breakpoint outside ({_THETA_MIN:g}, {_THETA_MAX:g}), which cannot "
            "be integrated in float64. Rescale theta."
        )
    return edges


def _probe_points(edges):
    """Return two points inside the first piece of the support, shape (2,)."""
    if edges[0] == 0.0 and np.isinf(edges[1]):
        return np.array([1.0, 2.0])
    if np.isinf(edges[1]):
        return edges[0] * np.array([2.0, 3.0])
    return edges[0] + (edges[1] - edges[0]) * np.array([0.4, 0.6])


def _scan(log_density, edges, seen=None):
    """Evaluate the density on a grid over each piece of the support.

    The density does not depend on the order or the evaluation point, so one
    scan serves every integral of a call.

    Parameters
    ----------
    log_density : callable
        ``log p(theta)``, vectorised.
    edges : numpy.ndarray, shape (n_pieces + 1,)
        Ends of the pieces.
    seen : numpy.ndarray, optional
        Points at which an earlier scan found mass. A piece that shows none is
        then looked at more closely only if one of them lies in it.

    Returns
    -------
    nodes, values : numpy.ndarray, shape (n_nodes, n_pieces)
        Grid points and ``log p`` there.
    """
    lows = np.maximum(edges[:-1], _THETA_MIN)
    highs = np.minimum(edges[1:], _THETA_MAX)
    first, last = _inner_ends(edges)

    start = np.interp(np.log(lows), _SCAN_LOG_THETA, _SCAN_COUNT)
    stop = np.interp(np.log(highs), _SCAN_LOG_THETA, _SCAN_COUNT)
    count = max(_SCAN_MINIMUM, int(np.max(stop - start)) + 2)

    def grid(count, pieces):
        position = np.linspace(start[pieces], stop[pieces], count)
        nodes = np.exp(np.interp(position, _SCAN_COUNT, _SCAN_LOG_THETA))
        nodes[0], nodes[-1] = lows[pieces], highs[pieces]
        nodes = np.clip(nodes, lows[pieces], highs[pieces])
        inside = np.clip(nodes, first[pieces], last[pieces])
        return nodes, _evaluate(log_density, inside)

    every = np.arange(lows.size)
    nodes, values = grid(count, every)
    # A piece showing no mass may hold it between two nodes. It is refined on
    # its own: the others are already seen, and a piece can be truly empty.
    empty = ~np.any(np.isfinite(values), axis=0)
    if seen is not None:
        empty &= np.histogram(seen, edges)[0] > 0
    for piece in np.flatnonzero(empty):
        finer = count
        while finer <= _SCAN_LIMIT:
            finer = 4 * finer
            fine_nodes, fine_values = grid(finer, [piece])
            held = np.flatnonzero(np.isfinite(fine_values[:, 0]))
            if held.size:
                # `count` of the finer nodes, centred on the mass.
                middle = (held[0] + held[-1]) // 2
                kept = np.clip(middle + np.arange(count) - count // 2, 0, finer - 1)
                kept[0], kept[-1] = 0, finer - 1
                nodes[:, piece] = fine_nodes[kept, 0]
                values[:, piece] = fine_values[kept, 0]
                break
    return nodes, values


def _split_at_gaps(log_density, edges, scan):
    """Return `edges` with the ends of every gap the scan shows added.

    A gap that begins or ends where the density has only left float64 is no end
    of the support. The edge is then the scan node inside the gap, which leaves
    the end to `_find_cuts`.
    """
    nodes, values = scan
    held = np.isfinite(values)
    changes = held[1:] != held[:-1]
    seen_below = np.logical_or.accumulate(held, axis=0)[:-1]
    seen_above = np.logical_or.accumulate(held[::-1], axis=0)[::-1][1:]
    row, piece = np.nonzero(changes & seen_below & seen_above)
    if not row.size:
        return edges
    falling = held[row, piece]
    lower, upper = nodes[row, piece], nodes[row + 1, piece]
    inside, outside = np.where(falling, lower, upper), np.where(falling, upper, lower)
    for _ in range(64):
        middle = inside + 0.5 * (outside - inside)
        found = np.isfinite(_evaluate(log_density, middle))
        inside = np.where(found, middle, inside)
        outside = np.where(found, outside, middle)
    at_end, beyond = _evaluate(log_density, np.stack([inside, outside]))
    fallen = _largest_density(scan) - (at_end + np.log(inside)) > _TAIL_DROP
    left_float64 = fallen | (np.abs(at_end) > _LOG_OVERFLOW) | ~np.isneginf(beyond)
    in_gap = np.where(falling, upper, lower)
    ends = np.where(left_float64, in_gap, np.maximum(inside, outside))
    return np.unique(np.concatenate([edges, ends]))


def _largest_density(scan):
    """Return the largest ``log(theta p(theta))`` that the scan met."""
    nodes, values = scan
    return np.max((values + np.log(nodes))[np.isfinite(values)])


def _scan_support(prior):
    """Look at the whole density once, which serves every integral of a call.

    Returns
    -------
    log_density : callable
        ``log p(theta)``, vectorised.
    edges : numpy.ndarray, shape (n_pieces + 1,)
        Ends of the pieces of the support, declared or seen.
    scan : tuple of numpy.ndarray
        Nodes and log densities from `_scan`.

    Raises
    ------
    ValueError
        If no mass is found.
    """
    log_density, edges = log_prior_density(prior), _support_edges(prior)
    scan = _scan(log_density, edges)
    if not np.any(np.isfinite(scan[1])):
        raise _no_mass_error(getattr(prior, "name", "?"))
    split = _split_at_gaps(log_density, edges, scan)
    if split.size > edges.size:
        # A piece where the first scan saw nothing either is a gap.
        seen = scan[0][np.isfinite(scan[1])]
        edges, scan = split, _scan(log_density, split, seen)
    return log_density, edges, scan


def _inner_ends(edges):
    """Return the first and last ``theta`` evaluated in each piece."""
    first = np.maximum(np.nextafter(edges[:-1], np.inf), _THETA_MIN)
    last = np.minimum(np.nextafter(edges[1:], 0.0), _THETA_MAX)
    return first, last


def _split_into_pieces(log_density, edges, scan, order, t, u):
    """Restrict every requested integral to every piece of the support.

    Parameters
    ----------
    log_density : callable
        ``log p(theta)``, vectorised.
    edges : numpy.ndarray, shape (n_pieces + 1,)
        Ends of the pieces.
    scan : tuple of numpy.ndarray
        Nodes and log densities from `_scan`.
    order, t, u : numpy.ndarray, shape (n_elements,)
        The request, with ``u = inf`` where it is not truncated.

    Returns
    -------
    pieces : _Pieces
        The rows on which the integrand is seen to be positive.
    nodes, values : numpy.ndarray, shape (n_nodes, n_rows)
        Scan points of each row, ending at its upper end, and the log
        integrand there.
    """
    element, piece = np.nonzero(u[:, None] > edges[None, :-1])
    first, last = _inner_ends(edges)
    upper = np.minimum(edges[1:][piece], u[element])
    pieces = _Pieces(
        log_density=log_density,
        element=element,
        order=order[element],
        t=t[element],
        lower=edges[:-1][piece],
        upper=upper,
        first=first[piece],
        last=np.minimum(last[piece], upper),
    )

    scan_nodes, scan_values = scan
    ends = np.minimum(upper, _THETA_MAX)
    nodes = np.minimum(scan_nodes[:, piece], ends)
    densities = scan_values[:, piece]
    truncated = np.flatnonzero(u[element] < edges[1:][piece])
    if truncated.size:
        at_end = pieces.density_at(ends[None, truncated], truncated)
        beyond = scan_nodes[:, piece[truncated]] > ends[truncated]
        densities[:, truncated] = np.where(beyond, at_end, densities[:, truncated])

    # PERF: the logarithm of the scan is taken once and shared by every row.
    # Per row it is the largest cost of a call with a thousand points.
    log_nodes = np.minimum(np.log(scan_nodes)[:, piece], np.log(ends))
    values = pieces.combine(nodes, log_nodes, densities, np.arange(element.size))
    seen = np.flatnonzero(np.any(np.isfinite(values), axis=0))
    return pieces.select(seen), nodes[:, seen], values[:, seen]


# ----------------------------------------------------------------------
# Peak and window
# ----------------------------------------------------------------------
def _highest_node(nodes, values):
    """Return the index of the scan node to start each row's peak search from.

    A power-law tail close to its moment bound is flat over hundreds of e-folds,
    and rounding decides which of its nodes is highest. Any node within two nats
    will do, and the one nearest 1 is the furthest from the ends of float64.
    """
    level = values >= np.max(values, axis=0) - 2.0
    return np.argmin(np.where(level, np.abs(np.log(nodes)), np.inf), axis=0)


def _locate_peak(pieces, nodes, values):
    """Find the peak of each row's log integrand to within a few nats.

    Parameters
    ----------
    pieces : _Pieces
        The integrals, ``n_rows`` of them.
    nodes, values : numpy.ndarray, shape (n_nodes, n_rows)
        Scan points and the log integrand there.

    Returns
    -------
    peak, height : numpy.ndarray, shape (n_rows,)
        Position of the peak and the log integrand there.
    bracket : numpy.ndarray, shape (2, n_rows)
        Points on either side of the peak, no further from it than the distance
        over which the integrand changes by a factor of a few.

    Notes
    -----
    Each round replaces the bracket by the neighbours of its best node, so the
    peak is found wherever the integrand has one mode between scan nodes.
    """
    rows = np.arange(nodes.shape[1])
    best = _highest_node(nodes, values)
    before = np.maximum(best - 1, 0)
    after = np.minimum(best + 1, len(nodes) - 1)
    left, peak, right = nodes[before, rows], nodes[best, rows], nodes[after, rows]
    height = values[best, rows]
    lowest = np.minimum(values[before, rows], values[after, rows])

    width = _log_ratio(right, left)
    searching = height - lowest > 1.0
    while True:
        active = np.flatnonzero(searching)
        if not active.size:
            return peak, height, np.stack([left, right])
        trial = np.concatenate(
            [
                _spaced(left[active], peak[active], 17),
                _spaced(peak[active], right[active], 17)[1:],
            ]
        )
        density = pieces.density_at(trial, active)
        # The two halves meet at the best point so far.
        rises = pieces.rise(trial, density, active, origin=len(trial) // 2)
        column = np.arange(active.size)
        # The peak appears more than once where it sits on an end of the bracket,
        # so its neighbours are looked for on either side of all its copies.
        best = np.argmax(rises, axis=0)
        last = len(trial) - 1 - np.argmax(rises[::-1], axis=0)
        before = np.maximum(best - 1, 0)
        after = np.minimum(last + 1, len(trial) - 1)
        left[active] = trial[before, column]
        peak[active] = trial[best, column]
        right[active] = trial[after, column]
        height[active] = pieces.combine(
            peak[active], np.log(peak[active]), density[best, column], active
        )
        lowest = np.minimum(rises[before, column], rises[after, column])

        # A bracket that no longer shrinks is as small as rounding allows.
        previous = width[active]
        width[active] = _log_ratio(right[active], left[active])
        searching[active] = (rises[best, column] - lowest > 1.0) & (
            width[active] < 0.5 * previous
        )


def _enclosing_nodes(nodes, values, peak, threshold):
    """Bracket the outermost point above `threshold` on one side of the peak.

    Parameters
    ----------
    nodes, values : numpy.ndarray, shape (n_nodes, n_rows)
        Scan points ordered from the end of the interval towards the peak, and
        the log integrand there.
    peak, threshold : numpy.ndarray, shape (n_rows,)
        Position of the peak and the level that ends the window.

    Returns
    -------
    outside, inside : numpy.ndarray, shape (n_rows,)
        A point at or below the threshold and one above it. They coincide where
        the integrand is above the threshold at the end of the interval.
    """
    rows = np.arange(nodes.shape[1])
    ascending = nodes[0] <= nodes[-1]
    outer = np.where(ascending, nodes < peak, nodes > peak)
    above = values > threshold
    index = np.minimum(
        np.sum(outer, axis=0),
        np.where(np.any(above, axis=0), np.argmax(above, axis=0), len(nodes)),
    )
    reached = np.minimum(index, len(nodes) - 1)
    is_outer = outer[reached, rows] & (index < len(nodes))
    inside = np.where(is_outer, nodes[reached, rows], peak)
    outside = np.where(index == 0, inside, nodes[np.maximum(index - 1, 0), rows])
    return outside, inside


def _locate_window(pieces, nodes, values, peak, height, drop=_WINDOW_DROP):
    """Find where each row's integrand has fallen far enough to be ignored.

    Parameters
    ----------
    pieces : _Pieces
        The integrals, ``n_rows`` of them.
    nodes, values : numpy.ndarray, shape (n_nodes, n_rows)
        Scan points and the log integrand there.
    peak, height : numpy.ndarray, shape (n_rows,)
        Position of the peak and the log integrand there.
    drop : float, optional
        How far below its peak the log integrand is at the ends of the window.

    Returns
    -------
    ends : numpy.ndarray, shape (2, n_rows)
        Lower and upper end of the window.
    beyond : numpy.ndarray, shape (2, n_rows)
        The nearest point outside the window at which the density is zero or
        undefined. It equals `ends` where the window reaches the end of the
        interval, and is ``nan`` where the integrand died out before that.
    """
    n_rows = peak.size
    # The scan's values and `height` carry rounding, which must not leave a node
    # near the peak out of the window.
    terms = (pieces.order + 1.0) * np.abs(np.log(peak)) + np.abs(pieces.t) * peak
    threshold = height - drop - 8.0 * _EPS * terms
    low = _enclosing_nodes(nodes, values, peak, threshold)
    high = _enclosing_nodes(nodes[::-1], values[::-1], peak, threshold)
    outside = np.concatenate([low[0], high[0]])
    inside = np.concatenate([low[1], high[1]])
    rows = np.tile(np.arange(n_rows), 2)

    # Both sides of every row are searched together, so each step is one call
    # to the density.
    settled = outside == inside
    stopped = settled.copy()
    while not np.all(settled):
        active = np.flatnonzero(~settled)
        trial = np.concatenate(
            [_spaced(outside[active], inside[active], 17), peak[None, rows[active]]]
        )
        density = pieces.density_at(trial, rows[active])
        rises = pieces.rise(trial, density, rows[active], origin=-1)[:-1]
        column = np.arange(active.size)
        above = rises > -drop
        above[-1] = True
        index = np.maximum(np.argmax(above, axis=0), 1)
        outside[active] = trial[index - 1, column]
        inside[active] = trial[index, column]

        rise_outside = rises[index - 1, column]
        close_enough = rise_outside > -2.0 * drop
        exhausted = np.abs(_log_ratio(outside[active], inside[active])) <= 4.0 * _EPS
        settled[active] = close_enough | exhausted
        stopped[active] = exhausted & np.isneginf(rise_outside)

    ends = np.where(stopped, inside, outside)
    beyond = np.where(stopped, outside, np.nan)
    return ends.reshape(2, n_rows), beyond.reshape(2, n_rows)


# ----------------------------------------------------------------------
# Tails beyond float64
# ----------------------------------------------------------------------
def _find_cuts(pieces, height, ends, beyond, tol, largest):
    """Find the windows that end because the density left float64.

    Parameters
    ----------
    pieces : _Pieces
        The integrals, ``n_rows`` of them.
    height : numpy.ndarray, shape (n_rows,)
        The log integrand at each row's peak.
    ends, beyond : numpy.ndarray, shape (2, n_rows)
        The window, from `_locate_window`.
    tol : float
        Relative tolerance. A cut far below it does not matter.
    largest : float
        From `_largest_density`.

    Returns
    -------
    side, rows : numpy.ndarray of int, shape (n_cuts,)
        Indices into `ends`.
    far : numpy.ndarray of bool, shape (n_cuts,)
        True where ``theta`` itself is at the edge of float64, and False where
        ``p(theta)`` underflows, overflows or is undefined at an ordinary
        ``theta``.

    Notes
    -----
    A density that is zero beyond some point is ordinary: that is how an
    undeclared support ends. One that is zero because ``p(theta)`` fell below
    the smallest float64 looks the same, except for its size just before.
    """
    bounds = np.stack([pieces.lower, pieces.upper])
    side, rows = np.nonzero(~np.isnan(beyond) & (ends != bounds))
    if not rows.size:
        return side, rows, np.zeros(0, dtype=bool)

    end = ends[side, rows]
    far = np.where(side == 0, end < _OVERFLOW_LOW, end > _OVERFLOW_HIGH)
    points = np.stack([end, beyond[side, rows]])
    at_end, outside = pieces.density_at(points, rows)
    # The mass per e-fold at the end against the largest the scan saw.
    fallen = largest - (at_end + np.log(end)) > _TAIL_DROP
    left_float64 = ~(outside < np.inf) | (
        np.isneginf(outside) & (fallen | (np.abs(at_end) > _LOG_OVERFLOW))
    )
    # Against the element's highest piece: one far below it carries no mass.
    top = np.full(np.max(pieces.element) + 1, -np.inf)
    np.maximum.at(top, pieces.element, height)
    depth = top[pieces.element[rows]] - pieces.log_integrand(points[:1], rows)[0]
    cut = far | (left_float64 & (depth < 10.0 - np.log(tol)))
    return side[cut], rows[cut], far[cut]


def _add_tails(pieces, peak, height, ends, beyond, tol, describe, largest):
    """Integrate the parts of the support where the density is not a float64.

    Parameters
    ----------
    pieces : _Pieces
        The integrals, ``n_rows`` of them.
    peak, height : numpy.ndarray, shape (n_rows,)
        Position of each row's peak and the log integrand there.
    ends, beyond : numpy.ndarray, shape (2, n_rows)
        The integration window, from `_locate_window`.
    tol : float
        Relative tolerance.
    describe : callable
        Maps an element's index to the text naming it in an error message.
    largest : float
        From `_largest_density`.

    Returns
    -------
    ends : numpy.ndarray, shape (2, n_rows)
        The window, with the ends that have a tail moved towards the peak.
    log_tail, log_error : numpy.ndarray, shape (2, n_rows)
        Log of the mass beyond each end and of its uncertainty; ``-inf`` where
        nothing lies beyond.

    Raises
    ------
    ValueError
        If the integrand does not decay, so that the integral diverges.
    RuntimeError
        If the density underflows, overflows or is undefined under the mass.

    Notes
    -----
    At ``t = 0``, or at a ``t`` close to it, nothing forces the integrand of a
    heavy-tailed prior to decay except the prior's own power law, and most of
    ``E[Theta^a]`` can lie beyond the largest float64 when ``a`` is close to the
    tail index. The same happens at the lower end for a density that rises like
    ``theta^(alpha - 1)`` with ``alpha`` near zero.

    In ``x = log(theta)`` a power law is an exponential, so the mass beyond the
    end is the integrand there divided by its rate of decay. The rate is
    measured on two adjacent spans, and their disagreement is the uncertainty:
    a tail that is not a power law shows up as a large one.
    """
    log_tail = np.full(ends.shape, -np.inf)
    log_error = np.full(ends.shape, -np.inf)
    side, rows, far = _find_cuts(pieces, height, ends, beyond, tol, largest)
    if not rows.size:
        return ends, log_tail, log_error

    # A density about to underflow is subnormal and carries few digits, so the
    # rate is measured further in.
    end = ends[side, rows]
    available = _log_ratio(peak[rows], end)
    retreat = np.minimum(np.abs(available) / 4.0, 40.0)
    end = end * np.exp(np.sign(available) * retreat)
    ends = ends.copy()
    ends[side, rows] = end

    # Three points: the end, and one and two spans from it towards the peak.
    available = _log_ratio(peak[rows], end)
    span = np.minimum(np.abs(available) / 4.0, 150.0)
    steps = np.arange(3.0)[:, None] * np.sign(available) * span
    heights = pieces.log_integrand(end * np.exp(steps), rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = (heights[1] - heights[0]) / span
        rate_before = (heights[2] - heights[1]) / span
        terms = (pieces.order[rows] + 1.0) * np.abs(np.log(end))
        rounding = 4.0 * _EPS * (terms + np.abs(heights[0])) / span
        bound = np.where(side == 0, pieces.lower[rows], pieces.upper[rows])
        remaining = np.abs(np.log(bound) - np.log(end))
        is_power_law = np.abs(rate - rate_before) <= 2.0 * rounding

    # At an ordinary `theta` a density is not expected to be a power law, so it
    # has to have been seen to be one over some distance.
    decays = rate > rounding
    lost = np.flatnonzero(~far & ~(is_power_law & decays & (span > 1.0)))
    if lost.size:
        raise RuntimeError(
            "The density underflows, overflows or is undefined near theta = "
            f"{end[lost[0]]:.3g}, where the integrand for "
            f"{describe(pieces.element[rows[lost[0]]])} still carries mass. Give "
            "the prior a log density that does not go through p(theta), as "
            "`logpdf_func`, or a narrower `support`."
        )
    diverges = np.flatnonzero(np.isinf(remaining) & ~decays)
    if diverges.size:
        where = "0" if side[diverges[0]] == 0 else "infinity"
        raise ValueError(
            f"D^a M(t) for {describe(pieces.element[rows[diverges[0]]])} cannot be "
            f"integrated: the integrand theta^a exp(t theta) p(theta) does not "
            f"decay as theta goes to {where} within the range of float64. Either "
            f"D^a M(t) does not exist, or its mass lies beyond that range."
        )

    mass = _exponential_mass(rate, remaining)
    # Two rates can agree by chance to every digit that rounding leaves.
    others = np.stack([rate_before, rate + 0.25 * rounding])
    error = np.max(np.abs(mass - _exponential_mass(others, remaining)), axis=0)
    # `exp(t theta)` is flat at the end. Where it matters further out, the
    # integrand stops being a power law and the estimate says nothing.
    t = pieces.t[rows]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        reach = np.minimum(remaining, 40.0 / np.abs(rate))
        exponent = np.where(t == 0.0, 0.0, np.abs(t) * end * np.exp(reach))
        matters = (side == 1) & (exponent > tol)
        log_tail[side, rows] = heights[0] + np.log(mass)
        log_error[side, rows] = heights[0] + np.log(np.where(matters, mass, error))
    return ends, log_tail, log_error


def _exponential_mass(rate, length):
    """Return the integral of ``exp(-rate x)`` over ``[0, length]``."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mass = -np.expm1(-rate * length) / rate
    return np.where(rate == 0.0, length, mass)


# ----------------------------------------------------------------------
# Quadrature
# ----------------------------------------------------------------------
class _ScaledIntegrand:
    """The integrand in ``z = log(theta / peak)``, relative to its peak.

    Measuring from the peak keeps ``a log(theta)`` and ``t theta`` small where
    the mass is. Formed directly they reach 1e10 at order 1e9, and their
    rounding would be larger than the tolerance.

    Parameters
    ----------
    pieces : _Pieces
        The integrals, ``n_rows`` of them.
    peak, height : numpy.ndarray, shape (n_rows,)
        Position of each row's peak and the log integrand there.
    n_elements : int
        Number of requested integrals the rows belong to.
    """

    def __init__(self, pieces, peak, height, n_elements):
        self.pieces = pieces
        self.peak = peak
        self.slope = pieces.order + 1.0
        every = np.arange(peak.size)
        self.density_at_peak = pieces.density_at(peak[None], every)[0]

        # One scale per element, so that its pieces add up. It is the height of the
        # highest piece, and `highest` gives the row of that piece.
        self.offset = np.full(n_elements, -np.inf)
        np.maximum.at(self.offset, pieces.element, height)
        self.highest = np.zeros(n_elements, dtype=int)
        at_top = height == self.offset[pieces.element]
        self.highest[pieces.element[at_top]] = every[at_top]
        # A difference of two heights would carry the rounding of both.
        top = self.highest[pieces.element]
        self.shift = pieces.tilt(peak, peak[top], every) + (
            self.density_at_peak - self.density_at_peak[top]
        )

    def log_scale_about(self, theta0, elements):
        """Log of the integrand at each element's peak, measured from `theta0`.

        The part left out is ``a log(theta0) + t theta0``, which can be many orders
        of magnitude larger than what is returned.
        """
        rows = self.highest[elements]
        return (
            self.pieces.tilt(self.peak[rows], theta0, rows)
            + np.log(theta0)
            + self.density_at_peak[rows]
        )

    def exponent(self, z, rows):
        """Return the log integrand relative to the element's peak.

        Parameters
        ----------
        z : numpy.ndarray, shape (n_nodes, n)
            Evaluation points.
        rows : numpy.ndarray of int, shape (n,)
            The row each column belongs to.

        Returns
        -------
        numpy.ndarray, shape (n_nodes, n)
        """
        peak = self.peak[rows]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            # In two steps: a window can reach further than `exp` does.
            step = np.exp(0.5 * z)
            theta = peak * step * step
            moved = np.where(np.abs(z) < 1.0, peak * np.expm1(z), theta - peak)
            return (
                self.slope[rows] * z
                + self.pieces.t[rows] * moved
                + (self.pieces.density_at(theta, rows) - self.density_at_peak[rows])
                + self.shift[rows]
            )

    def panels(self, left, width, rows):
        """Apply the quadrature rule to panels ``[left, left + width]``.

        Parameters
        ----------
        left, width : numpy.ndarray, shape (n,)
            The panels, in ``z``.
        rows : numpy.ndarray of int, shape (n,)
            The row each panel belongs to.

        Returns
        -------
        numpy.ndarray, shape (n,)
        """
        exponent = self.exponent(left + width * RULE_NODES[:, None], rows)
        # `inf` and `nan` are kept: the caller refuses them.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return width * (RULE_WEIGHTS @ np.exp(exponent))

    def share(self):
        """Height of each row's peak relative to the highest of its element."""
        with np.errstate(under="ignore"):
            return np.exp(self.shift)

    def rounding(self, width):
        """Estimate the relative error that rounding gives each row's integrand.

        Parameters
        ----------
        width : numpy.ndarray, shape (n_rows,)
            Scale of each row's peak, in ``z``.

        Returns
        -------
        numpy.ndarray, shape (n_rows,)

        Notes
        -----
        A density with large constants, such as a Gamma with shape 1e8, rounds
        by far more than the size of its value suggests. The rounding is
        therefore measured: over an interval this short the integrand is a
        straight line on either side of the peak, and the departure from the
        fitted line is rounding alone.
        """
        # Unevenly spaced: at even steps the rounding itself can advance evenly.
        position = np.mod(np.arange(1, 33) * 0.5 * (np.sqrt(5.0) - 1.0), 1.0)
        basis = np.linalg.qr(np.stack([np.ones_like(position), position], axis=1)).Q

        rows = np.arange(width.size)
        reach = np.maximum(1e-7 * width, 1e4 * _EPS)
        departure = np.zeros(width.size)
        for side in (-1.0, 1.0):
            exponent = self.exponent(side * position[:, None] * reach, rows)
            usable = np.where(np.isfinite(exponent), exponent, 0.0)
            residual = usable - basis @ (basis.T @ usable)
            departure = np.maximum(departure, np.max(np.abs(residual), axis=0))
        # `a z` and `t (theta - peak)` cancel, and round before they do.
        terms = (self.slope + np.abs(self.pieces.t) * self.peak) * width
        return 4.0 * departure + _EPS * (64.0 + 16.0 * terms)


class _Subdivision:
    """The panels of every row, with the rule applied to each and its halves.

    Parameters
    ----------
    integrand : _ScaledIntegrand
        The integrand.
    ends : numpy.ndarray, shape (2, n_rows)
        Ends of each row's window in ``z``. The first two panels meet at the
        peak, so that one of their nodes is on it however narrow it is.
    """

    def __init__(self, integrand, ends):
        self.integrand = integrand
        side, rows = np.nonzero(ends)
        width = np.abs(ends[side, rows])
        left = np.minimum(ends[side, rows], 0.0)
        self.left, self.width, self.rows = left, width, rows
        halves = self._halves(left, width, rows)
        together = zip((left, width, rows), halves, strict=True)
        values = integrand.panels(*(np.concatenate(pair) for pair in together))
        self.whole = values[: left.size]
        self.halves = values[left.size :].reshape(2, left.size)

    @staticmethod
    def _halves(left, width, rows):
        """Return both halves of each panel, first halves before second ones."""
        half = 0.5 * width
        return (
            np.concatenate([left, left + half]),
            np.concatenate([half, half]),
            np.concatenate([rows, rows]),
        )

    @property
    def element(self):
        """The element each panel belongs to, shape (n,)."""
        return self.integrand.pieces.element[self.rows]

    def integrals(self):
        """Return the integral over each panel, shape (n,)."""
        return self.halves[0] + self.halves[1]

    def errors(self):
        """Return the estimated error of each panel, shape (n,)."""
        # A panel that overflowed gives nan, which `_integrate` refuses.
        with np.errstate(invalid="ignore"):
            return _ERROR_SAFETY * np.abs(self.whole - self.integrals())

    def refine(self, chosen):
        """Replace the chosen panels, a mask of shape (n,), by their halves."""
        children = self._halves(
            self.left[chosen], self.width[chosen], self.rows[chosen]
        )
        quarters = self.integrand.panels(*self._halves(*children)).reshape(2, -1)

        kept = ~chosen
        self.whole = np.concatenate([self.whole[kept], self.halves[:, chosen].ravel()])
        self.halves = np.concatenate([self.halves[:, kept], quarters], axis=1)
        self.left = np.concatenate([self.left[kept], children[0]])
        self.width = np.concatenate([self.width[kept], children[1]])
        self.rows = np.concatenate([self.rows[kept], children[2]])


def _integrate(panels, peak_width, tail, tail_error, tol, describe):
    """Integrate every row by adaptive subdivision, all of them together.

    Parameters
    ----------
    panels : _Subdivision
        The first subdivision, refined in place.
    peak_width : numpy.ndarray, shape (n_rows,)
        Scale of each row's peak in ``z``.
    tail, tail_error : numpy.ndarray, shape (n_elements,)
        Mass outside the window and its uncertainty, on the integrand's scale.
    tol : float
        Relative tolerance for each element.
    describe : callable
        Maps an element's index to the text naming it in an error message.

    Returns
    -------
    numpy.ndarray, shape (n_elements,)
        The integrals, on the integrand's scale.

    Raises
    ------
    RuntimeError
        If some element does not reach its tolerance.

    Notes
    -----
    Each element is held to `tol` on its own: under a shared error norm an
    element that the nodes barely touch looks negligible and is accepted however
    wrong it is. Each round is one call to the density.
    """
    n_elements = tail.size
    target = np.full(n_elements, max(tol, _ERROR_SAFETY * 64.0 * _EPS))

    for round_number in range(_MAX_ROUNDS):
        element, panel_error = panels.element, panels.errors()
        total = tail + np.bincount(element, panels.integrals(), n_elements)
        if not np.all(np.isfinite(total)):
            _refuse_undefined(np.flatnonzero(~np.isfinite(total))[0], describe)
        error = tail_error + np.bincount(element, panel_error, n_elements)

        unfinished = error > target * total
        if not np.any(unfinished):
            return total

        if round_number == 2:
            # Only an element that three rounds did not settle pays for this.
            rounding = np.zeros(n_elements)
            # A piece far below another one rounds by more than it contributes.
            by_row = panels.integrand.share() * panels.integrand.rounding(peak_width)
            np.maximum.at(rounding, panels.integrand.pieces.element, by_row)
            target = np.maximum(target, _ERROR_SAFETY * rounding)
            _check_rounding(np.where(unfinished, rounding, 0.0), describe)
            continue

        count = np.bincount(element, minlength=n_elements)
        share = target * total / np.maximum(2 * count, 1)
        chosen = unfinished[element] & (panel_error > share[element])
        if not np.any(chosen) or np.any(count[unfinished] > _MAX_PANELS):
            break
        panels.refine(chosen)

    worst = int(np.argmax(np.where(unfinished, error / total, 0.0)))
    if tail_error[worst] > target[worst] * total[worst]:
        advice = _TAIL_ADVICE
    else:
        advice = (
            "If the density has jumps, kinks or several separate modes, declare "
            "them through the prior's `breakpoints` and its range through "
            "`support`; otherwise raise `tol`."
        )
    raise RuntimeError(
        f"The quadrature for {describe(worst)} did not converge: its estimated "
        f"relative error is {error[worst] / total[worst]:.1e} against a "
        f"tolerance of {target[worst]:.1e}. {advice}"
    )


def _refuse_undefined(element, describe):
    """Raise for a density that is infinite or undefined where the mass is."""
    raise RuntimeError(
        f"The integrand for {describe(element)} is infinite or undefined inside "
        "the region that carries its mass. Check that the density returns a "
        "finite value throughout its support, and declare its range through the "
        "prior's `support`."
    )


def _check_rounding(rounding, describe):
    """Refuse an integrand whose rounding, shape (n_elements,), hides its shape."""
    worst = int(np.argmax(rounding))
    if rounding[worst] > _MAX_ROUNDING:
        raise RuntimeError(
            f"The integrand for {describe(worst)} cannot be resolved in float64: "
            f"rounding changes it by a relative {rounding[worst]:.1e} at its peak. "
            "This happens at extremely large orders and rates, and for a density "
            "that is infinite at a non-zero end of its support."
        )


def _first_panels(
    pieces, nodes, values, largest, n_elements, tol, describe, drop=_WINDOW_DROP
):
    """Find the mass of every row and divide its window at the peak.

    Parameters
    ----------
    pieces, nodes, values
        From `_split_into_pieces`, ``n_rows`` integrals.
    largest : float
        From `_largest_density`.
    n_elements : int
        Number of requested integrals the rows belong to.
    tol : float
        Relative tolerance.
    describe : callable
        Maps an element's index to the text naming it in an error message.
    drop : float, optional
        How far below its peak the log integrand is at the ends of the window.

    Returns
    -------
    panels : _Subdivision
        Two panels per row, which meet at its peak.
    peak_width : numpy.ndarray, shape (n_rows,)
        Scale of each row's peak in ``z``.
    tail, tail_error : numpy.ndarray, shape (2, n_rows)
        Mass beyond either end of the window and its uncertainty, on the
        integrand's scale.
    """
    peak, height, bracket = _locate_peak(pieces, nodes, values)
    ends, beyond = _locate_window(pieces, nodes, values, peak, height, drop)
    ends, log_tail, log_error = _add_tails(
        pieces, peak, height, ends, beyond, tol, describe, largest
    )
    # Rounding in `peak * exp(z)` must not carry a node out of the window: just
    # beyond its end the density can be zero.
    pieces.first = np.maximum(pieces.first, ends[0])
    pieces.last = np.minimum(pieces.last, ends[1])

    integrand = _ScaledIntegrand(pieces, peak, height, n_elements)
    scale = integrand.offset[pieces.element]
    with np.errstate(under="ignore", over="ignore"):
        tail, tail_error = np.exp(log_tail - scale), np.exp(log_error - scale)
    peak_width = np.max(np.abs(_log_ratio(bracket, peak)), axis=0)
    panels = _Subdivision(integrand, _log_ratio(ends, peak))
    return panels, peak_width, tail, tail_error


def resolve_panels(prior, order, t, drop):
    """Divide one ``D^a M(t)`` into panels that are each accurate on their own.

    :func:`expectationDeriv` stops when the total is accurate, which leaves the
    panels far from the peak unresolved. A tail probability needs them.

    Parameters
    ----------
    prior : MGFPrior
        Prior supplying a density, with its ``support`` and ``breakpoints``.
    order, t : float
        Derivative order and evaluation point.
    drop : float
        How far below its peak the log integrand is followed.

    Returns
    -------
    panels : _Subdivision
        The panels. Their integrals are relative to the peak of the integrand.
    tail : numpy.ndarray, shape (2, n_rows)
        Mass beyond the panels at either end of each piece of the support.
    rounding : numpy.ndarray, shape (n_rows,)
        Relative rounding error of the integrand on each piece.

    Raises
    ------
    ValueError
        If no mass is found, or the integral diverges.
    RuntimeError
        If the density is too irregular to integrate.
    """

    def describe(element):
        return f"prior '{prior.name}' at order {order:g}, t = {t:g}"

    log_density, edges, scan = _scan_support(prior)
    request = (np.array([value], dtype=float) for value in (order, t, np.inf))
    pieces, nodes, values = _split_into_pieces(log_density, edges, scan, *request)
    if not pieces.element.size:
        raise _no_mass_error(prior.name)
    panels, peak_width, tail, tail_error = _first_panels(
        pieces, nodes, values, _largest_density(scan), 1, DEFAULT_TOL, describe, drop
    )
    rounding = panels.integrand.rounding(peak_width)
    _check_rounding(panels.integrand.share() * rounding, describe)

    for _ in range(_MAX_ROUNDS):
        size = panels.integrals()
        if not np.all(np.isfinite(size)):
            _refuse_undefined(0, describe)
        # The distance from the peak rounds too, which shifts a steep integrand by
        # its slope in log(theta) times the rounding. The halves give the slope.
        with np.errstate(divide="ignore", invalid="ignore"):
            steps = np.abs(np.log(panels.halves[0] / panels.halves[1]))
        slope = 2.0 * np.where(np.isfinite(steps), steps, 0.0) / panels.width
        tolerance = np.maximum(_PANEL_TOL, rounding[panels.rows])
        distance = np.minimum(np.abs(panels.left) + panels.width, 1.0)
        tolerance = np.maximum(tolerance, 16.0 * _EPS * slope * distance)
        rough = np.abs(panels.whole - size) > tolerance * size
        rough &= size > np.max(size) * _NEGLIGIBLE_PANEL
        if not np.any(rough):
            break
        if np.sum(rough) > _MAX_PANELS:
            # Far from the peak the density can round by more than it does there.
            if np.all(np.abs(panels.whole - size)[rough] < _PANEL_NOISE * size[rough]):
                break
            raise RuntimeError(
                f"The integrand for {describe(0)} is too irregular to integrate: it "
                "keeps changing as the steps get smaller."
            )
        panels.refine(rough)
    unknown = np.sum(tail_error) / (np.sum(tail) + np.sum(size))
    if unknown > DEFAULT_TOL:
        raise RuntimeError(
            f"The quadrature for {describe(0)} leaves a relative {unknown:.1e} of the "
            f"mass uncertain. {_TAIL_ADVICE}"
        )
    # The rounding is overestimated. One more halving makes the error of the rule
    # negligible next to it.
    panels.refine(np.ones(panels.left.size, dtype=bool))
    return panels, tail, rounding


def _log_expectation(log_density, edges, scan, order, t, u, tol, name, theta0=None):
    """Compute the log of each requested integral.

    Parameters
    ----------
    log_density : callable
        ``log p(theta)``, vectorised.
    edges : numpy.ndarray, shape (n_pieces + 1,)
        Ends of the pieces of the support.
    scan : tuple of numpy.ndarray
        Nodes and log densities from `_scan`.
    order, t, u : numpy.ndarray, shape (n,)
        The request, with ``u = inf`` where it is not truncated.
    tol : float
        Relative tolerance for each integral.
    name : str
        The prior's name, for error messages.
    theta0 : numpy.ndarray, shape (n,), optional
        Return the log of ``E[(Theta / theta0)^a exp(t (Theta - theta0))]`` instead.

    Returns
    -------
    numpy.ndarray, shape (n,)
        ``-inf`` where a truncated integral holds no mass.
    """

    def describe(element):
        text = f"prior '{name}' at order {order[element]:g}, t = {t[element]:g}"
        return text if np.isinf(u[element]) else f"{text}, u = {u[element]:g}"

    results = np.full(order.shape, -np.inf)
    pieces, nodes, values = _split_into_pieces(log_density, edges, scan, order, t, u)

    has_mass = np.zeros(order.size, dtype=bool)
    has_mass[pieces.element] = True
    if np.any(~has_mass & np.isinf(u)):
        raise _no_mass_error(name)
    if not pieces.element.size:
        return results

    panels, peak_width, tail, tail_error = _first_panels(
        pieces, nodes, values, _largest_density(scan), order.size, tol, describe
    )
    tail, tail_error = (
        np.bincount(pieces.element, mass.sum(axis=0), order.size)
        for mass in (tail, tail_error)
    )
    total = _integrate(panels, peak_width, tail, tail_error, tol, describe)
    # A density that is positive at one float64 only has a window of no width. If
    # that point is `u` and there is nothing just below it, the support starts there.
    held = total > 0.0
    empty = ~held & has_mass
    if np.any(empty):
        below = _evaluate(log_density, np.nextafter(u[empty], 0.0))
        if np.any(np.isposinf(u[empty]) | (below > -np.inf)):
            raise _no_mass_error(name)
    if theta0 is None:
        scale = panels.integrand.offset[held]
    else:
        scale = panels.integrand.log_scale_about(theta0[held], np.flatnonzero(held))
    results[held] = scale + np.log(total[held])
    return results


def _no_mass_error(name):
    return ValueError(
        f"No mass was found for prior '{name}': its density is zero or undefined "
        "at every point tried. If the density is confined to a narrow interval, "
        "declare it with `support=(lower, upper)` on the prior."
    )


# ----------------------------------------------------------------------
# Request
# ----------------------------------------------------------------------
def check_integral_exists(order, t, u, prior):
    """Refuse a request with an argument that is not a number, or that diverges.

    Parameters
    ----------
    order, t, u : array-like
        The request, broadcast against each other, with ``u = inf`` where it is
        not truncated.
    prior : MGFPrior
        Consulted for ``is_proper``, ``mgf_finite_below`` and
        ``max_finite_moment``.

    Raises
    ------
    ValueError
        If ``order`` or ``t`` is not finite, if ``u`` is nan, or if the integral
        diverges.

    Notes
    -----
    For ``t < 0`` the exponential dominates any power of ``theta``, so every
    order exists, which is what lets heavy-tailed priors work. At ``t = 0`` the
    value is ``E[Theta^a]`` and that moment has to exist. A truncated integral is
    finite at every ``t``.
    """
    order, t, u = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (order, t, u))
    )
    if not np.all(np.isfinite(order)):
        raise ValueError("The derivative order must be finite.")
    if not np.all(np.isfinite(t)):
        raise ValueError("The evaluation point t must be finite.")
    if np.any(np.isnan(u)):
        raise ValueError("The truncation point u must not be nan.")

    untruncated = np.isposinf(u)
    bound = float(getattr(prior, "mgf_finite_below", np.inf))
    limit = float(getattr(prior, "max_finite_moment", np.inf))
    name = getattr(prior, "name", "this prior")

    if not getattr(prior, "is_proper", True):
        diverges = untruncated & (t >= bound)
        if np.any(diverges):
            point = t[diverges][0] + 0.0
            # The integral can be finite at the end of a domain below zero.
            state = "not available" if point == bound != 0.0 else "infinite"
            raise ValueError(
                f"The derivative of order {order[diverges][0]:g} at t = "
                f"{point:.6g} is {state} for prior '{name}': the prior is "
                "improper, so it has no moments, and its unnormalised Laplace "
                f"transform is taken to be finite only for t < {bound:g}."
            )

    # A positive bound is refused itself. The integral diverges there for most priors
    # and orders, and the prior does not say for which. At the origin it is
    # `E[Theta^a]`, and `max_finite_moment` decides.
    beyond = untruncated & ((t > bound) if bound == 0.0 else (t >= bound))
    if np.any(beyond):
        point = np.max(t[beyond])
        fails, end = "diverges", ""
        if point == bound:
            fails, end = "is not computed", ", and the end of that range is refused"
        raise ValueError(
            f"D^a M(t) = E[Theta^a e^(t Theta)] {fails} at t = {point:.6g} for prior "
            f"'{name}': its MGF is finite only for t <= {bound:g}{end}."
        )
    no_moment = untruncated & (t == 0.0) & (order >= limit)
    if np.any(no_moment):
        raise ValueError(
            f"Cannot evaluate a derivative of order {order[no_moment][0]:g} at "
            f"t = 0 for prior '{name}': E[Theta^{order[no_moment][0]:g}] does not "
            f"exist, since E[Theta^a] is finite only for orders below {limit:g}. "
            f"t = 0 arises when the sufficient statistic b(y) is zero, which "
            f"happens when every observation sits at the boundary the likelihood "
            f"subtracts (for example y == mean, y == 0, or y == scale). Away from "
            f"t = 0 no moment condition applies."
        )


def check_posterior_is_proper(order, t, prior, posterior="The posterior"):
    """Refuse a posterior whose density has an infinite integral.

    The posterior is ``theta^order e^{t theta}`` times the prior density, over the
    derivative ``D^order M(t)``. It is proper where that derivative is finite.

    Parameters
    ----------
    order, t : float
        The total order of the likelihood, and minus its rate ``b``.
    prior : MGFPrior
        As in :func:`check_integral_exists`.
    posterior : str, optional
        The subject of the error message.

    Raises
    ------
    ValueError
        If ``D^order M(t)`` is infinite, or if ``t`` is the end of the domain of
        ``M`` and is not 0.
    """
    if t < min(prior.mgf_finite_below, 0.0):
        return  # Inside the domain, where a derivative of every order is finite.
    try:
        check_integral_exists(order, t, np.inf, prior)
    except ValueError as exc:
        state = "not available" if t == prior.mgf_finite_below != 0.0 else "improper"
        raise ValueError(
            f"{posterior} is {state} at a = {order:g}, b = {0.0 - t:g}. {exc}"
        ) from exc


def _stated_log_mgf(cgf, points):
    """Return the caller's ``log M`` at each point, ``nan`` where it has no value.

    The default method needs no MGF, so one that cannot be evaluated is not a reason
    to refuse. It is the caller's own function and may raise or warn anything.
    """
    values = np.full(len(points), np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for k, point in enumerate(points):
            with contextlib.suppress(Exception):
                values[k] = float(np.ravel(cgf(float(point)))[0])
    # Below this the log of an underflowing M(t) has lost its digits.
    return np.where(np.abs(values) < _LOG_OVERFLOW, values, np.nan)


def _integrals_of_density(prior, points, tol):
    """Return ``log E[exp(t Theta)]`` at each point, ``nan`` where it is refused."""
    t = np.array(points)
    try:
        check_integral_exists(0.0, t, np.inf, prior)
        order, u = np.zeros(t.shape), np.full(t.shape, np.inf)
        name = getattr(prior, "name", "?")
        return _log_expectation(*_scan_support(prior), order, t, u, tol, name)
    except (RuntimeError, ValueError):
        if t.size == 1:
            return np.array([np.nan])
        return np.concatenate([_integrals_of_density(prior, [p], tol) for p in points])


def _rounding_of_log_mgf(cgf, point):
    """Return how far the caller's ``log M`` scatters about a smooth curve at `point`.

    A closed form such as ``(e^{bt} - e^{at}) / ((b - a) t)`` can lose digits. The
    points span 2%, so that a formula with only a few distinct values left shows more
    than one of them.
    """
    offset = 2.0 * np.mod(np.arange(1, 25) * 0.618033988749895, 1.0) - 1.0
    values = _stated_log_mgf(cgf, point * (1.0 + 1e-2 * offset))
    if not np.all(np.isfinite(values)):
        return np.inf
    curve = np.polynomial.Polynomial.fit(offset, values, 5)
    return np.max(np.abs(values - curve(offset)))


def _check_against_mgf(prior, t, tol):
    """Refuse a hand-built density that leaves out part of the MGF given with it.

    The scan of the density can step over a mode or a gap much narrower than its
    spacing. The prior states ``M(t)`` as well, so a missing part shows there. The
    two are compared at ``t = 0`` and at both ends of the points requested, once
    each for a prior. A registry prior declares its support and breakpoints and is
    not compared.

    The check sees nothing where the MGF has no usable value, and it cannot see a
    part that is negligible at the points compared and matters at a high order. It
    also refuses an MGF with a smooth error, such as a quadrature with an absolute
    tolerance where ``M(t)`` is small. A caller can return ``nan`` there.

    Parameters
    ----------
    prior : MGFPrior
    t : numpy.ndarray, shape (n,)
        The evaluation points requested.
    tol : float
        Relative tolerance of the integrals.

    Raises
    ------
    ValueError
        If the two disagree by more than their rounding can explain.
    """
    source = getattr(prior, "_mgf_source", None)
    if source is None or not t.size:
        return
    prior, t = source(t)
    if prior._is_registered or prior.cgf is None:
        return
    # What a comparison rests on. After a change of any of it, compare again.
    limit = max(_MGF_MISMATCH, tol)
    subject = (limit, prior.cgf, prior.pdf_func, prior.logpdf_func)
    subject += (*np.ravel(prior.support), "", *np.ravel(prior.breakpoints))
    if prior._compared is None or prior._compared[0] != subject:
        prior._compared = (subject, {})
    # Replaced below and never changed in place, since threads can share a prior.
    compared = prior._compared[1]
    points = sorted({0.0, np.min(t), np.max(t)} - compared.keys(), key=abs)
    if not points:
        return

    stated = _stated_log_mgf(prior.cgf, points)
    found = _integrals_of_density(prior, points, tol)
    allowed = limit + 1e3 * _EPS * np.abs(stated)
    results = dict(zip(points, found, strict=True))
    at_zero = results.get(0.0, compared.get(0.0))
    for k in np.flatnonzero(np.abs(found - stated) > allowed):
        point = points[k]
        # So close to 0 that the density says no more than it does there.
        near_zero = abs(found[k] - at_zero) < allowed[k]
        rounding = 0.0
        with contextlib.suppress(RuntimeError, ValueError):
            rounding = np.max(resolve_panels(prior, 0.0, point, _WINDOW_DROP)[2])
        if point != 0.0:
            rounding = max(rounding, _rounding_of_log_mgf(prior.cgf, point))
        if (point != 0.0 and near_zero) or abs(found[k] - stated[k]) < 10.0 * rounding:
            continue
        raise ValueError(
            f"The density and the MGF of prior '{prior.name}' disagree at "
            f"t = {point:g}: the density integrates to exp({found[k]:.10g}) and "
            f"the MGF is exp({stated[k]:.10g}). If the density has a narrow mode, "
            "a gap or a jump, declare it with `breakpoints` on the prior. "
            "Otherwise the two describe different priors, or the MGF is not accurate "
            "to 1e-7 at this t."
        )
    if len(compared) > _MAX_COMPARED:
        compared = {0.0: at_zero}
    prior._compared = (subject, {**compared, **results})


def over_first_prior(prior, order, t):
    """Return the request ``(prior, order, t)`` as one of the first prior.

    Around its narrow peak, the density of a posterior with a large order or rate is
    known to a few digits only. Such a posterior, used as a prior, holds a
    `CentredPosterior` in `_centred`, and the density of the first prior is
    integrated in place of its own. Any other prior is returned as it is.
    """
    centred = getattr(prior, "_centred", None)
    if centred is None:
        return prior, order, t
    return centred.prior, centred.order + order, centred.t + t


def peak_of_integrand(prior, order, t):
    """Return the ``theta`` near which ``theta^(order + 1) e^(t theta) p(theta)`` peaks.

    Parameters
    ----------
    prior : MGFPrior
        Prior supplying a density.
    order, t : numpy.ndarray, shape (n,)
        Derivative orders and evaluation points.

    Returns
    -------
    numpy.ndarray, shape (n,)
    """
    prior, order, t = over_first_prior(prior, order, t)
    request = order, t, np.full(order.shape, np.inf)
    pieces, nodes, values = _split_into_pieces(*_scan_support(prior), *request)
    if np.unique(pieces.element).size < order.size:
        raise _no_mass_error(prior.name)
    peak, height, _ = _locate_peak(pieces, nodes, values)
    # The highest piece of each element comes last and is the one that is kept.
    ascending = np.argsort(height)
    out = np.empty(order.shape)
    out[pieces.element[ascending]] = peak[ascending]
    return out


def expectationDeriv(
    order,
    prior,
    t,
    u=None,
    complete=True,
    log=True,
    tol=DEFAULT_TOL,
    _theta0=None,
):
    """Evaluate ``D^order M(t)`` as ``E[Theta^order e^{t Theta}]``.

    Parameters
    ----------
    order : float or array-like
        Derivative order. Any non-negative real; integer and fractional orders
        take the same path, since the expectation does not care. An array is
        broadcast against ``t`` and ``u``.
    prior : MGFPrior
        Prior supplying a density. Check with :func:`expectation_is_available`.
        Its ``support`` and ``breakpoints`` are used where it declares them.
    t : float or array-like
        Evaluation point(s).
    u : float or array-like, optional
        Upper truncation point for the incomplete MGF. ``inf`` gives the
        complete one, and a point at or below the support gives zero.
    complete : bool, optional
        If False, integrate only up to ``u``.
    log : bool, optional
        Return ``(log_abs, sign)`` if True, else the plain value.
    tol : float, optional
        Relative tolerance on the integral, applied to each requested point on
        its own. Defaults to :data:`DEFAULT_TOL`. Where rounding in the density
        is larger than ``tol`` the result carries that rounding, up to a relative
        1e-2, above which it is refused.
    _theta0 : float or array-like, optional
        Return ``D^order M(t) / (theta0^order e^{t theta0})`` instead, which is
        ``E[(Theta / theta0)^order e^{t (Theta - theta0)}]``. Near the peak of the
        integrand its logarithm is small, where that of ``D^order M(t)`` can be too
        large for the difference of two of them to keep its digits.

    Returns
    -------
    tuple or numpy.ndarray or float
        ``(log_abs, sign)`` when ``log`` is True, else the ordinary value.
        A scalar in gives a scalar out.

    Raises
    ------
    ValueError
        If ``order`` is negative, if ``order``, ``t`` or ``u`` is not a usable
        number, if ``tol`` is not positive, if the prior has no density or no
        mass is found, if ``u`` is given with ``complete=True`` or missing with
        ``complete=False``, or if the integral diverges.
    RuntimeError
        If the quadrature does not converge, or the density is undefined where
        the integrand carries mass.

    Notes
    -----
    The integral is taken in ``log(theta)`` around the integrand's own peak, on
    each piece of the prior's support. The result is accumulated relative to
    that peak, which is what keeps large orders usable: at order 100 the
    integrand spans hundreds of orders of magnitude. The sign is always ``+1``
    because the integrand is positive. For an improper prior the value contains
    the arbitrary constant of its density.

    A prior that declares no ``support`` is scanned from 1e-290 to 1e290, in
    steps of 0.25 in ``log(theta)`` where ``theta`` is within 1e-20 to 1e20, and
    more finely if nothing is seen. A density confined to an interval narrower
    than about 0.1% is refused. A density with several modes, gaps or bins can
    hide a part narrower than a step: declare its ``support``, and
    ``breakpoints`` at the ends of every gap and bin and at or on either side of a
    narrow mode. :func:`_check_against_mgf` reports most of the parts missed.
    """
    if not (tol > 0):
        raise ValueError(f"tol must be positive, got {tol!r}.")
    if not expectation_is_available(prior):
        raise ValueError(
            f"Prior '{getattr(prior, 'name', '?')}' provides no density, so "
            "D^a M(t) cannot be computed as an expectation. Use a "
            "differentiation backend instead."
        )
    if complete and u is not None:
        raise ValueError("u must be None when complete=True")
    if not complete and u is None:
        raise ValueError("u must be provided when complete=False.")

    # The order is a broadcast dimension alongside `t` and `u`. An array of
    # orders at one evaluation point is what `post_raw_moment` and
    # `post_central_moment` ask for.
    requested = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (order, t, np.inf if complete else u))
    )
    shape = requested[0].shape
    orders, t_values, u_values = (np.ravel(v) for v in requested)
    if np.any(orders < 0):
        raise ValueError("Derivative order must be non-negative.")
    check_integral_exists(orders, t_values, u_values, prior)

    theta0 = None
    if _theta0 is not None:
        theta0 = np.ravel(np.broadcast_to(_theta0, shape))

    # The density of such a posterior is not integrated; see `over_first_prior`.
    centred = getattr(prior, "_centred", None)
    if complete and centred is None:
        _check_against_mgf(prior, t_values, tol)

    results = np.full(orders.shape, -np.inf)
    # Nothing lies below the support, so those points need no quadrature.
    pending = np.flatnonzero(u_values > _support_edges(prior)[0])
    if centred is not None:
        results[pending] = centred.log_expectation(
            orders[pending], t_values[pending], u_values[pending]
        )
    elif pending.size:
        name = getattr(prior, "name", "?")
        if np.any(u_values[pending] < _THETA_MIN):
            raise ValueError(
                f"u = {np.min(u_values[pending]):g} is below {_THETA_MIN:g}, "
                "where the density cannot be evaluated reliably."
            )
        log_density, edges, scan = _scan_support(prior)
        chunk = max(1, _MAX_SCANNED // scan[0].size)
        for start in range(0, pending.size, chunk):
            part = pending[start : start + chunk]
            results[part] = _log_expectation(
                log_density,
                edges,
                scan,
                orders[part],
                t_values[part],
                u_values[part],
                tol,
                name,
                None if theta0 is None else theta0[part],
            )

    results = results.reshape(shape)
    scalar = shape == ()
    if log:
        return (float(results), 1) if scalar else (results, np.ones(shape, dtype=int))
    with np.errstate(over="ignore", under="ignore"):
        values = np.exp(results)
    return float(values) if scalar else values
