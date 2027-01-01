r"""Corrected Laplace approximation of the integral over a cluster of parameters.

:class:`~jumufraktiv.MGFLinearModel` uses this module for a cluster that it cannot
evaluate exactly, when the caller asks for ``approximation="laplace"``. The target is

.. math::

   Z = \int \prod_i \theta_i^{q_i} e^{t_i \theta_i} p_i(\theta_i)
       \prod_j \Big(d_j + \sum_i R_{ji} \theta_i\Big)^{a_j} d\theta ,

where the orders :math:`q_i` and :math:`a_j` may be any real numbers for which the
integral exists. With :math:`z_i = \log\theta_i` the logarithm of the integrand is

.. math::

   \ell(z) = \sum_j a_j \log\Big(d_j + \sum_i R_{ji} e^{z_i}\Big)
             + \sum_i \big[q_i z_i + t_i e^{z_i} + \log p_i(e^{z_i}) + z_i\big],

in which the last term is the Jacobian. With its maximum :math:`\hat z` and the matrix
:math:`H` of second derivatives of :math:`-\ell` there, the approximation is

.. math::

   \log Z \approx \ell(\hat z) + \sum_i \log I_i
       - \tfrac12 \log |C| - \tfrac12 \, m^\top B \, (1 + V B)^{-1} m ,
   \qquad C = 1 + V^{1/2} B V^{1/2} .

:doc:`/approximate_clusters` derives it, defines its terms and states its errors. The
Laplace approximation without the corrections is
:math:`\ell(\hat z) + \tfrac{k}{2} \log 2\pi - \tfrac12 \log |H|`.

**Limits on the mean and the variance.** The mean :math:`m_i` and the variance
:math:`v_i` are those of the density that :math:`I_i` integrates, within
:math:`v_i \le 1 / H_{ii}` and :math:`m_i^2 \le 1 / H_{ii} - v_i`. A normal density that
is cut off on one side of its maximum satisfies both. Skewness can exceed them, and the
second-order expansion does not describe how skewness and coupling combine. There are no
limits where :math:`H_{ii} \le 0`.

**Densities that stop or jump.** The search for :math:`\hat z` uses each prior density
with its jumps removed, by a constant factor on each side. It holds a parameter at an
end or at a kink where :math:`\ell` falls in both directions. The integral
:math:`I_i` uses the density with its ends and jumps.

**Separate modes.** The curve of a parameter is its prior times the observations that
involve no other parameter. Where the curves of two or more parameters have several
separate modes, the number of combinations grows exponentially, and the search and the
draws can both miss the one that holds the integral. The approximation is refused if
other modes could hold a part of the integral for two or more parameters, by an upper
bound on that part.

**The check.** Importance sampling with fixed draws estimates the same integral. The
approximation is refused where the two differ by more than ``MAX_ERROR``, and where the
sampling cannot estimate the integral. The approximation is returned because it has no
random error and varies smoothly with the data and the hyperparameters. The estimate
is the approximation minus ``estimated_error`` of :class:`LaplaceFit`.
"""

import copy
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import signal, stats
from scipy.special import ndtri_exp

from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.numeric_expectation import (
    _THETA_MAX,
    _THETA_MIN,
    _evaluate,
    _support_edges,
    log_prior_density,
)
from jumufraktiv.posterior_table import PosteriorTable

#: Largest accepted difference between the approximation and the estimate of the log
#: integral by importance sampling.
MAX_ERROR = 0.5
#: Draws in one round of that sampling, from a distribution around the maximum and from
#: the densities without the shared observations.
_DRAWS, _OWN_DRAWS = 10_000, 2000
#: The most rounds, and the effective sample size of a round that counts. The standard
#: error of its estimate is then about 0.03. Two rounds that count have to agree within
#: `_AGREE`, because one whose draws miss a part of the integral can look good.
_ROUNDS = 20
_ENOUGH = 1000
_AGREE = 0.1
_INSTEAD = (
    "Another method, such as nested sampling, can give the evidence of this cluster"
)
_UNCHECKED = (
    "the approximation could not be checked. The importance sampling that estimates "
    f"its error found too few draws where the integrand has its mass. {_INSTEAD}"
)

#: Iterations of one search for a mode.
_MAX_ITERATIONS = 200
#: A search ends when a Newton step can raise the log integrand by less than this.
_CONVERGED = 1e-12
#: Below this, or below the second number times the sum of the powers, the rise can be
#: lost in the rounding of the log integrand. Newton steps are then taken without a
#: check, and the search also ends when they stop getting smaller. Larger values end the
#: search early on a narrow curved ridge, such as that of two parameters which share one
#: large count.
_NEAR, _NEAR_PER_COUNT = 1e-6, 1e-13
#: Two searches found the same mode when they end this close in ``log(theta)``.
_SAME_MODE = 1e-3
#: Largest accepted integral around the other maxima, as a share of that around the
#: highest one. The approximation leaves it out. Without this limit the result would
#: also jump where the highest maximum changes.
_NEGLIGIBLE = 0.05
#: Two maxima of the curve of one parameter are separate modes if the logarithm falls by
#: at least this much between them and the lower one. Wrong results were found with
#: dips down to 0.45.
_DIP = 0.1
#: Each piece of the support is scanned for starting values in steps of at most this
#: in ``log(theta)``.
_SCAN_STEP = 0.05

#: A prior supplies its log density alone. It is differentiated through the quartic
#: that interpolates it at five points this far apart in ``log(theta)``. The error is
#: below 1e-10 of the curvature for a density that varies on a scale of 1, and the
#: rounding of the density is multiplied by about 1e6.
_SPACING = 1e-3
_QUARTIC = np.linalg.inv(np.vander(np.arange(-2.0, 3.0), increasing=True))


@dataclass(frozen=True)
class LaplaceFit:
    r"""The maximum behind a corrected Laplace approximation, and its error.

    The approximation is made at the maximum of the integrand of a cluster, in the
    coordinates :math:`z = \log\Theta`. See
    :attr:`Cluster.laplace <jumufraktiv.MGFLinearModel_class.Cluster>`.

    Parameters
    ----------
    mode : tuple of float
        The maximum, as values of the latent parameters in the order of
        ``columns`` of the cluster. It is the maximum of the density of
        :math:`\log\Theta`, which differs from that of :math:`\Theta`. Where the
        density of a prior jumps, it is the maximum with the jumps removed.
    at_edge : tuple of bool
        For each of them, whether its maximum lies on an end of the support of the
        prior or on a point where the density of the prior jumps or has a kink.
    log_det_hessian : float
        Logarithm of the determinant of the matrix :math:`H` of second derivatives
        of minus the log integrand at the maximum, over the parameters that are not
        ``at_edge``. It is 0 where there are none.
    log_correction : float
        The approximation minus the Laplace approximation without corrections,
        :math:`\ell(\hat z) + \tfrac{k}{2} \log 2\pi - \tfrac12 \log |H|`. The latter is
        defined where no parameter is ``at_edge``. Elsewhere :math:`k` counts the
        parameters that are not.
    estimated_error : float
        The approximation minus an estimate of the same log integral by importance
        sampling, whose standard error is about 0.03 or less. Its size is at most
        ``MAX_ERROR`` of ``jumufraktiv.laplace_approximation``, which is 0.5.
    """

    mode: tuple[float, ...]
    at_edge: tuple[bool, ...]
    log_det_hessian: float
    log_correction: float
    estimated_error: float


class _LogPrior:
    """The log density of ``z = log(theta)`` under one prior, without its jumps.

    The support is split at the prior's breakpoints. On each piece after the first
    the log density is moved by a constant, so that the pieces meet.
    """

    def __init__(self, prior: MGFPrior) -> None:
        self.prior = prior
        self.density = log_prior_density(prior)
        theta = np.clip(_support_edges(prior), _THETA_MIN, _THETA_MAX)
        # The density at an edge belongs to one of its sides, or to neither.
        self._first = np.nextafter(theta[:-1], np.inf)
        self._last = np.nextafter(theta[1:], 0.0)
        self.first, self.last = self._first[0], self._last[-1]
        self._edges = np.log(theta)
        self.low, self.high = self._edges[[0, -1]]

        inner = self._edges[1:-1]
        self._shift = np.zeros(theta.size - 1)
        below, above = (self.derivatives(inner, side) for side in ("left", "right"))
        self._shift[1:] = -np.cumsum(above[0] - below[0])
        if not np.all(np.isfinite(self._shift)):
            raise ValueError(
                f"the density of prior '{prior.name}' is zero or not finite next to "
                f"one of its breakpoints"
            )
        # A breakpoint between two modes is neither a jump nor a kink.
        smooth = (np.abs(above[0] - below[0]) < 1e-8) & (
            np.abs(above[1] - below[1]) < 1e-5
        )
        self.cuts = np.concatenate([[self.low], inner[~smooth], [self.high]])

    def _piece(self, z: np.ndarray, side: str) -> np.ndarray:
        return np.searchsorted(self._edges[1:-1], z, side)

    def _at(self, z: np.ndarray, piece: np.ndarray) -> np.ndarray:
        theta = np.clip(np.exp(z), self._first[piece], self._last[piece])
        return _evaluate(self.density, theta) + z + self._shift[piece]

    def __call__(self, z: np.ndarray) -> np.ndarray:
        """The value at `z`, of any shape."""
        return self._at(z, self._piece(z, "right"))

    def derivatives(self, z: np.ndarray, side: str) -> np.ndarray:
        """Value, slope and curvature, shape (3, n), on one `side` of an edge."""
        piece = self._piece(z, side)
        start, stop = self._edges[piece], self._edges[piece + 1]
        spacing = np.minimum(_SPACING, (stop - start) / 4.0)
        centre = np.clip(z, start + 2.0 * spacing, stop - 2.0 * spacing)
        nodes = centre + spacing * np.arange(-2.0, 3.0)[:, None]
        c = _QUARTIC @ self._at(nodes, np.broadcast_to(piece, nodes.shape))
        x = (z - centre) / spacing
        value = c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * c[4])))
        slope = c[1] + x * (2 * c[2] + x * (3 * c[3] + x * 4 * c[4]))
        curvature = 2 * c[2] + x * (6 * c[3] + x * 12 * c[4])
        return np.array([value, slope / spacing, curvature / spacing**2])

    def jump(self, z: np.ndarray) -> np.ndarray:
        """What this function adds to the log density of the prior at `z`."""
        return self._shift[self._piece(z, "right")]

    def scan(self) -> np.ndarray:
        """Points that cover the support."""
        pieces = []
        for start, stop in itertools.pairwise(self._edges):
            steps = math.ceil((stop - start) / _SCAN_STEP)
            pieces.append(np.linspace(start, stop, steps + 1))
        return np.unique(np.concatenate(pieces))


class _Integrand:
    """The logarithm of the integrand of one cluster, in ``z = log(theta)``."""

    def __init__(self, priors, orders, points, design, offset, powers, rates):
        distinct = {id(prior): _LogPrior(prior) for prior in priors}
        self.priors = [distinct[id(prior)] for prior in priors]
        owner = np.array([id(prior) for prior in priors])
        self._shared = [
            (prior, np.flatnonzero(owner == key)) for key, prior in distinct.items()
        ]
        self._orders, self._points = orders, points
        self._design, self._offset, self._powers = design, offset, powers
        self._near = max(_NEAR, _NEAR_PER_COUNT * float(powers.sum()))
        self.low = np.array([prior.low for prior in self.priors])
        self.high = np.array([prior.high for prior in self.priors])

        # The same without the observations that several parameters share, in which the
        # parameters are independent.
        self.own = copy.copy(self)
        alone = np.count_nonzero(design, axis=1) == 1
        own_points = points + rates[~alone] @ design[~alone]
        # Rounding leaves a tiny rate where there is none. An improper prior needs one.
        own_points[own_points > 1e-12 * points] = 0.0
        moments = np.array([prior.max_finite_moment for prior in priors])
        improper = (own_points == 0.0) & (moments <= orders)
        self.own._points = np.where(improper, points, own_points)
        self.own._design, self.own._offset = design[alone], offset[alone]
        self.own._powers = powers[alone]
        # The largest value of the factor that `own` leaves out.
        a, b, d = powers[~alone], rates[~alone], offset[~alone]
        mean = np.maximum(a / b, d)
        rest = np.where(b > 0.0, a * np.log(mean) - b * (mean - d), np.inf)
        self._most_shared = np.inf if improper.any() else float(rest.sum())

    def likelihood(self, z: np.ndarray) -> np.ndarray:
        """Everything but the priors, at `z` of shape (..., k)."""
        theta = np.exp(z)
        mean = self._offset + theta @ self._design.T
        return np.log(mean) @ self._powers + z @ self._orders + theta @ self._points

    def __call__(self, z: np.ndarray) -> np.ndarray:
        """The value at `z` of shape (..., k), without the jumps of the priors."""
        return self.likelihood(z) + sum(
            prior(z[..., columns]).sum(axis=-1) for prior, columns in self._shared
        )

    def likelihood_derivatives(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gradient, and the matrix of second derivatives of minus `likelihood`."""
        theta = np.exp(z)
        terms = self._design * theta
        share = terms / (self._offset + terms.sum(axis=1))[:, None]
        slope = self._powers @ share + theta * self._points
        return self._orders + slope, (share.T * self._powers) @ share - np.diag(slope)

    def prior_derivatives(self, z: np.ndarray, side: str) -> np.ndarray:
        """Slope and curvature of each prior, shape (2, k)."""
        out = np.empty((2, z.size))
        for prior, columns in self._shared:
            out[:, columns] = prior.derivatives(z[columns], side)[1:]
        return out

    # ------------------------------------------------------------------
    # Search for the mode
    # ------------------------------------------------------------------
    def peaks(
        self, i: int, z: np.ndarray, log_density: np.ndarray, depth: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The log integrand on the grid `z` with parameter `i` alone, and its maxima.

        `log_density` is the prior of `i` at `z`. Each observation that involves `i` is
        explained by `i` and the offset. The maxima are indices into `z`, the highest
        first. The others have a dip of at least `depth` on the way to a higher one.
        """
        rows, theta = self._design[:, i] > 0.0, np.exp(z)
        mean = self._offset[rows] + theta[:, None] * self._design[rows, i]
        curve = log_density + self._orders[i] * z + self._points[i] * theta
        curve += np.log(mean) @ self._powers[rows]
        curve[np.isnan(curve)] = -np.inf
        padded = np.pad(curve, 1, constant_values=-np.inf)
        tops = [curve.argmax()]
        for top in signal.find_peaks(padded, prominence=depth)[0] - 1:
            # Equal maxima on a flat curve pass that test with no dip between them.
            spans = [curve[min(top, a) : max(top, a) + 1] for a in tops]
            if all(curve[top] - span.min() >= depth for span in spans):
                tops.append(top)
        return curve, np.array(tops)

    def starts(self) -> tuple[list[np.ndarray], list[tuple[int, float]]]:
        """Two starting points, and the values to move single parameters to.

        The first point leaves the shared observations out, and the second lets each
        parameter explain every observation that involves it. The values are the local
        maxima of each parameter in both cases, as pairs of its index and a value.
        """
        best, moves = np.empty((2, len(self.priors))), []
        for prior, columns in self._shared:
            z = prior.scan()
            log_density = prior(z)
            for i in columns:
                # Rounding gives a flat curve many maxima, which do not count.
                found = [
                    z[f.peaks(i, z, log_density, self._near)[1]]
                    for f in (self.own, self)
                ]
                best[:, i] = [tops[0] for tops in found]
                moves += [(i, at) for at in np.unique(np.concatenate(found))]
        return [*best], moves

    def unsettled(self, mode: np.ndarray, value: float) -> list[int]:
        r"""The parameters whose other modes could matter, if there are several.

        Without the shared observations the integrand is the product of one curve for
        each parameter. The factor of the shared observations is at most
        ``exp(_most_shared)``. So the integral over the region in which parameter `i`
        is in another mode of its curve is at most that value times the integrals of
        the curves, the one of `i` over its other modes alone. The modes of `i` are
        settled if this is negligible beside the result, whose logarithm is `value`.
        """
        k, own, cuts = mode.size, self.own, {}
        for prior, columns in self._shared:
            z = prior.scan()
            log_density = prior(z)
            for i in columns:
                curve, tops = own.peaks(i, z, log_density, _DIP)
                cuts[i] = [
                    math.exp(z[a + curve[a:b].argmin()])
                    for a, b in itertools.pairwise(np.unique(tops))
                ]
        several = [i for i in range(k) if cuts[i]]
        if len(several) < 2:
            return []

        def log_integral(line):
            return PosteriorTable(line, 0.0, 0.0).log_theta_moments()[0]

        whole = [log_integral(own.along(i, mode)) for i in range(k)]
        bound = float(own(mode)) + sum(whole) + self._most_shared
        unsettled = []
        for i in several:
            low, high = self.priors[i].prior.support
            pieces = list(itertools.pairwise([low, *cuts[i], high]))
            del pieces[np.searchsorted(cuts[i], math.exp(mode[i]))]
            others = [log_integral(own.along(i, mode, support=ends)) for ends in pieces]
            log_share = np.logaddexp.reduce(others) - whole[i]
            if bound + log_share > value + math.log(_NEGLIGIBLE / k):
                unsettled.append(i)
        return unsettled

    def maxima(self, starts, found) -> list[tuple]:
        """The maxima in `found` and those reached from `starts`, the highest first.

        Each is its height and what `climb` returns.
        """
        found = list(found)
        for start in starts:
            maximum = self.climb(start)
            if all(np.abs(maximum[0] - z).max() > _SAME_MODE for _, z, *_ in found):
                # The height of the integrand itself, with its jumps.
                height = float(self(maximum[0])) - sum(
                    float(prior.jump(maximum[0][columns]).sum())
                    for prior, columns in self._shared
                )
                found.append((height, *maximum))
        return sorted(found, key=lambda one: -one[0])

    def mode(self) -> tuple[np.ndarray, ...]:
        """What `climb` returns for the highest maximum, if the others are negligible.

        Two maxima often differ in which parameter explains a shared observation, or in
        which mode of a prior holds a parameter. So the search starts again from the
        highest maximum found with one parameter moved, until no move leads higher.
        """
        starts, moves = self.starts()
        found, best = self.maxima(starts, []), None
        while found[0] is not best:
            best = found[0]
            starts = np.tile(best[1], (len(moves), 1))
            for start, (i, at) in zip(starts, moves, strict=True):
                start[i] = at
            found = self.maxima(starts, found)

        # The integral around each, by the Laplace approximation without corrections.
        sizes = np.array(
            [
                height
                + 0.5 * free.sum() * math.log(2.0 * math.pi)
                - 0.5 * np.linalg.slogdet(hessian[np.ix_(free, free)])[1]
                for height, _, free, hessian in found
            ]
        )
        others = np.exp(sizes[1:] - sizes[0])
        if others.sum() > _NEGLIGIBLE:
            first, other = best[1], found[1 + int(others.argmax())][1]
            i = int(np.abs(first - other).argmax())
            raise ValueError(
                f"the integrand has more than one maximum. Two of them differ most in "
                f"parameter {i} of the cluster, counted from 0, with the values "
                f"{math.exp(first[i]):.4g} and {math.exp(other[i]):.4g}. The "
                f"approximation describes one of them. {_INSTEAD}"
            )
        return best[1:]

    def climb(self, z: np.ndarray) -> tuple[np.ndarray, ...]:
        """The mode reached from `z` by Newton's method.

        Returns
        -------
        z : numpy.ndarray, shape (k,)
            The mode.
        free : numpy.ndarray of bool, shape (k,)
            False for a parameter at an end, a jump or a kink where the log
            integrand falls in both directions.
        hessian : numpy.ndarray, shape (k, k)
            Second derivatives of minus the log integrand.
        """
        value = self(z)
        gain = math.inf
        for _ in range(_MAX_ITERATIONS):
            slope, hessian = self.likelihood_derivatives(z)
            right = self.prior_derivatives(z, "right")
            left = self.prior_derivatives(z, "left")
            rising = (slope + right[0] > 0.0) & (z < self.high)
            falling = (slope + left[0] < 0.0) & (z > self.low)
            low, high = self._box(z, rising)
            free = rising | falling | ((low < z) & (z < high))
            side = np.where(falling & ~rising, left, right)
            slope, hessian = slope + side[0], hessian - np.diag(side[1])
            if not (np.isfinite(value) and np.all(np.isfinite(hessian))):
                raise ValueError(
                    "the log integrand or its second derivative is not finite at a "
                    "point of the search"
                )
            if not free.any():
                return z, free, hessian
            uphill = slope[free]

            size, axes = np.linalg.eigh(hessian[np.ix_(free, free)])
            # Uphill also where the log integrand is not concave.
            size = np.maximum(np.abs(size), 1e-12 * np.abs(size).max())
            newton = axes @ ((axes.T @ uphill) / size)
            last_gain, gain = gain, 0.5 * float(uphill @ newton)
            if gain < _CONVERGED or (last_gain < self._near and gain >= last_gain):
                return z, free, hessian

            # Cutting the Newton step at an edge can turn it downhill. A short step
            # along the slope never is.
            for step in (newton, uphill / size.max()):
                moved = self._ascend(z, value, free, step, low, high, gain < self._near)
                if moved is not None:
                    break
            else:
                raise ValueError("the search stopped before it reached a maximum")
            z, value = moved
        raise ValueError(f"the search did not converge in {_MAX_ITERATIONS} iterations")

    def _box(self, z, rising):
        """The interval that each parameter can move in without crossing an edge."""
        box = np.empty((2, z.size))
        for prior, columns in self._shared:
            at, up = z[columns], rising[columns]
            k = np.where(
                up,
                np.searchsorted(prior.cuts, at, "right"),
                np.searchsorted(prior.cuts, at, "left"),
            )
            k = np.clip(k, 1, prior.cuts.size - 1)
            box[:, columns] = prior.cuts[k - 1], prior.cuts[k]
        return box

    def _ascend(self, z, value, free, step, low, high, unchecked):
        """Halve `step` until the value rises, or return None."""
        for _ in range(40):
            trial = z.copy()
            trial[free] = np.clip(z[free] + step, low[free], high[free])
            new = self(trial)
            if unchecked or new > value:
                return trial, new
            step = 0.5 * step
        return None

    # ------------------------------------------------------------------
    # One parameter at a time, and all of them by sampling
    # ------------------------------------------------------------------
    def along(
        self,
        i: int,
        mode: np.ndarray,
        power: float = 1.0,
        support: tuple[float, float] | None = None,
    ) -> MGFPrior:
        """The integrand as a function of parameter `i` alone, as a density.

        The logarithm of ``theta[i]`` has the density ``exp(power * (l - l(mode)))``,
        not normalised, where `l` is the log integrand with the other parameters held
        at `mode`. This density keeps its jumps. `support` restricts it to a part of
        the support of the prior.
        """
        this = self.priors[i]
        low, high = support or this.prior.support
        others = -float(self.likelihood(mode) + this(mode[i]))

        def log_integrand(theta):
            z = np.tile(mode, (theta.size, 1))
            z[:, i] = log_theta = np.log(theta)
            values = others + self.likelihood(z) + this.density(theta) + log_theta
            return np.where(np.isnan(values), -np.inf, power * values - log_theta)

        return MGFPrior(
            name=this.prior.name,
            logpdf_func=log_integrand,
            support=(low, high),
            breakpoints=tuple(x for x in this.prior.breakpoints if low < x < high),
        )

    def normal_scores(
        self, i: int, mode: np.ndarray, power: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """A change of variable that makes the density `along` nearly normal.

        Returns
        -------
        scores, z : numpy.ndarray, shape (n,)
            Both increase. ``log(theta[i])`` is the linear interpolation of `z` at
            the score, and the largest and the smallest `z` end its range.
        """
        line, this = self.along(i, mode, power), self.priors[i]
        edges = PosteriorTable(line, 0.0, 0.0).log_edges
        parts = np.linspace(0.0, 1.0, 8, endpoint=False)
        z = np.append(edges[:-1, None] + np.diff(edges)[:, None] * parts, edges[-1])
        z = np.unique(z)
        density = line.logpdf_func(np.clip(np.exp(z), this.first, this.last)) + z
        mass = np.logaddexp(density[1:], density[:-1]) + np.log(np.diff(z))
        mass -= np.logaddexp.reduce(mass)
        # The ends would have infinite scores. Any finite ones keep the range of z.
        below = np.logaddexp.accumulate(mass)
        above = np.logaddexp.accumulate(mass[::-1])[::-1]
        below = np.minimum(np.append(below[0] - 2.0, below), 0.0)
        above = np.minimum(np.append(above, above[-1] - 2.0), 0.0)
        scores = np.where(below < above, ndtri_exp(below), -ndtri_exp(above))
        rising = np.append(True, np.diff(np.maximum.accumulate(scores)) > 1e-12)
        return scores[rising], z[rising]

    def sampled(self, mode: np.ndarray, precision: np.ndarray) -> float:
        """Estimate the logarithm of the integral by importance sampling.

        The draws are the same in every call. One part of them comes from the product
        of the densities of `own`, which has every mode of the priors. The others
        come from a multivariate t distribution for the scores of `normal_scores`. Its
        first covariance is that of the approximation, and each round of draws gives
        the mean and the covariance for the next one.

        Parameters
        ----------
        mode : numpy.ndarray, shape (k,)
            The maximum of the integrand.
        precision : numpy.ndarray, shape (k, k)
            The matrix :math:`C` of the module docstring.

        Raises
        ------
        ValueError
            If no two rounds of enough effective sample size agree.
        """
        k = mode.size
        covariance = np.linalg.inv(precision)
        spread = np.diag(covariance)
        # A parameter varies more when the others are not held at the mode.
        maps = [self.normal_scores(i, mode, 1.0 / spread[i]) for i in range(k)]
        own_maps = [self.own.normal_scores(i, mode, 1.0) for i in range(k)]
        centre, covariance = np.zeros(k), covariance / np.sqrt(np.outer(spread, spread))
        # Heavy tails are safe, and cost more draws the more parameters there are.
        degrees, generator = max(4, k), np.random.default_rng(0)
        own, estimate = stats.multivariate_normal(np.zeros(k)), math.inf
        for _ in range(_ROUNDS):
            local = stats.multivariate_t(centre, covariance, degrees)
            parts = (local, maps, _DRAWS), (own, own_maps, _OWN_DRAWS)
            z = np.concatenate(
                [
                    _from_scores(part.rvs(n, random_state=generator), by)
                    for part, by, n in parts
                ]
            )
            log_density = []
            for part, by, n in parts:
                x, log_ratio = _to_scores(z, by)
                share = n / (_DRAWS + _OWN_DRAWS)
                log_density.append(part.logpdf(x) + log_ratio + math.log(share))
            log_weight = self(z) - np.logaddexp(*log_density)
            for prior, columns in self._shared:
                log_weight -= prior.jump(z[:, columns]).sum(axis=1)
            log_weight[~np.isfinite(log_weight)] = -np.inf
            top = log_weight.max()
            weight = np.exp(log_weight - top)
            if weight.sum() ** 2 / (weight**2).sum() >= _ENOUGH:
                last, estimate = estimate, float(top + math.log(weight.mean()))
                if abs(estimate - last) < _AGREE:
                    return estimate
            # The weights are flattened until enough draws shape the next proposal.
            if np.count_nonzero(weight > 0.0) < 20 * k:
                break
            while weight.sum() ** 2 / (weight**2).sum() < 20 * k:
                weight = weight**0.7
            weight /= weight.sum()
            x, _ = _to_scores(z, maps)
            centre = weight @ x
            covariance = ((x - centre).T * weight) @ (x - centre)
        raise ValueError(_UNCHECKED)


def _from_scores(x: np.ndarray, maps: list) -> np.ndarray:
    """``log(theta)`` at the scores `x`, nan outside the range of a parameter."""
    z = np.empty_like(x)
    for i, (scores, ends) in enumerate(maps):
        z[:, i] = np.interp(x[:, i], scores, ends, left=np.nan, right=np.nan)
    return z


def _to_scores(z: np.ndarray, maps: list) -> tuple[np.ndarray, np.ndarray]:
    """The scores at `z`, and the logarithm of the product of ``d score / d z``."""
    x, log_slope = np.empty_like(z), np.zeros(len(z))
    for i, (scores, ends) in enumerate(maps):
        x[:, i] = np.interp(z[:, i], ends, scores)
        slope = np.diff(scores) / np.diff(ends)
        cell = np.searchsorted(ends, z[:, i]) - 1
        inside = (cell >= 0) & (cell < slope.size)
        log_slope += np.log(np.where(inside, slope[cell % slope.size], 0.0))
    return np.nan_to_num(x), log_slope


def _coupling(
    hessian: np.ndarray, displacement: np.ndarray, variance: np.ndarray
) -> tuple[float, np.ndarray]:
    """The last two terms of the formula, with the limits on `m` and `v`, and `C`."""
    curvature = np.diag(hessian)
    bound = np.where(curvature > 0.0, 1.0 / np.abs(curvature), np.inf)
    furthest = np.sqrt(np.maximum(bound - variance, 0.0))
    displacement = np.clip(displacement, -furthest, furthest)
    sd = np.sqrt(np.minimum(variance, bound))
    coupling = hessian - np.diag(curvature)
    precision = np.eye(sd.size) + sd[:, None] * coupling * sd
    sizes, axes = np.linalg.eigh(precision)
    if not sizes[0] > 0.0:
        raise ValueError("the coupling between the parameters is too strong")
    # B (1 + V B)^-1 = V^-1/2 (1 - C^-1) V^-1/2, where C has these sizes and axes.
    shift = axes.T @ (displacement / sd)
    terms = np.log(sizes).sum() + shift**2 @ (1.0 - 1.0 / sizes)
    return -0.5 * float(terms), precision


def laplace_approximation(
    priors: Sequence[MGFPrior],
    orders: np.ndarray,
    points: np.ndarray,
    design: np.ndarray,
    offset: np.ndarray,
    powers: np.ndarray,
    rates: np.ndarray,
) -> tuple[float, LaplaceFit]:
    r"""Approximate ``log E[prod_i T_i^q_i e^(t_i T_i) prod_j (d_j + R_j T)^a_j]``.

    Parameters
    ----------
    priors : sequence of MGFPrior, length k
        The priors of the latent parameters, which are independent.
    orders, points : numpy.ndarray, shape (k,)
        The powers :math:`q_i` and the rates :math:`t_i`. The caller makes sure
        that the expectation exists.
    design : numpy.ndarray, shape (m, k)
        The non-negative matrix :math:`R`.
    offset, powers : numpy.ndarray, shape (m,)
        The offsets :math:`d_j` and the positive powers :math:`a_j`.
    rates : numpy.ndarray, shape (m,)
        The part of `points` that comes from each row of `design`, as the rate
        :math:`b_j` in ``exp(-b_j R_j T)``. The search and the sampling need it.

    Returns
    -------
    log_integral : float
        The approximate logarithm of the expectation.
    fit : LaplaceFit
        The maximum it was computed at, in the order of `priors`.

    Raises
    ------
    ValueError
        If a search fails, if other maxima hold more than 1 / 20 of the integral around
        the highest one, if several parameters have separate modes that could matter,
        if the matrix of second derivatives is not finite or not
        positive definite, if the matrix :math:`C` of the module docstring is not
        positive definite, or if importance sampling disagrees with the result or
        cannot check it.
    RuntimeError
        If an integral over one parameter cannot be resolved in float64.

    Notes
    -----
    The starting points of the search and the draws depend on the arguments alone. A
    maximum that no starting point leads to goes unnoticed if the draws miss it too.
    """
    with np.errstate(all="ignore"):
        integrand = _Integrand(priors, orders, points, design, offset, powers, rates)
        mode, free, hessian = integrand.mode()

        block = hessian[np.ix_(free, free)]
        sizes = np.linalg.eigvalsh(block) if free.any() else np.ones(1)
        if not sizes[0] > 0.0:
            raise ValueError(
                "the matrix of second derivatives at the maximum is not positive "
                "definite"
            )
        log_det = float(np.log(sizes).sum())
        peak = float(integrand(mode))
        gaussian = peak + 0.5 * (free.sum() * math.log(2.0 * math.pi) - log_det)

        lines = [
            PosteriorTable(integrand.along(i, mode), 0.0, 0.0).log_theta_moments()
            for i in range(mode.size)
        ]
        log_integrals, mean, variance = np.transpose(lines)
        log_coupling, precision = _coupling(hessian, mean - mode, variance)
        value = peak + float(log_integrals.sum()) + log_coupling
        unsettled = integrand.unsettled(mode, value)
        if len(unsettled) > 1:
            names = ", ".join(map(str, unsettled))
            raise ValueError(
                f"the priors and the observations of one parameter alone leave "
                f"separate modes for the parameters {names} of the cluster, counted "
                f"from 0. The number of combinations of these modes grows "
                f"exponentially, and a search can miss the one that holds the "
                f"integral. Observations of these parameters alone would separate the "
                f"modes. {_INSTEAD}"
            )
        sampled = integrand.sampled(mode, precision)
    if not abs(value - sampled) <= MAX_ERROR:
        raise ValueError(
            f"the approximation is unreliable for it. Up to a constant, the logarithm "
            f"of the integral is {value:.2f} by the approximation and {sampled:.2f} by "
            f"importance sampling, and a difference of {MAX_ERROR} is accepted. "
            f"{_INSTEAD}"
        )
    return value, LaplaceFit(
        mode=tuple(np.exp(mode).tolist()),
        at_edge=tuple((~free).tolist()),
        log_det_hessian=log_det,
        log_correction=float(value - gaussian),
        estimated_error=float(value - sampled),
    )
