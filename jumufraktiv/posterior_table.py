"""Integrals of a posterior density, where derivatives of the MGF lose digits.

:class:`~jumufraktiv.MGFDerivative` takes the posterior CDF and moments from
derivatives of the prior's MGF. Two quantities lose their digits on the way: a
central moment (as a difference of raw moments) once the posterior is narrow,
and the upper tail probability (as ``1 - CDF``) once the CDF rounds to 1.
:class:`PosteriorTable` integrates the density for both. It also gives
:meth:`~jumufraktiv.MGFDerivative.post_quantile` its starting points and
brackets, which would otherwise take many evaluations of the CDF.

A raw moment, the posterior MGF and the predictive density are ratios of two
derivatives, whose logarithms can be too large for their difference to be accurate.
:class:`CentredPosterior` computes the ratio from integrals about the peak of the
posterior.
"""

import copy

import numpy as np

from jumufraktiv.numeric_expectation import (
    _EPS,
    _NEGLIGIBLE_PANEL,
    DEFAULT_TOL,
    RULE_NODES,
    RULE_WEIGHTS,
    _log_ratio,
    expectationDeriv,
    over_first_prior,
    peak_of_integrand,
    resolve_panels,
)
from jumufraktiv.root_finding import bisectioned_newton_np

#: The table ends where the log density of log(theta) has fallen by this much,
#: which is where its exponential, relative to the peak, leaves float64.
_DROP = 700.0

#: Largest `digits_lost` at which a method named by the caller is used.
MAX_LOSS = 1e-5


def digits_lost(order, t, log_abs):
    """Estimate the relative error of a ratio of two derivatives at this size.

    The ratio is the exponential of a difference of two logarithms. Each is a sum of
    terms such as ``log Gamma(a)`` and ``a log|t|``, so its rounding is that of the
    largest term, which can be larger than the sum.

    Parameters
    ----------
    order, t, log_abs : float or numpy.ndarray
        Order, evaluation point, and ``log D^a M(t)`` there.

    Returns
    -------
    float or numpy.ndarray
    """
    log_t = np.log(np.where(np.equal(t, 0.0), 1.0, np.abs(t)))
    largest = 1.0 + np.log(np.maximum(order, 1.0)) + np.abs(log_t)
    return _EPS * (np.abs(log_abs) + order * largest)


class CentredPosterior:
    """Posterior expectations as integrals about a peak of the posterior.

    With ``theta0`` at the peak of the integrand of ``D^a M(t)``,

    .. math::

        \\log D^a M(t) = a\\log\\theta_0 + t\\theta_0
            + \\log E\\big[(\\Theta/\\theta_0)^a e^{t(\\Theta - \\theta_0)}\\big].

    The first two terms hold almost all of a large logarithm. In the ratio of two
    derivatives they leave ``q log(theta0) + r theta0``, where ``q`` and ``r`` are
    the differences of the orders and of the points, so nothing large is subtracted.

    Parameters
    ----------
    prior : MGFPrior
        Prior supplying a density.
    order, t : float
        The order ``a`` and the evaluation point ``t = -b``.
    tol : float, optional
        Relative tolerance of each integral.
    """

    def __init__(self, prior, order, t, tol=DEFAULT_TOL):
        self.prior, self.order, self.t, self._tol = prior, order, t, tol
        self.theta0 = float(
            peak_of_integrand(prior, np.array([order]), np.array([t]))[0]
        )
        self._log_mass = self._integral(0.0, 0.0)

    def _integral(self, q, r, u=None):
        """Log of the centred integral at the order ``a + q`` and point ``t + r``."""
        return expectationDeriv(
            np.add(self.order, q),
            self.prior,
            np.add(self.t, r),
            u=u,
            complete=u is None,
            tol=self._tol,
            _theta0=self.theta0,
        )[0]

    def log_expectation(self, q=0.0, r=0.0, u=None):
        """Log of the posterior expectation of ``theta^q e^(r theta)``, below `u`.

        Parameters
        ----------
        q, r, u : float or numpy.ndarray
            They broadcast against each other. Without `u` the whole posterior counts.

        Returns
        -------
        float or numpy.ndarray
        """
        factor = np.multiply(q, np.log(self.theta0)) + np.multiply(r, self.theta0)
        return factor + (self._integral(q, r, u) - self._log_mass)

    def weighted(self, prior):
        """The same normalising constant beside another prior.

        `prior` is the first prior with its density multiplied by a function of
        ``theta``, which becomes a factor of :meth:`log_expectation`.
        """
        out = copy.copy(self)
        out.prior = prior
        return out

    def log_tilt(self, theta):
        """Log of the posterior density over the prior density at each `theta`."""
        return (
            self.order * _log_ratio(theta, self.theta0)
            + self.t * (theta - self.theta0)
            - self._log_mass
        )


class PosteriorTable:
    """Integral of ``p(theta) theta^a exp(t theta)`` over each of many cells.

    The variable is ``s = log(theta / theta0)``, with ``theta0`` at a peak. On
    this scale posteriors on any scale look alike. The cells are the panels of
    the default route, refined until each one's integral is accurate.

    Parameters
    ----------
    prior : MGFPrior
        Prior supplying a density.
    order, t : float
        The order ``a`` and the evaluation point ``t = -b``.

    Attributes
    ----------
    edges : numpy.ndarray, shape (n_cells + 1,)
        Cell boundaries in ``log(theta / theta0)``.
    log_cdf, log_sf : numpy.ndarray, shape (n_cells + 1,)
        Log of the posterior probability below and above each boundary.
    """

    def __init__(self, prior, order, t):
        prior, order, t = over_first_prior(prior, order, t)
        panels, tail, rounding = resolve_panels(prior, order, t, _DROP)
        self._integrand = panels.integrand
        # The estimate carries a safety factor of 4, which `moments_about_mean`
        # has in its own limit.
        self._rounding = rounding / 4.0
        self._theta0 = self._integrand.peak[np.argmax(self._integrand.shift)]
        self._offset = np.log(self._integrand.peak / self._theta0)

        start = panels.left + self._offset[panels.rows]
        ascending = np.lexsort((panels.left, panels.rows))
        self._left, self._width, self._rows, cells = (
            values[ascending]
            for values in (panels.left, panels.width, panels.rows, panels.integrals())
        )
        # A cell can end before the next one starts, at a gap in the support.
        self._ends = start[ascending] + self._width
        self.edges = np.append(start[ascending], np.max(self._ends))
        # Only the outermost ends of the support can have a tail.
        below, above = tail.max(axis=1)
        self._total = below + cells.sum() + above
        self._below, self._above = below / self._total, above / self._total
        cells /= self._total
        with np.errstate(divide="ignore"):
            self.log_cdf = np.log(np.cumsum(np.append(self._below, cells)))
            above = np.append(self._above, cells[::-1])
            self.log_sf = np.log(np.cumsum(above)[::-1])

    def _cell(self, theta):
        """Each `theta` as ``log(theta / theta0)``, and the cell nearest to it."""
        with np.errstate(divide="ignore"):
            s = np.log(theta / self._theta0)
        cell = np.searchsorted(self.edges, s) - 1
        return s, np.clip(cell, 0, self._left.size - 1)

    def _nodes(self, left, width, rows):
        """Quadrature nodes of panels in ``z``, and the probability at each."""
        z = left + width * RULE_NODES[:, None]
        mass = np.exp(self._integrand.exponent(z, rows))
        mass *= RULE_WEIGHTS[:, None] * width / self._total
        return z, mass

    def _log_tail(self, s, cell, upper):
        """Log probability above or below `s`, one point of each given cell."""
        rows = self._rows[cell]
        s = np.clip(s, self.edges[0], self._ends[cell])
        # The width is measured from `edges`, so that it is exactly 0 at the end of
        # the cell. The offset would add rounding, and with it some probability.
        if upper:
            start = s - self._offset[rows]
            end = np.minimum(self._ends[cell], self.edges[cell + 1])
            width = end - s
            beyond = self.log_sf[cell + 1]
        else:
            start = self._left[cell]
            width = s - self.edges[cell]
            beyond = self.log_cdf[cell]
        # `s` can lie outside the cell nearest to it.
        rest = self._integrand.panels(start, np.maximum(width, 0.0), rows)
        with np.errstate(divide="ignore"):
            part = np.log(rest / self._total)
        return np.logaddexp(part, beyond)

    def locate(self, log_tail, upper):
        """Quantiles, each with a bracket of a few cells around it.

        Parameters
        ----------
        log_tail : numpy.ndarray, shape (n,)
            Log of the probability in the tail.
        upper : bool
            Whether the tail is the upper one.

        Returns
        -------
        tuple of numpy.ndarray, each of shape (n,)
            ``(theta, lower, upper)``.
        """
        if upper:
            cell = np.searchsorted(-self.log_sf, -log_tail) - 1
        else:
            cell = np.searchsorted(self.log_cdf, log_tail) - 1
        cell = np.clip(cell, 0, self._left.size - 1)
        rows, sign = self._rows[cell], -1.0 if upper else 1.0

        def excess(s):
            return sign * (self._log_tail(s, cell, upper) - log_tail)

        def slope(s):
            density = self._integrand.exponent((s - self._offset[rows])[None], rows)[0]
            return np.exp(density - self._log_tail(s, cell, upper)) / self._total

        low, high = self.edges[cell], self.edges[cell + 1]
        s = bisectioned_newton_np(
            excess, slope, 0.5 * (low + high), low, high, maxiter=1100, tol=1e-9
        )
        last = self.edges.size - 1
        ends = self.edges[np.clip([cell - 1, cell + 2], 0, last)]
        return tuple(self._theta0 * np.exp(x) for x in (s, *ends))

    def log_upper_tail(self, theta):
        """Log of the posterior probability above ``theta``, without the CDF.

        Parameters
        ----------
        theta : numpy.ndarray, shape (n,)
            Positive values.

        Returns
        -------
        numpy.ndarray, shape (n,)
            Log upper-tail probabilities at ``theta``.

        Raises
        ------
        RuntimeError
            If the tail continues beyond the table.
        """
        s, cell = self._cell(theta)
        if np.isfinite(self.log_sf[-1]) and np.any(s > self.edges[-1]):
            raise RuntimeError(
                "The upper tail of the posterior extends beyond the largest "
                "float64, so its probability cannot be integrated."
            )
        return self._log_tail(s, cell, upper=True)

    def cdf(self, theta):
        """Posterior probability below each ``theta``.

        Parameters
        ----------
        theta : float or array-like
            Evaluation points of any shape.

        Returns
        -------
        numpy.ndarray
            Cumulative probabilities matching the shape of ``theta``.

        Raises
        ------
        ValueError
            If more than ``1e-13`` of the posterior mass lies outside the
            representable ``float64`` range.
        """
        if max(self._below, self._above) > 1e-13:
            raise ValueError(
                "part of the posterior lies outside the range of a float64"
            )
        s, cell = self._cell(np.ravel(theta))
        return np.exp(self._log_tail(s, cell, upper=False)).reshape(np.shape(theta))

    def ratio_cdf(self, other, ratio):
        """Evaluate ``P(X / Y <= ratio)`` for independent posteriors.

        Here ``X`` follows this table's posterior and ``Y`` follows ``other``.

        Parameters
        ----------
        other : PosteriorTable
            Denominator posterior distribution.
        ratio : float
            Threshold ratio ``r``.

        Returns
        -------
        float
            Cumulative probability ``P(X / Y <= ratio)`` in ``[0, 1]`` (or
            ``nan`` if ``ratio`` is ``nan``).
        """
        if not ratio > 0.0:
            return np.nan if np.isnan(ratio) else 0.0
        if ratio == np.inf:
            return 1.0
        # The CDF of X is smooth between the values of Y at the ends of its cells.
        splits = (
            np.append(self.edges, self._ends)
            + np.log(self._theta0)
            - np.log(other._theta0)
        )
        splits -= np.log(ratio)
        splits = splits[(splits > other.edges[0]) & (splits < other.edges[-1])]
        edges = np.unique(np.concatenate([other.edges, other._ends, splits]))
        left, width = edges[:-1], np.diff(edges)
        cell = np.searchsorted(other.edges, left, side="right") - 1
        covered = left < other._ends[cell]
        left, width, rows = left[covered], width[covered], other._rows[cell[covered]]
        offset = other._offset[rows]
        z, mass = other._nodes(left - offset, width, rows)
        with np.errstate(over="ignore"):
            below = self.cdf(ratio * other._theta0 * np.exp(z + offset))
        # The ratio is 0 where Y lies beyond the largest float64.
        return min(float(np.sum(mass * below)) + other._above, 1.0)

    @property
    def log_edges(self):
        """Cell boundaries in ``log(theta)``, shape (n_cells + 1,)."""
        return self.edges + np.log(self._theta0)

    def log_theta_moments(self):
        """Log of the integral, and the mean and the variance of ``log(theta)``.

        Mass beyond the table is left out of the mean and the variance.
        """
        log_integral = self._integrand.offset[0] + np.log(self._total)
        z, mass = self._nodes(self._left, self._width, self._rows)
        s = z + self._offset[self._rows]
        mean = np.sum(mass * s)
        variance = np.sum(mass * (s - mean) ** 2)
        return log_integral, mean + np.log(self._theta0), variance

    def moments_about_mean(self, max_order):
        """Central moments of the posterior.

        Parameters
        ----------
        max_order : int
            Highest order.

        Returns
        -------
        list of float or None
            Moments of order 0 to ``max_order``. ``None`` if part of one of
            them comes from a power-law tail beyond the table, or from cells that
            hold too little probability to have been resolved.

        Raises
        ------
        ValueError
            If rounding leaves fewer than about three digits of a moment.
        """
        z, mass = self._nodes(self._left, self._width, self._rows)
        held = mass.sum(axis=0)
        lost = np.sum(held * self._rounding[self._rows])
        # `resolve_panels` leaves these as they are, up to one halving.
        unresolved = held <= 2.0 * _NEGLIGIBLE_PANEL * np.max(held)

        # In units of theta0 and measured from it, so that a narrow posterior
        # keeps its digits. Mass below the first cell is at theta = 0.
        offset = np.append(np.expm1(z + self._offset[self._rows]), -1.0)
        mass = np.append(mass, self._below)
        mass /= mass.sum()
        with np.errstate(divide="ignore"):
            log_mass = np.log(mass)
            deviation = offset - np.sum(mass * offset)
            log_deviation = np.log(np.abs(deviation))
        moments = [1.0, 0.0]
        for k in range(2, max_order + 1):
            # A power of the deviation can overflow where there is no mass.
            size = np.exp(log_mass + k * log_deviation)
            moment, spread = np.sum(np.sign(deviation) ** k * size), np.sum(size)
            # One row of nodes for each cell, without the point at theta = 0.
            share = size[:-1].reshape(-1, self._left.size).sum(axis=0) / spread
            if self.edges[-1] > 100.0 and not share[-1] <= 1e-14:
                return None
            if np.sum(share[unresolved]) > 1e-14:
                return None
            # A symmetric posterior has a third moment of 0, so the loss is
            # judged against the terms as well.
            if lost * spread > max(1e-3 * abs(moment), 1e-9 * spread):
                raise ValueError(
                    f"The posterior is too narrow for its central moment of order "
                    f"{k}: the terms of the integral cancel by a factor of "
                    f"{spread / abs(moment):.3g}, and the density is known to a "
                    f"relative {lost:.1g} only."
                )
            moments.append(float(np.float64(self._theta0) ** k * moment))
        return moments
