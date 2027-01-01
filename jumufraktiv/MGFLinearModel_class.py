r"""Linear-transformation MGF marginalisation for multiple latent parameters.

Defines :class:`MGFLinearModel`, which handles models whose observation-level
parameters are a linear transformation of independent positive latent
parameters:

.. math::

   \beta = d + R\,\Theta, \qquad \beta_j = d_j + \sum_i R_{ji}\,\Theta_i,

with known non-negative design matrix ``R`` and offset ``d``. Conditional on
``beta``, the observations are independent with likelihoods in the
MGF-marginalisable family, :math:`c_j\,\beta_j^{a_j}\exp(-b_j\,\beta_j)`.

The marginal likelihood is the mixed Liouville--Caputo derivative

.. math::

   p(y) &= c(y)\, D_t^a\!\left[e^{t^\top d}
           \prod_i M_i\big((R^\top t)_i\big)\right]_{t=-b} \\
        &= c(y)\, \mathbb{E}\!\left[\prod_j \beta_j^{a_j} e^{-b_j\,\beta_j}\right].

The exponential separates across latent parameters for any ``R``, and only the
power :math:`\prod_j \beta_j^{a_j}` can couple them. Observations are
therefore classified by how many terms ``beta_j`` contains:

- **Offset only** (:math:`\beta_j = d_j`): contributes a constant factor.
- **One term** (:math:`\beta_j = R_{ji}\,\Theta_i`): contributes to the
  univariate derivative of :math:`\Theta_i` for any real :math:`a_j \ge 0`.
- **Several terms, integer order**: :math:`\beta_j^{a_j}` is expanded as a
  polynomial with non-negative coefficients so no cancellation occurs, and each
  monomial factors into univariate derivatives.
- **Two terms with fractional order**: when no other observation couples
  :math:`\Theta_i` to another latent parameter, the expectation is evaluated by
  one-dimensional quadrature in :math:`\log\Theta_i`. Whole-number orders take
  the same route when quadrature is cheaper than expansion.

A fractional order on an observation involving two or more latent parameters
(or an offset coupled to another parameter) has no exact method here and raises
``NotImplementedError``. Each univariate derivative comes from
:func:`~jumufraktiv.derivativeDispatch.mgfDerivative`.

With ``approximation="laplace"``, a group of latent parameters that would be
refused, for that reason or because its expansion is too large, is approximated by
:mod:`jumufraktiv.laplace_approximation`.
"""

import itertools
import math
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from jumufraktiv.derivativeDispatch import (
    ROUTE_OPTIONS,
    canonical_method,
    mgfDerivative,
)
from jumufraktiv.laplace_approximation import LaplaceFit, laplace_approximation
from jumufraktiv.like_stats._common import _as_float_array
from jumufraktiv.MGFDerivative_class import (
    LIKELIHOOD_REGISTRY,
    MGFDerivative,
    _split_kwargs,
)
from jumufraktiv.MGFPrior_class import MGFPrior, refuse_improper
from jumufraktiv.numeric_expectation import (
    DEFAULT_TOL,
    _log_ratio,
    check_integral_exists,
    check_posterior_is_proper,
    expectation_is_available,
    expectationDeriv,
    log_prior_density,
    over_first_prior,
    peak_of_integrand,
)
from jumufraktiv.posterior_table import MAX_LOSS, PosteriorTable, digits_lost
from jumufraktiv.symbols import t as t_symbol

#: Largest size of a polynomial expansion in several latent parameters, in
#: floating-point updates and in coefficients held at once. Past either it is
#: refused.
MAX_WORK = 1_000_000_000
MAX_COEFFICIENTS = 10_000_000
#: The same for an expansion in one latent parameter, in updates. Past it one
#: quadrature is faster.
MAX_WORK_ALONE = 1_000_000

_ADVICE = "approximation='laplace' approximates the evidence of such latent parameters."


@dataclass(frozen=True)
class Cluster:
    r"""Latent parameters that are integrated together, and the result.

    Two latent parameters are in the same cluster when the parameter of an
    observation with a non-zero derivative order involves both, directly or
    through a chain of such observations. Read clusters from
    :attr:`MGFLinearModel.clusters <jumufraktiv.MGFLinearModel.clusters>`.

    Parameters
    ----------
    columns : tuple of int
        The latent parameters, as columns of ``design``. Every latent parameter
        is in one cluster, and one that no observation involves is a cluster
        without rows.
    rows : tuple of int
        The observations whose parameter involves any of ``columns``. An
        observation of order zero, such as a Poisson count of zero, couples
        nothing, so it is in the rows of every cluster it involves. An
        observation without a latent parameter is in no cluster.
    method : str
        How the integral over ``columns`` was computed.

        - ``"derivative"``: one derivative of the MGF of one latent parameter,
          from the backend that ``method`` of the model selects.
        - ``"expansion"``: a sum of products of such derivatives, one term for
          each coefficient of the polynomial :math:`\prod_j \beta_j^{a_j}` over
          the observations whose parameter has several terms.
        - ``"quadrature"``: one integral over the density of one latent
          parameter, because a fractional order meets an offset or because the
          expansion costs more.
        - ``"laplace"``: a corrected Laplace approximation of the integral. The
          other methods are exact up to rounding and quadrature, and this one is
          not.
    coefficients, updates : int or float
        Size of that expansion: the number of entries of the array that holds
        its coefficients, zeros included, and an upper bound on the number of
        floating-point updates that compute them. A model is refused where
        they exceed ``MAX_COEFFICIENTS`` or ``MAX_WORK`` of
        ``jumufraktiv.MGFLinearModel_class``, one quadrature cannot replace the
        expansion and no approximation is allowed. They are 1 and 0 for
        ``"derivative"``. For ``"quadrature"`` and ``"laplace"`` they describe
        the expansion that was not made, and are infinite where a fractional
        order leaves no finite one.
    log_contribution : float
        Logarithm of the marginal likelihood of ``rows``,

        .. math::

           \log \mathbb{E}\Big[\prod_{j \in \mathrm{rows}}
           c_j\, \beta_j^{a_j} e^{-b_j \beta_j}\Big].

        An observation in the rows of several clusters has order zero. Each of
        them then holds only the factor :math:`e^{-b_j R_{ji} \Theta_i}` of its
        own latent parameters, and :math:`c_j e^{-b_j d_j}` is part of
        :attr:`MGFLinearModel.log_constant
        <jumufraktiv.MGFLinearModel.log_constant>`.
    laplace : LaplaceFit or None
        For ``"laplace"``, the maximum that the approximation was made at and an
        estimate of its error, as a
        :class:`~jumufraktiv.laplace_approximation.LaplaceFit`. The Laplace
        approximation without the corrections is ``log_contribution -
        laplace.log_correction``. It is defined where no entry of
        ``laplace.at_edge`` is True.
    """

    columns: tuple[int, ...]
    rows: tuple[int, ...]
    method: str
    coefficients: float
    updates: float
    log_contribution: float
    laplace: LaplaceFit | None = None


class _Plan(NamedTuple):
    """How one cluster is computed.

    `rows` are its rows in `_several`, and `expansion` is the polynomial that
    `_expansion` returns for them, or None where the cluster is integrated or
    approximated.
    """

    columns: np.ndarray
    rows: np.ndarray
    method: str
    coefficients: float
    updates: float
    expansion: np.ndarray | None


class MGFLinearModel:
    """Evidence and posteriors when observation parameters are linear in latent ones.

    Observation ``j`` uses the chosen MGF-marginalisable likelihood with
    parameter ``beta[j] = offset[j] + design[j] @ Theta``. The latent
    parameters ``Theta[i]`` are independent and positive, each with its own
    prior, and are integrated out analytically or by one-dimensional quadrature
    where no closed form exists or an offset meets a fractional order.

    Generalised linear mixed models with an identity or inverse link take this
    form with the random-effect design matrix in ``design`` and fixed effects
    in ``offset``. Log-link models with multiplicative random effects place
    the fixed effects in the non-zero entries of ``design``.

    Parameters
    ----------
    prior : MGFPrior or sequence of MGFPrior
        Prior of the latent parameters. A single prior is shared across every
        column of ``design``; a sequence supplies one prior per column.
    data : array-like, shape (m,)
        The observations.
    design : array-like, shape (m, n)
        The non-negative design matrix ``R``.
    offset : float or array-like, default 0.0
        The non-negative offset ``d``, as a scalar or shape ``(m,)``.
    likelihood : str, default 'poisson'
        Name of the likelihood, matching :class:`~jumufraktiv.MGFDerivative`.
    method : str, default 'auto'
        Derivative backend. ``"auto"`` uses a prior's closed-form derivative
        when available and quadrature in ``log(Theta)`` otherwise. Any other
        value, such as ``"analytic"`` or ``"numeric"``, is forwarded to
        :func:`~jumufraktiv.derivativeDispatch.mgfDerivative`. Two cases always
        use quadrature: an offset with a fractional order, and an offset with
        large whole-number orders on one latent parameter.
    log : bool, default True
        Whether :meth:`evidence` returns ``log p(y)`` (default) or ``p(y)``.
    approximation : {'error', 'laplace', 'saddlepoint'}, default 'error'
        What to do with latent parameters that are coupled by observations of a
        fractional order, or whose expansion is too large.

        - ``"error"``: raise an error.
        - ``"laplace"``: use a corrected Laplace approximation for each such
          cluster of parameters and emit a ``UserWarning``. The other clusters
          stay exact. A cluster with an estimated error above 0.5 in its log
          contribution is refused. :doc:`/approximate_clusters` gives the
          formula and its measured errors. This option is unrelated to
          ``likelihood="laplace"``, the Laplace distribution.
        - ``"saddlepoint"``: not implemented.
    force_approximation : bool, default False
        Whether ``"laplace"`` also applies to coupled clusters that have an exact
        result, which measures the error of the approximation.
    **kwargs
        Known parameters of the likelihood (scalars or shape ``(m,)``) and
        derivative options accepted by
        :func:`~jumufraktiv.derivativeDispatch.mgfDerivative`. Under
        ``method="auto"`` only ``int_tol`` takes effect; other options emit a
        ``UserWarning``.

    Attributes
    ----------
    design : numpy.ndarray, shape (m, n)
        Read-only copy of the non-negative design matrix ``R``.
    offset : numpy.ndarray, shape (m,)
        Broadcast non-negative offset vector ``d``.
    priors : tuple of MGFPrior
        One prior object per latent parameter (length ``n``).
    likelihood : str
        Lower-case likelihood name.
    method : str
        Requested derivative backend.
    log : bool
        Whether :meth:`evidence` returns the log marginal likelihood.
    approximation : str
        What is done with a cluster that has no exact result.
    force_approximation : bool
        Whether every coupled cluster is approximated.

    Raises
    ------
    ValueError
        If shapes disagree, if ``design`` or ``offset`` contains a negative or
        non-finite entry, if some ``beta[j]`` is identically zero, if the
        posterior is improper, if coupled whole-number orders are too large to
        expand, or if a cluster cannot be approximated.
    NotImplementedError
        If a fractional order falls on an observation involving several latent
        parameters and no approximation is allowed, if ``approximation`` is
        ``"saddlepoint"``, or if a prior has free hyperparameters.

    Notes
    -----
    ``design`` and ``offset`` must be non-negative because every likelihood in
    the family requires a positive parameter and
    :math:`D^a e^{t\\beta} = \\beta^a e^{t\\beta}` holds only for
    :math:`\\beta > 0`.

    Joint posterior moments and the joint MGF are ratios. At large orders or rates they
    follow the rule in the notes of :class:`~jumufraktiv.MGFDerivative`.

    Examples
    --------
    >>> # Four counts in two groups. Each group's rate is a known multiple of
    >>> # its own latent multiplier, so the design is a block design.
    >>> design = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 0.5]])
    >>> model = MGFLinearModel(prior, data=[1, 3, 0, 2], design=design)
    >>> print(f"{model.evidence():.6f}")
    -7.584926

    >>> # The posterior of one latent parameter is an ordinary MGFDerivative.
    >>> # Here it is Gamma(2 + 4, 3 + 3).
    >>> print(f"{model.posterior(0).post_raw_moment(1, log=False):.6f}")
    1.000000

    >>> # The parts of the evidence. The third count ties the first two latent
    >>> # parameters together, so they form one cluster.
    >>> model = MGFLinearModel(
    ...     prior, data=[1, 0, 2, 4],
    ...     design=[[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]],
    ... )
    >>> for c in model.clusters:
    ...     print(c.columns, c.rows, c.method, f"{c.log_contribution:.6f}")
    (0, 1) (0, 1, 2) expansion -3.470419
    (2,) (3,) derivative -4.511104
    >>> parts = sum(c.log_contribution for c in model.clusters)
    >>> print(f"{model.log_constant + parts - model.evidence():.6f}")
    0.000000
    """

    def __init__(
        self,
        prior: MGFPrior | Sequence[MGFPrior],
        data: ArrayLike,
        design: ArrayLike,
        offset: ArrayLike = 0.0,
        likelihood: str = "poisson",
        method: str = "auto",
        log: bool = True,
        approximation: str = "error",
        force_approximation: bool = False,
        **kwargs: Any,
    ) -> None:
        self.likelihood = likelihood.lower()
        if self.likelihood not in LIKELIHOOD_REGISTRY:
            raise ValueError(f"Unknown likelihood: {likelihood}")
        functions: Any = LIKELIHOOD_REGISTRY[self.likelihood]
        ready_func, _, each_func = functions
        self._known, self._options = _split_kwargs(
            kwargs, ready_func, self.likelihood, caller="MGFLinearModel"
        )
        backends = {backend for _, backend in ROUTE_OPTIONS}
        method = canonical_method(method)
        if method != "auto" and method not in backends:
            raise ValueError(
                f"Invalid method '{method}'. Choose from {sorted(backends | {'auto'})}."
            )
        unread = set(self._options) - {"int_tol"}
        if method == "auto" and unread:
            warnings.warn(
                f"method='auto' does not read {_listed(sorted(unread))}, so it had "
                f"no effect. Name a backend to use it.",
                UserWarning,
                stacklevel=2,
            )
        if method == "auto":
            self._options = {k: v for k, v in self._options.items() if k not in unread}
        self.method = method
        self.log = log
        if approximation == "saddlepoint":
            raise NotImplementedError(
                "approximation='saddlepoint' is not implemented, because the quantity "
                "it would approximate and the conditions for it are not defined yet. "
                "Use approximation='laplace'."
            )
        if approximation not in {"error", "laplace"}:
            raise ValueError(
                f"Invalid approximation '{approximation}'. Choose from 'error' and "
                f"'laplace'."
            )
        if force_approximation and approximation == "error":
            raise ValueError("force_approximation=True needs approximation='laplace'")
        self.approximation = approximation
        self.force_approximation = force_approximation

        stats = each_func(data, **self._known)
        self._a = np.asarray(stats["a"], dtype=float)
        self._b = np.asarray(stats["b"], dtype=float)
        self._log_c = np.asarray(stats["log_c"], dtype=float)
        self._data = np.array(data).ravel()
        m = self._a.size

        self.design = _non_negative(design, "design")
        if self.design.ndim != 2 or self.design.shape[0] != m:
            raise ValueError(
                f"design must be a 2-D array with one row per observation: "
                f"expected shape ({m}, n), got {self.design.shape}"
            )
        if self.design.shape[1] == 0:
            raise ValueError(
                "design has no columns, so the model has no latent parameter. It "
                "needs one column per latent parameter."
            )
        offset_arr = _non_negative(offset, "offset")
        if offset_arr.shape not in {(), (1,), (m,)}:
            raise ValueError(
                f"offset must be a scalar or have one entry per observation: "
                f"expected shape ({m},), got {offset_arr.shape}"
            )
        self.offset = np.broadcast_to(offset_arr, (m,))
        # The results are worked out from these once.
        self.design.flags.writeable = False
        self.priors = tuple(_one_prior_per_column(prior, self.design.shape[1]))

        int_tol = self._options.get("int_tol", 1e-12)
        self._classify(int_tol)
        self._expand(int_tol)

        # The order that the largest power of each latent parameter reaches.
        several = self._several
        reach = self._orders + (self.design[several] > 0.0).T @ self._a[several]
        for column, prior in enumerate(self.priors):
            check_posterior_is_proper(
                reach[column],
                self._points[column],
                prior,
                f"The posterior of latent parameter {column}",
            )

        self._tables: dict[int, PosteriorTable] = {}
        # By the first column of the cluster.
        self._fits = {
            int(plan.columns[0]): self._approximate(plan)
            for plan in self._plan
            if plan.method == "laplace"
        }

        # Evaluated here, as `MGFDerivative` does, so that a model which
        # cannot be computed says so where it is built.
        self._log_factors = self._log_cluster_factors()
        self._log_evidence = self._log_total(self._log_factors)
        if self._fits:
            message = (
                f"the evidence is approximate: {len(self._fits)} of the "
                f"{len(self._plan)} cluster(s) of latent parameters used a corrected "
                f"Laplace approximation."
            )
            if all(prior.is_proper for prior in self.priors):
                error = sum(fit.estimated_error for _, fit in self._fits.values())
                message += (
                    f" The estimated error of the log evidence is {error:+.2f}, and "
                    f"the attribute `clusters` has that of each cluster."
                )
            else:
                message += (
                    " A prior is improper, so the evidence is refused, and these "
                    "clusters have no result."
                )
            warnings.warn(message, UserWarning, stacklevel=2)

    def __repr__(self) -> str:
        m, n = self.design.shape
        return (
            f"<MGFLinearModel: likelihood={self.likelihood!r}, {m} observation(s), "
            f"{n} latent parameter(s), {len(self._plan)} cluster(s), "
            f"{len(self._fits)} of them approximate>"
        )

    # ========================================================
    # STRUCTURE
    # ========================================================
    def _classify(self, int_tol: float) -> None:
        """Sort the observations by how their parameter depends on `Theta`.

        Sets `_orders` and `_points`, the order and evaluation point each
        latent parameter's derivative starts from; `_log_free`, the factor
        free of `Theta`; and `_several`, the rows whose parameter has several
        terms.
        """
        a, b, d, design = self._a, self._b, self.offset, self.design
        involved = design > 0.0
        n_latent = involved.sum(axis=1)
        n_terms = n_latent + (d > 0.0)

        if np.any(n_terms == 0):
            rows = np.flatnonzero(n_terms == 0)
            raise ValueError(
                f"the parameter of observation(s) {_listed(rows)} is identically "
                f"zero: the row of design and the offset are both zero"
            )

        # Σ_j b_j β_j = bᵀd + (Rᵀb)ᵀ Θ, for every row and every R.
        self._points = -(design.T @ b)
        log_free = float(np.sum(self._log_c)) - float(b @ d)

        # β_j = d_j: a constant.
        constant = n_latent == 0
        log_free += float(a[constant] @ np.log(d[constant]))

        # β_j = R_ji Θ_i: contributes a_j to the order of parameter i.
        single = (n_terms == 1) & ~constant
        rows, columns = np.nonzero(involved & single[:, None])
        self._orders = np.bincount(columns, a[rows], minlength=design.shape[1])
        log_free += float(a[rows] @ np.log(design[rows, columns]))
        self._log_free = log_free

        # Several terms, raised to a positive power. A zero power contributes
        # nothing beyond the exponential, so such a row couples nothing.
        self._several = np.flatnonzero((n_terms > 1) & (a >= int_tol))

    def _expand(self, int_tol: float) -> None:
        """Choose how each cluster is computed, and expand the powers in it.

        Sets `_plan`, one `_Plan` for each cluster; and `_column` and `_power`,
        the column and exponent of each monomial along every axis of the
        expansions, end to end, with `_ends`.
        """
        whole = np.abs(self._a - np.round(self._a)) < int_tol
        self._plan: list[_Plan] = []
        axes: list[tuple[int, int]] = []
        blocked: list[int] = []
        for columns in _connected(self.design[self._several] > 0.0):
            rows = self._rows_touching(self._several, columns)
            fractional = rows[~whole[rows]]
            alone = len(columns) == 1
            coefficients, updates = (
                (math.inf, math.inf)
                if fractional.size
                else self._expansion_size(columns, rows)
            )
            too_large = coefficients > MAX_COEFFICIENTS or updates > MAX_WORK
            if alone and updates > self._limit_alone(columns[0], int_tol):
                method, expansion = "quadrature", None
            elif (
                self.approximation == "laplace"
                and not alone
                and (too_large or self.force_approximation)
            ):
                method, expansion = "laplace", None
            elif fractional.size:
                blocked.extend(fractional)
                continue
            elif too_large:
                raise ValueError(
                    f"expanding the {len(rows)} observation(s) that couple the "
                    f"{len(columns)} latent parameters {_listed(columns)} is too "
                    f"large a calculation. It needs an array of "
                    f"{_rounded(coefficients)} coefficients and up to "
                    f"{_rounded(updates)} updates, and the limits are "
                    f"{_rounded(MAX_COEFFICIENTS)} and {_rounded(MAX_WORK)}. "
                    f"The size of the array is the product, over those "
                    f"parameters, of one plus the total derivative order "
                    f"involving each. {_ADVICE}"
                )
            else:
                method = "expansion" if rows.size else "derivative"
                expansion = self._expansion(columns, rows)
                axes.extend(zip(columns, expansion.shape, strict=True))
            self._plan.append(
                _Plan(columns, rows, method, coefficients, updates, expansion)
            )
        if blocked:
            raise NotImplementedError(
                f"observation(s) {_listed(sorted(blocked))} have a fractional "
                f"derivative order and a parameter tied to more than one latent "
                f"parameter. (d + r1*Theta1 + r2*Theta2)**a has no finite expansion "
                f"for a fractional a, so the evidence needs a mixed fractional "
                f"derivative, which this class does not implement. {_ADVICE}"
            )
        column, sizes = np.array(axes, dtype=int).reshape(-1, 2).T
        self._column, self._ends = np.repeat(column, sizes), np.cumsum(sizes)
        self._power = np.arange(self._column.size) - np.repeat(
            self._ends - sizes, sizes
        )

    def _limit_alone(self, column: int, int_tol: float) -> int:
        """Updates past which one quadrature replaces the expansion of `column`.

        Under `auto`, a derivative without a closed form is a quadrature itself.
        One quadrature with the powers inside costs less than several of them.
        """
        prior, order = self.priors[column], self._orders[column]
        shortcut = (
            prior.integer_derivative_shortcut
            if abs(order - round(order)) < int_tol
            else prior.fractional_derivative_shortcut
        )
        return MAX_WORK_ALONE if self.method != "auto" or shortcut is not None else 0

    # ========================================================
    # THE EXPECTATION EVERYTHING COMES FROM
    # ========================================================
    def _log_posterior_expectation(
        self, q: ArrayLike = 0.0, r: ArrayLike = 0.0
    ) -> float:
        """`log E[Π_i Θ_i^{q_i} e^{r_i Θ_i} | y]`, a joint moment or MGF.

        `q` and `r` broadcast to shape (n,).
        """
        changed = np.not_equal(q, 0.0) | np.not_equal(r, 0.0)
        changed = np.broadcast_to(changed, self._orders.shape)
        for plan in self._plan:
            if plan.method == "laplace" and changed[plan.columns].any():
                raise NotImplementedError(self._evidence_only(plan.columns))
        theta0 = self._centres
        below = (
            self._log_factors
            if theta0 is None
            else self._log_cluster_factors(theta0=theta0)
        )
        above = self._log_cluster_factors(q, r, theta0)
        return float(sum(new - old for new, old in zip(above, below, strict=True)))

    @cached_property
    def _centres(self) -> np.ndarray | None:
        """A point near the peak of each latent parameter's posterior, shape (n,).

        `None` where the factors are small enough that the difference of two of their
        logarithms keeps its digits.
        """
        several = self._several
        orders = self._orders + self._a[several] @ (self.design[several] > 0.0)
        # An approximated cluster enters no ratio.
        factors, exact = np.empty(orders.shape), np.empty(orders.shape, dtype=bool)
        for plan, factor in zip(self._plan, self._log_factors, strict=True):
            factors[plan.columns] = factor
            exact[plan.columns] = plan.method != "laplace"
        lost = digits_lost(orders, self._points, factors)
        lost = np.max(lost, initial=0.0, where=exact)
        if lost <= DEFAULT_TOL:
            return None
        if self.method not in {"auto", "expectation"}:
            if lost <= MAX_LOSS:
                return None
            raise ValueError(
                f"method='{self.method}' gives this posterior quantity a relative "
                f"error of about {lost:.0e}, and the limit is {MAX_LOSS:g}. It is a "
                "ratio of derivatives with large logarithms. Use method='auto', "
                "which integrates the densities about the peak of the posterior."
            )
        theta0 = np.empty(orders.shape)
        for prior in {id(prior): prior for prior in self.priors}.values():
            chosen = np.array([each is prior for each in self.priors])
            theta0[chosen] = peak_of_integrand(
                prior, orders[chosen], self._points[chosen]
            )
        # An offset can move the peak by a large factor.
        for plan in self._plan:
            if plan.method == "quadrature":
                i = plan.columns[0]
                prior, order, point = self.priors[i], self._orders[i], self._points[i]
                weighted = self._weighted(i, order, point, plan.rows, theta0[i])
                _, order, point = over_first_prior(prior, order, point)
                order = np.atleast_1d(order + self._slope(i, plan.rows, theta0[i]))
                theta0[i] = peak_of_integrand(weighted, order, np.atleast_1d(point))[0]
        return theta0

    def _log_cluster_factors(
        self,
        q: ArrayLike = 0.0,
        r: ArrayLike = 0.0,
        theta0: np.ndarray | None = None,
    ) -> list[float]:
        """`log E[Π_i Θ_i^{q_i} e^{r_i Θ_i} Π_j β_j^{a_j} e^{-b_j β_j}]`, by cluster.

        Factors free of `Θ` are left out: they are in `_log_free`. The evidence is
        the value at `q = r = 0`. With `theta0`, shape (n,), each factor is divided
        by a number that does not depend on `q` or `r`.
        """
        orders = self._orders + q
        points = self._points + r
        if np.any(orders < 0.0):
            columns = np.flatnonzero(orders < 0.0)
            raise ValueError(
                f"negative moment orders reach past the data for latent "
                f"parameter(s) {_listed(columns)}: the order may not go below "
                f"minus the total derivative order, "
                f"{_listed(-self._orders[columns])}"
            )

        # One batch for every derivative the expansions need.
        column = self._column
        batch = self._log_derivatives(
            column, orders[column] + self._power, points[column], theta0
        )
        shift = np.zeros(orders.shape)
        if theta0 is not None:
            shift = q * np.log(theta0) + r * theta0
            batch += shift[column] + self._power * np.log(theta0)[column]
        pieces = iter(np.split(batch, self._ends[:-1]))
        factors = []
        for plan in self._plan:
            log_terms, columns = plan.expansion, plan.columns
            if plan.method == "laplace":
                factors.append(self._fits[int(columns[0])][0])
                continue
            if log_terms is None:
                i = columns[0]
                centre = None if theta0 is None else theta0[i]
                weighted = self._weighted(i, orders[i], points[i], plan.rows, centre)
                first, order, point = over_first_prior(
                    self.priors[i], orders[i], points[i]
                )
                if centre is None and first is not self.priors[i]:
                    posterior = self.priors[i]._centred.weighted(weighted)
                    value = posterior.log_expectation(orders[i], points[i])
                else:
                    if centre is not None:
                        order = order + self._slope(i, plan.rows, centre)
                    value, _ = expectationDeriv(order, weighted, point, _theta0=centre)
                factors.append(shift[i] + value)
                continue
            for values in np.ix_(*(next(pieces) for _ in log_terms.shape)):
                log_terms = log_terms + values
            factors.append(float(np.logaddexp.reduce(log_terms, axis=None)))
        return factors

    def _approximate(self, plan: _Plan) -> tuple[float, LaplaceFit]:
        """A corrected Laplace approximation of one cluster's factor in the evidence."""
        columns, rows = plan.columns, plan.rows
        orders, points = self._orders[columns], self._points[columns]
        design, powers = self.design[np.ix_(rows, columns)], self._a[rows]
        priors = [self.priors[column] for column in columns]
        try:
            return laplace_approximation(
                priors, orders, points, design, self.offset[rows], powers, self._b[rows]
            )
        except (ValueError, RuntimeError) as error:
            raise ValueError(
                f"the corrected Laplace approximation is not usable for the cluster of "
                f"the {len(columns)} latent parameters {_listed(columns)}: {error}"
            ) from error

    @staticmethod
    def _evidence_only(columns: np.ndarray) -> str:
        """The message for a posterior result of an approximated cluster."""
        return (
            f"the cluster of the {len(columns)} latent parameters {_listed(columns)} "
            f"is approximated, and only its evidence is: the posterior of these "
            f"parameters is not available."
        )

    def _log_total(self, factors: list[float]) -> float:
        """The log of the product of `factors` and the factor free of `Theta`."""
        integrated = [plan.expansion is None for plan in self._plan]
        total = self._log_free + sum(itertools.compress(factors, integrated))
        for factor, skip in zip(factors, integrated, strict=True):
            total += 0.0 if skip else factor
        return total

    def _rows_touching(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """The subset of `rows` whose parameter involves any of `columns`."""
        return rows[(self.design[np.ix_(rows, columns)] > 0.0).any(axis=1)]

    def _expansion_size(self, columns: np.ndarray, rows: np.ndarray) -> tuple[int, int]:
        """How many coefficients `_expansion` returns, and updates it makes."""
        powers = np.round(self._a[rows])
        involved = self.design[np.ix_(rows, columns)] > 0.0
        # Python integers, because the product can pass the largest float64.
        coefficients = math.prod(int(total) + 1 for total in powers @ involved)
        return coefficients, coefficients * int(powers @ (involved.sum(axis=1) + 1.0))

    def _expansion(self, columns: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Log-coefficients of `Π_j β_j^{a_j}` over `rows`, in `columns`.

        Entry `[k_1, k_2, ...]` is the log-coefficient of
        `Θ_1^{k_1} Θ_2^{k_2} ...`. The product is built one linear factor at a
        time, in log space. Every term is non-negative, so nothing cancels, and
        a coefficient too small for a float64 is kept: the derivative it
        multiplies may be large enough to make it matter.
        """
        out = np.zeros((1,) * len(columns))
        for row in rows:
            slope = self.design[row, columns]
            involved = slope > 0.0
            for _ in range(round(float(self._a[row]))):
                grown = np.full(np.add(out.shape, involved), -np.inf)
                same = [slice(0, extent) for extent in out.shape]
                if self.offset[row] > 0.0:
                    grown[tuple(same)] = out + math.log(self.offset[row])
                for axis in np.flatnonzero(involved):
                    raised = list(same)
                    raised[axis] = slice(1, None)
                    grown[tuple(raised)] = np.logaddexp(
                        grown[tuple(raised)], out + math.log(slope[axis])
                    )
                out = grown
        return out

    def _weighted(
        self,
        column: int,
        order: float,
        point: float,
        rows: np.ndarray,
        theta0: float | None = None,
    ) -> MGFPrior:
        """The density `p(θ) Π_{j in rows} (d_j + R_j θ)^{a_j}`, as a prior.

        `order` and `point` are those at which it is integrated. With `theta0`, it is
        divided by the value of that product at `theta0` and by `(θ / θ_0)^k`, with `k`
        from `_slope`. Adding `k` to the order restores the integrand. The division
        leaves a factor that is flat near `theta0`, where a rounded `θ` costs no digits.
        Where the prior is a posterior that holds a `CentredPosterior`, `p` is its first
        prior.
        """
        prior = self.priors[column]
        d, r, a = self.offset[rows], self.design[rows, column], self._a[rows]
        check_integral_exists(order + a.sum(), point, np.inf, prior)
        # Beside a prior that falls from the lower end of its support, the
        # likelihood can have a mode of its own.
        lower, upper = prior.support or (0.0, np.inf)
        # A posterior used as a prior holds an order and a rate already.
        tilt = getattr(prior, "_order", 0.0), getattr(prior, "_rate", 0.0)
        mode = _mode_of_factors(order + tilt[0], point - tilt[1], d, r, a)
        breakpoints = {*prior.breakpoints, *([mode] if lower < mode < upper else [])}
        first = over_first_prior(prior, order, point)[0]
        log_density = log_prior_density(first)

        slope = None if theta0 is None else self._slope(column, rows, theta0)

        def log_factors(theta):
            if theta0 is None:
                return np.log(d + r * theta[..., None]) @ a
            change = r * (theta - theta0)[..., None] / (d + r * theta0)
            return np.log1p(change) @ a - slope * _log_ratio(theta, theta0)

        return MGFPrior(
            name=prior.name,
            logpdf_func=lambda theta: log_density(theta) + log_factors(theta),
            support=prior.support,
            breakpoints=tuple(breakpoints),
            mgf_finite_below=first.mgf_finite_below,
            is_proper=first.is_proper,
        )

    def _slope(self, column: int, rows: np.ndarray, theta0: float) -> float:
        """Slope in `log θ`, at `theta0`, of the product of factors in `_weighted`."""
        term = self.design[rows, column] * theta0
        return float(self._a[rows] @ (term / (self.offset[rows] + term)))

    def _log_derivatives(
        self,
        column: np.ndarray,
        orders: np.ndarray,
        points: np.ndarray,
        theta0: np.ndarray | None = None,
    ) -> np.ndarray:
        """`log D^a M_i(t)` for each column, order and point, in one call a prior.

        With `theta0`, each derivative is divided by `theta0^a e^{t theta0}`, and the
        normalising constant of a prior that holds a `CentredPosterior` is left out.
        """
        out = np.zeros(orders.size)
        owner = np.array([id(prior) for prior in self.priors])[column]
        for prior in {id(prior): prior for prior in self.priors}.values():
            # M(0) = 1, whatever part of the prior a float64 cannot hold. A prior
            # built by hand can be unnormalised or diverge, so it is integrated.
            normalised = prior._is_registered and prior.is_proper
            known = (orders == 0.0) & (points == 0.0) & normalised
            chosen = (owner == id(prior)) & ~known
            request = orders[chosen], points[chosen]
            if theta0 is None:
                out[chosen], sign = mgfDerivative(
                    request[0], prior, method=self.method, t=request[1], **self._options
                )
            else:
                first, order, point = over_first_prior(prior, *request)
                out[chosen], sign = expectationDeriv(
                    order,
                    first,
                    point,
                    tol=self._options.get("tol", DEFAULT_TOL),
                    _theta0=theta0[column[chosen]],
                )
            if np.any(sign < 0):
                raise ValueError(
                    "a derivative of the prior MGF came out negative, which "
                    "is a numerical failure: D^a M(t) = E[Theta^a e^(t Theta)] "
                    "is positive. Use method='auto'."
                )
            if not np.all(np.isfinite(out[chosen])):
                raise ValueError(
                    f"the log derivative of the MGF of prior '{prior.name}' is "
                    f"not finite."
                )
        return out

    # ========================================================
    # EVIDENCE AND JOINT POSTERIOR
    # ========================================================
    def evidence(self) -> float:
        """Return the marginal likelihood of all observations.

        Returns
        -------
        float
            ``log p(y)`` when constructed with ``log=True``, otherwise
            ``p(y)``.

        Raises
        ------
        ValueError
            If the prior of a latent parameter is improper. Its density has an
            arbitrary constant factor, which the evidence would contain.

        Examples
        --------
        >>> # An identity-link model: a known background of 0.5 adds to every
        >>> # rate, and the third count depends on both latent parameters.
        >>> model = MGFLinearModel(
        ...     prior, data=[1, 0, 2],
        ...     design=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], offset=0.5,
        ... )
        >>> print(f"{model.evidence():.6f}")
        -3.591968
        """
        self._refuse_improper_priors("the evidence")
        return self._log_evidence if self.log else _exp(self._log_evidence)

    def _refuse_improper_priors(self, quantity: str) -> None:
        """Raise if a prior is improper, since `quantity` contains its constant."""
        for prior in self.priors:
            refuse_improper(prior, quantity)

    @property
    def clusters(self) -> tuple[Cluster, ...]:
        """The parts of the evidence, one for each cluster of latent parameters.

        A cluster is a group of latent parameters that share observations of
        non-zero order and are therefore integrated together. The clusters are
        ordered by their lowest column, and each is a
        :class:`~jumufraktiv.MGFLinearModel_class.Cluster`. The logarithm of the
        evidence is :attr:`log_constant` plus the sum of their
        ``log_contribution``, up to rounding. Like the evidence, ``clusters`` and
        :attr:`log_constant` raise a ``ValueError`` if a prior is improper.

        Examples
        --------
        >>> import pandas as pd
        >>> model = MGFLinearModel(
        ...     prior, data=[1, 0, 2, 4],
        ...     design=[[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]],
        ... )
        >>> table = pd.DataFrame(model.clusters)
        >>> print(table[["columns", "method", "coefficients", "updates"]])
          columns      method  coefficients  updates
        0  (0, 1)   expansion             9       54
        1    (2,)  derivative             1        0
        """
        return self._parts[0]

    @property
    def log_constant(self) -> float:
        r"""The part of the log evidence that belongs to no cluster.

        It is the sum of two parts, and 0 when both are empty:

        - the log-likelihood of each observation without a latent parameter,
          :math:`\log c_j + a_j \log d_j - b_j d_j`
        - :math:`\log c_j - b_j d_j` for each observation of order zero whose
          latent parameters are in several clusters. The rest of its likelihood
          is a product of one exponential for each latent parameter, which the
          clusters hold.
        """
        return self._parts[1]

    @cached_property
    def _parts(self) -> tuple[tuple[Cluster, ...], float]:
        """`clusters` and `log_constant`."""
        self._refuse_improper_priors("the parts of the evidence")
        a, b, d, design = self._a, self._b, self.offset, self.design
        involved = design > 0.0
        # The factor of each observation that is free of Theta, as in `_classify`.
        log_free = self._log_c - b * d
        one_term = involved.sum(axis=1) + (d > 0.0) == 1
        term = (d + design.sum(axis=1))[one_term]
        log_free[one_term] += a[one_term] * np.log(term)

        members = [involved[:, plan.columns].any(axis=1) for plan in self._plan]
        # Only an observation of order zero can involve several clusters.
        in_one = np.sum(members, axis=0) == 1
        clusters = []
        for plan, member, factor in zip(
            self._plan, members, self._log_factors, strict=True
        ):
            clusters.append(
                Cluster(
                    columns=tuple(plan.columns.tolist()),
                    rows=tuple(np.flatnonzero(member).tolist()),
                    method=plan.method,
                    coefficients=plan.coefficients,
                    updates=plan.updates,
                    log_contribution=float(factor + log_free[member & in_one].sum()),
                    laplace=self._fits.get(int(plan.columns[0]), (0.0, None))[1],
                )
            )
        return tuple(clusters), float(log_free[~in_one].sum())

    def post_raw_moment(self, q: ArrayLike, log: bool = True) -> float:
        r"""Compute the joint posterior moment :math:`E[\prod_i \Theta_i^{q_i} \mid y]`.

        Parameters
        ----------
        q : array-like, shape (n,)
            One order per latent parameter. Orders may be fractional, and may
            be negative down to minus the total derivative order of that
            parameter's own observations.
        log : bool, default True
            Return the log-moment if ``True``, or the ordinary moment if
            ``False``.

        Returns
        -------
        float
            The joint raw moment, or its logarithm.

        Raises
        ------
        NotImplementedError
            If an order of a parameter in an approximate cluster is not 0.

        Notes
        -----
        The posterior mean of the ratio ``Theta[i] / Theta[k]`` is obtained by
        setting ``q[i] = 1``, ``q[k] = -1``, and all other entries to zero.

        Examples
        --------
        >>> design = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 0.5]])
        >>> model = MGFLinearModel(prior, data=[1, 3, 0, 2], design=design)
        >>> # Theta[0] | y is Gamma(6, 6) and Theta[1] | y is Gamma(4, 4.5), so
        >>> # the mean ratio is (6 / 6) * (4.5 / 3).
        >>> print(f"{model.post_raw_moment([1, -1], log=False):.6f}")
        1.500000
        """
        q = self._per_column(q, "q")
        value = self._log_posterior_expectation(q=q)
        return value if log else _exp(value)

    def post_mgf(self, r: ArrayLike, log: bool = True) -> float:
        """Compute the joint posterior MGF :math:`E[\\exp(r^\\top \\Theta) \\mid y]`.

        Parameters
        ----------
        r : array-like, shape (n,)
            One evaluation point per latent parameter.
        log : bool, default True
            Return the log-MGF if ``True``, or the ordinary MGF if ``False``.

        Returns
        -------
        float
            The joint posterior MGF, or its logarithm.

        Raises
        ------
        ValueError
            If any ``r[i]`` lies at or beyond the edge of the MGF's domain.
        NotImplementedError
            If ``r[i]`` is not 0 for a parameter in an approximate cluster.

        Examples
        --------
        >>> design = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 0.5]])
        >>> model = MGFLinearModel(prior, data=[1, 3, 0, 2], design=design)
        >>> print(f"{model.post_mgf([3.0, 0.0], log=False):.6f}")   # (6 / 3)**6
        64.000000
        """
        r = self._per_column(r, "r")
        for column in np.flatnonzero(r):
            bound = self.priors[column].mgf_finite_below
            point = self._points[column] + r[column]
            # At a bound of zero the endpoint is the moment E[Theta^a], which
            # the derivative layer admits or refuses by the order.
            if point > bound or (point == bound and bound != 0.0):
                raise ValueError(
                    f"r = {r[column]:g} is outside the domain on which the "
                    f"posterior MGF of latent parameter {column} is computed; "
                    f"r must be below {bound - self._points[column]:g}"
                )
        value = self._log_posterior_expectation(r=r)
        return value if log else _exp(value)

    def _per_column(self, values: ArrayLike, name: str) -> np.ndarray:
        """`values` as a float array, refused unless one finite value a column."""
        out = np.asarray(values, dtype=float)
        n = self.design.shape[1]
        if out.shape != (n,) or not np.all(np.isfinite(out)):
            raise ValueError(
                f"{name} must hold one finite value per latent parameter: "
                f"expected shape ({n},), got {out.shape}"
            )
        return out

    # ========================================================
    # POSTERIOR OF ONE LATENT PARAMETER
    # ========================================================
    def posterior(self, column: int) -> MGFDerivative:
        """Return the posterior of one latent parameter as an ``MGFDerivative``.

        All methods of :class:`~jumufraktiv.MGFDerivative` are then available:
        density, CDF, quantiles, intervals, moments, sampling, predictive
        evaluation, and sequential updating.

        Parameters
        ----------
        column : int
            Column index in ``design`` identifying the latent parameter.

        Returns
        -------
        MGFDerivative
            Posterior of ``Theta[column]``, with the column's non-zero entries
            as ``parameter_scale``. In a block design, its ``evidence()``
            equals that of the column's own observations. Always constructed
            with ``log=True``.

        Raises
        ------
        NotImplementedError
            If an observation involving this parameter with a non-zero
            derivative order also has an offset or involves another latent
            parameter. The marginal posterior is then a mixture rather than a
            single tilted prior; :meth:`post_raw_moment` and :meth:`post_mgf`
            remain available, except in an approximate cluster.
        ValueError
            If no observation involves this parameter, so its posterior equals
            its prior.
        """
        column = range(self.design.shape[1])[column]
        rows = np.flatnonzero(self.design[:, column])
        if rows.size == 0:
            raise ValueError(
                f"no observation involves latent parameter {column}, so its "
                f"posterior is its prior"
            )
        self._refuse_mixture(column)

        known = {
            name: np.asarray(value).ravel()[rows] if np.size(value) > 1 else value
            for name, value in self._known.items()
        }
        return MGFDerivative(
            self.priors[column],
            data=self._data[rows],
            likelihood=self.likelihood,
            method=self.method,
            parameter_scale=self.design[rows, column],
            **known,
            **self._options,
        )

    def _refuse_mixture(self, column: int) -> None:
        """Raise if the posterior of `column` is not a single tilted prior."""
        for plan in self._plan:
            if plan.method == "laplace" and column in plan.columns:
                raise NotImplementedError(self._evidence_only(plan.columns))
        mixed = self._rows_touching(self._several, np.array([column]))
        if mixed.size:
            raise NotImplementedError(
                f"the posterior of latent parameter {column} is a mixture, "
                f"because the parameter of observation(s) {_listed(mixed)} is "
                f"not a multiple of it alone. Use post_raw_moment or post_mgf."
            )

    def post_ratio_cdf(
        self, numerator: int, denominator: int, x: ArrayLike
    ) -> float | np.ndarray:
        r"""Compute the posterior CDF of the ratio of two latent parameters.

        Evaluates
        :math:`P(\Theta_{\mathrm{num}} / \Theta_{\mathrm{den}} \le x \mid y)`.

        Parameters
        ----------
        numerator, denominator : int
            Two distinct columns of ``design``, neither with a mixture
            posterior (see :meth:`posterior`).
        x : float or array-like
            Ratio value(s) at which to evaluate the CDF.

        Returns
        -------
        float or numpy.ndarray
            The probability on the ordinary scale, matching the shape of ``x``
            (a Python float when ``x`` is scalar).

        Raises
        ------
        ValueError
            If the two columns are identical, or if a posterior places mass
            outside the float64 range.

        Notes
        -----
        The two latent parameters are conditionally independent given the data,
        so the probability is the integral of the numerator's CDF at
        ``x * theta`` against the denominator's density. For the ratio of two
        observation-level parameters ``s_i * Theta[g]`` and ``s_k * Theta[h]``,
        evaluate at ``x * s_k / s_i``.

        Examples
        --------
        >>> design = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 0.5]])
        >>> model = MGFLinearModel(prior, data=[1, 3, 0, 2], design=design)
        >>> print(f"{model.post_ratio_cdf(0, 1, 1.0):.6f}")
        0.412101
        """
        columns = [range(self.design.shape[1])[k] for k in (numerator, denominator)]
        if columns[0] == columns[1]:
            raise ValueError("the ratio of a latent parameter to itself is 1")
        for column in columns:
            self._refuse_mixture(column)
            # Kept, because finding a quantile of the ratio asks many times.
            if column not in self._tables:
                self._tables[column] = PosteriorTable(
                    self.priors[column], self._orders[column], self._points[column]
                )
        top, bottom = (self._tables[column] for column in columns)
        x_arr = np.asarray(x, dtype=float)
        value = np.array([top.ratio_cdf(bottom, ratio) for ratio in x_arr.ravel()])
        return float(value[0]) if x_arr.ndim == 0 else value.reshape(x_arr.shape)


# ============================================================
# Helpers
# ============================================================
def _mode_of_factors(
    order: float, point: float, d: np.ndarray, r: np.ndarray, a: np.ndarray
) -> float:
    """The mode of ``θ^order e^{point θ} Π (d_j + r_j θ)^{a_j}``, 0 if none above 0."""

    def slope(theta):
        own = order / theta if order > 0.0 else 0.0
        return own + point + float(np.sum(a * r / (d + r * theta)))

    if not point < 0.0:
        return 0.0
    # Each term of the sum is at most a_j / θ, and at least 0.
    low, high = order / -point, (order + a.sum()) / -point
    if low == 0.0 and not slope(0.0) > 0.0:
        return 0.0
    if not slope(low) > 0.0 > slope(high):
        return high
    return float(brentq(slope, low, high, xtol=1e-300, rtol=1e-12))


def _non_negative(values: ArrayLike, name: str) -> np.ndarray:
    """Convert to a float array, refusing a negative or non-finite entry."""
    out = _as_float_array(values, name)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains a non-finite value")
    if np.any(out < 0.0):
        raise ValueError(
            f"{name} contains a negative value. Every likelihood in the family "
            f"has a positive parameter, so beta = offset + design @ Theta must "
            f"be positive for every positive Theta."
        )
    return out


def _one_prior_per_column(
    prior: MGFPrior | Sequence[MGFPrior], n: int
) -> list[MGFPrior]:
    """Return a list of `n` priors, checking that each can be evaluated."""
    priors = [prior] * n if isinstance(prior, MGFPrior) else list(prior)
    if len(priors) != n:
        raise ValueError(
            f"design has {n} columns but {len(priors)} priors were given; pass "
            f"one prior to share it, or one per column"
        )
    for each in {id(each): each for each in priors}.values():
        if not isinstance(each, MGFPrior):
            raise TypeError("prior must be a MGFPrior object or a sequence of them")
        if not expectation_is_available(each):
            raise ValueError(
                f"prior '{each.name}' has not been compiled. Call as_MGFPrior() "
                f"on it first."
            )
        symbolic = (each._mgf_symbols() or set()) - {t_symbol}
        if symbolic:
            raise NotImplementedError(
                f"MGFLinearModel is numeric only, and prior '{each.name}' has "
                f"free hyperparameter(s): {_listed(sorted(map(str, symbolic)))}"
            )
    return priors


def _connected(involved: np.ndarray) -> list[np.ndarray]:
    """Group columns that share a row of a boolean matrix of shape (m, n).

    A column in no row forms a group of its own, so every column appears in
    exactly one group.
    """
    shares = csr_array(involved, dtype=float)
    _, labels = connected_components(shares.T @ shares, directed=False)
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def _listed(values: Iterable[Any]) -> str:
    """Format the first five of `values` for an error message."""
    values = [f"{v:g}" if isinstance(v, float) else str(v) for v in values]
    return ", ".join(values[:5]) + (", ..." if len(values) > 5 else "")


def _rounded(count: int) -> str:
    """Format a count to four digits, however large it is."""
    return f"{Decimal(count):.4g}"


def _exp(value: float) -> float:
    """`exp`, returning infinity where the result is beyond a float64."""
    with np.errstate(over="ignore"):
        return float(np.exp(value))
