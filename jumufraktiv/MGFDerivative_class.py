"""
MGFDerivative_class.py

Defines the `MGFDerivative` class, which encapsulates the computation of
posterior distributions via MGF marginalisation. It computes the marginal
likelihood (evidence) and provides a wide range of inference methods:

- Posterior density (`post_density`)
- Cumulative distribution function (`post_cdf`)
- Quantiles (`post_quantile`)
- Moment-generating function (`post_mgf`)
- Raw and central moments (`post_raw_moment`, `post_central_moment`)
- Credible intervals (`post_interval`)
- Posterior sampling (`post_sample`)
- Posterior predictive density (`post_predictive`)

The class supports both symbolic and numeric evaluation, respecting the
**symbol-numeric principle**: the return type depends only on whether
unresolved symbols remain. Numeric methods are fully vectorised for array
inputs, following the **tuple-vectorisation principle** for evaluation
points `(t, u)`.

Priors are represented as `MGFPrior` objects. The class also supports
sequential Bayesian updating via the `update` method, which treats the
current posterior as the prior for a new dataset.

Likelihoods are registered with `ready_func` (aggregated sufficient
statistics) and `each_func` (per-element statistics for vectorised
predictive evaluation).
"""

import difflib
import functools
import inspect
import math
import warnings

import numpy as np
import sympy as sp

from jumufraktiv.derivativeDispatch import (
    DERIVATIVE_OPTIONS,
    mgfDerivative,
    resolve_backend,
)
from jumufraktiv.like_stats._common import _extract_1d
from jumufraktiv.like_stats.BurrXII import cBurrXII, eachBurrXII, readyBurrXII
from jumufraktiv.like_stats.Dagum import cDagum, eachDagum, readyDagum
from jumufraktiv.like_stats.Gamma import cGamma, eachGamma, readyGamma
from jumufraktiv.like_stats.Gompertz import cGompertz, eachGompertz, readyGompertz
from jumufraktiv.like_stats.HalfNormal import (
    cHalfNormal,
    eachHalfNormal,
    readyHalfNormal,
)
from jumufraktiv.like_stats.InverseGamma import (
    cInverseGamma,
    eachInverseGamma,
    readyInverseGamma,
)
from jumufraktiv.like_stats.Laplace import cLaplace, eachLaplace, readyLaplace
from jumufraktiv.like_stats.Levy import cLevy, eachLevy, readyLevy
from jumufraktiv.like_stats.MaxwellBoltzmann import (
    cMaxwellBoltzmann,
    eachMaxwellBoltzmann,
    readyMaxwellBoltzmann,
)
from jumufraktiv.like_stats.Normal import cNormal, eachNormal, readyNormal
from jumufraktiv.like_stats.Pareto import cPareto, eachPareto, readyPareto
from jumufraktiv.like_stats.Poisson import cPoisson, eachPoisson, readyPoisson
from jumufraktiv.like_stats.Rayleigh import cRayleigh, eachRayleigh, readyRayleigh
from jumufraktiv.like_stats.Weibull import cWeibull, eachWeibull, readyWeibull
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.numeric_expectation import (
    check_integral_exists,
    expectation_is_available,
)
from jumufraktiv.posterior_table import PosteriorTable
from jumufraktiv.root_finding import solve_root
from jumufraktiv.special import Expint

# The moment methods have a parameter named `q`, so that symbol is not imported.
from jumufraktiv.symbols import r, substitute_params, t, theta, u

#: Exception types the symbolic paths let through unchanged rather than
#: re-raise as a generic RuntimeError.
#:
#: `NotImplementedError` is the package's "this cannot be done, here is what to
#: do instead": a differentiation order carrying free symbols, a backend that
#: declines a particular prior. Wrapping one costs the caller both the type
#: they would catch and the advice in the message. SymPy raises it for the same
#: meaning, so letting it through is right either way.
#:
#: Only that one type. `ValueError` and `TypeError` are what SymPy raises for
#: its own internal conversion failures -- "Cannot convert expression to float"
#: is a `TypeError` -- which is precisely the unexpected failure the wrapper
#: exists to label with the quantity being built. The domain guards that raise
#: `ValueError` run before these blocks and are unaffected.
_DELIBERATE_REFUSALS = (NotImplementedError,)


# ============================================================
# Likelihood registry
# ============================================================
LIKELIHOOD_REGISTRY = {
    "poisson": (readyPoisson, cPoisson, eachPoisson),
    "gamma": (readyGamma, cGamma, eachGamma),
    "laplace": (readyLaplace, cLaplace, eachLaplace),
    "normal": (readyNormal, cNormal, eachNormal),
    "rayleigh": (readyRayleigh, cRayleigh, eachRayleigh),
    "maxwell-boltzmann": (
        readyMaxwellBoltzmann,
        cMaxwellBoltzmann,
        eachMaxwellBoltzmann,
    ),
    "inverse gamma": (readyInverseGamma, cInverseGamma, eachInverseGamma),
    "levy": (readyLevy, cLevy, eachLevy),
    "weibull": (readyWeibull, cWeibull, eachWeibull),
    "burrxii": (readyBurrXII, cBurrXII, eachBurrXII),
    "pareto": (readyPareto, cPareto, eachPareto),
    "dagum": (readyDagum, cDagum, eachDagum),
    "gompertz": (readyGompertz, cGompertz, eachGompertz),
    "halfnormal": (readyHalfNormal, cHalfNormal, eachHalfNormal),
}


# ============================================================
# Keyword-argument routing
# ============================================================
#: Keyword arguments understood by the derivative layer, forwarded to
#: :func:`~jumufraktiv.derivativeDispatch.mgfDerivative` and, through it, to the
#: selected backend.
#:
#: **Imported, not restated**, so that the constructor and the
#: ``mgfDerivative*`` functions cannot disagree about what a valid option is. A
#: literal set written out here would be a second copy of the dispatcher's
#: list, free to drift from it.
DERIVATIVE_KWARGS = DERIVATIVE_OPTIONS

#: Arguments this class supplies to ``mgfDerivative`` itself. A caller must not
#: be able to set them: ``complete`` in particular is ``True`` for the evidence
#: and ``False`` for the incomplete-MGF path behind ``post_cdf``, so accepting it
#: from the caller would either be ignored or raise "multiple values for
#: keyword argument". Enforced by a test.
_RESERVED_DERIVATIVE_KWARGS = frozenset(
    {
        "order",
        "prior",
        "method",
        "t",
        "u",
        "simplify",
        "complete",
        "log",
    }
)


@functools.cache
def _likelihood_kwargs(ready_func) -> frozenset:
    """Return the keyword arguments a likelihood's ``ready`` function accepts.

    Derived from the function's signature rather than a hardcoded list, so it
    cannot drift out of step with the likelihood modules, and so each likelihood
    is checked against *its own* parameters instead of the union of everyone's.

    Parameters
    ----------
    ready_func : callable
        A ``readyX`` function from :mod:`jumufraktiv.like_stats`.

    Returns
    -------
    frozenset of str
        Named parameters other than ``data``. A trailing ``**kwargs`` on the
        function is deliberately ignored: every ``ready`` function has one, and
        absorbing unknown names into it is what this set exists to prevent.
    """
    # Cached because the predictive path consults it per evaluation, and there
    # are only fourteen `ready` functions, so the cache is bounded.
    parameters = inspect.signature(ready_func).parameters
    return frozenset(
        name
        for name, param in parameters.items()
        if name != "data"
        and param.kind not in (param.VAR_KEYWORD, param.VAR_POSITIONAL)
    )


def _split_kwargs(kwargs, ready_func, likelihood, caller="MGFDerivative"):
    """Route keyword arguments to the likelihood or the derivative layer.

    Parameters
    ----------
    kwargs : dict
        Extra keyword arguments given to :class:`MGFDerivative`.
    ready_func : callable
        The chosen likelihood's ``ready`` function.
    likelihood : str
        Name of the chosen likelihood, used in the error message.
    caller : str, optional
        Name of the class being constructed, used in the error message.

    Returns
    -------
    tuple of dict
        ``(likelihood_kwargs, derivative_kwargs)``.

    Raises
    ------
    TypeError
        If any argument belongs to neither group.

    Notes
    -----
    Names are matched against the chosen likelihood's own signature, never
    against the union of all fourteen, and the trailing ``**kwargs`` every
    ``ready`` function carries is deliberately not counted as accepting a name.
    A misspelling (``scal=2.0``), or a parameter belonging to a different
    likelihood (``rho=`` on a Poisson), therefore raises rather than being
    absorbed and the likelihood's own default used in its place.
    """
    accepted = _likelihood_kwargs(ready_func)

    likelihood_kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    derivative_kwargs = {k: v for k, v in kwargs.items() if k in DERIVATIVE_KWARGS}

    unknown = set(kwargs) - accepted - DERIVATIVE_KWARGS
    if unknown:
        raise TypeError(_unknown_kwargs_message(unknown, accepted, likelihood, caller))

    return likelihood_kwargs, derivative_kwargs


def _unknown_kwargs_message(
    unknown, accepted, likelihood, caller, derivative_options=DERIVATIVE_KWARGS
):
    """Build an actionable message for unrecognised keyword arguments.

    Parameters
    ----------
    unknown : set of str
        The names that matched nothing.
    accepted : frozenset of str
        The chosen likelihood's own parameters.
    likelihood : str
        Name of the chosen likelihood, quoted in the message.
    caller : str
        What to name as the thing that was called, so the message sends the
        reader to the right line.
    derivative_options : frozenset of str, optional
        Options the *derivative layer* accepts, if this caller forwards to it.
        Pass an empty set for an entry point that forwards only to the
        likelihood, so the message neither lists nor suggests a name the caller
        cannot use.
    """
    candidates = sorted(accepted | derivative_options)

    lines = []
    for name in sorted(unknown):
        suggestions = difflib.get_close_matches(name, candidates, n=1, cutoff=0.7)
        if suggestions:
            lines.append(f"'{name}' (did you mean '{suggestions[0]}'?)")
        else:
            lines.append(f"'{name}'")

    accepted_text = ", ".join(sorted(accepted)) if accepted else "none"
    message = (
        f"Unexpected keyword argument(s) for {caller}: {', '.join(lines)}. "
        f"The '{likelihood}' likelihood accepts: {accepted_text}."
    )
    if derivative_options:
        message += f" Derivative options are: {', '.join(sorted(derivative_options))}."
    return message


def _checked_parameter_scale(value) -> float | np.ndarray:
    """Return a scale as a float or a 1-D float array, refusing a bad one."""
    scalar = np.ndim(value) == 0
    out = _extract_1d([value] if scalar else value, "parameter_scale")
    if np.any(out <= 0.0):
        raise ValueError("parameter_scale values must be positive")
    return float(out[0]) if scalar else out


def _check_scale_length(parameter_scale: float | np.ndarray, n: int) -> None:
    """Refuse an array of scales that does not match `n` observations."""
    if np.ndim(parameter_scale) and len(parameter_scale) != n:
        raise ValueError(
            f"parameter_scale must be a scalar or have one entry per "
            f"observation: got {len(parameter_scale)} for {n} observation(s)"
        )


# ============================================================
# A posterior in the form of a prior
# ============================================================
def _posterior_log_density(prior, order, rate, log_norm, theta_val):
    """``log p(theta) + order*log(theta) - rate*theta - log_norm``, elementwise.

    `theta` is strictly positive and finite, so the result is ``-inf`` elsewhere,
    and ``nan`` stays ``nan``.
    """
    theta_val = np.asarray(theta_val, dtype=float)
    inside = ~((theta_val <= 0.0) | (theta_val == np.inf))
    safe = np.where(inside, theta_val, 1.0)
    if prior.logpdf_func is not None:
        log_prior = prior.logpdf_func(safe)
    elif prior.pdf_func is not None:
        density = prior.pdf_func(safe)
        if np.any(density < 0):
            raise ValueError("Prior PDF must not be negative.")
        with np.errstate(divide="ignore"):
            log_prior = np.log(density)
    else:
        raise ValueError("No numeric PDF function available for this prior.")
    log_density = log_prior + order * np.log(safe) - rate * safe - log_norm
    return np.where(inside, log_density, -np.inf)


class _PosteriorPrior(MGFPrior):
    """The posterior of a numeric `MGFDerivative`, usable as a prior.

    After any number of updates the posterior is still the first prior times
    ``theta**order * exp(-rate * theta)``, divided by a constant. This class
    keeps that prior and the three numbers, so its density stays in log space
    and costs the same however long the sequence is.

    The symbolic MGF and density, and what is compiled from them, are built when
    they are first read. The MGF is a derivative of order ``order``, which takes
    seconds to minutes at an order of a few hundred, and the default route
    integrates the density without it.
    """

    # Fields of `MGFPrior` that a cached property below supplies.
    _ON_REQUEST = ("mgf_sym", "pdf_sym", "cgf_sym", "mgf_jax", "cgf_jax")

    def __init__(self, posterior):
        base, order, rate = posterior.prior, posterior.a, posterior.b
        log_norm = posterior.log_abs
        if isinstance(base, _PosteriorPrior):
            order = order + base._order
            rate = rate + base._rate
            log_norm = log_norm + base._log_norm
            base = base._base

        # Not the posterior itself, which would keep every earlier one alive.
        self._has_expression = posterior._deriv_is_symbolic
        self._simplify = posterior.simplify
        self._int_tol = posterior._deriv_kwargs.get("int_tol", 1e-12)
        self._base = base
        self._order = order
        self._rate = rate
        self._log_norm = log_norm

        super().__init__(
            name="posterior_prior",
            params=posterior.params,
            # exp(-rate * theta) makes every moment finite.
            max_finite_moment=(
                float("inf") if rate > 0 else base.max_finite_moment - order
            ),
            mgf_finite_below=base.mgf_finite_below + rate,
            support=base.support,
            breakpoints=base.breakpoints,
            mgf=lambda t_val: np.exp(self._log_mgf(t_val)),
            cgf=self._log_mgf,
            pdf_func=lambda theta_val: np.exp(self._logpdf(theta_val)),
            logpdf_func=self._logpdf,
        )
        # `MGFPrior.__init__` set these to None, which would hide the properties.
        for field in self._ON_REQUEST:
            del self.__dict__[field]

        if base.has_iMGF():
            self.logimgf = self._log_mgf
            self.imgf = lambda t_val, u_val: np.exp(self._log_mgf(t_val, u_val))
            self.imgf_jax = self.logimgf_jax = self._no_jax

    def __repr__(self):
        # The one a dataclass writes would read, and so build, every field.
        return (
            f"_PosteriorPrior(prior={self._base.name!r}, params={self.params!r}, "
            f"order={self._order!r}, rate={self._rate!r})"
        )

    def as_MGFPrior(self):
        """Return this prior, which is compiled when it is built."""
        return self

    def _mgf_source(self, t_val):
        return self._base, t_val - self._rate

    def _logpdf(self, theta_val):
        """``log p(theta | y)``, elementwise."""
        return _posterior_log_density(
            self._base, self._order, self._rate, self._log_norm, theta_val
        )[()]

    def _log_mgf(self, t_val, u_val=None):
        """``log E[exp(t * theta); theta <= u]`` under the posterior."""
        log_abs, _ = mgfDerivative(
            order=self._order,
            prior=self._base,
            t=np.asarray(t_val, dtype=float)[()] - self._rate,
            u=u_val,
            complete=u_val is None,
        )
        return log_abs - self._log_norm

    @staticmethod
    def _no_jax(*_):
        raise NotImplementedError(
            "The MGF of this posterior has no JAX implementation. Use method='auto' "
            "or method='expectation'."
        )

    def _mgf_symbols(self):
        return {t} if self._has_expression else None

    def _normalised_derivative(self, complete):
        """The symbolic (incomplete) MGF, or `None` if the base prior has none."""
        if not self._has_expression:
            return None
        derivative = mgfDerivative(
            order=self._order,
            prior=self._base,
            method="symbolic",
            t=None,
            simplify=self._simplify,
            complete=complete,
            log=False,
            int_tol=self._int_tol,
        )
        return derivative.subs(t, t - self._rate) * sp.exp(-self._log_norm)

    @functools.cached_property
    def mgf_sym(self):
        return self._normalised_derivative(complete=True)

    @functools.cached_property
    def pdf_sym(self):
        if not self._has_expression:
            return None
        return (
            self._base.pdf_sym
            * theta**self._order
            * sp.exp(-self._rate * theta)
            * sp.exp(-self._log_norm)
        )

    @functools.cached_property
    def cgf_sym(self):
        return None if self.mgf_sym is None else sp.log(self.mgf_sym)

    def _compiled_for_jax(self, expression):
        # JAX has no generalised exponential integral.
        if expression is None or expression.has(sp.expint, Expint):
            return self._no_jax
        return sp.lambdify(t, expression, modules="jax")

    @functools.cached_property
    def mgf_jax(self):
        return self._compiled_for_jax(self.mgf_sym)

    @functools.cached_property
    def cgf_jax(self):
        return self._compiled_for_jax(self.cgf_sym)

    @functools.cached_property
    def imgf_sym(self):
        return self._normalised_derivative(complete=False) if self.has_iMGF() else None

    @functools.cached_property
    def logimgf_sym(self):
        return None if self.imgf_sym is None else sp.log(self.imgf_sym)

    def has_iMGF(self) -> bool:
        return self._base.has_iMGF()


# ============================================================
# Core class
# ============================================================
# The `Attributes` section below is the only documentation these seven have:
# they are assigned in `__init__` with no class-level declaration, so autodoc
# cannot see them and `:members:` does not emit them. Sections listing names
# autodoc CAN see are a different matter -- napoleon turns `Attributes` and
# `Methods` into `.. attribute::` and `.. method::` directives, so such a name
# is registered twice and Sphinx warns. Methods and properties are documented
# by their own docstrings for that reason; do not add a summary table back.
class MGFDerivative:
    """
    Posterior quantities derived via MGF marginalisation.

    This class encapsulates model evidence and various posterior quantities
    obtained from a prior (a `MGFPrior` object) and a likelihood from the
    MGF-marginalisable family. It computes the posterior normalising constant
    (evidence) and provides methods for density, CDF, quantiles, moments, MGF,
    and predictive inference.

    The core computation is based on fractional derivatives of the prior
    moment-generating function (MGF), evaluated at `t = -b`. The class stores
    the normalising constant as a number, on the log scale, or as a symbolic
    expression when the prior has free hyperparameters.

    Parameters
    ----------
    prior : MGFPrior
        The prior on `theta`.
    data : array-like
        Observations, one-dimensional.
    likelihood : str, optional
        Name of the likelihood, a key of `LIKELIHOOD_REGISTRY`.
    method : str, optional
        Derivative backend, passed to
        :func:`~jumufraktiv.derivativeDispatch.mgfDerivative`.
    simplify : bool, optional
        Whether to simplify symbolic expressions.
    log : bool, optional
        Whether `evidence` returns `log p(y)` (the default) or `p(y)`. The other
        methods have a `log` argument of their own.
    **kwargs
        Known parameters of the likelihood, such as `scale` for Poisson, and
        options of the derivative backend, such as `tol`.

    Attributes
    ----------
    a : float
        Order of differentiation. Together with `b` this forms the pair
        `(a, b)`, which is jointly minimal sufficient for `theta`. In general both are
        needed. For each built-in likelihood one of them is fixed by the sample size
        and the known parameters.
    b : float
        Evaluation point, entering as `t = -b`. See `a`.
    log_c : float
        Log-normalising constant from the likelihood.
    log : bool
        Whether `evidence` returns a logarithm.
    log_abs : float or None
        `log D^a M(-b)`, or `None` if it is symbolic.
    value : float or None
        `D^a M(-b)`, or `None` if it is symbolic or `log` is True.
    prior : MGFPrior
        The prior object used.
    method : str
        Derivative backend method.
    simplify : bool
        Whether to simplify symbolic expressions.
    parameter_scale : float or numpy.ndarray
        Known positive multiple of `theta` that is each observation's own
        parameter: observation `i` has the likelihood evaluated at
        `parameter_scale[i] * theta`. A scalar applies to every observation.
        In a regression this carries the covariates and exposures, for example
        `E_i * exp(x_i @ beta)` for Poisson counts with a log link. Default 1.

    Notes
    -----
    The class supports both symbolic and numeric evaluation, following the
    **symbol-numeric principle**: the return type of methods depends on
    whether free symbols remain. Numeric methods are vectorised for array
    inputs (tuple-vectorisation for `(t, u)` pairs).

    Examples
    --------
    >>> from jumufraktiv.MGFPrior_class import MGFPrior
    >>> from jumufraktiv.MGFDerivative_class import MGFDerivative
    >>> prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 3.0})
    >>> deriv = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson", scale=1.0)
    >>> print(f"{deriv.evidence():.6f}")               # log marginal likelihood
    -6.096596

    >>> # The Gamma prior is conjugate to the Poisson likelihood, so this
    >>> # posterior is exactly Gamma(8, 6).
    >>> print(f"{deriv.post_cdf(1.0, log=False):.6f}")
    0.256020

    >>> # Three counts whose rates are 0.5, 1 and 2 times a shared theta. The
    >>> # posterior is Gamma(2 + 6, 3 + 3.5), with mean 8 / 6.5.
    >>> scaled = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson",
    ...                        parameter_scale=[0.5, 1.0, 2.0])
    >>> print(f"{scaled.post_raw_moment(1, log=False):.6f}")
    1.230769
    """

    def __init__(
        self,
        prior,  # MGFPrior object ONLY
        data,
        likelihood="poisson",
        method="auto",
        simplify=False,
        log=True,
        parameter_scale=1.0,
        **kwargs,
    ):
        """
        prior must be a MGFPrior instance.
        """
        # ----------------------------------------------------
        # PRIOR HANDLING
        # ----------------------------------------------------
        if not isinstance(prior, MGFPrior):
            raise TypeError("prior must be a MGFPrior object")

        self.prior = prior
        self.params = prior.params

        # ----------------------------------------------------
        # LIKELIHOOD
        # ----------------------------------------------------
        self.likelihood = likelihood.lower()
        self.data = data
        self.method = method
        self.simplify = simplify
        self.log = log

        if self.likelihood not in LIKELIHOOD_REGISTRY:
            raise ValueError(f"Unknown likelihood: {likelihood}")

        self.ready_func, self.c_func, self.each_func = LIKELIHOOD_REGISTRY[
            self.likelihood
        ]

        # ----------------------------------------------------
        # Separate kwargs for ready vs derivative
        # ----------------------------------------------------
        self._ready_kwargs, self._deriv_kwargs = _split_kwargs(
            kwargs, self.ready_func, self.likelihood
        )

        # ----------------------------------------------------
        # Sufficient statistics
        # ----------------------------------------------------
        # An update reads these again, so an array is not shared with the caller.
        for name, value in self._ready_kwargs.items():
            if isinstance(value, np.ndarray):
                self._ready_kwargs[name] = value.copy()
        self.parameter_scale = _checked_parameter_scale(parameter_scale)
        stats = self._likelihood_statistics(
            data, self.parameter_scale, self._ready_kwargs
        )
        self.a = stats["a"]
        self.b = stats["b"]
        self.log_c = stats["log_c"]

        # The posterior is evaluated at t = -b. When b == 0 that is the origin,
        # where D^a M(0) = E[Theta^a] and the moment must exist. Checked here
        # rather than only in mgfDerivative because _build_derivative passes
        # t=None, so the dispatcher never sees the concrete evaluation point.
        if self.b == 0:
            check_integral_exists(self.a, 0.0, np.inf, self.prior)

        # ----------------------------------------------------
        # Build derivative representation
        # ----------------------------------------------------
        self._build_derivative()

        # ----------------------------------------------------
        # Evaluate derivative at posterior point t=-b
        # ----------------------------------------------------
        self._store_result(self._evaluate_derivative(-self.b))

    # ========================================================
    # CORE COMPUTATION
    # ========================================================
    def _likelihood_arguments(self, **overrides):
        """The likelihood's known parameters, with any caller overrides applied.

        The parameters a likelihood needs -- ``mean`` for normal, ``shape`` for
        gamma, ``rho`` for weibull -- are supplied once at construction and
        stored in ``_ready_kwargs``. Anything that later calls ``ready_func`` or
        ``each_func`` needs them again, because those functions take them as
        required positional arguments.

        An override replaces the stored value for this call only, so the
        predictive can be evaluated under a different known parameter than the
        posterior was built with -- a new observation from a different Weibull
        shape, say.

        Raises
        ------
        TypeError
            For an override the likelihood does not accept, with the same "did
            you mean" suggestion the constructor gives.
        ValueError
            If a stored parameter holds one value per observation and there is
            no override. Its values belong to the observations the posterior
            was built from, not to new ones.
        """
        # Validated here rather than in `post_predictive` because this is the
        # funnel: the vectorised path and the symbolic scalar path both call
        # it, so one check covers both.
        accepted = _likelihood_kwargs(self.ready_func)
        unknown = set(overrides) - accepted
        if unknown:
            raise TypeError(
                _unknown_kwargs_message(
                    unknown,
                    accepted,
                    self.likelihood,
                    "post_predictive",
                    derivative_options=frozenset(),
                )
            )

        merged = dict(self._ready_kwargs)
        merged.update(overrides)
        per_observation = [
            name
            for name, value in self._ready_kwargs.items()
            if name not in overrides and np.ndim(value) > 0
        ]
        if per_observation:
            raise ValueError(
                f"{', '.join(per_observation)} was given as one value per "
                "observation, and those values belong to the original data. "
                "Pass the values for the new observations."
            )
        return merged

    def _likelihood_statistics(
        self,
        data,
        parameter_scale: float | np.ndarray,
        known: dict,
        aggregate: bool = True,
    ) -> dict:
        """The statistics `a`, `b` and `log_c` of `data` as functions of `theta`.

        Substituting `s_i * theta` for the likelihood's own parameter gives

            c_i (s_i theta)^{a_i} e^{-b_i s_i theta}
                = (c_i s_i^{a_i}) theta^{a_i} e^{-(s_i b_i) theta},

        so the scale leaves the order alone, multiplies the evaluation point,
        and moves a factor into the constant. The three values are totals when
        `aggregate` is true, and arrays with one entry per observation if not.
        """
        # A scale of exactly 1 goes straight to the likelihood module, so a
        # model without a scale is computed as it would be without this method.
        if np.ndim(parameter_scale) == 0 and parameter_scale == 1.0:
            return (self.ready_func if aggregate else self.each_func)(data, **known)

        each = self.each_func(data, **known)
        a, b = np.asarray(each["a"], dtype=float), np.asarray(each["b"], dtype=float)
        _check_scale_length(parameter_scale, a.size)
        stats = {
            "a": a,
            "b": b * parameter_scale,
            "log_c": each["log_c"] + a * np.log(parameter_scale),
        }
        if aggregate:
            return {name: float(np.sum(value)) for name, value in stats.items()}
        return stats

    def _scale_for_new_data(self, parameter_scale) -> float | np.ndarray:
        """The scale of new observations: as given, else the stored scalar.

        A stored array has one entry per *old* observation and says nothing
        about a new one, so it is never reused. Falling back to 1 there would
        return a number for a different covariate profile without saying so.
        """
        if parameter_scale is not None:
            return _checked_parameter_scale(parameter_scale)
        if np.ndim(self.parameter_scale) == 0:
            return self.parameter_scale
        raise ValueError(
            "this posterior was built with one parameter_scale per observation, "
            "so the scale of a new observation is not determined by it. Pass "
            "parameter_scale= for the new data."
        )

    def _build_derivative(self):
        """
        Decide whether ``D^a M(t)`` is held as an expression in `t`.

        Only the ``symbolic`` backend can produce one: it differentiates the
        prior's MGF, and later methods substitute into the result as often as
        they like. Every numeric backend integrates at a particular `t`, and is
        called through `_deriv_numeric` once a point is known.

        Notes
        -----
        Which case applies is asked of `resolve_backend`, so this method does
        not need to know the backend matrix — that stays in the dispatch layer,
        as the layer rule requires. The exception is ``method="auto"`` with a
        prior that has no symbolic MGF: there is nothing to differentiate, and
        the expectation route needs only the density.

        Under ``method="auto"`` the expression is built when `_deriv` is first
        read, because the cost of differentiating grows with the order and a
        numeric evaluation point does not use the result.
        """
        _, resolved_method, _ = resolve_backend(
            self.a,
            self.method,
            self._deriv_kwargs.get("integer_method", "symbolic"),
            self._deriv_kwargs.get("int_tol", 1e-12),
        )

        automatic = self.method.lower() == "auto"
        mgf_symbols = self.prior._mgf_symbols()

        # Whether the derivative can be had as an expression in `t`.
        self._deriv_is_symbolic = resolved_method == "symbolic" and not (
            automatic and mgf_symbols is None
        )

        # Whether substituting a number for `t` into that expression leaves a
        # number. False when the prior's hyperparameters are unbound.
        self._deriv_is_bound = self._deriv_is_symbolic and (
            (automatic and mgf_symbols == {t}) or self._deriv.free_symbols <= {t}
        )

    @functools.cached_property
    def _deriv(self):
        """``D^a M(t)`` as an expression in `t`, or a function of `t` without one."""
        if not self._deriv_is_symbolic:
            return self._deriv_numeric
        return mgfDerivative(
            order=self.a,
            prior=self.prior,
            method=self.method,
            t=None,
            u=None,
            simplify=self.simplify,
            complete=True,
            log=False,
            **self._deriv_kwargs,
        )

    def _deriv_numeric(self, t_value, u=None, complete=True):
        """``(log_abs, sign)`` of ``D^a M``, by the backend `method` selects."""
        return mgfDerivative(
            order=self.a,
            prior=self.prior,
            method=self.method,
            t=t_value,
            u=u,
            simplify=self.simplify,
            complete=complete,
            log=True,
            **self._deriv_kwargs,
        )

    def _evaluate_derivative(self, t_value):
        """Evaluate the derivative at a number `t_value`.

        Notes
        -----
        A numeric answer is asked of the backend, also when the derivative is
        held as an expression. ``method="auto"`` then integrates the density,
        which cannot cancel, where substituting into the differentiated MGF
        cancels through as many digits as the prior's CGF alternates: for
        Uniform(0.5, 2) with Poisson data summing to 27 the two differ by 5.4e-7
        relative, and by 60 the substituted value is negative.

        With an unbound hyperparameter no numeric backend can answer, so the
        point is substituted into the expression.
        """
        if self._deriv_is_bound or not self._deriv_is_symbolic:
            return self._deriv_numeric(t_value)

        val = self._deriv.subs(t, t_value)
        if val.free_symbols:
            return val
        val = val.evalf()
        if val == 0:
            return -float("inf"), 1
        if not val.is_finite:
            return float("nan"), 1
        # SymPy's exponent range is far wider than float64's, so the logarithm is
        # taken before the conversion.
        return float(sp.log(abs(val))), 1 if val > 0 else -1

    def _mgf_over_first_prior(self):
        """The posterior MGF as a derivative of a prior's MGF.

        Returns
        -------
        tuple
            ``(order, prior, rate, log_norm)``: the MGF at `r` is the derivative
            of that order at ``r - rate``, over ``exp(log_norm)`` and the
            evidence.

        Notes
        -----
        After an update the default route goes back to the first prior. The two
        agree, except at the end of the domain of a heavy-tailed prior, where
        the MGF exists if a moment of the first prior does.
        """
        prior = self.prior
        if isinstance(prior, _PosteriorPrior) and self.method.lower() in {
            "auto",
            "expectation",
        }:
            return (
                self.a + prior._order,
                prior._base,
                self.b + prior._rate,
                prior._log_norm,
            )
        return self.a, prior, self.b, 0.0

    def _check_mgf_converges(self, r_values) -> None:
        """Refuse an `r` at which the posterior MGF does not exist.

        The posterior MGF evaluates the prior at `t = r - b`, so it inherits
        the prior's convergence bound shifted by `b`. Past that bound the
        integral `E[e^{r theta}]` diverges and there is no value to return.

        Raises
        ------
        ValueError
            If any `r` puts the evaluation point above the prior's
            `mgf_finite_below`.

        Notes
        -----
        This has to be a guard rather than something the arithmetic discovers,
        because an analytic MGF evaluated outside its domain returns the value
        of the *formula*: a Gamma(8, 6) posterior's MGF is `(6/(6-r))**8`, and
        the even power makes that positive and plausible for every `r > 6` --
        `25.63` at `r = 10`, `2.76e-10` at `r = 100`, where the answer is
        infinite in both cases.
        """
        order, prior, rate, _ = self._mgf_over_first_prior()
        bound = float(getattr(prior, "mgf_finite_below", np.inf))
        if np.isinf(bound):
            return

        points = np.asarray(r_values, dtype=float) - float(rate)

        # Strictly past the bound is always divergent. The bound itself is
        # divergent too, except at the origin, which has its own guard: there
        # `D^a M(0) = E[Theta^a]` and admissibility depends on the ORDER as well
        # as the prior, which is what `max_finite_moment` decides. Refusing
        # `t = 0` here would pre-empt that and reject orders it admits.
        outside = points > bound if bound == 0.0 else points >= bound
        if not np.any(outside):
            self._check_mgf_moment_at_origin(points, order, prior, rate)
            return

        offending = np.asarray(r_values, dtype=float)[outside]
        largest_r = float(bound) + float(rate)
        raise ValueError(
            f"the posterior MGF does not exist at r = "
            f"{', '.join(f'{value:g}' for value in np.atleast_1d(offending)[:4])}"
            f"{' ...' if offending.size > 4 else ''}. It evaluates the prior's "
            f"MGF at t = r - b with b = {float(rate):g}, and this prior's MGF "
            f"is finite only for t < {bound:g}, so E[exp(r*theta)] diverges "
            f"for r above {largest_r:g}."
        )

    def _check_mgf_moment_at_origin(self, points, order, prior, rate) -> None:
        """Refuse `r = b`, the origin, when the raw moment there diverges.

        At `t = r - b = 0` the exponential is 1 and the numerator reduces to
        `E[Theta^a]`, so the posterior MGF exists there only if that moment
        does. This is the same admissibility question `max_finite_moment`
        answers for the evidence, and it depends on the ORDER as well as the
        prior: `a = 6` against Pareto(alpha=2) diverges, `a = 1` does not.

        Raises
        ------
        ValueError
            If any point is the origin and `a >= prior.max_finite_moment`.
        """
        limit = float(getattr(prior, "max_finite_moment", np.inf))
        if np.isinf(limit):
            return
        if not np.any(np.asarray(points, dtype=float) == 0.0):
            return

        if order < limit:
            return

        raise ValueError(
            f"the posterior MGF does not exist at r = b = {float(rate):g}. "
            f"There t = r - b = 0, the exponential is 1, and the value reduces "
            f"to the raw moment E[Theta^{order:g}] -- which diverges, because "
            f"this prior has finite moments only below order {limit:g}."
        )

    # ========================================================
    # RESULT STORAGE
    # ========================================================
    def _store_result(self, result):
        """
        Store the result of evaluating the derivative at t = -b.

        The derivative at -b is the normalising constant of the posterior. A
        numeric one is held on the log scale whatever `self.log` says, because
        it leaves the range of float64 long before the evidence does: `log`
        decides only what `evidence` returns.

        Raises
        ------
        ValueError
            If the constant is negative, zero, infinite or undefined. It is
            `E[Theta^a exp(-b Theta)]`, so none of these is an answer.
        """
        # ----------------------------------------------------
        # Symbolic state
        # ----------------------------------------------------
        if isinstance(result, sp.Expr):
            self._result_expr = result
            self._is_symbolic = True
            self.log_abs = None
            self._sign = None
            self.value = None
            return

        # ----------------------------------------------------
        # Numeric state
        # ----------------------------------------------------
        self._result_expr = None
        self._is_symbolic = False

        log_abs, sign = result
        if sign == -1:
            raise ValueError(
                "Derivative at t=-b is negative. "
                "This suggests a numerical issue or invalid likelihood/prior. "
                "Posterior density cannot be negative."
            )
        if not np.isfinite(log_abs):
            raise ValueError(
                f"The normalising constant D^a M(t) at t = {-float(self.b):g} came "
                f"out with logarithm {float(log_abs)}, but it is positive and "
                "finite for a proper posterior. Check the prior's "
                "hyperparameters, or use method='auto'."
            )
        self.log_abs = float(log_abs)
        self._sign = 1
        with np.errstate(over="ignore", under="ignore"):
            self.value = None if self.log else float(np.exp(self.log_abs))

    @property
    def is_symbolic(self) -> bool:
        """
        Whether the normalising constant is held as a symbolic expression.

        `True` when free symbols remain — which happens on the `symbolic`
        backend before an evaluation point is supplied — and `False` when it
        is a number. This is the flag the symbol-numeric principle turns on:
        methods that manipulate the derivative algebraically branch on it.
        """
        return self._is_symbolic

    @property
    def value_numeric(self) -> float:
        """
        The normalising constant `D^a M(-b)` as an ordinary (non-log) number.

        Returns
        -------
        float
            `exp(log_abs)`, which overflows to `inf` or underflows to 0 for large
            data. This is the evidence without the factor `c(y)`.

        Raises
        ------
        ValueError
            If the normalising constant is symbolic, in which case there is no
            number to return. Test `is_symbolic` first.
        """
        if self._is_symbolic:
            raise ValueError("Result is symbolic")

        with np.errstate(over="ignore", under="ignore"):
            return float(np.exp(self.log_abs))

    @property
    def prior_has_iMGF(self) -> bool:
        """
        Whether the prior supplies an incomplete MGF (iMGF).

        `post_cdf` needs `M(t, u) = int_{-inf}^{u} e^{tx} p(x) dx`, and
        `post_quantile`, `post_interval` and `post_sample` are all built on
        the CDF — so a prior without an iMGF loses four methods at once. The
        registry priors supply one; a prior built by hand has none.
        """
        return self.prior.has_iMGF()

    # ========================================================
    # EVIDENCE
    # ========================================================
    def evidence(self):
        """
        Return the marginal likelihood (evidence) of the model.

        The marginal likelihood is the normalising constant of the posterior
        distribution, i.e., p(y) = ∫ p(y|θ) p(θ) dθ.

        Returns
        -------
        sympy.Expr or float
            `log p(y)` when `self.log` is True and `p(y)` when it is False. A
            symbolic posterior returns a SymPy expression for `p(y)` itself,
            whatever `self.log` is.

        Raises
        ------
        ValueError
            At construction, if the derivative at `t = -b` came out negative or
            not finite.

        Notes
        -----
        The evidence is computed as::

            evidence = c_func() * D^a M(t) |_{t=-b}

        where `c_func` is the sampling distribution's normalising constant.

        No sign accompanies the logarithm, because the evidence cannot be
        negative: `p(y) = c(y) D^a M(-b)`, `c(y) > 0`, and
        `D^a M(t) = E[Theta^a e^{t Theta}] > 0` because `Theta` is positive.
        A negative value therefore means the computation
        failed rather than that the quantity is signed, and the constructor
        rejects it outright rather than returning a flag for the caller to
        notice.

        `post_central_moment` is the one method here that does return
        `(log_abs, sign)`, because an odd central moment genuinely can be
        negative.

        Examples
        --------
        >>> print(f"{deriv.evidence():.6f}")           # log p(y), the default
        -6.096596

        >>> # With `log=False` at construction the same call returns p(y).
        >>> plain = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson",
        ...                       scale=1.0, log=False)
        >>> print(f"{plain.evidence():.6e}")
        2.250514e-03
        """

        if self._is_symbolic:
            # `sp.exp(self.log_c)`, not `self.c_func()`.
            #
            # `c_func()` returns the sampling distribution's normalising constant as a
            # general formula -- for Poisson,
            # `Product(s[i]**y[i]/factorial(y[i]), (i, 1, n))` -- written over
            # indexed symbols that are never bound to this object's data, so it
            # would leave the symbolic evidence carrying free `n`, `s` and `y`
            # and an unevaluated `Product` that no substitution available to
            # the caller can resolve.
            #
            # `log_c` is the same constant already evaluated on the actual data
            # by the likelihood's `ready` function, so this returns an
            # expression whose only free symbols are the prior's
            # hyperparameters -- which the caller can substitute -- and both
            # branches take the constant from the same place.
            return sp.exp(self.log_c) * self._result_expr

        # The two factors can leave the range of float64 while their product
        # does not, so they are combined before exponentiating.
        log_evidence = self.log_c + self.log_abs
        return log_evidence if self.log else float(np.exp(log_evidence))

    # ========================================================
    # SHARED BY THE POSTERIOR QUANTITIES
    # ========================================================
    def _log_normaliser(self):
        """``log D^a M(-b)`` as an expression, for the symbolic results."""
        if self._is_symbolic:
            return sp.log(self._result_expr)
        return sp.Float(self.log_abs)

    def _with_known_parameters(self, expr):
        """Substitute the hyperparameters whose values the prior holds."""
        return substitute_params(expr, self.params)

    def _log_ratio(self, derivative, quantity):
        """Log of a derivative ``(log_abs, sign)`` over the normalising constant."""
        # A backend may return JAX arrays, which cannot be assigned into.
        log_abs, sign = (np.asarray(part, dtype=float) for part in derivative)
        if np.any(sign < 0) or np.any(np.isnan(log_abs)):
            raise RuntimeError(
                f"Posterior {quantity} became negative or undefined -- numerical "
                "issue. Use method='auto'."
            )
        return log_abs - self.log_abs

    def _require_iMGF(self):
        """Refuse a prior without an incomplete MGF, on which the CDF is built."""
        if not self.prior.has_iMGF():
            raise RuntimeError("Prior does not support incomplete MGF (iMGF).")

    @functools.cached_property
    def _posterior_table(self):
        """The posterior density tabulated over its mass, for a numeric posterior."""
        return PosteriorTable(self.prior, self.a, -self.b)

    # ========================================================
    # POSTERIOR DENSITY
    # ========================================================

    def post_density(self, theta_val=None, log=True):
        """
        Compute the posterior density (or log-density) at given θ.

        This method respects the **symbol-numeric principle**: the return type
        depends only on whether unresolved symbols remain, not on the path taken.

        - If `theta_val` is a SymPy symbol (canonically
          :data:`jumufraktiv.symbols.theta`) or an expression containing one, or
          if the prior has free hyperparameters, a symbolic expression is
          returned.

        - If `theta_val` is numeric (scalar or array), the expression is evaluated
          numerically, respecting vectorisation.

        Parameters
        ----------
        theta_val : scalar, array-like, or sympy Symbol, optional
            Evaluation point(s). If array-like, must be convertible to a NumPy array.
            The density is 0 outside `(0, inf)`. NaN is refused.
            If a SymPy Symbol, the canonical symbol :data:`jumufraktiv.symbols.theta`
            is typically used.
        log : bool, optional
            If True, return the log-density; otherwise the ordinary density.

        Returns
        -------
        scalar, np.ndarray, or sympy.Expr
            - Scalar float for scalar numeric input.
            - NumPy array for array-like input.
            - SymPy expression if symbolic evaluation is requested or free
              symbols remain.

        Notes
        -----
        The posterior density is computed as::

            p(θ | y) = p(θ) * θ^a * exp(-b θ) / D^a M(t) |_{t=-b}

        where `D^a M` is the fractional derivative of the prior MGF.

        With free hyperparameters, a scalar `theta_val` gives an expression and
        an array raises.

        Examples
        --------
        >>> # Numeric evaluation at a single point
        >>> print(f"{deriv.post_density(0.2, log=False):.6e}")
        1.284802e-03

        >>> # Vectorised evaluation on a grid
        >>> log_dens = deriv.post_density(np.array([0.5, 1.0, 2.0]))
        >>> log_dens.shape
        (3,)
        >>> print(f"{log_dens[1]:.6f}")
        -0.191086

        >>> # Symbolic evaluation using the canonical symbol
        >>> from jumufraktiv.symbols import theta
        >>> expr = deriv.post_density(theta, log=False)
        >>> isinstance(expr, sp.Expr)
        True
        >>> print(f"{float(expr.subs(theta, 1.0)):.6f}")  # exp(-0.191086)
        0.826062
        """
        # ---- Symbolic path ----
        symbolic_theta = isinstance(theta_val, sp.Basic) and bool(
            theta_val.free_symbols
        )
        if (
            self._is_symbolic
            or symbolic_theta
            or (self._deriv_is_symbolic and theta_val is None)
        ):
            if np.ndim(theta_val) > 0:
                raise RuntimeError(
                    "Cannot evaluate the density for an array `theta_val` because "
                    "hyperparameters are symbolic. Use numeric hyperparameters, or "
                    "a scalar `theta_val`."
                )
            try:
                pdf_sym = self.prior.pdf_sym
                if pdf_sym is None:
                    raise ValueError("No symbolic PDF available for this prior.")
                if callable(pdf_sym):
                    pdf_sym = pdf_sym()
                if not isinstance(pdf_sym, sp.Expr):
                    raise TypeError("pdf_sym must be a SymPy expression.")

                log_post = self._with_known_parameters(
                    sp.log(pdf_sym)
                    + self.a * sp.log(theta)
                    - self.b * theta
                    - self._log_normaliser()
                )
                # The prior's density is written in the canonical symbol, so the
                # caller's point goes in once the expression is complete.
                if theta_val is not None:
                    log_post = log_post.subs(theta, theta_val)
                if not log_post.free_symbols:
                    log_post = float(log_post)
                    return log_post if log else float(np.exp(log_post))
                return log_post if log else sp.exp(log_post)

            except _DELIBERATE_REFUSALS:
                raise
            except Exception as e:
                raise RuntimeError(
                    f"Symbolic posterior density computation failed: {e}"
                ) from e

        # ---- Numeric path (vectorized) ----
        if theta_val is None:
            raise ValueError("For numeric evaluation, theta must be provided.")

        theta_arr = np.asarray(theta_val, dtype=float)
        scalar_input = theta_arr.ndim == 0
        theta_arr = np.atleast_1d(theta_arr)
        if np.any(np.isnan(theta_arr)):
            raise ValueError("theta_val contains NaN.")

        log_post = _posterior_log_density(
            self.prior, self.a, self.b, self.log_abs, theta_arr
        )

        # Check numerical validity of log-posterior
        if np.any(np.isnan(log_post)):
            raise ValueError("NaN encountered in log-posterior.")
        if np.any(np.isposinf(log_post)):
            raise ValueError("+Inf encountered in log-posterior.")

        result = log_post if log else np.exp(log_post)
        return float(result[0]) if scalar_input else result

    # ========================================================
    # POSTERIOR CUMULATIVE DENSITY
    # ========================================================
    def post_cdf(self, u_val=None, log=True):
        """
        Compute the posterior CDF F(Θ ≤ u | y) (or log-CDF) at threshold(s) u.

        This method respects the **symbol-numeric principle**: the return type
        depends only on whether unresolved symbols remain.

        - If `u_val` is a SymPy symbol (canonically :data:`jumufraktiv.symbols.u`)
          or an expression containing one, a symbolic expression is returned.
          This needs a closed form of the incomplete-MGF derivative, so some
          priors refuse a fractional order.

        - If `u_val` is numeric (scalar or array), the CDF is evaluated numerically,
          supporting tuple-vectorisation: the evaluation point is the pair `(t, u)`,
          where `t = -self.b` is fixed and `u` is broadcast to match the input.

        Parameters
        ----------
        u_val : scalar, array-like, or sympy Symbol, optional
            Upper limit(s) for the CDF. If array-like, returns an array of CDFs.
            The CDF is 0 at and below 0. NaN is refused.
            If a SymPy symbol, the canonical symbol :data:`jumufraktiv.symbols.u`
            is typically used.
        log : bool, optional
            If True, return the log-CDF; otherwise the ordinary CDF.

        Returns
        -------
        scalar, np.ndarray, or sympy.Expr
            - Scalar float for scalar numeric input.
            - NumPy array for array-like input.
            - SymPy expression if symbolic evaluation is requested or free
              symbols remain.

        Raises
        ------
        RuntimeError
            If the prior does not support the incomplete MGF (iMGF) or if the
            CDF comes out negative or above 1 (indicating a numerical issue).
        ValueError
            If `u_val` contains NaN, or if hyperparameters are still free.

        Notes
        -----
        The posterior CDF is computed as::

            F(u | y) = D^a M_inc(t; u) / D^a M(t) |_{t=-b}

        where `M_inc` is the incomplete MGF of the prior.

        With `method='auto'` the numerator is an integral of a positive function,
        and the log-CDF is accurate far into the lower tail. An explicit
        `'symbolic'`, `'bell'` or `'jax'` differentiates `M_inc`, whose terms
        cancel there. For the Gamma(8, 6) posterior of the examples the log-CDF
        from `'symbolic'` is off by 1e-8 at `u = 0.05`, by 8e-5 at `u = 0.01` and
        by 19 at `u = 1e-4`. Use `'auto'` for the lower tail.

        Examples
        --------
        >>> # Numeric evaluation at a single threshold
        >>> print(f"{deriv.post_cdf(1.0, log=False):.6f}")
        0.256020

        >>> # Tuple-vectorisation: `t = -b` stays fixed, `u` broadcasts.
        >>> log_cdf = deriv.post_cdf(np.array([0.5, 1.0, 2.0]))
        >>> log_cdf.shape
        (3,)
        >>> print(f"{log_cdf[1]:.6f}")
        -1.362499

        >>> # The log scale is the default, and keeps its precision in the
        >>> # lower tail, where the CDF itself is a very small number.
        >>> print(f"{deriv.post_cdf(0.05):.4f}")
        -20.5026
        """
        # ---- Ensure iMGF support ----
        self._require_iMGF()

        # ---- Symbolic path ----
        #
        # Deliberately not wrapped in `except Exception`: a failure inside
        # SymPy must reach the caller with its own message and traceback,
        # rather than as a generic "symbolic CDF computation failed".
        symbolic_u = isinstance(u_val, sp.Basic) and bool(u_val.free_symbols)
        if self._is_symbolic or symbolic_u:
            # Build symbolic derivative of incomplete MGF once
            num_expr = mgfDerivative(
                order=self.a,
                prior=self.prior,
                method="symbolic",
                t=None,
                simplify=self.simplify,
                complete=False,
                log=False,
                **self._deriv_kwargs,
            )
            # Evaluate at t = -b (fixed)
            num_expr = num_expr.subs(t, -self.b)
            log_cdf_expr = self._with_known_parameters(
                sp.log(num_expr) - self._log_normaliser()
            )

            # Determine if u_val is symbolic or numeric
            if symbolic_u:
                log_cdf_expr = log_cdf_expr.subs(u, u_val)
            if symbolic_u or u_val is None:
                return log_cdf_expr if log else sp.exp(log_cdf_expr)

            # Numeric u: vectorise evaluation
            orig_shape = np.shape(u_val)
            u_flat = np.asarray(u_val).ravel()

            def eval_u(uu):
                expr_i = log_cdf_expr.subs(u, uu).evalf()
                if expr_i.free_symbols:
                    raise ValueError(
                        "Symbolic expression still has free symbols after "
                        f"substituting u: {sorted(map(str, expr_i.free_symbols))}. "
                        "Supply the remaining hyperparameters through the prior's "
                        "`params` so the expression can be evaluated numerically."
                    )
                return float(expr_i)

            results = np.vectorize(eval_u)(u_flat).reshape(orig_shape)
            if not log:
                results = np.exp(results)
            return results.item() if np.ndim(results) == 0 else results

        # ---- Numeric path (vectorised with tuple-vectorisation) ----
        if u_val is None:
            raise ValueError("For numeric evaluation, u must be provided.")

        u_arr = np.asarray(u_val, dtype=float)
        if np.any(np.isnan(u_arr)):
            raise ValueError("u_val contains NaN.")

        # The CDF is 0 at and below the start of the support. An explicit method
        # differentiates a closed form of the incomplete MGF, which has no correct
        # digit within rounding of that point, so such `u` count as below it.
        lower = self.prior.support[0] if self.prior.support else 0.0
        if self.method.lower() not in {"auto", "expectation"}:
            lower *= 1.0 + 1e-13
        in_support = u_arr > lower
        log_ratio = np.full(u_arr.shape, -np.inf)
        if np.any(in_support):
            # A stand-in is evaluated wherever u is out of the support, and its
            # result discarded, so that the array stays one batched call.
            u_eval = np.where(in_support, u_arr, np.max(u_arr[in_support]))
            log_abs, sign = self._deriv_numeric(-self.b, u=u_eval, complete=False)
            log_ratio = self._log_ratio(
                (
                    np.where(in_support, log_abs, -np.inf),
                    np.where(in_support, sign, 1.0),
                ),
                "CDF",
            )
        # The slack covers the tolerance of the backends.
        if np.any(log_ratio > 1e-6):
            raise RuntimeError(
                f"Posterior CDF came out above 1 at u = "
                f"{np.ravel(u_arr)[np.argmax(log_ratio)]:g} with "
                f"method='{self.method}' -- numerical issue. Use method='auto'."
            )
        result = log_ratio if log else np.exp(log_ratio)
        return result if u_arr.ndim else float(result)

    # ========================================================
    # POSTERIOR PREDICTIVE
    # ========================================================
    def _post_predictive_symbolic(self, x, parameter_scale, log=True, **kwargs):
        """
        Compute the symbolic predictive density for one or more observations.

        Parameters
        ----------
        x : scalar or array-like
            New observation(s). An array gives the *joint* predictive, since
            the likelihood statistics aggregate over it.
        parameter_scale : float or numpy.ndarray
            Scale of the new observation(s), already resolved.
        log : bool, optional
            Return the log predictive if True.
        **kwargs
            The likelihood's known parameters, from `_likelihood_arguments`.
        """
        try:
            stats = self._likelihood_statistics(np.ravel(x), parameter_scale, kwargs)
            num = mgfDerivative(
                order=self.a + stats["a"],
                prior=self.prior,
                method="symbolic",
                t=-(self.b + stats["b"]),
                simplify=self.simplify,
                complete=True,
                log=True,
            )

            if isinstance(num, tuple):
                raise RuntimeError(
                    "Symbolic predictive unexpectedly received numeric derivative."
                )

            log_pred = self._with_known_parameters(
                stats["log_c"] + sp.log(num) - self._log_normaliser()
            )

            if log_pred.free_symbols:
                return log_pred if log else sp.exp(log_pred)
            return float(log_pred.evalf()) if log else float(sp.exp(log_pred).evalf())

        except _DELIBERATE_REFUSALS:
            raise
        except Exception as e:
            raise RuntimeError(f"Symbolic predictive computation failed: {e}") from e

    def post_predictive(
        self, new_data, log=True, individual=True, parameter_scale=None, **kwargs
    ):
        """
        Compute the posterior predictive density (or log-density) for new data.

        This method respects the **symbol-numeric principle**: the return type
        depends only on whether unresolved symbols remain. Symbols may come
        from the prior's hyperparameters, which give a symbolic expression for
        the predictive density, but not from `new_data` itself -- see Raises.

        The `individual` flag controls the aggregation:

        - `individual=True` (default): returns a density for each element of `new_data`
          (array or scalar).

        - `individual=False`: returns the joint density of all the new
          observations as a scalar. This is not the product of the individual
          densities, because the observations share the unknown parameter.

        Parameters
        ----------
        new_data : scalar or array-like
            New observation(s), numeric. If array-like, each element is treated
            separately.
        log : bool, optional
            If True, return log-density; otherwise ordinary density.
        individual : bool, optional
            If True (default), return the density of each new data point.
            If False, return the joint density of all of them.
        parameter_scale : float or array-like, optional
            Multiple of `theta` that is each new observation's parameter, a
            scalar or one value per element of `new_data`. Defaults to the
            posterior's own scale when that is a scalar, and is required when
            the posterior was built with one scale per observation.
        **kwargs : additional arguments passed to the likelihood's
            `ready_func` or `each_func`.
            For example, `scale` for Poisson or `shape` for Gamma. Those not
            given here keep the values used at construction. A parameter that
            was given there as one value per observation must be given again.

        Returns
        -------
        scalar, np.ndarray, or sympy.Expr
            - If `new_data` is a scalar, or `individual` is False: a Python
              float, or a SymPy expression when the prior has free
              hyperparameters.

            - If `new_data` is array-like and `individual` is True: a NumPy
              array of the same length, or a list of expressions in the
              symbolic case.

        Raises
        ------
        NotImplementedError
            If `new_data` is a `sympy.Symbol`. The predictive density
            differentiates the posterior MGF `a(y_new)` times, so a symbolic
            observation gives a symbolic differentiation order, which SymPy
            cannot use. This is an (undesired) property of the construction
            rather than a gap in one backend, so no `method` avoids it.
        ValueError
            If a known parameter was given at construction as one value per
            observation and is not given again.
        RuntimeError
            If a density comes out negative or undefined, which is a numerical
            failure of the chosen `method`.
        ValueError
            If the posterior was built with one `parameter_scale` per
            observation and none is given for the new data.

        Notes
        -----
        The posterior predictive density for a single new observation is::

            p(y_new | y) = c(y_new) * D^{a(y_new)} M_{post}(t) |_{t = -b(y_new)}

        where `M_{post}` is the posterior MGF, and `c`, `a`, `b` are the likelihood
        statistics. It is computed from the prior's MGF, as::

            c(y_new) * D^{a + a(y_new)} M(-b - b(y_new)) / D^a M(-b)

        The order ``a + a(y_new)`` can be an integer where `a` is not. The
        `'scipy'` and `'mpmath'` methods take fractional orders only, so such an
        observation is evaluated with `integer_method`.

        With a symbolic posterior and `individual=True`, an array `new_data` is
        evaluated one element at a time -- a full symbolic derivative per
        observation, so the cost grows linearly with the array. The numeric
        path evaluates all points in a single batched call.

        Examples
        --------
        >>> # Predictive mass for one new count, on the ordinary scale. The
        >>> # Gamma(8, 6) posterior makes this NegativeBinomial(8, 6/7).
        >>> print(f"{float(deriv.post_predictive(2, log=False)):.6f}")
        0.214058

        >>> # Vectorised: one batched call for a range of candidate counts
        >>> log_pred = deriv.post_predictive(np.array([0, 1, 2, 3]))
        >>> log_pred.shape
        (4,)
        >>> print(f"{float(np.exp(log_pred).sum()):.6f}")   # mass on 0..3
        0.940328

        >>> # `individual=False` gives the two new observations' joint density
        >>> # rather than one density per element. It is not the product of the
        >>> # marginals above: both share the same theta, so they are dependent.
        >>> log_joint = deriv.post_predictive([1, 2], individual=False)
        >>> print(f"{float(log_joint):.6f}")
        -2.653677

        >>> # A prior whose shape is left free gives a symbolic posterior, and
        >>> # the predictive mass then comes back as an expression in it.
        >>> from jumufraktiv.symbols import param, t, theta
        >>> alpha = param("alpha")
        >>> free_prior = MGFPrior(
        ...     name="gamma_free_shape",
        ...     mgf_sym=(3 / (3 - t)) ** alpha,
        ...     pdf_sym=3**alpha * theta ** (alpha - 1) * sp.exp(-3 * theta)
        ...     / sp.gamma(alpha),
        ...     params={},
        ... ).as_MGFPrior()
        >>> sym = MGFDerivative(free_prior, data=[1, 2, 3],
        ...                     likelihood="poisson", scale=1.0,
        ...                     method="symbolic")
        >>> expr = sym.post_predictive(2, log=False)
        >>> print(f"{float(expr.subs(alpha, 2.0)):.6f}")    # as above at alpha=2
        0.214058
        """
        # ---- Symbolic new_data (single symbol) ----
        # A symbol for the observation makes the likelihood statistics symbolic
        # too, and a(y_new) is the *order* of the derivative. sp.diff needs a
        # concrete number of times to differentiate, so this cannot be built for
        # any prior. Refused here rather than several frames down, where the
        # message would name an internal symbol the caller never supplied.
        if isinstance(new_data, sp.Symbol):
            raise NotImplementedError(
                f"post_predictive cannot take a symbolic observation "
                f"({new_data!r}): the predictive density differentiates the "
                f"posterior MGF a(y_new) times, and a symbolic y_new gives a "
                f"symbolic order that sympy.diff cannot use. Pass numeric "
                f"observations. Free hyperparameters are unaffected -- a "
                f"symbolic posterior with numeric new_data returns an "
                f"expression in those hyperparameters."
            )

        new_data_arr = np.ravel(new_data)
        scalar_input = len(new_data_arr) == 1
        scale = self._scale_for_new_data(parameter_scale)
        _check_scale_length(scale, new_data_arr.size)

        # ---- Symbolic posterior with numeric new_data ----
        known = self._likelihood_arguments(**kwargs)
        if self._is_symbolic:
            if not individual:
                return self._post_predictive_symbolic(
                    new_data_arr, scale, log=log, **known
                )
            sizes = {np.size(value) for value in known.values() if np.ndim(value)}
            if sizes - {new_data_arr.size}:
                raise ValueError(
                    "A known parameter must be a scalar or have one value for each "
                    f"of the {new_data_arr.size} new observations."
                )
            scales = np.broadcast_to(scale, new_data_arr.shape)
            results = [
                self._post_predictive_symbolic(
                    x,
                    scales[i],
                    log=log,
                    **{
                        k: np.ravel(v)[i] if np.ndim(v) else v for k, v in known.items()
                    },
                )
                for i, x in enumerate(new_data_arr)
            ]
            if scalar_input:
                return results[0]
            symbolic = any(isinstance(result, sp.Expr) for result in results)
            return results if symbolic else np.array(results)

        # ---- Numeric path (non-symbolic posterior, vectorised) ----
        stats = self._likelihood_statistics(
            new_data_arr, scale, known, aggregate=not individual
        )
        a_vals, b_vals, log_c_vals = (
            np.ravel(np.asarray(stats[name], dtype=float))
            for name in ("a", "b", "log_c")
        )

        log_pred_vals = log_c_vals + self._log_ratio(
            self._combined_derivative(self.a + a_vals, -(self.b + b_vals)),
            "predictive density",
        )
        result = log_pred_vals if log else np.exp(log_pred_vals)

        return float(result[0]) if scalar_input or not individual else result

    def _combined_derivative(self, orders, t_values):
        """``(log_abs, sign)`` of the prior's MGF derivatives, one per pair."""
        log_abs = np.empty(orders.shape, dtype=float)
        sign = np.empty(orders.shape, dtype=float)

        # Orders that a fractional-only backend refuses.
        int_tol = self._deriv_kwargs.get("int_tol", 1e-12)
        whole = np.zeros(orders.shape, dtype=bool)
        if self.method.lower() in {"scipy", "mpmath"}:
            whole = np.abs(orders - np.round(orders)) < int_tol
        integer_method = self._deriv_kwargs.get("integer_method", "symbolic")

        for chosen, method, options in (
            (~whole, self.method, self._deriv_kwargs),
            (whole, integer_method, {"int_tol": int_tol}),
        ):
            if np.any(chosen):
                log_abs[chosen], sign[chosen] = mgfDerivative(
                    order=orders[chosen],
                    prior=self.prior,
                    method=method,
                    t=t_values[chosen],
                    simplify=self.simplify,
                    complete=True,
                    log=True,
                    **options,
                )
        return log_abs, sign

    # ========================================================
    # POSTERIOR MGF
    # ========================================================
    def post_mgf(self, r_val, log=True):
        """
        Compute the posterior moment-generating function (MGF) at given r.

        This method respects the **symbol-numeric principle**: the return type
        depends only on whether unresolved symbols remain.

        - If `r_val` is a SymPy symbol (canonically :data:`jumufraktiv.symbols.r`)
          or an expression containing one, or if the prior has free
          hyperparameters, a symbolic expression is returned. The first needs a
          posterior whose derivative was built symbolically, which means an
          integer order `a` or `method='symbolic'`.

        - If `r_val` is numeric (scalar or array), the MGF is evaluated numerically,
          supporting vectorisation. The evaluation point is `r` (complete MGF only).

        Parameters
        ----------
        r_val : scalar, array-like, or sympy.Symbol
            Evaluation point(s). If array-like, must be convertible to a NumPy array.
            If a SymPy symbol, the canonical symbol :data:`jumufraktiv.symbols.r`
            is typically used.
        log : bool, optional
            If True, return the log-MGF; otherwise the ordinary MGF.

        Returns
        -------
        scalar, np.ndarray, or sympy.Expr
            - Scalar float for scalar numeric input.
            - NumPy array for array-like input.
            - SymPy expression if symbolic evaluation is requested or free
              symbols remain.

        Raises
        ------
        ValueError
            If the MGF does not exist at some `r_val`, or `r_val` contains NaN.
        NotImplementedError
            If `r_val` is symbolic and the posterior has no symbolic derivative.
        RuntimeError
            If `r_val` is an array and hyperparameters are still free.

        Notes
        -----
        The posterior MGF is the same derivative of the prior MGF evaluated at
        two points, and divided::

            M_post(r) = D^a M(r - b) / D^a M(-b)

        where `D^a M` is the fractional derivative of the prior MGF, `a` and
        `b` are the likelihood statistics, and the denominator is the evidence
        up to `c(y)`. Setting `r = 0` gives 1, as it must.

        Examples
        --------
        >>> # Numeric evaluation at a single point
        >>> print(f"{float(deriv.post_mgf(0.2, log=False)):.6f}")
        1.311554

        >>> # Vectorised evaluation on a grid
        >>> r_grid = np.linspace(-1.0, 1.0, 5)
        >>> log_mgf = deriv.post_mgf(r_grid, log=True)
        >>> log_mgf.shape
        (5,)

        >>> # Symbolic evaluation using the canonical symbol
        >>> from jumufraktiv.symbols import r
        >>> expr = deriv.post_mgf(r, log=False)
        >>> isinstance(expr, sp.Expr)
        True
        >>> print(f"{float(expr.subs(r, 0.2)):.6f}")  # agrees with the numeric call
        1.311554
        """
        symbolic_r = isinstance(r_val, sp.Basic) and bool(r_val.free_symbols)

        # Whether the posterior MGF exists at `r` is a property of the prior and
        # of `r`, not of the backend, so the check precedes the branch. Putting
        # it inside one of the two arms is how a guard comes to hold on the
        # numeric route and not on the symbolic one.
        if r_val is not None and not symbolic_r:
            r_arr = np.asarray(r_val, dtype=float)
            if np.any(np.isnan(r_arr)):
                raise ValueError("r_val contains NaN.")
            self._check_mgf_converges(np.atleast_1d(r_arr))

        # ---- Symbolic path ----
        if (
            self._is_symbolic
            or symbolic_r
            or (self._deriv_is_symbolic and r_val is None)
        ):
            if not self._deriv_is_symbolic:
                raise NotImplementedError(
                    "This posterior has no symbolic MGF, because its derivative is "
                    f"evaluated numerically (order a = {float(self.a):g}, "
                    f"method='{self.method}'). Pass a numeric `r_val`, or build the "
                    "posterior with method='symbolic'."
                )
            log_ratio = self._with_known_parameters(
                sp.log(self._deriv.subs(t, r - self.b)) - self._log_normaliser()
            )
            if r_val is None:
                return log_ratio if log else sp.exp(log_ratio)
            if np.ndim(r_val) == 0:
                return self._mgf_at(log_ratio, r_val, log)

            values = [self._mgf_at(log_ratio, ri, log) for ri in r_arr.ravel()]
            if any(isinstance(value, sp.Basic) for value in values):
                raise RuntimeError(
                    "Cannot evaluate MGF numerically for array `r` because "
                    "hyperparameters are symbolic. Use numeric hyperparameters."
                )
            if len(values) == 1:
                return values[0]
            return np.array(values).reshape(r_arr.shape)

        # ---- Numeric path ----
        #
        # Taken for every number `r`, also when the derivative is held as an
        # expression. Substituting into that expression cancels for a prior whose
        # CGF alternates in sign, and gives 0/0 at `r = b` for one whose MGF has
        # `t` in a denominator.
        if r_val is None:
            raise ValueError("For numeric evaluation, r must be provided.")

        order, prior, rate, log_norm = self._mgf_over_first_prior()
        derivative = mgfDerivative(
            order=order,
            prior=prior,
            method=self.method,
            t=np.atleast_1d(r_arr) - rate,
            simplify=self.simplify,
            **self._deriv_kwargs,
        )
        log_ratio = self._log_ratio(derivative, "MGF") - log_norm
        result = log_ratio if log else np.exp(log_ratio)

        # A posterior with a symbolic derivative returns a float for one value of
        # `r`, however it is wrapped.
        if r_arr.ndim == 0 or (self._deriv_is_symbolic and r_arr.size == 1):
            return float(result.item())
        return result

    def _mgf_at(self, log_ratio, r_value, log):
        """Substitute one value of `r` into the symbolic log-MGF."""
        value = log_ratio.subs(r, r_value)
        if value.has(sp.nan, sp.zoo, sp.oo):
            raise ValueError(
                f"The symbolic posterior MGF is undefined at r = {r_value}, where "
                "t = r - b = 0 and the prior's MGF expression divides by t. Use "
                "numeric hyperparameters."
            )
        if value.free_symbols:
            return value if log else sp.exp(value)
        value = float(value.evalf())
        return value if log else float(np.exp(value))

    # ========================================================
    # POSTERIOR RAW MOMENT
    # ========================================================
    def post_raw_moment(self, q, numerator_method="auto", log=True):
        """
        Compute the posterior raw moment of order q.

        This method respects the **symbol-numeric principle**: the return type
        depends only on whether unresolved symbols remain. A prior with free
        hyperparameters gives a symbolic expression, or a list of expressions for
        an array `q`. The order itself must be numeric.

        A warning is emitted for orders above 4, which can be slow when the
        prior's MGF is differentiated.

        Parameters
        ----------
        q : scalar or array-like
            Moment order(s), integer or fractional, with `a + q >= 0`. If
            array-like, returns an array of results.
        numerator_method : str, optional
            Method for derivative computation (passed to `mgfDerivative`).
        log : bool, optional
            If True, return the log-moment; otherwise the ordinary moment.

        Returns
        -------
        scalar, np.ndarray, or sympy.Expr
            - Scalar float for scalar numeric input.
            - NumPy array for array-like input.
            - SymPy expression, or a list of them, if hyperparameters are free.

        Raises
        ------
        NotImplementedError
            If `q` contains free symbols.
        ValueError
            If `q` contains NaN, or the moment does not exist.

        Notes
        -----
        The posterior moment is computed as::

            E[Θ^q | y] = D^{a+q} M(t) / D^a M(t) |_{t=-b}

        where `D^a M` is the fractional derivative of the prior MGF.

        Examples
        --------
        >>> # Numeric moment of order 2
        >>> print(f"{deriv.post_raw_moment(2, log=False):.6f}")
        2.000000

        >>> # A fractional order is computed the same way
        >>> print(f"{deriv.post_raw_moment(0.5, log=False):.6f}")
        1.136810

        >>> # Vectorised moments for multiple orders
        >>> q_vals = np.array([1, 2, 3, 4])
        >>> log_moments = deriv.post_raw_moment(q_vals, log=True)
        >>> log_moments.shape
        (4,)
        >>> print(f"{float(log_moments[1]):.6f}")  # log of the order-2 moment
        0.693147
        """
        if any(
            isinstance(qi, sp.Basic) and qi.free_symbols
            for qi in np.asarray(q, dtype=object).flat
        ):
            raise NotImplementedError(
                "A moment order must be a number: the derivative of order a + q "
                "has no general formula in q. Pass the orders you need, as a "
                "number or an array."
            )
        q_arr = np.asarray(q, dtype=float)
        if np.any(np.isnan(q_arr)):
            raise ValueError("q contains NaN.")

        # ---- Warn about high orders ----
        if np.any(q_arr > 4):
            # stacklevel=2 so the warning names the caller's line rather than
            # this one, which is the only location a user can act on.
            warnings.warn(
                "computing high-order posterior moments can be very slow",
                RuntimeWarning,
                stacklevel=2,
            )

        # ---- Symbolic path ----
        if self._is_symbolic:
            try:
                log_ratios = []
                for qi in q_arr.flat:
                    deriv_expr = mgfDerivative(
                        order=self.a + float(qi),
                        prior=self.prior,
                        method=numerator_method,
                        t=None,
                        simplify=self.simplify,
                        log=False,
                        complete=True,
                        **self._deriv_kwargs,
                    )
                    log_ratios.append(
                        self._with_known_parameters(
                            sp.log(deriv_expr.subs(t, -self.b)) - self._log_normaliser()
                        )
                    )

                if any(ratio.free_symbols for ratio in log_ratios):
                    values = log_ratios if log else [sp.exp(v) for v in log_ratios]
                    return np.array(values, dtype=object).reshape(q_arr.shape).tolist()

                values = np.array([float(ratio.evalf()) for ratio in log_ratios])
                log_ratio = values.reshape(q_arr.shape)

            except _DELIBERATE_REFUSALS:
                raise
            except Exception as e:
                # No fallback happens here: the symbolic path is what the caller
                # asked for.
                raise RuntimeError(
                    f"Symbolic posterior moment computation failed: {e}"
                ) from e

        # ---- Numeric path (vectorized) ----
        else:
            log_ratio = self._log_ratio(
                mgfDerivative(
                    order=self.a + q_arr if q_arr.ndim else self.a + float(q_arr),
                    prior=self.prior,
                    method=numerator_method,
                    t=-self.b,
                    simplify=self.simplify,
                    log=True,
                    complete=True,
                    **self._deriv_kwargs,
                ),
                "raw moment",
            )

        result = log_ratio if log else np.exp(log_ratio)
        return result if q_arr.ndim else float(result)

    # ========================================================
    # POSTERIOR CENTRAL MOMENT
    # ========================================================
    def post_central_moment(self, order=None, log=True, numerator_method="auto"):
        """
        Compute central moments of the posterior distribution.

        Supported orders are 1, 2 (the variance), 3 (unnormalised skewness) and
        4 (unnormalised kurtosis). Order 1 is `E[Theta - E[Theta]]`, which is
        zero by construction: it returns `0`, or `(-inf, +1)` under `log=True`.
        For the posterior mean, ask `post_raw_moment(1)`.

        The method respects the **symbol-numeric principle**: if the raw moments
        are symbolic, the central moment will be a SymPy expression; otherwise
        it is numeric.

        Parameters
        ----------
        order : int or list of ints, optional
            Central moment order(s). If `None` (default), computes all four
            moments (1, 2, 3, 4). If an integer, returns a single result.
            If a list, returns a dictionary mapping each order to its result.
            Whole numbers of any numeric type are accepted.
        log : bool, optional
            If True, return `(log_abs, sign)` for each central moment, where
            `log_abs` is `log(|central moment|)` and `sign` is ±1.
            If False, return the ordinary central moment (float or sympy.Expr).
        numerator_method : str, optional
            `'auto'` (default) or `'expectation'` integrates the central moment
            against the posterior density. Any other method is passed to
            `post_raw_moment`, and the central moment is formed from the raw
            moments.

        Returns
        -------
        If `order` is an integer:
            - If `log=True`: a tuple `(log_abs, sign)`.
            - If `log=False`: a float or `sympy.Expr`.
        If `order` is `None` or a list:
            - A dictionary `{order: result}` where each result is as above.

        Raises
        ------
        ValueError
            If an order is not supported, or if rounding or the cancellation
            leaves too few digits to report.

        Notes
        -----
        The central moment of order `k` is the integral::

            μ_k = ∫ (θ - μ_1)^k p(θ | y) dθ

        With an explicit `numerator_method`, with free hyperparameters, or at
        `b = 0` with a heavy-tailed prior, it is computed using the binomial
        expansion::

            μ_k = Σ_{j=0}^k C(k, j) * μ'_j * (-μ_1)^{k-j}

        where `μ'_j` are the raw moments. The terms of that sum cancel when the
        posterior is narrow compared with its mean, by a factor of about `a` for
        the variance and `a^2` for orders 3 and 4.

        Examples
        --------
        >>> # Single central moment (variance)
        >>> log_abs, sign = deriv.post_central_moment(order=2, log=True)
        >>> print(f"log variance = {float(log_abs):.6f}, sign = {sign}")
        log variance = -1.504077, sign = 1

        >>> # All four central moments (ordinary scale)
        >>> moments = deriv.post_central_moment(log=False)
        >>> sorted(moments)
        [1, 2, 3, 4]
        >>> print(f"{float(moments[2]):.6f}")  # variance
        0.222222

        >>> # An odd central moment is genuinely signed, which is why `log=True`
        >>> # returns a pair here and a bare log everywhere else
        >>> unif = MGFPrior.from_registry("uniform", {"a": 0.5, "b": 2.0})
        >>> skewed = MGFDerivative(
        ...     unif, data=[1, 2, 3], likelihood="poisson", scale=1.0
        ... )
        >>> log_abs, sign = skewed.post_central_moment(order=3, log=True)
        >>> print(f"{float(log_abs):.6f}, sign = {sign}")
        -3.821959, sign = -1
        """
        # Determine which orders to compute
        single_order = order is not None and np.ndim(order) == 0
        if order is None:
            orders = [1, 2, 3, 4]
        else:
            orders = [np.asarray(order).item()] if single_order else list(order)

        # Validate orders
        for o in orders:
            if o not in {1, 2, 3, 4}:
                raise ValueError(f"Order {o} is not supported. Must be 1, 2, 3, or 4.")
        orders = [int(o) for o in orders]
        if not orders:
            return {}
        max_order = max(orders)

        central_all = None
        if not self._is_symbolic and numerator_method.lower() in {
            "auto",
            "expectation",
        }:
            central_all = self._posterior_table.moments_about_mean(max_order)
        # At b = 0 a heavy-tailed prior leaves the posterior with a power-law
        # tail, which `post_raw_moment` completes analytically, or refuses.
        if central_all is None:
            central_all = self._central_from_raw(max_order, numerator_method)

        # ---- Compute central moments for the requested orders ----
        results = {}
        for o in orders:
            central = central_all[o]

            # ---- Handle log vs ordinary for this order ----
            if not log:
                result = central
            elif isinstance(central, sp.Expr) and central.free_symbols:
                result = (sp.log(sp.Abs(central)), sp.sign(central))
            elif float(central) == 0.0:
                result = (-float("inf"), 1)
            else:
                value = float(central)
                result = (np.log(abs(value)), 1 if value > 0 else -1)

            results[o] = result

        # ---- Return ----
        if single_order:
            return results[orders[0]]
        else:
            return results

    def _central_from_raw(self, max_order, numerator_method):
        """Central moments of order 0 to `max_order` from the raw moments."""
        # We need raw moments up to max_order (including 0), at least order 1
        q_all = list(range(0, max_order + 1))  # e.g., [0,1,2,3,4]
        raw = self.post_raw_moment(q_all, log=False, numerator_method=numerator_method)

        # For order 1, central moment is always 0
        central_all = [1, 0]
        for o in range(2, max_order + 1):
            # μ_o = Σ_{j=0}^o C(o, j) * μ'_j * (-μ_1)^{o-j}
            terms = [
                math.comb(o, j) * raw[j] * ((-raw[1]) ** (o - j)) for j in range(o + 1)
            ]
            central = sum(terms)
            if isinstance(central, float):
                # Each raw moment is the exponential of a difference of logs as
                # large as `log_abs`, and carries the rounding error of those.
                size = 1.0 if self._is_symbolic else max(1.0, abs(self.log_abs))
                lost = np.finfo(float).eps * size * sum(abs(term) for term in terms)
                if lost > 1e-5 * abs(central):
                    raise ValueError(
                        f"The central moment of order {o} cannot be formed from raw "
                        f"moments here: they cancel, and the result {central:.3g} "
                        f"has a rounding error of up to {lost:.1g}. With numeric "
                        "hyperparameters and b > 0, numerator_method='auto' "
                        "integrates it directly."
                    )
            central_all.append(central)
        return central_all

    # ========================================================
    # POSTERIOR QUANTILE
    # ========================================================
    def post_quantile(
        self,
        p: float | np.ndarray,
        root_method: str = "auto",
        lower: np.ndarray | None = None,
        upper: np.ndarray | None = None,
        x0: np.ndarray | None = None,
        maxiter: int = 100,
        tol: float = 1e-8,
        rel_tol: float = 1e-8,
        **kwargs,
    ) -> np.ndarray | float:
        """
        Compute quantiles (inverse CDF) for given probabilities.

        This method numerically inverts the posterior CDF `F(u) = p` using
        vectorised root-finding on the log scale. It supports both scalar and array
        inputs for `p`, and automatically finds a bracketing interval if not
        supplied.

        Parameters
        ----------
        p : float or array-like
            Probabilities (must be strictly between 0 and 1). If array-like,
            returns quantiles of the same shape.
        root_method : str, optional
            Root-finding method passed to `solve_root`:

            - `"auto"` (default) and `"bisectioned-newton-np"`: Newton steps kept
              inside a bracket.
            - `"bisection-np"`: bisection.
            - `"newton-np"`: Newton steps without a bracket.

            The JAX methods of `solve_root` are refused, because they cannot trace
            the posterior CDF, which is NumPy code.
        lower, upper : array-like, optional
            Search interval bounds. Either may be given alone. By default the
            bracket is a narrow one around the quantile of a table of the
            posterior density.
        x0 : array-like, optional
            Initial guess for Newton-based methods. If `None`, uses the quantile
            of that table.
        maxiter : int, optional
            Maximum number of root-finding iterations.
        tol : float, optional
            Tolerance on the logarithm of the tail probability, which is `p` up to
            the median and `1 - p` above it. The default asks for the
            smaller of `p` and `1 - p` to a relative accuracy of 1e-8.
        rel_tol : float, optional
            Relative tolerance for change in `x` (Newton methods only).
        **kwargs : additional keyword arguments passed to `solve_root`.

        Returns
        -------
        scalar or np.ndarray
            Quantiles such that `CDF(quantile) = p`. The shape matches `p`.

        Raises
        ------
        ValueError
            If a probability is not strictly between 0 and 1, if hyperparameters are
            still free, if `root_method` is a JAX method, or if a bracket does not
            contain the quantile. With the default bracket the last of these means
            that the CDF from the posterior's `method` disagrees with the
            posterior density, or that the quantile is outside the range of
            float64.
        RuntimeError
            If the iteration does not converge within `maxiter`, or the prior has
            no incomplete MGF.

        Notes
        -----

        - This method is purely numeric and does not support symbolic evaluation.
        - The CDF and density functions are called on arrays, so the computation
          is fully vectorised over the elements of `p`.

        - Below the median it solves `log F(x) = log p`, and above it
          `log(1 - F(x)) = log(1 - p)`, so both tails keep their accuracy. Where
          `1 - F(x)` is below 1e-4 it is integrated from the density, because the
          subtraction loses digits.

        - The CDF is `post_cdf`, computed by the posterior's `method`. See the
          Notes there on the lower tail with an explicit method.

        Examples
        --------
        >>> # 95% quantile (single value)
        >>> q = deriv.post_quantile(0.95)
        >>> print(f"95% quantile = {q:.4f}")
        95% quantile = 2.1914

        >>> # Several probabilities in one vectorised call
        >>> p_vals = np.array([0.025, 0.5, 0.975])
        >>> quantiles = deriv.post_quantile(p_vals)
        >>> quantiles.shape
        (3,)
        >>> print(np.round(quantiles, 3))
        [0.576 1.278 2.404]

        >>> # Using a specific root method and providing a bracket
        >>> q = deriv.post_quantile(
        ...     0.5, root_method='bisection-np', lower=0.5, upper=5.0
        ... )
        >>> print(f"{q:.4f}")
        1.2782
        """

        self._require_iMGF()
        if self._is_symbolic:
            raise ValueError("Quantiles need numeric hyperparameters.")

        p_arr = np.asarray(p, dtype=float)
        if not np.all((p_arr > 0) & (p_arr < 1)):
            raise ValueError("Probabilities must be strictly between 0 and 1.")
        if root_method.endswith("-jax"):
            raise ValueError(
                f"root_method='{root_method}' cannot be used here: a JAX method "
                "traces the function it solves, and the posterior CDF is NumPy "
                "code. Use 'auto', 'bisectioned-newton-np', 'bisection-np' or "
                "'newton-np'."
            )
        p_flat = p_arr.ravel()
        if p_flat.size == 0:
            return np.empty(p_arr.shape)

        # Solve for the smaller tail, on the log scale. `1 - p` is exact above
        # the median.
        in_upper = p_flat > 0.5
        log_target = np.log(np.where(in_upper, 1.0 - p_flat, p_flat))

        table = self._posterior_table
        start, low, high = np.empty((3, p_flat.size))
        for side in (True, False):
            chosen = in_upper == side
            start[chosen], low[chosen], high[chosen] = table.locate(
                log_target[chosen], upper=side
            )

        # `exp` in the table can put the first cell a rounding above the support.
        support_start = self.prior.support[0] if self.prior.support else 0.0
        low[low <= support_start * (1.0 + 1e-13)] = support_start

        def flat(given):
            return np.broadcast_to(np.asarray(given, dtype=float), p_arr.shape).ravel()

        if x0 is not None:
            start = flat(x0)
            low, high = np.minimum(low, start), np.maximum(high, start)
        if lower is not None:
            low = np.maximum(flat(lower), 0.0)
        if upper is not None:
            high = flat(upper)
        if not np.all(low < high):
            raise ValueError(
                "The bracket is empty or does not contain the quantile. An end "
                "that is not given is taken next to the quantile."
            )
        if x0 is None:
            start = np.clip(start, low, high)

        # The last point evaluated and the log tail probability there. Newton's
        # method needs the CDF twice at each point, for the function and for its
        # derivative, and roots that have converged stay where they are.
        at = np.full(p_flat.shape, np.nan)
        tail = np.empty(p_flat.shape)

        def log_tail(x):
            new = np.flatnonzero(x != at)
            if new.size == 0:
                return tail
            at[new] = x[new]
            tail[new] = self.post_cdf(x[new])
            above = new[in_upper[new]]
            with np.errstate(divide="ignore"):
                # The CDF may round to just above 1.
                tail[above] = np.log(-np.expm1(np.minimum(tail[above], 0.0)))
            deep = above[tail[above] < np.log(1e-4)]
            if deep.size:
                tail[deep] = table.log_upper_tail(x[deep])
            return tail

        def f(x):
            return np.where(in_upper, -1.0, 1.0) * (log_tail(x) - log_target)

        def df(x):
            return np.exp(self.post_density(x) - log_tail(x))

        roots = solve_root(
            f=f,
            df=df,
            x0=start,
            lower=low,
            upper=high,
            root_method=root_method,
            maxiter=maxiter,
            tol=tol,
            rel_tol=rel_tol,
            **kwargs,
        )
        roots = np.reshape(roots, p_arr.shape)
        return float(roots) if p_arr.ndim == 0 else roots

    # ========================================================
    # POSTERIOR SAMPLE
    # ========================================================
    def post_sample(
        self,
        n: int | None = None,
        u: np.ndarray | None = None,
        root_method: str = "auto",
        rng=None,
        **kwargs,
    ) -> np.ndarray:
        """
        Generate posterior samples using inverse transform sampling.

        This method draws samples from the posterior distribution by applying
        the inverse CDF (`post_quantile`) to uniform random numbers. It is
        vectorised, and its cost is one or two evaluations of `post_cdf` per draw.

        Parameters
        ----------
        n : int, optional
            Number of samples to generate. Ignored if `u` is provided.
        u : array-like, optional
            Uniform random numbers in (0, 1). If provided, `n` is ignored.
            These are used as the probabilities for `post_quantile`.
        root_method : str, optional
            Root-finding method passed to `post_quantile`, which lists the
            options.
        rng : numpy.random.Generator, int, or None, optional
            Source of the uniform variates when `u` is not supplied. Pass a
            `Generator` or an integer seed for a reproducible draw; `None`
            (the default) draws fresh entropy. Ignored when `u` is given,
            since then the caller supplies the randomness.
        **kwargs : additional keyword arguments passed to `post_quantile`
            (e.g., `maxiter`, `tol`, `lower`, `upper`).

        Returns
        -------
        np.ndarray
            Samples from the posterior distribution. The shape is `(n,)` if
            `n` is provided, or the shape of `u` if `u` is provided.

        Notes
        -----
        The method uses the inverse transform::

            X = F^{-1}(U), where U ~ Uniform(0, 1).

        This is exact up to the numerical accuracy of the quantile computation.

        Examples
        --------
        >>> # Draw posterior samples
        >>> samples = deriv.post_sample(n=5, rng=np.random.default_rng(0))
        >>> samples.shape
        (5,)

        >>> # Seeding makes the draw reproducible
        >>> again = deriv.post_sample(n=5, rng=np.random.default_rng(0))
        >>> np.array_equal(samples, again)
        True

        >>> # Or supply the variates directly, and choose the root method
        >>> fixed = deriv.post_sample(
        ...     u=np.array([0.1, 0.5, 0.9]), root_method='bisection-np'
        ... )
        >>> print(np.round(fixed, 3))
        [0.776 1.278 1.962]
        """
        if u is None:
            if n is None:
                raise ValueError("Either n or u must be provided.")

            # `default_rng` only passes a Generator through unchanged from
            # NumPy 1.25, and this package supports 1.24.
            generator = (
                rng
                if isinstance(rng, np.random.Generator)
                else np.random.default_rng(rng)
            )
            u = generator.random(n)

            # `Generator.random` draws from [0, 1), and `post_quantile(0)` has
            # no finite answer -- the same rule the caller-supplied branch below
            # enforces.
            u = np.where(u == 0.0, np.finfo(float).tiny, u)
        else:
            u = np.asarray(u)
            if not np.all((u > 0) & (u < 1)):
                raise ValueError("All uniform variates must be in (0, 1).")

        result = self.post_quantile(u, root_method=root_method, **kwargs)
        return np.asarray(result)

    # ========================================================
    # CENTRAL POSTERIOR CREDIBLE INTERVAL
    # ========================================================
    def post_interval(
        self, level: float | np.ndarray = 0.95, root_method: str = "auto", **kwargs
    ) -> tuple | np.ndarray:
        """
        Compute central (equal-tailed) credible intervals for the posterior.

        For a given credible level `α`, the interval is defined as::

            [F^{-1}( (1-α)/2 ),  F^{-1}( (1+α)/2 ) ]

        where `F` is the posterior CDF. This gives the central interval that
        contains the middle `α` fraction of the posterior mass.

        Parameters
        ----------
        level : float or array-like, optional (default 0.95)
            Credible level(s). Must be in (0, 1). If array-like, must be
            one-dimensional, and returns intervals for each level.
        root_method : str, optional
            Root-finding method passed to `post_quantile`, which lists the
            options.
        **kwargs : additional keyword arguments passed to `post_quantile`
            (e.g., `maxiter`, `tol`, `lower`, `upper`).

        Returns
        -------
        If `level` is scalar::

            tuple (lower, upper) where both are Python floats.

        If `level` is array-like:
            np.ndarray of shape `(len(level), 2)` where each row is `[lower, upper]`.

        Notes
        -----

        - The method is fully vectorised: quantiles for all levels are computed
          in a single call to `post_quantile`.

        - The intervals are "equal-tailed", meaning the same probability mass
          is left in each tail.

        Examples
        --------
        >>> # 95% credible interval (single)
        >>> lower, upper = deriv.post_interval(level=0.95)
        >>> print(f"95% CI: [{lower:.4f}, {upper:.4f}]")
        95% CI: [0.5756, 2.4038]

        >>> # Multiple intervals at once, one row per level
        >>> levels = np.array([0.68, 0.95, 0.99])
        >>> intervals = deriv.post_interval(level=levels)
        >>> intervals.shape
        (3, 2)
        >>> print(np.round(intervals, 3))
        [[0.874 1.792]
         [0.576 2.404]
         [0.429 2.856]]

        >>> # Using a specific root method
        >>> lower, upper = deriv.post_interval(level=0.9, root_method='bisection-np')
        >>> print(f"90% CI: [{lower:.4f}, {upper:.4f}]")
        90% CI: [0.6635, 2.1914]
        """
        levels = np.asarray(level)
        scalar_input = levels.ndim == 0
        if scalar_input:
            levels = np.array([level])

        if levels.ndim != 1:
            raise ValueError("level must be a scalar or one-dimensional.")
        if not np.all((levels > 0) & (levels < 1)):
            raise ValueError("Credible levels must be in (0, 1).")

        # Lower and upper probabilities for each level
        p_lower = (1 - levels) / 2.0
        p_upper = (1 + levels) / 2.0

        # Compute quantiles for all levels simultaneously
        p_all = np.concatenate([p_lower, p_upper])
        quantiles = self.post_quantile(p_all, root_method=root_method, **kwargs)

        # Split into lower and upper
        n = len(levels)
        lower = quantiles[:n]
        upper = quantiles[n:]

        if scalar_input:
            return float(lower[0]), float(upper[0])
        else:
            return np.column_stack([lower, upper])

    # ========================================================
    # SEQUENTIAL UPDATING
    # ========================================================
    def to_prior_object(self):
        """
        Convert the current posterior distribution into a prior object.

        This method constructs a :class:`MGFPrior` object that can be used
        as a prior in a subsequent sequential update.

        Returns
        -------
        MGFPrior
            A prior object representing the posterior distribution.

        Notes
        -----

        - The posterior density is ``p(θ) θ^a exp(-b θ) / D^a M(-b)``. For a
          numeric posterior the new prior evaluates it in log space from the
          original prior's log density, over any number of updates.

        - The new prior carries symbolic forms, in the canonical symbols `t` and
          `theta`, when the posterior derivative is symbolic
          (`self._deriv_is_symbolic is True`). They are built when first read.
          Without them only `method='auto'` and `method='expectation'` can use
          the new prior.

        - The new prior has an incomplete MGF, and with it `post_cdf`,
          `post_quantile`, `post_interval` and `post_sample`, when the original
          prior has one and the posterior is numeric. A posterior with free
          hyperparameters gives a prior without one.

        - `mgf_finite_below` moves up by `b`. All moments are finite once
          ``b > 0``; at ``b = 0`` `max_finite_moment` falls by `a`.

        Examples
        --------
        >>> # The posterior of the conjugate problem is exactly Gamma(8, 6),
        >>> # and the prior handed back carries that same density.
        >>> from jumufraktiv.symbols import theta
        >>> post_prior = deriv.to_prior_object()
        >>> print(f"{float(post_prior.pdf_sym.subs(theta, 1.0)):.6f}")
        0.826062
        >>> print(f"{deriv.post_density(1.0, log=False):.6f}")
        0.826062

        >>> # Using it as the prior for the next batch of data is what
        >>> # `update` does.
        >>> chained = MGFDerivative(post_prior, data=[5, 7],
        ...                         likelihood="poisson", scale=1.0)
        >>> print(f"{chained.evidence():.6f}")
        -9.752685
        """

        if not self._is_symbolic and expectation_is_available(self.prior):
            return _PosteriorPrior(self)

        # Free hyperparameters, or a prior that was never compiled: the
        # posterior's expressions are all there is to build from.
        return MGFPrior(
            name="posterior_prior_symbolic",
            # posterior MGF of r becomes the prior MGF of t
            mgf_sym=self.post_mgf(r, log=False).subs(r, t),
            pdf_sym=self.post_density(theta, log=False),
            params=self.params,
            max_finite_moment=(
                float("inf") if self.b > 0 else self.prior.max_finite_moment - self.a
            ),
            mgf_finite_below=self.prior.mgf_finite_below + self.b,
            support=self.prior.support,
            breakpoints=self.prior.breakpoints,
        ).as_MGFPrior()

    def update(self, new_data, **kwargs):
        """
        Perform a sequential Bayesian update.

        This method treats the current posterior as the prior for a new dataset
        and returns a new :class:`MGFDerivative` object for the updated posterior.
        It uses `to_prior_object` to create a prior from the current posterior,
        then constructs a new derivative object with the new data.

        Parameters
        ----------
        new_data : array-like
            New observations to condition on. Must be compatible with the likelihood's
            `ready_func` or `each_func`.
        **kwargs : additional keyword arguments
            - method : str, optional
                Derivative backend for the new object. Defaults to the current method.

            - likelihood : str, optional
                Likelihood name. Defaults to the current likelihood.

            - simplify : bool, optional
                Whether to simplify symbolic expressions. Defaults to current setting.

            - log : bool, optional
                Whether to store the normalising constant in log-scale.
                Defaults to current setting.

            - parameter_scale : float or array-like, optional
                Scale of the new observations. Defaults to the current one when
                that is a scalar, and is required when it is an array.

            - Other arguments are passed to the new `MGFDerivative` constructor.
              The likelihood's known parameters keep the values used at
              construction unless given here or `likelihood` changes, and the
              options of the derivative backend keep theirs unless `method`
              changes. A known parameter that was given as one value per
              observation must be given again.

        Returns
        -------
        MGFDerivative
            A new derivative object representing the posterior after conditioning
            on `new_data`.

        Raises
        ------
        ValueError
            If `method` names a backend that differentiates the MGF and the
            current posterior has none as an expression. That is the case for a
            fractional order `a` under `method='auto'`, and for a posterior
            built with a numeric `method`. Also if a known parameter was given
            as one value per observation and is not given again.

        Notes
        -----

        - This method is the primary way to perform sequential Bayesian updating.
        - The new object's `log` parameter can differ from the current one,
          allowing you to switch between log-scale and ordinary-scale storage
          at each update.

        Examples
        --------
        >>> # Condition on two further observations. The Gamma(8, 6)
        >>> # posterior becomes the prior, so the update lands on Gamma(20, 8).
        >>> deriv2 = deriv.update(new_data=[5, 7], likelihood="poisson",
        ...                       scale=1.0)
        >>> print(f"{deriv2.evidence():.6f}")    # log p(new data | old data)
        -9.752685

        >>> # The updated posterior mean is 20 / 8.
        >>> print(f"{deriv2.post_raw_moment(1, log=False):.6f}")
        2.500000
        """
        # Extract known arguments
        method = kwargs.pop("method", self.method)
        likelihood = kwargs.pop("likelihood", self.likelihood)
        simplify = kwargs.pop("simplify", self.simplify)
        log = kwargs.pop("log", self.log)
        parameter_scale = self._scale_for_new_data(kwargs.pop("parameter_scale", None))

        # ----------------------------------------------------
        # Which backends can serve a sequential update
        # ----------------------------------------------------
        # `to_prior_object` gives the updated prior a symbolic MGF only when this
        # posterior has a symbolic derivative. Every differentiating backend
        # needs one, so it is refused here, before the prior is built. `auto` and
        # `expectation` need only the density.
        requested = method.lower()
        differentiating = {"symbolic", "bell", "jax", "scipy", "mpmath"}
        if not self._deriv_is_symbolic and requested in differentiating:
            raise ValueError(
                f"method='{requested}' differentiates the prior's symbolic MGF "
                "or CGF, and the prior built from a numeric posterior has only "
                "a density. Use method='auto' or method='expectation', which "
                "compute the derivative as an expectation and need only the "
                "density, or build the original posterior with "
                "method='symbolic'."
            )

        if likelihood.lower() == self.likelihood:
            known, _ = _split_kwargs(kwargs, self.ready_func, self.likelihood)
            kwargs.update(self._likelihood_arguments(**known))
        if requested == self.method.lower():
            kwargs = {**self._deriv_kwargs, **kwargs}

        post_prior = self.to_prior_object()
        return MGFDerivative(
            prior=post_prior,
            data=new_data,
            likelihood=likelihood,
            method=method,
            simplify=simplify,
            log=log,  # new object's requested state
            parameter_scale=parameter_scale,
            **kwargs,
        )
