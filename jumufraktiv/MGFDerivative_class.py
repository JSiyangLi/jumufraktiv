"""Single-parameter posterior inference via MGF marginalisation.

Defines :class:`MGFDerivative`, which computes the marginal likelihood
(evidence) and posterior quantities for a positive latent parameter from a
prior (:class:`~jumufraktiv.MGFPrior`) and a likelihood in the
MGF-marginalisable family:

- Posterior density (:meth:`MGFDerivative.post_density`)
- Cumulative distribution function (:meth:`MGFDerivative.post_cdf`)
- Quantiles (:meth:`MGFDerivative.post_quantile`)
- Credible intervals (:meth:`MGFDerivative.post_interval`)
- Inverse-transform sampling (:meth:`MGFDerivative.post_sample`)
- Moment-generating function (:meth:`MGFDerivative.post_mgf`)
- Raw and central moments (:meth:`MGFDerivative.post_raw_moment`,
  :meth:`MGFDerivative.post_central_moment`)
- Posterior predictive density (:meth:`MGFDerivative.post_predictive`)
- Sequential Bayesian updating (:meth:`MGFDerivative.update`,
  :meth:`MGFDerivative.to_prior_object`)

The class supports both symbolic and numeric evaluation, following the
**symbol-numeric principle**: the return type depends only on whether
unresolved symbols remain. Numeric methods are vectorised over array inputs,
following the **tuple-vectorisation principle** for evaluation points
``(t, u)``.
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
    _closed_form_values,
    canonical_method,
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
from jumufraktiv.MGFPrior_class import MGFPrior, missing_formula, refuse_improper
from jumufraktiv.numeric_expectation import (
    DEFAULT_TOL,
    check_posterior_is_proper,
    expectation_is_available,
)
from jumufraktiv.posterior_table import (
    MAX_LOSS,
    CentredPosterior,
    PosteriorTable,
    digits_lost,
)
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
def _posterior_log_density(prior, order, rate, log_norm, theta_val, centred=None):
    """``log p(theta) + order*log(theta) - rate*theta - log_norm``, elementwise.

    `centred`, a `CentredPosterior`, supplies the last three terms where given.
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
    if centred is None:
        log_density = log_prior + order * np.log(safe) - rate * safe - log_norm
    else:
        log_density = log_prior + centred.log_tilt(safe)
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

        # Where `log_norm` is too large to be subtracted, every form below comes from
        # integrals about the peak, and those that would subtract it are absent.
        self._centred = None
        # A named method needs the closed forms, and has its own limit.
        limit = DEFAULT_TOL if posterior.method in {"auto", "expectation"} else MAX_LOSS
        if digits_lost(order, -rate, log_norm) > limit:
            tol = posterior._deriv_kwargs.get("tol", DEFAULT_TOL)
            self._centred = CentredPosterior(base, order, -rate, tol)

        # Not the posterior itself, which would keep every earlier one alive.
        self._has_expression = posterior._deriv_is_symbolic and self._centred is None
        self._simplify = posterior.simplify
        # A posterior built without closed forms stays without them.
        self._method = "expectation" if posterior.method == "expectation" else "auto"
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
        # D^q of this MGF is D^(order + q) of the first prior's, moved by `rate`. A
        # sum of fractional orders can miss a whole number by a rounding, and a
        # form for whole orders has to be given the whole one.
        self.log_mgf_derivative = self._shifted(base.log_mgf_derivative, order)
        if abs(order - round(order)) < self._int_tol:
            self.log_mgf_integer_derivative = self._shifted(
                base.log_mgf_integer_derivative, round(order)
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

    def _shifted(self, closed_form, order):
        """A closed form of the first prior, as one of this posterior's MGF."""
        if closed_form is None or self._centred is not None:
            return None
        rate, log_norm = self._rate, self._log_norm

        def log_mgf_derivative(q, t_val):
            return closed_form(np.add(order, q), np.subtract(t_val, rate)) - log_norm

        return log_mgf_derivative

    def _logpdf(self, theta_val):
        """``log p(theta | y)``, elementwise."""
        return _posterior_log_density(
            self._base,
            self._order,
            self._rate,
            self._log_norm,
            theta_val,
            self._centred,
        )[()]

    def _log_mgf(self, t_val, u_val=None):
        """``log E[exp(t * theta); theta <= u]`` under the posterior."""
        if self._centred is not None:
            return self._centred.log_expectation(r=t_val, u=u_val)
        log_abs, _ = mgfDerivative(
            order=self._order,
            prior=self._base,
            method=self._method,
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
        if self._base.pdf_sym is None or self._centred is not None:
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
    """Posterior quantities derived via MGF marginalisation.

    Encapsulates model evidence and posterior inference for a single positive
    parameter given an :class:`~jumufraktiv.MGFPrior` and a likelihood in the
    MGF-marginalisable family.

    The core computation evaluates the Liouville--Caputo fractional derivative
    of the prior moment-generating function (MGF) at ``t = -b``. The
    normalising constant is stored on the log scale when numeric, or as a
    SymPy expression when the prior carries free hyperparameters.

    Parameters
    ----------
    prior : MGFPrior
        Prior on the positive parameter ``theta``.
    data : array-like, shape (n,)
        One-dimensional observations.
    likelihood : str, default 'poisson'
        Name of the likelihood, a key of ``LIKELIHOOD_REGISTRY``.
    method : str, default 'auto'
        Derivative backend, passed to
        :func:`~jumufraktiv.derivativeDispatch.mgfDerivative`. ``'auto'`` uses
        the closed form that the prior declares, and integrates the prior
        density where there is none. ``'analytic'`` requires the closed form.
        ``'numeric'`` always integrates.
    simplify : bool, default False
        Whether to simplify symbolic expressions.
    log : bool, default True
        Whether :meth:`evidence` returns ``log p(y)`` (default) or ``p(y)``.
        Other posterior methods accept their own ``log`` argument.
    parameter_scale : float or array-like, default 1.0
        Known positive multiple of ``theta`` entering each observation's
        parameter (scalar or shape ``(n,)``). Observation ``i`` has its
        likelihood evaluated at ``parameter_scale[i] * theta``.
    **kwargs
        Known parameters of the likelihood (such as ``scale`` for Poisson)
        and options of the derivative backend (such as ``tol``).

    Attributes
    ----------
    a : float
        Order of differentiation. Together with ``b``, the pair ``(a, b)`` is
        jointly minimal sufficient for ``theta``. For each built-in likelihood
        one of the two is fixed by the sample size and known parameters.
    b : float
        Evaluation point, entering as ``t = -b``. See ``a``.
    log_c : float
        Log normalising constant from the likelihood.
    log : bool
        Whether :meth:`evidence` returns a logarithm.
    log_abs : float or None
        ``log D^a M(-b)``, or ``None`` when symbolic. For an improper prior,
        this and ``value`` contain the arbitrary constant of its density.
    value : float or None
        ``D^a M(-b)``, or ``None`` when symbolic or when ``log`` is ``True``.
    prior : MGFPrior
        The prior object used.
    method : str
        Derivative backend name in lower case, with ``'numeric'`` given as its
        other name ``'expectation'``.
    simplify : bool
        Whether to simplify symbolic expressions.
    parameter_scale : float or numpy.ndarray
        Validated positive multiple(s) of ``theta`` for each observation.

    Raises
    ------
    ValueError
        If the posterior is improper, which is where ``D^a M(-b)`` is infinite,
        or if that derivative comes out negative, zero or undefined.

    Notes
    -----
    Supports both symbolic and numeric evaluation under the **symbol-numeric
    principle**: the return type depends only on whether free symbols remain.
    Numeric methods are vectorised over array inputs, with tuple-vectorisation
    over ``(t, u)`` pairs.

    Posterior moments, the posterior MGF, the predictive density and the CDF are
    ratios of two derivatives. Where the logarithms of the two are so large, at a
    large ``a`` or ``b``, that their difference is not accurate to a relative
    ``1e-10``, ``'auto'`` and ``'numeric'`` integrate the density about the peak of
    the posterior. Any other method raises a ``ValueError`` once the estimated error
    of the ratio exceeds ``1e-5``. The result carries the rounding of the prior
    density, and the likelihood constant ``log c(y)`` of large new data rounds too.

    Examples
    --------
    >>> from jumufraktiv import MGFDerivative, MGFPrior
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
        self.method = canonical_method(method)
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

        # Checked here rather than only in mgfDerivative because
        # _build_derivative passes t=None, so with free hyperparameters the
        # dispatcher never sees the evaluation point.
        check_posterior_is_proper(self.a, -self.b, self.prior)

        # ----------------------------------------------------
        # Build derivative representation
        # ----------------------------------------------------
        self._build_derivative()

        # ----------------------------------------------------
        # Evaluate derivative at posterior point t=-b
        # ----------------------------------------------------
        self._store_result(self._evaluate_derivative(-self.b))

    def __repr__(self):
        transform = "" if self.prior.is_proper else ", from an unnormalised transform"
        return (
            f"<MGFDerivative: prior {self.prior.name!r}, likelihood "
            f"{self.likelihood!r}, D^a M(-b) with a = {self.a:g}, b = {self.b:g}"
            f"{transform}>"
        )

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

        self._resolved_method = resolved_method
        automatic = self.method == "auto"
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
        held as an expression. ``method="auto"`` then uses the prior's closed form
        or integrates the density. Neither can cancel, where substituting into the
        differentiated MGF cancels through as many digits as the prior's CGF
        alternates: for Uniform(0.5, 2) with Poisson data summing to 27 the two
        differ by 5.4e-7 relative, and by 60 the substituted value is negative.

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
        if isinstance(prior, _PosteriorPrior) and self.method in {
            "auto",
            "analytic",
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
        # refused too, except at the origin, which has its own guard: there
        # `D^a M(0) = E[Theta^a]` and admissibility depends on the ORDER as well
        # as the prior, which is what `max_finite_moment` decides. Refusing
        # `t = 0` here would pre-empt that and reject orders it admits.
        outside = points > bound if bound == 0.0 else points >= bound
        if not np.any(outside):
            self._check_mgf_moment_at_origin(points, order, prior, rate)
            return

        offending = np.asarray(r_values, dtype=float)[outside]
        largest_r = float(bound) + float(rate)
        fails = "does not exist" if np.any(points > bound) else "is not computed"
        raise ValueError(
            f"the posterior MGF {fails} at r = "
            f"{', '.join(f'{value:g}' for value in np.atleast_1d(offending)[:4])}"
            f"{' ...' if offending.size > 4 else ''}. It evaluates the prior's "
            f"MGF at t = r - b with b = {float(rate):g}, and this prior's MGF "
            f"is finite only for t <= {bound:g}, so E[exp(r*theta)] diverges "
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
        """Whether the normalising constant at ``t = -b`` is a symbolic expression.

        ``True`` when free symbols (for example unbound prior hyperparameters)
        remain after evaluating the derivative at ``t = -b``, and ``False``
        when the normalising constant is numeric.
        """
        return self._is_symbolic

    @property
    def value_numeric(self) -> float:
        """The normalising constant ``D^a M(-b)`` on the ordinary (non-log) scale.

        Returns
        -------
        float
            ``exp(log_abs)``, which overflows to ``inf`` or underflows to ``0``
            for large data. This excludes the likelihood factor ``c(y)``. For
            an improper prior it contains the arbitrary constant of the density.

        Raises
        ------
        ValueError
            If the normalising constant is symbolic. Check :attr:`is_symbolic`
            first.
        """
        if self._is_symbolic:
            raise ValueError("Result is symbolic")

        with np.errstate(over="ignore", under="ignore"):
            return float(np.exp(self.log_abs))

    @property
    def prior_has_iMGF(self) -> bool:
        r"""Whether the prior supplies an incomplete MGF (iMGF).

        :meth:`post_cdf` requires
        :math:`M(t, u) = \int_{-\infty}^{u} e^{tx} p(x)\,dx`, and
        :meth:`post_quantile`, :meth:`post_interval`, and
        :meth:`post_sample` build on it. ``method='auto'`` and
        ``method='expectation'`` integrate it from the density, for every
        prior. A symbolic CDF and the other methods differentiate the prior's
        formula for it, which hand-built priors and some registry priors do
        not have.
        """
        return self.prior.has_iMGF()

    # ========================================================
    # HOW THE DERIVATIVE IS EVALUATED
    # ========================================================
    @property
    def integer_derivative_shortcut(self):
        """The prior's closed form at whole orders, or ``None``.

        See :attr:`jumufraktiv.MGFPrior.integer_derivative_shortcut`.
        """
        return self.prior.integer_derivative_shortcut

    @property
    def fractional_derivative_shortcut(self):
        """The prior's closed form at fractional orders, or ``None``.

        See :attr:`jumufraktiv.MGFPrior.fractional_derivative_shortcut`.
        """
        return self.prior.fractional_derivative_shortcut

    @property
    def derivative_route(self) -> str:
        """Name of the backend that computed the evidence.

        ``'analytic'`` is the prior's closed form and ``'expectation'`` is
        quadrature of the prior density. The other names are the differentiating
        backends of :func:`~jumufraktiv.derivativeDispatch.mgfDerivative`.

        Examples
        --------
        >>> deriv.derivative_route
        'analytic'
        >>> MGFDerivative(prior, data=[1, 2, 3], method="numeric").derivative_route
        'expectation'
        """
        if self._is_symbolic or self.method != "auto":
            return self._resolved_method
        int_tol = self._deriv_kwargs.get("int_tol", 1e-12)
        value = _closed_form_values(self.a, self.prior, -self.b, int_tol)
        return "expectation" if np.isnan(value) else "analytic"

    # ========================================================
    # EVIDENCE
    # ========================================================
    def evidence(self):
        """Return the marginal likelihood (evidence) of the model.

        The marginal likelihood is the normalising constant of the posterior
        distribution, :math:`p(y) = \\int p(y \\mid \\theta)\\, p(\\theta)\\, d\\theta`.

        Returns
        -------
        sympy.Expr or float
            ``log p(y)`` when ``self.log`` is ``True`` and ``p(y)`` when
            ``self.log`` is ``False``. A symbolic posterior returns a SymPy
            expression for ``p(y)`` itself regardless of ``self.log``.

        Raises
        ------
        ValueError
            If the prior is improper. Its density has an arbitrary constant
            factor, which the evidence would contain. A posterior is proper, so
            the evidence after :meth:`update` is available for every prior.

        Notes
        -----
        The evidence is computed as

        .. math::

           p(y) = c(y)\\, \\mathrm{D}^{a} M(t)\\big|_{t=-b},

        where ``c(y)`` is the likelihood normalising constant. No sign
        accompanies the logarithm because ``c(y) > 0`` and
        :math:`\\mathrm{D}^a M(t) = E[\\Theta^a e^{t\\Theta}] > 0` for positive
        :math:`\\Theta`. Only :meth:`post_central_moment` returns a
        ``(log_abs, sign)`` pair, because odd central moments can be negative.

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
        refuse_improper(self.prior, "the evidence")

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

    def _log_ratio(self, derivative, quantity, log_norm=None):
        """Log of a derivative ``(log_abs, sign)`` over the normalising constant.

        `log_norm` replaces the stored logarithm of that constant.
        """
        # A backend may return JAX arrays, which cannot be assigned into.
        log_abs, sign = (np.asarray(part, dtype=float) for part in derivative)
        if np.any(sign < 0) or np.any(np.isnan(log_abs)):
            raise RuntimeError(
                f"Posterior {quantity} became negative or undefined -- numerical "
                "issue. Use method='auto'."
            )
        return log_abs - (self.log_abs if log_norm is None else log_norm)

    @functools.cached_property
    def _digits_lost(self):
        """Estimated relative error of a ratio from `_log_ratio`."""
        order, _, rate, log_norm = self._mgf_over_first_prior()
        return digits_lost(order, -rate, self.log_abs + log_norm)

    @functools.cached_property
    def _centred(self):
        """The posterior about its peak, or `None` where `_log_ratio` is accurate."""
        if self._digits_lost <= DEFAULT_TOL:
            return None
        order, prior, rate, _ = self._mgf_over_first_prior()
        tol = self._deriv_kwargs.get("tol", DEFAULT_TOL)
        return CentredPosterior(prior, order, -rate, tol)

    def _centred_for(self, method):
        """`_centred` for the methods that use it. Any other loses the digits."""
        if method in {"auto", "expectation"}:
            return self._centred
        if self._digits_lost > MAX_LOSS:
            raise ValueError(
                f"method='{method}' gives this posterior quantity a relative error of "
                f"about {self._digits_lost:.0e}, and the limit is {MAX_LOSS:g}. It is "
                "a ratio of two derivatives with large logarithms. Use method='auto', "
                "which integrates the density about the peak of the posterior."
            )
        return None

    @functools.cached_property
    def _integrated_log_abs(self):
        """The normalising constant by the route that integrates the density.

        The CDF divides an integral of the density by it. For a large count the
        logarithms are large, and only the rounding of two integrals cancels.
        """
        if self.derivative_route != "analytic":
            return self.log_abs
        return self._deriv_numeric(-self.b, u=np.inf, complete=False)[0]

    def _require_iMGF(self, symbolic=False):
        """Refuse a CDF that differentiates an incomplete MGF the prior lacks.

        The default route integrates the density up to the truncation point and
        needs no formula, unless the result is to be `symbolic`.
        """
        integrates = self.method.lower() in {"auto", "expectation"} and not symbolic
        if not integrates and not self.prior.has_iMGF():
            raise RuntimeError(missing_formula(self.prior, "incomplete MGF"))

    @functools.cached_property
    def _posterior_table(self):
        """The posterior density tabulated over its mass, for a numeric posterior."""
        return PosteriorTable(self.prior, self.a, -self.b)

    # ========================================================
    # POSTERIOR DENSITY
    # ========================================================

    def post_density(self, theta_val=None, log=True):
        """Compute the posterior density (or log-density) at ``theta_val``.

        Respects the **symbol-numeric principle**: if ``theta_val`` carries
        free symbols (canonically :data:`jumufraktiv.symbols.theta`) or the
        prior has free hyperparameters, a SymPy expression is returned;
        otherwise a numeric scalar or array is returned.

        Parameters
        ----------
        theta_val : scalar, array-like, or sympy.Expr, optional
            Evaluation point(s). The density is zero outside ``(0, inf)``.
            ``NaN`` is refused. For symbolic output, pass
            :data:`jumufraktiv.symbols.theta` or leave as ``None`` when the
            derivative is symbolic.
        log : bool, default True
            If ``True``, return the log-density; otherwise the ordinary
            density.

        Returns
        -------
        float, numpy.ndarray, or sympy.Expr
            Scalar float for scalar numeric input, array matching the shape of
            ``theta_val`` for array-like input, or SymPy expression when free
            symbols remain.

        Notes
        -----
        The posterior density is

        .. math::

           p(\\theta \\mid y) = \\frac{p(\\theta)\\,\\theta^a e^{-b\\theta}}
                                    {\\mathrm{D}^a M(t)\\big|_{t=-b}}.

        With free hyperparameters, a scalar ``theta_val`` returns an
        expression and an array raises ``RuntimeError``.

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
                    raise ValueError(
                        f"Prior '{self.prior.name}' does not provide a symbolic "
                        "density. Pass a numeric `theta_val`."
                    )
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

        order, prior, rate, log_norm = self._mgf_over_first_prior()
        log_post = _posterior_log_density(
            prior, order, rate, self.log_abs + log_norm, theta_arr, self._centred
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
        """Compute the posterior CDF :math:`F(\\Theta \\le u \\mid y)` (or log-CDF).

        Respects the **symbol-numeric principle**: passing a symbolic
        ``u_val`` (canonically :data:`jumufraktiv.symbols.u`) or using free
        hyperparameters returns a SymPy expression, which requires a closed
        form of the incomplete-MGF derivative. For numeric inputs, ``t = -b``
        is held fixed and ``u_val`` is evaluated as a single batch.

        Parameters
        ----------
        u_val : scalar, array-like, or sympy.Expr, optional
            Upper limit(s) for the CDF. The CDF is zero at and below the start
            of the support. ``NaN`` is refused.
        log : bool, default True
            If ``True``, return the log-CDF; otherwise the ordinary CDF.

        Returns
        -------
        float, numpy.ndarray, or sympy.Expr
            Scalar float for scalar numeric input, array matching the shape of
            ``u_val`` for array-like input, or SymPy expression when free
            symbols remain.

        Raises
        ------
        RuntimeError
            If a symbolic CDF or an explicit differentiating ``method`` needs
            the prior's incomplete MGF (iMGF) and the prior does not provide
            one, or if the CDF evaluates as negative or greater than 1.
        ValueError
            If ``u_val`` contains ``NaN``, is ``None`` for a numeric posterior,
            or leaves free hyperparameters unresolved.

        Notes
        -----
        The posterior CDF is

        .. math::

           F(u \\mid y) = \\frac{\\mathrm{D}^a M_{\\mathrm{inc}}(t; u)}
                               {\\mathrm{D}^a M(t)}\\Big|_{t=-b},

        where :math:`M_{\\mathrm{inc}}` is the prior's incomplete MGF. With
        ``method='auto'`` the numerator is integrated from a positive density,
        needs no formula for :math:`M_{\\mathrm{inc}}`, and stays accurate deep
        in the lower tail. Explicit ``'symbolic'``, ``'bell'``, or ``'jax'``
        differentiate :math:`M_{\\mathrm{inc}}`, which can cancel severely in the
        lower tail.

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
        # ---- Symbolic path ----
        #
        # Deliberately not wrapped in `except Exception`: a failure inside
        # SymPy must reach the caller with its own message and traceback,
        # rather than as a generic "symbolic CDF computation failed".
        symbolic_u = isinstance(u_val, sp.Basic) and bool(u_val.free_symbols)
        self._require_iMGF(symbolic=self._is_symbolic or symbolic_u)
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
        if self.method not in {"auto", "expectation"}:
            lower *= 1.0 + 1e-13
        in_support = u_arr > lower
        log_ratio = np.full(u_arr.shape, -np.inf)
        if np.any(in_support):
            # A stand-in is evaluated wherever u is out of the support, and its
            # result discarded, so that the array stays one batched call.
            u_eval = np.where(in_support, u_arr, np.max(u_arr[in_support]))
            centred = self._centred_for(self.method)
            if centred is None:
                log_ratio = self._log_ratio(
                    self._deriv_numeric(-self.b, u=u_eval, complete=False),
                    "CDF",
                    self._integrated_log_abs,
                )
            else:
                log_ratio = centred.log_expectation(u=u_eval)
            log_ratio = np.where(in_support, log_ratio, -np.inf)
        # The slack covers the tolerance of the backends.
        if np.any(log_ratio > 1e-6):
            advice = (
                "Either the density has a narrow mode or a gap that the evidence "
                "missed, which `breakpoints` on the prior declares, or the count is "
                "too large for float64."
                if self.method.lower() in {"auto", "expectation"}
                else "Use method='auto'."
            )
            raise RuntimeError(
                f"Posterior CDF came out above 1 at u = "
                f"{np.ravel(u_arr)[np.argmax(log_ratio)]:g} with "
                f"method='{self.method}' -- numerical issue. {advice}"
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
        r"""Compute the posterior predictive density (or log-density) for new data.

        Respects the **symbol-numeric principle**: free hyperparameters in the
        prior yield symbolic expressions, while ``new_data`` itself must be
        numeric (see Raises).

        Parameters
        ----------
        new_data : scalar or array-like
            New numeric observation(s).
        log : bool, default True
            If ``True``, return the log predictive density; otherwise the
            ordinary density.
        individual : bool, default True
            If ``True``, return a predictive density for each element of
            ``new_data``. If ``False``, return the joint predictive density of
            all new observations together (not the product of marginals, since
            they share the latent parameter).
        parameter_scale : float or array-like, optional
            Positive multiple of ``theta`` for each new observation (scalar or
            one entry per element of ``new_data``). Defaults to the posterior's
            scale when that is a scalar, and is required when the posterior was
            built with an array of scales.
        **kwargs
            Additional known parameters forwarded to the likelihood (for
            example ``scale`` for Poisson or ``shape`` for Gamma). Omitted
            parameters reuse the values stored at construction unless those
            were given as one value per observation, in which case new values
            must be passed.

        Returns
        -------
        float, numpy.ndarray, sympy.Expr, or list of sympy.Expr
            Scalar float (or SymPy expression) when ``new_data`` is scalar,
            ``individual=False``, or a length-1 array/list. Otherwise a 1-D
            NumPy array of length ``len(new_data)``, or a list of SymPy
            expressions when hyperparameters remain free.

        Raises
        ------
        NotImplementedError
            If ``new_data`` is a :class:`sympy.Symbol`, because a symbolic
            observation produces a symbolic derivative order.
        ValueError
            If a known parameter or ``parameter_scale`` was given as an array
            at construction and is not supplied for the new data, or if array
            lengths do not match ``new_data``.
        RuntimeError
            If a predictive density evaluates as negative or undefined.

        Notes
        -----
        For a new observation :math:`y_{\mathrm{new}}`, the predictive density is

        .. math::

           p(y_{\mathrm{new}} \mid y)
               = c(y_{\mathrm{new}})\,
                 \frac{\mathrm{D}^{a + a(y_{\mathrm{new}})}
                       M(-b - b(y_{\mathrm{new}}))}
                      {\mathrm{D}^{a} M(-b)}.

        The combined order ``a + a(y_new)`` can be an integer even when ``a``
        is fractional. For ``method='scipy'`` and ``method='mpmath'``, integer
        combined orders are routed through ``integer_method``.

        On a numeric posterior, array ``new_data`` is evaluated in a single
        batch; on a symbolic posterior with ``individual=True``, elements are
        evaluated one at a time.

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

        centred = self._centred_for(self.method)
        if centred is None:
            log_ratio = self._log_ratio(
                self._combined_derivative(self.a + a_vals, -(self.b + b_vals)),
                "predictive density",
            )
        else:
            log_ratio = centred.log_expectation(q=a_vals, r=-b_vals)
        log_pred_vals = log_c_vals + log_ratio
        result = log_pred_vals if log else np.exp(log_pred_vals)

        return float(result[0]) if scalar_input or not individual else result

    def _combined_derivative(self, orders, t_values):
        """``(log_abs, sign)`` of the prior's MGF derivatives, one per pair."""
        log_abs = np.empty(orders.shape, dtype=float)
        sign = np.empty(orders.shape, dtype=float)

        # Orders that a fractional-only backend refuses.
        int_tol = self._deriv_kwargs.get("int_tol", 1e-12)
        whole = np.zeros(orders.shape, dtype=bool)
        if self.method in {"scipy", "mpmath"}:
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
        """Compute the posterior moment-generating function (MGF) at ``r_val``.

        Respects the **symbol-numeric principle**: passing a SymPy symbol
        (canonically :data:`jumufraktiv.symbols.r`) or using free
        hyperparameters returns a SymPy expression when the posterior derivative
        is symbolic. Numeric inputs are evaluated as a vectorised batch.

        Parameters
        ----------
        r_val : scalar, array-like, sympy.Expr, or None
            Evaluation point(s) for the posterior MGF. Passing ``None`` returns
            a symbolic expression in ``r`` when the posterior derivative is
            symbolic, and raises ``ValueError`` otherwise.
        log : bool, default True
            If ``True``, return the log-MGF; otherwise the ordinary MGF.

        Returns
        -------
        float, numpy.ndarray, or sympy.Expr
            Scalar float for scalar numeric input (and for a length-1 array/list
            when the posterior derivative is symbolic), array matching the shape
            of ``r_val`` for other array-like inputs, or SymPy expression when
            free symbols remain or ``r_val`` is ``None``.

        Raises
        ------
        ValueError
            If ``r_val`` is ``None`` on a numeric posterior, contains ``NaN``,
            or lies outside the MGF's domain of convergence.
        NotImplementedError
            If ``r_val`` is symbolic and the posterior has no symbolic
            derivative.
        RuntimeError
            If ``r_val`` is an array while hyperparameters remain free.

        Notes
        -----
        The posterior MGF is the ratio

        .. math::

           M_{\\mathrm{post}}(r) = \\frac{\\mathrm{D}^a M(r - b)}
                                         {\\mathrm{D}^a M(-b)},

        which equals ``1`` at ``r = 0``.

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
            if self.prior._mgf_symbols() is None:
                raise NotImplementedError(missing_formula(self.prior, "symbolic MGF"))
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

        centred = self._centred_for(self.method)
        if centred is None:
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
        else:
            log_ratio = centred.log_expectation(r=np.atleast_1d(r_arr))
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
        """Compute the posterior raw moment of order ``q``.

        Respects the **symbol-numeric principle**: free hyperparameters produce
        a SymPy expression (or a list of expressions for array ``q``). The
        order ``q`` itself must be numeric. Emits a ``RuntimeWarning`` for
        orders above 4.

        Parameters
        ----------
        q : scalar or array-like
            Moment order(s), integer or fractional, satisfying ``a + q >= 0``.
        numerator_method : str, default 'auto'
            Backend passed to
            :func:`~jumufraktiv.derivativeDispatch.mgfDerivative`. ``'auto'``
            integrates the density when the posterior was built with
            ``method='numeric'`` or ``'expectation'``.
        log : bool, default True
            If ``True``, return the log-moment; otherwise the ordinary moment.

        Returns
        -------
        float, numpy.ndarray, sympy.Expr, or list of sympy.Expr
            Scalar float for scalar numeric input, array matching the shape of
            ``q`` for array-like input, or SymPy expression(s) if
            hyperparameters remain free.

        Raises
        ------
        NotImplementedError
            If ``q`` contains free symbols.
        ValueError
            If ``q`` contains ``NaN`` or the moment does not exist.

        Notes
        -----
        The posterior raw moment is

        .. math::

           \\mathbb{E}[\\Theta^q \\mid y]
               = \\frac{\\mathrm{D}^{a+q} M(t)}{\\mathrm{D}^{a} M(t)}\\Big|_{t=-b}.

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

        # A posterior built without closed forms does not use one here either.
        if self.method == "expectation" and numerator_method.lower() == "auto":
            numerator_method = self.method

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
        elif centred := self._centred_for(canonical_method(numerator_method)):
            log_ratio = centred.log_expectation(q=q_arr)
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
        """Compute central moments of the posterior distribution.

        Supported orders are 1, 2 (variance), 3 (unnormalised skewness), and
        4 (unnormalised kurtosis). Order 1 is
        :math:`\\mathbb{E}[\\Theta - \\mathbb{E}[\\Theta]] = 0`, returning
        ``0`` (or ``(-inf, 1)`` when ``log=True``); call
        :meth:`post_raw_moment` with ``q=1`` for the posterior mean.

        Parameters
        ----------
        order : int or sequence of int, optional
            Central moment order(s). If ``None`` (default), computes orders 1
            through 4 and returns a dict. If a single integer, returns a single
            result.
        log : bool, default True
            If ``True``, return ``(log_abs, sign)`` where ``log_abs`` is
            ``log(|moment|)`` and ``sign`` is ``+1`` or ``-1``. If ``False``,
            return the ordinary central moment.
        numerator_method : str, default 'auto'
            ``'auto'``, ``'expectation'`` or ``'numeric'`` integrates the central
            moment directly against the posterior density. Any other backend is passed
            to :meth:`post_raw_moment`, and central moments are formed from raw
            moments.

        Returns
        -------
        tuple, float, sympy.Expr, or dict
            For a scalar ``order``, returns ``(log_abs, sign)`` when
            ``log=True`` or a float (or SymPy expression) when ``log=False``.
            For ``order=None`` or a sequence, returns a dict mapping each
            requested order to its result.

        Raises
        ------
        ValueError
            If an order is outside ``{1, 2, 3, 4}``, or if rounding or
            cancellation leaves too few significant digits.

        Notes
        -----
        The central moment of order :math:`k` is

        .. math::

           \\mu_k = \\int (\\theta - \\mu_1)^k\\, p(\\theta \\mid y)\\, d\\theta.

        With an explicit ``numerator_method``, free hyperparameters, or
        ``b = 0`` with a heavy-tailed prior, it is computed via the binomial
        expansion in raw moments, which can cancel when the posterior is narrow
        relative to its mean.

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
        if not self._is_symbolic and canonical_method(numerator_method) in {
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
        """Compute quantiles (inverse CDF) for given probabilities.

        Numerically inverts the posterior CDF ``F(u) = p`` on the log scale
        using vectorised root-finding. Supports scalar and array inputs and
        builds a narrow bracket from the tabulated posterior density when none
        is supplied.

        Parameters
        ----------
        p : float or array-like
            Probabilities strictly between 0 and 1.
        root_method : str, default 'auto'
            Root-finding method passed to
            :func:`~jumufraktiv.root_finding.solve_root`:

            - ``"auto"`` (default) and ``"bisectioned-newton-np"``: safeguarded
              Newton steps inside a bracket.
            - ``"bisection-np"``: bisection.
            - ``"newton-np"``: pure Newton steps without a bracket.

            JAX methods are refused because they cannot trace the NumPy CDF.
        lower, upper : float or array-like, optional
            Search interval bounds. Either may be given alone; omitted bounds
            come from the posterior density table.
        x0 : float or array-like, optional
            Initial guess for Newton-based methods. Defaults to the quantile of
            the posterior density table.
        maxiter : int, default 100
            Maximum number of root-finding iterations.
        tol : float, default 1e-8
            Tolerance on the logarithm of the smaller tail probability
            (``p`` below the median and ``1 - p`` above it).
        rel_tol : float, default 1e-8
            Relative step tolerance for Newton methods.
        **kwargs
            Additional keyword arguments passed to
            :func:`~jumufraktiv.root_finding.solve_root`.

        Returns
        -------
        float or numpy.ndarray
            Quantiles satisfying ``F(q) = p``, matching the shape of ``p`` (a
            Python float when ``p`` is scalar).

        Raises
        ------
        ValueError
            If any probability is outside ``(0, 1)``, if hyperparameters remain
            free, if ``root_method`` is a JAX method, or if the bracket does
            not contain the quantile.
        RuntimeError
            If root-finding does not converge within ``maxiter``, or if the
            posterior has an explicit differentiating ``method`` and the prior
            does not provide an incomplete MGF.

        Notes
        -----
        This method is numeric only. Below the median it solves
        ``log F(x) = log p``, and above it ``log(1 - F(x)) = log(1 - p)`` so
        both tails retain accuracy. Where ``1 - F(x) < 1e-4``, the upper tail
        is integrated directly from the posterior density.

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
        # Both can be the same float64 where the posterior is narrower than that.
        high = np.maximum(high, np.nextafter(low, np.inf))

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
        """Generate posterior samples using inverse transform sampling.

        Applies :meth:`post_quantile` to uniform random variates in ``(0, 1)``.
        Evaluation is vectorised across all draws.

        Parameters
        ----------
        n : int, optional
            Number of samples to draw. Ignored if ``u`` is provided.
        u : array-like, optional
            Uniform variates in ``(0, 1)`` used directly as quantile
            probabilities. When given, ``n`` and ``rng`` are ignored.
        root_method : str, default 'auto'
            Root-finding method passed to :meth:`post_quantile`.
        rng : numpy.random.Generator, int, or None, optional
            Source of uniform variates when ``u`` is omitted. Pass a
            ``Generator`` or integer seed for reproducibility; ``None`` uses
            fresh entropy.
        **kwargs
            Additional keyword arguments forwarded to :meth:`post_quantile`
            (for example ``maxiter``, ``tol``, ``lower``, ``upper``).

        Returns
        -------
        numpy.ndarray
            Posterior draws with shape ``(n,)`` when ``n`` is given, or the
            shape of ``u`` when ``u`` is supplied.

        Notes
        -----
        Uses :math:`X = F^{-1}(U)` with :math:`U \\sim \\mathrm{Uniform}(0, 1)`,
        exact up to the numerical accuracy of :meth:`post_quantile`.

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
        """Compute central (equal-tailed) credible intervals for the posterior.

        For a credible level :math:`\\alpha \\in (0, 1)`, returns
        :math:`[F^{-1}((1-\\alpha)/2),\\, F^{-1}((1+\\alpha)/2)]`, leaving equal
        probability mass in each tail.

        Parameters
        ----------
        level : float or array-like, default 0.95
            Credible level(s) strictly in ``(0, 1)``. Array inputs must be
            one-dimensional.
        root_method : str, default 'auto'
            Root-finding method passed to :meth:`post_quantile`.
        **kwargs
            Additional keyword arguments forwarded to :meth:`post_quantile`
            (for example ``maxiter``, ``tol``, ``lower``, ``upper``).

        Returns
        -------
        tuple of (float, float) or numpy.ndarray
            ``(lower, upper)`` as Python floats when ``level`` is scalar, or an
            array of shape ``(len(level), 2)`` where each row is
            ``[lower, upper]`` when ``level`` is 1-D.

        Raises
        ------
        ValueError
            If ``level`` is not a scalar or 1-D array, or if any entry lies
            outside ``(0, 1)``.
        RuntimeError
            As :meth:`post_quantile`.

        Notes
        -----
        All endpoint quantiles are evaluated in a single vectorised call to
        :meth:`post_quantile`.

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
        r"""Convert the posterior distribution into an :class:`~jumufraktiv.MGFPrior`.

        Returns
        -------
        MGFPrior
            A compiled prior object representing the current posterior, usable
            in subsequent sequential updates.

        Notes
        -----
        - The posterior density is
          :math:`p(\theta)\,\theta^a e^{-b\theta} / \mathrm{D}^a M(-b)`. For a
          numeric posterior, the returned prior evaluates it in log space from
          the original prior's log density across any number of updates.
        - The symbolic density is built lazily where the original prior has one,
          and the symbolic MGF where the posterior derivative is symbolic.
          Without a symbolic MGF, the returned prior serves ``method='auto'``
          and ``method='expectation'``, and ``method='analytic'`` if the
          original prior has a closed form.
        - An incomplete MGF is retained when the original prior has one and the
          posterior is numeric. ``method='auto'`` and ``method='expectation'``
          compute :meth:`post_cdf`, :meth:`post_quantile`,
          :meth:`post_interval`, and :meth:`post_sample` without it.
        - ``mgf_finite_below`` shifts upward by ``b``. All moments are finite
          once ``b > 0``; at ``b = 0``, ``max_finite_moment`` decreases by
          ``a``.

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
        """Perform a sequential Bayesian update with new observations.

        Treats the current posterior as the prior for ``new_data`` via
        :meth:`to_prior_object` and returns a new :class:`MGFDerivative`.

        Parameters
        ----------
        new_data : array-like, shape (m,)
            New observations to condition on.
        **kwargs
            Arguments passed to the new :class:`MGFDerivative` constructor,
            defaulting to the current object's settings where applicable (see
            Other Parameters).

        Other Parameters
        ----------------
        method : str, optional
            Derivative backend for the updated posterior. Defaults to
            ``self.method``.
        likelihood : str, optional
            Likelihood name. Defaults to ``self.likelihood``.
        simplify : bool, optional
            Whether to simplify symbolic expressions. Defaults to
            ``self.simplify``.
        log : bool, optional
            Whether ``evidence()`` returns ``log p(y_new | y)``. Defaults to
            ``self.log``.
        parameter_scale : float or array-like, optional
            Positive multiple(s) of ``theta`` for ``new_data``. Defaults to the
            current scale when scalar, and is required when the current scale
            is an array.

        Returns
        -------
        MGFDerivative
            Updated posterior object conditioned on ``new_data``.

        Raises
        ------
        ValueError
            If ``method`` differentiates the MGF or CGF when this posterior has
            no symbolic derivative (for example, a fractional-order posterior
            under ``method='auto'`` or a posterior built with a numeric
            backend), or if a stored array parameter (likelihood parameter or
            ``parameter_scale``) is not supplied for ``new_data``.

        Notes
        -----
        When ``likelihood`` is unchanged, known likelihood parameters keep
        their construction values unless overridden (array parameters must be
        supplied again). When ``method`` is unchanged, derivative backend
        options are likewise preserved unless overridden.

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
        requested = canonical_method(method)
        differentiating = {"symbolic", "bell", "jax", "scipy", "mpmath"}
        if not self._deriv_is_symbolic and requested in differentiating:
            if self.prior._mgf_symbols() is None:
                raise ValueError(missing_formula(self.prior, "symbolic MGF"))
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
        if requested == self.method:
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
