"""Unified container for moment-generating function (MGF) priors.

This module defines :class:`MGFPrior`, a standardised container for prior
distributions in the MGF-marginalisable framework. It holds symbolic and
numeric representations of the prior MGF, CGF, and PDF, along with JAX
callables and optional incomplete MGF (iMGF) functions for truncated integrals.

Both registry construction (:meth:`MGFPrior.from_registry`) and manual
construction (:meth:`MGFPrior.as_MGFPrior`) are supported.

Examples
--------
>>> # Build from registry
>>> gamma_prior = MGFPrior.from_registry('gamma', params={'alpha': 2.0, 'beta': 3.0})
>>> float(gamma_prior.mgf(-1.0))
0.5625

>>> # Manual construction with symbolic expressions
>>> from jumufraktiv.symbols import t, theta
>>> prior = MGFPrior(mgf_sym=(1 - t)**(-2), pdf_sym=theta * sp.exp(-theta))
>>> prior = prior.as_MGFPrior()
>>> float(prior.mgf(-0.5))
0.4444444444444444
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np
import sympy as sp

from jumufraktiv.numeric_expectation import check_integral_exists, expectationDeriv
from jumufraktiv.registry import (
    _as_floats,
    _available_priors,
    get_prior,
    make_prior_spec,
)
from jumufraktiv.special import LAMBDIFY_NAMESPACE
from jumufraktiv.symbols import substitute_params, t, theta


def _log_density_expression(pdf_sym):
    """The log of a symbolic density, with its powers and exponentials taken out.

    Parameters
    ----------
    pdf_sym : sympy.Expr
        Density in the canonical symbol `theta`, possibly a `Piecewise`.

    Returns
    -------
    sympy.Expr
        ``a*log(theta) - b*theta + ...`` where the density is a product, so that
        it stays finite where ``theta**a`` leaves the range of float64.
    """

    def log_of(expr):
        if expr == 0:
            return -sp.oo
        expanded = sp.N(sp.expand_log(sp.log(expr)))
        # Splitting off a factor of unknown sign can leave log(-1).
        return sp.log(expr) if expanded.has(sp.I) else expanded

    folded = sp.piecewise_fold(pdf_sym)
    if isinstance(folded, sp.Piecewise):
        return sp.Piecewise(*((log_of(expr), cond) for expr, cond in folded.args))
    return log_of(folded)


def missing_formula(prior, formula):
    """The message for a request to differentiate a form the prior lacks.

    Parameters
    ----------
    prior : MGFPrior
        The prior, quoted by name.
    formula : str
        What is missing, such as ``"symbolic MGF"``.

    Returns
    -------
    str
        The message, which names ``method='auto'``.
    """
    return (
        f"Prior '{getattr(prior, 'name', '?')}' provides no {formula} to "
        "differentiate. Use method='auto' with numeric arguments and "
        "hyperparameters, which needs only the prior's density."
    )


def refuse_improper(prior, quantity):
    """Raise if `prior` is improper, for a quantity that contains its constant.

    Parameters
    ----------
    prior : MGFPrior
        The prior, quoted by name.
    quantity : str
        What was asked for, such as ``"the evidence"``.

    Raises
    ------
    ValueError
        If ``prior.is_proper`` is false.
    """
    if not prior.is_proper:
        raise ValueError(
            f"Prior '{prior.name}' is improper: the integral of its density is "
            f"infinite, so the density has an arbitrary constant factor, and "
            f"{quantity} would contain it. The factor cancels in posterior "
            "quantities, which remain available."
        )


def _numeric_hyperparameters(params):
    """Convert the hyperparameters of a registry prior to finite floats.

    A registry factory evaluates its density numerically. A SymPy object without
    free symbols is a number and is converted: ``sp.Integer(2)`` arises from
    ordinary SymPy arithmetic. A one-dimensional sequence becomes a tuple, so the
    caller's list is not shared with the prior.

    Parameters
    ----------
    params : dict
        Values by name, as given by the caller.

    Returns
    -------
    dict
        The same names, with values that are floats or tuples of floats.

    Raises
    ------
    TypeError
        If a value has free symbols or cannot be converted. The message names
        every such value.
    ValueError
        If a value is infinite or nan, or is a sequence that is empty or not
        one-dimensional.
    """
    resolved: dict[str, float | tuple[float, ...]] = {}
    free_symbols: list[str] = []
    not_a_number: list[str] = []
    not_finite: list[str] = []

    for name, value in params.items():
        try:
            number = _as_floats(value)
        except ValueError as exc:
            raise ValueError(f"from_registry() cannot use {name}: {exc}.") from exc
        except TypeError:
            elements = value if np.ndim(value) else [value]
            if any(getattr(element, "free_symbols", None) for element in elements):
                free_symbols.append(name)
            else:
                # `sp.zoo` (complex infinity) has no float at all, and neither
                # does a string. Both land here rather than in `not_finite`,
                # which would report them as numbers of the wrong size.
                not_a_number.append(f"{name} ({type(value).__name__})")
            continue
        if not np.all(np.isfinite(number)):
            not_finite.append(name)
            continue
        resolved[name] = number

    if free_symbols:
        names = ", ".join(sorted(free_symbols))
        raise TypeError(
            f"from_registry() needs numeric hyperparameters; {names} "
            f"{'is' if len(free_symbols) == 1 else 'are'} symbolic. "
            "Registry priors compile a numeric density, which a free "
            "symbol cannot supply. For a prior whose hyperparameters stay "
            "free, build it directly -- MGFPrior(mgf_sym=..., "
            "pdf_sym=..., params={}).as_MGFPrior() -- and substitute "
            "the values later, or pass them through `params` to have them "
            "resolved."
        )

    if not_a_number:
        names = ", ".join(sorted(not_a_number))
        raise TypeError(
            f"from_registry() needs numeric hyperparameters; {names} "
            f"cannot be converted to a float."
        )

    if not_finite:
        names = ", ".join(sorted(not_finite))
        raise ValueError(
            f"from_registry() needs finite hyperparameters; {names} "
            f"{'is' if len(not_finite) == 1 else 'are'} not. An infinite "
            "or undefined hyperparameter builds a density that integrates "
            "to zero or to nan, and every quantity derived from it "
            "inherits that silently rather than raising."
        )
    return resolved


def _exponential(log_function):
    """The exponential of a function given by its logarithm."""

    def function(x):
        with np.errstate(over="ignore", under="ignore"):
            return np.exp(log_function(x))

    return function


# ============================================================
# Core container
# ============================================================


@dataclass
class MGFPrior:
    """Container for a prior distribution's MGF, CGF, and PDF.

    Holds both symbolic and numeric representations of a prior's
    moment-generating function (MGF), cumulant-generating function (CGF),
    and probability density function (PDF), together with JAX callables and
    optional incomplete MGF (iMGF) functions for truncated integrals.

    Notes
    -----
    Manual construction follows a two-step pattern:

    1. Create an instance with raw inputs (symbolic or backend).
    2. Call :meth:`as_MGFPrior` to compile and populate all callables.

    The registry route (:meth:`from_registry`) performs both steps
    automatically.

    The dataclass fields divide into three groups:

    - *Raw inputs*: ``name``, ``mgf_sym``, ``pdf_sym``, ``mgf_backend``,
      ``pdf_backend``, and ``params``.
    - *Domain declarations*: ``is_proper`` records whether the density has a
      finite integral; ``max_finite_moment`` and ``mgf_finite_below`` record
      where the prior's moments and MGF exist; ``support`` and
      ``breakpoints`` record where its density is positive and where it jumps
      or has separate modes.
    - *Compiled outputs*: ``mgf``, ``cgf``, ``mgf_jax``, ``cgf_jax``,
      ``pdf_func``, ``logpdf_func``, ``cgf_sym``, ``mgf_sym_out`` (registry
      route only), and the optional closed forms ``log_mgf_derivative`` and
      ``log_mgf_integer_derivative``.

    For an improper prior, every form of the MGF and the CGF holds the
    unnormalised Laplace transform and its logarithm, because the density has
    no normalising constant. See :meth:`unnormalized_laplace_transform`.

    Declaring ``support`` and ``breakpoints`` on a hand-built prior helps
    ``method="auto"``, which integrates the density. Without ``support``, the
    integrator scans ``theta`` from ``1e-290`` to ``1e290`` and raises if a
    narrowly supported density escapes the scan. Without ``breakpoints``, it
    can miss a mode or gap narrower than about a quarter of its position. The
    route compares the density integral against the supplied MGF (to about
    ``1e-7`` at the points in use) and raises if mass is missing there,
    though a feature negligible at those points and important at high order
    can still go unseen.

    The incomplete MGF attributes (``imgf``, ``logimgf``, ``imgf_jax``,
    ``logimgf_jax``, ``imgf_sym``, and ``logimgf_sym``) are set by
    :meth:`from_registry` where the prior's module declares them, and are
    ``None`` otherwise and on hand-built priors. Check with :meth:`has_iMGF`.
    ``post_cdf``, ``post_quantile``, ``post_interval``, and ``post_sample``
    need them for an explicit differentiating method and for a symbolic CDF.
    ``method="auto"`` and ``method="expectation"`` integrate the density up to
    the truncation point and work for every prior.

    Examples
    --------
    >>> # Manual symbolic prior
    >>> from jumufraktiv.symbols import t, theta
    >>> prior = MGFPrior(mgf_sym=(1 - t)**(-2), pdf_sym=theta * sp.exp(-theta))
    >>> prior = prior.as_MGFPrior()
    >>> prior.mgf(-0.5)
    0.4444444444444444

    >>> # Registry-based prior
    >>> gamma_prior = MGFPrior.from_registry(
    ...     'gamma', params={'alpha': 2.0, 'beta': 3.0}
    ... )
    >>> float(gamma_prior.mgf(-1.0))
    0.5625
    """

    #: Name of the prior distribution. Set by :meth:`from_registry` to the
    #: registry key, or ``"custom"`` for a prior built by hand.
    name: str = "custom"

    # -----------------------------
    # user inputs (raw layer)
    #
    # These carry `#:` comments rather than a NumPyDoc `Attributes` section in
    # the class docstring. Napoleon renders that section into `.. attribute::`
    # directives, which for a dataclass field collides with the one autodoc
    # already emits, and Sphinx warns about the duplicate.
    # -----------------------------

    # `as_MGFPrior` has two modes and takes the pairs whole: either both
    # symbolic fields or both backend ones. Supplying one of a pair raises
    # rather than falling back, since a prior with an MGF and no density
    # cannot serve the default route and one with a density and no MGF cannot
    # serve any differentiating backend.

    #: Symbolic expression for the MGF in :data:`jumufraktiv.symbols.t`.
    #: Required together with ``pdf_sym`` for symbolic construction mode.
    mgf_sym: sp.Expr | None = None

    #: Symbolic expression for the density in
    #: :data:`jumufraktiv.symbols.theta`. Required together with ``mgf_sym``.
    #: A density that vanishes outside a sub-interval of ``(0, inf)`` must
    #: say so via a :class:`sympy.Piecewise` expression.
    pdf_sym: sp.Expr | None = None

    #: Numeric MGF with signature ``(x, xp, **params)``, where ``xp`` is either
    #: ``numpy`` or ``jax.numpy``. Required together with ``pdf_backend`` for
    #: backend construction mode.
    mgf_backend: Callable | None = None

    #: Numeric density with the same signature as ``mgf_backend`` and required
    #: alongside it.
    pdf_backend: Callable | None = None

    #: Numeric hyperparameters (for example ``{'alpha': 2.0, 'beta': 3.0}``).
    #: :meth:`from_registry` substitutes them into the prior's symbolic
    #: expressions, and backend mode forwards them as ``**params``. Values must
    #: be finite real numbers, or one-dimensional sequences of them, which
    #: :meth:`from_registry` stores as tuples; free symbols are refused.
    params: dict[str, Any] | None = None

    #: Whether the density has a finite integral. ``False`` marks an improper
    #: prior, such as a flat density on an unbounded interval. The evidence of
    #: a model with such a prior is refused. Its moments and its transform at
    #: ``t >= 0`` do not exist, so ``max_finite_moment`` is set to 0 and
    #: ``mgf_finite_below`` to at most 0. An improper density that is not
    #: declared as such is not detected.
    is_proper: bool = field(default=True, kw_only=True)

    #: Strict supremum of orders ``a`` for which :math:`E[\Theta^a]` is finite.
    #: Consulted only at ``t = 0``, where :math:`D^a M(0) = E[\Theta^a]`. For
    #: ``t < 0`` the exponential dominates any polynomial and no moment
    #: condition is imposed. A proper prior with no finite moment of positive
    #: order, such as the log-Cauchy distribution, needs a tiny positive number
    #: such as ``5e-324``, because 0 is refused. Defaults to infinity.
    max_finite_moment: float = float("inf")

    #: Right endpoint (supremum) of the domain where ``M(t)`` is finite.
    #: ``M(t)`` is finite for every ``t`` strictly below this value; whether
    #: the endpoint itself is attained depends on the prior. Used by
    #: ``post_mgf``, where ``t = r - b`` moves right as ``r`` increases.
    #: Defaults to infinity.
    mgf_finite_below: float = float("inf")

    #: Smallest interval outside which the density is zero, given as
    #: ``(lower, upper)`` with ``0 <= lower < upper`` and ``upper`` possibly
    #: infinite. ``None`` (default) means unspecified.
    support: tuple[float, float] | None = None

    #: Interior points where the density jumps, has a kink, or separates modes.
    #: Each sub-interval between breakpoints is integrated separately.
    breakpoints: tuple[float, ...] = ()

    # -----------------------------
    # compiled outputs
    # -----------------------------
    #: Compiled numeric MGF callable ``f(t)`` using NumPy/SciPy.
    mgf: Callable | None = None

    #: Compiled numeric CGF callable ``log M(t)`` using NumPy/SciPy.
    cgf: Callable | None = None

    #: Compiled JAX MGF callable ``f(t)``.
    mgf_jax: Callable | None = None

    #: Compiled JAX CGF callable ``log M(t)``.
    cgf_jax: Callable | None = None

    #: Compiled numeric PDF callable ``p(theta)``.
    pdf_func: Callable | None = None

    #: Compiled numeric log-PDF callable ``log p(theta)``.
    logpdf_func: Callable | None = None

    #: Optional closed form for ``log D^a M(t)``, called as ``f(order, t)``
    #: with broadcastable arrays for any real ``order >= 0``. ``None`` when the
    #: prior declares no closed form. ``method="auto"`` uses it in place of
    #: quadrature, except at points where it returns ``nan`` or an infinity.
    log_mgf_derivative: Callable | None = None

    #: The same for whole orders only, for a prior whose closed form does not
    #: extend to fractional ones. Used at whole orders in preference to
    #: ``log_mgf_derivative``.
    log_mgf_integer_derivative: Callable | None = None

    #: MGF expression with ``params`` substituted (set by
    #: :meth:`from_registry`; ``None`` on hand-built priors and where the
    #: registry entry has no symbolic MGF).
    mgf_sym_out: Any = None

    #: Symbolic CGF expression ``log M(t)``, populated on construction where
    #: the prior has a symbolic MGF.
    cgf_sym: Any = None

    # The functions every compiled prior has, and those of the incomplete MGF.
    _COMPILED: ClassVar = (
        "mgf",
        "cgf",
        "mgf_jax",
        "cgf_jax",
        "pdf_func",
        "logpdf_func",
    )
    _INCOMPLETE: ClassVar = ("imgf", "logimgf", "imgf_jax", "logimgf_jax")
    # Without an annotation these are not fields of the dataclass.
    imgf = logimgf = imgf_jax = logimgf_jax = imgf_sym = logimgf_sym = None

    #: Whether :meth:`from_registry` built this prior. The module of a registry
    #: prior vouches for what the package checks on a prior built by hand: that
    #: the density is normalised where ``is_proper`` is true, that
    #: ``support`` and ``breakpoints`` are declared, and that the MGF belongs to
    #: the density.
    _is_registered: ClassVar = False

    #: The comparisons of the density with the MGF made so far; see
    #: `numeric_expectation._check_against_mgf`.
    _compared: ClassVar = None

    def __post_init__(self):
        """Check the domain declarations, and convert the ends of intervals."""
        if not self.is_proper:
            # M(t) is finite at some t < 0, so the mass is finite on every bounded
            # interval and infinite in the upper tail.
            self.max_finite_moment = 0.0
            self.mgf_finite_below = min(self.mgf_finite_below, 0.0)
        elif self.max_finite_moment <= 0.0:
            raise ValueError(
                f"Prior '{self.name}': max_finite_moment must be positive, got "
                f"{self.max_finite_moment!r}. A supremum of 0 does not say whether "
                "E[Theta^0] is finite. Set is_proper=False for an improper prior. "
                "For a proper prior with no finite moment of positive order, give a "
                "tiny positive number such as 5e-324."
            )
        elif self.mgf_finite_below < 0.0:
            raise ValueError(
                f"Prior '{self.name}': mgf_finite_below must not be negative, got "
                f"{self.mgf_finite_below!r}, because M(0) = 1 for a proper prior. "
                "Set is_proper=False for an improper prior."
            )

        lower, upper = 0.0, float("inf")
        if self.support is not None:
            lower, upper = (float(end) for end in self.support)
            if not 0.0 <= lower < upper or math.isinf(lower):
                raise ValueError(
                    "support must be (lower, upper) with 0 <= lower < upper, "
                    f"got {self.support!r}."
                )
            self.support = (lower, upper)

        self.breakpoints = tuple(sorted({float(point) for point in self.breakpoints}))
        if not all(lower < point < upper for point in self.breakpoints):
            raise ValueError(
                f"breakpoints must lie strictly inside the support ({lower:g}, "
                f"{upper:g}), got {self.breakpoints!r}."
            )

    # ============================================================
    # USER ROUTE: manual construction compiler
    # ============================================================
    def as_MGFPrior(self):
        """Compile raw symbolic or backend inputs into callable prior functions.

        Populates ``mgf``, ``cgf``, ``mgf_jax``, ``cgf_jax``, ``pdf_func``,
        and ``logpdf_func`` in place and returns ``self`` for chaining.

        Two construction modes are supported:

        1. **Symbolic mode**: when both ``mgf_sym`` and ``pdf_sym`` are set,
           values in ``params`` are substituted and expressions are compiled
           with ``sympy.lambdify`` for NumPy/SciPy and JAX. ``cgf_sym`` is set
           to ``log(mgf_sym)``.
        2. **Backend mode**: when both ``mgf_backend`` and ``pdf_backend`` are
           set, they are wrapped for ``xp=numpy`` and ``xp=jax.numpy``, and
           CGF and log-PDF are computed numerically.

        Returns
        -------
        MGFPrior
            The compiled prior object (``self``).

        Raises
        ------
        ValueError
            If neither a valid symbolic pair nor a valid backend pair is
            provided, or if only one member of a pair is given.

        Notes
        -----
        - Symbolic mode expects ``mgf_sym`` in
          :data:`jumufraktiv.symbols.t` and ``pdf_sym`` in
          :data:`jumufraktiv.symbols.theta`.
        - Backend mode expects callables with signature ``(x, xp, **params)``,
          where ``xp`` is either ``numpy`` or ``jax.numpy``.
        - ``params`` is copied when provided and forwarded to backend
          callables as keyword arguments.

        Examples
        --------
        >>> # Symbolic mode
        >>> from jumufraktiv.symbols import t, theta
        >>> prior = MGFPrior(
        ...     mgf_sym=(1 - t)**(-2),
        ...     pdf_sym=theta * sp.exp(-theta)
        ... )
        >>> prior = prior.as_MGFPrior()
        >>> prior.mgf(-0.5)
        0.4444444444444444

        >>> # Backend mode, for an exponential prior with rate 1
        >>> def mgf_backend(x, xp, **params):
        ...     return 1 / (1 - x)
        >>> def pdf_backend(x, xp, **params):
        ...     return xp.exp(-x)
        >>> prior = MGFPrior(mgf_backend=mgf_backend, pdf_backend=pdf_backend)
        >>> prior = prior.as_MGFPrior()
        >>> float(prior.mgf(-1.0))
        0.5
        """
        if self.params is not None:
            self.params = dict(self.params)

        # ----------------------------------------------------
        # CASE 1: symbolic input (both must be provided)
        # ----------------------------------------------------
        if self.mgf_sym is not None and self.pdf_sym is not None:
            self.mgf_sym = substitute_params(self.mgf_sym, self.params)
            self.pdf_sym = substitute_params(self.pdf_sym, self.params)
            self.cgf_sym = sp.log(self.mgf_sym)

            modules = [LAMBDIFY_NAMESPACE, "scipy", "numpy"]
            self.mgf = sp.lambdify(t, self.mgf_sym, modules=modules)
            self.cgf = sp.lambdify(t, self.cgf_sym, modules=modules)

            self.mgf_jax = sp.lambdify(t, self.mgf_sym, modules="jax")
            self.cgf_jax = sp.lambdify(t, self.cgf_sym, modules="jax")

            self.pdf_func = sp.lambdify(theta, self.pdf_sym, modules=modules)
            log_pdf = sp.lambdify(
                theta, _log_density_expression(self.pdf_sym), modules=modules
            )

            def logpdf_symbolic(x):
                # A Piecewise evaluates every branch at every point, including
                # those where the branch is not selected.
                with np.errstate(divide="ignore", invalid="ignore"):
                    return log_pdf(x)

            self.logpdf_func = logpdf_symbolic

            return self

        # ----------------------------------------------------
        # CASE 2: backend input (both must be provided)
        # ----------------------------------------------------
        if self.mgf_backend is not None and self.pdf_backend is not None:
            params = self.params or {}

            self.mgf = lambda tval: self.mgf_backend(tval, xp=np, **params)
            self.mgf_jax = lambda tval: self.mgf_backend(tval, xp=jnp, **params)
            self.cgf = lambda tval: np.log(self.mgf(tval))
            self.cgf_jax = lambda tval: jnp.log(self.mgf_jax(tval))

            def pdf(x):
                return self.pdf_backend(x, xp=np, **params)

            def logpdf(x):
                with np.errstate(divide="ignore"):
                    return np.log(pdf(x))

            self.pdf_func = pdf
            self.logpdf_func = logpdf

            return self

        # ----------------------------------------------------
        # ERROR: missing required pairs
        # ----------------------------------------------------
        if self.mgf_sym is not None or self.pdf_sym is not None:
            raise ValueError("Symbolic mode requires both mgf_sym and pdf_sym.")
        if self.mgf_backend is not None or self.pdf_backend is not None:
            raise ValueError("Backend mode requires both mgf_backend and pdf_backend.")
        raise ValueError(
            "Must provide either (mgf_sym, pdf_sym) or (mgf_backend, pdf_backend)."
        )

    @property
    def integer_derivative_shortcut(self) -> Callable | None:
        """Closed form for ``log D^a M(t)`` at whole orders, or ``None``.

        Called as ``f(order, t)`` with arrays that broadcast. It is
        ``log_mgf_integer_derivative`` where the prior declares one, and
        ``log_mgf_derivative`` otherwise.

        Examples
        --------
        >>> gamma = MGFPrior.from_registry("gamma", params={"alpha": 2, "beta": 3})
        >>> # M''(-1) = 2 * 3 * 3**2 / 4**4
        >>> print(f"{np.exp(gamma.integer_derivative_shortcut(2, -1.0)):.6f}")
        0.210938
        """
        if self.log_mgf_integer_derivative is not None:
            return self.log_mgf_integer_derivative
        return self.log_mgf_derivative

    @property
    def fractional_derivative_shortcut(self) -> Callable | None:
        """Closed form for ``log D^a M(t)`` at fractional orders, or ``None``.

        The derivative is the Liouville--Caputo one with lower terminal
        ``-inf``. Called as ``f(order, t)`` with arrays that broadcast.
        """
        return self.log_mgf_derivative

    def unnormalized_laplace_transform(self, t_val):
        r"""Integral of the density of an improper prior against an exponential.

        .. math::

           \int_0^\infty e^{t\theta}\, p(\theta)\, d\theta,

        with :math:`p` as the prior declares it. The density of an improper prior
        has an arbitrary constant factor, and so has this transform. The factor
        cancels in a ratio of two values, or of two derivatives.

        Parameters
        ----------
        t_val : float or array-like
            Evaluation point(s) below ``mgf_finite_below``, which is 0 for most
            improper priors.

        Returns
        -------
        float or numpy.ndarray
            The transform, in the shape of ``t_val``. It is ``inf`` or 0 where
            it leaves the range of float64, and ``cgf`` gives its logarithm.

        Raises
        ------
        ValueError
            If the prior is proper, whose transform is its MGF, or if ``t_val``
            is not below ``mgf_finite_below``.

        Examples
        --------
        >>> flat = MGFPrior.from_registry("heaviside", params={"k": 0.0})
        >>> flat.is_proper
        False
        >>> print(f"{flat.unnormalized_laplace_transform(-4.0):.6f}")   # 1 / 4
        0.250000
        """
        if self.is_proper:
            raise ValueError(
                f"Prior '{self.name}' is proper, so its transform is normalised. "
                "Use mgf(t)."
            )
        t_arr = np.asarray(t_val, dtype=float)[()]
        check_integral_exists(0.0, t_arr, np.inf, self)
        with np.errstate(over="ignore", under="ignore"):
            return self.mgf(t_arr)

    def _mgf_source(self, t_val):
        """The prior whose density and MGF the caller gave, and `t` on its scale."""
        return self, t_val

    # ============================================================
    # REGISTRY ROUTE: automatic construction
    # ============================================================
    @classmethod
    def from_registry(cls, prior_name, params=None, simplify=False):
        """Build a fully compiled prior object from the registry.

        Retrieves the prior specification from
        :data:`jumufraktiv.registry.PRIOR_REGISTRY` and returns a compiled
        :class:`MGFPrior`, including incomplete MGF (iMGF) callables when
        supplied by the registry entry. The numeric MGF and CGF of a prior whose
        module leaves them out are computed from its density by quadrature.

        Parameters
        ----------
        prior_name : str
            Name of the prior distribution as registered in
            :data:`jumufraktiv.registry.PRIOR_REGISTRY`.
        params : dict, optional
            Numeric hyperparameters for the prior (for example
            ``{'alpha': 2.0, 'beta': 3.0}``). Where a prior takes several values
            for one hyperparameter, give a one-dimensional sequence.
        simplify : bool, default False
            If ``True``, simplify the symbolic expressions with SymPy.

        Returns
        -------
        MGFPrior
            A compiled prior object with all callables populated.

        Raises
        ------
        ValueError
            If ``prior_name`` is unknown, if a hyperparameter is missing,
            unknown or out of range, or if the registry specification has no
            numeric density.
        TypeError
            If a hyperparameter is symbolic or not a number.

        Notes
        -----
        A registry entry must supply ``logpdf_func`` or ``pdf_func``. Everything
        else is optional. ``mgf_sym``, ``pdf_sym`` and the incomplete MGF
        (``imgf_sym``, ``imgf``, ``logimgf``, ``imgf_jax``, ``logimgf_jax``)
        stay ``None`` where they are left out, and a request that needs to
        differentiate one of them raises. ``mgf_jax`` and ``cgf_jax`` then raise
        ``NotImplementedError`` when called.

        Examples
        --------
        >>> gamma_prior = MGFPrior.from_registry(
        ...     'gamma', params={'alpha':2.0, 'beta':3.0}
        ... )
        >>> float(gamma_prior.mgf(-1.0))
        0.5625

        >>> # With symbolic simplification
        >>> prior = MGFPrior.from_registry(
        ...     'pareto', params={'alpha':0.5, 'xi':1.0}, simplify=True
        ... )
        """
        # ---------------------------------------------------------
        # Get the factory function and call it
        # ---------------------------------------------------------
        # Through `get_prior`, which loads the registry if nothing has yet.
        try:
            factory = get_prior(prior_name)
        except KeyError as exc:
            raise ValueError(
                f"Unknown prior '{prior_name}'. {_available_priors()}"
            ) from exc

        params = _numeric_hyperparameters(params or {})
        spec = make_prior_spec(**factory(params))

        # ---------------------------------------------------------
        # Symbolic forms
        # ---------------------------------------------------------
        mgf_sym = spec.get("mgf_sym")
        pdf_sym = spec.get("pdf_sym")
        imgf_sym = spec.get("imgf_sym")

        if simplify:
            mgf_sym, pdf_sym, imgf_sym = (
                None if expr is None else sp.simplify(expr)
                for expr in (mgf_sym, pdf_sym, imgf_sym)
            )

        # ---------------------------------------------------------
        # Build the object using the existing class
        # ---------------------------------------------------------
        obj = cls(
            name=prior_name,
            mgf_sym=mgf_sym,
            pdf_sym=pdf_sym,
            params=params,
            is_proper=spec.get("is_proper", True),
            max_finite_moment=float(spec.get("max_finite_moment", float("inf"))),
            mgf_finite_below=float(spec.get("mgf_finite_below", float("inf"))),
            support=spec.get("support"),
            breakpoints=spec.get("breakpoints", ()),
        )

        # The spec's functions are already compiled, so `as_MGFPrior` is not
        # needed. The incomplete MGF is None where the prior has none.
        for name in cls._COMPILED + cls._INCOMPLETE:
            setattr(obj, name, spec.get(name))
        obj._complete_from_density()
        obj._is_registered = True
        obj.log_mgf_derivative = spec.get("log_mgf_derivative")
        obj.log_mgf_integer_derivative = spec.get("log_mgf_integer_derivative")

        obj.mgf_sym_out = mgf_sym
        obj.cgf_sym = None if mgf_sym is None else sp.log(mgf_sym)
        obj.imgf_sym = imgf_sym
        obj.logimgf_sym = None if imgf_sym is None else sp.log(imgf_sym)

        return obj

    def _complete_from_density(self):
        """Fill in the compiled functions that a registry entry left out."""
        if self.logpdf_func is None:
            pdf = self.pdf_func

            def logpdf_func(x):
                with np.errstate(divide="ignore"):
                    return np.log(pdf(x))

            self.logpdf_func = logpdf_func
        if self.pdf_func is None:
            self.pdf_func = _exponential(self.logpdf_func)

        if self.cgf is None:
            self.cgf = lambda t_val: expectationDeriv(0.0, self, t_val)[0]
        if self.mgf is None:
            self.mgf = _exponential(self.cgf)

        def no_jax(*_):
            raise NotImplementedError(missing_formula(self, "JAX MGF"))

        self.mgf_jax = self.mgf_jax or no_jax
        self.cgf_jax = self.cgf_jax or no_jax

    def _mgf_symbols(self):
        """Free symbols of the symbolic MGF, or `None` if there is none."""
        return None if self.mgf_sym is None else self.mgf_sym.free_symbols

    # ============================================================
    # VALIDATION
    # ============================================================
    @staticmethod
    def is_MGFPrior(obj) -> bool:
        """Check whether an object provides all six compiled prior callables.

        Parameters
        ----------
        obj : object
            Object to inspect for ``mgf``, ``cgf``, ``mgf_jax``, ``cgf_jax``,
            ``pdf_func``, and ``logpdf_func``.

        Returns
        -------
        bool
            ``True`` if all six attributes are callable, otherwise ``False``.
        """
        return all(callable(getattr(obj, name, None)) for name in MGFPrior._COMPILED)

    # ============================================================
    # iMGF SUPPORT CHECK
    # ============================================================
    def has_iMGF(self) -> bool:
        """Check whether this prior provides complete incomplete MGF support.

        Returns
        -------
        bool
            ``True`` only if all six incomplete MGF attributes are present:
            ``imgf``, ``logimgf``, ``imgf_jax``, ``logimgf_jax``, ``imgf_sym``,
            and ``logimgf_sym``. The default method does not need them; see the
            class notes.
        """
        names = (*self._INCOMPLETE, "imgf_sym", "logimgf_sym")
        return all(getattr(self, name, None) is not None for name in names)
