"""Global registry for prior distributions in the MGF-marginalisable framework.

This module manages the registration and retrieval of prior factories.
Priors are registered using the :func:`register_prior` decorator, typically
inside the :mod:`jumufraktiv.MGFdictionary` subpackage. The registry is
lazily initialised on first use.
"""

import math

import numpy as np

#: Mapping from registered prior name to its factory callable.
PRIOR_REGISTRY = {}
_LOADED = False


# ============================================================
# Registration decorator (used by priors)
# ============================================================
def register_prior(name: str):
    """Decorator used inside ``MGFdictionary`` prior modules to register a prior.

    The decorated factory must accept a ``params`` dictionary and return a
    specification dictionary as produced by :func:`make_prior_spec`.

    Parameters
    ----------
    name : str
        Unique name of the prior (for example ``'gamma'`` or ``'pareto'``).

    Returns
    -------
    callable
        Decorator that registers the factory in :data:`PRIOR_REGISTRY`.

    Examples
    --------
    ::

        @register_prior("my prior")
        def my_factory(params):
            return make_prior_spec(...)
    """

    def decorator(fn):
        PRIOR_REGISTRY[name] = fn
        return fn

    return decorator


# ============================================================
# Initialization (IMPORTANT: explicit control point)
# ============================================================
def initialize():
    """Trigger import-time discovery of all priors.

    Imports :mod:`jumufraktiv.MGFdictionary`, which in turn imports all prior
    modules and runs their :func:`register_prior` decorators. It is safe to
    call multiple times, and every public function in this module calls it, so
    callers rarely need to.

    Individual prior modules are isolated: one that cannot import is recorded
    and warned about without preventing the others from registering. See
    :func:`failed_prior_modules`.

    Returns
    -------
    None

    Raises
    ------
    ImportError
        If the ``MGFdictionary`` subpackage itself cannot be imported. This is
        a packaging or installation fault rather than a missing optional
        dependency, so it is raised, unlike a failure in an individual prior
        module, which is recorded in ``FAILED_MODULES`` and only warned about.
    """
    global _LOADED

    if _LOADED:
        return

    # Deliberately not wrapped in try/except. A failure here means the
    # subpackage itself is broken or absent, which no caller can work around
    # and which must not be mistaken for "this prior does not exist".
    import jumufraktiv.MGFdictionary  # noqa: F401  (imported for its side effect)

    _LOADED = True


def failed_prior_modules():
    """
    Return the prior modules that failed to import, and why.

    Returns
    -------
    dict
        Maps module name (e.g. ``'paretoMGF'``) to the exception instance that
        stopped it. Empty when everything imported cleanly.

    Examples
    --------
    >>> from jumufraktiv import registry
    >>> registry.failed_prior_modules()
    {}
    """
    initialize()

    from jumufraktiv.MGFdictionary import FAILED_MODULES

    return dict(FAILED_MODULES)


# ============================================================
# Public API
# ============================================================
def get_prior(name: str):
    """
    Retrieve a registered prior factory by name.

    Parameters
    ----------
    name : str
        Name of the prior (as registered).

    Returns
    -------
    callable
        The prior factory function.

    Raises
    ------
    KeyError
        If the prior is not found in the registry.

    Examples
    --------
    >>> gamma_factory = get_prior('gamma')
    >>> spec = gamma_factory(params={'alpha':2.0, 'beta':3.0})
    """
    initialize()

    if name not in PRIOR_REGISTRY:
        raise KeyError(f"Prior '{name}' not found. {_available_priors()}")

    return PRIOR_REGISTRY[name]


def _available_priors():
    """Describe what is registered, for the message of a failed lookup.

    A prior can be absent because its module failed to import rather than
    because it does not exist, so the modules that failed are named as well.
    """
    message = f"Available: {sorted(PRIOR_REGISTRY)}"
    failed = failed_prior_modules()
    if failed:
        details = "; ".join(
            f"{module} ({type(exc).__name__}: {exc})"
            for module, exc in sorted(failed.items())
        )
        message += (
            f". Note that {len(failed)} prior module(s) failed to import, so "
            f"priors they define are missing from that list: {details}"
        )
    return message


def list_priors():
    """
    List all registered prior names.

    Returns
    -------
    list of str
        Names of all available priors.
    """
    initialize()
    return list(PRIOR_REGISTRY.keys())


def make_prior_spec(**kwargs):
    """Create a standard prior specification dictionary.

    Validates that a numeric density is present and returns the keyword
    arguments as a dictionary. Prior factories use this helper to produce a
    consistent structure expected by :class:`~jumufraktiv.MGFPrior`.

    Parameters
    ----------
    **kwargs : dict
        Must contain ``logpdf_func`` or ``pdf_func``, preferably the logarithm,
        because a density underflows in its tails. The other is derived where it
        is left out. Everything else is optional:

        - The numeric ``mgf`` and ``cgf``, computed from the density where they
          are left out, and their JAX forms ``mgf_jax`` and ``cgf_jax``.
        - The expressions ``mgf_sym`` and ``pdf_sym``.
        - The incomplete MGF: ``imgf``, ``logimgf``, ``imgf_jax``,
          ``logimgf_jax`` and ``imgf_sym``.
        - The domain fields ``max_finite_moment``, ``mgf_finite_below``,
          ``support`` and ``breakpoints``, whose defaults claim that every
          moment and the MGF at every ``t`` are finite.
        - ``is_proper=False`` for an improper prior. The moments and the
          transform at ``t >= 0`` are then taken to be infinite.
        - The closed forms ``log_mgf_derivative`` and
          ``log_mgf_integer_derivative``.

        See :class:`~jumufraktiv.MGFPrior` for details. A backend that
        differentiates a form the prior leaves out refuses it.

    Returns
    -------
    dict
        The validated specification dictionary.

    Raises
    ------
    ValueError
        If neither ``logpdf_func`` nor ``pdf_func`` is given.

    Notes
    -----
    ``pdf_func`` and ``logpdf_func`` take arrays and are called at every
    quadrature node. A factory that takes them from ``scipy.stats`` should freeze
    the distribution once and pass its methods, because constructing an
    ``rv_frozen`` instance per call is substantially slower than evaluating it.

    Examples
    --------
    >>> spec = make_prior_spec(
    ...     logpdf_func=lambda x: np.log(x) - x,
    ...     support=(0.0, np.inf),
    ...     mgf_finite_below=1.0,
    ... )
    """
    if kwargs.get("logpdf_func") is None and kwargs.get("pdf_func") is None:
        raise ValueError(
            "Missing required prior field: logpdf_func or pdf_func. A prior "
            "needs a numeric density."
        )
    return kwargs


def _as_floats(value):
    """A number as a float, or a one-dimensional sequence as a tuple of floats.

    Raises
    ------
    TypeError
        If the value, or an element of it, is not a number.
    ValueError
        If a sequence is empty or not one-dimensional.
    """
    try:
        ndim = np.ndim(value)
    except ValueError:  # Rows of different lengths.
        ndim = 2
    if ndim > 1 or (ndim == 1 and len(value) == 0):
        raise ValueError("a sequence must be one-dimensional and not empty")
    try:
        numbers = tuple(float(v) for v in (value if ndim else [value]))
    except (OverflowError, TypeError, ValueError) as exc:
        kind = type(value).__name__
        raise TypeError(f"{kind} cannot be converted to a float") from exc
    return numbers if ndim else numbers[0]


def read_hyperparameters(prior_name, params, names, positive=True, sequences=()):
    """Check a prior's hyperparameters and return them as floats.

    Prior factories call this on the ``params`` dictionary they receive.

    Parameters
    ----------
    prior_name : str
        Name of the prior, quoted in error messages.
    params : dict
        Hyperparameters by name. Values may be anything ``float`` accepts,
        including SymPy numbers.
    names : sequence of str
        The hyperparameters the prior accepts. All are required.
    positive : bool, default True
        Whether every hyperparameter must be strictly positive. A prior with
        a different domain passes ``False`` and checks its own condition.
    sequences : sequence of str, default ()
        Those of ``names`` that hold a one-dimensional sequence of numbers,
        such as the weights of a mixture. Every other one is a single number.

    Returns
    -------
    list of float or tuple of float
        The validated values, in the order of ``names``. A hyperparameter
        listed in ``sequences`` is a tuple of floats.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown, not finite, or not positive
        where that is required, or if a sequence is empty or not
        one-dimensional. The message names it.
    TypeError
        If a number is given for a sequence or a sequence for a number, or if
        a value is no number. The message names it.

    Examples
    --------
    >>> read_hyperparameters("gamma", {"beta": 3, "alpha": 2}, ("alpha", "beta"))
    [2.0, 3.0]
    >>> read_hyperparameters(
    ...     "mixture", {"weights": [1, 3]}, ("weights",), sequences=("weights",)
    ... )
    [(1.0, 3.0)]
    """
    problems = []
    missing = [name for name in names if name not in params]
    if missing:
        problems.append(f"missing {', '.join(missing)}")
    unknown = [str(name) for name in params if name not in names]
    if unknown:
        problems.append(f"unknown {', '.join(unknown)}")
    if problems:
        raise ValueError(
            f"Prior '{prior_name}' takes the hyperparameters {', '.join(names)}: "
            f"{'; '.join(problems)}."
        )

    values = []
    for name in names:
        try:
            value = _as_floats(params[name])
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Prior '{prior_name}': {name}: {exc}.") from exc
        if isinstance(value, tuple) != (name in sequences):
            wanted = "a sequence of numbers" if name in sequences else "a number"
            raise TypeError(
                f"Prior '{prior_name}': {name} must be {wanted}, got {value}."
            )
        numbers = value if name in sequences else (value,)
        if not all(math.isfinite(v) and (v > 0.0 or not positive) for v in numbers):
            wanted = "finite and greater than 0" if positive else "finite"
            raise ValueError(
                f"Prior '{prior_name}': {name} must be {wanted}, got {value}."
            )
        values.append(value)
    return values
