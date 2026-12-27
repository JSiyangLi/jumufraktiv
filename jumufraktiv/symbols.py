"""Canonical SymPy symbols for symbolic computations in ``jumufraktiv``.

This module defines the shared SymPy symbols used across moment-generating
functions, densities, and posterior expressions:

- ``t``: variable in the MGF domain (Laplace transform variable).
- ``theta``: positive latent parameter in the parameter space.
- ``r``: variable for the posterior MGF.
- ``u``: upper limit for CDF evaluation (incomplete MGF).
- ``q``: moment order for raw moments.

Import these symbols here rather than redefining them locally, because two
SymPy symbols with the same name constructed with different assumptions do
not substitute for each other. Use :func:`param` to construct positive real
hyperparameter symbols.

Examples
--------
>>> from jumufraktiv.symbols import t, theta, r, u, q, param
>>> alpha = param('alpha')
>>> beta = param('beta')
>>> mgf_expr = (beta / (beta - t)) ** alpha   # Gamma MGF
"""

import sympy as sp

# ============================================================
# Global canonical symbols
# ============================================================
#: Transform variable (MGF and CGF domain).
t = sp.Symbol("t", real=True)

#: Latent parameter (strictly positive real parameter space).
theta = sp.Symbol("theta", positive=True, real=True)

#: Posterior MGF evaluation variable.
r = sp.Symbol("r", real=True)

#: Upper truncation limit for the incomplete MGF (CDF evaluation point).
u = sp.Symbol("u", real=True)

#: Moment order variable for raw moments.
q = sp.Symbol("q", real=True)

# ============================================================
# Parameter symbol factory (important for extensibility)
# ============================================================


def param(name: str):
    """
    Create a symbolic parameter with real and positive assumptions.

    This function is a factory for creating SymPy symbols that represent
    parameters in prior distributions (e.g., shape, scale, rate). It ensures
    that the symbols are declared as real and positive, which helps SymPy
    with simplification and integration.

    Parameters
    ----------
    name : str
        Name of the parameter (e.g., 'alpha', 'beta', 'xi').

    Returns
    -------
    sympy.Symbol
        A SymPy symbol with the given name, with assumptions ``real=True``
        and ``positive=True``.

    Notes
    -----

    - This function is used in prior factory functions to create symbolic
      representations of hyperparameters.

    - The resulting symbols are later substituted with numeric values when
      a prior is instantiated with concrete parameters.

    - The canonical variables for MGF and CDF are ``t``, ``theta``, ``r``,
      and ``u``, which are defined separately in this module.

    Examples
    --------
    >>> from jumufraktiv.symbols import param
    >>> alpha = param('alpha')
    >>> beta = param('beta')
    >>> expr = (beta / (beta - t)) ** alpha   # symbolic MGF of Gamma
    """
    return sp.Symbol(name, real=True, positive=True)


def substitute_params(expr, params):
    """Replace symbols of ``expr`` named in ``params`` with their values.

    Parameters
    ----------
    expr : sympy.Expr
        Any SymPy expression.
    params : dict or None
        Hyperparameter values keyed by symbol name.

    Returns
    -------
    sympy.Expr
        ``expr`` with matching symbols substituted and all others left free.
    """
    params = params or {}
    return expr.subs(
        {sym: params[sym.name] for sym in expr.free_symbols if sym.name in params}
    )
