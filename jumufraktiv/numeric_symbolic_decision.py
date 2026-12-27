"""Decide between symbolic (SymPy) and numeric differentiation of a CGF.

A *low* order is differentiated symbolically and its operations are counted. The
premise is that a derivative already heavy at order 2 only gets worse. The
answer depends on the expression alone, so the same prior gets the same backend
on a busy machine.
"""

import logging

import sympy as sp

from jumufraktiv.symbolic_cache import cached_diff

logger = logging.getLogger(__name__)

#: Operations in the derivative of order 2 beyond which JAX takes over.
_MAX_OPERATIONS = 500


def suggest_symbolic(expr, symbol, order):
    """Return True if SymPy should supply the derivatives of ``expr``.

    Parameters
    ----------
    expr : sympy.Expr
        The CGF.
    symbol : sympy.Symbol
        Variable to differentiate with respect to.
    order : int
        The highest order that will be needed, at least 1.

    Returns
    -------
    bool
        ``True`` if the operation count of the derivative (capped at order 2)
        is below ``_MAX_OPERATIONS``; ``False`` otherwise or on error.
    """
    try:
        complexity = sp.count_ops(cached_diff(expr, symbol, min(order, 2)))
    except Exception as error:
        # The JAX path does not need the expression, whatever is wrong with it.
        logger.debug("Symbolic test failed (%s); recommending the numeric path.", error)
        return False
    logger.debug("The symbolic test derivative has %s operations.", complexity)
    return complexity < _MAX_OPERATIONS
