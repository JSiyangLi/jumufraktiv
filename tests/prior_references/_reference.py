"""What the shared tests need to know about one registry prior."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, kw_only=True)
class PriorReference:
    """Reference data of one registry prior, written without the package.

    Three groups of tests use hyperparameters of their own, so that a value which
    works in one place by coincidence does not work in all of them.
    """

    #: The name the prior is registered under.
    name: str

    #: The hyperparameters most tests use.
    params: dict[str, Any]
    #: The density at `params`, for one ``mpf``. It is asked only inside `points`.
    density: Callable
    #: Where quadrature must split: the ends of the support and any jump. The ends
    #: matter, because outside them the truncated integral captures no new mass
    #: and the CDF must be flat rather than merely close.
    points: tuple
    #: The supremum of `t` with ``M(t) < inf`` at `params`. It is a property of the
    #: prior alone, which is why it is declared on the prior rather than derived
    #: from the data.
    mgf_finite_below: float

    #: Hyperparameters, and the `support` and `breakpoints` the prior declares there.
    declared: tuple[dict[str, Any], tuple[float, float], tuple[float, ...]]

    #: For the predictive: hyperparameters, density and points that split the support.
    predictive: tuple[dict[str, Any], Callable, list]

    #: For the marginal likelihoods, which are integrated in NumPy: ``params``, the
    #: vectorised ``logpdf``, and ``log_support``, the range of ``log(theta)`` that
    #: holds the posterior mass.
    marginal: dict[str, Any]

    #: Whether the density integrates to 1.
    proper: bool = True
    #: Whether the prior supplies `mgf_sym`, which explicit backends differentiate.
    symbolic_mgf: bool = True
    #: Whether SymPy finds a closed form of the fractional derivative of `mgf_sym`.
    symbolic_fractional: bool = False
    #: Whether the prior supplies the six forms of the incomplete MGF.
    incomplete_mgf: bool = True
    #: Whether the prior declares `log_mgf_derivative`.
    log_mgf_derivative: bool = False
