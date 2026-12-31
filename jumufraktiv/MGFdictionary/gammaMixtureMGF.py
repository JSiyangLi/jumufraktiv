r"""Finite gamma mixture prior MGF, CGF, incomplete MGF, and derivatives.

For weights :math:`w_k \ge 0` that sum to 1, shapes :math:`\alpha_k > 0` and
rates :math:`\beta_k > 0`, the density on :math:`\theta > 0` is

.. math::

   p(\theta) = \sum_k w_k\, \frac{\beta_k^{\alpha_k}}{\Gamma(\alpha_k)}\,
               \theta^{\alpha_k - 1} e^{-\beta_k \theta}.

Expectations are linear in the density, so the MGF, the incomplete MGF and the
derivative of the MGF at every real order are the same weighted sums of the
quantities of :mod:`~jumufraktiv.MGFdictionary.gammaMGF`. The sums are taken on
the log scale. The MGF is finite for :math:`t` below the smallest rate among the
components with positive weight, and every moment is finite. The density is
infinite at 0 if one of those components has a shape below 1.

With several shapes below about 0.1, part of the probability can lie at
:math:`\theta < 10^{-290}`, where the mixture is not one power law. The quadrature
behind the posterior CDF and central moments then raises an error. The CDF is
available with ``method="symbolic"``.

The mean is :math:`m = \sum_k w_k \alpha_k / \beta_k`. A frailty (a
positive random factor on a rate) usually has mean 1. Multiplying every rate by
:math:`m` divides :math:`\theta` by :math:`m`, which gives the mixture mean 1.

Examples
--------
>>> weights, shapes, rates = [0.8, 0.2], [2.0, 9.0], np.array([4.0, 1.5])
>>> mean = np.sum(weights * (shapes / rates))
>>> print(f"{mean:.2f}")
1.60
>>> frailty = MGFPrior.from_registry(
...     "gamma mixture",
...     params={"weights": weights, "alpha": shapes, "beta": mean * rates},
... )
>>> print(f"{np.exp(frailty.log_mgf_derivative(1, 0.0)):.2f}")
1.00
"""

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln

from jumufraktiv.MGFdictionary.gammaMGF import gamma_factory
from jumufraktiv.registry import make_prior_spec, read_hyperparameters, register_prior

#: Largest accepted distance of the sum of the weights from 1.
_WEIGHT_TOLERANCE = 1e-10

#: Breakpoints lie between these two values of ``log(theta)``, inside the range
#: that the quadrature accepts.
_LOG_THETA_RANGE = (-644.0, 644.0)

#: A component whose log ratio to another one is below this does not change their
#: sum in float64.
_LOG_NEGLIGIBLE = -37.0


def _jax_logsumexp(terms: list) -> jax.Array:
    """``log(sum(exp(terms)))`` in JAX, over the components.

    Taylor mode, which the ``jax`` backend uses, fails for the function of this name
    in JAX. The backend then nests gradients, which is slow at a high order.
    """
    stacked = jnp.stack(terms)
    largest = jax.lax.stop_gradient(jnp.max(stacked, axis=0))
    largest = jnp.where(jnp.isfinite(largest), largest, 0.0)
    return largest + jnp.log(jnp.sum(jnp.exp(stacked - largest), axis=0))


def _log_ratio(x: Any, offset: Any, rise: Any, fall: Any) -> np.ndarray:
    """Log of the ratio of two components at ``theta = e^x``."""
    with np.errstate(over="ignore"):
        return offset + rise * x - fall * np.exp(x)


def _breakpoints(
    log_weight: np.ndarray, alpha: np.ndarray, beta: np.ndarray
) -> list[float]:
    """Points that split the density into pieces the quadrature can resolve.

    In ``x = log(theta)`` the logarithm of each weighted component is concave. A
    breakpoint lies

    - where the largest component changes, so that on each piece the density is
      between one component and `K` times that component, and
    - where another component has its largest ratio to the largest one. A narrow
      component below a wide one then has its peak at the end of a piece, where
      the quadrature has a node.

    A likelihood multiplies every component by the same ``theta^a e^{-b theta}``.
    The ratios do not change, so the same points serve every posterior.

    Parameters
    ----------
    log_weight, alpha, beta : numpy.ndarray, shape (K,)
        Logs of the positive weights, shapes and rates.

    Returns
    -------
    list of float
        The points, as values of ``theta``, in increasing order.
    """
    level = log_weight + alpha * np.log(beta) - gammaln(alpha)
    here, end = _LOG_THETA_RANGE
    largest = int(np.argmax(level + alpha * here))
    points = []
    # Two of these curves cross at most twice, which limits the changes of the
    # largest of K curves to 2K - 2.
    for _ in range(2 * alpha.size - 1):
        curve = level - level[largest], alpha - alpha[largest], beta - beta[largest]
        _, rise, fall = curve

        # Each ratio is largest at its peak, or at the end of the range.
        peaked = (rise > 0) & (fall > 0)
        turn = np.log(np.where(peaked, rise, 1.0) / np.where(peaked, fall, 1.0))
        turn = np.where(peaked, np.clip(turn, here, end), end)
        top = _log_ratio(turn, *curve)

        # It starts at or below 1, so a component that overtakes the largest one
        # does so once before that.
        overtakes = (top > 0) & (turn > here)
        left, right = np.full(alpha.size, here), turn
        for _ in range(60):
            middle = 0.5 * (left + right)
            above = _log_ratio(middle, *curve) > 0
            left, right = np.where(above, left, middle), np.where(above, middle, right)
        crossing = np.where(overtakes, right, end)
        first = int(np.argmin(crossing))

        visible = peaked & (top > _LOG_NEGLIGIBLE)
        points += [x for x in turn[visible] if here < x < crossing[first]]
        if not np.any(overtakes):
            break
        here, largest = crossing[first], first
        points.append(here)
    return sorted(math.exp(x) for x in points)


@register_prior("gamma mixture")
def gamma_mixture_factory(params: Mapping[str, Any]) -> dict[str, Any]:
    """Build the registry specification for the finite gamma mixture prior.

    Parameters
    ----------
    params : dict
        Must contain ``weights``, ``alpha`` (shapes) and ``beta`` (rates), three
        sequences with one number for each component. The weights are non-negative
        and sum to 1 to within 1e-10. The shapes and rates are positive.

    Returns
    -------
    dict
        Specification dictionary returned by
        :func:`~jumufraktiv.registry.make_prior_spec`.

    Raises
    ------
    ValueError
        If a hyperparameter is missing, unknown or out of range, if the three
        sequences differ in length, or if the weights do not sum to 1.
    TypeError
        If a hyperparameter is not a sequence of numbers.
    """
    names = ("weights", "alpha", "beta")
    values = read_hyperparameters(
        "gamma mixture", params, names, positive=False, sequences=names
    )
    weights, alpha, beta = values
    if not len(weights) == len(alpha) == len(beta):
        raise ValueError(
            "Prior 'gamma mixture': weights, alpha and beta must have one number for "
            f"each component, got {len(weights)}, {len(alpha)} and {len(beta)}."
        )
    if min(weights) < 0.0:
        raise ValueError(
            f"Prior 'gamma mixture': weights must not be negative, got {weights}."
        )
    for name, numbers in (("alpha", alpha), ("beta", beta)):
        if min(numbers) <= 0.0:
            raise ValueError(
                f"Prior 'gamma mixture': {name} must be greater than 0, got {numbers}."
            )
    total = math.fsum(weights)
    if abs(total - 1.0) > _WEIGHT_TOLERANCE:
        raise ValueError(
            f"Prior 'gamma mixture': weights must sum to 1, got a sum of {total!r}."
        )

    # A component of weight 0 has no part in the density or the MGF's domain.
    kept = [each for each in zip(*values, strict=True) if each[0] > 0.0]
    weights, alpha, beta = np.transpose(kept)
    log_weights = np.log(weights)
    components = [gamma_factory({"alpha": a, "beta": b}) for _, a, b in kept]

    def weighted_sum(terms: Iterable) -> Any:
        """The weighted sum of one number, array or expression per component."""
        return sum(w * term for (w, _, _), term in zip(kept, terms, strict=True))

    def log_weighted_sum(
        form: str, logsumexp: Callable = np.logaddexp.reduce
    ) -> Callable:
        """The log of the weighted sum of a function given by its log."""

        def function(*args: Any) -> Any:
            return logsumexp(
                [
                    log_weight + each[form](*args)
                    for log_weight, each in zip(log_weights, components, strict=True)
                ]
            )

        return function

    log_mgf_derivative = log_weighted_sum("log_mgf_derivative")
    logimgf = log_weighted_sum("logimgf")

    return make_prior_spec(
        mgf_sym=weighted_sum(each["mgf_sym"] for each in components),
        pdf_sym=weighted_sum(each["pdf_sym"] for each in components),
        imgf_sym=weighted_sum(each["imgf_sym"] for each in components),
        # Every moment of every component is finite.
        max_finite_moment=float("inf"),
        mgf_finite_below=float(np.min(beta)),
        support=(0.0, float("inf")),
        breakpoints=_breakpoints(log_weights, alpha, beta),
        logpdf_func=log_weighted_sum("logpdf_func"),
        cgf=lambda t_val: log_mgf_derivative(0.0, t_val),
        log_mgf_derivative=log_mgf_derivative,
        logimgf=logimgf,
        imgf=lambda t_val, u_val: np.exp(logimgf(t_val, u_val)),
        cgf_jax=log_weighted_sum("cgf_jax", _jax_logsumexp),
        mgf_jax=lambda t_val: weighted_sum(
            each["mgf_jax"](t_val) for each in components
        ),
        logimgf_jax=log_weighted_sum("logimgf_jax", _jax_logsumexp),
        imgf_jax=lambda t_val, u_val: weighted_sum(
            each["imgf_jax"](t_val, u_val) for each in components
        ),
        params=params,
    )
