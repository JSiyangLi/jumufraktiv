"""The closed forms of `D^a M(t)`: when `method=` uses one, and when it does not.

References are the Gamma and Poisson closed forms written out here, or mpmath
quadrature of a density written out here.
"""

import math
import warnings

import numpy as np
import pytest
import sympy as sp
from canonical import PRIOR_PARAMS, registry_prior
from scipy.special import gammaln

from jumufraktiv import MGFDerivative, MGFLinearModel, MGFPrior, list_priors
from jumufraktiv.derivativeDispatch import mgfDerivative
from jumufraktiv.symbols import t, theta

ALPHA, BETA = 2.5, 3.0
COUNTS = [1, 2, 3]


def gamma_log_derivative(order, t_value, alpha=ALPHA, beta=BETA):
    """`log E[theta^a e^{t theta}]` for Gamma(alpha, beta)."""
    order, t_value = np.asarray(order, dtype=float), np.asarray(t_value, dtype=float)
    return (
        gammaln(alpha + order)
        - gammaln(alpha)
        + alpha * np.log(beta)
        - (alpha + order) * np.log(beta - t_value)
    )


@pytest.fixture
def gamma():
    return MGFPrior.from_registry("gamma", params={"alpha": ALPHA, "beta": BETA})


def _hand_built(**fields):
    """Gamma(ALPHA, BETA) without a registry entry."""
    pdf = BETA**ALPHA / sp.gamma(ALPHA) * theta ** (ALPHA - 1) * sp.exp(-BETA * theta)
    return MGFPrior(
        mgf_sym=(BETA / (BETA - t)) ** ALPHA,
        pdf_sym=fields.pop("pdf_sym", pdf),
        support=(0.0, math.inf),
        mgf_finite_below=BETA,
        **fields,
    ).as_MGFPrior()


def _refuse(*_):
    raise AssertionError("called")


def _without_density(prior):
    """Fail if the density is evaluated."""
    prior.logpdf_func = prior.pdf_func = _refuse
    return prior


def _without_closed_form(prior):
    """Fail if a closed form is evaluated."""
    prior.log_mgf_derivative = prior.log_mgf_integer_derivative = _refuse
    return prior


# ==========================================================================
# What a prior and a posterior declare
# ==========================================================================
@pytest.mark.parametrize("name", sorted(list_priors()))
def test_every_prior_and_posterior_has_both_properties(name):
    prior = registry_prior(name)
    posterior = MGFDerivative(prior, data=COUNTS)
    for obj in (prior, posterior):
        assert obj.integer_derivative_shortcut is prior.log_mgf_derivative
        assert obj.fractional_derivative_shortcut is prior.log_mgf_derivative
    declared = prior.log_mgf_derivative is not None
    assert posterior.derivative_route == ("analytic" if declared else "expectation")


def test_a_closed_form_for_whole_orders_alone():
    prior = _hand_built(log_mgf_integer_derivative=gamma_log_derivative)
    assert prior.integer_derivative_shortcut is gamma_log_derivative
    assert prior.fractional_derivative_shortcut is None
    assert MGFDerivative(prior, data=COUNTS).derivative_route == "analytic"
    half = MGFDerivative(prior, data=[1.0], likelihood="halfnormal")
    assert half.derivative_route == "expectation"

    orders = np.array([[0.0, 1.5], [3.0, 2.25]])
    got, sign = mgfDerivative(orders, prior, t=[-1.0, -2.0])

    expected = gamma_log_derivative(orders, [-1.0, -2.0])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-11)
    assert np.all(sign == 1)
    with pytest.raises(
        ValueError, match=r"order 1.5.*'custom' declares no closed form"
    ):
        mgfDerivative(orders, prior, method="analytic", t=-1.0)


def test_the_form_for_whole_orders_is_preferred_and_gets_whole_orders():
    seen = []

    def whole(order, t_value):
        seen.extend(np.ravel(order))
        return gamma_log_derivative(order, t_value)

    prior = _hand_built(log_mgf_derivative=_refuse, log_mgf_integer_derivative=whole)
    mgfDerivative([2.0 - 1e-13, 1.0], prior, t=-1.0)
    mgfDerivative(3.0 + 1e-7, prior, t=-1.0, int_tol=1e-6)
    assert seen == [2.0, 1.0, 3.0]


# ==========================================================================
# method="auto" and method="analytic"
# ==========================================================================
@pytest.mark.parametrize("method", ["auto", "analytic", "Analytic"])
@pytest.mark.parametrize("order", [0, 1, 7, 0.4, 2.5, 191.5])
def test_the_closed_form_replaces_the_quadrature(gamma, method, order):
    _without_density(gamma)
    for t_value in (-0.3, -40.0, 0.0, 2.9):
        log_abs, sign = mgfDerivative(order, gamma, method=method, t=t_value)
        assert isinstance(log_abs, float) and sign == 1
        exact = gamma_log_derivative(order, t_value)
        assert log_abs == pytest.approx(exact, abs=1e-11)


def test_order_and_t_broadcast_and_log_is_honoured(gamma):
    orders, t_values = np.array([[0.5], [2.0]]), np.array([-1.0, -2.0, -3.0])
    exact = np.exp(gamma_log_derivative(orders, t_values))
    got = mgfDerivative(orders, gamma, t=t_values, log=False)
    np.testing.assert_allclose(got, exact, rtol=1e-12)
    value = mgfDerivative(2, gamma, t=-1.0, log=False)
    assert isinstance(value, float) and value == pytest.approx(exact[1, 0], rel=1e-12)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_points_without_a_finite_value_are_integrated(bad):
    """A special function can fail for some arguments and serve the others."""

    def partial(order, t_value):
        return np.where(t_value < -5.0, bad, gamma_log_derivative(order, t_value))

    prior = _hand_built(log_mgf_derivative=partial)
    points = np.array([-1.0, -10.0, -2.0, -20.0])

    got, _ = mgfDerivative(2.5, prior, t=points)

    exact = gamma_log_derivative(2.5, points)
    np.testing.assert_allclose(got, exact, rtol=0, atol=1e-11)
    assert MGFDerivative(prior, data=[2]).derivative_route == "analytic"
    assert MGFDerivative(prior, data=[2], scale=9.0).derivative_route == "expectation"
    with pytest.raises(ValueError, match=r"no finite value.*method='auto'"):
        mgfDerivative(2.5, prior, method="analytic", t=points)


def test_analytic_refuses_what_no_closed_form_covers(gamma):
    pareto = MGFPrior.from_registry("pareto", PRIOR_PARAMS["pareto"])
    with pytest.raises(ValueError, match=r"'pareto' declares no closed form"):
        MGFDerivative(pareto, data=COUNTS, method="analytic")
    with pytest.raises(ValueError, match="complete MGF only"):
        mgfDerivative(2, gamma, method="analytic", t=-1.0, u=1.0, complete=False)
    with pytest.raises(ValueError, match="t must be supplied"):
        mgfDerivative(2, gamma, method="analytic")

    posterior = MGFDerivative(gamma, data=COUNTS, method="analytic")
    assert posterior.derivative_route == "analytic"
    with pytest.raises(ValueError, match="complete MGF only"):
        posterior.post_cdf(1.0)


@pytest.mark.parametrize("method", ["auto", "analytic", "numeric"])
def test_the_domain_is_checked_before_the_closed_form_is_called(gamma, method):
    _without_closed_form(gamma)
    for order in (1.5, [0, 1.5]):
        with pytest.raises(ValueError, match="finite only for t < 3"):
            mgfDerivative(order, gamma, method=method, t=3.0)
        with pytest.raises(ValueError, match="non-negative"):
            mgfDerivative(np.negative(order) - 1, gamma, method=method, t=-1.0)


# ==========================================================================
# method="numeric"
# ==========================================================================
def test_numeric_never_calls_a_closed_form(gamma):
    _without_closed_form(gamma)
    exact = gamma_log_derivative(2.5, -1.0)
    assert mgfDerivative(2.5, gamma, method="numeric", t=-1.0)[0] == pytest.approx(
        exact, abs=1e-11
    )

    posterior = MGFDerivative(gamma, data=COUNTS, method="Numeric")
    assert posterior.derivative_route == "expectation"
    # The posterior is Gamma(ALPHA + 6, BETA + 3).
    mean = (ALPHA + 6) / (BETA + 3)
    assert posterior.post_raw_moment(1, log=False) == pytest.approx(mean, rel=1e-9)
    variance = posterior.post_central_moment(2, log=False, numerator_method="numeric")
    assert variance == pytest.approx(mean / (BETA + 3), rel=1e-9)
    assert posterior.post_mgf(1.0) == pytest.approx(
        -(ALPHA + 6) * math.log(1 - 1 / (BETA + 3)), abs=1e-9
    )
    posterior.post_cdf(1.0)
    posterior.post_quantile(0.5)
    posterior.post_predictive(2)

    posterior.to_prior_object().mgf(-1.0)

    updated = posterior.update([4])
    assert updated.derivative_route == "expectation"
    assert updated.post_mgf(1.0) == pytest.approx(
        -(ALPHA + 10) * math.log(1 - 1 / (BETA + 4)), abs=1e-9
    )

    model = MGFLinearModel(gamma, COUNTS, np.eye(3), method="numeric")
    log_c = -sum(gammaln(y + 1) for y in COUNTS)
    exact = log_c + gamma_log_derivative(np.array(COUNTS), -1.0).sum()
    assert model.evidence() == pytest.approx(exact, abs=1e-9)


def test_a_large_count_leaves_the_cdf_below_one(gamma):
    """The integral over the evidence, whose logarithms are 1e9 and more here."""
    rng = np.random.default_rng(1)
    for total in np.floor(10 ** rng.uniform(8, 10, 30)):
        posterior = MGFDerivative(gamma, data=[total], scale=10.0)
        mean = (ALPHA + total) / (BETA + 10)
        log_cdf = posterior.post_cdf([mean, 1.5 * mean])
        # The posterior is normal to a relative 1 / sqrt(total).
        assert log_cdf == pytest.approx([math.log(0.5), 0.0], abs=1e-4)


# ==========================================================================
# A posterior used as a prior
# ==========================================================================
@pytest.mark.parametrize("method", ["auto", "analytic"])
def test_an_update_keeps_the_closed_form(gamma, method):
    _without_density(gamma)
    first = MGFDerivative(
        gamma, data=[0.7, 1.1], likelihood="gamma", shape=1.3, method=method
    )
    second = first.update([4, 2], likelihood="poisson")
    third = second.update([3], scale=2.0)

    # Gamma(ALPHA + 2 * 1.3 + 6, BETA + 1.8 + 2) before the last count.
    alpha, beta = ALPHA + 8.6, BETA + 3.8
    exact = gamma_log_derivative(3, -2.0, alpha, beta) + 3 * math.log(2) - gammaln(4)
    assert third.derivative_route == "analytic"
    assert third.evidence() == pytest.approx(exact, abs=1e-11)


def test_a_form_for_whole_orders_needs_a_posterior_of_whole_order():
    prior = _hand_built(log_mgf_integer_derivative=gamma_log_derivative)
    whole = MGFDerivative(prior, data=COUNTS).to_prior_object()
    half = MGFDerivative(prior, data=[1.0], likelihood="halfnormal").to_prior_object()

    exact = gamma_log_derivative(2, -1.0, ALPHA + 6, BETA + 3)
    assert whole.integer_derivative_shortcut(2, -1.0) == pytest.approx(exact)
    assert half.integer_derivative_shortcut is None


def test_a_form_for_whole_orders_is_given_them_after_an_update():
    """Twenty orders of 0.7 add up to 13.999999999999996."""

    def whole(order, t_value):
        return gamma_log_derivative(np.asarray(order, dtype=float).astype(int), t_value)

    prior = _hand_built(log_mgf_integer_derivative=whole)
    data = np.linspace(0.2, 1.3, 20)
    first = MGFDerivative(prior, data=data, likelihood="gamma", shape=0.7)
    assert first.a != 14.0

    second = first.update([2], likelihood="poisson")

    exact = gamma_log_derivative(2, -1.0, ALPHA + 14, BETA + data.sum())
    assert second.derivative_route == "analytic"
    assert second.evidence() == pytest.approx(exact - math.log(2), abs=1e-11)


def test_the_linear_model_expands_beside_a_closed_form(gamma):
    """The number of derivatives an offset may need depends on their cost."""
    whole_only = _hand_built(log_mgf_integer_derivative=gamma_log_derivative)
    none = _hand_built()
    for prior, method in (
        (gamma, "expansion"),
        (whole_only, "expansion"),
        (none, "quadrature"),
    ):
        (cluster,) = MGFLinearModel(prior, [3], [[1.0]], offset=0.5).clusters
        assert cluster.method == method


# ==========================================================================
# Options, and a density that contradicts the closed form
# ==========================================================================
def test_a_tolerance_is_met_by_a_closed_form(gamma):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MGFDerivative(gamma, data=COUNTS, tol=1e-8).post_cdf(1.0)
    with pytest.warns(UserWarning, match="tol.*'expectation'"):
        mgfDerivative(2, gamma, method="analytic", t=-1.0, tol=1e-8)
    with pytest.warns(UserWarning, match="dps") as record:
        mgfDerivative(1.5, gamma, t=-1.0, dps=60)
    assert record[0].filename == __file__


def test_what_the_quadrature_refuses_or_absorbs_is_treated_alike(gamma):
    with pytest.raises(ValueError, match="tol must be positive"):
        mgfDerivative(2, gamma, t=-1.0, tol=-1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert mgfDerivative(400, gamma, t=-1.0, log=False) == math.inf


def test_a_density_that_contradicts_the_mgf_is_refused_beside_a_closed_form():
    """The other posterior quantities integrate the density."""
    half = theta ** (ALPHA - 1) * sp.exp(-BETA * theta)
    prior = _hand_built(pdf_sym=half, log_mgf_derivative=gamma_log_derivative)
    with pytest.raises(ValueError, match="density and the MGF"):
        MGFDerivative(prior, data=COUNTS)
