r"""Priors whose density has an infinite integral.

The constant factor of such a density is arbitrary. The evidence contains it and is
refused. Every posterior quantity is a ratio in which it cancels.

The reference is the kernel :math:`\theta^{p-1}` on :math:`\theta > 0`, with the flat
prior at :math:`p = 1`. With an order :math:`a` and a rate :math:`b` its posterior is
Gamma(:math:`p + a`, :math:`b`) for every constant factor.
"""

import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from canonical import registry_prior
from prior_references import PRIOR_REFERENCES
from scipy import stats

from jumufraktiv import MGFDerivative, MGFLinearModel, MGFPrior, mgfDerivative, registry
from jumufraktiv.registry import make_prior_spec, read_hyperparameters
from jumufraktiv.symbols import param, t, theta

POWER = 1.7
REFUSED = r"'{}' is improper.* would contain it"


def _power_kernel(params):
    """A module that states no more than it must: density, support and domain."""
    power, factor = read_hyperparameters("test power", params, ("power", "factor"))
    return make_prior_spec(
        logpdf_func=lambda x: (power - 1.0) * np.log(x) + math.log(factor),
        support=(0.0, math.inf),
        mgf_finite_below=0.0,
        is_proper=False,
    )


@pytest.fixture
def power_prior(monkeypatch):
    monkeypatch.setitem(registry.PRIOR_REGISTRY, "test power", _power_kernel)
    return lambda factor=1.0: MGFPrior.from_registry(
        "test power", params={"power": POWER, "factor": factor}
    )


def _flat():
    return registry_prior("heaviside", k=0.0)


def _growing(**declared):
    """The density ``theta^(c-1) e^theta``, whose transform exists for ``t < -1``."""
    c = param("c")
    return MGFPrior(
        name="growing",
        mgf_sym=sp.gamma(c) * (-t - 1) ** (-c),
        pdf_sym=theta ** (c - 1) * sp.exp(theta),
        is_proper=False,
        mgf_finite_below=-1.0,
        **declared,
    ).as_MGFPrior()


# ==========================================================================
# The declaration and the transform
# ==========================================================================
@pytest.mark.parametrize("name", sorted(PRIOR_REFERENCES))
def test_each_registry_prior_says_whether_it_is_proper(name):
    assert registry_prior(name).is_proper is PRIOR_REFERENCES[name].proper


def test_an_improper_prior_has_no_moment_and_no_transform_from_zero_on():
    prior = MGFPrior(is_proper=False, max_finite_moment=3.0, mgf_finite_below=2.0)
    assert (prior.max_finite_moment, prior.mgf_finite_below) == (0.0, 0.0)
    assert _growing().mgf_finite_below == -1.0

    for claim in ({"max_finite_moment": 0.0}, {"mgf_finite_below": -1.0}):
        with pytest.raises(ValueError, match=r"'odd': {}.*False".format(*claim)):
            MGFPrior(name="odd", **claim)


def test_a_proper_prior_with_no_moment_of_positive_order(monkeypatch):
    """The log-Cauchy density, for which E[Theta^a] is infinite at every a > 0."""
    spec = make_prior_spec(
        logpdf_func=lambda x: -np.log(math.pi * x) - np.log1p(np.log(x) ** 2),
        support=(0.0, math.inf),
        mgf_finite_below=0.0,
        max_finite_moment=5e-324,
    )
    monkeypatch.setitem(registry.PRIOR_REGISTRY, "log-cauchy", lambda params: spec)
    prior = MGFPrior.from_registry("log-cauchy", params={})

    def integrand(x):
        return mp.exp(3 * x - 2 * mp.exp(x)) / (1 + x**2)

    exact = mp.log(mp.quad(integrand, [-30, -10, -3, 0, 1, 2, 4]) / (2 * mp.pi))
    found = MGFDerivative(prior, [1, 2], "poisson").evidence()
    assert found == pytest.approx(float(exact), abs=1e-10)
    with pytest.raises(ValueError, match="does not exist"):
        mgfDerivative(0.5, prior, t=0.0)


def test_the_unnormalised_transform_of_the_flat_prior():
    points = np.array([[-1e-300, -1e-9], [-0.3, -900.0]])
    exact = [[float(-mp.exp(mp.mpf(0.7) * x) / x) for x in row] for row in points]

    prior = registry_prior("heaviside", k=0.7)
    values = prior.unnormalized_laplace_transform(points)

    np.testing.assert_allclose(values, exact, rtol=2e-13)
    np.testing.assert_array_equal(values, prior.mgf(points))
    assert prior.unnormalized_laplace_transform(-1e-320) == math.inf


def test_the_unnormalised_transform_from_the_density_alone(power_prior):
    values = power_prior(factor=3.0).unnormalized_laplace_transform([-1e-9, -2.0])
    exact = 3.0 * math.gamma(POWER) * np.array([1e-9, 2.0]) ** -POWER
    np.testing.assert_allclose(values, exact, rtol=1e-10)


def test_where_the_unnormalised_transform_is_refused():
    for point in (0.0, 5e-324, [-1.0, 2.0]):
        with pytest.raises(ValueError, match=r"'heaviside'.*finite only for t < 0"):
            _flat().unnormalized_laplace_transform(point)
    with pytest.raises(ValueError, match=r"'gamma' is proper.*mgf\(t\)"):
        registry_prior("gamma").unnormalized_laplace_transform(-1.0)
    bound = _growing(params={"c": 1.7})
    with pytest.raises(ValueError, match=r"not available.*finite only for t < -1"):
        bound.unnormalized_laplace_transform(-1.0)
    near = math.nextafter(-1.0, -2.0)
    assert bound.unnormalized_laplace_transform(near) == pytest.approx(
        math.gamma(1.7) * (-near - 1.0) ** -1.7, rel=1e-12
    )


@pytest.mark.parametrize("method", ["auto", "analytic", "numeric", "symbolic"])
def test_a_moment_of_an_improper_prior_is_refused(method):
    with pytest.raises(ValueError, match=r"'heaviside': the prior is improper, so it"):
        mgfDerivative(1, _flat(), t=0.0, method=method)


# ==========================================================================
# One latent parameter
# ==========================================================================
@pytest.mark.parametrize("factor", [1.0, 1e40])
def test_the_posterior_does_not_depend_on_the_constant(power_prior, factor):
    post = MGFDerivative(power_prior(factor), [1, 2, 3], "poisson")
    exact = stats.gamma(POWER + 6, scale=1 / 3)
    log_mass = math.lgamma(POWER + 6) - (POWER + 6) * math.log(3) + math.log(factor)

    assert post.log_abs == pytest.approx(log_mass, abs=1e-10)
    with pytest.raises(ValueError, match=REFUSED.format("test power")):
        post.evidence()

    x = np.array([0.4, 2.0, 6.0])
    assert post.post_density(x) == pytest.approx(exact.logpdf(x), abs=1e-9)
    assert post.post_cdf(x) == pytest.approx(exact.logcdf(x), abs=1e-9)
    p = np.array([0.01, 0.6, 0.99])
    assert post.post_quantile(p) == pytest.approx(exact.ppf(p), rel=1e-7)
    assert post.post_interval(0.9) == pytest.approx(exact.interval(0.9), rel=1e-7)
    assert post.post_sample(u=p) == pytest.approx(exact.ppf(p), rel=1e-7)
    assert post.post_raw_moment([1, 0.5], log=False) == pytest.approx(
        [exact.mean(), exact.expect(np.sqrt)], rel=1e-8
    )
    assert post.post_central_moment(2, log=False) == pytest.approx(exact.var())
    assert post.post_mgf(1.2) == pytest.approx((POWER + 6) * math.log(3 / 1.8))
    predictive = stats.nbinom(POWER + 6, 3 / 4).logpmf([0, 5])
    assert post.post_predictive([0, 5]) == pytest.approx(predictive, abs=1e-9)


def test_a_posterior_is_a_proper_prior(power_prior):
    first = MGFDerivative(power_prior(1e5), [1, 2, 3], "poisson")
    prior = first.to_prior_object()
    assert prior.is_proper
    assert prior.mgf(0.0) == pytest.approx(1.0, abs=1e-10)

    second = first.update([4])
    log_ratio = stats.nbinom(POWER + 6, 3 / 4).logpmf(4)
    assert second.evidence() == pytest.approx(log_ratio, abs=1e-9)
    third = second.update([0])
    log_ratio = stats.nbinom(POWER + 10, 4 / 5).logpmf(0)
    assert third.evidence() == pytest.approx(log_ratio, abs=1e-9)


def test_the_derivative_names_its_transform():
    post = MGFDerivative(_flat(), [1, 2, 3], "poisson", log=False)

    assert "unnormalised" in repr(post)
    assert "unnormalised" not in repr(post.update([4]))
    # Gamma(7) / 3^7, the derivative of the transform 1/s.
    assert post.value == pytest.approx(720 / 3**7, rel=1e-13)
    with pytest.raises(ValueError, match=REFUSED.format("heaviside")):
        post.evidence()


def test_free_hyperparameters():
    """The dispatcher never sees the evaluation point of an expression."""
    post = MGFDerivative(_growing(), [2], "poisson", scale=1.5)

    with pytest.raises(ValueError, match=REFUSED.format("growing")):
        post.evidence()
    assert post.to_prior_object().is_proper
    density = post.post_density(0.8, log=False).subs(param("c"), POWER)
    exact = stats.gamma(POWER + 2, scale=1 / (1.5 - 1)).pdf(0.8)
    assert float(density) == pytest.approx(exact, rel=1e-12)

    with pytest.raises(ValueError, match="is not available at a = 2, b = 1"):
        MGFDerivative(_growing(), [2], "poisson", scale=1.0)
    with pytest.raises(ValueError, match=r"is improper at a = 2, b = 0\.5"):
        MGFDerivative(_growing(), [2], "poisson", scale=0.5)
    MGFDerivative(_growing(), [2], "poisson", scale=math.nextafter(1.0, 2.0))


# ==========================================================================
# Posterior propriety
# ==========================================================================
@pytest.mark.parametrize("method", ["auto", "numeric", "symbolic"])
def test_data_that_add_no_decay_leave_the_posterior_improper(method):
    message = r"posterior is improper at a = 2, b = 0\. .*'heaviside'"
    with pytest.raises(ValueError, match=message):
        MGFDerivative(_flat(), [1.5, 1.5], "laplace", mean=1.5, method=method)

    # The least decay that float64 holds is enough.
    data = [1.5, math.nextafter(1.5, 2.0)]
    post = MGFDerivative(_flat(), data, "laplace", mean=1.5, method=method)
    assert post.post_raw_moment(1, log=False) == pytest.approx(3 / (data[1] - 1.5))


def test_a_proper_prior_can_leave_the_posterior_improper():
    prior = registry_prior("pareto", alpha=2.0, xi=1.0)
    with pytest.raises(ValueError, match=r"posterior is improper at a = 2, b = 0"):
        MGFDerivative(prior, [0.5, 0.5], "laplace", mean=0.5)


# ==========================================================================
# Several latent parameters
# ==========================================================================
def test_a_linear_model_with_one_improper_prior():
    """Counts 1 and 3 on a flat parameter, and 2 on one with a Gamma(2, 3) prior."""
    design = [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]
    priors = [_flat(), registry_prior("gamma", alpha=2.0, beta=3.0)]
    model = MGFLinearModel(priors, [1, 3, 2], design)

    swapped = MGFLinearModel(priors[::-1], [1, 3, 2], np.fliplr(design))
    for refused in (model, swapped):
        for request in ("clusters", "log_constant"):
            with pytest.raises(ValueError, match=REFUSED.format("heaviside")):
                getattr(refused, request)
    for refused in (model, swapped, model.posterior(0)):
        with pytest.raises(ValueError, match=REFUSED.format("heaviside")):
            refused.evidence()

    # The posteriors are Gamma(5, 3) and Gamma(4, 4).
    log_ratio = stats.nbinom(2, 3 / 4).logpmf(2)
    assert model.posterior(1).evidence() == pytest.approx(log_ratio, abs=1e-12)
    assert model.post_raw_moment([2, -1], log=False) == pytest.approx(
        (5 * 6 / 9) * (4 / 3), rel=1e-12
    )
    assert model.post_mgf([1.0, 2.0], log=False) == pytest.approx(
        1.5**5 * 2.0**4, rel=1e-12
    )
    # The second count is 0, and so is the order of its parameter.
    empty = MGFLinearModel(_flat(), [1, 0], np.eye(2))
    with pytest.raises(ValueError, match="order 0 at t = 0 is infinite"):
        empty.post_mgf([0.0, 1.0])
    assert model.post_ratio_cdf(0, 1, 1.0) == pytest.approx(
        stats.f(10, 8).cdf((4 / 4) / (5 / 3)), abs=1e-11
    )


def test_a_coupled_model_with_an_improper_prior():
    """``(x + y)^2 y e^(-x - 2y)`` with both parameters flat, expanded by hand."""
    model = MGFLinearModel(_flat(), [2, 1], [[1.0, 1.0], [0.0, 1.0]], offset=0.0)
    # E[x^i y^j] is a sum of i! j! over powers of the rates 1 and 2.
    weights = {(2, 1): 1.0, (1, 2): 2.0, (0, 3): 1.0}

    def total(i, j):
        return sum(
            w * math.factorial(m + i) * math.factorial(n + j) / 2 ** (n + j + 1)
            for (m, n), w in weights.items()
        )

    moment = model.post_raw_moment([1, 2], log=False)
    assert moment == pytest.approx(total(1, 2) / total(0, 0), rel=1e-12)
    with pytest.raises(ValueError, match=REFUSED.format("heaviside")):
        model.evidence()


def test_an_offset_with_a_prior_whose_transform_ends_below_zero():
    """The posterior is proportional to ``x^0.7 e^(x - 2x) (1 + 2x)^2.5``."""
    model = MGFLinearModel(
        _growing(params={"c": 1.7}), [2.5], [[2.0]], offset=1.0, log=False
    )

    def total(power):
        return mp.quad(
            lambda x: x**power * mp.exp(-x) * (1 + 2 * x) ** 2.5, [0, 1, 5, 20, mp.inf]
        )

    assert model.post_raw_moment([1], log=False) == pytest.approx(
        float(total(1.7) / total(0.7)), rel=1e-10
    )


def test_a_linear_model_refuses_an_improper_posterior():
    """The order that counts is the largest power in the expansion."""
    gamma = registry_prior("gamma")
    message = r"parameter 1 is improper at a = 0, b = 0\. .*'heaviside'"
    with pytest.raises(ValueError, match=message):
        MGFLinearModel([gamma, _flat()], [2], [[1.0, 0.0]])

    pareto = registry_prior("pareto", alpha=1.5, xi=1.0)
    options = dict(offset=0.1, likelihood="laplace", mean=0.5)
    MGFLinearModel([gamma, pareto], [0.5], [[1.0, 1.0]], **options)
    with pytest.raises(ValueError, match=r"1 is improper at a = 2, b = 0\. .*'pareto'"):
        MGFLinearModel([gamma, pareto], [0.5] * 2, [[1.0, 1.0]] * 2, **options)

    # An order of 1/2 has no expansion, and the same order decides.
    pareto = registry_prior("pareto", alpha=0.4, xi=1.0)
    with pytest.raises(
        ValueError, match=r"1 is improper at a = 0\.5, b = 0\. .*'pareto'"
    ):
        MGFLinearModel(
            [gamma, pareto],
            [0.5],
            [[1.0, 1.0]],
            likelihood="normal",
            mean=0.5,
            approximation="laplace",
        )
