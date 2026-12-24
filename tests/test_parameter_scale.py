"""Observation-level parameters that are known multiples of `theta`.

The reference is each likelihood's own density, evaluated by SciPy at
`s_i * theta`, or conjugacy with a Gamma prior.
"""

import math

import numpy as np
import pytest
import sympy as sp
from likelihood_reference import KNOWN, REFERENCES
from scipy import integrate, stats

from jumufraktiv import MGFDerivative, MGFPrior
from jumufraktiv.MGFDerivative_class import LIKELIHOOD_REGISTRY
from jumufraktiv.symbols import param, t, theta

BETA = 3.0
SCALES = np.array([0.5, 1.7, 3.0])


@pytest.fixture
def prior(gamma_prior):
    return gamma_prior


def _free_shape_prior():
    """Gamma(alpha, 3) with `alpha` left as a symbol."""
    alpha = param("alpha")
    density = 3**alpha * theta ** (alpha - 1) * sp.exp(-3 * theta) / sp.gamma(alpha)
    return MGFPrior(
        mgf_sym=(3 / (3 - t)) ** alpha, pdf_sym=density, params={}
    ).as_MGFPrior()


def _data(name):
    return [1, 0, 4] if name == "poisson" else [0.4, 1.1, 0.7]


def _log_likelihood(name, data, scales, value):
    logpdf = REFERENCES[name]["logpdf"]
    return sum(
        float(logpdf(float(y), s * value, KNOWN[name]))
        for y, s in zip(data, scales, strict=True)
    )


def _posterior(prior, name, data, scales, **options):
    known = KNOWN[name]
    return MGFDerivative(prior, data, name, parameter_scale=scales, **known, **options)


@pytest.mark.parametrize("name", sorted(REFERENCES))
def test_the_statistics_are_those_of_the_scaled_likelihood(prior, name):
    """For every likelihood, `log c + a log(theta) - b theta` is its log density.

    The scales differ, so pairing one with the wrong observation shows.
    """
    post = _posterior(prior, name, _data(name), SCALES)

    for value in (0.3, 1.0, 4.0):
        assert post.log_c + post.a * math.log(value) - post.b * value == pytest.approx(
            _log_likelihood(name, _data(name), SCALES, value), abs=1e-11
        )


@pytest.mark.parametrize("name", sorted(REFERENCES))
def test_the_predictive_takes_the_new_observations_own_scale(prior, name):
    """A predictive density is a ratio of two evidences."""
    data, new, new_scales = _data(name), _data(name)[:2], np.array([0.8, 2.2])
    post = _posterior(prior, name, data, SCALES)

    each = post.post_predictive(new, parameter_scale=new_scales)
    joint = post.post_predictive(new, parameter_scale=new_scales, individual=False)

    def evidence(extra, scales):
        together = _posterior(prior, name, [*data, *extra], [*SCALES, *scales])
        return together.evidence() - post.evidence()

    singly = [evidence([y], [s]) for y, s in zip(new, new_scales, strict=True)]
    np.testing.assert_allclose(each, singly, atol=1e-9)
    assert joint == pytest.approx(evidence(new, new_scales), abs=1e-9)


def test_the_evidence_is_an_integral_of_the_scaled_likelihood(prior):
    """The one check here that goes all the way to a number from the prior."""
    data = _data("gamma")

    def integrand(x):
        likelihood = math.exp(_log_likelihood("gamma", data, SCALES, x))
        return likelihood * stats.gamma.pdf(x, 2.0, scale=1 / BETA)

    value = sum(
        integrate.quad(integrand, low, high, epsabs=0, epsrel=1e-11)[0]
        for low, high in [(0, 0.2), (0.2, 1), (1, 4), (4, 30)]
    )
    assert _posterior(prior, "gamma", data, SCALES).evidence() == pytest.approx(
        math.log(value), abs=1e-9
    )


def test_the_default_scale_takes_the_path_it_always_took(prior, monkeypatch):
    """No result without a scale may move, so nothing new may touch it."""
    ready, constant, _ = LIKELIHOOD_REGISTRY["poisson"]
    monkeypatch.setitem(LIKELIHOOD_REGISTRY, "poisson", (ready, constant, None))

    post = MGFDerivative(prior, [1, 2, 3], likelihood="poisson")

    assert np.isfinite(post.post_predictive(2, individual=False))


@pytest.mark.parametrize("method", ["auto", "symbolic", "expectation"])
def test_every_representation_carries_the_scale(prior, method):
    """Conjugate: Gamma(2 + 6, 3 + sum(s)) whatever holds the derivative."""
    post = MGFDerivative(
        prior, [1, 2, 3], likelihood="poisson", method=method, parameter_scale=SCALES
    )
    exact = stats.gamma(8, scale=1 / (BETA + SCALES.sum()))

    assert post.post_density(0.9) == pytest.approx(exact.logpdf(0.9), rel=1e-10)
    assert post.post_cdf(0.9, log=False) == pytest.approx(exact.cdf(0.9), rel=1e-9)
    # Negative binomial with success probability rate / (rate + s).
    rate = BETA + SCALES.sum()
    assert post.post_predictive(2, parameter_scale=1.5, log=False) == pytest.approx(
        stats.nbinom.pmf(2, 8, rate / (rate + 1.5)), rel=1e-9
    )


@pytest.mark.parametrize("method", ["auto", "expectation"])
def test_updating_equals_conditioning_on_everything_at_once(prior, method):
    first = MGFDerivative(
        prior, [1, 2], likelihood="poisson", method=method, parameter_scale=SCALES[:2]
    )
    second = first.update([3], parameter_scale=SCALES[2:])
    together = MGFDerivative(
        prior, [1, 2, 3], likelihood="poisson", method=method, parameter_scale=SCALES
    )

    assert first.evidence() + second.evidence() == pytest.approx(
        together.evidence(), abs=1e-9
    )


def test_a_scalar_scale_carries_over_and_an_array_does_not(prior):
    """An array describes the old observations, so guessing 1 would be wrong."""
    scalar = MGFDerivative(prior, [1, 2], likelihood="poisson", parameter_scale=4.0)
    assert scalar.post_predictive(1) == scalar.post_predictive(1, parameter_scale=4.0)
    assert scalar.post_predictive(1) != scalar.post_predictive(1, parameter_scale=1.0)
    assert scalar.update([3]).b == 4.0

    array = MGFDerivative(prior, [1, 2], likelihood="poisson", parameter_scale=[4, 4])
    with pytest.raises(ValueError, match="Pass parameter_scale="):
        array.post_predictive(1)
    with pytest.raises(ValueError, match="Pass parameter_scale="):
        array.update([3])


def test_a_symbolic_posterior_can_predict_at_a_scale():
    """The symbolic predictive takes a separate path to the statistics."""
    alpha, free = param("alpha"), _free_shape_prior()
    post = MGFDerivative(
        free, [1, 2, 3], likelihood="poisson", method="symbolic", parameter_scale=2.0
    )

    one = post.post_predictive(2, parameter_scale=1.5, log=False)
    each = post.post_predictive([0, 2], parameter_scale=[1.0, 1.5], log=False)

    with pytest.raises(ValueError, match="one entry per observation"):
        post.post_predictive([0, 2], parameter_scale=[1.0])

    exact = stats.nbinom.pmf(2, 8, 9 / 10.5)
    with pytest.raises(ValueError, match="one entry per observation"):
        post.post_predictive([0, 2], parameter_scale=[1.0], individual=False)

    assert float(one.subs(alpha, 2)) == pytest.approx(exact, rel=1e-10)
    assert float(each[1].subs(alpha, 2)) == pytest.approx(exact, rel=1e-10)


def test_a_symbolic_joint_predictive_uses_the_scale():
    """`individual=False` on a posterior with a free hyperparameter."""
    free = _free_shape_prior()
    post = MGFDerivative(
        free, [1, 2, 3], likelihood="poisson", method="symbolic", parameter_scale=2.0
    )
    scales = np.array([0.5, 1.5])

    joint = post.post_predictive([0, 2], parameter_scale=scales, individual=False)

    # Gamma(8, 9) updated by a total count of 2 over a total rate of 2.
    exact = (
        2 * math.log(1.5)
        - math.log(2)
        + math.log(8 * 9)
        + 8 * math.log(9)
        - 10 * math.log(11)
    )
    assert float(joint.subs(param("alpha"), 2)) == pytest.approx(exact, abs=1e-10)


@pytest.mark.parametrize(
    "bad,message",
    [
        (0.0, "positive"),
        ([1.0, -1.0], "positive"),
        ([1.0, np.inf], "finite"),
        ([1.0, 1.0, 1.0], "one entry per observation"),
        ([[1.0, 1.0]], "1-dimensional"),
        (None, "finite"),
    ],
)
def test_a_bad_scale_is_refused(prior, bad, message):
    with pytest.raises(ValueError, match=message):
        MGFDerivative(prior, [1, 2], likelihood="poisson", parameter_scale=bad)
