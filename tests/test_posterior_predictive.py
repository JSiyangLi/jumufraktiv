"""The posterior predictive, against closed forms and direct quadrature.

A Gamma prior with Poisson counts has a negative binomial predictive. For the
other priors the reference is the ratio of two integrals over the prior's
density, which is written out here rather than read from the package.
"""

import mpmath as mp
import numpy as np
import pytest
from canonical import PRIOR_PARAMS
from scipy.stats import nbinom

from jumufraktiv import MGFDerivative_class
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior

# name -> (hyperparameters, density, points that split its support)
PRIORS = {
    "gamma": (
        {"alpha": 1.7, "beta": 0.6},
        lambda x: mp.mpf("0.6") ** 1.7 * x**0.7 * mp.exp(-0.6 * x) / mp.gamma(1.7),
        [0, 1, 4, 16, mp.inf],
    ),
    "inverse gaussian": (
        {"mu": 1.3, "lam": 3.7},
        lambda x: (
            mp.sqrt(mp.mpf("3.7") / (2 * mp.pi * x**3))
            * mp.exp(-3.7 * (x - mp.mpf("1.3")) ** 2 / (2 * mp.mpf("1.3") ** 2 * x))
            if x > 0
            else mp.mpf(0)
        ),
        [0, 0.5, 1, 4, 16, mp.inf],
    ),
    "uniform": ({"a": 0.4, "b": 3.1}, lambda x: 1 / mp.mpf("2.7"), [0.4, 1.5, 3.1]),
    "pareto": (
        {"alpha": 2.5, "xi": 0.8},
        lambda x: 2.5 * mp.mpf("0.8") ** 2.5 / x**3.5,
        [0.8, 1.5, 4, 16, mp.inf],
    ),
    "heaviside": ({"k": 0.7}, lambda x: mp.mpf(1), [0.7, 1.5, 4, 16, mp.inf]),
    "broken power law": (
        {"gamma1": 0.9, "gamma2": 2.4, "g1": 0.3, "g2": 1.6},
        lambda x: (
            0.9 * mp.mpf("0.3") ** 0.9 / x**1.9
            if x < 1.6
            else 2.4 * mp.mpf("1.6") ** 1.5 * mp.mpf("0.3") ** 0.9 / x**3.4
        ),
        [0.3, 0.8, 1.6, 4, 16, mp.inf],
    ),
}


def _log_expectation(name, order, rate):
    """``log E[theta**order * exp(-rate * theta)]`` under the named prior."""
    _, density, edges = PRIORS[name]
    with mp.workdps(30):
        return mp.log(
            mp.quad(lambda x: x**order * mp.exp(-rate * x) * density(x), edges)
        )


@pytest.mark.parametrize("observed", [10, 170, 300, 3000])
def test_gamma_poisson_is_negative_binomial_at_any_count(observed):
    prior = MGFPrior.from_registry("gamma", {"alpha": 2.0, "beta": 3.0})
    posterior = MGFDerivative(prior, [observed], "poisson", scale=1.0)
    new = np.array([0, observed, observed + 3])

    expected = nbinom.logpmf(new, 2 + observed, 4 / 5)

    assert posterior.post_predictive(new) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("beta", "scale", "counts"), [(1e4, 1e4, [60, 60]), (1e6, 1e6, [30, 30])]
)
def test_a_small_rate_is_handled(beta, scale, counts):
    """theta**a underflows here although the counts are moderate."""
    prior = MGFPrior.from_registry("gamma", {"alpha": 2.0, "beta": beta})
    posterior = MGFDerivative(prior, counts, "poisson", scale=scale)
    new = np.array([0, counts[0]])
    rate = beta + 2 * scale

    expected = nbinom.logpmf(new, 2 + sum(counts), rate / (rate + scale))

    assert posterior.post_predictive(new) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("name", sorted(PRIOR_PARAMS))
def test_the_predictive_under_every_registry_prior(name):
    prior = MGFPrior.from_registry(name, PRIORS[name][0])
    posterior = MGFDerivative(prior, [1, 2, 1], "poisson", scale=1.3)
    new = np.arange(0, 6)

    normaliser = _log_expectation(name, 4, 3.9)
    expected = [
        float(
            _log_expectation(name, 4 + int(y), 5.2)
            - normaliser
            + int(y) * mp.log(1.3)
            - mp.log(mp.factorial(int(y)))
        )
        for y in new
    ]

    assert posterior.post_predictive(new) == pytest.approx(expected, abs=1e-9)
    total = posterior.post_predictive(np.arange(0, 80), log=False).sum()
    assert total == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("name", sorted(PRIOR_PARAMS))
@pytest.mark.parametrize(
    ("first", "second"), [([0], [1, 0]), ([2, 5], [3]), ([9], [7])]
)
def test_joint_predictive_equals_the_evidence_of_the_update(name, first, second):
    prior = MGFPrior.from_registry(name, PRIORS[name][0])
    posterior = MGFDerivative(prior, first, "poisson", scale=1.3)
    batch = MGFDerivative(prior, first + second, "poisson", scale=1.3)
    expected = batch.evidence() - posterior.evidence()

    joint = posterior.post_predictive(second, individual=False)

    assert joint == pytest.approx(expected, abs=1e-9)
    assert posterior.update(second, scale=1.3).evidence() == pytest.approx(
        expected, abs=1e-9
    )


@pytest.mark.parametrize(
    ("name", "params", "density", "edges"),
    [
        ("uniform", {"a": 0.5, "b": 2.0}, lambda x: 1 / mp.mpf("1.5"), [0.5, 2]),
        ("pareto", {"alpha": 6.5, "xi": 1.2}, lambda x: x**-7.5, [1.2, 3, 9, mp.inf]),
    ],
)
def test_data_at_the_likelihoods_centre(name, params, density, edges):
    """Every observation equals the known mean, so b = 0 and t = -b is the origin."""
    prior = MGFPrior.from_registry(name, params)
    posterior = MGFDerivative(prior, [1.5, 1.5], "laplace", mean=1.5)
    assert posterior.b == 0.0

    def integral(order, rate):
        return mp.quad(lambda x: x**order * mp.exp(-rate * x) * density(x), edges)

    # The Laplace density is (theta / 2) * exp(-theta * |y - mean|).
    for y, distance in ((1.5, 0.0), (2.2, 0.7)):
        expected = float(mp.log(integral(3, distance) / integral(2, 0) / 2))
        assert posterior.post_predictive(y) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("method", ["scipy", "mpmath"])
def test_a_fractional_backend_reaching_a_whole_combined_order(method):
    """Three half-normal observations give a = 1.5, and one more makes it 2."""
    prior = MGFPrior.from_registry("gamma", {"alpha": 2.0, "beta": 3.0})
    posterior = MGFDerivative(prior, [1.0, 2.0, 3.0], "halfnormal", method=method)

    # c * Gamma(4) / Gamma(3.5) * 10**3.5 / (10 + y**2 / 2)**4, c = sqrt(2 / pi).
    for y in (0.7, 2.0):
        expected = float(
            mp.log(
                mp.sqrt(2 / mp.pi)
                * mp.gamma(4)
                / mp.gamma(3.5)
                * mp.mpf(10) ** 3.5
                / (10 + mp.mpf(y) ** 2 / 2) ** 4
            )
        )
        assert posterior.post_predictive(y) == pytest.approx(expected, abs=1e-9)


def test_a_negative_density_is_refused(monkeypatch):
    prior = MGFPrior.from_registry("gamma", {"alpha": 2.0, "beta": 3.0})
    posterior = MGFDerivative(prior, [1, 2], "poisson", scale=1.3)
    monkeypatch.setattr(
        MGFDerivative_class,
        "mgfDerivative",
        lambda order, **kwargs: (np.zeros(len(order)), -np.ones(len(order))),
    )

    with pytest.raises(RuntimeError, match="negative or undefined"):
        posterior.post_predictive([1, 2])
