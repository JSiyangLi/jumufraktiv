"""Sequential updating, including for posteriors that could not update before.

Evidence factorises: conditioning on `y1` and then on `y2` must give the same
total as conditioning on both at once. That identity is the test, and it needs
no reference value — the two sides are computed by different routes through the
package and must agree.

Until the direct-expectation route existed, **no numeric posterior could update
at all**, and since no symbolic backend serves fractional orders, that meant no
fractional posterior could update by any route. The obstacle was that
`to_prior_object`'s numeric route produces a prior carrying a density and no
symbolic MGF, which every *differentiating* backend needs. The expectation route
reads the density and never touches the MGF, so the prior it produces is exactly
what that route consumes.
"""

import gc
import sys
import weakref

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from canonical import registry_prior
from scipy.stats import gamma, nbinom

from conftest import ALPHA, BETA, POISSON_DATA, POISSON_SCALE
from jumufraktiv import symbolic_integerDeriv
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.symbols import param, t, theta, u


@pytest.fixture(params=["closed form", "quadrature"])
def gamma_prior(request, gamma_prior):
    """The canonical prior on each of the two routes that `auto` takes."""
    if request.param == "quadrature":
        gamma_prior.log_mgf_derivative = None
    return gamma_prior


def _evidence(posterior):
    """The log evidence, checked finite.

    No sign to check: the evidence is a probability, so a negative value is a
    numerical failure and the constructor refuses it rather than returning a
    flag. See `MGFDerivative.evidence`.
    """
    log_evidence = float(posterior.evidence())
    assert np.isfinite(log_evidence)
    return log_evidence


@pytest.mark.parametrize(
    "likelihood,data,extra,new",
    [
        # a = n/2 = 1.5: a FRACTIONAL posterior, which could not update at all.
        ("halfnormal", [1.0, 2.0, 3.0], {}, [1.0]),
        # a = 1.5n = 4.5: fractional again, and a larger order.
        ("maxwell-boltzmann", [1.0, 2.0, 3.0], {}, [2.0]),
        # a = sum(y) = 6: integer, which used to work only via the symbolic route.
        ("poisson", POISSON_DATA, {"scale": POISSON_SCALE}, [2]),
    ],
)
def test_evidence_factorises_across_a_sequential_update(
    gamma_prior, likelihood, data, extra, new
):
    """p(y1, y2) = p(y1) * p(y2 | y1), whichever order the data arrives in."""
    staged = MGFDerivative(gamma_prior, data=data, likelihood=likelihood, **extra)
    updated = staged.update(new, likelihood=likelihood, **extra)
    one_shot = MGFDerivative(
        gamma_prior, data=list(data) + list(new), likelihood=likelihood, **extra
    )

    assert _evidence(staged) + _evidence(updated) == pytest.approx(
        _evidence(one_shot), rel=1e-8
    )


def test_a_fractional_posterior_can_be_updated(gamma_prior):
    """Named separately because this is the case that was impossible.

    `halfnormal` on three observations gives `a = 1.5`. Fractional orders have
    no working symbolic backend, and the old guard required one, so this raised
    `ValueError` regardless of the method requested.
    """
    posterior = MGFDerivative(
        gamma_prior, data=[1.0, 2.0, 3.0], likelihood="halfnormal"
    )

    assert posterior.a == pytest.approx(1.5)
    assert not posterior._deriv_is_symbolic

    updated = posterior.update([1.0], likelihood="halfnormal")

    assert isinstance(updated, MGFDerivative)
    assert np.isfinite(_evidence(updated))


def test_the_prior_built_from_a_posterior_exposes_a_density_not_a_log_density(
    gamma_prior,
):
    """`pdf_backend` must return p(theta), not log p(theta).

    It passed `log=self.log`, which is `True` by default, so a container
    expecting a density received a log density. Measured at theta = 1.0 it
    returned -3.14 where the density is 0.0432 — and nothing downstream could
    catch that, because a log density is a perfectly well-formed float that
    merely happens to be negative.
    """
    posterior = MGFDerivative(
        gamma_prior, data=[1.0, 2.0, 3.0], likelihood="halfnormal"
    )

    prior = posterior.to_prior_object()
    points = np.array([0.5, 1.0, 2.0])

    density = np.asarray(prior.pdf_func(points), dtype=float)
    expected = np.exp([posterior.post_density(x, log=True) for x in points])

    assert np.all(density > 0), "a density is never negative"
    assert density == pytest.approx(expected, rel=1e-10)


def test_updating_twice_matches_conditioning_on_everything_at_once(gamma_prior):
    """Two updates in a row, to check the result is itself updatable."""
    first = MGFDerivative(
        gamma_prior, data=POISSON_DATA, likelihood="poisson", scale=POISSON_SCALE
    )
    second = first.update([2], likelihood="poisson", scale=POISSON_SCALE)
    third = second.update([3], likelihood="poisson", scale=POISSON_SCALE)

    one_shot = MGFDerivative(
        gamma_prior,
        data=[*POISSON_DATA, 2, 3],
        likelihood="poisson",
        scale=POISSON_SCALE,
    )

    staged = _evidence(first) + _evidence(second) + _evidence(third)
    assert staged == pytest.approx(_evidence(one_shot), rel=1e-8)


def test_the_conjugate_update_lands_on_the_known_posterior(gamma_prior):
    """The Gamma/Poisson case has a closed form, so check the destination too.

    Factorisation alone could be satisfied by two consistently wrong numbers.
    Conditioning on `POISSON_DATA` then on `[2]` must reach the same posterior
    as conditioning on all of it: Gamma(ALPHA + sum(y), BETA + n*scale).
    """
    pytest.importorskip("scipy")
    from scipy.stats import gamma as gamma_dist

    first = MGFDerivative(
        gamma_prior, data=POISSON_DATA, likelihood="poisson", scale=POISSON_SCALE
    )
    updated = first.update([2], likelihood="poisson", scale=POISSON_SCALE)

    all_data = [*POISSON_DATA, 2]
    shape = ALPHA + sum(all_data)
    rate = BETA + len(all_data) * POISSON_SCALE

    for point in (0.5, 1.0, 2.0):
        assert updated.post_density(point, log=True) == pytest.approx(
            float(gamma_dist.logpdf(point, a=shape, scale=1.0 / rate)), rel=1e-6
        )


# --------------------------------------------------------------------------
# Large counts
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "stages",
    [
        [[200], [0]],
        [[300], [310]],
        [[160, 150], [3]],
        [[90, 100], [5], [20]],
        [[4000], [3900], [4100]],
    ],
)
def test_large_counts_match_the_closed_form_at_every_stage(gamma_prior, stages):
    """theta**a leaves the range of float64 for counts of this size."""
    scale = 0.7
    posterior = MGFDerivative(gamma_prior, stages[0], "poisson", scale=scale)
    shape, rate = ALPHA + sum(stages[0]), BETA + scale * len(stages[0])

    for new in stages[1:]:
        posterior = posterior.update(new, scale=scale)
        expected = nbinom.logpmf(new, shape, rate / (rate + scale)).sum()
        assert posterior.evidence() == pytest.approx(expected, rel=1e-10)
        shape, rate = shape + sum(new), rate + scale * len(new)

    points = shape / rate * np.array([0.9, 1.0, 1.1])
    assert posterior.post_density(points) == pytest.approx(
        gamma.logpdf(points, shape, scale=1 / rate), abs=1e-9
    )


def test_the_default_route_does_not_differentiate_the_mgf(gamma_prior, monkeypatch):
    """The cost of the derivative grows with the count, and nothing here uses it."""
    orders = []
    original = symbolic_integerDeriv.cached_diff

    def recording(expr, symbol, order):
        orders.append(order)
        return original(expr, symbol, order)

    monkeypatch.setattr(symbolic_integerDeriv, "cached_diff", recording)

    posterior = MGFDerivative(gamma_prior, [12], "poisson", scale=0.7)
    updated = posterior.update([9], scale=0.7)
    updated.evidence()
    updated.post_predictive([3, 8], scale=0.7)
    updated.post_density(4.0)
    updated.post_cdf(4.0)
    assert orders == []

    # The expression is still there for whoever asks.
    assert updated._deriv_is_symbolic
    assert updated.prior.mgf_sym.free_symbols == {t}
    assert orders == [12]


def test_the_symbolic_forms_of_the_new_prior():
    """Order 40 cancels in the uniform MGF; the density must not inherit that."""
    prior = MGFPrior.from_registry("uniform", {"a": 0.5, "b": 2.0})
    posterior = MGFDerivative(prior, [40], "poisson", scale=1.3)
    new_prior = posterior.update([1], scale=1.3).prior

    with mp.workdps(30):
        norm = mp.quad(lambda x: x**40 * mp.exp(-1.3 * x), [0.5, 1.5, 2])
        expected = float(mp.mpf("1.7") ** 40 * mp.exp(-1.3 * 1.7) / norm)
    assert float(new_prior.pdf_sym.subs(theta, 1.7)) == pytest.approx(
        expected, rel=1e-10
    )
    assert new_prior.pdf_sym.subs(theta, 2.1) == 0


def test_the_symbolic_mgf_after_two_updates(gamma_prior):
    posterior = MGFDerivative(gamma_prior, [2, 1], "poisson", scale=0.7)
    new_prior = posterior.update([4], scale=0.7).update([3], scale=0.7).prior
    shape, rate = ALPHA + 7, BETA + 3 * 0.7

    for point in (-2.0, 0.0, 1.5):
        expected = (rate / (rate - point)) ** shape
        assert float(new_prior.mgf_sym.subs(t, point)) == pytest.approx(expected)
        assert float(new_prior.mgf(point)) == pytest.approx(expected)
        assert float(new_prior.cgf(point)) == pytest.approx(np.log(expected))


def test_a_long_sequence_stays_as_cheap_as_a_short_one():
    """The density is reached through the same number of calls after 40 updates."""
    depths = []

    def density(x, xp, **params):
        frame, depth = sys._getframe(), 0
        while frame is not None:
            frame, depth = frame.f_back, depth + 1
        depths.append(depth)
        return 1.4 * xp.exp(-1.4 * x)

    prior = MGFPrior(
        mgf_backend=lambda x, xp, **params: 1.4 / (1.4 - x), pdf_backend=density
    ).as_MGFPrior()
    posterior = MGFDerivative(prior, [1], "poisson", scale=0.7)

    def depth_of_density():
        depths.clear()
        posterior.post_density(1.1)
        return max(depths)

    posterior = posterior.update([2], scale=0.7)
    early = depth_of_density()
    for _ in range(40):
        posterior = posterior.update([2], scale=0.7)

    assert depth_of_density() == early
    assert posterior.post_density(1.1) == pytest.approx(
        gamma.logpdf(1.1, 1 + 1 + 82, scale=1 / (1.4 + 42 * 0.7)), abs=1e-9
    )


# --------------------------------------------------------------------------
# Half-integer orders
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("likelihood", "known"),
    [
        ("halfnormal", {}),
        ("normal", {"mean": 0.4}),
        ("levy", {"location": 0.3}),
        ("maxwell-boltzmann", {}),
    ],
)
def test_a_half_integer_posterior_takes_an_even_number_of_points(
    gamma_prior, likelihood, known
):
    """The new order is whole, and the prior it meets has no symbolic MGF."""
    first, second = [1.0, 2.0, 3.0], [1.5, 2.5]
    staged = MGFDerivative(gamma_prior, first, likelihood, **known)
    updated = staged.update(second, **known)
    batch = MGFDerivative(gamma_prior, first + second, likelihood, **known)

    assert staged.evidence() + updated.evidence() == pytest.approx(
        batch.evidence(), abs=1e-9
    )

    # A count likelihood on the same rate also has a whole order.
    counted = staged.update([3], likelihood="poisson", scale=0.7)
    shape, rate = ALPHA + staged.a, BETA + staged.b
    assert counted.evidence() == pytest.approx(
        nbinom.logpmf(3, shape, rate / (rate + 0.7)), abs=1e-9
    )


# --------------------------------------------------------------------------
# Domain of the MGF and of the moments
# --------------------------------------------------------------------------
@pytest.mark.parametrize("likelihood", ["poisson", "halfnormal"])
def test_the_mgf_bound_moves_with_every_update(gamma_prior, likelihood):
    known = {"scale": 0.7} if likelihood == "poisson" else {}
    posterior = MGFDerivative(gamma_prior, [1, 2, 3], likelihood, **known)
    shape, rate = ALPHA + posterior.a, BETA + posterior.b

    for new in ([5, 7], [1], [2, 2]):
        posterior = posterior.update(new, likelihood=likelihood, **known)
        shape, rate = shape + posterior.a, rate + posterior.b

        for above in (rate * 1.001, 10 * rate):
            with pytest.raises(ValueError, match="does not exist"):
                posterior.post_mgf(above)
        below = 0.6 * rate
        assert posterior.post_mgf(below) == pytest.approx(
            shape * np.log(rate / (rate - below)), rel=1e-9
        )


def test_moments_at_the_origin_after_an_update():
    """With b = 0 the posterior keeps a power-law tail, lighter by a."""
    prior = MGFPrior.from_registry("pareto", {"alpha": 3.2, "xi": 0.8})
    known = {"mean": 1.5}
    posterior = MGFDerivative(prior, [1.5], "laplace", **known).update([1.5], **known)

    # E[theta**2] / E[theta] for a Pareto prior, and the factor 1 / 2 of c(y).
    assert posterior.evidence() == pytest.approx(
        np.log(0.8 * (3.2 - 1) / (3.2 - 2) / 2), abs=1e-9
    )
    assert posterior.prior.max_finite_moment == pytest.approx(2.2)
    assert posterior.update([1.5], **known).evidence() == pytest.approx(
        np.log(0.8 * (3.2 - 2) / (3.2 - 3) / 2), abs=1e-9
    )
    with pytest.raises(ValueError):
        posterior.update([1.5, 1.5], **known)
    assert posterior.update([1.5, 1.7], **known).prior.max_finite_moment < 2


def test_free_hyperparameters_keep_the_bounds():
    alpha = sp.Symbol("alpha", positive=True, real=True)
    prior = MGFPrior(
        mgf_sym=(3 / (3 - t)) ** alpha,
        pdf_sym=3**alpha * theta ** (alpha - 1) * sp.exp(-3 * theta) / sp.gamma(alpha),
        mgf_finite_below=3.0,
    ).as_MGFPrior()
    posterior = MGFDerivative(prior, [1, 2], "poisson", method="symbolic", scale=0.7)

    new_prior = posterior.to_prior_object()

    assert new_prior.mgf_finite_below == pytest.approx(4.4)
    updated = posterior.update([4], scale=0.7)
    assert float(updated.evidence().subs(alpha, 2.5)) == pytest.approx(
        nbinom.pmf(4, 5.5, 4.4 / 5.1), rel=1e-9
    )


# --------------------------------------------------------------------------
# What the updated posterior offers
# --------------------------------------------------------------------------
@pytest.mark.parametrize("likelihood", ["poisson", "halfnormal"])
def test_cdf_quantile_interval_and_sample_survive_updates(gamma_prior, likelihood):
    known = {"scale": 0.7} if likelihood == "poisson" else {}
    posterior = MGFDerivative(gamma_prior, [1, 2, 3], likelihood, **known)
    shape, rate = ALPHA + posterior.a, BETA + posterior.b
    for new in ([5, 7], [1]):
        posterior = posterior.update(new, likelihood=likelihood, **known)
        shape, rate = shape + posterior.a, rate + posterior.b
    exact = gamma(shape, scale=1 / rate)

    points = exact.ppf([1e-6, 0.2, 0.9])
    assert posterior.post_cdf(points) == pytest.approx(exact.logcdf(points), rel=1e-8)
    assert posterior.post_quantile(0.3) == pytest.approx(exact.ppf(0.3), rel=1e-6)
    assert posterior.post_interval(0.8) == pytest.approx(
        exact.ppf([0.1, 0.9]), rel=1e-6
    )
    samples = np.asarray(posterior.post_sample(4, rng=11))
    assert samples.shape == (4,)
    assert np.all((exact.cdf(samples) > 0) & (exact.cdf(samples) < 1))


@pytest.mark.parametrize("method", ["auto", "symbolic"])
def test_the_cdf_of_an_updated_pareto_posterior(method):
    prior = MGFPrior.from_registry("pareto", {"alpha": 2.5, "xi": 0.8})
    posterior = MGFDerivative(prior, [1, 2], "poisson", method=method, scale=0.7)
    updated = posterior.update([3], scale=0.7)

    def mass(upper):
        return mp.quad(lambda x: x ** (6 - 3.5) * mp.exp(-2.1 * x), [0.8, 1, upper])

    expected = float(mass(1.7) / mass(mp.inf))
    assert updated.post_cdf(1.7, log=False) == pytest.approx(expected, rel=1e-8)
    assert updated.post_cdf(0.7, log=False) == 0.0


def test_the_incomplete_mgf_of_the_new_prior(gamma_prior):
    posterior = MGFDerivative(gamma_prior, [2, 1], "poisson", scale=0.7)
    new_prior = posterior.update([4], scale=0.7).prior
    shape, rate = ALPHA + 3, BETA + 1.4

    point, upper = -0.9, 1.1
    expected = shape * np.log(rate / (rate - point)) + gamma.logcdf(
        upper, shape, scale=1 / (rate - point)
    )
    assert new_prior.logimgf(point, upper) == pytest.approx(expected, rel=1e-9)
    assert new_prior.imgf(point, upper) == pytest.approx(np.exp(expected), rel=1e-9)
    with pytest.raises(NotImplementedError, match="JAX"):
        new_prior.imgf_jax(point, upper)


def _mass(order, rate, upper=mp.inf):
    """Integral of theta**order * exp(-rate * theta) times the Pareto(2.5, 0.8) tail."""
    edges = [0.8, 1.5, 4, 16, upper] if upper == mp.inf else [0.8, upper]
    return mp.quad(lambda x: x ** (order - 3.5) * mp.exp(-rate * x), edges)


def test_a_positive_rate_lifts_the_moment_bound():
    prior = MGFPrior.from_registry("pareto", {"alpha": 2.5, "xi": 0.8})
    posterior = MGFDerivative(prior, [1], "poisson").update([3])
    updated = posterior.update([1.5] * 3, likelihood="laplace", mean=1.5)
    expected = float(mp.log(_mass(7, 2) / _mass(4, 2) / 8))
    assert updated.evidence() == pytest.approx(expected, abs=1e-9)


def test_every_form_of_the_prior_after_three_stages():
    prior = MGFPrior.from_registry("pareto", {"alpha": 2.5, "xi": 0.8})
    new_prior = (
        MGFDerivative(prior, [2, 1], "poisson", scale=0.7)
        .update([1], scale=0.7)
        .update([2], scale=0.7)
        .to_prior_object()
    )
    norm = _mass(6, 2.8)
    density = float(mp.mpf(1.1) ** 2.5 * mp.exp(-2.8 * 1.1) / norm)
    partial = float(mp.log(_mass(6, 3.7, 1.4) / norm))
    assert float(new_prior.pdf_sym.subs(theta, 1.1)) == pytest.approx(density, rel=1e-9)
    assert new_prior.pdf_func(1.1) == pytest.approx(density, rel=1e-9)
    assert new_prior.logimgf(-0.9, 1.4) == pytest.approx(partial, abs=1e-9)
    assert float(new_prior.logimgf_sym.subs({t: -0.9, u: 1.4})) == pytest.approx(
        partial, abs=1e-9
    )


@pytest.mark.parametrize("data", [([2], [1]), ([1], [1], [1])])
def test_the_mgf_at_the_end_of_its_domain_after_an_update(data):
    """At r = total rate the MGF of a Pareto posterior is a ratio of moments."""
    prior = MGFPrior.from_registry("pareto", {"alpha": 6.5, "xi": 1.2})
    posterior = MGFDerivative(prior, data[0], "poisson")
    for new in data[1:]:
        posterior = posterior.update(new)

    rate = float(len(data))
    evidence = mp.quad(
        lambda x: 6.5 * mp.mpf(1.2) ** 6.5 * x ** (3 - 7.5) * mp.exp(-rate * x),
        [1.2, 2, 5, 20, 60],
    )
    moment = 6.5 * mp.mpf(1.2) ** 3 / 3.5
    assert posterior.post_mgf(rate, log=False) == pytest.approx(
        float(moment / evidence), rel=1e-9
    )

    with pytest.raises(ValueError, match="does not exist"):
        posterior.post_mgf(rate + 1e-9)


def test_the_mgf_at_the_end_of_its_domain_needs_the_moment():
    prior = MGFPrior.from_registry("pareto", {"alpha": 4.0, "xi": 0.8})
    posterior = MGFDerivative(prior, [2], "poisson").update([2])

    with pytest.raises(ValueError, match="does not exist"):
        posterior.post_mgf(2.0)


@pytest.mark.parametrize(
    ("method", "data"), [("auto", [1.0]), ("bell", [1.0, 2.0]), ("jax", [1.0, 2.0])]
)
def test_the_prior_made_from_a_numeric_posterior_is_a_complete_prior(
    gamma_prior, method, data
):
    prior = MGFDerivative(
        gamma_prior, data, "halfnormal", method=method
    ).to_prior_object()

    assert MGFPrior.is_MGFPrior(prior)
    assert prior.as_MGFPrior() is prior
    with pytest.raises(NotImplementedError, match="method='auto'"):
        MGFDerivative(prior, [1, 2], "poisson", method="jax")


def test_jax_refuses_a_pareto_posterior_by_name():
    """Its MGF holds a generalised exponential integral, which JAX has not."""
    prior = MGFPrior.from_registry("pareto", {"alpha": 2.5, "xi": 0.8})
    posterior = MGFDerivative(prior, [1, 2], "poisson")

    with pytest.raises(NotImplementedError, match="method='auto'"):
        posterior.update([1], method="jax")


def test_showing_the_new_prior_differentiates_nothing(gamma_prior, monkeypatch):
    prior = MGFDerivative(gamma_prior, [40], "poisson").to_prior_object()

    def refuse(*args, **kwargs):
        raise AssertionError("the MGF was differentiated")

    monkeypatch.setattr("jumufraktiv.MGFDerivative_class.mgfDerivative", refuse)
    assert "order=40" in repr(prior)


def test_an_update_does_not_keep_the_earlier_posterior(gamma_prior):
    first = MGFDerivative(gamma_prior, [1, 2], "poisson")
    alive = weakref.ref(first)
    second = first.update([3])

    del first
    gc.collect()

    assert alive() is None
    assert np.isfinite(second.evidence())


@pytest.mark.parametrize("method", ["auto", "expectation", "symbolic"])
@pytest.mark.parametrize(
    ("alpha", "xi", "first", "second"),
    [
        (2.0, 1.0, [1, 2, 3], [5, 7]),
        (2.0, 1.0, [0], [1]),
        (2.0, 1.5, [1, 2, 3], [5, 7]),
        (2.0, 2.0, [1, 1, 2], [1, 0]),
        (3.0, 5.0, [1, 2], [2]),
        (2.5, 0.8, [40, 55], [38]),
    ],
)
def test_the_pareto_evidence_factorises(method, alpha, xi, first, second):
    """`p(y1, y2) = p(y1) * p(y2 | y1)`, with each factor checked on its own.

    The updated prior must keep the support of the original one. Mass below
    `xi` adds to the second evidence, by 6.9e-05 nats in the first case and by
    over 30 in the second.
    """

    def log_evidence(data):
        """Poisson counts at unit exposure, integrated over theta > xi."""
        order, rate = sum(data), len(data)
        centre = max(xi, order / rate)
        with mp.workdps(30):
            integral = mp.quad(
                lambda x: x ** (order - alpha - 1) * mp.exp(-rate * x),
                [xi, xi + 0.5, centre + 1, 2 * centre + 5, mp.inf],
            )
            constant = alpha * mp.mpf(xi) ** alpha
            for y in data:
                constant /= mp.factorial(y)
            return mp.log(constant * integral)

    prior = registry_prior("pareto", alpha=alpha, xi=xi)
    posterior = MGFDerivative(
        prior, data=first, likelihood="poisson", scale=1.0, method=method
    )
    updated = posterior.update(new_data=second, likelihood="poisson", scale=1.0)

    exact_first = log_evidence(first)
    assert posterior.evidence() == pytest.approx(float(exact_first), abs=1e-9)
    assert updated.evidence() == pytest.approx(
        float(log_evidence(first + second) - exact_first), abs=1e-9
    )
    assert updated.post_density(0.9 * xi, log=False) == 0.0


# --------------------------------------------------------------------------
# Known parameters of the likelihood
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("likelihood", "data", "new", "known"),
    [
        ("poisson", [1, 2, 3], [5, 7], {"scale": 5.0}),
        ("normal", [1.2, 0.4], [0.9], {"mean": 0.7}),
        ("gamma", [1.2, 0.4], [0.9, 1.1], {"shape": 2.5}),
        ("dagum", [1.2, 0.4], [0.9, 1.1], {"r": 1.5, "s": 0.8}),
    ],
)
def test_an_update_keeps_the_known_parameters(
    gamma_prior, likelihood, data, new, known
):
    staged = MGFDerivative(gamma_prior, data, likelihood, **known)
    batch = MGFDerivative(gamma_prior, data + new, likelihood, **known)
    expected = batch.evidence() - staged.evidence()

    assert staged.update(new).evidence() == pytest.approx(expected, abs=1e-9)
    assert staged.post_predictive(new, individual=False) == pytest.approx(
        expected, abs=1e-9
    )


def test_an_update_can_override_a_known_parameter(gamma_prior):
    staged = MGFDerivative(gamma_prior, [1, 2, 3], "poisson", scale=5.0)
    shape, rate = ALPHA + 6, BETA + 15.0

    updated = staged.update([4], scale=2.0)

    assert updated.evidence() == pytest.approx(
        nbinom.logpmf(4, shape, rate / (rate + 2.0)), abs=1e-9
    )


def test_a_new_likelihood_does_not_inherit_parameters(gamma_prior):
    staged = MGFDerivative(gamma_prior, [1, 2, 3], "poisson", scale=5.0)

    updated = staged.update([1.5], likelihood="rayleigh")

    assert updated._ready_kwargs == {}


def test_per_observation_parameters_are_not_reused(gamma_prior):
    """Three exposures must not be matched by position to three new counts."""
    staged = MGFDerivative(gamma_prior, [1, 2, 3], "poisson", scale=[0.7, 1.4, 2.1])

    for call in (staged.update, staged.post_predictive):
        with pytest.raises(ValueError, match="new observations"):
            call([4, 5, 6])
    shape, rate = ALPHA + 6, BETA + 4.2
    assert staged.post_predictive(4, scale=0.9) == pytest.approx(
        nbinom.logpmf(4, shape, rate / (rate + 0.9)), abs=1e-9
    )


def test_backend_options_are_kept_with_the_method(gamma_prior):
    staged = MGFDerivative(gamma_prior, [1, 2], "poisson", scale=0.7, tol=1e-8)

    assert staged.update([3])._deriv_kwargs == {"tol": 1e-8}
    assert staged.update([3], tol=1e-6)._deriv_kwargs == {"tol": 1e-6}
    assert staged.update([3], method="symbolic")._deriv_kwargs == {}


def test_a_misspelt_parameter_is_named_first(gamma_prior):
    staged = MGFDerivative(gamma_prior, [1, 2, 3], "poisson", scale=[0.7, 1.4, 2.1])

    with pytest.raises(TypeError, match="did you mean 'scale'"):
        staged.update([4], scales=2.0)


def test_a_symbolic_predictive_takes_one_value_per_observation(gamma_prior):
    known = {"likelihood": "poisson", "scale": [0.7, 1.4]}
    numeric = MGFDerivative(gamma_prior, [1, 2], **known)
    symbolic = MGFDerivative(gamma_prior, [1, 2], method="symbolic", **known)

    alpha = param("alpha")
    free = MGFPrior(
        mgf_sym=(BETA / (BETA - t)) ** alpha,
        pdf_sym=BETA**alpha
        * theta ** (alpha - 1)
        * sp.exp(-BETA * theta)
        / sp.gamma(alpha),
    ).as_MGFPrior()
    expression = MGFDerivative(free, [1, 2], method="symbolic", **known)

    expected = numeric.post_predictive([1, 2], scale=[0.7, 0.9])
    assert symbolic.post_predictive([1, 2], scale=[0.7, 0.9]) == pytest.approx(expected)
    got = expression.post_predictive([1, 2], scale=[0.7, 0.9])
    assert [float(x.subs(alpha, ALPHA)) for x in got] == pytest.approx(list(expected))
    for wrong in ({}, {"scale": [0.7, 0.9, 1.0]}):
        with pytest.raises(ValueError, match="new observations"):
            expression.post_predictive([1, 2], **wrong)


def test_a_stored_parameter_is_not_shared_with_the_caller(gamma_prior):
    scale = np.array(5.0)
    staged = MGFDerivative(gamma_prior, [1, 2, 3], "poisson", scale=scale)
    before = staged.update([4]).evidence()
    scale[...] = 50.0
    assert staged.update([4]).evidence() == before
