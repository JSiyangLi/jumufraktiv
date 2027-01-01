"""The Laplace approximation of clusters that `MGFLinearModel` cannot evaluate exactly.

The references are in `laplace_reference.py`: quadrature over two parameters, quadrature
along a line of them, and the closed form for gamma priors and one shared count. Each
bound is a little above the error that was measured, so a change that makes the
approximation worse fails.
"""

import math

import numpy as np
import pytest
from laplace_reference import (
    PRIORS,
    along_a_line,
    by_quadrature,
    overlapping_sources,
    shared_total,
    shared_total_of_mixtures,
)
from scipy import stats
from scipy.special import gammaincc

from jumufraktiv import MGFLinearModel, MGFPrior
from jumufraktiv.laplace_approximation import _Integrand

COUPLED = [[1.0, 0.3], [0.2, 1.0], [0.5, 0.5]]


def registry(name):
    return MGFPrior.from_registry(name, params=PRIORS[name][0])


def approximate(prior, data, design, offset=0.0, **options):
    """A model with every coupled cluster approximated, and its expected warning."""
    with pytest.warns(UserWarning, match="Laplace approximation"):
        return MGFLinearModel(
            prior,
            data,
            design,
            offset,
            approximation="laplace",
            force_approximation=True,
            **options,
        )


def check_error(model, exact, bound):
    """The error is below `bound`, and the model's own estimate of it is right."""
    error = model.evidence() - exact
    (cluster,) = model.clusters
    assert abs(error) < bound
    assert cluster.laplace.estimated_error == pytest.approx(error, abs=0.05)


# ==========================================================================
# The error of the approximation
# ==========================================================================
@pytest.mark.parametrize(
    "names,exposure,bound",
    [
        (["gamma", "gamma"], 3, 0.012),
        (["gamma", "gamma"], 300, 0.008),
        (["lognormal", "inverse gaussian"], 3, 0.012),
        (["truncated normal", "gamma"], 30, 0.012),
        (["uniform", "uniform"], 30, 0.05),
        (["pareto", "lognormal"], 30, 0.08),
        (["broken power law", "broken power law"], 3, 0.06),
        (["broken power law", "broken power law"], 300, 0.06),
    ],
)
def test_the_error_for_two_parameters(names, exposure, bound):
    priors = [registry(name) for name in names]
    for seed in range(4):
        data = overlapping_sources(names[0], 2, exposure, seed)
        check_error(approximate(priors, *data), by_quadrature(names, *data), bound)


@pytest.mark.parametrize("name", sorted(PRIORS))
def test_independent_parameters_are_exact(name):
    """Two parameters that hardly share a count, for every kind of prior.

    The second count is at the lower end of the support, in the middle, or far above
    it, so the maximum of the integrand is at an end, near a jump and far from both.
    """
    tiny = 1e-13
    for count in (0, 1, 3, 40):
        design = np.array([[1.0, 0.0], [0.0, 1.0], [tiny, tiny]])
        # The shared row has an offset, and so couples the two parameters by 1e-13.
        model = approximate(registry(name), [2, count, 1], design, [0.0, 0.1, 1.0])

        expected = along_a_line(name, [2], np.eye(1), [0.0])
        expected += along_a_line(name, [count], np.eye(1), [0.1]) - 1.0
        # The variance and the displacement of each parameter only enter through the
        # coupling, so nothing but quadrature error is left.
        assert model.evidence() == pytest.approx(expected, abs=2e-9)


def test_the_plain_formula_is_the_evidence_without_the_correction():
    """`log l(z) + k/2 log 2 pi - 1/2 log |H|` by hand, for a Gamma(2, 1) prior."""
    y, design = np.array([4.0, 6.0, 3.0]), np.array(COUPLED)
    model = approximate(registry("gamma"), y, design)
    (cluster,) = model.clusters
    fit = cluster.laplace
    theta = np.array(fit.mode)

    mean = design @ theta
    share = design * theta / mean[:, None]
    # A Gamma(2, 1) prior has log density 2 z - e^z in z = log(theta).
    slope = y @ share - theta * design.sum(axis=0)
    np.testing.assert_allclose(slope + 2.0 - theta, 0.0, atol=1e-6)
    hessian = (share.T * y) @ share - np.diag(slope - theta)
    log_det = math.log(np.linalg.det(hessian))
    peak = stats.poisson.logpmf(y, mean).sum() + (2.0 * np.log(theta) - theta).sum()

    assert fit.at_edge == (False, False)
    assert fit.log_det_hessian == pytest.approx(log_det, abs=1e-8)
    assert cluster.log_contribution - fit.log_correction == pytest.approx(
        peak + math.log(2.0 * math.pi) - 0.5 * log_det, abs=1e-8
    )


@pytest.mark.parametrize(
    "names,bound",
    [(["lognormal", "gamma"], 0.003), (["lognormal", "broken power law"], 0.025)],
)
@pytest.mark.parametrize("shape", [[2.0, 2.0, 4.0], [1.5, 2.25, 3.7]])
def test_fractional_orders(names, bound, shape):
    """The order of the gamma likelihood is its shape, and one bound holds for all."""
    shape = np.array(shape)
    design = np.array([[1.0, 0.1], [0.1, 1.0], [0.6, 0.0]])
    offset, y = np.array([0.0, 0.4, 0.0]), np.array([0.6, 0.9, 1.1])
    model = approximate(
        [registry(name) for name in names],
        y,
        design,
        offset,
        likelihood="gamma",
        shape=shape,
    )

    # y^(a - 1) beta^a e^(-beta y) / Gamma(a) is a / y times the Poisson formula for
    # the count a and the mean beta y.
    exact = by_quadrature(names, shape, design * y[:, None], offset * y)
    exact += np.log(shape / y).sum()
    (cluster,) = model.clusters
    assert cluster.method == "laplace"
    assert math.isinf(cluster.coefficients) == (shape[0] == 1.5)
    assert model.evidence() == pytest.approx(exact, abs=bound)


@pytest.mark.parametrize(
    "name,bound", [("gamma", 0.05), ("pareto", 0.3), ("broken power law", 0.2)]
)
def test_twelve_sources_that_the_exact_method_refuses(name, bound):
    prior = registry(name)
    for seed in (0, 1):
        data = overlapping_sources(name, 12, 30, seed)
        with pytest.raises(ValueError, match=r"too large .* approximation='laplace'"):
            MGFLinearModel(prior, *data)

        with pytest.warns(UserWarning, match="1 of the 1 cluster"):
            model = MGFLinearModel(prior, *data, approximation="laplace")

        (cluster,) = model.clusters
        assert cluster.coefficients > 1e7
        check_error(model, along_a_line(name, *data, nodes=8), bound)


def one_shared_count(k, alpha, count, own=None):
    """A model's arguments and its log evidence, with Gamma(alpha, alpha) priors.

    The parameters share `count` equally. With `own`, each also has that count with the
    mean ``3 theta[i]``.
    """
    prior = MGFPrior.from_registry("gamma", {"alpha": alpha, "beta": alpha})
    design, rate = np.full((1, k), count / k), 0.0
    data = [count]
    if own is not None:
        rate = 3.0
        data, design = [*[own] * k, count], np.vstack([rate * np.eye(k), design])
    exact = shared_total(alpha, [own or 0] * k, count, rate, count / k)
    return (prior, data, design), exact


@pytest.mark.parametrize(
    "k,alpha,count,own,bound",
    [
        (2, 1.0, 100, None, 0.09),
        (2, 5.0, 10_000, None, 0.03),
        (12, 2.0, 30, None, 0.1),
        (25, 1.0, 10, None, 0.03),
        (12, 0.5, 300, 4, 0.15),
    ],
)
def test_a_count_that_every_parameter_shares(k, alpha, count, own, bound):
    arguments, exact = one_shared_count(k, alpha, count, own)
    check_error(approximate(*arguments), exact, bound)


def test_the_reference_along_a_line():
    """For three sources, against an integral over the third of the other two."""
    counts, design, offset = overlapping_sources("uniform", 3, 3, 0)
    x, w = np.polynomial.legendre.leggauss(40)
    third = 0.3 + 3.7 * (x + 1.0) / 2.0
    parts = [
        by_quadrature(["uniform"] * 2, counts, design[:, :2], offset + design[:, 2] * v)
        for v in third
    ]
    expected = np.logaddexp.reduce(parts + np.log(w / 2.0))
    assert along_a_line("uniform", counts, design, offset) == pytest.approx(
        expected, abs=1e-10
    )


@pytest.mark.parametrize("alpha", [0.05, 2.0])
@pytest.mark.parametrize("scale,bound", [(1e5, 1e-4), (1e9, 1e-4), (1e11, 5e-3)])
def test_large_counts_with_an_offset(alpha, scale, bound):
    """The error falls with the counts until rounding takes over.

    The likelihood is positive at Theta = 0.
    """
    prior = MGFPrior.from_registry("gamma", {"alpha": alpha, "beta": alpha})
    design, offset = scale * np.array([[1.0, 0.2], [0.1, 0.7]]), 0.1 * scale
    y = scale * np.array([1.4, 0.6])
    model = approximate(prior, y, design, offset)

    # The likelihood is close to a normal density around the solution of
    # offset + design @ theta = y, over which the prior is flat.
    theta = np.linalg.solve(design, y - offset)
    log_prior = stats.gamma(alpha, scale=1.0 / alpha).logpdf(theta).sum()
    expected = log_prior - math.log(np.linalg.det(design))
    assert model.evidence() == pytest.approx(expected, abs=bound)


def test_rounding_gives_no_starting_values():
    """Far from its maximum a curve with terms of 1e13 is flat up to rounding."""
    design, y = np.array([[1e12, 2e11], [1e11, 7e11]]), np.array([1.4e12, 6e11])
    prior = MGFPrior.from_registry("gamma", {"alpha": 0.05, "beta": 0.05})
    integrand = _Integrand(
        [prior] * 2,
        np.zeros(2),
        -design.sum(axis=0),
        design,
        np.full(2, 1e11),
        y,
        np.ones(2),
    )
    _, moves = integrand.starts()
    assert len(moves) < 10


def test_the_sampling_covers_the_support():
    """Otherwise the estimate lacks the mass next to an end."""
    integrand = _Integrand(
        [registry("uniform")] * 2,
        np.zeros(2),
        -np.ones(2),
        np.ones((1, 2)),
        np.zeros(1),
        np.array([3.0]),
        np.ones(1),
    )
    scores, z = integrand.normal_scores(0, np.zeros(2), 1.0)
    assert np.exp(z[[0, -1]]) == pytest.approx([0.3, 4.0], rel=1e-12)
    assert np.all(np.diff(scores) > 0.0)


# Each parameter is off, near 0.01, or on, near 5, and one count shows how many are on.
SIX = {"weights": [0.8, 0.2], "alpha": [2.0, 200.0], "beta": [200.0, 40.0]}
EIGHT = {"weights": [0.7, 0.3], "alpha": [2.0, 100.0], "beta": [200.0, 20.0]}


def on_off(params, own, total, rate, shared_rate=300.0):
    """A model's arguments, and its log evidence."""
    k = len(own)
    data, design = [total], np.full((1, k), shared_rate)
    if rate:
        data, design = [*own, total], np.vstack([rate * np.eye(k), design])
    exact = shared_total_of_mixtures(*params.values(), own, total, rate, shared_rate)
    return (MGFPrior.from_registry("gamma mixture", params), data, design), exact


def test_the_highest_of_many_maxima_is_found():
    """The counts of 29 and 31 show which two of the eight parameters are on."""
    arguments, exact = on_off(EIGHT, [1, 29, 31, 0, 0, 0, 0, 0], 3039, 6.0)
    assert exact == pytest.approx(-19.48, abs=0.01)
    check_error(approximate(*arguments), exact, 0.02)


def test_counts_with_an_offset_guide_the_search():
    """Six parameters are on. The offset is too small to change the evidence."""
    params = {"weights": [0.7, 0.3], "alpha": [2.0, 100.0], "beta": [10.0, 20.0]}
    own = [0, 17, 3, 22, 24, 14, 11, 16]
    arguments, exact = on_off(params, own, 3137, 3.0, shared_rate=100.0)
    check_error(approximate(*arguments, 1e-9), exact, 0.02)


def test_a_search_beside_an_edge_goes_on():
    """Newton steps alone stop beside the break of the density."""
    params = {"gamma1": 0.8, "gamma2": 3.1, "g1": 0.2, "g2": 0.5}
    prior = MGFPrior.from_registry("broken power law", params)
    arguments = prior, [19, 13], [[6.9, 6.7], [6.2, 0.0]], [0.0, 1.0]
    check_error(approximate(*arguments), MGFLinearModel(*arguments).evidence(), 0.26)


# Off, near 0.05, or on, near 1.
RARE = {"weights": [0.99, 0.01], "alpha": [20.0, 400.0], "beta": [400.0, 400.0]}


@pytest.mark.parametrize("count,on", [(60, False), (300, True)])
def test_one_parameter_with_two_modes(count, on):
    """The shared count shows which mode holds the integral, against its weight."""
    low = MGFPrior.from_registry("gamma", {"alpha": 100.0, "beta": 400.0})
    rare = MGFPrior.from_registry("gamma mixture", RARE)
    arguments = [rare, low], [count], [[300.0, 300.0]]
    model = approximate(*arguments)
    check_error(model, MGFLinearModel(*arguments).evidence(), 0.002)
    assert (model.clusters[0].laplace.mode[0] > 0.5) == on


def test_an_improper_prior():
    """A density of 1 above 0.5, which the shared count alone makes integrable."""
    prior = MGFPrior.from_registry("heaviside", {"k": 0.5})
    # With v = 2 (theta_0 + theta_1) the evidence is the integral of
    # (v - 2) / 4 times the Poisson probability of 7 at the mean v, from v = 2.
    exact = math.log((8 * gammaincc(9, 2.0) - 2 * gammaincc(8, 2.0)) / 4)
    with pytest.warns(UserWarning, match="A prior is improper"):
        model = MGFLinearModel(
            prior,
            [7],
            [[2.0, 2.0]],
            approximation="laplace",
            force_approximation=True,
        )
    assert model._log_evidence == pytest.approx(exact, abs=0.13)
    with pytest.raises(ValueError, match="'heaviside' is improper"):
        model.evidence()


@pytest.mark.parametrize("unit", [1e-30, 1e30])
def test_the_unit_of_theta_does_not_matter(unit):
    y, design, offset = overlapping_sources("broken power law", 3, 10, 1)

    def evidence(u):
        params = {"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4 * u, "g2": 1.5 * u}
        prior = MGFPrior.from_registry("broken power law", params)
        return approximate(prior, y, design / u, offset).evidence()

    assert evidence(unit) == pytest.approx(evidence(1.0), abs=1e-7)


def test_the_evidence_is_continuous_where_a_maximum_reaches_an_end():
    """A step there would upset a fit of the lower end of the support."""

    def model(low):
        pareto = MGFPrior.from_registry("pareto", {"alpha": 1.5, "xi": low})
        design = [[3.0, 2.0], [2.0, 3.0]]
        return approximate([pareto, registry("gamma")], [30, 20], design)

    inside, at_end = 5.0, 9.0
    while at_end - inside > 1e-5:
        middle = 0.5 * (inside + at_end)
        if model(middle).clusters[0].laplace.at_edge[0]:
            at_end = middle
        else:
            inside = middle
    below, above = model(inside), model(at_end)
    assert [m.clusters[0].laplace.at_edge[0] for m in (below, above)] == [False, True]
    assert below.evidence() == pytest.approx(above.evidence(), abs=1e-4)


def test_rescaling_one_parameter_changes_nothing():
    """The scan for starting values has a fixed step in ``log(theta)``."""
    y, design, offset = overlapping_sources("lognormal", 2, 3, 0)

    def evidence(unit):
        mu, sigma = PRIORS["lognormal"][0].values()
        scaled = {"mu": mu + math.log(unit), "sigma": sigma}
        priors = [MGFPrior.from_registry("lognormal", scaled), registry("lognormal")]
        return approximate(priors, y, design / [unit, 1.0], offset).evidence()

    assert evidence(3e5) == pytest.approx(evidence(1.0), abs=1e-7)


# ==========================================================================
# Which clusters are approximated, and how the model says so
# ==========================================================================
def three_clusters(**options):
    """A cluster of two that is expanded, one that is too large, and one alone."""
    design = np.zeros((6, 5))
    design[:2, :2] = [[1.0, 0.5], [0.0, 1.0]]
    design[2:5, 2:4] = np.array(COUPLED)
    design[5, 4] = 2.0
    return MGFLinearModel(
        registry("gamma"),
        [2, 3, 3000, 3500, 2500, 4],
        design,
        [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        **options,
    )


def test_only_the_cluster_without_an_exact_result_is_approximated():
    with pytest.raises(ValueError, match="2 latent parameters 2, 3 is too large"):
        three_clusters()
    with pytest.warns(UserWarning, match=r"1 of the 3 cluster\(s\)") as caught:
        model = three_clusters(approximation="laplace")
    assert caught[0].filename == __file__

    assert [c.method for c in model.clusters] == ["expansion", "laplace", "derivative"]
    assert [c.laplace is None for c in model.clusters] == [True, False, True]
    assert model.clusters[1].coefficients > 1e7
    assert "1 of them approximate" in repr(model)

    # The exact clusters are those of a model that holds them alone.
    first = MGFLinearModel(registry("gamma"), [2, 3], [[1, 0.5], [0, 1]], [0.5, 0])
    last = MGFLinearModel(registry("gamma"), [4], [[2.0]])
    assert model.clusters[0].log_contribution == pytest.approx(
        first.evidence(), abs=1e-12
    )
    assert model.clusters[2].log_contribution == pytest.approx(
        last.evidence(), abs=1e-12
    )
    total = model.log_constant + sum(c.log_contribution for c in model.clusters)
    assert model.evidence() == pytest.approx(total, abs=1e-9)
    assert "0 of them approximate" in repr(last)


def test_a_cluster_of_too_much_work_is_approximated(monkeypatch):
    """Here the array of coefficients is small."""
    monkeypatch.setattr("jumufraktiv.MGFLinearModel_class.MAX_WORK", 10)
    arguments = registry("gamma"), [4, 6, 3], COUPLED
    with pytest.raises(ValueError, match="too large"):
        MGFLinearModel(*arguments)
    with pytest.warns(UserWarning, match="Laplace"):
        model = MGFLinearModel(*arguments, approximation="laplace")
    assert model.clusters[0].method == "laplace"


def test_force_approximation_reaches_every_coupled_cluster():
    with pytest.warns(UserWarning, match="2 of the 3"):
        model = three_clusters(approximation="laplace", force_approximation=True)
    assert [c.method for c in model.clusters] == ["laplace", "laplace", "derivative"]


def test_a_model_gives_the_same_result_twice():
    """The draws of the sampling are fixed."""
    arguments = registry("gamma"), [4, 6, 3], COUPLED
    first, second = approximate(*arguments), approximate(*arguments)
    assert first.clusters == second.clusters


def test_exact_clusters_give_no_warning():
    """`approximation="laplace"` changes nothing where the exact method works."""
    arguments = registry("gamma"), [4, 6, 3], COUPLED
    allowed = MGFLinearModel(*arguments, approximation="laplace")

    assert allowed.evidence() == MGFLinearModel(*arguments).evidence()
    assert allowed.clusters[0].method == "expansion"


def test_a_large_approximated_cluster_beside_a_small_exact_one():
    """Its digits do not matter to the others, and a tiny step into it is refused."""
    counts, design = [10**10, 2 * 10**10, 10**10, 3], np.zeros((4, 3))
    design[:3, :2] = [[1e10, 0.0], [0.0, 2e10], [0.5e10, 0.5e10]]
    design[3, 2] = 1.0
    model = approximate(registry("gamma"), counts, design, method="analytic")
    alpha, beta = (registry("gamma").params[key] for key in ("alpha", "beta"))

    mean = model.post_raw_moment([0, 0, 1], log=False)
    assert mean == pytest.approx((float(alpha) + 3) / (float(beta) + 1), rel=1e-13)
    with pytest.raises(NotImplementedError, match="parameters 0, 1 is approximated"):
        model.post_mgf([1e-9, 0, 0])


def test_posterior_results_of_an_approximated_cluster_are_refused():
    with pytest.warns(UserWarning, match="Laplace"):
        model = three_clusters(approximation="laplace")

    refused = pytest.raises(NotImplementedError, match="parameters 2, 3 is approxim")
    with refused:
        model.post_raw_moment([0, 0, 1, 0, 0])
    with refused:
        model.post_mgf([0, 0, 0, 0.1, 0])
    with refused:
        model.posterior(2)
    with refused:
        model.post_ratio_cdf(4, 3, 1.0)
    # The last parameter is Gamma(2 + 4, 1 + 2), whatever the others are.
    assert model.post_raw_moment([0, 0, 0, 0, 1], log=False) == pytest.approx(2.0)
    assert model.post_mgf([0, 0, 0, 0, 1], log=False) == pytest.approx(1.5**6)
    assert model.posterior(4).post_raw_moment(1, log=False) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "options,error,message",
    [
        ({"approximation": "saddlepoint"}, NotImplementedError, "not defined yet"),
        ({"approximation": "laplase"}, ValueError, "Invalid approximation 'laplase'"),
        ({"force_approximation": True}, ValueError, "needs approximation='laplace'"),
    ],
)
def test_the_options_are_checked(options, error, message):
    with pytest.raises(error, match=message):
        MGFLinearModel(registry("gamma"), [4, 6, 3], COUPLED, **options)


# ==========================================================================
# Clusters for which the approximation is refused
# ==========================================================================
def refused(message, prior, data, design, error=ValueError, **options):
    with pytest.raises(error, match=message):
        MGFLinearModel(
            prior,
            data,
            design,
            approximation="laplace",
            force_approximation=True,
            **options,
        )


@pytest.mark.parametrize(
    "k,alpha,count,own",
    [
        (25, 1.0, 1000, None),
        (25, 0.5, 100, None),
        (12, 0.1, 100, None),
        (6, 0.1, 20, 0),
    ],
)
def test_a_large_error_is_refused(k, alpha, count, own):
    """One count ties the parameters together. The errors are between 1 and 8."""
    arguments, _ = one_shared_count(k, alpha, count, own)
    refused("unreliable for it|could not be checked", *arguments)


def test_the_error_of_a_refused_cluster_is_known(monkeypatch):
    """Two broken power laws with one count between them."""
    data = np.array([100]), np.array([[30.0, 60.0]])
    prior = registry("broken power law")
    refused(r"is -?[\d.]+ by the .* and -?[\d.]+ by importance", prior, *data)
    monkeypatch.setattr("jumufraktiv.laplace_approximation.MAX_ERROR", math.inf)
    exact = by_quadrature(["broken power law"] * 2, *data, 0.0)
    model = approximate(prior, *data)
    assert abs(model.evidence() - exact) > 1.0
    check_error(model, exact, 2.0)


def test_a_cluster_that_sampling_cannot_check_is_refused():
    """A count of 10 000 leaves the two parameters on a thin curve."""
    prior = MGFPrior.from_registry("gamma", {"alpha": 2.0, "beta": 2.0})
    refused("could not be checked", prior, [10_000], [[5e3, 5e3]])
    # Here one of them also varies over more than the range of a float64.
    prior = MGFPrior.from_registry("gamma", {"alpha": 0.1, "beta": 0.1})
    refused("of the mass uncertain", prior, [10_000], [[5e3, 5e3]])


def narrow_modes(ratio, shape, first=0.5):
    """A gamma mixture with modes near 1, of weight `first`, and `ratio`."""
    params = {"weights": [first, 1.0 - first], "alpha": [shape] * 2}
    return MGFPrior.from_registry(
        "gamma mixture", {**params, "beta": [shape, shape / ratio]}
    )


def test_two_maxima_are_refused():
    """Either parameter can explain a count of 30 under a heavy-tailed prior."""
    refused("parameters 0, 1: .* more than one max", registry("pareto"), [30], [[1, 1]])
    # Or one parameter can sit in either mode of its prior.
    refused("more than one maximum", narrow_modes(10.0, 200), [3, 5, 2], COUPLED)
    # These modes are closer than most steps of the search.
    refused("more than one maximum", narrow_modes(1.75, 400), [40], [[10, 10]])
    refused("more than one maximum", narrow_modes(1.3, 3000), [23], [[10, 10]])


def test_equally_high_maxima_are_refused():
    """Any five of the six parameters can be on."""
    arguments, exact = on_off(SIX, [0] * 6, 7503, 0.0)
    assert exact == pytest.approx(-12.93, abs=0.01)
    refused("more than one maximum.* Another method", *arguments)


def test_two_close_maxima_are_told_apart():
    """A scan with steps of 0.2 in ``log(theta)`` sees one of them."""
    mixture = MGFPrior.from_registry(
        "gamma mixture",
        {"weights": [0.5, 0.5], "alpha": [7.0, 46.0], "beta": [5.6, 21.0]},
    )
    lognormal = MGFPrior.from_registry("lognormal", {"mu": 0.8, "sigma": 1.3})
    refused("more than one maximum", [mixture, lognormal], [13], [[1.5, 9.7]])


def test_a_second_maximum_with_a_small_share_is_left_out():
    """The smaller one holds 1.9 per cent of the integral."""
    arguments = [narrow_modes(10.0, 200), registry("gamma")], [4, 3, 1], COUPLED
    exact = MGFLinearModel(*arguments).evidence()
    assert approximate(*arguments).evidence() - exact == pytest.approx(-0.019, abs=2e-3)


def test_the_second_starting_point_finds_another_maximum():
    """It holds a third of the integral, and most draws miss it."""
    data, design, offset = overlapping_sources("pareto", 12, 3, 1)
    refused("more than one maximum", registry("pareto"), data, design, offset=offset)


def test_the_share_of_a_maximum_includes_the_jump_of_the_density():
    """Without the jumps the second maximum would hold less than 0.05."""
    params = {"gamma1": 0.5, "gamma2": 5.0, "g1": 0.05, "g2": 2.0}
    prior = MGFPrior.from_registry("broken power law", params)
    refused("more than one maximum", prior, [21, 21], [[10, 4], [4, 10]])


def test_separate_modes_of_several_parameters_are_refused():
    """The search ends at a combination that holds 1 per cent of the integral.

    The mean of the shared count is 1224 with the first two parameters on or with the
    last three. Draws around one of them never reach the other.
    """
    rare = MGFPrior.from_registry("gamma mixture", RARE)
    design = np.array([[600.0, 600, 400, 400, 400]])
    refused("modes for the parameters 0, 1, 2, 3, 4 of .* alone", rare, [1224], design)
    # A count of its own tells for each of them whether it is on.
    own = np.vstack([design, 50.0 * np.eye(5)])
    model = approximate(rare, [1224, 48, 51, 1, 3, 2], own)
    on = np.array(model.clusters[0].laplace.mode) > 0.5
    assert on.tolist() == [True, True, False, False, False]


def test_modes_with_a_shallow_dip_between_them_are_separate():
    """The logarithm falls by 0.45 between the two upper ones.

    The sampling agrees with a result that is 1.5 too low, so it cannot tell.
    """
    shapes, means = np.array([76.0, 0.63, 310.0]), np.array([0.3, 1.0, 1.0])
    params = {"weights": [0.99878, 0.0012, 2e-5], "alpha": shapes.tolist()}
    params["beta"] = (shapes / means).tolist()
    prior = MGFPrior.from_registry("gamma mixture", params)
    design = [[400, 200, 300, 600, 300, 200, 900, 400]]
    refused("separate modes", prior, [2142], design)


def test_a_flat_prior_has_one_mode():
    """A density flat in ``log(theta)`` has many equal maxima with no dip."""
    log_width = math.log(math.log(100.0))
    prior = MGFPrior(
        name="log uniform",
        logpdf_func=lambda theta: -np.log(theta) - log_width,
        support=(0.1, 10.0),
    )
    arguments = prior, [50, 60], [[10.0, 2.0], [2.0, 10.0]]
    check_error(approximate(*arguments), MGFLinearModel(*arguments).evidence(), 0.01)


def test_observations_alone_give_a_power_law_no_separate_modes():
    """Each count has a background, and the density jumps at the break."""
    prior = registry("broken power law")
    design = np.vstack([20.0 * np.eye(2), [1.0, 1.0]])
    arguments = prior, [60, 50, 5], design, [10.0, 10.0, 0.0]
    check_error(approximate(*arguments), MGFLinearModel(*arguments).evidence(), 0.1)


def test_a_cluster_whose_integral_diverges_is_refused():
    """With every observation at the mean, `b` is 0 and E[Theta] has to exist."""
    prior = MGFPrior.from_registry("pareto", {"alpha": 0.9, "xi": 1.0})
    design = [[1.0, 1.0], [1.0, 0.2]]
    refused("does not exist", prior, [0.0, 0.0], design, likelihood="normal", mean=0.0)


def by_hand(density, **domain):
    return MGFPrior(
        mgf_backend=lambda x, xp: xp.nan * x, pdf_backend=density, **domain
    ).as_MGFPrior()


def test_a_density_the_search_cannot_follow_is_refused():
    def box(x, xp):
        return xp.where((x >= 1) & (x <= 2), 0.5, 0.0) + xp.where(
            (x >= 10) & (x <= 20), 0.05, 0.0
        )

    gap = by_hand(box, support=(1.0, 20.0), breakpoints=(2.0, 10.0))
    refused("next to one of its breakpoints", gap, [3, 4], [[1, 1], [2, 0]])
    undeclared = by_hand(box)
    refused("not finite at a point", undeclared, [3, 30], [[1, 1], [2, 0]])


def test_a_search_without_end_is_refused(monkeypatch):
    monkeypatch.setattr("jumufraktiv.laplace_approximation._MAX_ITERATIONS", 1)
    refused("did not converge in 1", registry("gamma"), [4, 6, 3], COUPLED)


def test_a_strong_coupling_is_refused():
    """One count holds two power laws with two ends on a curve."""
    slope, low, high = 0.5, 0.2, 3.7
    scale = slope / (low**-slope - high**-slope)
    power_law = by_hand(lambda x, xp: scale * x ** (-slope - 1.0), support=(low, high))
    refused("coupling between the parameters", power_law, [19], [[1.9, 1.9]])


def test_one_round_of_sampling_checks_nothing(monkeypatch):
    """The draws of the first round can miss a part of the integral and look good."""
    monkeypatch.setattr("jumufraktiv.laplace_approximation._ROUNDS", 1)
    refused("could not be checked", registry("gamma"), [4, 6, 3], COUPLED)


def test_a_hessian_without_a_gaussian_is_refused(monkeypatch):
    """Rounding decides whether a search ends on a saddle, so it is made to here."""
    found = np.zeros(2), np.full(2, True), np.array([[1.0, 2], [2, 1]])
    monkeypatch.setattr(_Integrand, "mode", lambda self: found)
    refused("not positive definite", registry("gamma"), [4, 6, 3], COUPLED)
