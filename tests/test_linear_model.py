"""Evidence and posteriors when the parameters are `d + R Theta`.

The reference for a general design is a brute-force tensor-product quadrature
of the likelihood over the latent parameters, written here from SciPy's
densities. For a block design with Gamma priors it is conjugacy.
"""

import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import integrate, stats
from scipy.special import gammaln

from jumufraktiv import MGFDerivative, MGFLinearModel, MGFPrior
from jumufraktiv.symbols import param, t, theta

BLOCK = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 0.5]])
COUNTS = [1, 3, 0, 2]


@pytest.fixture
def gamma(gamma_prior):
    """Gamma(2, 3)."""
    return gamma_prior


@pytest.fixture
def inverse_gaussian():
    return MGFPrior.from_registry("inverse gaussian", params={"mu": 1.3, "lam": 4.0})


GAMMA_PDF = stats.gamma(2, scale=1 / 3).pdf
INVERSE_GAUSSIAN_PDF = stats.invgauss(1.3 / 4, scale=4).pdf


def _grid():
    """200-node Gauss-Legendre in log(theta), on (1e-8, 40)."""
    x, w = np.polynomial.legendre.leggauss(200)
    low, high = math.log(1e-8), math.log(40)
    theta = np.exp(0.5 * ((high - low) * x + high + low))
    return theta, 0.5 * (high - low) * w * theta


def _joint(y, design, offset):
    """Poisson likelihood times a Gamma and an inverse Gaussian prior, on a grid."""
    theta, w = _grid()
    first, second = theta[:, None], theta[None, :]
    mass = np.outer(w * GAMMA_PDF(theta), w * INVERSE_GAUSSIAN_PDF(theta))
    for count, row, d in zip(y, design, offset, strict=True):
        mass = mass * stats.poisson.pmf(count, d + row[0] * first + row[1] * second)
    return first, second, mass


# ==========================================================================
# General designs
# ==========================================================================
OVERLAPPING = np.array([[1.0, 0], [0, 2.0], [0.5, 1.0], [1.0, 3.0], [0, 1.0], [0, 0]])
OFFSET = np.array([0.0, 0.4, 0.0, 0.2, 1.5, 0.7])
Y = [2, 1, 3, 2, 0, 1]


def test_an_overlapping_design_with_offsets(gamma, inverse_gaussian):
    first, second, mass = _joint(Y, OVERLAPPING, OFFSET)
    total = mass.sum()

    model = MGFLinearModel([gamma, inverse_gaussian], Y, OVERLAPPING, offset=OFFSET)

    assert model.evidence() == pytest.approx(math.log(total), abs=1e-10)
    assert model.post_raw_moment([1, 2.5], log=False) == pytest.approx(
        (mass * first * second**2.5).sum() / total, rel=1e-10
    )
    # Down to minus the order that unshared observations contribute: two
    # counts on the first parameter, none on the second.
    assert model.post_raw_moment([-2, 0], log=False) == pytest.approx(
        (mass / first**2).sum() / total, rel=1e-8
    )
    assert model.post_mgf([-0.3, 0.2], log=False) == pytest.approx(
        (mass * np.exp(-0.3 * first + 0.2 * second)).sum() / total, rel=1e-10
    )


def test_an_offset_with_a_whole_order(gamma):
    """With T the latent parameter and M the MGF of its prior,

    E[(d + T) e^{-(d + T)}] = e^{-d} (d M(-1) + M'(-1)).
    """
    d = 0.7
    m, m_prime = (3 / 4) ** 2, 2 * 3**2 / 4**3
    model = MGFLinearModel(gamma, [1], [[1.0]], offset=d, log=False)

    assert model.evidence() == pytest.approx(math.exp(-d) * (d * m + m_prime))


def test_a_fractional_order_with_an_offset(inverse_gaussian):
    """`(d + r theta)^a` has no finite expansion, so this is quadrature."""
    model = MGFLinearModel(
        inverse_gaussian,
        [0.7, 1.4, 0.9],
        [[1.0], [2.0], [0.5]],
        offset=[0.5, 0.0, 0.3],
        likelihood="gamma",
        shape=[1.3, 2.2, 2.0],
    )

    def integrand(x):
        return (
            INVERSE_GAUSSIAN_PDF(x)
            * stats.gamma.pdf(0.7, 1.3, scale=1 / (0.5 + x))
            * stats.gamma.pdf(1.4, 2.2, scale=1 / (2 * x))
            * stats.gamma.pdf(0.9, 2.0, scale=1 / (0.3 + 0.5 * x))
        )

    value = sum(
        integrate.quad(integrand, a, b, epsabs=0, epsrel=1e-12)[0]
        for a, b in [(1e-3, 0.5), (0.5, 2), (2, 40)]
    )
    assert model.evidence() == pytest.approx(math.log(value), abs=1e-9)


@pytest.mark.parametrize("alpha", [0.5, 0.1])
def test_a_fractional_order_when_the_prior_piles_up_at_zero(alpha):
    prior = MGFPrior.from_registry("gamma", params={"alpha": alpha, "beta": alpha})
    model = MGFLinearModel(
        prior, [0.7], [[1.0]], offset=0.5, likelihood="gamma", shape=1.3
    )

    # In log(theta), where the integrand is smooth.
    with mp.workdps(25):
        value = mp.quad(
            lambda v: (
                mp.exp(alpha * v - (alpha + 0.7) * mp.exp(v))
                * (0.5 + mp.exp(v)) ** mp.mpf("1.3")
            ),
            [-60 / alpha, -20 / alpha, -5, 0, 2, 5],
        )
        exact = (
            mp.log(value)
            + alpha * mp.log(alpha)
            - mp.loggamma(alpha)
            + mp.mpf("0.3") * mp.log("0.7")
            - mp.loggamma("1.3")
            - mp.mpf("0.35")
        )
    assert model.evidence() == pytest.approx(float(exact), abs=1e-9)


def test_an_offset_at_the_edge_of_the_moments():
    """Every `b` is zero when the data equal the known mean.

    The evidence is then E[prod sqrt((0.5 + T) / (2 pi))] with no exponential,
    and a Pareto(2, 1) prior has it for fewer than four observations.
    """
    prior = MGFPrior.from_registry("pareto", params={"alpha": 2.0, "xi": 1.0})

    def model(n):
        return MGFLinearModel(
            prior, [0.0] * n, np.ones((n, 1)), 0.5, "normal", mean=0.0
        )

    value = integrate.quad(
        lambda x: 2 * x**-3 * math.sqrt((0.5 + x) / (2 * math.pi)),
        1,
        math.inf,
        epsabs=0,
        epsrel=1e-12,
    )[0]
    assert model(1).evidence() == pytest.approx(math.log(value), abs=1e-10)
    with pytest.raises(ValueError, match="moment"):
        model(4)


def test_a_long_expansion_of_one_parameter_becomes_quadrature(gamma, monkeypatch):
    """The two routes to one number, either side of the work limit."""
    arguments = ([300, 200], [[1.0], [2.0]], [40.0, 0.0])
    expanded = MGFLinearModel(gamma, *arguments).evidence()
    monkeypatch.setattr("jumufraktiv.MGFLinearModel_class.MAX_WORK_ALONE", 10)

    assert MGFLinearModel(gamma, *arguments).evidence() == pytest.approx(
        expanded, abs=1e-10
    )


def test_a_parameter_in_no_row_is_not_integrated(gamma):
    """Most of a Pareto(0.04) prior lies beyond the range of a float64."""
    heavy = MGFPrior.from_registry("pareto", params={"alpha": 0.04, "xi": 1.0})
    alone = MGFLinearModel(gamma, [2], [[1.0]])

    both = MGFLinearModel([gamma, heavy], [2], [[1.0, 0.0]])

    assert both.evidence() == alone.evidence()


def test_a_zero_count_couples_nothing(gamma):
    """With `a = 0` a row on both parameters is a product of exponentials."""
    model = MGFLinearModel(gamma, [0, 2], [[1.0, 1.0], [1.0, 0.0]])

    # Theta_0: E[T^2/2 e^{-2T}], Theta_1: E[e^{-T}], both Gamma(2, 3).
    expected = 0.5 * (2 * 3) * 3**2 / 5**4 * (3 / 4) ** 2
    assert model.evidence() == pytest.approx(math.log(expected), abs=1e-12)
    # So each posterior is a single Gamma: here Gamma(2, 4).
    assert model.posterior(1).post_raw_moment(1, log=False) == pytest.approx(0.5)
    assert model.post_ratio_cdf(0, 1, 1.0) == pytest.approx(
        stats.f(8, 4).cdf((5 / 4) / (4 / 2)), abs=1e-12
    )


def test_an_unobserved_parameter_keeps_its_prior(gamma):
    model = MGFLinearModel(gamma, [2], [[1.0, 0.0]])

    assert model.post_raw_moment([0, 1], log=False) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="its posterior is its prior"):
        model.posterior(1)


@pytest.mark.parametrize(
    "name,params,density,high",
    [
        ("uniform", {"a": 0.5, "b": 2.0}, lambda x: 1 / 1.5, 2.0),
        ("heaviside", {"k": 0.5}, lambda x: 1.0, 60.0),
        ("pareto", {"alpha": 1.5, "xi": 0.5}, lambda x: 1.5 * 0.5**1.5 * x**-2.5, 60.0),
    ],
)
@pytest.mark.parametrize("closed_form", [True, False])
def test_an_offset_with_and_without_a_closed_form(
    name, params, density, high, closed_form
):
    prior = MGFPrior.from_registry(name, params=params)
    if not closed_form:
        prior.log_mgf_derivative = None

    model = MGFLinearModel(prior, [2, 1], [[1.0], [2.0]], offset=[0.3, 0.0])

    value = integrate.quad(
        lambda x: (
            density(x) * stats.poisson.pmf(2, 0.3 + x) * stats.poisson.pmf(1, 2 * x)
        ),
        0.5,
        high,
        epsabs=0,
        epsrel=1e-12,
        points=[1.0, 1.9, 5.0] if high > 2 else None,
    )[0]
    # `evidence` refuses the improper prior. The ratios of the class use this number.
    found = model.evidence() if prior.is_proper else model._log_evidence
    assert found == pytest.approx(math.log(value), abs=1e-9)


# ==========================================================================
# The parts of the evidence
# ==========================================================================
def test_the_clusters_add_up_to_the_evidence(gamma, inverse_gaussian, monkeypatch):
    """Each contribution is the marginal likelihood of the rows of its cluster."""
    scale = 2.0
    y = [2, 1, 0, 3, 1.5, 4, 0]
    design = [
        [1.0, 0.0, 0.0, 0.5, 0.0],  # ties parameters 0 and 3
        [0.0, 0.0, 0.0, 2.0, 0.0],
        [1.0, 0.0, 1.5, 0.0, 0.0],  # a zero count, so it ties nothing
        [0.0, 0.0, 2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],  # a fractional order beside an offset
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.5, 0.0],  # a zero count inside one cluster
    ]
    offset = [0.3, 0.0, 0.7, 0.0, 0.4, 1.1, 0.2]
    priors = [gamma, gamma, gamma, inverse_gaussian, gamma]
    model = MGFLinearModel(priors, y, design, offset, log=False, scale=scale)

    def pmf(count, beta):
        rate = scale * beta
        return np.exp(count * np.log(rate) - rate - gammaln(count + 1))

    x, w = _grid()
    first, second = x[:, None], x[None, :]
    coupled = np.outer(w * GAMMA_PDF(x), w * INVERSE_GAUSSIAN_PDF(x)) * (
        pmf(2, 0.3 + first + 0.5 * second)
        * pmf(1, 2 * second)
        * np.exp(-scale * first)
        * pmf(0, 0.2 + 0.5 * first + 0.5 * second)
    )
    fractional = w * GAMMA_PDF(x) * pmf(1.5, 0.4 + x)
    single = w * GAMMA_PDF(x) * pmf(3, 2 * x) * np.exp(-scale * 1.5 * x)
    # The size is that of (0.3 + T_0 + 0.5 T_3)^2 in an array of 3 by 3, built
    # from two factors of three terms.
    expected = [
        ((0, 3), (0, 1, 2, 6), "expansion", 9, 9 * 2 * 3, coupled),
        ((1,), (4,), "quadrature", math.inf, math.inf, fractional),
        ((2,), (2, 3), "derivative", 1, 0, single),
        ((4,), (), "derivative", 1, 0, np.ones(1)),
    ]

    # Reading the parts computes no derivative again.
    monkeypatch.setattr("jumufraktiv.MGFLinearModel_class.mgfDerivative", None)
    monkeypatch.setattr("jumufraktiv.MGFLinearModel_class.expectationDeriv", None)
    for cluster, (*structure, mass) in zip(model.clusters, expected, strict=True):
        assert [
            cluster.columns,
            cluster.rows,
            cluster.method,
            cluster.coefficients,
            cluster.updates,
        ] == structure
        assert cluster.log_contribution == pytest.approx(
            math.log(mass.sum()), abs=1e-10
        )
    assert model.log_constant == pytest.approx(
        math.log(pmf(4, 1.1)) - scale * 0.7, abs=1e-13
    )
    total = model.log_constant + sum(c.log_contribution for c in model.clusters)
    assert total == pytest.approx(math.log(model.evidence()), abs=1e-13)


# ==========================================================================
# Block designs
# ==========================================================================
@pytest.mark.parametrize("method", ["auto", "symbolic", "bell", "expectation"])
def test_a_block_design_is_a_product_over_groups(gamma, method):
    """Gamma(2 + 4, 3 + 3) and Gamma(2 + 2, 3 + 1.5), each conjugate."""

    def group(y, s):
        a, b = sum(y), sum(s)
        return (
            sum(
                yi * math.log(si) - gammaln(yi + 1) for yi, si in zip(y, s, strict=True)
            )
            + gammaln(2 + a)
            - gammaln(2)
            + 2 * math.log(3)
            - (2 + a) * math.log(3 + b)
        )

    model = MGFLinearModel(gamma, COUNTS, BLOCK, method=method)

    expected = group([1, 3], [1.0, 2.0]) + group([0, 2], [1.0, 0.5])
    assert model.evidence() == pytest.approx(expected, abs=1e-11)
    assert model.posterior(0).evidence() + model.posterior(1).evidence() == (
        pytest.approx(expected, abs=1e-9)
    )
    exact = stats.gamma(4, scale=1 / 4.5)
    assert model.posterior(-1).post_cdf(1.0, log=False) == pytest.approx(
        exact.cdf(1.0), rel=1e-9
    )


def test_the_ratio_cdf_is_an_f_distribution(gamma):
    """X/Y for Gamma(6, 6) and Gamma(4, 4.5), rescaled, is F(12, 8)."""
    model = MGFLinearModel(gamma, COUNTS, BLOCK)
    x = np.array([[-1.0, 0.0, 0.2], [1.0, 3.0, 1e6]])

    expected = stats.f(12, 8).cdf(x * (6 / 6) / (4.5 / 4))

    got = model.post_ratio_cdf(0, 1, x)
    assert got.shape == x.shape
    np.testing.assert_allclose(got, expected, atol=1e-12)
    assert model.post_ratio_cdf(1, 0, 1.0) == pytest.approx(
        1 - model.post_ratio_cdf(0, 1, 1.0), abs=1e-12
    )


@pytest.mark.parametrize("count", [0, 40, 22_000, 100_000, 10_000_000])
def test_the_ratio_cdf_at_any_concentration(gamma, count):
    """Gamma(c + 2) over Gamma(c + 2) is beta prime.

    The posterior of `log(Theta)` has a width of about `1 / sqrt(count)`, which
    a fixed grid either resolves or steps over.
    """
    model = MGFLinearModel(gamma, [count, count], np.eye(2))
    x = 1 + 1 / math.sqrt(count + 1)

    assert model.post_ratio_cdf(0, 1, 1.0) == pytest.approx(0.5, abs=1e-10)
    exact = stats.beta(count + 2, count + 2).cdf(x / (1 + x))
    assert model.post_ratio_cdf(0, 1, x) == pytest.approx(exact, abs=1e-9)


@pytest.mark.parametrize("alpha", [0.5, 0.1, 0.06])
def test_the_ratio_cdf_with_a_density_infinite_at_the_origin(alpha):
    prior = MGFPrior.from_registry("gamma", params={"alpha": alpha, "beta": alpha})
    model = MGFLinearModel(prior, [0, 0], np.eye(2))

    got = model.post_ratio_cdf(0, 1, [0.2, 1.0, 30.0])

    exact = stats.betaprime(alpha, alpha).cdf([0.2, 1.0, 30.0])
    np.testing.assert_allclose(got, exact, atol=1e-10)


def test_mass_below_the_smallest_float_is_refused():
    """At shape 0.001 most of the prior lies below 1e-300."""
    prior = MGFPrior.from_registry("gamma", params={"alpha": 1e-3, "beta": 1e-3})
    with pytest.raises(ValueError, match="outside the range"):
        MGFLinearModel(prior, [0, 0], np.eye(2)).post_ratio_cdf(0, 1, 1.0)


@pytest.mark.parametrize("unit", [1e-13, 1.0, 1e13])
def test_the_units_of_theta_do_not_matter(unit):
    """X/Y for Gamma(5, 4) over Gamma(4, 4), whatever theta is measured in."""
    prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 3 / unit})
    model = MGFLinearModel(prior, [3, 2], np.eye(2) / unit)

    assert model.post_ratio_cdf(0, 1, 1.0) == pytest.approx(0.36328125, abs=1e-11)


@pytest.mark.parametrize("method", ["auto", "expectation"])
def test_a_narrow_support(method):
    prior = MGFPrior.from_registry("uniform", params={"a": 3.0, "b": 3.01})
    model = MGFLinearModel(prior, [2, 2], np.eye(2), method=method)
    posterior = stats.gamma(3)
    expected = 2 * math.log((posterior.cdf(3.01) - posterior.cdf(3.0)) / 0.01)
    assert model.evidence() == pytest.approx(expected, abs=1e-10)
    assert model.post_ratio_cdf(0, 1, 1.0) == pytest.approx(0.5, abs=1e-10)


@pytest.mark.parametrize("name", ["uniform", "broken power law"])
def test_the_ratio_cdf_survives_a_jump_in_the_density(name):
    """Uniform posteriors with no data information give an exact answer.

    Swapping numerator and denominator must also give the complement, which
    exercises a jump on each side of the calculation in turn.
    """
    params = {
        "uniform": {"a": 0.5, "b": 2.0},
        "broken power law": {"gamma1": 0.8, "gamma2": 2.5, "g1": 0.3, "g2": 1.4},
    }[name]
    prior = MGFPrior.from_registry(name, params=params)
    model = MGFLinearModel(prior, [3, 1], [[2.0, 0.0], [0.0, 1.0]])

    for x in (0.6, 1.0, 1.7):
        forward = model.post_ratio_cdf(0, 1, x)
        backward = model.post_ratio_cdf(1, 0, 1 / x)
        assert forward + backward == pytest.approx(1.0, abs=1e-11)

    if name == "uniform":

        def inside(theta):
            top, bottom = stats.gamma(4, scale=0.5), stats.gamma(2, scale=1.0)
            mass = [d.cdf(2.0) - d.cdf(0.5) for d in (top, bottom)]
            upper = min(max(1.7 * theta, 0.5), 2.0)
            return bottom.pdf(theta) * (top.cdf(upper) - top.cdf(0.5)) / math.prod(mass)

        value = integrate.quad(inside, 0.5, 2.0, points=[2.0 / 1.7], epsrel=1e-12)[0]
        assert model.post_ratio_cdf(0, 1, 1.7) == pytest.approx(value, abs=1e-11)


def test_the_mgf_of_a_heavy_tailed_prior_stops_at_zero():
    """At `r = b` the MGF is a moment, finite for order 1 and not for order 2.

    With one count y and a Pareto(2, 1) prior, E[e^{T} | y = 1] is
    E[T] / E[T e^{-T}], where E[T] = 2.
    """
    prior = MGFPrior.from_registry("pareto", params={"alpha": 2.0, "xi": 1.0})
    model = MGFLinearModel(prior, [1], [[1.0]])

    value = integrate.quad(lambda x: 2 * x**-2 * math.exp(-x), 1, math.inf)[0]
    assert model.post_mgf([1.0], log=False) == pytest.approx(2 / value, rel=1e-9)
    with pytest.raises(ValueError, match="outside the domain"):
        model.post_mgf([1.01])
    with pytest.raises(ValueError, match="moment"):
        MGFLinearModel(prior, [2], [[1.0]]).post_mgf([1.0])


def test_the_ordinary_scale(gamma):
    """`log=False` is about what `evidence` returns, not how it is computed."""
    counts = [50] * 400
    model = MGFLinearModel(gamma, counts, np.ones((400, 1)), log=False)

    assert model.evidence() == 0.0
    assert model.post_raw_moment([1.0], log=False) == pytest.approx(20_002 / 403)
    assert model.posterior(0).post_raw_moment(1, log=False) == pytest.approx(
        20_002 / 403
    )
    # A density, unlike a probability, can also overflow.
    narrow = MGFLinearModel(
        gamma, [1e-6] * 80, np.full((80, 1), 1e12), likelihood="normal", mean=0.0
    )
    assert narrow.evidence() > 709
    narrow.log = False
    assert narrow.evidence() == math.inf


def test_options_and_the_backend_reach_the_dispatcher(gamma, monkeypatch):
    """`method=` and the derivative options are honoured, not just accepted."""
    seen = []

    def spy(orders, prior, **options):
        seen.append(options)
        return np.zeros_like(orders), np.ones_like(orders)

    monkeypatch.setattr("jumufraktiv.MGFLinearModel_class.mgfDerivative", spy)
    MGFLinearModel(gamma, COUNTS, BLOCK, method="bell", int_tol=1e-3)
    assert seen[0]["method"] == "bell" and seen[0]["int_tol"] == 1e-3

    def negative(orders, prior, **options):
        return np.zeros_like(orders), -np.ones_like(orders)

    monkeypatch.setattr("jumufraktiv.MGFLinearModel_class.mgfDerivative", negative)
    with pytest.raises(ValueError, match="came out negative"):
        MGFLinearModel(gamma, COUNTS, BLOCK, method="bell")


def test_an_order_within_the_tolerance_of_a_whole_number(gamma):
    """`int_tol` decides which offset rows are expanded and which integrated."""
    arguments = ([1.0, 2.0], [[1.0, 1.0], [1.0, 0.0]])
    options = {"likelihood": "gamma", "shape": [2.0 + 1e-9, 1.0]}
    with pytest.raises(NotImplementedError, match="fractional"):
        MGFLinearModel(gamma, *arguments, **options)

    near = MGFLinearModel(gamma, *arguments, int_tol=1e-6, **options)
    exact = MGFLinearModel(gamma, *arguments, likelihood="gamma", shape=[2.0, 1.0])
    assert near.evidence() == pytest.approx(exact.evidence(), abs=1e-7)
    assert near._options == {"int_tol": 1e-6}


def test_known_parameters_are_split_between_the_groups(gamma):
    shape = np.array([1.5, 2.0, 0.7, 1.1])
    y = np.array([0.3, 0.8, 1.2, 0.4])
    model = MGFLinearModel(gamma, y, BLOCK, likelihood="gamma", shape=shape)

    second = model.posterior(1)

    assert second.a == pytest.approx(1.8)
    assert second.b == pytest.approx(1.2 + 0.2)


@settings(max_examples=25, deadline=None)
@given(
    counts=st.lists(st.integers(0, 60), min_size=3, max_size=3),
    slopes=st.lists(st.floats(1e-3, 1e3), min_size=4, max_size=4),
    offset=st.floats(0.0, 20.0),
    log_unit=st.floats(-20.0, 20.0),
)
def test_the_unit_of_theta_never_matters(counts, slopes, offset, log_unit):
    """Measuring Theta in another unit rescales the design and the prior rate.

    Nothing about the data changes, so neither may the evidence, for any
    overlapping design and offset.
    """
    unit = math.exp(log_unit)
    design = np.array([[slopes[0], 0.0], [slopes[1], slopes[2]], [0.0, slopes[3]]])

    def evidence(scale):
        prior = MGFPrior.from_registry(
            "gamma", params={"alpha": 1.7, "beta": 0.9 * scale}
        )
        return MGFLinearModel(prior, counts, design * scale, offset).evidence()

    assert evidence(unit) == pytest.approx(evidence(1.0), rel=1e-11, abs=1e-10)


@settings(max_examples=25, deadline=None)
@given(
    counts=st.lists(st.integers(0, 500), min_size=2, max_size=2),
    ratios=st.lists(st.floats(1e-3, 1e3), min_size=2, max_size=2),
)
def test_the_ratio_cdf_is_a_cdf(counts, ratios):
    """Monotone, inside [0, 1], and complementary under swapping the columns."""
    prior = MGFPrior.from_registry("inverse gaussian", {"mu": 1.3, "lam": 4.0})
    model = MGFLinearModel(prior, counts, np.eye(2))
    low, high = sorted(ratios)

    at_low, at_high = model.post_ratio_cdf(0, 1, [low, high])
    assert 0.0 <= at_low <= at_high + 1e-12 <= 1.0 + 2e-12
    assert at_low + model.post_ratio_cdf(1, 0, 1 / low) == pytest.approx(1, abs=1e-11)


# ==========================================================================
# What is refused, and how it is worded
# ==========================================================================
@pytest.mark.parametrize(
    "change,error,message",
    [
        ({"design": -BLOCK}, ValueError, "design contains a negative"),
        ({"offset": [0, 0, 0, -1.0]}, ValueError, "offset contains a negative"),
        ({"design": BLOCK[:3]}, ValueError, "one row per observation"),
        ({"design": np.empty((4, 0))}, ValueError, "design has no columns"),
        ({"offset": [1.0, 2.0]}, ValueError, "one entry per observation"),
        ({"design": BLOCK * [[1], [1], [1], [0]]}, ValueError, r"\(s\) 3 is"),
        ({"likelihood": "possion"}, ValueError, "Unknown likelihood"),
        ({"scal": 2.0}, TypeError, "MGFLinearModel.*did you mean 'scale'"),
        ({"method": "belll"}, ValueError, "Invalid method 'belll'"),
    ],
)
def test_bad_input_is_refused(gamma, change, error, message):
    arguments = {"data": COUNTS, "design": BLOCK} | change
    with pytest.raises(error, match=message):
        MGFLinearModel(gamma, **arguments)


def test_the_priors_are_checked(gamma):
    with pytest.raises(ValueError, match="2 columns but 3 priors"):
        MGFLinearModel([gamma] * 3, COUNTS, BLOCK)
    with pytest.raises(TypeError, match="MGFPrior"):
        MGFLinearModel(["gamma", "gamma"], COUNTS, BLOCK)


def test_a_prior_that_was_never_compiled_is_named():
    raw = MGFPrior(mgf_sym=1 / (1 - t), pdf_sym=sp.exp(-theta), name="raw")
    with pytest.raises(ValueError, match="'raw' has not been compiled"):
        MGFLinearModel(raw, COUNTS, BLOCK)
    MGFLinearModel(raw.as_MGFPrior(), COUNTS, BLOCK)


def test_an_option_that_changes_nothing_warns(gamma):
    with pytest.warns(UserWarning, match="does not read dps"):
        MGFLinearModel(gamma, COUNTS, BLOCK, dps=50)


def test_a_symbolic_prior_is_refused():
    beta = param("beta")
    free = MGFPrior(
        mgf_sym=beta / (beta - t), pdf_sym=beta * sp.exp(-beta * theta), params={}
    ).as_MGFPrior()
    with pytest.raises(NotImplementedError, match="free hyperparameter"):
        MGFLinearModel(free, COUNTS, BLOCK)


@pytest.mark.parametrize(
    "design,offset",
    [
        ([[1.0, 1.0], [1.0, 0.0]], 0.0),
        # Row 1 alone would be one-dimensional, but row 0 ties its parameter
        # to the other one.
        ([[1.0, 1.0], [1.0, 0.0]], [0.0, 0.5]),
    ],
)
def test_a_fractional_order_on_coupled_parameters_is_refused(gamma, design, offset):
    shape = [1.5, 1.0] if np.ndim(offset) == 0 else [1.0, 1.5]
    with pytest.raises(NotImplementedError, match="mixed fractional"):
        MGFLinearModel(
            gamma, [1.0, 2.0], design, offset=offset, likelihood="gamma", shape=shape
        )


def test_an_expansion_too_large_to_hold_is_refused(gamma):
    with pytest.raises(ValueError, match="too large"):
        MGFLinearModel(gamma, [3000], [[1.0, 1.0]])
    # Under a second's work, but 2^25 coefficients at once.
    with pytest.raises(ValueError, match="too large"):
        MGFLinearModel(gamma, [1], np.ones((1, 25)))


def test_a_refused_expansion_states_its_size_and_the_limits(gamma):
    """An array for `(T_1 + ... + T_n)^y` has `(y + 1)^n` entries."""
    limits = r"the limits are 1\.000e\+7 and 1\.000e\+9\."
    # 3001^2, and that times 3000 (2 + 1).
    size = (
        r"2 latent parameters 0, 1 .* 9\.006e\+6 coefficients "
        r"and up to 8\.105e\+10 updates"
    )
    with pytest.raises(ValueError, match=f"{size}, and {limits}"):
        MGFLinearModel(gamma, [3000], [[1.0, 1.0]])
    # 11^400, which no float64 holds.
    with pytest.raises(ValueError, match=r"400 latent .* 3\.606e\+416 coefficients"):
        MGFLinearModel(gamma, [10], np.ones((1, 400)))


def test_a_mixture_posterior_is_refused_by_name(gamma):
    model = MGFLinearModel(gamma, [1, 2], [[1.0, 1.0], [1.0, 0.0]], offset=[0, 0.1])
    with pytest.raises(NotImplementedError, match=r"observation\(s\) 0, 1"):
        model.posterior(0)


def test_a_posterior_with_a_density_infinite_at_the_origin():
    prior = MGFPrior.from_registry("gamma", params={"alpha": 0.1, "beta": 0.1})
    model = MGFLinearModel(prior, [0, 0], np.eye(2))

    assert model.posterior(0).post_raw_moment(1, log=False) == pytest.approx(0.1 / 1.1)
    assert model.post_raw_moment([1, 0], log=False) == pytest.approx(0.1 / 1.1)


def test_queries_outside_the_domain_are_refused(gamma):
    model = MGFLinearModel(gamma, COUNTS, BLOCK)

    with pytest.raises(ValueError, match="outside the domain"):
        model.post_mgf([6.0, 0.0])
    with pytest.raises(ValueError, match="negative moment"):
        model.post_raw_moment([-4.5, 0])
    with pytest.raises(ValueError, match="one finite value per latent"):
        model.post_raw_moment([1.0])
    with pytest.raises(ValueError, match="itself"):
        model.post_ratio_cdf(1, -1, 1.0)
    assert math.isnan(model.post_ratio_cdf(0, 1, math.nan))
    assert model.post_ratio_cdf(0, 1, math.inf) == pytest.approx(1.0)
    with pytest.raises(IndexError):
        model.posterior(2)


# ==========================================================================
# Priors with a gap, a second mode or mass beyond a float64


def test_the_ratio_cdf_across_a_gap_in_the_support(gamma):
    """Half the prior is uniform on (1, 2) and half on (10, 20)."""

    def pdf(x, xp):
        low, high = (x >= 1) & (x <= 2), (x >= 10) & (x <= 20)
        return xp.where(low, 0.5, 0.0) + xp.where(high, 0.05, 0.0)

    prior = MGFPrior(
        mgf_backend=lambda x, xp: xp.nan * x,  # Not used by the default method.
        pdf_backend=pdf,
        support=(1.0, 20.0),
        breakpoints=(2.0, 10.0),
    ).as_MGFPrior()
    model = MGFLinearModel(prior, [2, 2], 0.3 * np.eye(2))

    def posterior(x):
        return pdf(x, np) * x**2 * np.exp(-0.3 * x)

    pieces = [(1.0, 2.0), (10.0, 20.0)]
    total = sum(integrate.quad(posterior, *piece)[0] for piece in pieces)

    def below(x):
        parts = [(low, min(max(x, low), high)) for low, high in pieces]
        return sum(integrate.quad(posterior, *part)[0] for part in parts) / total

    for ratio in (0.4, 1.0, 3.0):
        # The CDF of the numerator has kinks where it enters or leaves a piece.
        kinks = [end / ratio for piece in pieces for end in piece]
        exact = sum(
            integrate.quad(
                lambda y, ratio=ratio: posterior(y) * below(ratio * y),
                *piece,
                points=[x for x in kinks if piece[0] < x < piece[1]] or None,
            )[0]
            for piece in pieces
        )
        got = model.post_ratio_cdf(0, 1, ratio)
        assert got == pytest.approx(exact / total, abs=1e-9)

    # Where the other posterior is smooth, only the first has kinks.
    mixed = MGFLinearModel([prior, gamma], [2, 2], 0.3 * np.eye(2))
    for ratio in np.linspace(0.2, 6.0, 30):
        swapped = mixed.post_ratio_cdf(1, 0, 1.0 / ratio)
        got = mixed.post_ratio_cdf(0, 1, ratio)
        assert got + swapped == pytest.approx(1.0, abs=1e-11)


def test_the_ratio_cdf_with_mass_beyond_the_largest_float(gamma):
    """A Pareto tail of index 0.02 has 7e-7 of its mass above 1e308."""
    pareto = MGFPrior.from_registry("pareto", params={"alpha": 0.02, "xi": 1.0})
    model = MGFLinearModel([gamma, pareto, pareto, gamma], [1], [[0, 0, 0, 1.0]])

    # P(G <= x Y) is 1 up to G > x, since Y >= 1.
    exact = stats.gamma(2, scale=1 / 3).cdf
    above = integrate.quad(
        lambda y: 0.02 * y**-1.02 * (1.0 - exact(0.5 * y)), 1.0, 200.0
    )[0]
    assert model.post_ratio_cdf(0, 1, 0.5) == pytest.approx(1.0 - above, abs=1e-9)
    with pytest.raises(ValueError, match="outside the range of a float64"):
        model.post_ratio_cdf(1, 2, 1.0)


def test_a_mode_of_the_likelihood_far_above_the_lower_end_of_the_prior():
    """A Pareto prior and an offset give one mode at each."""
    alpha, xi, count, offset = 12.0, 1e-26, 14311, 10000.0
    prior = MGFPrior.from_registry("pareto", params={"alpha": alpha, "xi": xi})
    model = MGFLinearModel(prior, [count], [[1.0]], offset=offset)

    with mp.workdps(40):
        mode = mp.mpf(count) - offset
        centre, width, end = mp.log(mode), mp.sqrt(count) / mode, mp.log(mp.mpf(xi))

        def log_term(s):
            mean = offset + mp.exp(s)
            return -alpha * s + count * mp.log(mean) - mean

        top = log_term(centre)
        far = [end + (centre - 12 * width - end) * k / 60 for k in range(61)]
        near = [centre + k * width for k in range(-12, 21)]
        total = sum(
            mp.quad(lambda s: mp.exp(log_term(s) - top), x) for x in (far, near)
        )
        exact = (
            top + mp.log(total) + mp.log(alpha) + alpha * end - mp.loggamma(count + 1)
        )
    assert model.evidence() == pytest.approx(float(exact), rel=1e-9)

    # The same data in two parts: a count of 0 without the offset comes first.
    first = MGFDerivative(prior, [0], likelihood="poisson")
    staged = MGFLinearModel(first.to_prior_object(), [count], [[1.0]], offset=offset)
    joint = MGFLinearModel(prior, [0, count], [[1.0], [1.0]], offset=[0.0, offset])
    total = first.evidence() + staged.evidence()
    assert total == pytest.approx(joint.evidence(), rel=1e-9)


def test_an_unobserved_parameter_with_a_divergent_prior_is_refused(gamma):
    flat = MGFPrior(
        mgf_backend=lambda x, xp: -1.0 / x, pdf_backend=lambda x, xp: 1.0 + 0.0 * x
    ).as_MGFPrior()
    step = MGFPrior.from_registry("heaviside", params={"k": 0.5})
    for prior in (flat, step):
        with pytest.raises(ValueError, match="order 0"):
            MGFLinearModel([gamma, prior], [2], [[1.0, 0.0]]).evidence()
