"""The quadrature behind ``method="expectation"``, against closed forms.

The route integrates ``theta^a e^{t theta} p(theta)``. These cases are the ones
where finding the mass, or knowing that all of it was found, is the difficult
part: a support narrower than a scan step, mass where ``theta`` is not a float64,
a jump inside the support, points of a batch with nothing in common.

Every reference value comes from mpmath or a closed form, from a density
written here.
"""

import itertools
import math

import mpmath as mp
import numpy as np
import pytest
from canonical import registry_prior
from prior_references import PRIOR_REFERENCES
from scipy import special
from scipy.stats import norm

from jumufraktiv import MGFDerivative, mgfDerivative, registry
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.numeric_expectation import expectationDeriv

BROKEN = "broken power law"


# ==========================================================================
# Reference values
# ==========================================================================
def _power_exponential(power, rate, lower, upper):
    """``int_lower^upper theta^power e^{-rate theta} dtheta`` to 40 digits."""
    power, rate, lower, upper = (mp.mpf(x) for x in (power, rate, lower, upper))
    if upper <= lower:
        return mp.mpf(0)
    if mp.isinf(upper):
        if rate == 0:
            return -(lower ** (power + 1)) / (power + 1)
        return mp.gammainc(power + 1, rate * lower) / rate ** (power + 1)
    # In log(theta), split around the largest value of the integrand.
    peak = min(max((power + 1) / rate if rate > 0 else upper, lower), upper)
    width = 1 / mp.sqrt(abs(power + 1) + abs(rate * peak) + 1)
    if peak in (lower, upper):
        width = min(width, 1 / (abs(power + 1 - rate * peak) + 1))
    bottom = mp.log(lower) if lower > 0 else mp.log(peak) - 200 / (power + 1)
    points = {bottom, mp.log(peak), mp.log(upper)}
    for step in (1, 3, 8, 20, 60, 200):
        for side in (-1, 1):
            point = mp.log(peak) + side * step * width
            if bottom < point < mp.log(upper):
                points.add(point)
    top = (power + 1) * mp.log(peak) - rate * peak

    def integrand(x):
        return mp.exp((power + 1) * x - rate * mp.exp(x) - top)

    return mp.exp(top) * mp.quad(integrand, sorted(points))


def _exact(name, params, order, t, u=mp.inf):
    """Log of ``E[Theta^order e^{t Theta}; Theta <= u]`` for a registry prior."""
    with mp.workdps(40):
        p = {key: mp.mpf(value) for key, value in params.items()}
        order, rate, u = mp.mpf(order), -mp.mpf(t), mp.mpf(u)
        if name == "gamma":
            constant = p["beta"] ** p["alpha"] / mp.gamma(p["alpha"])
            pieces = [(constant, p["alpha"] - 1, p["beta"], 0, mp.inf)]
        elif name == "uniform":
            pieces = [(1 / (p["b"] - p["a"]), 0, 0, p["a"], p["b"])]
        elif name == "heaviside":
            pieces = [(1, 0, 0, p["k"], mp.inf)]
        elif name == "pareto":
            constant = p["alpha"] * p["xi"] ** p["alpha"]
            pieces = [(constant, -p["alpha"] - 1, 0, p["xi"], mp.inf)]
        else:
            first = p["gamma1"] * p["g1"] ** p["gamma1"]
            kept = (p["g1"] / p["g2"]) ** p["gamma1"]
            second = kept * p["gamma2"] * p["g2"] ** p["gamma2"]
            pieces = [
                (first, -p["gamma1"] - 1, 0, p["g1"], p["g2"]),
                (second, -p["gamma2"] - 1, 0, p["g2"], mp.inf),
            ]
        total = mp.mpf(0)
        for constant, power, extra, lower, upper in pieces:
            total += constant * _power_exponential(
                order + power, rate + extra, lower, min(upper, u)
            )
        return float(mp.log(total))


def _undeclared(name, **params):
    """The same prior with its support and breakpoints withheld."""
    prior = registry_prior(name, **params)
    prior.support, prior.breakpoints = None, ()
    return prior


def _custom(log_density, **declared):
    return MGFPrior(name="custom", logpdf_func=log_density, **declared)


# ==========================================================================
# Finding the mass
# ==========================================================================
@pytest.mark.parametrize("ends", [(1.2, 1.5), (1.3, 1.4), (5.0, 5.001)])
@pytest.mark.parametrize("order", [0, 0.5, 3, 100])
def test_a_narrow_support_is_integrated(ends, order):
    """Its width in ``log(theta)`` is below the spacing of any affordable scan."""
    params = {"a": ends[0], "b": ends[1]}
    log_abs, sign = expectationDeriv(order, registry_prior("uniform", **params), t=-2.0)

    assert sign == 1
    assert log_abs == pytest.approx(
        _exact("uniform", params, order, -2.0), rel=1e-13, abs=1e-12
    )


def test_a_posterior_on_a_narrow_support_is_usable():
    """Evidence, moment and CDF, from Uniform(1.1, 1.5) and Poisson counts."""
    params = {"a": 1.1, "b": 1.5}
    posterior = MGFDerivative(
        registry_prior("uniform", **params),
        data=[1, 2, 1],
        likelihood="poisson",
        method="expectation",
    )
    log_evidence = _exact("uniform", params, 4, -3.0)

    assert posterior.evidence() == pytest.approx(log_evidence - math.log(2), abs=1e-12)
    assert posterior.post_raw_moment(1) == pytest.approx(
        _exact("uniform", params, 5, -3.0) - log_evidence, abs=1e-12
    )
    assert posterior.post_cdf(1.3) == pytest.approx(
        _exact("uniform", params, 4, -3.0, u=1.3) - log_evidence, abs=1e-12
    )


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("pareto", {"alpha": 2.0, "xi": 1e12}),
        ("pareto", {"alpha": 2.0, "xi": 1e-13}),
        ("pareto", {"alpha": 2.0, "xi": 1e-20}),
        ("uniform", {"a": 0.0, "b": 1e-13}),
        ("uniform", {"a": 1e13, "b": 2e13}),
        (BROKEN, {"gamma1": 0.7, "gamma2": 2.2, "g1": 1e-13, "g2": 1e-12}),
        (BROKEN, {"gamma1": 0.7, "gamma2": 2.2, "g1": 1e13, "g2": 1e14}),
    ],
)
def test_the_unit_of_theta_does_not_matter(name, params):
    """Rates in physical units can be far from 1 in either direction."""
    t = -1.0 / params.get("xi", params.get("g1", params.get("b")))
    log_abs, _ = expectationDeriv(1, registry_prior(name, **params), t=t)

    assert log_abs == pytest.approx(_exact(name, params, 1, t), abs=1e-11)


@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.1, 0.5])
@pytest.mark.parametrize("beta", [1e-3, 1.0, 1e3])
def test_a_vague_gamma_prior_keeps_its_mass_near_zero(alpha, beta):
    """``M(t) = (beta / (beta - t))^alpha``.

    At ``alpha = 0.001`` half of the mass lies below ``theta = 1e-290``.
    """
    prior = registry_prior("gamma", alpha=alpha, beta=beta)
    log_abs, _ = expectationDeriv(0, prior, t=-1.7)

    assert log_abs == pytest.approx(-alpha * math.log1p(1.7 / beta), abs=1e-11)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("order", [0, 2.5, 40])
def test_an_undeclared_support_is_found_by_scanning(order, scale):
    """The scan is finer than the support is wide, wherever the support is."""
    params = {"a": 1.2 * scale, "b": 1.5 * scale}
    prior = _undeclared("uniform", **params)
    t = -2.0 / scale

    assert expectationDeriv(order, prior, t=t)[0] == pytest.approx(
        _exact("uniform", params, order, t), abs=1e-11
    )


@pytest.mark.parametrize(
    "log_density",
    [
        lambda theta: np.full(np.shape(theta), -np.inf),
        lambda theta: np.where((theta > 5.0) & (theta < 5.001), math.log(1e3), -np.inf),
    ],
    ids=["zero-everywhere", "narrower-than-the-scan"],
)
def test_finding_no_mass_raises(log_density):
    """``-inf`` would read as an evidence of zero."""
    with pytest.raises(ValueError, match=r"No mass was found for prior 'custom'.*supp"):
        expectationDeriv(1.5, _custom(log_density), t=-1.0)


# ==========================================================================
# Mass where theta is not a float64
# ==========================================================================
@pytest.mark.parametrize("t", [-1e-6, -1e-12, -1e-15, -1e-20, -1e-30])
def test_a_heavy_tail_is_complete_close_to_the_origin(t):
    """``int_1^inf e^{t theta} / theta dtheta = E_1(-t)`` for Pareto(1, 1)."""
    log_abs, _ = expectationDeriv(1, registry_prior("pareto", alpha=1.0, xi=1.0), t=t)

    assert log_abs == pytest.approx(float(mp.log(mp.e1(-t))), abs=1e-11)


@pytest.mark.parametrize("t", [0.0, -1e-30, -1e-15, -1e-12])
@pytest.mark.parametrize(
    ("alpha", "order"), [(2.0, 1.9), (0.05, 0), (3.5, 3.49), (2.0, 1.999)]
)
def test_the_origin_is_approached_continuously(alpha, order, t):
    """Round-off in ``b(y)`` puts ``t`` here where the exact value is 0."""
    params = {"alpha": alpha, "xi": 1.0}
    log_abs, _ = expectationDeriv(order, registry_prior("pareto", **params), t=t)

    assert log_abs == pytest.approx(_exact("pareto", params, order, t), abs=2e-11)


@pytest.mark.parametrize("alpha", [0.0937, 0.5024, 0.6879, 1.7])
@pytest.mark.parametrize("gap", [1e-2, 1e-3, 2e-4])
def test_an_order_next_to_the_moment_bound(alpha, gap):
    """The integrand is flat over 600 e-folds and the density underflows."""
    order = alpha * (1.0 - gap)
    prior = registry_prior("pareto", alpha=alpha, xi=0.222)
    log_abs, _ = expectationDeriv(order, prior, t=0.0)

    exact = math.log(alpha / (alpha - order)) + order * math.log(0.222)
    assert log_abs == pytest.approx(exact, abs=1e-9)


@pytest.mark.parametrize("order", [0.0, 0.5, 0.9, 0.99])
def test_the_tail_needs_no_declared_moment_bound(order):
    """Half-Cauchy moments are ``sec(pi a / 2)``.

    The prior declares nothing, and its log density overflows to ``-inf`` at
    ``theta = 1e154`` where it squares ``theta``.
    """

    def log_density(theta):
        return math.log(2.0 / math.pi) - np.log1p(theta**2)

    log_abs, _ = expectationDeriv(order, _custom(log_density), t=0.0)

    assert log_abs == pytest.approx(
        -math.log(math.cos(math.pi * order / 2.0)), abs=1e-11
    )


def test_an_undeclared_divergence_raises():
    """``E[Theta]`` of a half-Cauchy does not exist, and nothing declares it."""
    prior = _custom(lambda theta: -np.log1p(theta**2))

    with pytest.raises(ValueError, match="does not decay as theta goes to infinity"):
        expectationDeriv(1.0, prior, t=0.0)


# ==========================================================================
# Jumps and separate modes
# ==========================================================================
@pytest.mark.parametrize("rate", [0.5, 1, 2, 3, 5, 8])
def test_the_jump_of_the_broken_power_law_is_resolved(rate):
    params = {"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5}
    orders = np.arange(13.0)
    log_abs, _ = expectationDeriv(
        orders, registry_prior(BROKEN, **params), t=-float(rate)
    )

    exact = [_exact(BROKEN, params, order, -rate) for order in orders]
    assert log_abs == pytest.approx(np.array(exact), abs=1e-12)


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize(
    ("values", "order", "t"),
    [
        ((0.5, 1.4999, 1.0, 6.5586), 1.5, -0.01517),
        ((1.3, 2.7, 0.5, 2.0), 2.0, -0.02),
        ((0.7, 2.2, 0.4, 1.5), 5.1, -2.5328),
        ((0.5, 2.0, 1.0, 10.0), 3.0, -1e-3),
        ((0.73, 2.1, 0.1431, 0.1446), 2.36, -6.9e-4),
        ((1.55, 3.32, 38.397, 54.99), 14.26, -0.12511),
    ],
)
def test_a_jump_is_not_stepped_over(values, order, t, declared):
    """Without the declaration the subdivision has to notice the jump itself."""
    params = dict(zip(("gamma1", "gamma2", "g1", "g2"), values, strict=True))
    prior = (registry_prior if declared else _undeclared)(BROKEN, **params)

    assert expectationDeriv(order, prior, t=t)[0] == pytest.approx(
        _exact(BROKEN, params, order, t), abs=1e-12 if declared else 1e-9
    )


def test_an_undeclared_jump_is_resolved_wherever_it_falls():
    """A density ``e^{-theta}`` that is multiplied by ``ratio`` beyond ``jump``.

    A panel and its halves agree by chance for some places of the jump, so the
    estimate has to allow for it. Many places are tried for that reason.
    """
    rng = np.random.default_rng(20)
    for _ in range(150):
        jump, order = rng.uniform(0.05, 6.0), rng.uniform(0.0, 6.0)
        ratio, rate = 10.0 ** rng.uniform(-1.0, 1.0, size=2)

        def log_density(theta, jump=jump, ratio=ratio):
            return np.where(theta < jump, 0.0, math.log(ratio)) - theta

        below = special.gammainc(order + 1.0, (1.0 + rate) * jump)
        exact = (
            math.lgamma(order + 1.0)
            - (order + 1.0) * math.log1p(rate)
            + math.log(below + ratio * (1.0 - below))
        )
        log_abs, _ = expectationDeriv(order, _custom(log_density), t=-rate)
        assert log_abs == pytest.approx(exact, abs=3e-11), (jump, order, ratio, rate)


@pytest.mark.parametrize("breakpoints", [(10.3,), (10.0, 10.6)])
@pytest.mark.parametrize(("order", "t"), [(0, -1e-3), (1, -0.5), (2, -1.0), (2, 0.0)])
def test_a_declared_mode_is_found_however_narrow(order, t, breakpoints):
    """An equal mixture of N(1, 0.1) and N(10.3, 0.001)."""

    def log_normal(theta, mean, width):
        scaled = (theta - mean) / width
        return -0.5 * scaled**2 - math.log(width) - 0.5 * math.log(2.0 * math.pi)

    def log_density(theta):
        return math.log(0.5) + np.logaddexp(
            log_normal(theta, 1.0, 0.1), log_normal(theta, 10.3, 0.001)
        )

    def exact_component(mean, width):
        tilted = mean + t * width**2
        moment = {0: 1.0, 1: tilted, 2: tilted**2 + width**2}[order]
        return moment * math.exp(t * mean + 0.5 * (t * width) ** 2)

    prior = _custom(log_density, support=(0.0, math.inf), breakpoints=breakpoints)
    exact = 0.5 * exact_component(1.0, 0.1) + 0.5 * exact_component(10.3, 0.001)

    assert expectationDeriv(order, prior, t=t)[0] == pytest.approx(
        math.log(exact), abs=1e-11
    )


# ==========================================================================
# Each point of a batch on its own terms
# ==========================================================================
@pytest.mark.parametrize(
    ("name", "params", "orders", "t"),
    [
        ("uniform", {"a": 0.5, "b": 200.0}, [0, 0], [-1e-3, -5e5]),
        ("uniform", {"a": 0.5, "b": 2.0}, [0, 0], [-1e-3, -1e4]),
        ("heaviside", {"k": 1.0}, [300] * 4, [-1e-6, -1e-2, -1e3, -1e8]),
        ("uniform", {"a": 0.5, "b": 200.0}, [1563, 0, 0], [-455.0, -1e-5, -5.1e5]),
    ],
)
def test_unlike_points_do_not_hide_each_other(name, params, orders, t):
    """Rates that differ by 1e9 give integrands that share no scale."""
    prior = registry_prior(name, **params)
    batch, _ = expectationDeriv(np.array(orders), prior, t=np.array(t))
    singly = [
        expectationDeriv(a, prior, t=x)[0] for a, x in zip(orders, t, strict=True)
    ]
    exact = [_exact(name, params, a, x) for a, x in zip(orders, t, strict=True)]

    assert batch == pytest.approx(np.array(exact), rel=1e-13, abs=1e-11)
    assert batch == pytest.approx(np.array(singly), rel=1e-14, abs=1e-12)


def test_a_request_larger_than_one_block_keeps_its_order():
    """Large requests are split to bound their memory."""
    rates = np.geomspace(1e-2, 1e2, 700)
    log_abs, _ = expectationDeriv(
        2.5, registry_prior("gamma", alpha=2.0, beta=3.0), t=-rates
    )

    exact = math.lgamma(4.5) + 2.0 * math.log(3.0) - 4.5 * np.log(3.0 + rates)
    assert log_abs == pytest.approx(exact, abs=1e-12)


# ==========================================================================
# Incomplete integrals
# ==========================================================================
@pytest.mark.parametrize("u", [2.0, 0.05, 0.01, 1e-3, 1e-5, 1e-40])
def test_a_truncation_far_below_the_peak_keeps_its_value(u):
    """At order 100 the CDF falls to ``e^-9400`` and its log stays finite."""
    params = {"alpha": 2.0, "beta": 3.0}
    log_abs, _ = expectationDeriv(
        100, registry_prior("gamma", **params), t=-1.0, u=u, complete=False
    )

    assert log_abs == pytest.approx(_exact("gamma", params, 100, -1.0, u=u), rel=1e-12)


def test_a_truncation_can_cut_either_piece_of_a_broken_support():
    params = {"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5}
    points = np.array([0.4001, 1.0, 1.5, 1.50001, 4.0, 60.0])
    log_abs, _ = expectationDeriv(
        3.5, registry_prior(BROKEN, **params), t=-1.2, u=points, complete=False
    )

    exact = [_exact(BROKEN, params, 3.5, -1.2, u=u) for u in points]
    assert log_abs == pytest.approx(np.array(exact), abs=1e-11)


@pytest.mark.parametrize(
    ("name", "params", "lower"),
    [
        ("gamma", {"alpha": 2.0, "beta": 3.0}, 0.0),
        ("uniform", {"a": 0.5, "b": 2.0}, 0.5),
        ("pareto", {"alpha": 2.5, "xi": 1.3}, 1.3),
        ("heaviside", {"k": 0.7}, 0.7),
        (BROKEN, {"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5}, 0.4),
    ],
)
def test_the_ends_of_the_truncation(name, params, lower):
    """Nothing lies at or below the support, and ``inf`` truncates nothing."""
    prior = registry_prior(name, **params)
    points = [-np.inf, -1.0, lower, np.inf]
    log_abs, _ = expectationDeriv(1.5, prior, t=-1.0, u=points, complete=False)
    plain = expectationDeriv(1.5, prior, t=-1.0, u=points, complete=False, log=False)
    complete, _ = expectationDeriv(1.5, prior, t=-1.0)

    assert np.array_equal(log_abs, [-np.inf, -np.inf, -np.inf, complete])
    assert np.array_equal(plain[:3], [0.0, 0.0, 0.0])


# ==========================================================================
# Requests without an answer
# ==========================================================================
@pytest.mark.parametrize(
    ("request_", "message"),
    [
        ({"t": np.nan}, "t must be finite"),
        ({"t": [-1.0, np.nan]}, "t must be finite"),
        ({"t": -np.inf}, "t must be finite"),
        ({"order": np.nan}, "order must be finite"),
        ({"order": [1.5, np.inf]}, "order must be finite"),
        ({"order": [1.5, -1.0]}, "must be non-negative"),
        ({"u": np.nan, "complete": False}, "u must not be nan"),
        ({"u": [0.5, np.nan], "complete": False}, "u must not be nan"),
        ({"u": 0.5}, "u must be None when complete=True"),
        ({"complete": False}, "u must be provided"),
    ],
)
def test_an_unusable_argument_is_refused(gamma_prior, request_, message):
    arguments = {"order": 1.5, "prior": gamma_prior, "t": -1.0} | request_

    with pytest.raises(ValueError, match=message):
        expectationDeriv(**arguments)
    with pytest.raises(ValueError, match=r"finite|non-negative|u must|NaN"):
        mgfDerivative(method="auto", **arguments)


@pytest.mark.parametrize(
    ("name", "params", "t"),
    [
        ("gamma", {"alpha": 2.0, "beta": 3.0}, 3.0),
        ("gamma", {"alpha": 2.0, "beta": 3.0}, 7.5),
        ("pareto", {"alpha": 2.5, "xi": 1.3}, 1e-9),
        ("heaviside", {"k": 0.7}, 0.2),
        (BROKEN, {"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5}, 0.1),
    ],
)
def test_a_point_past_the_mgf_is_refused(name, params, t):
    """The integral diverges there, and a truncated one does not."""
    prior = registry_prior(name, **params)

    with pytest.raises(ValueError, match=f"'{name}': .*finite only for t <"):
        expectationDeriv(1.5, prior, t=np.array([-1.0, t]))
    assert expectationDeriv(1.5, prior, t=t, u=2.0, complete=False)[0] == pytest.approx(
        _exact(name, params, 1.5, t, u=2.0), abs=1e-12
    )


def test_a_missing_moment_is_refused_at_the_origin_only():
    """``E[Theta^a]`` exists for ``a < alpha``, and any order at ``t < 0``."""
    prior = registry_prior("pareto", alpha=2.5, xi=1.3)

    with pytest.raises(ValueError, match=r"E\[Theta\^a\] is finite only for orders"):
        expectationDeriv([1.0, 2.5], prior, t=0.0)
    assert np.all(np.isfinite(expectationDeriv([1.0, 2.5], prior, t=-1e-9)[0]))


def test_a_point_just_below_the_mgf_bound_is_answered():
    """The mass sits at ``theta`` near ``3 / (beta - t)``."""
    log_abs, _ = expectationDeriv(
        1, registry_prior("gamma", alpha=2.0, beta=3.0), t=3.0 - 2.0**-20
    )

    exact = math.log(2.0) + 2.0 * math.log(3.0) + 60.0 * math.log(2.0)
    assert log_abs == pytest.approx(exact, abs=1e-9)


def test_a_singular_end_of_the_support_is_refused():
    """2.5% of a Beta(2, 0.1) lies between 1 and the float64 below it."""

    def log_density(theta):
        return math.log(0.11) + np.log(theta) - 0.9 * np.log1p(-theta)

    prior = _custom(log_density, support=(0.0, 1.0))
    with pytest.raises(RuntimeError, match=r"prior 'custom' at order 0, t = -0\.5"):
        expectationDeriv(0, prior, t=-0.5)


@pytest.mark.parametrize("support", [None, (0.0, math.inf)])
def test_a_density_that_underflows_under_the_peak_is_refused(support):
    """``p(theta) = 9 theta e^{-3 theta}`` is 0 beyond 250; the peak is at 667.

    As a log density the same prior is integrated exactly.
    """
    prior = MGFPrior(
        name="as p(theta)",
        pdf_func=lambda theta: 9.0 * theta * np.exp(-3.0 * theta),
        support=support,
    )
    with pytest.raises(RuntimeError, match=r"underflows.*'as p"):
        expectationDeriv(2000, prior, t=-1e-3)

    in_logs = _custom(lambda x: math.log(9.0) + np.log(x) - 3.0 * x, support=support)
    exact = math.lgamma(2002) + math.log(9.0) - 2002 * math.log(3.001)
    assert expectationDeriv(2000, in_logs, t=-1e-3)[0] == pytest.approx(
        exact, rel=1e-14
    )


# ==========================================================================
# Rounding and tolerance
# ==========================================================================
@pytest.mark.parametrize(
    ("alpha", "order"), [(2.0, 3e7), (2.0, 1e9), (1e6, 0.5), (1e8, 0.0), (1.4e7, 1e4)]
)
def test_large_parameters_are_answered_to_rounding(alpha, order):
    """The density's own constants round by up to 1e-7 here.

    That is a relative error near 1e-16 in the terms of the exponent, so it is
    no reason to refuse.
    """
    log_abs, _ = expectationDeriv(
        order, registry_prior("gamma", alpha=alpha, beta=2.5), t=-1
    )
    with mp.workdps(40):
        shape = mp.mpf(alpha) + mp.mpf(order)
        exact = (
            mp.loggamma(shape)
            - mp.loggamma(alpha)
            + alpha * mp.log(2.5)
            - shape * mp.log(3.5)
        )
        size = float(shape * mp.log(shape))

    assert log_abs == pytest.approx(float(exact), abs=4e-16 * size + 1e-11)


def test_an_integrand_lost_in_rounding_is_refused():
    with pytest.raises(RuntimeError, match="cannot be resolved in float64"):
        expectationDeriv(1e15, registry_prior("gamma", alpha=2.0, beta=1.0), t=-1.0)


def test_a_looser_tolerance_costs_less():
    """`tol` decides how far the subdivision goes."""
    calls = []

    def log_density(theta):
        calls.append(np.size(theta))
        return np.where(theta < 1.234567, math.log(0.3), math.log(3.0)) - theta

    exact = float(
        mp.log(
            0.3 * _power_exponential(1.5, 1.7, 0, 1.234567)
            + 3 * _power_exponential(1.5, 1.7, 1.234567, mp.inf)
        )
    )
    work = []
    for tol in (1e-2, 1e-6, 1e-11):
        calls.clear()
        log_abs, _ = expectationDeriv(1.5, _custom(log_density), t=-0.7, tol=tol)
        assert log_abs == pytest.approx(exact, abs=10 * tol)
        work.append(len(calls))

    assert work[0] < work[1] < work[2]


# ==========================================================================
# Custom priors
# ==========================================================================
@pytest.mark.parametrize("declared", [{}, {"support": (0.0, math.inf)}])
@pytest.mark.parametrize("order", [0, 2.5, 30])
def test_a_lognormal_prior(order, declared):
    """Its moments are ``e^{a^2 s^2 / 2}`` and its MGF exists only for t <= 0."""

    def log_density(theta):
        x = np.log(theta)
        return -x - 0.5 * (x / 0.7) ** 2 - math.log(0.7 * math.sqrt(2.0 * math.pi))

    log_abs, _ = expectationDeriv(order, _custom(log_density, **declared), t=0.0)
    assert log_abs == pytest.approx(0.5 * (0.7 * order) ** 2, abs=1e-11)


@pytest.mark.parametrize("declared", [{}, {"support": (1.2, 1.5)}])
@pytest.mark.parametrize("n_points", [1, 4])
def test_a_density_written_for_one_theta_at_a_time(declared, n_points):
    def log_density(theta):
        if 1.2 <= theta <= 1.5:
            return -math.log(0.3)
        return -math.inf

    t = -np.linspace(1.0, 40.0, n_points)
    log_abs, _ = expectationDeriv(3, _custom(log_density, **declared), t=t)

    exact = [_exact("uniform", {"a": 1.2, "b": 1.5}, 3, x) for x in t]
    assert log_abs == pytest.approx(np.array(exact), abs=1e-11)


def test_python_arithmetic_may_overflow_away_from_the_mass():
    """``x**2`` raises `OverflowError` for a Python float where NumPy gives inf."""

    def log_density(theta):
        return -0.5 * (theta - 3.0) ** 2 / 0.25 - 0.5 * math.log(2.0 * math.pi * 0.25)

    log_abs, _ = expectationDeriv(1, _custom(lambda x: log_density(float(x))), t=-1.0)
    with mp.workdps(30):
        exact = mp.log(
            mp.quad(
                lambda x: x * mp.exp(-x - 2 * (x - 3) ** 2) * mp.sqrt(2 / mp.pi),
                [0, 1, 2, 2.75, 3.5, 5, 8],
            )
        )
    assert log_abs == pytest.approx(float(exact), abs=1e-12)


# ==========================================================================
# The declarations
# ==========================================================================
REGISTRY_CASES = {name: each.declared for name, each in PRIOR_REFERENCES.items()}


def test_every_registry_prior_declares_its_support():
    """The reference of a new prior has to state the support it declares."""
    assert set(registry.list_priors()) == set(REGISTRY_CASES)


@pytest.mark.parametrize("name", sorted(REGISTRY_CASES))
def test_the_declared_support_is_where_the_density_is(name):
    params, support, breakpoints = REGISTRY_CASES[name]
    prior = registry_prior(name, **params)

    assert prior.support == support
    assert prior.breakpoints == breakpoints
    lower, upper = support
    inside = np.array([lower + 1e-6, min(upper, lower + 50.0) - 1e-6])
    assert np.all(np.isfinite(prior.logpdf_func(inside)))
    if lower > 0.0:
        assert float(prior.pdf_func(np.array([lower - 1e-6]))[0]) == 0.0
    if math.isfinite(upper):
        assert float(prior.pdf_func(np.array([upper + 1e-6]))[0]) == 0.0


def test_the_declarations_are_optional_and_kept_by_the_compiler():
    backends = {
        "mgf_backend": lambda x, xp, **p: 1.0 / (1.0 - x),
        "pdf_backend": lambda x, xp, **p: xp.exp(-x),
    }
    bare = MGFPrior(**backends).as_MGFPrior()
    declared = MGFPrior(
        **backends, support=[0, np.inf], breakpoints=np.array([2, 1])
    ).as_MGFPrior()

    assert (bare.support, bare.breakpoints) == (None, ())
    assert (declared.support, declared.breakpoints) == ((0.0, math.inf), (1.0, 2.0))
    for prior in (bare, declared):
        assert expectationDeriv(1, prior, t=-1.0)[0] == pytest.approx(
            -2.0 * math.log(2.0), abs=1e-12
        )


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        ({"support": (2.0, 1.0)}, "support must be"),
        ({"support": (-1.0, 1.0)}, "support must be"),
        ({"support": (0.0, math.nan)}, "support must be"),
        ({"breakpoints": (0.0,)}, "breakpoints must lie"),
        ({"support": (1.0, 2.0), "breakpoints": (1.5, 3.0)}, "breakpoints must lie"),
        ({"breakpoints": (math.nan,)}, "breakpoints must lie"),
    ],
)
def test_an_impossible_declaration_is_refused(declared, message):
    with pytest.raises(ValueError, match=message):
        MGFPrior(**declared)


# ==========================================================================
# Gaps, empty pieces and densities that leave float64 early
# ==========================================================================
def _uniform_pieces(intervals):
    """A density constant on each interval and zero between them, and its log."""
    total = sum(high - low for low, high in intervals)

    def log_density(theta):
        inside = np.any(
            [(theta >= low) & (theta <= high) for low, high in intervals], 0
        )
        return np.where(inside, -math.log(total), -np.inf)

    return log_density, total


def _exact_pieces(intervals, order, t):
    total = sum(mp.mpf(high) - mp.mpf(low) for low, high in intervals)
    with mp.workdps(40):
        mass = sum(_power_exponential(order, -t, low, high) for low, high in intervals)
        return float(mp.log(mass / total))


def test_a_gap_in_an_undeclared_support_is_found():
    """The integrand peaks at the edge of the gap, between two scan nodes."""
    intervals = [(0.5551, 2.3041), (7.6804, 14.1206)]
    log_density, _ = _uniform_pieces(intervals)

    log_abs, _ = expectationDeriv(970, _custom(log_density), t=-208.07)

    assert log_abs == pytest.approx(_exact_pieces(intervals, 970, -208.07), abs=1e-9)


def test_an_empty_piece_does_not_refine_the_others():
    """A histogram prior with one empty bin out of 40."""
    edges = np.linspace(0.0, 20.0, 41)
    intervals = [pair for i, pair in enumerate(itertools.pairwise(edges)) if i != 25]
    log_density, _ = _uniform_pieces(intervals)
    evaluated = []

    def counted(theta):
        evaluated.append(np.size(theta))
        return log_density(theta)

    prior = _custom(counted, support=(0.0, 20.0), breakpoints=tuple(edges[1:-1]))
    log_abs, _ = expectationDeriv(3, prior, t=-1.0)

    assert log_abs == pytest.approx(_exact_pieces(intervals, 3, -1.0), abs=1e-9)
    # 5e5 nodes establish that the bin is empty; 40 bins together took 1.4e7.
    assert sum(evaluated) < 1e6


@pytest.mark.parametrize(("k", "b", "order"), [(130, 10.0, 6250), (75, 100.0, 3750)])
def test_a_raw_density_that_underflows_early_is_refused(k, b, order):
    """``exp(-b theta)`` reaches 0 while the prefactor keeps ``log p`` near -400."""
    constant = float(mp.mpf(b) ** k / mp.gamma(k))
    prior = MGFPrior(
        name="raw gamma",
        pdf_func=lambda theta: constant * theta ** (k - 1) * np.exp(-b * theta),
    )
    with pytest.raises(RuntimeError, match="logpdf_func"):
        expectationDeriv(order, prior, t=-b)

    exact = registry_prior("gamma", alpha=float(k), beta=b)
    log_abs, _ = expectationDeriv(order, exact, t=-b)
    params = {"alpha": k, "beta": b}
    assert log_abs == pytest.approx(_exact("gamma", params, order, -b), rel=1e-12)


def test_a_window_wider_than_the_exponential_function():
    """The window reaches 700 e-folds from the peak, where ``exp(z)`` is 0."""
    params = {"alpha": 0.0063840296, "xi": 2.327e-257}
    order, t = 0.00114705, -9.4617e-268

    log_abs, _ = expectationDeriv(order, registry_prior("pareto", **params), t=t)

    with mp.workdps(40):
        rate, alpha = -mp.mpf(t) * mp.mpf(params["xi"]), mp.mpf(params["alpha"])
        # In units of xi, as the generalised exponential integral.
        exact = alpha * mp.expint(alpha - mp.mpf(order) + 1, rate)
        expected = float(mp.log(exact) + mp.mpf(order) * mp.log(params["xi"]))
    assert log_abs == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("beyond", [0.0625, 1.0, 2e9])
def test_a_truncated_peak_narrower_than_the_spacing_of_float64(beyond):
    """Beside ``xi`` the integrand falls by e over 2e-5, and float64 steps by 0.06.

    The integral was refused for two of these truncation points, as having no mass.
    """
    alpha, xi, order, t = 0.0026492, 5.628e14, 0.00816, -63772.6
    log_abs, _ = expectationDeriv(
        order,
        registry_prior("pareto", alpha=alpha, xi=xi),
        t=t,
        u=xi + beyond,
        complete=False,
    )

    # The integral of alpha xi^alpha theta^(order - alpha - 1) e^(t theta) above xi.
    # Truncation and the power of theta change it by less than 1e-19.
    with mp.workdps(40):
        x = mp.mpf(xi)
        front = mp.mpf(alpha) * x ** (mp.mpf(order) - 1) / -mp.mpf(t)
        expected = float(mp.log(front) + mp.mpf(t) * x)
    # At 4e19 two neighbouring float64 values differ by 8192.
    assert log_abs == pytest.approx(expected, abs=8192.0)


def test_a_piece_without_mass_does_not_set_the_tolerance():
    """At ``g2`` the exponent is 1e13 and rounds by more than the peak is wide."""
    params = {"gamma1": 0.7, "gamma2": 2.2, "g1": 1.0, "g2": 1000.0}
    prior = registry_prior(BROKEN, **params)

    log_abs, _ = expectationDeriv(0, prior, t=-1e10)

    # Above -1e10 only: E = gamma1 / |t| to first order, so the logs are compared
    # after the exponent at g1 is taken out.
    with mp.workdps(40):
        rest = 0.7 * mp.quad(
            lambda x: mp.exp(-x) * (1 + x / mp.mpf(1e10)) ** mp.mpf(-1.7),
            [0, 1, 10, 60],
        )
        expected = float(mp.log(rest / mp.mpf(1e10)))
    assert log_abs + 1e10 == pytest.approx(expected, abs=1e-5)


def test_a_tail_that_is_no_power_law_is_refused():
    """A quarter of a percent of the mass of a log-Cauchy lies beyond float64."""

    def log_cauchy(theta):
        x = np.log(theta)
        return -x - math.log(math.pi) - np.log1p(x**2)

    with pytest.raises(RuntimeError, match="did not converge"):
        expectationDeriv(0, _custom(log_cauchy), t=0.0)


def test_an_underflow_between_two_modes_is_no_end_of_the_support():
    """Between them ``p(theta)`` is 0 in float64, where the integrand peaks."""

    def density(theta):
        return 0.5 * norm.pdf(theta, 1.0, 0.02) + 0.5 * norm.pdf(theta, 10.0, 0.1)

    prior = MGFPrior(name="two modes", pdf_func=density)

    with pytest.raises(RuntimeError, match="underflows"):
        expectationDeriv(1e5, prior, t=-2.5e4)

    # Nearer to the first mode the same prior is served.
    with mp.workdps(40):
        mass = sum(
            mp.quad(
                lambda x, m=m, s=s: x**100 * mp.exp(-25 * x) * mp.npdf(x, m, s) / 2,
                [m - 12 * s, m, m + 12 * s],
            )
            for m, s in ((mp.mpf(1), mp.mpf("0.02")), (mp.mpf(10), mp.mpf("0.1")))
        )
    log_abs, _ = expectationDeriv(100, prior, t=-25.0)
    assert log_abs == pytest.approx(float(mp.log(mass)), abs=1e-9)


@pytest.mark.parametrize("width", [0.3, 0.01])
def test_a_narrow_declared_piece_beside_a_gap(width):
    """Splitting the first piece at its gap must not lose the second one."""

    def log_density(theta):
        broad = ((theta >= 1) & (theta <= 2)) | ((theta >= 3) & (theta <= 4))
        narrow = (theta >= 37) & (theta <= 37 + width)
        return np.where(
            broad, np.log(0.3), np.where(narrow, np.log(0.4 / width), -np.inf)
        )

    prior = _custom(log_density, breakpoints=(10.0,))
    log_abs, _ = expectationDeriv(0, prior, t=0.0)
    assert log_abs == pytest.approx(0.0, abs=1e-10)


def test_a_known_gap_is_not_searched_again():
    """A density written for one theta at a time pays for every evaluation."""
    calls = 0

    def log_density(theta):
        nonlocal calls
        calls += 1
        return math.log(0.5) if 1 <= theta <= 2 or 3 <= theta <= 4 else -math.inf

    log_abs, _ = expectationDeriv(2, _custom(log_density), t=-0.5)

    expected = _exact_pieces([(1.0, 2.0), (3.0, 4.0)], 2, -0.5)
    assert log_abs == pytest.approx(expected, abs=1e-10)
    assert calls < 20_000
