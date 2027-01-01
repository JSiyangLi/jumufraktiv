"""The closed forms for `log D^a M(t)` that priors declare.

The reference is mpmath quadrature of ``theta^a e^{t theta} p(theta)``.
"""

import math

import mpmath as mp
import numpy as np
import pytest
from canonical import PRIOR_PARAMS
from prior_references import PRIOR_REFERENCES, names_where

from jumufraktiv import MGFDerivative, MGFPrior, list_priors, mgfDerivative

#: The priors that declare a closed form for `log D^a M(t)`.
CLOSED_FORMS = set(names_where(log_mgf_derivative=True))


def _prior(name):
    return MGFPrior.from_registry(name, params=PRIOR_PARAMS[name])


def _log_integral(exponent, start, end, inner=()):
    """`log int exp(exponent(y)) dy` over `(start, end)`, split around the maximum.

    `exponent` rises to one maximum and falls after it. `inner` holds its jumps.
    """
    start, end = max(mp.mpf(start), -70), min(mp.mpf(end), 70)
    step = (end - start) / 150
    peak = max((start + k * step for k in range(151)), key=exponent)
    low, high = max(peak - step, start), min(peak + step, end)
    for _ in range(50):
        third = (high - low) / 3
        if exponent(low + third) < exponent(high - third):
            low += third
        else:
            high -= third
    peak = max((start, end, (low + high) / 2), key=exponent)
    top = exponent(peak)
    cuts = {peak, *(y for y in inner if start < y < end)}
    for side, stop in ((-1, start), (1, end)):
        reach = mp.mpf(10) ** -15
        while True:
            y = min(max(peak + side * reach, start), end)
            fall = top - exponent(y)
            if fall > 0.1 or y == stop:
                cuts.add(y)
            if fall > 60 or y == stop:
                break
            reach *= 3
    return top + mp.log(mp.quad(lambda y: mp.exp(exponent(y) - top), sorted(cuts)))


def _exact(name, order, t_value):
    reference = PRIOR_REFERENCES[name]
    ends = [mp.log(x) if x else -mp.inf for x in reference.points]

    def exponent(y):
        x = min(max(mp.exp(y), reference.points[0]), reference.points[-1])
        return (order + 1) * y + t_value * x + mp.log(reference.density(x))

    with mp.workdps(25):
        return float(_log_integral(exponent, ends[0], ends[-1], ends[1:-1]))


@pytest.mark.parametrize("name", sorted(CLOSED_FORMS))
@pytest.mark.parametrize("order", [0.0, 0.3, 1.0, 6.0, 31.5, 1000.3])
def test_a_declared_closed_form_is_the_derivative(name, order):
    points = np.array([-0.003, -20.0, -900.0])

    got = _prior(name).log_mgf_derivative(order, points)

    exact = [_exact(name, order, t_value) for t_value in points]
    np.testing.assert_allclose(got, exact, rtol=1e-14, atol=1e-11)


def test_every_declared_closed_form_is_in_the_table():
    declared = {
        name
        for name in list_priors()
        if MGFPrior.from_registry(name, PRIOR_PARAMS[name]).log_mgf_derivative
    }
    assert declared == CLOSED_FORMS


def test_the_gamma_closed_form_next_to_its_edge():
    """`t / beta` rounds there, and `beta - t` does not."""
    alpha, beta = 1e6, 1e6
    prior = MGFPrior.from_registry("gamma", params={"alpha": alpha, "beta": beta})
    t_value = beta * (1 - 1e-6)
    with mp.workdps(50):
        exact = -mp.mpf(alpha) * mp.log((mp.mpf(beta) - mp.mpf(t_value)) / beta)

    assert prior.log_mgf_derivative(0.0, t_value) == pytest.approx(
        float(exact), rel=1e-14
    )


@pytest.mark.parametrize("name", sorted(CLOSED_FORMS))
def test_a_closed_form_refuses_what_it_does_not_cover(name):
    edge = _prior(name).mgf_finite_below
    with pytest.raises(ValueError, match="non-negative"):
        _prior(name).log_mgf_derivative(-0.5, -1.0)
    if edge < math.inf:
        refusal = r"strictly less|finite only|exists only|must be negative"
        with pytest.raises(ValueError, match=refusal):
            _prior(name).log_mgf_derivative(1.0, 1.01 * edge + 0.01)


@pytest.mark.parametrize("alpha", [2.0, 99.0, 100.0, 1e6, 1e8, 1e12])
def test_a_concentrated_gamma_prior_keeps_its_digits(alpha):
    prior = MGFPrior.from_registry("gamma", params={"alpha": alpha, "beta": alpha})
    for order in (0.0, 0.5, 3.0):
        with mp.workdps(50):
            a = mp.mpf(alpha)
            exact = (
                mp.loggamma(a + order)
                - mp.loggamma(a)
                + a * mp.log(a)
                - (a + order) * mp.log(a + 1)
            )
        got = float(prior.log_mgf_derivative(order, -1.0))
        assert got == pytest.approx(float(exact), abs=1e-13)


# ==========================================================================
# Power laws over an interval: extreme hyperparameters, orders and points
# ==========================================================================
def _exact_power_law(name, params, order, t_value):
    """`log D^order M(t)` from the densities, written as constant times a power."""
    with mp.workdps(25):
        p = {key: mp.mpf(value) for key, value in params.items()}
        if name == "uniform":
            pieces = [(-mp.log(p["b"] - p["a"]), 0, p["a"], p["b"])]
        elif name == "heaviside":
            pieces = [(mp.mpf(0), 0, p["k"], mp.inf)]
        elif name == "pareto":
            alpha, xi = p["alpha"], p["xi"]
            pieces = [(mp.log(alpha) + alpha * mp.log(xi), -alpha - 1, xi, mp.inf)]
        else:
            gamma1, gamma2, g1, g2 = (
                p[key] for key in ("gamma1", "gamma2", "g1", "g2")
            )
            first = mp.log(gamma1) + gamma1 * mp.log(g1)
            second = mp.log(gamma2) + gamma1 * mp.log(g1 / g2) + gamma2 * mp.log(g2)
            pieces = [(first, -gamma1 - 1, g1, g2), (second, -gamma2 - 1, g2, mp.inf)]
        logs = [
            constant
            + _log_integral(
                lambda y, c=order + power + 1: c * y + t_value * mp.exp(y),
                mp.log(low) if low else -mp.inf,
                mp.log(high),
            )
            for constant, power, low, high in pieces
        ]
        top = max(logs)
        return float(top + mp.log(sum(mp.exp(each - top) for each in logs)))


NEARLY_EQUAL = {"gamma1": 1.5, "gamma2": 1.5 * (1 + 1e-10), "g1": 0.3, "g2": 2.0}
STEEP_FIRST = {"gamma1": 60.0, "gamma2": 3.0, "g1": 1e-8, "g2": 1e-2}
NARROW_FIRST = {"gamma1": 0.4, "gamma2": 6.0, "g1": 5.0, "g2": 5.0 * (1 + 1e-7)}


@pytest.mark.parametrize(
    ("name", "params", "unit"),
    [
        ("uniform", {"a": 0.0, "b": 2.5}, 2.5),
        ("uniform", {"a": 1e-8, "b": 1.0}, 1.0),
        ("uniform", {"a": 0.7, "b": 0.7000000011}, 0.7),
        ("uniform", {"a": 2e5, "b": 3e7}, 2e5),
        ("pareto", {"alpha": 1e-3, "xi": 1e-8}, 1e-8),
        ("pareto", {"alpha": 3.0, "xi": 0.7}, 0.7),
        ("pareto", {"alpha": 140.0, "xi": 1e6}, 1e6),
        ("heaviside", {"k": 0.0}, 1.0),
        ("heaviside", {"k": 1e-8}, 1.0),
        ("heaviside", {"k": 4e5}, 4e5),
        ("broken power law", NEARLY_EQUAL, 0.3),
        ("broken power law", STEEP_FIRST, 1e-2),
        ("broken power law", NARROW_FIRST, 5.0),
    ],
)
def test_power_law_forms_at_extreme_values(name, params, unit):
    """`t` runs from the domain's edge to where only the lower end contributes.

    The orders include whole ones that equal a tail index, where the incomplete
    gamma function has order zero.
    """
    prior = MGFPrior.from_registry(name, params=params)
    orders = np.array([0.0, 3.0, 140.0, 1000.25])
    points = -np.array([1e-7, 1.3, 870.0]) / unit
    if name == "uniform":
        points = np.append(points, np.array([0.7, 499.0]) / params["b"])

    got = prior.log_mgf_derivative(orders[:, None], points)

    exact = [[_exact_power_law(name, params, a, x) for x in points] for a in orders]
    np.testing.assert_allclose(got, exact, rtol=1e-15, atol=1e-11)


@pytest.mark.parametrize("ends", [(0.0, 2.5), (0.7, 0.7000000011), (0.1, 40.0)])
def test_the_moments_of_a_uniform_prior(ends):
    prior = MGFPrior.from_registry("uniform", params=dict(zip("ab", ends, strict=True)))
    for order in (0.0, 0.5, 3.0, 900.0):
        with mp.workdps(40):
            a, b = map(mp.mpf, ends)
            power = mp.mpf(order) + 1
            exact = float(mp.log((b**power - a**power) / (power * (b - a))))
        assert prior.log_mgf_derivative(order, 0.0) == pytest.approx(exact, abs=1e-12)


def test_the_moments_of_a_pareto_prior():
    """`E[Theta^a] = alpha xi^a / (alpha - a)`, up to the tail index."""
    prior = MGFPrior.from_registry("pareto", params={"alpha": 3.0, "xi": 0.7})
    orders = np.array([0.0, 0.5, 2.0, 2.999])

    exact = orders * math.log(0.7) - np.log1p(-orders / 3.0)
    np.testing.assert_allclose(
        prior.log_mgf_derivative(orders, 0.0), exact, rtol=0, atol=1e-12
    )
    with pytest.raises(ValueError, match="diverges"):
        prior.log_mgf_derivative(3.0, 0.0)


def _refuse(*_):
    raise AssertionError("the density was read")


def test_the_uniform_form_at_a_positive_t():
    params = {"a": 0.5, "b": 2.0}
    prior = MGFPrior.from_registry("uniform", params=params)
    points = np.array([-3.0, 249.0, 251.0, 4000.0])

    left_out = np.isnan(prior.log_mgf_derivative(2.5, points))
    np.testing.assert_array_equal(left_out, 2.0 * points > 500.0)
    got, _ = mgfDerivative(2.5, prior, t=points)
    exact = [_exact_power_law("uniform", params, 2.5, x) for x in points]
    np.testing.assert_allclose(got, exact, rtol=1e-14, atol=1e-11)

    # The number of terms depends on the largest t of a call.
    for x in (0.005, 0.2, 4.0):
        alone = _exact_power_law("uniform", params, 2.5, x)
        assert prior.log_mgf_derivative(2.5, x) == pytest.approx(alone, abs=1e-13)
    # Many points are summed in blocks.
    many = prior.log_mgf_derivative(2.5, np.tile(points[:2], 1300))
    np.testing.assert_allclose(many, np.tile(exact[:2], 1300), rtol=1e-14, atol=1e-11)


@pytest.mark.parametrize(
    ("name", "params"),
    [("uniform", {"a": 0.5, "b": 2.0}), ("pareto", {"alpha": 2.5, "xi": 0.8})],
)
def test_a_posterior_used_as_a_prior_inherits_a_power_law_form(name, params):
    """Poisson counts and halfnormal data, so the total order is fractional."""
    prior = MGFPrior.from_registry(name, params=params)
    prior.pdf_func = prior.logpdf_func = _refuse

    second = MGFDerivative(prior, [2, 5], scale=1.3).update(
        [0.6], likelihood="halfnormal"
    )

    before = _exact_power_law(name, params, 7, -2.6)
    after = _exact_power_law(name, params, 7.5, -2.6 - 0.18)
    log_c = 0.5 * math.log(2 / math.pi)
    assert second.derivative_route == "analytic"
    assert second.evidence() == pytest.approx(log_c + after - before, abs=1e-11)
    # The MGF of the last posterior, at a point where the uniform form has t > 0.
    r = 9.0 if name == "uniform" else 1.7
    exact = _exact_power_law(name, params, 7.5, r - 2.78) - after
    assert second.post_mgf(r) == pytest.approx(exact, abs=1e-11)


@pytest.mark.parametrize(
    ("name", "params", "t_value"),
    [
        ("heaviside", {"k": 1e-200}, -1e-121),
        ("truncated log uniform", {"lower": 1e200}, -1e110),
        ("pareto", {"alpha": 1.0, "xi": 1e-200}, -1e-121),
        ("uniform", {"a": 1e-200, "b": 1e-100}, -1e-121),
        ("uniform", {"a": 0.0, "b": 1e200}, -1e110),
        ("uniform", {"a": 0.0, "b": 1e200}, 1e110),
        (
            "broken power law",
            {"gamma1": 0.5, "gamma2": 2.0, "g1": 1e-200, "g2": 1e-100},
            -1e-121,
        ),
    ],
)
def test_a_product_outside_the_range_of_float64_is_left_out(name, params, t_value):
    """`t` times a limit is subnormal or infinite, so its digits are lost."""
    prior = MGFPrior.from_registry(name, params=params)
    assert np.isnan(prior.log_mgf_derivative(3.0, t_value))
