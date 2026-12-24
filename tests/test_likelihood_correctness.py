"""Correctness tests for the sufficient statistics themselves.

`test_likelihood_stats.py` checks the *contract* — return shapes, finiteness,
and that per-element statistics sum to the aggregate. None of that would catch
a `b` that was off by a factor of two. These tests check the mathematics.

The criterion is exact, not approximate. A likelihood is MGF-marginalisable
precisely when

    L(theta; y) = c(y) * theta^a(y) * exp(-b(y) * theta)

so the module's own `a`, `b` and `log_c` must reconstruct the true log density:

    log L(theta; y) == log_c + a * log(theta) - b * theta

with the left-hand side computed independently from `scipy.stats`.

**Parameterisation is the whole difficulty.** Whether a likelihood is
MGF-marginalisable is a property of the parameterisation, not of the family:
Rayleigh factorises in the rate `theta = 1/sigma**2` and does not factorise in
the scale `sigma`. So each entry of
`likelihood_reference.REFERENCES` records exactly what `theta` is and how
it maps onto scipy's arguments, and a mismatch there is far more likely than a
defect in the module — see CLAUDE.md, "Parameterisation is part of the claim".

That also makes these tests self-validating: a wrong mapping in that table
fails loudly rather than silently passing, because the reconstruction identity
only holds when both sides speak of the same parameter.
"""

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from likelihood_reference import KNOWN, KNOWN_VECTORS, REFERENCES

from conftest import gamma_mgf_derivative_log
from jumufraktiv.MGFDerivative_class import LIKELIHOOD_REGISTRY, MGFDerivative

#: Orders of magnitude of theta, so an error that is a constant factor and one
#: that is theta-dependent are distinguishable.
THETAS = [0.05, 0.5, 1.0, 3.0, 20.0]

CONTINUOUS_DATA = [[1.3], [0.4, 1.1, 2.7], [0.2, 0.9, 1.5, 2.2, 3.1]]
COUNT_DATA = [[2], [1, 3, 5], [0, 1, 2, 4, 7]]


def _datasets(name):
    return COUNT_DATA if name == "poisson" else CONTINUOUS_DATA


def _cases(name):
    """Every ``(data, known)`` pair, the last with one known value per observation."""
    datasets = _datasets(name)
    cases = [(data, KNOWN[name]) for data in datasets]
    if KNOWN_VECTORS[name]:
        cases.append((datasets[1], KNOWN_VECTORS[name]))
    return cases


def _true_log_densities(name, data, theta, known):
    """Independent log density of each observation, from scipy."""
    y = np.asarray(data, dtype=float)
    known = {k: np.asarray(v) for k, v in known.items()}
    return REFERENCES[name]["logpdf"](y, theta, known)


def _reconstructed(stats_dict, theta):
    """log_c + a log(theta) - b theta, from the module's own statistics."""
    return (
        stats_dict["log_c"] + stats_dict["a"] * np.log(theta) - stats_dict["b"] * theta
    )


# ==========================================================================
# The criterion
# ==========================================================================
def test_reference_table_covers_the_registry():
    """A new likelihood must not be added without a correctness reference."""
    assert set(REFERENCES) == set(LIKELIHOOD_REGISTRY)


@pytest.mark.parametrize("name", sorted(REFERENCES))
@pytest.mark.parametrize("theta", THETAS)
def test_statistics_reconstruct_the_likelihood(name, theta):
    """`log_c + a log(theta) - b theta` must equal the true log density.

    This is the MGF-marginalisable criterion itself, so a failure means either
    the module's statistics are wrong or the likelihood does not belong in the
    family under this parameterisation. The identity is linear in the three
    statistics, so holding at more than three values of theta fixes each of them.
    """
    ready, _, _ = LIKELIHOOD_REGISTRY[name]

    for data, known in _cases(name):
        expected = np.sum(_true_log_densities(name, data, theta, known))

        assert _reconstructed(ready(data, **known), theta) == pytest.approx(
            expected, rel=1e-10, abs=1e-10
        ), f"{name} at theta={theta}, n={len(data)}, known={known}"


@pytest.mark.parametrize("name", sorted(REFERENCES))
@pytest.mark.parametrize("theta", THETAS)
def test_pointwise_statistics_reconstruct_each_observation(name, theta):
    """The per-element form must reconstruct each observation individually.

    `post_predictive` relies on this, and summing to the right total would not
    catch per-element statistics that are individually wrong.
    """
    _, _, each = LIKELIHOOD_REGISTRY[name]

    for data, known in _cases(name):
        expected = _true_log_densities(name, data, theta, known)

        assert _reconstructed(each(data, **known), theta) == pytest.approx(
            expected, rel=1e-10, abs=1e-10
        ), f"{name} at theta={theta}, known={known}"


@pytest.mark.parametrize("name", sorted(REFERENCES))
def test_a_is_non_negative(name):
    """The derivative order must be a valid order.

    `Dᵃ M` is defined for `a >= 0`; a negative order is outside the operator's
    domain entirely.
    """
    ready, _, _ = LIKELIHOOD_REGISTRY[name]

    for data, known in _cases(name):
        assert ready(data, **known)["a"] >= 0.0


@pytest.mark.parametrize("name", sorted(REFERENCES))
def test_b_is_non_negative(name):
    """`t = -b` must not be positive.

    A negative `b` would put the evaluation point at `t > 0`, outside the domain
    of convergence for any prior whose MGF is one-sided — pareto and lognormal
    among them.
    """
    ready, _, _ = LIKELIHOOD_REGISTRY[name]

    for data, known in _cases(name):
        assert ready(data, **known)["b"] >= 0.0


# ==========================================================================
# The symbolic normalising constants
# ==========================================================================
#: The symbol each constant uses where it differs from the keyword argument.
SYMBOL_OF = {
    "poisson": {"scale": "s"},
    "gamma": {"shape": "alpha"},
    "inverse gamma": {"shape": "alpha"},
    "levy": {"location": "mu"},
    "gompertz": {"scale": "beta"},
}


@pytest.mark.parametrize("name", sorted(REFERENCES))
def test_the_symbolic_constant_evaluates_to_log_c(name):
    """`cX()` with the data substituted must be the constant `readyX` returns."""
    ready, c_func, _ = LIKELIHOOD_REGISTRY[name]
    data, known = _cases(name)[-1]
    n_obs = len(data)

    values = {"y": data}
    for key, vector in known.items():
        values[SYMBOL_OF.get(name, {}).get(key, key)] = np.broadcast_to(vector, n_obs)

    n = sp.Symbol("n", integer=True, positive=True)
    expr = c_func().subs(n, n_obs).doit()
    expr = expr.subs(
        {
            entry: sp.nsimplify(values[str(entry.base)][int(entry.indices[0]) - 1])
            for entry in expr.atoms(sp.Indexed)
        }
    )

    assert float(sp.log(expr).evalf(30)) == pytest.approx(
        float(ready(data, **known)["log_c"]), rel=1e-12
    )


# ==========================================================================
# Data at the ends of the floating-point range
# ==========================================================================
def _exact_statistics(name, y, known):
    """`b` and `log c` of one observation, from the formulas at 700 digits."""
    y = mp.mpf(y)
    known = {k: mp.mpf(v) for k, v in known.items()}
    if name == "burrxii":
        c = known["known_shape"]
        b = mp.log1p(y**c)
        return b, mp.log(c) + (c - 1) * mp.log(y) - b
    if name == "dagum":
        r, s = known["r"], known["s"]
        return mp.log1p((s / y) ** r), mp.log(r / y) - mp.log1p((y / s) ** r)
    if name == "gompertz":
        beta = known["scale"]
        return mp.expm1(beta * y), mp.log(beta) + beta * y
    if name == "pareto":
        return mp.log(y / known["scale"]), -mp.log(y)
    raise ValueError(name)


@pytest.mark.parametrize(
    ("name", "y", "known"),
    [
        ("burrxii", 1e44, {"known_shape": 8.0}),
        ("burrxii", 1e200, {"known_shape": 2.0}),
        ("dagum", 1e-20, {"r": 20.0, "s": 1.5}),
        ("dagum", 1e20, {"r": 20.0, "s": 1.5}),
        # The quotient y/s leaves the range of a float, and its power does not.
        ("dagum", 1e200, {"r": 0.01, "s": 1e-200}),
        ("dagum", 1e-200, {"r": 0.01, "s": 1e200}),
        ("pareto", 1e300, {"scale": 1e-300}),
    ],
)
def test_statistics_survive_an_intermediate_overflow(name, y, known):
    """A power or quotient too large for a float, inside a logarithm that is not."""
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    with mp.workdps(700):
        exact = [float(v) for v in _exact_statistics(name, y, known)]

    aggregated, per_element = ready([y], **known), each([y], **known)

    assert [aggregated["b"], aggregated["log_c"]] == pytest.approx(exact, rel=1e-14)
    assert [per_element["b"][0], per_element["log_c"][0]] == pytest.approx(
        exact, rel=1e-14
    )


@pytest.mark.parametrize(
    ("name", "y", "known"),
    [
        ("burrxii", 1e44, {"known_shape": 8.0}),
        ("burrxii", 1e200, {"known_shape": 2.0}),
        ("dagum", 1e-20, {"r": 20.0, "s": 1.0}),
    ],
)
def test_the_evidence_survives_an_intermediate_overflow(gamma_prior, name, y, known):
    with mp.workdps(700):
        b, log_c = (float(v) for v in _exact_statistics(name, y, known))

    posterior = MGFDerivative(gamma_prior, data=[y], likelihood=name, **known)

    assert float(posterior.evidence()) == pytest.approx(
        log_c + float(gamma_mgf_derivative_log(1.0, -b)), rel=1e-12
    )


@pytest.mark.parametrize("y", [1e-17, 1e-12, 1e-7, 1e-3, 1.0, 40.0])
@pytest.mark.parametrize(
    ("name", "known"),
    [("burrxii", {"known_shape": 1.9}), ("gompertz", {"scale": 0.6})],
)
def test_a_small_b_keeps_its_digits(name, known, y):
    """`log(1 + x)` and `exp(x) - 1` lose a small `x` to rounding.

    A `b` rounded to 0 also moves the evaluation point to the origin, where a
    heavy-tailed prior may have no derivative of the required order.
    """
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    with mp.workdps(50):
        exact = float(_exact_statistics(name, y, known)[0])

    assert ready([y], **known)["b"] == pytest.approx(exact, rel=1e-14, abs=0.0)
    assert each([y], **known)["b"][0] == pytest.approx(exact, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("gap", [0.0, 1e-14, 1e-9, 1e-3, 1.0, 1e6])
def test_a_pareto_observation_just_above_its_scale(gap):
    """The quotient ``y / sigma`` is 1 to rounding, and ``b`` is its logarithm."""
    y, sigma = 1000.0 * (1.0 + gap), 1000.0
    ready, _, each = LIKELIHOOD_REGISTRY["pareto"]
    with mp.workdps(50):
        exact = float(mp.log(mp.mpf(y) / mp.mpf(sigma)))

    assert ready([y], scale=sigma)["b"] == pytest.approx(exact, rel=1e-14, abs=0.0)
    assert each([y], scale=sigma)["b"][0] == pytest.approx(exact, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    ("name", "y", "known"),
    [
        ("burrxii", 1e-12, {"known_shape": 19.3}),
        ("dagum", 1e12, {"r": 19.3, "s": 1.5}),
    ],
)
def test_a_steep_power_keeps_its_digits(name, y, known):
    """Forming the power as `exp(c log y)` multiplies the rounding of `log y` by `c`."""
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    with mp.workdps(700):
        exact = float(_exact_statistics(name, y, known)[0])

    assert ready([y], **known)["b"] == pytest.approx(exact, rel=1e-14, abs=0.0)
    assert each([y], **known)["b"][0] == pytest.approx(exact, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    ("name", "label", "y", "known"),
    [
        ("gompertz", "Gompertz", 800.0, {"scale": 1.5}),
        ("weibull", "Weibull", 1e200, {"rho": 2.0}),
        ("normal", "Normal", 1e200, {"mean": 0.7}),
        ("halfnormal", "Half-Normal", 1e200, {}),
        ("rayleigh", "Rayleigh", 1e200, {}),
        ("maxwell-boltzmann", "Maxwell-Boltzmann", 1e200, {}),
        ("inverse gamma", "Inverse-Gamma", 1e-310, {"shape": 1.7}),
        ("levy", "Lévy", 1e-310, {"location": 0.0}),
        ("gamma", "Gamma", 2.0, {"shape": 1e306}),
        ("laplace", "Laplace", 1.7e308, {"mean": -1.7e308}),
        ("poisson", "Poisson", 1e306, {"scale": 2.5}),
        ("burrxii", "Burr Type XII", 1e10, {"known_shape": 1e307}),
        ("dagum", "Dagum", 1e10, {"r": 1e307, "s": 1.5}),
    ],
)
def test_a_statistic_too_large_for_a_float_is_refused(name, label, y, known):
    """Returning it as infinity would make the evidence `-inf` without an error."""
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    # An ordinary second observation: one bad entry is enough.
    data = [3.0, y]

    for func in (ready, each):
        with pytest.raises(ValueError, match=f"{label} statistic .* overflows"):
            func(data, **known)


@pytest.mark.parametrize("shape", [1.9, 1e3, 1e8, 1e14])
@pytest.mark.parametrize("y", [1e-3, 0.999, 1 - 1e-12, 1 + 1e-12, 2.0, 1e6])
def test_a_burr_constant_with_a_steep_shape(y, shape):
    """``(c - 1) log(y)`` and ``log(1 + y**c)`` cancel for y > 1.

    Close to 1, a steep shape multiplies any rounding of y itself.
    """
    ready, _, each = LIKELIHOOD_REGISTRY["burrxii"]
    with mp.workdps(60):
        c, log_y = mp.mpf(shape), mp.log(mp.mpf(y))
        exponent = c * log_y
        # log(1 + e^x), split so that neither side overflows.
        softplus = max(exponent, 0) + mp.log1p(mp.exp(-abs(exponent)))
        exact = float(mp.log(c) + (c - 1) * log_y - softplus)

    scale = max(1.0, abs(exact))
    for statistics in (ready, each):
        log_c = float(np.sum(statistics([y], known_shape=shape)["log_c"]))
        assert abs(log_c - exact) < 1e-13 * scale
