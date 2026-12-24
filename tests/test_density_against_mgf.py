"""The default method compares a hand-built density with the MGF stated with it."""

import math
import warnings

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from canonical import PRIOR_PARAMS, registry_prior
from scipy import stats

from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.numeric_expectation import expectationDeriv
from jumufraktiv.symbols import t, theta


def _mixture(shape, location, **declared):
    """Half Gamma(1, 1) and half a Gamma of the given shape and mean."""

    def pdf(x, xp):
        del xp  # Unused.
        broad = stats.gamma.pdf(x, 1.0)
        return 0.5 * (broad + stats.gamma.pdf(x, shape, scale=location / shape))

    def mgf(x, xp):
        narrow = xp.exp(-shape * xp.log1p(-x * location / shape))
        return 0.5 * (1.0 / (1.0 - x) + narrow)

    return MGFPrior(
        name="mixture", mgf_backend=mgf, pdf_backend=pdf, **declared
    ).as_MGFPrior()


def _log_evidence(shape, location, count):
    """One Poisson count under that mixture, from two negative binomials."""
    log_narrow = stats.nbinom.logpmf(count, shape, 1.0 / (1.0 + location / shape))
    return np.logaddexp(-(count + 1) * math.log(2.0), log_narrow) - math.log(2.0)


def test_a_mode_the_scan_misses_is_reported():
    with pytest.raises(ValueError, match=r"disagree at t = 0.*`breakpoints`"):
        MGFDerivative(_mixture(1e7, 3.0), [2], likelihood="poisson")


def test_the_same_mode_is_found_when_declared():
    post = MGFDerivative(_mixture(1e7, 3.0, breakpoints=(3.0,)), [2], "poisson")

    # The reference rounds in the log-gamma function of 1e7.
    assert post.evidence() == pytest.approx(_log_evidence(1e7, 3.0, 2), abs=1e-7)


def test_declaring_the_mode_afterwards_is_enough():
    """The comparison is made again once what it rests on has changed."""
    prior = _mixture(1e7, 3.0)
    for _ in range(2):
        with pytest.raises(ValueError, match="disagree"):
            expectationDeriv(2.0, prior, -1.0)

    prior.breakpoints = (3.0,)
    assert np.isfinite(expectationDeriv(2.0, prior, -1.0)[0])


def test_an_mgf_of_another_prior_is_reported_at_the_point_in_use():
    """Both integrate to 1, so nothing shows at t = 0."""
    prior = MGFPrior(
        mgf_backend=lambda x, xp: 1.0 / (1.0 - x / 2.0),
        pdf_backend=lambda x, xp: xp.exp(-x),
    ).as_MGFPrior()
    with pytest.raises(ValueError, match="disagree at t = -1"):
        expectationDeriv(1.0, prior, -1.0)


def test_an_mgf_without_a_value_at_the_origin_is_compared_where_it_has_one():
    """`-expm1(2t) / (-2t)` is 0/0 at 0 and right everywhere else."""
    prior = MGFPrior(
        mgf_backend=lambda x, xp: xp.expm1(2.0 * x) / (2.0 * x),
        pdf_backend=lambda x, xp: xp.where((x > 0.0) & (x < 2.0), 0.5, 0.0),
        support=(0.0, 2.0),
    ).as_MGFPrior()
    expected = math.log((1.0 - 3.0 * math.exp(-2.0)) / 2.0)

    assert expectationDeriv(1.0, prior, -1.0)[0] == pytest.approx(expected, abs=1e-12)


def _counted(prior):
    """Record the size of every call of the prior's log density."""
    density, sizes = prior.logpdf_func, []

    def logpdf(x):
        sizes.append(np.size(x))
        return density(x)

    prior.logpdf_func = logpdf
    return sizes


def test_a_point_is_compared_once():
    sizes = _counted(prior := _mixture(4.0, 3.0))
    first = expectationDeriv(2.0, prior, -1.0)
    asked_first = sum(sizes)
    sizes.clear()

    assert expectationDeriv(2.0, prior, -1.0) == first
    assert 0 < sum(sizes) < 0.6 * asked_first


@pytest.mark.parametrize("name", sorted(PRIOR_PARAMS))
def test_a_registry_prior_is_not_compared(name):
    prior = registry_prior(name)
    prior.cgf = lambda t_val: t_val + 1.0  # Wrong everywhere.

    assert np.isfinite(expectationDeriv(1.0, prior, -1.0)[0])


def test_an_update_in_stages_agrees_with_all_the_data():
    """The MGF of a posterior is this same integral, so its prior is compared."""
    first = MGFDerivative(_mixture(4.0, 3.0), [1], likelihood="poisson")
    both = MGFDerivative(_mixture(4.0, 3.0), [1, 2], likelihood="poisson")

    staged = first.evidence() + first.update([2]).evidence()
    assert staged == pytest.approx(both.evidence(), abs=1e-11)


# ==========================================================================
# Correct priors whose MGF is hard to evaluate
# ==========================================================================
def _half_normal():
    """Its MGF cancels at a moderate negative `t`."""
    return MGFPrior(
        mgf_sym=sp.exp(t**2 / 2) * (1 + sp.erf(t / sp.sqrt(2))),
        pdf_sym=sp.sqrt(2 / sp.pi) * sp.exp(-(theta**2) / 2),
        support=(0, np.inf),
    ).as_MGFPrior()


@pytest.mark.parametrize(
    "rates", [np.arange(41.0), np.linspace(7.5, 9.0, 151)], ids=["wide", "worst"]
)
def test_an_mgf_that_cancels_does_not_refuse_the_density(rates):
    """Near ``t = -8.2`` the formula is a few units of the last place of 1."""
    # Integrating by parts, E[theta^2 e^{-r theta}] is sqrt(2 / pi) times
    # ((1 + r^2) F - r f) / f, with the normal tail F and density f at r.
    prior = _half_normal()
    for rate in rates:
        with mp.workdps(40):
            r = mp.mpf(float(rate))
            tail, density = mp.erfc(r / mp.sqrt(2)) / 2, mp.npdf(r)
            exact = ((1 + r**2) * tail - r * density) / density * mp.sqrt(2 / mp.pi)
        value, _ = expectationDeriv(2.0, prior, -float(rate))
        assert value == pytest.approx(float(mp.log(exact)), abs=1e-9)


@pytest.mark.parametrize("name", ["gamma", "uniform", "pareto"])
def test_the_registry_formulas_are_accepted_as_a_hand_built_prior(name):
    """The uniform one is a difference of exponentials over `t`."""
    declared = registry_prior(name)
    prior = MGFPrior(
        mgf_sym=declared.mgf_sym, pdf_sym=declared.pdf_sym, support=declared.support
    ).as_MGFPrior()
    for point in -np.geomspace(1e-17, 1e3, 81):
        value, _ = expectationDeriv(1.0, prior, point)
        assert value == pytest.approx(
            expectationDeriv(1.0, declared, point)[0], abs=1e-11
        )


def _raising(x, xp):
    raise KeyError("no value here")


def _warning(x, xp):
    warnings.warn("slow to converge", RuntimeWarning, stacklevel=2)
    return 1.0 / (1.0 - x)


@pytest.mark.parametrize("mgf", [_raising, _warning, lambda x, xp: None])
def test_an_mgf_without_a_value_does_not_stop_the_default_method(mgf):
    prior = MGFPrior(mgf_backend=mgf, pdf_backend=lambda x, xp: xp.exp(-x))

    # E[theta e^{-theta}] under a standard exponential.
    value, _ = expectationDeriv(1.0, prior.as_MGFPrior(), -1.0)
    assert value == pytest.approx(-2.0 * math.log(2.0), abs=1e-12)


def test_a_function_that_sympy_cannot_compile_does_not_stop_it():
    prior = MGFPrior(
        mgf_sym=sp.Function("M")(t), pdf_sym=sp.exp(-theta), support=(0, np.inf)
    ).as_MGFPrior()
    value, _ = expectationDeriv(1.0, prior, -1.0)
    assert value == pytest.approx(-2.0 * math.log(2.0), abs=1e-12)


@pytest.mark.parametrize("tol", [1e-10, 1e-6, 1e-4, 1e-2])
def test_the_comparison_allows_for_the_tolerance(tol):
    """A Laplace density has a kink, which a loose tolerance does not resolve."""
    mass = 1.0 - 0.5 * math.exp(-3.0)

    def mgf(x, xp):
        below = (xp.exp(3.0 * x) - math.exp(-3.0)) / (1.0 + x)
        return 0.5 * (below + xp.exp(3.0 * x) / (1.0 - x)) / mass

    prior = MGFPrior(
        mgf_backend=mgf,
        pdf_backend=lambda x, xp: 0.5 * xp.exp(-xp.abs(x - 3.0)) / mass,
    ).as_MGFPrior()
    assert np.isfinite(expectationDeriv(2.0, prior, -0.5, tol=tol)[0])


def test_a_small_error_in_the_mgf_is_reported():
    prior = MGFPrior(
        mgf_backend=lambda x, xp: 1.000001 / (1.0 - x),
        pdf_backend=lambda x, xp: xp.exp(-x),
    ).as_MGFPrior()
    with pytest.raises(ValueError, match="disagree at t = 0"):
        expectationDeriv(1.0, prior, -1.0)


def test_both_ends_of_a_request_are_compared():
    """Right for `t` up to 0.2, and wrong above."""

    def mgf(x, xp):
        return xp.where(x > 0.2, 1.1, 1.0) / (1.0 - x)

    prior = MGFPrior(
        mgf_backend=mgf, pdf_backend=lambda x, xp: xp.exp(-x), mgf_finite_below=1.0
    ).as_MGFPrior()
    assert np.all(np.isfinite(expectationDeriv(1.0, prior, [-2.0, 0.1])[0]))
    with pytest.raises(ValueError, match=r"disagree at t = 0\.5"):
        expectationDeriv(1.0, prior, [-2.0, 0.5, 0.1])


def test_an_update_compares_the_prior_at_the_new_point():
    """A mode near 0 with weight 1e-12 matters once many counts of 0 are seen."""
    weight = 1e-12

    def pdf(x, xp):
        narrow = stats.gamma.pdf(x, 1e7, scale=0.01 / 1e7)
        return (1 - weight) * stats.gamma.pdf(x, 5.0, scale=2.0) + weight * narrow

    def mgf(x, xp):
        narrow = xp.exp(-1e7 * xp.log1p(-x * 0.01 / 1e7))
        return (1 - weight) * (1.0 - 2.0 * x) ** -5.0 + weight * narrow

    prior = MGFPrior(mgf_backend=mgf, pdf_backend=pdf).as_MGFPrior()
    first = MGFDerivative(prior, [0], likelihood="poisson")
    with pytest.raises(ValueError, match="disagree at t = -401"):
        first.update([0] * 400)


def test_an_empty_request_is_empty():
    assert expectationDeriv(1.0, _half_normal(), np.array([]))[0].size == 0


@pytest.mark.parametrize("share", [1e-4, 1e-6])
def test_the_limit_does_not_grow_with_log_m(share):
    """A missed mode is that share of ``M(-2)``, where ``log M`` is -336."""
    shape, mean = 1e3, 200.0
    log_m = -shape * math.log1p(2.0 * mean / shape)
    at = mean / (1.0 + 2.0 * mean / shape)
    log_weight = math.log(share) + log_m + 2.0 * at

    def mgf(x, xp):
        narrow = log_weight - 1e9 * xp.log1p(-x * at / 1e9)
        return xp.exp(xp.logaddexp(-shape * xp.log1p(-x * mean / shape), narrow))

    def pdf(x, xp):
        narrow = math.exp(log_weight) * stats.gamma.pdf(x, 1e9, scale=at / 1e9)
        return stats.gamma.pdf(x, shape, scale=mean / shape) + narrow

    prior = MGFPrior(mgf_backend=mgf, pdf_backend=pdf).as_MGFPrior()
    with pytest.raises(ValueError, match="disagree at t = -2"):
        expectationDeriv(0.0, prior, -2.0)


def test_a_loose_request_does_not_excuse_a_strict_one():
    prior = MGFPrior(
        mgf_backend=lambda x, xp: 1.0 / (1.0 - x),
        pdf_backend=lambda x, xp: 1.004 * xp.exp(-x),
    ).as_MGFPrior()
    assert np.isfinite(expectationDeriv(1.0, prior, -1.0, tol=1e-2)[0])
    with pytest.raises(ValueError, match="disagree"):
        expectationDeriv(1.0, prior, -1.0)
