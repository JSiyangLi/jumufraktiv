"""The inverse Gaussian prior against SciPy and textbook closed forms.

`test_closed_form_derivatives.py` compares its derivatives with mpmath.
"""

import math

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy import stats
from scipy.special import gammaln

from jumufraktiv import MGFDerivative, MGFPrior
from jumufraktiv.MGFdictionary.inverseGaussianMGF import (
    inverse_gaussian_cgf,
    inverse_gaussian_log_mgf_derivative,
    inverse_gaussian_logimgf,
)

MU, LAM = 1.25, 4.0
#: The edge of this prior's domain is exactly 1/2.
UNIT = {"mu": 1.0, "lam": 1.0}


def _prior():
    return MGFPrior.from_registry("inverse gaussian", {"mu": MU, "lam": LAM})


@pytest.mark.parametrize("order", [1, 2, 7, 60, 300, 100_000])
def test_whole_orders_match_the_finite_sum(order):
    """The n-th moment of IG(m, lam), Tweedie's sum of n terms.

    Order 300 is far past where the Bessel function of that order overflows for a
    small argument.
    """
    t_value = np.array([1.0, 0.0, -1e-6, -3.0, -300.0])
    root = np.sqrt(1 - 2 * MU**2 * t_value / LAM)
    j = np.arange(order)[:, None]
    log_terms = (
        gammaln(order + j)
        - gammaln(order - j)
        - gammaln(j + 1)
        + j * np.log(MU / (2 * LAM * root))
    )
    expected = (
        LAM / MU * (1 - root)
        + order * np.log(MU / root)
        + np.logaddexp.reduce(log_terms, axis=0)
    )

    got = inverse_gaussian_log_mgf_derivative(order, t_value, MU, LAM)

    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-12)


@pytest.mark.parametrize("order", [63.7, 64.0, 191.0, 1000.3])
def test_large_orders_match_the_bessel_function(order):
    """Either side of order 64, where the expansion replaces the recurrence."""
    for t_value in (0.9, -1.0, -1e4, -1e9):
        with mp.workdps(50):
            root = mp.sqrt(1 - 2 * mp.mpf(MU) ** 2 * mp.mpf(t_value) / LAM)
            z = LAM * root / MU
            expected = (
                mp.mpf(LAM) / MU * (1 - root)
                + order * mp.log(MU / root)
                + mp.log(mp.besselk(mp.mpf(order) - 0.5, z))
                - mp.log(mp.besselk(0.5, z))
            )

        got = inverse_gaussian_log_mgf_derivative(order, t_value, MU, LAM)

        assert got == pytest.approx(float(expected), rel=1e-14, abs=1e-12)


def test_all_four_arguments_broadcast():
    order = np.array([0.5, 3.0])
    t_value = np.array([[-1.0], [-2.0], [-3.0]])
    mu = np.array([1.0, 2.0])

    got = inverse_gaussian_log_mgf_derivative(order, t_value, mu, 4.0)

    assert got.shape == (3, 2)
    assert got[2, 1] == inverse_gaussian_log_mgf_derivative(3.0, -3.0, 2.0, 4.0)


def test_a_concentrated_prior_tends_to_a_point_mass():
    """As lam grows the prior closes in on mu, so D^a M(t) -> mu^a e^{mu t}.

    The Bessel argument is then around 1e14, past where SciPy returns NaN.
    """
    got = inverse_gaussian_log_mgf_derivative([2.0, 2.5], -1.0, MU, 1e14)

    np.testing.assert_allclose(got, np.array([2.0, 2.5]) * math.log(MU) - MU, rtol=1e-9)


def test_the_edge_of_the_domain():
    """M is finite at t = lam / (2 mu^2). The derivatives are refused, finite or not.

    The point next to the edge has too few digits to be told from it.
    """
    edge = LAM / (2 * MU**2)

    assert inverse_gaussian_log_mgf_derivative(0, edge, MU, LAM) == pytest.approx(
        LAM / MU
    )
    for order in (0.3, 1):
        for point in (edge, math.nextafter(edge, 0.0)):
            with pytest.raises(ValueError, match="infinite there for a >= 1/2"):
                inverse_gaussian_log_mgf_derivative(order, point, MU, LAM)


@pytest.mark.parametrize(("mu", "lam"), [(1e-150, 1e10), (1e150, 1e-9)])
def test_the_mean_at_an_extreme_scale(mu, lam):
    """``lam / mu^2`` leaves the range of float64."""
    got = inverse_gaussian_log_mgf_derivative(1, 0.0, mu, lam)
    assert got == pytest.approx(math.log(mu), rel=1e-14)


def test_the_edge_is_found_whatever_the_rounding():
    """`1 - 2 mu^2 t / lam` rounds to either side of zero there."""
    rng = np.random.default_rng(0)
    for mu, lam in np.exp(rng.uniform(-3, 3, (300, 2))):
        edge = lam / (2 * mu**2)
        assert inverse_gaussian_cgf(edge, mu, lam) == pytest.approx(lam / mu)
        assert inverse_gaussian_logimgf(edge, mu, lam, np.inf) == pytest.approx(
            lam / mu
        )
        with pytest.raises(ValueError, match="infinite there for a >= 1/2"):
            inverse_gaussian_log_mgf_derivative(1.5, edge, mu, lam)


@pytest.mark.parametrize("bad", [{"mu": 0.0, "lam": 1.0}, {"mu": 1.0, "lam": -1.0}])
def test_the_parameters_must_be_positive(bad):
    with pytest.raises(ValueError, match="greater than 0"):
        MGFPrior.from_registry("inverse gaussian", params=bad)


def test_the_density_is_scipys():
    x = np.array([1e-3, 0.4, 1.0, 9.0, 1e200])
    reference = stats.invgauss(MU / LAM, scale=LAM)

    np.testing.assert_allclose(
        _prior().logpdf_func(x[:-1]), reference.logpdf(x[:-1]), rtol=1e-12
    )
    assert np.isfinite(_prior().logpdf_func(x[-1]))
    assert _prior().pdf_func(-1.0) == 0.0


def test_the_jax_functions_agree_with_the_density():
    """Checked against SciPy's CDF of the tilted distribution, IG(mu/r, lam)."""
    prior = _prior()
    t_value, u_value = -0.7, np.array([0.2, 1.0, 5.0])
    root = math.sqrt(1 - 2 * MU**2 * t_value / LAM)
    log_mgf = LAM / MU * (1 - root)
    tilted = stats.invgauss(MU / root / LAM, scale=LAM)
    expected = log_mgf + tilted.logcdf(u_value)

    # Single precision, which is JAX's default.
    assert float(prior.cgf_jax(t_value)) == pytest.approx(log_mgf, rel=1e-5)
    np.testing.assert_allclose(
        prior.logimgf_jax(t_value, jnp.asarray(u_value)), expected, rtol=1e-4
    )
    np.testing.assert_allclose(prior.logimgf(t_value, u_value), expected, rtol=1e-12)
    assert prior.logimgf(t_value, np.inf) == pytest.approx(log_mgf, rel=1e-14)
    assert float(prior.logimgf_jax(t_value, np.inf)) == pytest.approx(log_mgf, rel=1e-5)


@pytest.fixture
def float64_jax():
    """Turn on JAX's 64-bit mode, and restore the setting afterwards."""
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


@pytest.mark.slow
def test_the_jax_functions_differentiate_correctly(float64_jax):
    """Against central differences, and the closed-form derivative, in float64."""
    prior = _prior()
    t_value, u_value = jnp.asarray(-0.7), jnp.asarray(1.5)
    check_grads(prior.cgf_jax, (t_value,), order=2, eps=1e-4)
    check_grads(prior.logimgf_jax, (t_value, u_value), order=2, eps=1e-4)
    # d log M / dt is the tilted mean.
    slope = float(jax.grad(prior.cgf_jax)(t_value))
    exact = prior.log_mgf_derivative(1, -0.7) - prior.log_mgf_derivative(0, -0.7)
    assert math.log(slope) == pytest.approx(exact, abs=1e-13)


def test_the_jax_derivative_is_not_finite_at_the_edge(float64_jax):
    """M' diverges there, so a finite slope would be a wrong one."""
    slope = jax.grad(MGFPrior.from_registry("inverse gaussian", UNIT).cgf_jax)
    assert not np.isfinite(slope(0.5))
    # d log M / dt = mu / r(t), at r^2 = 4.4e-16.
    assert slope(0.5 * (1 - 4.4e-16)) > 1e7


def test_the_poisson_posterior_is_generalised_inverse_gaussian():
    """theta^{a - 3/2} exp(-(b + lam/(2 mu^2)) theta - lam/(2 theta))."""
    post = MGFDerivative(_prior(), data=[3, 1, 4], likelihood="poisson", scale=0.5)
    chi, psi = LAM, 2 * 1.5 + LAM / MU**2
    exact = stats.geninvgauss(8 - 0.5, math.sqrt(chi * psi), scale=math.sqrt(chi / psi))

    assert post.post_raw_moment(1, log=False) == pytest.approx(exact.mean(), rel=1e-10)
    assert post.post_density(2.0) == pytest.approx(exact.logpdf(2.0), rel=1e-9)
    assert post.post_cdf(2.0, log=False) == pytest.approx(exact.cdf(2.0), rel=1e-8)
    assert post.post_quantile(0.9) == pytest.approx(exact.ppf(0.9), rel=1e-6)
