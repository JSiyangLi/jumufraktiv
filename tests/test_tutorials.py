"""The tutorials of the documentation: their numbers and the statements in their text.

The documentation build runs every tutorial, so it already shows that the code works.
These tests compare what the tutorials compute with closed forms and quadrature written
out here, and check the statements that the text makes about the results.
"""

import os
import pathlib
import re
import sys
import types
import urllib.error

import mpmath
import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import gammaln, logsumexp

TUTORIALS = pathlib.Path(__file__).resolve().parent.parent / "docs" / "tutorials"


def run(name, monkeypatch):
    """Run a tutorial without a display and return its variables."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    # `show` warns under Agg on a machine with a display, and warnings are errors.
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    # The test suite does not install IPython, and Matplotlib inspects a stand-in for
    # it, so the import goes and the tutorial gets a `display` that does nothing.
    source = (TUTORIALS / f"{name}.py").read_text(encoding="utf-8")
    source = source.replace("from IPython.display import display\n", "")
    monkeypatch.chdir(TUTORIALS)
    variables = {"__name__": name, "display": lambda _: None}
    try:
        exec(compile(source, f"{name}.py", "exec"), variables)
    except urllib.error.URLError as error:
        # Three tutorials download their data. A missing file fails the test, and so
        # does any failed download under CI. A machine without a network skips the test.
        if isinstance(error, urllib.error.HTTPError) or "CI" in os.environ:
            raise
        pytest.skip(f"{name} could not download its data: {error.reason}")
    finally:
        matplotlib.pyplot.close("all")
    return types.SimpleNamespace(**variables)


@pytest.mark.parametrize("path", sorted(TUTORIALS.glob("*.py")), ids=lambda p: p.stem)
def test_every_tutorial_is_listed_on_the_examples_page(path):
    listing = (TUTORIALS.parent / "examples.rst").read_text(encoding="utf-8")
    assert re.search(rf"^   tutorials/{path.stem}$", listing, re.M)


def test_pump_failure(monkeypatch):
    page = run("pump_failure", monkeypatch)
    a, b = 0.82, 1.26
    t, y = page.hours, page.failures

    # One rate: Gamma(a + 75, b + 350.032).
    exact = stats.gamma(a + y.sum(), scale=1.0 / (b + t.sum()))
    assert page.mean == pytest.approx(exact.mean(), rel=1e-10)
    assert page.sd == pytest.approx(exact.std(), rel=1e-10)
    assert [page.low, page.high] == pytest.approx(exact.ppf([0.025, 0.975]), rel=1e-8)
    assert page.above == pytest.approx(exact.sf(0.25), rel=1e-8)

    # A rate per pump: negative binomial counts. The prior maximizes their probability.
    def log_probability(a, b):
        return stats.nbinom.logpmf(y, a, b / (b + t)).sum()

    separate = log_probability(a, b)
    assert page.log_evidence_separate == pytest.approx(separate, rel=1e-12)
    for other in [(a - 0.02, b), (a + 0.02, b), (a, b - 0.04), (a, b + 0.04)]:
        assert log_probability(*other) < separate

    # The predictive interval of each pump, and the two stages.
    rate = b + t.sum()
    exact_band = stats.nbinom.ppf(
        [[0.025], [0.975]], a + y.sum(), rate / (rate + t)
    )  # fmt: skip
    np.testing.assert_array_equal(page.band, exact_band.T)
    assert page.first.evidence() + page.second.evidence() == pytest.approx(
        page.posterior.evidence(), abs=1e-9
    )

    # The Pareto prior, by quadrature.
    def integrand(theta):
        prior = 0.5 * 0.01**0.5 * theta**-1.5
        return prior * np.exp(stats.poisson.logpmf(y, theta * t).sum() + 82.0)

    value = integrate.quad(integrand, 0.01, 2.0, points=[0.21], epsabs=0)[0]
    log_evidence = np.log(value) - 82.0
    assert page.pareto_posterior.evidence() == pytest.approx(log_evidence, abs=1e-7)

    # The posterior of each rate.
    exact = stats.gamma((a + y)[:, None], scale=1.0 / (b + t)[:, None])
    np.testing.assert_allclose(page.means, exact.mean()[:, 0], rtol=1e-10)
    np.testing.assert_allclose(page.intervals, exact.ppf([0.025, 0.975]), rtol=1e-8)
    single = page.intervals[[1, 6, 7]]
    np.testing.assert_allclose(single[:, 1] / single[:, 0], 28, atol=0.5)

    # Statements in the text.
    assert list(page.outside) == [1, 3, 4, 6, 9, 10]
    assert page.log_evidence_separate - page.posterior.evidence() == pytest.approx(
        49.4, abs=0.05
    )
    best = stats.poisson.logpmf(y, t * y.sum() / t.sum()).sum()
    assert best == pytest.approx(-79.0, abs=0.05)
    pooled = y[6:].sum() / t[6:].sum() / (y[:4].sum() / t[:4].sum())
    assert pooled > 20


def log_gamma_mixture(y, shape, mean, group, xi):
    """Log evidence of gamma data whose groups share a Gamma(xi + 1, xi) factor."""
    rate = shape / mean
    groups = group[:, None] == np.unique(group)
    order, point = shape * groups.sum(axis=0), (rate * y) @ groups
    constant = shape * np.log(rate) + (shape - 1) * np.log(y) - gammaln(shape)
    log_integral = (
        (xi + 1) * np.log(xi)
        - gammaln(xi + 1)
        + gammaln(xi + 1 + order)
        - (xi + 1 + order) * np.log(xi + point)
    )
    return constant.sum() + log_integral.sum()


def standard_errors(function, x, step=2e-3):
    """From the curvature of a log likelihood, by differences of its gradient."""

    def gradient(x):
        shift = step * np.eye(x.size)
        return np.array(
            [(function(x + u) - function(x - u)) / (2 * step) for u in shift]
        )

    shift = step * np.eye(x.size)
    hessian = [(gradient(x + u) - gradient(x - u)) / (2 * step) for u in shift]
    return np.sqrt(np.diag(np.linalg.inv(-np.array(hessian))))


@pytest.mark.slow
def test_cake_baking(monkeypatch):
    page = run("cake_baking", monkeypatch)
    y = page.angles
    assert y.shape == (45, 6)
    recipe, temperature = np.divmod(np.arange(270), 90)[0], np.arange(270) % 6
    assert "".join(page.recipe[::15]) == "ABC"
    fixed = np.column_stack(
        [np.ones(270), recipe == 1, recipe == 2, temperature - 2.5]
    )  # fmt: skip
    np.testing.assert_array_equal(page.fixed, fixed)
    # Means at 185, 195, 215 and 225 degrees in Cook's thesis. Its totals differ from
    # this table by half a degree in 45 cakes, and it prints two decimals.
    printed = [29.97, 31.41, 35.86, 35.37]
    allowed = 0.5 / 45 + 0.005 + 1e-9
    np.testing.assert_allclose(y.mean(axis=0)[[1, 2, 4, 5]], printed, 0, allowed)

    # Both models at their estimates: the evidence, the standard errors, and a maximum.
    y = y.ravel()
    batch, rounds = np.repeat(np.arange(45), 6), np.tile(np.repeat(np.arange(15), 6), 3)
    for group, estimate, error, log_evidence in [
        (batch, page.estimate, page.error, page.log_evidence),
        (rounds, page.round_estimate, page.round_error, page.round_log_evidence),
    ]:

        def exact(p, group=group):
            shape, xi = np.exp(p[-2:])
            return log_gamma_mixture(y, shape, np.exp(page.fixed @ p[:4]), group, xi)

        assert log_evidence == pytest.approx(exact(estimate), abs=1e-8)
        np.testing.assert_allclose(error, standard_errors(exact, estimate), rtol=1e-3)
        for step in 0.2 * np.diag(error):
            assert exact(estimate + step) < log_evidence
            assert exact(estimate - step) < log_evidence

    # E[1 / Theta] of a gamma posterior is rate / (shape - 1).
    alpha, xi = np.exp(page.estimate[-2:])
    ratio = y / np.exp(page.fixed @ page.estimate[:4])
    point = alpha * ratio.reshape(45, 6).sum(axis=1)
    exact = (xi + point) / (xi + 6 * alpha)
    np.testing.assert_allclose(page.multiplier, exact, rtol=1e-9)
    tails = stats.gamma.ppf(
        [[0.975], [0.025]], xi + 1 + 6 * alpha, scale=1 / (xi + point)
    )
    np.testing.assert_allclose(page.interval, 1 / tails.T, rtol=1e-8)

    # The inverse Gaussian alternative, by quadrature over the factor of each round.
    lam = np.exp(page.other[-1])
    shape = np.exp(page.other[-2])
    scale = np.exp(page.fixed @ page.other[:4]) / shape
    prior = stats.invgauss(1.0 / (lam - 1.0), scale=lam)
    theta = np.linspace(0.2, 3.5, 20_001)
    total = 0.0
    for g in range(15):
        rows = rounds == g
        terms = stats.gamma.logpdf(
            y[rows, None], shape, scale=scale[rows, None] / theta
        )
        total += logsumexp(prior.logpdf(theta) + terms.sum(axis=0))
    total += 15 * np.log(theta[1] - theta[0])
    assert page.other_log_evidence == pytest.approx(total, abs=1e-6)

    # The prediction for round 1: a ratio of two gamma integrals.
    shape, xi = np.exp(page.round_estimate[-2:])
    ratio = y / np.exp(page.fixed @ page.round_estimate[:4])
    order, point = xi + 1 + 18 * shape, xi + shape * ratio[rounds == 0].sum()
    predictive = stats.betaprime(shape, order, scale=point / page.scale)
    np.testing.assert_allclose(page.known, predictive.pdf(page.grid), rtol=1e-8)
    predictive = stats.betaprime(shape, xi + 1, scale=xi / page.scale)
    np.testing.assert_allclose(page.new, predictive.pdf(page.grid), rtol=1e-8)

    # Statements in the text.
    assert page.log_evidence - page.naive_log_likelihood == pytest.approx(85, abs=0.5)
    assert page.error[1] / page.naive_error[1] == pytest.approx(2.0, abs=0.1)
    assert page.error[3] < page.naive_error[3]
    assert page.round_log_evidence - page.log_evidence == pytest.approx(10.84, abs=0.02)
    assert page.error[1] / page.round_error[1] == pytest.approx(3.0, abs=0.1)
    multiplier = page.multiplier.reshape(3, 15)
    assert np.all(multiplier[:, :3] > 1.1)
    assert np.all(multiplier[:, [6, 7]] < 0.95)
    logs = np.log(y).reshape(3, 15, 6).mean(axis=2)
    paired = [stats.ttest_rel(logs[other], logs[0]).statistic for other in (1, 2)]
    assert paired == pytest.approx([-1.67, -1.50], abs=0.01)
    assert page.difference.mean() / page.paired_error == pytest.approx(paired[1])
    raw = np.corrcoef(exact.reshape(3, 15))[np.triu_indices(3, 1)]
    np.testing.assert_allclose(page.pairs, raw)
    assert page.round_log_evidence - page.other_log_evidence == pytest.approx(
        0.5, abs=0.05
    )
    assert round(page.round_estimate[3], 4) == round(page.other[3], 4)


@pytest.mark.slow
def test_ship_damage(monkeypatch):
    page = run("ship_damage", monkeypatch)
    y, x, service = page.y, page.x, page.service
    assert (y.sum(), page.ships["service_months"].sum()) == (356, 163_574)

    # The evidence at fixed parameters, by quadrature over each cohort factor.
    rng = np.random.default_rng(5)
    beta, sigma = 0.3 * rng.normal(size=9), 0.6
    expected = service * np.exp(x @ beta)
    prior = stats.invgauss(sigma**2, scale=1.0 / sigma**2)
    log_theta = np.linspace(-9.0, 5.0, 40_001)
    theta = np.exp(log_theta)
    total = 0.0
    for g in range(20):
        rows = page.cohort == g
        terms = stats.poisson.logpmf(y[rows, None], expected[rows, None] * theta)
        log_density = terms.sum(axis=0) + prior.logpdf(theta) + log_theta
        total += logsumexp(log_density) + np.log(log_theta[1] - log_theta[0])
    assert page.build(beta, sigma).evidence() == pytest.approx(total, abs=1e-7)
    arrays = page.log_likelihood(beta[None], np.array([sigma]))
    assert arrays[0] == pytest.approx(total, abs=1e-7)

    # The published estimates of McCullagh and Nelder, as Lawless (1987) prints them,
    # maximize the Poisson likelihood of the data.
    published = [-0.54, -0.69, -0.08, 0.33, 0.70, 0.82, 0.45, 0.38]
    beta = np.zeros(9)
    for _ in range(25):
        fitted = service * np.exp(x @ beta)
        beta += np.linalg.solve(x.T @ (fitted[:, None] * x), x.T @ (y - fitted))
    np.testing.assert_allclose(beta[1:], published, atol=0.006)

    # Statements in the text.
    assert min(page.size_poisson, page.size_cohorts) > 5000
    assert page.evidence_cohorts - page.evidence_poisson == pytest.approx(0.8, abs=0.1)
    for kind in "BC":
        assert page.rates.loc[("Poisson", kind), "high"] < 1.0
        assert page.rates.loc[("cohorts", kind), "high"] > 1.0
    below = page.rates["P(below A)"]
    assert below.loc[("Poisson", ["B", "C"])].to_numpy() == pytest.approx(
        [0.998, 0.985], abs=0.005
    )
    assert below.loc[("cohorts", ["B", "C", "E"])].to_numpy() == pytest.approx(
        [0.90, 0.93, 0.13], abs=0.03
    )
    highest = np.argsort(page.multipliers.mean(axis=1))[-2:]
    assert set(page.cohort_names[highest]) == {"D 1970-74", "E 1965-69"}
    low, high = np.quantile(page.multipliers, [0.025, 0.975], axis=1)
    assert np.all((low < 1.0) & (high > 1.0))
    exceed = [np.mean(new > old) for old, new in page.checks.values()]
    assert exceed == pytest.approx([0.075, 0.45], abs=0.03)


def test_coal_mining(monkeypatch):
    page = run("coal_mining", monkeypatch)
    y, years = page.y, page.years
    assert (y.size, y.sum()) == (112, 191)
    T = y.size

    # The reference: the log integral of rate**(count + extra) * exp(-length * rate)
    # against a prior density, for periods of years from index start up to stop. It is a
    # trapezoidal rule in the logarithm of the rate. Each density is written out here.
    total = np.r_[0, np.cumsum(y)]
    log_factorials = gammaln(y + 1).sum()
    step = 0.05
    log_rate = np.arange(-32.0, 5.0, step)
    rate = np.exp(log_rate)

    def log_density(name, mean):
        x = rate / mean
        return {
            "gamma": -x,
            "inverse Gaussian": -0.5 * np.log(2 * np.pi * x**3)
            - (x - 1) ** 2 / (2 * x),
            "beta-prime": np.log(2) - 3 * np.log1p(x),
        }[name] - np.log(mean)

    def periods(log_prior, start, stop, extra=0):
        start, stop = np.broadcast_arrays(start, stop)
        power = (total[stop] - total[start] + extra + 1)[..., None]
        log_integrand = log_prior + power * log_rate - (stop - start)[..., None] * rate
        return logsumexp(log_integrand, axis=-1) + np.log(step)

    tau = np.arange(1, T)
    i, j = np.triu_indices(T - 1, 1)
    assert i.size == 6105
    names = ["gamma", "inverse Gaussian", "beta-prime"]
    table = page.comparison
    assert list(table.index) == [(m, name) for m in (0.1, 1.0, 10.0) for name in names]
    for mean, name in table.index:
        prior = log_density(name, mean)
        before, after = periods(prior, 0, tau), periods(prior, tau, T)
        one = before + after
        two = before[i] + periods(prior, tau[i], tau[j]) + after[j]
        weights = np.exp(one - logsumexp(one))
        one_average = logsumexp(one) - np.log(111)
        two_average = logsumexp(two) - np.log(6105)
        expected = {
            "probable year": years[one.argmax()],
            "rate before": weights @ np.exp(periods(prior, 0, tau, extra=1) - before),
            "rate after": weights @ np.exp(periods(prior, tau, T, extra=1) - after),
            "log BF, one vs none": one_average - periods(prior, 0, T),
            "log BF, two vs one": two_average - one_average,
        }
        assert dict(table.loc[(mean, name)]) == pytest.approx(expected, rel=1e-9)
        if mean == 1.0:
            np.testing.assert_allclose(
                page.log_evidence[name], one - log_factorials, atol=1e-9
            )
            np.testing.assert_allclose(page.probability[name], weights, atol=1e-11)
            quantiles = np.searchsorted(np.cumsum(weights), [0.5, 0.025, 0.975])
            assert list(page.change.loc[name]) == pytest.approx(
                [expected["probable year"], weights.max(), *years[quantiles]]
            )

    # Closed forms, which also check the quadrature: the Gamma(1, 1) integral
    # A! / (1 + B)^(1 + A), and 2 A! U(1 + A, A - 1, B) for the beta-prime prior.
    def gamma_period(counts, exposure=None):
        a, b = sum(counts), len(counts) if exposure is None else exposure
        return gammaln(1 + a) - (1 + a) * np.log(1 + b)

    def beta_prime_period(counts):
        a = int(sum(counts))
        value = 2 * mpmath.factorial(a) * mpmath.hyperu(1 + a, a - 1, len(counts))
        return float(mpmath.log(value))

    exact = np.array([gamma_period(y[:k]) + gamma_period(y[k:]) for k in range(1, T)])
    np.testing.assert_allclose(
        page.log_evidence["gamma"], exact - log_factorials, atol=1e-10
    )
    for k in (1, 20, 41, 111):
        assert page.log_evidence.loc[years[k - 1], "beta-prime"] == pytest.approx(
            beta_prime_period(y[:k]) + beta_prime_period(y[k:]) - log_factorials,
            abs=1e-10,
        )
    # Statements in the text: the medians, from log 2 and sqrt(2) - 1, and the factor of
    # two between two evidences.
    assert [round(x, 2) for x in (np.log(2), np.sqrt(2) - 1)] == [0.69, 0.41]
    at_1891 = page.log_evidence.loc[1891]
    assert np.exp(at_1891["gamma"] - at_1891["beta-prime"]) == pytest.approx(2, abs=0.3)
    posterior = np.exp(exact - logsumexp(exact))
    np.testing.assert_allclose(page.probability.sum(), 1.0, atol=1e-12)

    # The mean rate and the predictive probabilities, from the gamma posteriors.
    def by_year(function):
        values = np.array(
            [
                [function(y[:k] if i < k else y[k:]) for k in range(1, T)]
                for i in (19, 40, 79)
            ]
        )
        return values @ posterior

    mean = by_year(lambda c: (1 + sum(c)) / (1 + len(c)))
    np.testing.assert_allclose(page.expected[[19, 40, 79]], mean, rtol=1e-10)
    for k in page.counts:
        probability = by_year(
            lambda c, k=k: stats.nbinom.pmf(k, 1 + sum(c), (1 + len(c)) / (2 + len(c)))
        )
        np.testing.assert_allclose(
            page.predictive[k, [19, 40, 79]], probability, rtol=1e-9
        )

    # The draws of the rates, against their exact posterior means.
    k, first = np.arange(1, T), np.cumsum(y)[:-1]
    before, after = (1 + first) / (1 + k), (1 + 191 - first) / (1 + T - k)
    assert page.rate_before.mean() == pytest.approx(posterior @ before, abs=0.02)
    assert page.rate_after.mean() == pytest.approx(posterior @ after, abs=0.01)
    ratio = page.rates.loc["after / before", "median"]
    assert ratio == pytest.approx(0.30, abs=0.01)

    # Statements in the text about the three priors with mean one.
    at_ten = {name: prior.pdf_func(10.0) for name, prior in page.priors.items()}
    ratios = [at_ten["beta-prime"] / at_ten[name] for name in names[:2]]
    assert ratios == pytest.approx([33, 7], abs=0.5)
    assert np.all(page.change["most probable"] == 1891)
    assert np.all(page.change["its probability"].between(0.24, 0.25))
    assert np.all(page.change["95% low"] == 1886)
    assert np.all(page.change["95% high"] == 1896)
    in_interval = page.probability.loc[1886:1896].sum()
    np.testing.assert_allclose(in_interval, 0.98, atol=0.005)
    assert page.rate_before.mean() / page.rate_after.mean() == pytest.approx(
        3.3, abs=0.3
    )

    # Statements in the text about the other means.
    assert np.all(table["probable year"] == 1891)
    assert np.all(table["log BF, one vs none"] > 13)
    assert y[years <= 1891].mean() == pytest.approx(3.1, abs=0.05)
    assert table.loc[(0.1, "gamma"), "rate before"] == pytest.approx(2.5, abs=0.05)
    assert table.loc[(0.1, "beta-prime"), "rate before"] == pytest.approx(3.1, abs=0.05)
    second_change = np.exp(table["log BF, two vs one"])
    assert np.all(second_change.loc[1.0].between(4.0, 5.5))
    others = second_change.drop(1.0)
    assert others.min() == pytest.approx(0.2, abs=0.05)
    assert others.max() == pytest.approx(1.7, abs=0.05)
    assert years[page.best] == 1947
    assert page.second_high - page.second_low == 62
    assert years[page.best + 1 :].size == 15
    assert y[years > 1947].sum() == 4
    assert 15 * np.median(page.rate_after) == pytest.approx(14, abs=0.6)

    # The scatter of Poisson counts explains the difference from the predictions.
    for year, period in [(1870, years < 1886), (1930, years > 1896)]:
        predicted = page.predictive[:, years == year][:, 0]
        observed = np.bincount(y[period], minlength=9) / period.sum()
        rng = np.random.default_rng(1)
        simulated = rng.multinomial(period.sum(), predicted / predicted.sum(), 4000)
        distance = np.sum((simulated / period.sum() - predicted) ** 2, axis=1)
        assert np.mean(distance > np.sum((observed - predicted) ** 2)) > 0.1

    # Counting 1851 and 1962 as the parts of a year that were observed.
    exposure = np.ones(T)
    exposure[[0, -1]] = 1 - page.dates[0] % 1, 81 / 365
    partial = np.array(
        [
            gamma_period(y[:k], exposure=exposure[:k].sum())
            + gamma_period(y[k:], exposure=exposure[k:].sum())
            for k in range(1, T)
        ]
    )
    partial = np.exp(partial - logsumexp(partial))
    assert 0.5 * np.abs(partial - posterior).sum() == pytest.approx(0.015, abs=0.001)
    assert years[partial.argmax()] == 1891


#: Slopes and log10 fluxes near the medians of the fitted population.
FITTED = np.array([0.82, 1.70, -5.90, -4.81])


class SamplerAtFixedValues:
    """Stands in for dynesty, which the test suite does not install."""

    def __init__(self, likelihood, prior, ndim, **options):
        assert np.isfinite(likelihood(prior(np.full(ndim, 0.5))))
        self.results = self
        self.logz, self.logzerr = np.zeros(1), np.zeros(1)

    def run_nested(self, **options):
        pass

    def samples_equal(self, **options):
        return np.tile(FITTED, (1000, 1))


def flux_rule(slope1, slope2, minimum, break_):
    """Nodes, and weights times the broken power-law density, in panels of log flux."""
    node, weight = np.polynomial.legendre.leggauss(20)
    log_minimum, log_break = np.log(minimum), np.log(break_)
    edges = np.r_[
        np.linspace(log_minimum, log_break, 41),
        np.linspace(log_break, log_break + 30.0 / slope2, 121)[1:],
    ]
    half = np.diff(edges)[:, None] / 2
    log_flux = (edges[:-1, None] + half * (node + 1)).ravel()
    flux = np.exp(log_flux)
    density = np.where(
        flux < break_,
        slope1 * (flux / minimum) ** -slope1,
        slope2 * (break_ / minimum) ** -slope1 * (flux / break_) ** -slope2,
    )
    return flux, (half * weight).ravel() * density


@pytest.mark.slow
def test_xray_sources(monkeypatch):
    sampler = types.SimpleNamespace(NestedSampler=SamplerAtFixedValues)
    monkeypatch.setitem(sys.modules, "dynesty", sampler)
    page = run("xray_sources", monkeypatch)
    assert np.median(page.exposure) / 5e4 == pytest.approx(227, abs=0.5)
    assert page.background.sum() == pytest.approx(2182.08, abs=0.01)

    # The evidence of the isolated sources, by quadrature over each flux.
    trial = (0.8, 1.8, 1e-6, 5e-6)
    flux, weight = flux_rule(*trial)
    counts = page.y[:, None], page.d[:, None] + page.r[:, None] * flux
    total = np.log(stats.poisson.pmf(*counts) @ weight).sum()
    assert page.log_evidence(*trial) == pytest.approx(total, abs=1e-8)
    assert page.check == pytest.approx(total, abs=1e-6)
    for x in (flux[0], 5e-6):
        tail = weight[flux >= x].sum()
        assert page.fraction_brighter(np.array([x]), *trial) == pytest.approx(
            tail, rel=2e-3
        )

    # All the counts: the isolated sources and the blended pair.
    first, second = page.design[np.ix_(page.pair_segments, page.pair)].T
    mass = np.outer(weight, weight)
    for i, segment in enumerate(page.pair_segments):
        expected = (
            page.background[segment] + first[i] * flux[:, None] + second[i] * flux
        )
        mass *= stats.poisson.pmf(page.counts[segment], expected)
    everything = total + np.log(mass.sum())
    assert page.everything.evidence() == pytest.approx(everything, abs=1e-5)

    # The mean and the spread of each flux.
    fitted = np.r_[FITTED[:2], 10 ** FITTED[2:]]
    flux, weight = flux_rule(*fitted)
    mass = (
        stats.poisson.pmf(counts[0], page.d[:, None] + page.r[:, None] * flux) * weight
    )
    mass /= mass.sum(axis=1, keepdims=True)
    mean = mass @ flux
    np.testing.assert_allclose(page.mean, mean, rtol=1e-8)
    np.testing.assert_allclose(page.sd, np.sqrt(mass @ flux**2 - mean**2), rtol=1e-6)

    # The blended pair, by quadrature over both fluxes.
    rows, columns = page.pair_segments, page.pair
    first, second = page.design[np.ix_(rows, columns)].T
    mass = np.outer(weight, weight)
    for y, d, r1, r2 in zip(
        page.counts[rows], page.background[rows], first, second, strict=True
    ):
        mass *= stats.poisson.pmf(y, d + r1 * flux[:, None] + r2 * flux)
    mass /= mass.sum()
    one, two = mass.sum(axis=1), mass.sum(axis=0)
    means = one @ flux, two @ flux
    sds = [np.sqrt(m @ flux**2 - (m @ flux) ** 2) for m in (one, two)]
    assert [page.first_mean, page.second_mean] == pytest.approx(means, rel=1e-6)
    assert [page.first_sd, page.second_sd] == pytest.approx(sds, rel=1e-5)
    assert page.covariance == pytest.approx(
        flux @ mass @ flux - means[0] * means[1], rel=1e-5
    )

    # Statements in the text.
    assert np.array(sds) / means == pytest.approx([0.12, 0.16], abs=0.005)
    shift = page.mean / page.naive - 1.0
    bright = (page.naive > 2e-6) & (page.naive < 1e-5)
    assert np.all((shift[bright] < 0.0) & (shift[bright] > -0.11))
    assert np.all(page.naive[bright] - page.mean[bright] < 0.5 * page.sd[bright])
    assert np.all(shift[(page.naive > 0.0) & (page.naive < 1.5e-6)] > 0.0)
