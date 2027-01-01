"""The tutorials of the documentation: their numbers and the statements in their text.

The documentation build runs every tutorial, so it already shows that the code works.
These tests compare what the tutorials compute with closed forms and quadrature written
out here, and check the statements that the text makes about the results.
"""

import itertools
import os
import pathlib
import re
import sys
import types
import urllib.error

import mpmath
import numpy as np
import pytest
from prior_references import PRIOR_REFERENCES
from scipy import integrate, special, stats
from scipy.special import gammaln, logsumexp

from jumufraktiv import MGFPrior, mgfDerivative
from jumufraktiv.registry import get_prior, list_priors

TUTORIALS = pathlib.Path(__file__).resolve().parent.parent / "docs" / "tutorials"


def run(name, monkeypatch):
    """Run a tutorial without a display and return its variables."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    # `show` warns under Agg on a machine with a display, and warnings are errors.
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    # The test suite does not install IPython, and Matplotlib inspects a stand-in for
    # it, so the import goes. The tutorial gets a `display` that does nothing, and a
    # `Markdown` that returns its text.
    source = (TUTORIALS / f"{name}.py").read_text(encoding="utf-8")
    source = re.sub(r"^from IPython\.display import .*\n", "", source, flags=re.M)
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
def test_every_tutorial_is_in_one_toctree(path):
    """The guides are in the sidebar's first part, and the others under Examples."""
    lists = [
        (TUTORIALS.parent / name).read_text(encoding="utf-8")
        for name in ("index.rst", "examples.rst")
    ]
    entry = re.compile(rf"^   tutorials/{path.stem}$", re.M)
    assert sum(len(entry.findall(text)) for text in lists) == 1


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


def panels(edges):
    """Gauss-Legendre nodes and weights in log(theta), on panels between the edges."""
    node, weight = np.polynomial.legendre.leggauss(20)
    logs = [
        np.linspace(a, b, int(8 * (b - a)) + 2) for a, b in itertools.pairwise(edges)
    ]
    ends = np.unique(np.concatenate(logs))
    half = np.diff(ends)[:, None] / 2
    log_theta = (ends[:-1, None] + half * (node + 1)).ravel()
    return np.exp(log_theta), (half * weight).ravel() * np.exp(log_theta)


def prior_mean(prior):
    """The mean and the total probability, by quadrature over the density."""
    lower, upper = prior.support
    inner = [lower if lower > 0 else 1e-25, *prior.breakpoints, min(upper, 1e40)]
    theta, weight = panels(np.log(inner))
    density = weight * np.exp(prior.logpdf_func(theta))
    return theta @ density, density.sum()


def evaluate(expression, params):
    """The value of a Python expression that one of the tables shows."""
    values = {key: np.array(v) if np.ndim(v) else v for key, v in params.items()}
    return eval(expression, {"special": special, **values})


def code(cell):
    """The expressions in code style in a cell of a table."""
    return re.findall(r"`([^`]+)`", cell)


GUIDE = (TUTORIALS / "choosing_prior.py").read_text(encoding="utf-8")


def guide_table(header):
    """The cells of each row of a table of the prior guide, by the prior's name."""
    lines = GUIDE[GUIDE.index(f"# | Prior | {header}") :].split("\n#\n")[0].splitlines()
    rows = [line.strip("#| ").split(" | ") for line in lines[2:]]
    assert len(rows) == len(list_priors())
    return {code(name)[0]: cells for name, *cells in rows}


def test_the_prior_guide_covers_every_prior():
    """A new prior needs a sentence in one group, and a row in both tables."""
    groups = GUIDE[GUIDE.index("## The priors by group") :]
    groups = groups[: groups.index("## What the tail does")]
    described = re.findall(r'^# - `"([^"]+)"` ', groups, re.M)
    assert sorted(described) == sorted(list_priors())
    assert "The package has sixteen priors" in GUIDE
    assert len(list_priors()) == 16
    improper = groups[groups.index("### Improper") :]
    for name, reference in PRIOR_REFERENCES.items():
        assert (f'"{name}"' not in improper) == reference.proper


@pytest.mark.parametrize("name", list_priors())
def test_the_tables_of_the_prior_guide(name):
    hyperparameters, support, moments, domain = guide_table("Hyperparameters")[name]
    reference = PRIOR_REFERENCES[name]
    assert set(code(hyperparameters)) == set(reference.params)
    words = {"every $t$": np.inf, "$t \\le 0$": 0.0, "$t < 0$": 0.0}
    bound = words.get(domain)
    if bound is None:
        bound = evaluate(code(domain)[0], reference.params)
    assert bound == pytest.approx(reference.mgf_finite_below, rel=1e-12)
    assert (domain == "$t < 0$") == (not reference.proper)

    params, declared, _ = reference.declared
    ends = re.fullmatch(r"(?:above (.+)|(.+) to (.+))", support).groups("inf")
    lower = ends[0] if ends[1] == "inf" else ends[1]
    values = {**params, "inf": np.inf}
    assert evaluate(lower.strip("`"), values) == declared[0]
    assert evaluate(ends[2].strip("`"), values) == declared[1]

    # A moment just below the stated order is finite, and just above it is not.
    prior = MGFPrior.from_registry(name, params)
    if moments.startswith("$q <$"):
        slope = np.diff(prior.logpdf_func(np.array([1e30, 1e31]))) / np.log(10.0)
        order = evaluate(code(moments)[0], params)
        assert slope[0] == pytest.approx(-order - 1, rel=1e-6)
    else:
        assert moments == ("all" if reference.proper else "none")

    formula, derivatives, _ = guide_table("$M(t)$")[name]
    spec = get_prior(name)(params)
    has_mgf = any(spec.get(key) for key in ("mgf", "cgf", "log_mgf_derivative"))
    assert formula == ("formula" if has_mgf else "integral")
    for shortcut in ("integer_derivative_shortcut", "fractional_derivative_shortcut"):
        assert derivatives == ("formula" if getattr(prior, shortcut) else "integral")


@pytest.mark.parametrize("shape, bound", [(0.7, 0.0), (1.0, 1 / 1.3), (1.7, np.inf)])
def test_what_the_prior_guide_says_about_the_weibull_prior(shape, bound):
    prior = MGFPrior.from_registry("weibull", {"shape": shape, "scale": 1.3})
    assert prior.mgf_finite_below == pytest.approx(bound)


@pytest.mark.parametrize(
    "name", [name for name, prior in PRIOR_REFERENCES.items() if prior.proper]
)
def test_the_mean_one_forms_of_the_prior_guide(name):
    """The last column of the second table gives every proper prior the mean 1."""
    form, _, condition = guide_table("$M(t)$")[name][-1].partition(", for ")
    assignments = dict(text.split(" = ") for text in code(form))
    reference = PRIOR_REFERENCES[name]
    for params in (reference.params, reference.declared[0]):
        prior = MGFPrior.from_registry(name, params)
        limited = np.isfinite(prior.max_finite_moment) or name == "uniform"
        assert bool(condition) == limited
        assert not limited or evaluate(code(condition)[0], params)
        mean, total = prior_mean(prior)
        assert total == pytest.approx(1.0, rel=1e-9)
        changed = {
            key: evaluate(text, {**params, "mean": mean})
            for key, text in assignments.items()
        }
        prior = MGFPrior.from_registry(name, {**params, **changed})
        assert prior_mean(prior) == pytest.approx((1.0, 1.0), rel=1e-9)


def poisson_posterior(y, exposure, log_density):
    """Log evidence, mean and distribution function of one rate, by quadrature."""
    theta, weight = panels([np.log(1e-12), np.log(1e3)])
    log_mass = np.log(weight) + log_density(theta)
    for count, e in zip(y, exposure, strict=True):
        log_mass = log_mass + stats.poisson.logpmf(count, e * theta)
    total = logsumexp(log_mass)
    mass = np.exp(log_mass - total)
    return total, mass @ theta, lambda x: mass[theta <= x].sum()


def test_choosing_prior(monkeypatch):
    page = run("choosing_prior", monkeypatch)
    sigma = np.sqrt(np.log(2))
    exact = {
        "truncated normal": stats.halfnorm(scale=np.sqrt(np.pi / 2)),
        "gamma": stats.expon(),
        "lognormal": stats.lognorm(sigma, scale=np.exp(-np.log(2) / 2)),
        "beta-prime": stats.betaprime(2, 2, scale=0.5),
    }
    # The first figure, and the sentences about it.
    assert list(page.priors) == list(exact)
    for name, density in exact.items():
        assert density.mean() == pytest.approx(1.0)
        shown = page.priors[name].pdf_func(page.theta)
        np.testing.assert_allclose(shown, density.pdf(page.theta), rtol=1e-9)
    assert exact["gamma"].std() == pytest.approx(1.0)
    assert exact["lognormal"].std() == pytest.approx(1.0)
    near = np.array([each.pdf(np.linspace(1 / 3, 3, 200)) for each in exact.values()])
    assert np.all(near.max(axis=0) < 3 * near.min(axis=0))
    at_ten = {name: density.pdf(10.0) for name, density in exact.items()}
    assert round(at_ten["beta-prime"] / at_ten["gamma"]) == 27
    assert at_ten["gamma"] / at_ten["truncated normal"] > 1e9

    # The second figure.
    for name, density in exact.items():
        means = [poisson_posterior([y], [1.0], density.logpdf)[1] for y in page.counts]
        np.testing.assert_allclose(page.posterior_mean[name], means, rtol=1e-9)
    means = page.posterior_mean
    np.testing.assert_allclose(means["gamma"], (page.counts + 1) / 2, rtol=1e-12)
    assert means["truncated normal"][30] == pytest.approx(6, abs=0.25)
    assert means["gamma"][30] < means["lognormal"][30] < means["beta-prime"][30]
    for y, allowed in [(30, 0.1), (300, 0.01)]:
        _, mean, _ = poisson_posterior([y], [1.0], exact["beta-prime"].logpdf)
        assert y - mean == pytest.approx(2, abs=allowed)

    # The small model: three priors with a density in SciPy.
    y, exposure = [4, 6, 5], [2.1, 2.4, 2.0]
    assert (page.cases, page.expected_cases) == (y, exposure)
    scale = page.shape["mu"] / page.truncated.params["mu"]
    densities = {
        "beta-prime": stats.betaprime(2, 3, scale=1.0),
        "lognormal": stats.lognorm(0.6, scale=np.exp(-0.18)),
        "truncated normal": stats.truncnorm(
            -1 / 0.6, np.inf, loc=1 / scale, scale=0.6 / scale
        ),
    }
    for name, density in densities.items():
        assert density.mean() == pytest.approx(1.0, rel=1e-9)
        log_evidence, mean, below = poisson_posterior(y, exposure, density.logpdf)
        result = page.summaries[name]
        assert result["log evidence"] == pytest.approx(log_evidence, abs=1e-8)
        assert result["posterior mean"] == pytest.approx(mean, rel=1e-8)
        interval = below(result["95% low"]), below(result["95% high"])
        assert interval == pytest.approx((0.025, 0.975), abs=5e-3)

    # The tempered stable prior, from the derivatives of its MGF.
    alpha, lam = mpmath.mpf(0.3), mpmath.mpf(2)
    with mpmath.workdps(40):
        delta = lam ** (1 - alpha) / alpha

        def mgf(t):
            return mpmath.exp(-delta * ((lam - t) ** alpha - lam**alpha))

        coefficients = mpmath.taylor(mgf, -6.5, 16)
        order_15, order_16 = (coefficients[k] * mpmath.factorial(k) for k in (15, 16))
    constant = np.sum(np.array(y) * np.log(exposure) - gammaln(np.array(y) + 1))
    result = page.summaries["tempered stable"]
    assert result["log evidence"] == pytest.approx(
        constant + float(mpmath.log(order_15)), abs=1e-9
    )
    assert result["posterior mean"] == pytest.approx(
        float(order_16 / order_15), rel=1e-9
    )
    for value, expected in [(1.0, 1.0), (2.0, 1.0 + 0.7 / 2)]:
        moment = mgfDerivative(value, page.tempered, t=0.0, log=False)
        assert moment == pytest.approx(expected, rel=1e-9)

    # Sentences about the four results.
    table = {key: [s[key] for s in page.summaries.values()] for key in result}
    assert sum(y) / sum(exposure) == pytest.approx(2.3, abs=0.01)
    assert min(table["posterior mean"]) > 1.0
    assert max(table["posterior mean"]) < 2.3
    smallest = min(page.summaries, key=lambda k: page.summaries[k]["posterior mean"])
    assert smallest == "truncated normal"
    assert min(table["95% low"]) > 1.0
    assert np.ptp(table["log evidence"]) < 0.25

    # The flat prior, whose posterior is Gamma(16, 6.5).
    flat = stats.gamma(16, scale=1 / 6.5)
    assert page.mean == pytest.approx(flat.mean(), rel=1e-12)
    assert [page.low, page.high] == pytest.approx(flat.ppf([0.025, 0.975]), rel=1e-8)
    assert page.refusal.startswith("Prior 'heaviside' is improper: ")


def test_what_the_prior_guide_says_about_shapes():
    """The sentences about the limits and the tails of the tempered stable prior."""

    def tempered(alpha, variance):
        lam = (1 - alpha) / variance
        params = {"alpha": alpha, "lam": lam, "delta": lam ** (1 - alpha) / alpha}
        return MGFPrior.from_registry("tempered stable", params)

    theta = np.array([0.3, 1.0, 3.0])
    gamma = stats.gamma(2, scale=0.5).pdf(theta)
    np.testing.assert_allclose(tempered(0.01, 0.5).pdf_func(theta), gamma, rtol=0.05)
    far = [
        tempered(alpha, 0.5).pdf_func(np.array([12.0]))[0] for alpha in (0.1, 0.5, 0.9)
    ]
    assert far[0] < far[1] < far[2]


def test_derivative_routes(monkeypatch):
    page = run("derivative_routes", monkeypatch)
    densities = {
        "gamma": stats.gamma(2, scale=0.5),
        "beta prime": stats.betaprime(2, 3),
        "lognormal": stats.lognorm(0.5, scale=np.exp(-0.125)),
    }
    for name, density in densities.items():
        assert density.mean() == pytest.approx(1.0)
        shown = page.priors[name].pdf_func(np.array([0.3, 2.0]))
        np.testing.assert_allclose(shown, density.pdf([0.3, 2.0]), rtol=1e-12)

    # What the properties and the routes say.
    assert page.available.loc[["gamma", "beta prime"]].to_numpy().all()
    assert not page.available.loc["lognormal"].to_numpy().any()
    assert list(page.routes.columns) == ["order 6", "order 4.5"]
    assert np.all(page.routes.loc[["gamma", "beta prime"]] == "analytic")
    assert np.all(page.routes.loc["lognormal"] == "expectation")
    assert page.formula(1, 0.0) == pytest.approx(0.0, abs=1e-14)
    exact = gammaln(4.5) + 2 * np.log(2) - 4.5 * np.log(5)
    assert page.formula(2.5, -3.0) == pytest.approx(exact, rel=1e-13)
    for text in ("'lognormal'", "closed form", "method='auto'"):
        assert text in page.refusal

    # The evidence of the gamma data, by quadrature.
    theta, weight = panels([np.log(1e-12), np.log(1e3)])
    log_mass = np.log(weight) + densities["beta prime"].logpdf(theta)
    for y in (0.8, 2.1, 1.4):
        log_mass = log_mass + stats.gamma.logpdf(y, 1.5, scale=1 / theta)
    for method, route in [("analytic", "analytic"), ("numeric", "expectation")]:
        posterior = page.fractional(page.beta_prime, method=method)
        assert posterior.derivative_route == route
        assert posterior.evidence() == pytest.approx(logsumexp(log_mass), abs=1e-9)

    # The reference of the figure, by quadrature, and the sentences about the errors.
    for name in ("gamma", "beta prime"):
        for order in (0.5, 12.5, 200.5):
            terms = np.log(weight) + densities[name].logpdf(theta)
            expected = logsumexp(terms + order * np.log(theta) - 3 * theta)
            assert page.reference(name, order, -3.0) == pytest.approx(
                expected, abs=1e-9
            )
        assert 540 < page.reference(name, 200.5, -3.0) < 640
        for method in ("analytic", "numeric"):
            assert np.all(page.errors[name, method] < 1e-11)
    assert np.spacing(600.0) == pytest.approx(1e-13, rel=0.2)

    # The timings depend on the machine, so only the table's shape is checked.
    assert page.times.shape == (4, 3)
    assert np.all(page.times > 0)

    # The pumps of the pump tutorial: the evidence by quadrature, and its maximum.
    pump_source = (TUTORIALS / "pump_failure.py").read_text(encoding="utf-8")
    for name in ("hours", "failures"):
        values = re.search(rf"^{name} = np.array\(\[(.*)\]\)$", pump_source, re.M)
        assert list(getattr(page, name)) == [float(x) for x in values[1].split(",")]

    def log_evidence(mean):
        prior = stats.betaprime(2, 3, scale=mean)
        pumps = zip(page.failures, page.hours, strict=True)
        return sum(poisson_posterior([y], [h], prior.logpdf)[0] for y, h in pumps)

    for mean, value in page.best.values():
        assert value == pytest.approx(log_evidence(mean), abs=1e-7)
        assert value > max(log_evidence(mean * 0.99), log_evidence(mean * 1.01))
    (mean, value), (other_mean, other_value) = page.best.values()
    assert other_mean == pytest.approx(mean, rel=1e-4)
    assert other_value == pytest.approx(value, abs=1e-8)
    assert page.curve.max() == pytest.approx(value, abs=0.01)
    rates = page.failures / page.hours
    assert rates.min() < mean < rates.max()

    # The last section: what each way serves.
    posterior = page.fractional(page.beta_prime, method="analytic")
    default = page.fractional(page.beta_prime)
    for quantity, argument in [
        ("post_raw_moment", 1),
        ("post_mgf", 0.1),
        ("post_predictive", 1.0),
    ]:
        assert getattr(posterior, quantity)(argument) == pytest.approx(
            getattr(default, quantity)(argument), abs=1e-9
        )
    with pytest.raises(RuntimeError, match="no incomplete MGF"):
        posterior.post_cdf(1.0)
    assert 0.0 < default.post_cdf(1.0, log=False) < 1.0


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
