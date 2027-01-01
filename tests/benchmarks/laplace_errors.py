"""Error of `approximation="laplace"` by prior and amount of data, and its refusals.

Run directly. It prints the tables of `docs/approximate_clusters.rst` in about ten
minutes. Pytest does not collect it, and `tests/test_laplace_approximation.py` checks
some of the same clusters.

    python tests/benchmarks/laplace_errors.py

An entry of the first two tables covers ten synthetic data sets of
`laplace_reference.overlapping_sources`, whose evidence comes from the quadrature of
`laplace_reference.along_a_line`. An entry of the third is one count that all parameters
share, and `laplace_reference.shared_total` gives its evidence. An entry of the fourth
counts the refusals among 60 data sets of `laplace_reference.sources_in_a_field`.
"""

import itertools
import pathlib
import sys
import warnings
from collections import Counter

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from laplace_reference import (
    PRIORS,
    along_a_line,
    broken_power_law,
    overlapping_sources,
    shared_total,
    sources_in_a_field,
)

from jumufraktiv import MGFLinearModel, MGFPrior

EXPOSURES = (3, 30, 300)
DATA_SETS = 10

#: The priors of the sources in a field, with their quantile functions.
FIELD = (
    ("gamma", {"alpha": 2.0, "beta": 1.0}, stats.gamma(2.0).ppf),
    ("gamma", {"alpha": 0.5, "beta": 0.5}, stats.gamma(0.5, scale=2.0).ppf),
    ("gamma", {"alpha": 0.2, "beta": 0.1}, stats.gamma(0.2, scale=10.0).ppf),
    ("lognormal", {"mu": 0.0, "sigma": 1.0}, stats.lognorm(1.0).ppf),
    ("lognormal", {"mu": 0.0, "sigma": 2.0}, stats.lognorm(2.0).ppf),
    ("beta prime", {"a": 3.0, "b": 2.0, "scale": 1.0}, stats.betaprime(3, 2).ppf),
    ("beta prime", {"a": 1.0, "b": 1.0, "scale": 1.0}, stats.betaprime(1, 1).ppf),
    ("pareto", {"alpha": 1.0, "xi": 0.2}, stats.pareto(1.0, scale=0.2).ppf),
    *(
        (
            "broken power law",
            dict(zip(("gamma1", "gamma2", "g1", "g2"), values, strict=True)),
            broken_power_law(*values)[1],
        )
        for values in ((0.5, 1.5, 0.1, 2.0), (0.8, 2.0, 0.3, 5.0))
    ),
)
REASONS = {
    "more than one maximum": "several maxima",
    "unreliable": "error above 0.5",
    "could not be checked": "unchecked",
}


def approximate(*arguments):
    """The model with every coupled cluster approximated."""
    return MGFLinearModel(*arguments, approximation="laplace", force_approximation=True)


def errors(name, k, exposure):
    """Errors of the approximation and of the plain formula, and the estimated error.

    A data set for which the approximation is refused has no entry. The plain
    Laplace formula does not apply, and its error is nan, where a maximum is at an end
    or a jump.
    """
    prior = MGFPrior.from_registry(name, params=PRIORS[name][0])
    out = []
    for seed in range(DATA_SETS):
        data = overlapping_sources(name, k, exposure, seed)
        try:
            model = approximate(prior, *data)
        except ValueError:
            continue
        error = model.evidence() - along_a_line(name, *data)
        fits = [c.laplace for c in model.clusters if c.laplace]
        plain = error - sum(fit.log_correction for fit in fits)
        estimated = sum(fit.estimated_error for fit in fits)
        at_edge = any(any(fit.at_edge) for fit in fits)
        out.append((error, np.nan if at_edge else plain, estimated))
    return np.array(out).reshape(-1, 3)


def refusals():
    """Print how many data sets of 12 sources in a field are refused, and why."""
    print("\nTwelve sources in a field: refused data sets of 60")
    for name, params, ppf in FIELD:
        prior, found = MGFPrior.from_registry(name, params=params), Counter()
        for seed in range(60):
            try:
                approximate(prior, *sources_in_a_field(ppf, seed))
            except ValueError as error:
                known = [text for key, text in REASONS.items() if key in str(error)]
                found[known[0] if known else str(error)] += 1
        print(name, tuple(params.values()), found.total(), dict(found), flush=True)


def main():
    warnings.simplefilter("ignore", UserWarning)
    gap = 0.0
    for k in (2, 12):
        print(f"\n{k} sources: largest absolute error, [plain formula], refused")
        for name in PRIORS:
            row = []
            for exposure in EXPOSURES:
                found = errors(name, k, exposure)
                refused = DATA_SETS - len(found)
                error, plain, _ = np.abs(found).max(axis=0, initial=0.0)
                gap = np.abs(found[:, 0] - found[:, 2]).max(initial=gap)
                row.append(f"{error:.3f} [{plain:.2f}] {refused}")
            print(f"{name:18}", " | ".join(row), flush=True)

    print("\nOne shared count: error, [plain formula]")
    for k, alpha in itertools.product((2, 5, 12, 25), (0.5, 1.0, 2.0)):
        prior = MGFPrior.from_registry("gamma", {"alpha": alpha, "beta": alpha})
        row = []
        for count in (1, 10, 100, 1000):
            try:
                model = approximate(prior, [count], [[count / k] * k])
            except ValueError as error:
                row.append(str(error).split(": ")[1][:40])
                continue
            exact = shared_total(alpha, np.zeros(k), count, 0.0, count / k)
            error = model.evidence() - exact
            plain = error - model.clusters[0].laplace.log_correction
            gap = max(gap, abs(error - model.clusters[0].laplace.estimated_error))
            row.append(f"{error:+.2f} [{plain:+.2f}]")
        print(f"{k:3} {alpha}", " | ".join(row), flush=True)
    print(f"\nLargest difference between an error and its estimate: {gap:.3f}")
    refusals()


if __name__ == "__main__":
    main()
