"""The canonical test problem, in one place.

A Gamma prior against a Poisson likelihood is conjugate, so the posterior is a
Gamma with known parameters and every quantity the package computes has a
closed form to compare against. Most of the suite, and every docstring example,
is written against this one problem.

It lives in its own module because two conftest files need it: ``tests/``
supplies it to the suite, and the repository-root ``conftest.py`` supplies it to
the docstring examples, which are collected from ``jumufraktiv/`` and so never
see ``tests/conftest.py``. Both import from here rather than each carrying a
copy.

``PRIOR_PARAMS`` is here for the same reason: the tests that run over the whole
registry read it, so a prior added to the registry is added to one table.
"""

import sympy as sp

from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.symbols import param, t, theta

#: Prior:      theta ~ Gamma(shape=ALPHA, rate=BETA)
#: Likelihood: y_i ~ Poisson(theta * s_i) with s_i = POISSON_SCALE
ALPHA = 2.0
BETA = 3.0
POISSON_DATA = [1, 2, 3]
POISSON_SCALE = 1.0

#: Posterior shape and rate implied by the values above:
#: theta | y ~ Gamma(shape=ALPHA + sum(y), rate=BETA + sum(s)).
POST_SHAPE = ALPHA + sum(POISSON_DATA)  # 8.0
POST_RATE = BETA + POISSON_SCALE * len(POISSON_DATA)  # 6.0

#: One set of hyperparameters for every registry prior. Held equal to
#: `registry.list_priors()` by `test_registry_params_table_covers_every_prior`.
PRIOR_PARAMS = {
    "broken power law": {"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5},
    "gamma": {"alpha": 2.0, "beta": 3.0},
    "heaviside": {"k": 0.5},
    "inverse gaussian": {"mu": 1.25, "lam": 4.0},
    "pareto": {"alpha": 2.5, "xi": 1.0},
    "uniform": {"a": 0.5, "b": 2.0},
}


def registry_prior(name, **params):
    """A registry prior, at `PRIOR_PARAMS` unless hyperparameters are given."""
    return MGFPrior.from_registry(name, params=params or PRIOR_PARAMS[name])


def gamma_expressions():
    """The Gamma prior's MGF and density, with `alpha` and `beta` as symbols."""
    alpha, beta = param("alpha"), param("beta")
    return {
        "mgf_sym": (beta / (beta - t)) ** alpha,
        "pdf_sym": beta**alpha
        / sp.gamma(alpha)
        * theta ** (alpha - 1)
        * sp.exp(-beta * theta),
    }
