"""Independent densities for the fourteen likelihoods, shared by the suite.

A likelihood is MGF-marginalisable in one particular parameterisation, so each
entry of :data:`REFERENCES` states what ``theta`` is and how it maps onto the
arguments of the matching ``scipy.stats`` distribution.

The known parameters are chosen away from the values at which they drop out of
the density: a location of 0 or a scale of 1 would let a module ignore its
parameter and still agree.
"""

import numpy as np
from canonical import ALPHA, BETA
from scipy import stats
from scipy.special import logsumexp

#: Each entry maps ``(y, theta, known)`` to a log density. `known` is the scalar
#: form of the known parameters and `vectors` gives one value per observation,
#: for a sample of three.
REFERENCES = {
    "poisson": dict(
        theta="Poisson rate; observation mean is scale * theta",
        known={"scale": 2.5},
        vectors={"scale": [0.3, 2.5, 7.0]},
        logpdf=lambda y, th, k: stats.poisson.logpmf(y, mu=k["scale"] * th),
    ),
    "gamma": dict(
        theta="Gamma rate; scipy takes scale = 1/theta",
        known={"shape": 2.3},
        vectors={"shape": [0.4, 2.3, 11.0]},
        logpdf=lambda y, th, k: stats.gamma.logpdf(y, a=k["shape"], scale=1.0 / th),
    ),
    "inverse gamma": dict(
        theta="inverse-Gamma rate beta; scipy takes scale = theta",
        known={"shape": 1.7},
        vectors={"shape": [0.4, 2.3, 11.0]},
        logpdf=lambda y, th, k: stats.invgamma.logpdf(y, a=k["shape"], scale=th),
    ),
    "laplace": dict(
        theta="Laplace rate = 1/scale",
        known={"mean": 0.7},
        vectors={"mean": [-1.2, 0.7, 3.0]},
        logpdf=lambda y, th, k: stats.laplace.logpdf(y, loc=k["mean"], scale=1.0 / th),
    ),
    "normal": dict(
        theta="precision = 1/sigma**2",
        known={"mean": 0.7},
        vectors={"mean": [-1.2, 0.7, 3.0]},
        logpdf=lambda y, th, k: stats.norm.logpdf(y, loc=k["mean"], scale=th**-0.5),
    ),
    "levy": dict(
        theta="Levy scale c; scipy takes scale = theta",
        known={"location": -0.4},
        vectors={"location": [-1.2, 0.1, 1.5]},
        logpdf=lambda y, th, k: stats.levy.logpdf(y, loc=k["location"], scale=th),
    ),
    "weibull": dict(
        theta="rate on y**rho, i.e. scale**(-rho)",
        known={"rho": 1.6},
        vectors={"rho": [0.6, 1.9, 3.3]},
        logpdf=lambda y, th, k: stats.weibull_min.logpdf(
            y, c=k["rho"], scale=th ** (-1.0 / k["rho"])
        ),
    ),
    "burrxii": dict(
        theta="Burr XII second shape (scipy `d`); scale is fixed at 1",
        known={"known_shape": 1.9},
        vectors={"known_shape": [0.6, 1.9, 3.3]},
        logpdf=lambda y, th, k: stats.burr12.logpdf(y, c=k["known_shape"], d=th),
    ),
    "pareto": dict(
        theta="Pareto type-I tail index (scipy `b`)",
        known={"scale": 0.15},
        vectors={"scale": [0.2, 1.05, 0.7]},
        logpdf=lambda y, th, k: stats.pareto.logpdf(y, b=th, scale=k["scale"]),
    ),
    "dagum": dict(
        theta="Dagum shape q; Dagum is Burr III, so scipy `burr` with d = theta",
        known={"r": 1.9, "s": 2.0},
        vectors={"r": [0.6, 1.9, 3.3], "s": [0.5, 2.0, 1.3]},
        logpdf=lambda y, th, k: stats.burr.logpdf(y, c=k["r"], d=th, scale=k["s"]),
    ),
    "gompertz": dict(
        # The kwarg is named `scale` but is a rate: scipy's scale is its reciprocal.
        theta="Gompertz shape eta (scipy `c`); the `scale` kwarg is a rate beta",
        known={"scale": 0.6},
        vectors={"scale": [0.6, 1.9, 0.3]},
        logpdf=lambda y, th, k: stats.gompertz.logpdf(y, c=th, scale=1.0 / k["scale"]),
    ),
    "rayleigh": dict(
        theta="1/sigma**2",
        logpdf=lambda y, th, k: stats.rayleigh.logpdf(y, scale=th**-0.5),
    ),
    "maxwell-boltzmann": dict(
        theta="1/(2 A**2); scipy takes scale = (2 theta)**-0.5",
        logpdf=lambda y, th, k: stats.maxwell.logpdf(y, scale=(2.0 * th) ** -0.5),
    ),
    "halfnormal": dict(
        theta="1/sigma**2",
        logpdf=lambda y, th, k: stats.halfnorm.logpdf(y, scale=th**-0.5),
    ),
}

#: The known-parameter keyword arguments of each likelihood, scalar and vector.
KNOWN = {name: ref.get("known", {}) for name, ref in REFERENCES.items()}
KNOWN_VECTORS = {name: ref.get("vectors", {}) for name, ref in REFERENCES.items()}

#: Prior parameters, log density, and the range of ``log(theta)`` that holds the
#: posterior mass. The Gamma range leaves out less than 1e-26 of the mass.
PRIORS = {
    "gamma": dict(
        params={"alpha": ALPHA, "beta": BETA},
        logpdf=lambda th: stats.gamma.logpdf(th, a=ALPHA, scale=1.0 / BETA),
        log_support=(-30.0, 6.0),
    ),
    "inverse gaussian": dict(
        params={"mu": 1.25, "lam": 4.0},
        logpdf=lambda th: stats.invgauss.logpdf(th, mu=1.25 / 4.0, scale=4.0),
        log_support=(-5.0, 6.0),
    ),
    "uniform": dict(
        params={"a": 0.5, "b": 2.0},
        logpdf=lambda th: np.full_like(th, -np.log(1.5)),
        log_support=(np.log(0.5), np.log(2.0)),
    ),
    "pareto": dict(
        params={"alpha": 2.5, "xi": 0.8},
        logpdf=lambda th: stats.pareto.logpdf(th, b=2.5, scale=0.8),
        log_support=(np.log(0.8), 6.0),
    ),
    "heaviside": dict(
        params={"k": 0.5},
        logpdf=np.zeros_like,
        log_support=(np.log(0.5), 6.0),
    ),
    "broken power law": dict(
        params={"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5},
        logpdf=lambda th: np.where(
            th < 1.5,
            np.log(0.7 / 0.4) - 1.7 * np.log(th / 0.4),
            np.log(2.2 / 1.5) - 0.7 * np.log(1.5 / 0.4) - 3.2 * np.log(th / 1.5),
        ),
        # The jump at g2 falls on the 8th of the 41 panel edges.
        log_support=(np.log(0.4), np.log(0.4) + 5.0 * np.log(1.5 / 0.4)),
    ),
}


def log_marginal(prior, likelihood, data):
    """Log marginal likelihood of `data`, by quadrature over the prior.

    Gauss-Legendre in ``log(theta)``, 40 panels of 40 nodes, on densities the
    package has no part in.
    """
    nodes, weights = np.polynomial.legendre.leggauss(40)
    edges = np.linspace(*PRIORS[prior]["log_support"], 41)
    half = np.diff(edges)[:, None] / 2.0
    log_theta = (edges[:-1, None] + half + half * nodes).ravel()
    weights = (half * weights).ravel()

    theta = np.exp(log_theta)
    log_integrand = PRIORS[prior]["logpdf"](theta) + log_theta
    for y in data:
        log_integrand += REFERENCES[likelihood]["logpdf"](y, theta, KNOWN[likelihood])
    return float(logsumexp(log_integrand, b=weights))
