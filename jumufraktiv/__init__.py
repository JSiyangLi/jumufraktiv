"""Bayesian inference for the MGF-marginalisable family of likelihoods.

See :file:`README.rst` for an overview of the method, :file:`CONTRIBUTING.md`
for development workflow, and the online documentation for worked tutorials
and the full API reference.

The names below form the supported top-level API across four workflows:

* **Single-parameter inference.** Build a prior with :class:`MGFPrior`, pass
  it and your data to :class:`MGFDerivative`, and evaluate the evidence,
  density, CDF, quantiles, moments, MGF, predictive density, or a sequential
  update.

* **Multi-parameter linear models.** Use :class:`MGFLinearModel` when the
  observation parameters are a non-negative linear transformation of
  independent positive latent parameters.

* **Single derivative evaluation.** :func:`mgfDerivative` and its two
  order-specific siblings (:func:`mgfDerivative_integer` and
  :func:`mgfDerivative_fractional`) evaluate ``D^a M(t)`` directly without
  constructing a posterior object.

* **Prior discovery and registration.** Decorate a factory with
  :func:`register_prior` and return :func:`make_prior_spec`;
  :func:`list_priors` reports registered priors and
  :func:`failed_prior_modules` reports any modules that failed to import.

Writing a custom prior also requires the canonical SymPy symbols from
:mod:`jumufraktiv.symbols`. Import them from there rather than redefining them,
because two SymPy symbols that print alike but were constructed separately do
not substitute for each other and silently fail to match.
"""

from ._version import __version__
from .derivativeDispatch import (
    mgfDerivative,
    mgfDerivative_fractional,
    mgfDerivative_integer,
)
from .MGFDerivative_class import MGFDerivative
from .MGFLinearModel_class import MGFLinearModel
from .MGFPrior_class import MGFPrior
from .registry import (
    failed_prior_modules,
    list_priors,
    make_prior_spec,
    register_prior,
)

#: The names re-exported at package level. Listed explicitly so that the
#: re-exports read as intentional rather than as unused imports.
__all__ = [
    "MGFDerivative",
    "MGFLinearModel",
    "MGFPrior",
    "__version__",
    "failed_prior_modules",
    "list_priors",
    "make_prior_spec",
    "mgfDerivative",
    "mgfDerivative_fractional",
    "mgfDerivative_integer",
    "register_prior",
]
