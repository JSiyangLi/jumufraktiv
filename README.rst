===========
jumufraktiv
===========

.. image:: https://raw.githubusercontent.com/JSiyangLi/jumufraktiv/main/docs/_static/jumufraktiv_logo.png
   :alt: jumufraktiv logo
   :width: 180px

Bayesian inference via fractional derivatives of prior moment-generating
functions: model evidence, posterior inference, and linear multi-parameter
models for the MGF-marginalisable family.

|docs| |ci| |docs-build| |biometrika| |arxiv| |python| |license|

.. |docs| image:: https://img.shields.io/badge/docs-online-5E3F8C.svg
   :target: https://jsiyangli.github.io/jumufraktiv/
   :alt: Documentation

.. |ci| image:: https://github.com/JSiyangLi/jumufraktiv/actions/workflows/ci.yml/badge.svg?branch=main
   :target: https://github.com/JSiyangLi/jumufraktiv/actions/workflows/ci.yml
   :alt: CI status

.. |docs-build| image:: https://github.com/JSiyangLi/jumufraktiv/actions/workflows/docs.yml/badge.svg?branch=main
   :target: https://github.com/JSiyangLi/jumufraktiv/actions/workflows/docs.yml
   :alt: Documentation build status

.. |biometrika| image:: https://img.shields.io/badge/Biometrika-10.1093%2Fbiomet%2Fasag069-5E3F8C.svg
   :target: https://doi.org/10.1093/biomet/asag069
   :alt: Biometrika paper DOI

.. |arxiv| image:: https://img.shields.io/badge/arXiv-2409.11167-b31b1b.svg
   :target: https://arxiv.org/abs/2409.11167
   :alt: arXiv preprint 2409.11167

.. |python| image:: https://img.shields.io/badge/python-3.10%2B-blue.svg
   :target: https://www.python.org/
   :alt: Python 3.10 or newer

.. |license| image:: https://img.shields.io/badge/license-MIT-blue.svg
   :target: https://github.com/JSiyangLi/jumufraktiv/blob/main/LICENSE
   :alt: MIT license

`Documentation <https://jsiyangli.github.io/jumufraktiv/>`__ ·
`Installation <https://jsiyangli.github.io/jumufraktiv/installation.html>`__ ·
`Core concepts <https://jsiyangli.github.io/jumufraktiv/tutorial.html>`__ ·
`Tutorials <https://jsiyangli.github.io/jumufraktiv/examples.html>`__ ·
`API reference <https://jsiyangli.github.io/jumufraktiv/api.html>`__ ·
`Citing <https://jsiyangli.github.io/jumufraktiv/citing.html>`__

.. readme-body-start

Overview
========

``jumufraktiv`` computes model evidence, posterior densities, posterior
predictive densities, posterior moment-generating functions and posterior
moments by taking **fractional derivatives of the prior MGF**.

For a likelihood in the MGF-marginalisable family, the joint density factorises
as

.. math::

   L(\theta; y) = c(y)\, \theta^{a(y)} \exp\!\big(-b(y)\,\theta\big),

where :math:`\big(a(y), b(y)\big)` is **jointly** minimal-sufficient for :math:`\theta`.
In general both components are needed. For each built-in likelihood, one of them is
fixed by the sample size and the known parameters. The marginal likelihood is then a
derivative of the prior MGF :math:`M`, of order :math:`a(y)`, evaluated at
:math:`t = -b(y)`:

.. math::

   p(y) = c(y) \, \frac{\mathrm{d}^{a}}{\mathrm{d}t^{a}} M(t) \Big|_{t=-b}.

So the two components play different roles: :math:`a(y)` sets the order of
differentiation and :math:`b(y)` the point of evaluation. When :math:`a(y)` is
not an integer the derivative is fractional. This package uses the Liouville--Caputo
fractional derivative with lower terminal at :math:`-\infty`. That terminal is what
gives :math:`D^{a} e^{t\theta} = \theta^{a} e^{t\theta}`, and hence
:math:`D^{a} M(t) = \mathbb{E}[\theta^{a} e^{t\theta}]`. It also means the operator
reads :math:`M` only on :math:`(-\infty, t]`, so the method works for priors whose
MGF exists only for :math:`t \le 0`, such as the Pareto, or only for :math:`t < 0`,
such as the improper heaviside prior. Everything else
(density, CDF, quantiles, moments, predictive, MGF, sequential updating) follows from
the same object. See the bibliography for more details on how these posterior quantities are analytically
related to each other via fractional derivatives of the prior MGF, and how to compute them efficiently.

The name of this package consists of two parts: "jumu", 矩母, means "moment-generating" in Chinese;
"fraktiv", a newly-invented word by the authors of this package, stands for "fractional derivatives".
Together, "jumufraktiv" becomes "fractional derivatives of moment-generating (function)", the essential computation method of this package.
Moreover, the word "jumufraktiv" sounds foreign in many languages, just like fractional derivatives and MGFs sound foreign in the world of Bayesian computation.
In Chinese, although 矩母 is native, "fraktiv" is clearly a foreign word; in contrast, although "aktiv" is a native German word and "актив" is a Russian word, "jumu" and "Джуму" make this word sound foreign in both languages; moreover, this word is clearly foreign in English.

Quick start
===========

.. code-block:: python

   from jumufraktiv import MGFDerivative, MGFPrior

   prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 3.0})
   post = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson", scale=1.0)

   log_evidence = post.evidence()         # -6.096596
   log_density = post.post_density(0.5)   # -2.043116

Regression and random effects
=============================

The parameter of each observation may be a known multiple of :math:`\theta`, as
in a rate regression with exposures. Pass the multiples as ``parameter_scale``,
one per observation:

.. code-block:: python

   from jumufraktiv import MGFDerivative, MGFPrior

   prior = MGFPrior.from_registry("inverse gaussian", params={"mu": 1.0, "lam": 4.0})
   post = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson",
                        parameter_scale=[0.5, 1.0, 2.0])

   log_predictive = post.post_predictive(4, parameter_scale=1.5)

With several independent latent parameters, ``MGFLinearModel`` takes the
observation-level parameters to be a linear transformation of them,
:math:`\beta = d + R\,\Theta`, with a known non-negative ``design`` matrix
:math:`R` and ``offset`` :math:`d`. Each column of the design below is one group:

.. code-block:: python

   from jumufraktiv import MGFLinearModel, MGFPrior

   prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 3.0})
   design = [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 0.5]]
   model = MGFLinearModel(prior, data=[1, 3, 0, 2], design=design)

   log_evidence = model.evidence()
   group = model.posterior(0)                      # an MGFDerivative
   probability = model.post_ratio_cdf(0, 1, 1.0)   # P(Theta_0 <= Theta_1 | y)

Before you start
================

This package makes three assumptions. If any of them does not fit your problem,
another package will serve you better.

1. **Strictly positive parameters.** The parameter space may be the whole
   positive real line or a subset of it, but it must not include zero or
   negative values.

2. **A supported likelihood.** Fourteen are built in. The first column is the
   string to pass as ``likelihood=``. The second says what :math:`\theta` is, which
   is the parameter your prior must describe. The third lists the known parameters
   that the likelihood needs as keyword arguments.

   ======================= ===================================================== ====================================
   ``likelihood=``         :math:`\theta`                                        known parameters
   ======================= ===================================================== ====================================
   ``"poisson"``           rate per unit of exposure                             ``scale`` (exposure, 1.0 by default)
   ``"laplace"``           rate, the reciprocal of the scale                     ``mean``
   ``"normal"``            precision :math:`1/\sigma^2`                          ``mean``
   ``"halfnormal"``        :math:`1/\sigma^2`                                    none
   ``"rayleigh"``          :math:`1/\sigma^2`                                    none
   ``"maxwell-boltzmann"`` :math:`1/(2\sigma^2)`, with :math:`\sigma` the scale  none
   ``"gamma"``             rate                                                  ``shape``
   ``"inverse gamma"``     :math:`\theta` in :math:`e^{-\theta/y}`               ``shape``
   ``"levy"``              scale                                                 ``location``
   ``"weibull"``           :math:`\theta` in :math:`e^{-\theta y^\rho}`          ``rho`` (shape)
   ``"burrxii"``           shape :math:`k` in :math:`(1+y^c)^{-(k+1)}`           ``known_shape`` (:math:`c`)
   ``"pareto"``            shape, the tail index                                 ``scale`` (lower limit of :math:`y`)
   ``"dagum"``             shape :math:`q`, with CDF :math:`(1+(y/s)^{-r})^{-q}` ``r`` (shape), ``s`` (scale)
   ``"gompertz"``          :math:`\theta` in :math:`e^{-\theta(e^{\beta y}-1)}`  ``scale`` (the rate :math:`\beta`)
   ======================= ===================================================== ====================================

   The package cannot detect a prior written for another parameter. A prior on
   :math:`\sigma`, used where :math:`\theta` is :math:`1/\sigma^2`, gives a wrong
   result and no error. SciPy's ``scale`` for the Gompertz distribution is
   :math:`1/\beta`.

   Adding a fifteenth means writing a module under ``jumufraktiv/like_stats/``
   that supplies :math:`a(y)`, :math:`b(y)` and :math:`\log c(y)`, and
   registering it. There is no runtime API for supplying those functions from
   caller code. Theorem 4.1 of the reference gives the test for whether a
   likelihood belongs to the family at all: it does if and only if it admits a
   gamma conjugate prior.

3. **A prior with a finite MGF.** Any prior works provided its MGF is finite on
   the negative half of the real line. An improper prior needs a finite transform
   :math:`\int e^{t\theta} p(\theta)\, d\theta` there in place of the MGF. These
   priors are built in, for ``MGFPrior.from_registry(name, params={...})``:

   ================================== ===================================== ======================================================================================
   name                               density on :math:`\theta > 0`         ``params``
   ================================== ===================================== ======================================================================================
   ``"gamma"``                        Gamma                                 ``alpha`` (shape), ``beta`` (rate)
   ``"gamma mixture"``                weighted sum of Gamma densities       ``weights`` (sum to 1), ``alpha`` (shapes), ``beta`` (rates), lists of equal length
   ``"pareto"``                       Pareto on :math:`\theta \ge \xi`      ``alpha`` (tail index), ``xi`` (minimum)
   ``"uniform"``                      uniform on :math:`[a, b]`             ``a``, ``b``, with :math:`0 \le a < b`
   ``"heaviside"``                    1 on :math:`\theta \ge k`, improper   ``k``, with :math:`k \ge 0`
   ``"power"``                        :math:`\theta^{c-1}`, improper        ``power`` (:math:`c`), with :math:`0 < c \le 10^5`
   ``"truncated log uniform"``        log-uniform above ``lower``, improper ``lower``, with ``lower`` > 0
   ``"inverse gaussian"``             inverse Gaussian                      ``mu`` (mean), ``lam`` (shape)
   ``"broken power law"``             two power laws, with a jump at ``g2`` ``gamma1``, ``gamma2`` (tail indices below and above ``g2``), ``g1`` (minimum), ``g2``
   ``"lognormal"``                    lognormal                             ``mu`` (mean of :math:`\log\theta`, any real number), ``sigma`` (its standard deviation)
   ``"weibull"``                      Weibull                               ``shape``, ``scale``
   ``"beta prime"``                   beta prime                            ``a``, ``b`` (shapes, with ``b`` the tail index), ``scale`` (1 by default)
   ``"generalized inverse gaussian"`` generalized inverse Gaussian          ``p`` (any real number), ``chi`` (coefficient of :math:`-1/(2\theta)`), ``psi`` (coefficient of :math:`-\theta/2`)
   ``"truncated normal"``             normal, limited to ``theta > lower``  ``mu`` (any real number) and ``sigma`` of the normal, ``lower`` :math:`\ge 0` (0 if left out)
   ``"burr xii"``                     Burr type XII                         ``c``, ``k`` (shapes), ``scale``. With ``k`` = 1 it is the log-logistic distribution
   ``"tempered stable"``              positive stable, tempered             ``alpha`` (index, 0.01 to 0.99), ``lam`` (tempering rate), ``delta`` (scale)
   ================================== ===================================== ======================================================================================

   The broken power-law density is proportional to :math:`\theta^{-(\gamma_1+1)}`
   on :math:`[g_1, g_2)` and to :math:`\theta^{-(\gamma_2+1)}` above :math:`g_2`.
   In absolute value, each exponent is one larger than ``gamma1`` or ``gamma2``.

   In ``"truncated normal"``, ``mu`` and ``sigma`` are the mean and the standard
   deviation before the restriction.

   The ``"tempered stable"`` prior has the MGF
   :math:`\exp(-\delta((\lambda - t)^\alpha - \lambda^\alpha))`. Its density has no
   elementary formula and is computed numerically.

   The ``"lognormal"``, ``"weibull"`` and ``"burr xii"`` priors have no elementary
   formula for the MGF, and the package integrates their density for every result.
   The methods that differentiate an MGF refuse these three, as well as
   ``"beta prime"``, ``"generalized inverse gaussian"`` and ``"truncated normal"``.
   The default method serves every prior.

   The page `Choosing a prior
   <https://jsiyangli.github.io/jumufraktiv/tutorials/choosing_prior.html>`__ says when
   each one suits, and gives the hyperparameters for a mean of 1.

   A missing, unknown or out-of-range parameter raises a ``ValueError``.

   The ``"heaviside"``, ``"power"`` and ``"truncated log uniform"`` priors are
   improper. The evidence would contain the constant chosen for the density, so
   ``evidence()`` raises an error, and these priors cannot be used in a Bayes
   factor. The constant cancels in every posterior quantity, and those are
   available where the posterior is proper, which is where :math:`b(y) > 0` for
   these three.

   You can also supply a prior directly, as symbolic or callable MGF/PDF pairs.
   Its density must be zero outside its support, because the default method
   integrates the density of such a prior. The `core concepts page
   <https://jsiyangli.github.io/jumufraktiv/tutorial.html>`__ has an example.

.. readme-body-end

Installation
============

.. code-block:: bash

   pip install git+https://github.com/JSiyangLi/jumufraktiv.git

The package is not on PyPI yet. To work from a checkout:

.. code-block:: bash

   git clone https://github.com/JSiyangLi/jumufraktiv.git
   cd jumufraktiv
   pip install -e ".[dev]"

Optional extras: ``docs`` (Sphinx), ``examples`` (what the tutorials,
notebooks and example script need), ``dev`` (tests and linting). None of the
extras are needed to use the package itself; the built-in priors and
likelihoods run on the core dependencies alone. See the `installation guide
<https://jsiyangli.github.io/jumufraktiv/installation.html>`__ for full details.

Documentation and tutorials
===========================

Full documentation is hosted at
`jsiyangli.github.io/jumufraktiv <https://jsiyangli.github.io/jumufraktiv/>`__:

- `Core concepts <https://jsiyangli.github.io/jumufraktiv/tutorial.html>`__:
  the calculation, posterior methods, custom priors, ``parameter_scale``,
  ``MGFLinearModel``, and differentiation backends.
- `Choosing a prior
  <https://jsiyangli.github.io/jumufraktiv/tutorials/choosing_prior.html>`__: the
  built-in priors by group, with tables of their properties.
- `Derivatives by formula and by integral
  <https://jsiyangli.github.io/jumufraktiv/tutorials/derivative_routes.html>`__: the two
  ways in which the default method computes a derivative.
- `Approximate clusters
  <https://jsiyangli.github.io/jumufraktiv/approximate_clusters.html>`__: a
  corrected Laplace approximation for models that ``MGFLinearModel`` cannot
  evaluate exactly.
- Worked tutorials (`examples overview
  <https://jsiyangli.github.io/jumufraktiv/examples.html>`__):
  `1. Pump failure <https://jsiyangli.github.io/jumufraktiv/tutorials/pump_failure.html>`__,
  `2. Cake baking <https://jsiyangli.github.io/jumufraktiv/tutorials/cake_baking.html>`__,
  `3. Ship damage <https://jsiyangli.github.io/jumufraktiv/tutorials/ship_damage.html>`__,
  `4. Coal-mining disasters <https://jsiyangli.github.io/jumufraktiv/tutorials/coal_mining.html>`__, and
  `5. X-ray sources <https://jsiyangli.github.io/jumufraktiv/tutorials/xray_sources.html>`__.
- `API reference <https://jsiyangli.github.io/jumufraktiv/api.html>`__:
  user API, likelihoods, priors, and backends.
- `Contributing <https://github.com/JSiyangLi/jumufraktiv/blob/main/CONTRIBUTING.md>`__:
  development setup, tests, adding a likelihood or prior, and pull requests.

Citation
========

This package implements the methods of:

Model evidence:
   Li, S.-Y., van Dyk, D. A., & Autenrieth, M. (2026). *Using fractional
   derivatives to derive marginal densities.* Biometrika, 113(4), asag069.
   `doi:10.1093/biomet/asag069 <https://doi.org/10.1093/biomet/asag069>`__,
   `arXiv:2409.11167 <https://arxiv.org/abs/2409.11167>`__.

Posterior quantities:
   Li, S.-Y., van Dyk, D. A., & Autenrieth, M. (2026a). *Beyond conjugacy:
   reconceiving analytic posterior quantities using moment-generating function.*
   Manuscript available on request.

Please cite the relevant papers above if you use ``jumufraktiv`` in published work.
See ``CITATION.cff`` for machine-readable metadata for the first paper, and the
`citing page <https://jsiyangli.github.io/jumufraktiv/citing.html>`__ for BibTeX
entries for both papers and the
`mathematical convention <https://jsiyangli.github.io/jumufraktiv/citing.html#mathematical-convention>`__.

Status
======

Beta. The API will be stable soon, but may change without a deprecation period
before version 1.0. See ``CHANGELOG.md`` for release notes.

License
=======

MIT. See ``LICENSE``.
