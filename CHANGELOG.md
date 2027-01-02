# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

While the version is below `1.0.0` the public API may change in any release
without a deprecation period.

## [Unreleased]

### Added

- **`method="analytic"` and `method="numeric"`.** The first requires the closed form that a prior
  declares for `D^a M(t)` and raises a `ValueError` without one. The second always integrates the
  prior density and is another name for `"expectation"`. `integer_derivative_shortcut` and
  `fractional_derivative_shortcut`, on `MGFPrior` and `MGFDerivative`, give the closed form or
  `None`, and `MGFDerivative.derivative_route` names the method that gave the evidence.
- `MGFPrior.log_mgf_integer_derivative`, for a closed form that holds at whole orders only.
- **A registry prior needs only a numeric density.** `make_prior_spec` no longer requires `mgf` and
  `cgf`, and `from_registry` accepts a prior without a symbolic MGF, a symbolic density or an
  incomplete MGF. A hyperparameter may be a list of numbers. `post_cdf`, `post_quantile`,
  `post_interval` and `post_sample` work for every prior with a density, including one built by
  hand, under `method="auto"` and `method="expectation"`. A method that needs a missing formula
  raises an error that names the prior and `method='auto'`.
- **Lean proofs of the exact identities**, in `proofs/`: the derivative of the MGF of every real order
  as an integral over the prior, the evidence, models with groups, the MGF and the moments of the
  posterior, and the closed forms of the gamma and beta-prime priors. Each holds at every point where
  the MGF is finite, for proper and improper priors. `proofs/THEOREM_MAP.md` gives each result in words
  with its conditions, the Python code and the tests. An installed package does not contain the folder.
- **Lean proofs for the rest of the exact formulas**: linear models whose observations depend on several
  latent parameters or have an offset, the likelihoods of the package, updating in steps, predictions,
  the distribution function and quantiles of the posterior, and the closed forms of the other priors.
  The map lists what is not proved.
- **Documentation pages on the Lean proofs**: what is proved and what is not, every result with its
  conditions, code, tests and Lean statement, and a map of which result uses which. They are built from
  the files in `proofs/`.
- **`MGFLinearModel.clusters`**: the contribution of each cluster of latent parameters to the log
  evidence, with its observations, the method that computed it and the size of its expansion.
  `log_constant` holds the part that belongs to no cluster. The error for an expansion that is too
  large states its size and the limits.
- **`MGFLinearModel(approximation="laplace")`** gives the evidence of clusters that are too large to
  expand or that share an observation of fractional order, by a corrected Laplace approximation. The
  default raises an error, as before. Each approximation is checked by importance sampling and refused
  where the two differ by more than 0.5 in the log evidence. A cluster in which several parameters have
  separate modes is refused too, unless a bound shows that the other modes do not matter. The model warns,
  `clusters` holds the estimated errors, and posterior results of an approximate cluster are refused.
  `force_approximation=True` applies it to every coupled cluster. The new page "Approximate clusters"
  gives the formula and its measured errors.
- **Closed forms for the derivatives of the `pareto`, `uniform`, `heaviside` and
  `broken power law` priors**, at every real order. `method="auto"` uses them in place of
  integrating the density. The logarithms agree with the earlier ones to 1e-11 for orders up to
  about 1000. One derivative takes 0.1 to 0.6 ms, against 0.6 to 2.3 ms before, and 200 of them
  take 0.1 to 0.8 ms, against 3.4 to 7.5 ms. For the uniform prior, `auto` still integrates where
  `t` times the upper bound exceeds 500.
- **A `"gamma mixture"` prior**, with lists `weights`, `alpha` (shapes) and `beta` (rates). The
  derivative of its MGF has a closed form at every real order.
- **Two built-in priors without a closed-form MGF, `"lognormal"` and `"weibull"`.** The package
  integrates their density for every result. Their docstrings give the hyperparameters for a mean of
  one.
- **A `"beta prime"` prior**, with shapes `a` and `b`, a power-law tail, and a `scale` that is 1 by
  default. The derivative of its MGF at every real order comes from Tricomi's function, evaluated
  with a fixed number of nodes.
- **A built-in prior `"generalized inverse gaussian"`**, with density proportional to
  `theta**(p - 1) * exp(-(chi / theta + psi * theta) / 2)`. The derivative of its MGF has a closed
  form at every real order. The `inverse gaussian` prior now uses the same code.
- **A built-in prior `"truncated normal"`**, a normal density restricted to `theta > lower`, for a
  positive parameter. `lower` is 0 by default, and `mu = 0` then gives the half-normal distribution.
  The docstring gives the hyperparameters for a mean of one.
- **A built-in Burr XII prior, `"burr xii"`**, with shapes `c` and `k` and a `scale`. The package
  integrates its density for every result. The log-logistic distribution is `k = 1`. The docstring
  gives the scale for a mean of one.
- **`MGFPrior.is_proper`**, which is `False` for the improper priors and which a prior built by
  hand or a registry module can set to `False`. `MGFPrior.unnormalized_laplace_transform(t)` gives
  the integral that takes the place of the MGF of an improper prior.
- **Two improper reference priors.** `"power"` has density `theta**(power - 1)` on `theta > 0`, and
  `"truncated log uniform"` has density `1 / theta` above `lower`. The derivatives of their
  unnormalised transforms have a closed form at every real order. The evidence is refused.
- **A built-in prior `"tempered stable"`**, with index `alpha`, tempering rate `lam` and scale
  `delta`. The derivative of its MGF at every real order comes from a contour integral, and its
  density from a table. `alpha = 1/2` is the inverse Gaussian prior.
- **Two guides in the documentation.** "Choosing a prior" groups the built-in priors by their tails and
  limits and tabulates their properties. "Derivatives by formula and by integral" compares the two
  ways in which the default method computes a derivative.
- **Dedicated `docs/citing.rst` page** with formatted references, copyable BibTeX entries for both
  papers, and `CITATION.cff` software citation guidance, linked from the `README.rst` and Sphinx
  sidebar.
- **Five tutorials in the documentation**, with their code, output and figures on the page: pump
  failure, cake baking, ship damage, coal-mining disasters and X-ray sources. They are Python
  scripts in `docs/tutorials` that run while the site is built. The cake, ship and coal-mining
  tutorials download their data. `pip install -e ".[docs]"` now also installs `myst-nb`,
  `jupytext`, `matplotlib` and `dynesty`.
- The coal-mining tutorial compares gamma, inverse Gaussian and beta-prime priors, each with prior
  means of 0.1, 1 and 10 disasters a year.
- **A new layout for the documentation**, with the Furo theme in the colours of the logo, a landing
  page with links to each part, the examples as an ordered series, a copy button on code, and a link
  from every page to its source. The page "Tutorial" is now "Core concepts". The `docs` extra
  installs `furo`, `sphinx-design` and `sphinx-copybutton` in place of `sphinx-rtd-theme`.
- **`MGFLinearModel`: several latent parameters behind one linear transformation.** The parameters of
  the observations are `offset + design @ Theta` with independent positive `Theta`, as in grouped
  regressions and models with positive random effects. It returns the evidence, joint posterior
  moments and the joint MGF, the posterior of a single latent parameter as an ordinary
  `MGFDerivative`, and the posterior CDF of a ratio of two of them. It reads `log_mgf_derivative`
  where a prior declares one.
- **`parameter_scale` on `MGFDerivative`, `post_predictive` and `update`.** Observation `i` then has
  the parameter `parameter_scale[i] * theta`, for any of the fourteen likelihoods. The default of 1
  is computed exactly as before.
- **A sixth built-in prior, `"inverse gaussian"`**, with mean `mu` and shape `lam`. The derivative of
  its MGF has a closed form at every real order, and so has its incomplete MGF.
- `MGFPrior.log_mgf_derivative`, an optional closed form for `log D^a M(t)` that a prior module may
  declare. The `gamma` and `inverse gaussian` priors do, and so do the priors above that have a closed
  form.
- **A fifth built-in prior, `"broken power law"`**: two power laws with slopes `gamma1` and
  `gamma2`, minimum `g1` and a break at `g2`. It supports every posterior quantity except on the
  `jax` backend, like the Pareto prior.
- **An example with real data.** `examples/ngc2516_xray_bpl.py` fits a broken power-law population
  to X-ray photon counts in the open cluster NGC 2516, with `dynesty` as the sampler. The data ship
  with the package in `jumufraktiv/data/ngc2516`. `pip install -e ".[examples]"` installs what the
  script needs, and `--save-figures DIR` writes the figures to files.
- `post_cdf`, `post_quantile`, `post_interval` and `post_sample` work after `update`. They raised
  `RuntimeError: Prior does not support incomplete MGF`.
- `MGFPrior` has two optional fields, `support` and `breakpoints`, which tell `method="auto"` where
  the density is positive and where it jumps or has separate modes. Declare them on a prior you build
  yourself. The built-in priors do.
- `method="auto"` compares the density of a prior you build yourself with the MGF you give for it,
  and raises a `ValueError` when they disagree by more than about 1e-7. It could leave out a narrow
  mode or a gap without a sign. Declare such a mode in `breakpoints`. An MGF that is less accurate
  than 1e-7 at the `t` in use is refused too, and can return `nan` there. The comparison takes a few
  milliseconds for each new point. No result of a built-in prior changes.
- `mgf` and `cgf` of every built-in prior accept arrays.
- `jumufraktiv.special` gains `log_upper_gamma_scaled`, `log_gammainc` and the SymPy function
  `Expint`.
- The README says which parameter `theta` is for each likelihood and lists the hyperparameters of
  each prior. The tutorial shows how to supply a prior of your own.

- **Two guards that stop a route returning a number it can prove is wrong.**
  `method='symbolic'` measures how far the differentiated MGF's terms cancelled
  and refuses below eight surviving digits. Against Uniform(0.5, 2) at `t = -1`
  the route used to return `3.60e+16` for a true `6.67e+06` at order 30. Gamma's
  terms never cancel, so the check never fires for a Gamma prior.

  `scipy` and `mpmath` check the derivative their kernel needs,
  `M^(floor(a)+1)`, at `t = 0`. It is infinite for a heavy-tailed prior once
  `floor(a)+1` reaches the moment bound, which the fixed grid cannot resolve.
  `mpmath` absorbs that one and is not refused. (PR 13f)

- **The posterior CDF, quantile, interval and sampling methods now work for
  every registry prior.** `post_cdf` needs the prior's incomplete MGF, and
  `post_quantile`, `post_interval` and `post_sample` are built on it, so the
  `uniform` and `heaviside` priors were losing four public methods at once,
  on every backend, behind a message that read as a statement about the
  mathematics. Both integrals are elementary. Verified against mpmath at 40
  digits: worst relative error 1.25e-15 over 42 `(t, u)` pairs for uniform and
  9.09e-16 over 24 for heaviside. (PR 13b)

- `MGFPrior.mgf_finite_below`, the supremum of `t` for which the prior's MGF
  is finite. Declared by each registry prior and consulted by `post_mgf`.
  Custom priors default to infinity. (PR 13b)

- `tests/test_documentation_runs.py`, which executes the README's code blocks,
  renders it the way PyPI does, checks its likelihood table against
  `LIKELIHOOD_REGISTRY`, and runs the docstring examples. (PR 13a)

- Docstrings for `MGFDerivative.is_symbolic`, `.value_numeric` and
  `.prior_has_iMGF`, and for the `MGFPrior` fields, which had been described
  only in their class's summary tables. (PR 13e)

- `MGFPrior.max_finite_moment`, the strict supremum of admissible derivative
  orders at `t = 0`: infinite for `gamma` and `uniform`, the tail index for
  `pareto`, `gamma2` for `broken power law`, and zero for the improper
  `heaviside` prior, which has no finite moments at all. Defaults to infinity for custom priors, deferring to the
  numerical result rather than guessing. Only consulted at `t = 0`; no moment
  condition is imposed anywhere else, since imposing one would wrongly reject
  the heavy-tailed priors the operator exists to support.

- **Unrecognised keyword arguments to `MGFDerivative` are now an error rather
  than a silently wrong answer.** The constructor split `**kwargs` against the
  *union* of every likelihood's parameter names and forwarded everything else to
  the derivative layer, where `**kwargs` absorbed it. Two ordinary mistakes were
  therefore silent:
  - a misspelling — `scal=2.0` instead of `scale=2.0` — left the likelihood on
    its default, giving a log-evidence wrong by 0.92 nats with no error and no
    warning;
  - a parameter valid for a *different* likelihood — `rho=` on a Poisson — was
    forwarded into the `ready` function and swallowed by its `**kwargs`.

  Accepted names are now derived from each likelihood's own signature, so the
  check cannot drift out of step with the likelihood modules and each likelihood
  is validated against its own parameters. Unknown arguments raise `TypeError`
  naming the offending key, suggesting a close match, and listing what is
  accepted.

- A test suite under `tests/`. Most assertions compare against closed-form
  references (the Gamma MGF and its derivatives, and the conjugate
  Gamma/Poisson posterior), and the three normative design principles are
  asserted directly with Hypothesis property tests.

- A `CI` workflow running lint, the test suite on Python 3.10–3.13, and a
  packaging check that builds both distributions, validates them with `twine`,
  and confirms a clean install imports. It runs on pull requests, which no
  previous workflow did.

- `pytest` and `ruff` configuration in `pyproject.toml`.

- `LICENSE` (MIT), `CITATION.cff` and this changelog.

- Complete PyPI distribution metadata in `pyproject.toml`: description, readme,
  `requires-python`, license, authors, keywords, classifiers and project URLs.

- Optional dependency groups: `examples`, `docs` and `dev`.

- `jumufraktiv._version`, a dependency-free single source of truth for the
  version, re-exported as `jumufraktiv.__version__` and read by the build
  backend.

- `CLAUDE.md` describing the architecture, design principles and conventions.

- Citation of the paper this package implements — Li, van Dyk & Autenrieth,
  "Using fractional derivatives to derive marginal densities",
  arXiv:2409.11167 — in `CITATION.cff`, the README and `CLAUDE.md`.

- A statement in `CLAUDE.md` of which fractional-derivative operator is correct
  and why the lower terminal at −∞ cannot be changed, together with a numerical
  policy.

- `registry.failed_prior_modules()`, reporting prior modules that failed to
  import and the exception that stopped each.

- `tests/test_likelihood_correctness.py`, checking the MGF-marginalisable
  criterion itself: that each module's own `a`, `b` and `log_c` reconstruct the
  true log density, `log L = log_c + a·log θ − b·θ`, against an independent
  `scipy.stats` reference across five orders of magnitude of `θ` and three
  sample sizes. The existing likelihood tests checked the *contract* — shapes,
  finiteness, additivity — so nothing would have caught a `b` off by a factor
  of two. All fourteen pass.

- `tests/test_deferred_construction.py`, covering backend resolution, the
  deferred representation, and construction of all fourteen likelihoods against
  the closed-form Gamma reference on every backend.

### Changed

- **The evidence of a model with an improper prior is refused.** `MGFDerivative.evidence()`, and
  `evidence()`, `clusters` and `log_constant` of `MGFLinearModel`, raise a `ValueError` for the
  `heaviside` prior. They returned a number that depended on the constant chosen for its density.
  Posterior quantities do not change, and the evidence of later data after `update` is still given.
  A posterior that is improper is refused by an error that says so. A prior built by hand with
  `max_finite_moment=0` is refused. An improper one has to set `is_proper=False`, and a proper one
  with no finite moment of positive order a tiny positive number such as `5e-324`.
- **`method="auto"` uses a prior's closed form for `D^a M(t)` where the prior declares one**, in place
  of integrating the density. This applies to the `gamma` and `inverse gaussian` priors, to the
  priors with a closed form under "Added", and to posteriors that started from any of them. For
  a gamma or inverse Gaussian prior and counts up to about 1000, the logarithms agree with the
  earlier ones to 2e-12. One derivative under a Gamma prior takes 0.05 ms, against 1 ms before.
- **The closed form of the `inverse gaussian` prior no longer slows down with the order.** At order
  1,000,000 it takes 0.2 ms, against 7.7 s before.
- Refreshed `README.rst` with the logo banner, status and citation badges, quick-navigation links,
  updated *Biometrika* 113(4) citation, and simplified quick start; aligned `pyproject.toml`
  development-status classifier to `4 - Beta`.
- Split the Sphinx API reference (`docs/api.rst`) into `docs/api/{core,likelihoods,priors,backends}.rst`,
  added `html_favicon` and a landing-page navigation card grid, fixed the `MGFDerivative`
  cross-reference in `docs/tutorials/pump_failure.py`, and standardised NumPyDoc/reStructuredText
  docstrings across the package.
- **`method="auto"` is faster.** For the built-in priors a single point takes 1 to 2 ms, 7 to 30
  times less than before, or more for the broken power law, and 1000 points under a Gamma prior take 0.05 s in place of 4.5 s. A
  posterior quantile takes 7 ms in place of about 1 s, and 100 draws from `post_sample` 0.01 s in
  place of 34 s. Building and updating a posterior no longer slows down with the counts, because the
  symbolic derivative is made only when it is read.
- **`method="auto"` raises where it has no reliable answer.** This covers a prior in which it finds
  no mass, an integral that does not converge, a density that is undefined or has underflowed under
  the mass, and a `t` at which the MGF diverges. It used to return a number, often `-inf`.
- **A backend that you name refuses a result it can show to be wrong**, and the message names
  `method="auto"`. The backends returned such numbers, including negative ones. For Uniform(0.1, 0.7)
  at order 7.5 and `t = -0.01`, `scipy` gave a log derivative of 10.345 where the value is -4.667.
  `MGFDerivative(method="symbolic")` follows the same rule: with a Uniform(0.5, 2) prior and a
  Poisson count of 20 it gave a log evidence of -33.1531 where the value is -33.1346, and now
  raises.
- **Built-in priors check their hyperparameters.** A missing, unknown or out-of-range one raises a
  `ValueError` that names it. `alpha = -1` for a Gamma prior was accepted, and a missing one gave a
  `KeyError`.
- **Data and known parameters that are not real numbers are refused**: masked entries, complex
  values, dates and durations. A masked array `[1, 2, (999)]` was read as `[1, 2, 999]`.
- A likelihood statistic beyond the range of double precision raises a `ValueError` that names the
  likelihood. The evidence was returned as `-inf`.
- NaN evaluation points and probabilities raise. `post_cdf(nan)` returned `-inf`.
- `tol` in `post_quantile` is now a tolerance on the logarithm of the smaller tail, so it is relative
  to `min(p, 1 - p)`. It was an absolute tolerance on the CDF. The default is still `1e-8`. Seeded
  draws move by about that amount.
- **`update` keeps the known parameters of the likelihood and the options of the backend.** Without
  `scale`, a Poisson update used 1.0 whatever the first posterior was built with. A parameter given
  as one value per observation is no longer matched by position to new observations: `update` and
  `post_predictive` ask for the new values.
- `post_quantile`, `post_interval` and `post_sample` refuse the three JAX `root_method` names, which
  always failed. `lower` or `upper` may be given alone.
- The root finders raise on a bracket without a sign change and when `maxiter` runs out.
  `solve_root` passes on an exception raised by the function it solves, and `"auto"` uses the NumPy
  methods only.
- `log=False` in the constructor affects `evidence()` and the attribute `value` alone. `log_abs` is set either way, and the
  other methods return the same numbers for both settings.
- A symbolic derivative is returned as the derivative itself whatever `log` is. With a free
  hyperparameter, `log=False` returned its exponential, 1.32478 where the derivative is 0.28125.
- Scalar requests to `mgfDerivative` give Python numbers on every backend. `jax` returned JAX arrays.
  The `ready*` functions return `a`, `b` and `log_c` as Python floats for every likelihood.
- `MGFPrior.as_MGFPrior` substitutes the values in `params` into the symbolic MGF and density, copies
  the dictionary, and supports `expint`.
- The printed symbolic MGF of the Pareto and broken power-law priors contains `Expint` in place of
  `expint`, and the symbolic density of the Pareto prior is a `Piecewise`.
- The status in the README is Beta.
- `CLAUDE.md` holds the current rules only. The reasons and measurements behind the design are in
  `docs/dev/history.md`.

- `ruff format` covers the whole tree, and CI checks it. (PR 14d)

- **An array of derivative orders is one quadrature on `method="auto"`**, for
  whole and fractional orders alike. The prior's density does not depend on the
  order, so it is evaluated once for the whole batch. (PR 14c)

- `mgfDerivative`'s array-order route declines anything it cannot evaluate as
  a number. A SymPy `Symbol` for `t` is not `None`, so a condition testing only
  `t is not None` admitted it and then failed inside `np.asarray`. A symbolic
  `t` remains unsupported package-wide -- a scalar order raises identically,
  because `t=None` rather than a free symbol is how a symbolic result is
  requested -- and the batched route simply does not add a second way to reach
  it. (PR 14c)

- **The Pareto prior's fractional derivative on `method="scipy"` is compiled.**
  Its MGF is written with the generalised exponential integral, which neither
  SciPy nor NumPy defines under the name SymPy uses, so every quadrature node
  was evaluated by symbolic substitution. `jumufraktiv.special` now supplies the
  function. (PR 14b)

- **The internal names are English.** `mitMGFprior` is now `MGFPrior`, its
  module `jumufraktiv/mitMGFprior_class.py` is `jumufraktiv/MGFPrior_class.py`,
  and its two constructors follow: `as_mitMGFprior` and `is_mitMGFprior` are
  `as_MGFPrior` and `is_MGFPrior`. The fourteen `bereit<Distribution>`
  functions are `each<Distribution>`, keeping them parallel to the `ready*`
  functions they sit beside — `ready*` aggregates over the sample, `each*`
  returns one entry per observation.

  A breaking change with no aliases, which is what pre-release means. The
  package name stays `jumufraktiv`: a distribution name is an identity and is
  expensive to change once published, while an identifier a caller types is
  not. (PR 14a)

- The two new incomplete MGFs are batched rather than looped: 4.5x faster at 10
  evaluation points and 620x at 10000, and flat rather than linear in between.
  (PR 13b)

- `docs/` gains `installation`, `tutorial` and `examples` pages, which the
  toctree referenced but which did not exist. (PR 13c)

- CI builds the documentation with `-W -E`, so any Sphinx warning fails the
  build. This replaces a counted baseline, which permitted swapping one defect
  for another; `-E` is needed because Sphinx skips unchanged pages and the
  warnings are emitted during the read being skipped. (PR 13e)

- `derivativeDispatch.resolve_backend` is now the single encoding of the
  backend matrix — order classification, `auto` resolution, per-row validation
  and the `bell`/`jax` reinterpretation. It was inline inside `mgfDerivative`,
  so nothing else could ask which backend would serve a request without
  re-deriving the rules, and the array-order branch bypassed it entirely.
  Requesting `bell` or `jax` for a fractional order now warns rather than
  printing, and says how to silence it.

- Registry errors are now actionable. A prior that is absent because its module
  failed to import says so, naming the module and the exception, rather than
  reporting an unqualified "not found". `registry.failed_prior_modules()`
  exposes the same information programmatically.

- `registry.initialize` no longer downgrades a failure of the `MGFdictionary`
  subpackage itself to a warning. That is an installation fault no caller can
  work around, and swallowing it produced a silently empty registry.

- `README.rst` is now valid reStructuredText. It was previously Markdown under
  an `.rst` extension, which rendered incorrectly on PyPI and when included by
  Sphinx.

- Corrected the README's likelihood list (fourteen are implemented, not
  thirteen — `HalfNormal` was missing) and its claim of unlimited prior
  support, which now describes the built-in priors and the custom-prior route.

- Declared the previously missing runtime dependencies `pandas` and `mpmath`,
  and added lower bounds to all runtime dependencies.

- Moved `.gitattributes` from `jumufraktiv/` to the repository root, where it
  applies to the whole tree, and extended it to cover notebooks and binaries.

- Consolidated the two documentation workflows, which shared a name, both fired
  on every push to `main`, and deployed by different mechanisms. The surviving
  workflow publishes through GitHub Pages' own deployment (the one actually
  serving the site) and additionally builds the docs on pull requests without
  publishing. The now-unused `gh-pages` branch can be deleted.

- Moved the example notebooks out of the installable package to a top-level
  `notebooks/` directory.

### Removed

- The obsolete `jumufraktiv/development_diary` scratch file.
- The `int_tol` argument of `post_predictive`. The constructor still takes it.
- `broken_power_law_logmgf`, a duplicate of `broken_power_law_cgf`.
- The `tol` argument of `fractionalDeriv_numeric_mpmath`, which was never read. Use `dps`.

- `jumufraktiv/tests/test_custom_features.py` and
  `jumufraktiv/tests/MGFPrior_test.py`. Neither was a test: both were
  print-driven scripts with no assertions that nothing executed, and
  `test_custom_features.py` had been dead since the `MGFDerivative`
  constructor stopped accepting string priors — it could only raise
  `TypeError`. Their coverage is now provided with assertions in `tests/`.

- `jumufraktiv/deprecated/` (four unreferenced modules: `evidence.py`,
  `numeric_integerDeriv_Torch.py`, `temporaty_backend_subs.py`,
  `temporaty_numeric_integerDeriv_Bell2.py`). Recoverable from git history.

- 85 build artefacts from version control that `.gitignore` already claimed to
  ignore: `__pycache__/`, `*.pyc`, `docs/_build/`, `.DS_Store` and
  `jumufraktiv.egg-info/`.

- `jumufraktiv/.vscode/settings.json`, which hardcoded a contributor's local
  conda interpreter path, and an empty `jumufraktiv/.Rhistory`.

### Fixed

The entries of this first list change results. Each gives a value before and after, on the log
scale unless it says otherwise. The values after were checked against closed forms or independent
quadrature.

- **Posteriors at counts above about 1e15.** The search for the peak stopped at the wrong place, because
  the log integrand rounds by more than one there. Pareto(3, 1) with one count of 1e18: the variance
  was 1e13 times too small, and the CDF was wrong too. Quantiles were wrong at a count of 1e16.
  Counts up to about 1e21 work now. Well above that, the variance raises an error.
- **`method="jax"` and `method="bell"` far from the origin.** Parts of the derivative fell below the
  smallest float64. Gamma(2, 3), ordinary scale: with `method="jax"`, the derivative of order 20 at
  `t = -1e17` was 1.5% too small, and that of order 5 at `t = -1e80` was 23% too small.
  `method="auto"` was not affected.
- **The MGF of the gamma prior outside its range.** With shape 3 and rate 3, `prior.mgf(4)` was -27. It
  raises an error now, as for the other priors, and the JAX version returns `nan`.
- **Posterior moments, MGF, CDF and predictive lost digits at a large order or rate.** Pareto with
  `alpha = 2.5`, `xi = 3`, a Poisson count of 2 and `scale=1e12`: the posterior mean was 3.00006 and is
  now 3 + 1.0e-12. `MGFLinearModel` and posteriors used as priors had the same defect. An explicit
  method raises a `ValueError` where its estimated error exceeds 1e-5. The evidence of an update with
  very large new counts still carries the rounding of `log c(y)`.
- **`MGFLinearModel` raised an `IndexError` for a design matrix of zero columns.** It is now a `ValueError`.
- **`method="auto"` found no mass for a prior with a narrow support.** Uniform(1.2, 1.5) with
  Poisson counts [1, 2, 3]: evidence `-inf` before, -4.738756 after.
- **`method="auto"` missed the mass near zero of a Gamma prior with a small shape.** Gamma(0.001, 0.001) with one count
  of 0: evidence -3.630339 before, -0.006909 after.
- **Central moments ignored a tail of very small probability that carries a high moment.** Pareto
  with `alpha = 2.5`, `xi = 1`, a Poisson count of 0 and `scale=1e-30`: the fourth central moment was
  2.4% off and now agrees with the closed form.
- **A moment of an order very close to the largest finite one could lose digits.** Pareto with
  `alpha = 1.5`, `xi = 1`, order 1.4999999985, by integration: a relative 4e-7 off before, refused
  after. The CDF and central moments of a gamma posterior with a shape below 1e-5 are refused too.
- **`method="auto"` depended on the unit of `theta`.** Pareto with `alpha = 2.5`, `xi = 1e12`, order 1
  at `t = -1e-12`: -9.787770 before, 26.479703 after.
- **`method="auto"` could miss the jump of the broken power law.** Slopes 1.3 and 2.7, `g1 = 0.5`,
  `g2 = 2`, counts [1, 2, 3]: evidence -5.452926 before, -5.452931 after.
- **Predictive and sequential results under a Pareto prior included mass below `xi`.** Pareto(2, 1)
  updated with [1, 2] and then [3]: total evidence -4.394449 before, -4.829500 after, which is the
  evidence of the three counts together. The predictive masses
  of the counts 0 to 59 after [1, 2, 3] summed to 1.545 and now sum to 1.
- **Predictive and sequential results were wrong for large counts or small rates.** Gamma(2, 3) after
  a count of 200, new count 0: -49.592265 before, -45.074997 after. New count 300 after a count of
  300: `-inf` before, -137.065606 after.
- **`post_mgf` was wrong for a uniform prior at large counts.** Uniform(0.5, 2), one count of 60,
  `r = 0.3`, ordinary scale: 2.6e+09 before, 1.804095 after. After `update`, `post_mgf` also returned
  numbers where the MGF diverges, and now raises there.
- **Quantiles were wrong near 0 and 1, and where `theta` is small.** For the Gamma(8, 6) posterior,
  `p = 1e-20` gave 0.019364 and gives 0.00198662, and `p = 1 - 1e-9` gave 5.865821 and gives 6.304515.
  For a Gamma(1, 1) prior and counts [1, 2, 3] with an exposure of 1e9 each, the 95% interval was
  9.15e-10 to 3.61e-09 and is 9.38e-10 to 4.35e-09.
- **A predictive density under a Pareto prior was wrong at `b(y) = 0`.** Pareto(5.5, 1), Normal data
  [1, 1] with `mean = 1`, new observations [1, 2]: first value -53.920013 before, -0.801155 after.
- **Moments under a prior supplied as expressions with `params` were wrong.** For a hand-built
  Gamma(2, 3) prior and counts [1, 2, 3], ordinary scale: `post_raw_moment([1, 2])` gave 3.086 and
  1.543 and gives 1.333 and 2, and the variance was 70.64 and is 0.2222.
- **Central moments lost their digits at large counts.** Gamma(2, 3), one count of 100000,
  `method="expectation"`, ordinary scale: order 3 was 6506.6 and is 3125.06, and order 4 was
  negative.
- **`log=False` lost the evidence at large counts.** Gamma(2, 3), one count of 200, ordinary scale: 0
  before, 4.378449e-119 after. The moment methods raised `TypeError`.
- **Slopes and shapes that are large or near an integer** gave wrong MGFs for the Pareto and broken
  power-law priors. Pareto(100, 1), order 0, `t = -300`, `method="symbolic"`: -186.81 before,
  -301.39 after.
- **Moments of a broken power-law prior between its two slopes** came out as `inf` on `symbolic` and
  `bell`. Slopes 1.3 and 2.7, `g1 = 0.5`, `g2 = 2`: `E[theta^2]` is 3.305737.
- **`bell` dropped cumulants below 2.2e-16.** Gamma(2, 1e6), order 20, `t = -1`: -243.848 before,
  -230.930 after. It also recovers cumulants that cancel, by evaluating them with up to 360 digits.
- **`mpmath` integrated to an absolute tolerance.** Gamma(2, 3), order 40.5, `t = -1000`: -175.6357
  before, -175.6096 after. For Uniform(0.1, 0.7), order 7.5, `t = -0.01` it returned 7.116 with a
  negative sign and returns -4.667241.
- **`scipy` depended on the unit of `theta`.** Gamma(2, 3e-9), order 0.02, `t = -1e-8`: -0.026727
  before, -2.560924 after.
- **`jax` underflowed.** Gamma(200, 1), order 3, `t = -100`: `-inf` before, -920.959575 after.
- **Burr XII, Dagum and Pareto statistics overflowed on the way to a representable value.** Burr XII
  with `known_shape = 8`, one observation of 1e44, Gamma(2, 3) prior: evidence `-inf` before,
  -116.448005 after.
- **Burr XII and Gompertz lost digits in `b(y)` for small observations.** Burr XII with
  `known_shape = 2`, one observation of 1e-7: 9.992e-15 before, 1.0e-14 after, ordinary scale.

These entries repair calls that failed or returned the wrong kind of object.

- A posterior of half-integer order can be updated with an even number of observations, and a prior
  supplied as numeric functions works with integer orders on `method="auto"`.
- `post_predictive` with `method="scipy"` or `"mpmath"` works when the combined order is whole.
- With a uniform or Pareto prior, `post_mgf`, predictive and update failed when every observation
  equals the known location, so that `b(y) = 0`.
- A copy of an `MGFDerivative` evaluates with its own attributes. After a change to `a` or `method`
  it used those of the original.
- `root_method="bisectioned-newton-np"` failed for every quantile.
- A symbol other than the canonical one gave a density or an MGF in two symbols.
- `post_central_moment` accepts any whole number as an order, such as `np.int64(2)`, and an empty
  list. `post_raw_moment` keeps the shape of an array of orders.
- NumPy scalars and 0-d arrays are accepted as known parameters of a likelihood.
- `each*` functions return new arrays. For three likelihoods they shared memory with the input.
- `bell` and `jax` accept an array `t` with `log=False`, and `jax` accepts order 0.
- In the X-ray example, the likelihood of the overlapping pair was `-inf` or too low for parameters
  far from the posterior. The evidence and the posterior do not depend on that region.
- `method="mpmath"` no longer changes the global precision of `mpmath`.
- An array of orders warns about an option that the chosen route does not read, as a single order
  does.

Earlier entries:

- **Both fractional routes returned nonsense at `t = 0` for any prior whose
  MGF has a removable singularity there.** Uniform and heaviside carry `t` in a
  denominator, so `M^(floor(a)+1)` reads 0/0 at the origin even though the
  value is finite. Against Uniform(0.5, 2) at order 1.5 the relative error was
  6.0e+05 for `scipy` and 5.2e+149 for `mpmath`, with no warning. Both now
  refuse and name `method='auto'`, which computes `E[Theta^a]` directly from
  the density and is exact to ~1e-16. Found while testing the guard above; it
  had never been recorded. (PR 13f)

- `cached_term_values` probes a compiled expression before trusting it, the
  same way `cached_lambdify` does — SymPy compiles Pareto's `expint` without
  complaint and the result raises `NameError` on the first call. (PR 13f)

- **The cancellation guard let complete cancellation through.** A sum of non-zero terms reaching exactly
  zero has lost every significant digit, and the true value cannot be zero
  because `D^a M(t) = E[Theta^a e^(t Theta)]` is strictly positive. Skipping
  it disabled the check where it mattered most; scoring only the surviving
  points was worse, because a batch with one fully cancelled point among two
  good ones reported 15.7 surviving digits and passed. (PR 13f)

- The guard blamed a removable singularity for a prior that has no symbolic
  MGF at all — one built from `mgf_backend`/`pdf_backend`, or the one
  `to_prior_object` produces for sequential updating. Such a prior cannot use
  a differentiating route at any `t`, and that route's own failure is the
  accurate report. (PR 13f)

- `cached_term_values` compiles its terms as a list rather than a
  `sympy.Matrix`. A term free of `t` — which a differentiated MGF may
  perfectly well have — evaluates to a scalar while its neighbours evaluate to
  arrays, and `Matrix` raises on that mixture instead of broadcasting.
  (PR 13f)

- **The API reference described twenty-five members twice, and invented two
  more.** Napoleon renders the NumPyDoc `Attributes` and `Methods` sections
  into `.. attribute::` and `.. method::` directives, which collide with the
  ones `autoclass :members:` already emits. The rendered page also gained
  attributes literally named `Properties` and `----------`, from a heading
  napoleon does not recognise being absorbed into the preceding section.
  Members are now documented on themselves. (PR 13e)

- **Six of the twelve signatures in `MGFDerivative`'s hand-written method
  table had drifted from the code**, `post_sample` never having learned about
  the `rng` argument that made it reproducible and `post_quantile` omitting
  six parameters. autodoc reads signatures from the code, so the table is
  gone rather than corrected. (PR 13e)

- Three inert parameters that the reference advertised as controls:
  `resolve_backend(prior=...)` and `tol` on the mpmath fractional backend, which
  are removed, and `tol` on the three JAX root-finders, which is kept for a
  uniform call from `solve_root` and documented as not read. (PR 13e)

- `MGFPrior.pdf_sym_func` is removed. It was read from a prior-spec key no
  prior module supplies and no code path consumed, so it was `None` on all
  four registry priors and on every hand-built one. (PR 13e)

- Three docstrings listed their parameters in an order the signature does not
  declare them in, `integerDeriv_numeric_jax` most visibly, whose signature
  begins `(t, prior, order)` while its documentation began with `order`. The
  suite now asserts the ordering across all 94 documented callables. (PR 13e)

- **`post_mgf` returned the value of a formula outside the domain where that
  formula is the MGF.** The Gamma(8, 6) posterior's is `(6/(6-r))**8`, finite
  only for `r < 6`; the even power kept it positive and plausible past the
  radius --- `25.63` at `r = 10` and `2.76e-10` at `r = 100`, where the answer
  is infinite. It now refuses, naming the largest admissible `r`. (PR 13b)

- **`post_mgf` returned `nan` at `r = b` for three of the four priors.** There
  `t = 0` and the value reduces to a raw moment. The uniform prior's MGF has
  `t` in a denominator so substitution is `0/0`; pareto and heaviside diverge
  and nothing refused. Uniform now returns the exact value and the other two
  raise. The origin routes through the expectation backend. (PR 13b)

- **The README's quick start raised `TypeError`.** `evidence()` became a bare
  log scalar and the README, both notebooks and ten of the twelve worked
  examples in the API reference were not updated with it. (PR 13a)

- `post_predictive` documented a symbolic-observation route whose branch could
  never succeed; it is now an explicit `NotImplementedError`. (PR 13a)

- `post_central_moment` described order 1 as "the mean"; it is
  `E[Theta - E[Theta]] = 0`. (PR 13a)

- The four symbolic paths wrapped every exception in `RuntimeError`, costing a
  deliberate refusal both its type and its advice. They now let
  `NotImplementedError` through. (PR 13a)

- `from_registry` rejected SymPy *numbers* as well as symbols. It now converts
  them, and refuses non-finite or unconvertible hyperparameters by name --- the
  latter used to build a prior whose every derived quantity was `0` or `nan`.
  (PR 13a)

- **The API reference documented 2 of the package's modules.** The `automodule`
  directives named modules bare rather than `jumufraktiv.`-qualified, so
  autodoc could not import them and silently produced nothing while the build
  exited zero. Now 26 modules, 73 functions, 32 methods and 43 attributes.
  (PR 13c)

- `html_theme` was assigned twice in `docs/conf.py`, so the declared
  `sphinx-rtd-theme` was inert and every build shipped alabaster. (PR 13c)

- Roughly 70 reStructuredText defects in docstrings --- unindented bullet
  continuations, formulae read as definition lists, and mathematical absolute
  bars read as substitution references. These were invisible until the
  `automodule` repair made the modules render at all. (PR 13c)

- Array evaluation points, array-valued derivative orders, the batched
  expectation route, the fixed-grid kernel, symbolic-path correctness, domain
  guards and `logminus`, `like_stats` de-duplication, the diagnostics policy,
  the symbolic-differentiation cache, and the public API surface. (PRs 4b, 4c, 4d, 5, 6a, 6b, 6c, 7, 8, 9,
  10, 12, 12a, 12b)

- **Two thirds of the backend matrix could not be reached through
  `MGFDerivative`.** `_build_derivative` called `mgfDerivative(..., t=None)`
  unconditionally, but only the `symbolic` backend can build a representation
  before an evaluation point is known — it differentiates the prior's MGF and
  returns an expression in `t`. Every numeric backend quadratures at a
  particular `t` and raised `ValueError: t must be provided` at construction.

  That took out `bell` and `jax` for integer orders, and every backend for
  fractional orders — so six of the fourteen likelihoods could not be used at
  all: `normal`, `halfnormal` and `levy` (`a = n/2`), `maxwell-boltzmann`
  (`a = 1.5n`), and `gamma` and `inverse gamma` (`a = Σ shape_i`, fractional
  for any non-integer shape).

  Numeric backends now defer: the class holds a thunk that runs the dispatcher
  once an evaluation point arrives. All nine (order type, backend) combinations
  now agree to 1e-8, and the whole inference API — density, CDF, MGF, moments,
  predictive — works on a fractional posterior.

- **`update` rejected the posteriors that could update, and accepted ones that
  could not.** Its guard tested `_is_symbolic`, whether the *result* at
  `t = -b` is an expression, which is `False` whenever the hyperparameters are
  numeric — the ordinary case. So `method='symbolic'` was refused while
  `method='auto'`, which resolves to the same backend, went through and
  returned the right answer. The test is now `_deriv_is_symbolic`, the
  representation, which is what `to_prior_object` actually requires.

  Its advice was wrong too: it suggested "choose a numeric method (jax, bell,
  scipy, mpmath)", and all four fail. `bell` raises "Prior does not provide a
  symbolic CGF", `jax` raises inside its tracer, and `scipy` and `mpmath`
  returned `-inf` — the tan-transform integrand's blanket
  `except Exception: return 0.0` turns a missing MGF into a zero at every
  quadrature node. A numeric posterior is now updated with `method='auto'` or
  `'expectation'`, and the other methods are refused with that advice.

- Corrected the density in `like_stats/Weibull.py`'s module docstring. It read
  `f(y; λ, ρ) = ρ λ^ρ y^{ρ-1} exp(-λ y^ρ)`, which is not a density — it
  integrates to `λ^{ρ-1}`, giving 2.0 at (ρ=2, λ=2) and 4.0 at (ρ=3, λ=2). It
  mixed the prefactor of one rate convention with the exponential of the other,
  and implied `a(y) = ρ` where the code correctly uses `a(y) = 1`. Only that one
  line was affected; every other statement in the module, and all of its
  arithmetic, used the correct convention. The existing tests exercised only
  `rho=1.0`, the single value at which `λ^ρ = λ` and the error is invisible.

- **Non-finite data and known parameters are now rejected.** `np.any(x <= 0)`
  is `False` for NaN, so a NaN passed every positivity guard in all fourteen
  likelihood modules and landed in `a`, `b` or `log_c`. It never reached the
  user as a NaN — it surfaced much later as an error naming the wrong thing
  ("Derivative at t=-b is negative" for Rayleigh, "t must be provided" for
  Normal, "cannot convert float NaN to integer" for Poisson). Rejection happens
  at the single point where values enter, and the message names the offending
  input. Infinities are covered too, and scalar known parameters — which took a
  separate branch that bypassed the check entirely — now go through the same
  guard.

- **A derivative order whose moment does not exist is rejected at `t = 0`.**
  The evaluation point is `t = -b`, so `b = 0` puts it at the origin, where
  `D^a M(0) = E[Theta^a]` and the moment must be finite. `b = 0` arises from
  ordinary data — every observation at the known mean (`laplace`, `normal`), at
  zero (`halfnormal`), or at the scale (`pareto`) — and is common once data is
  rounded. Previously this returned `inf` at order 2 and raised
  `TypeError: Cannot convert complex to float` at order 3 against a Pareto(2)
  prior, neither naming the cause.

- Removed a stray `from unittest import result` that shadowed a local name.

- `MGFPrior.from_registry` now initialises the registry. It previously read
  `PRIOR_REGISTRY` directly, so in a fresh process it raised
  `Unknown prior 'gamma'` — the registry was simply empty — unless some other
  registry function happened to have run first.

- Prior discovery is isolated per module. `MGFdictionary/paretoMGF.py` imported
  `torch` at module scope and the discovery loop aborted on the first module
  that raised, so a missing optional extra silently removed both `pareto` *and*
  `uniform` from the registry, leaving a warning in place of half the priors.
  Nothing in the package referenced the function that import supported, so the
  import was first made lazy and the function has since been deleted outright,
  along with the `torch` extra that advertised it. One module's failure no
  longer affects the rest either way.

- Two intra-package imports in `derivativeDispatch.py` were written without the
  package prefix, so they resolved only when the package directory happened to
  be on `sys.path` and raised `ModuleNotFoundError` under a normal install.
  This made the symbolic fractional backend and the near-integer interpolation
  path unreachable.

- `symbolic_fractionalDeriv` no longer depends on `func_timeout`, which is
  unbuildable against current setuptools (its `setup.py` reads the removed
  `install_layout` attribute). The module raised `ImportError` on import as a
  result, making the symbolic fractional backend unreachable for a second,
  independent reason. Replaced with a small `concurrent.futures` equivalent.

## [0.1.0]

Initial development version.
