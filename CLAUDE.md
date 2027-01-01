# CLAUDE.md

Rules and facts for working on this repository, for people and for Claude Code.

It states what is true of the code now. A change that makes a sentence here false updates
the sentence in the same pull request. What the code used to do, and the measurements behind
the design, are in `docs/dev/history.md`. `CONTRIBUTING.md` owns the workflow: commands in
detail, how to write tests, pull requests, style.

---

## What this package does

`jumufraktiv` performs Bayesian inference for the **MGF-marginalisable family** of
likelihoods: those whose joint density factorises as

```
L(θ; y) = c(y) · θ^a(y) · exp(−b(y)·θ)
```

For such a likelihood the marginal likelihood is an `a`-th derivative of the prior
moment-generating function `M`, evaluated at `t = −b`:

```
p(y) = c(y) · Dᵃ M(t) |_{t = −b}
```

`a` is the order of differentiation and `b` fixes the evaluation point. Because `a(y)` need
not be an integer, the derivative is in general **fractional**. Every other quantity
(posterior density, CDF, quantiles, moments, MGF, predictive density, sequential updates)
comes from the same object, so almost everything goes through one dispatcher.

`(a(y), b(y))` is **jointly** minimal-sufficient for `θ`. Write "the pair `(a, b)` is
jointly sufficient", never "the sufficient statistic `a`". For each built-in likelihood one
component is fixed by the sample size and the known parameters: `b` for Poisson, `a` for the
other thirteen.

Parameters are **strictly positive**. `θ > 0` is the condition that makes the defining
integral converge (see "The operator").

### Reference

> Li, S.-Y., van Dyk, D. A., & Autenrieth, M. *Using fractional derivatives to derive
> marginal densities* (2026). [arXiv:2409.11167](https://arxiv.org/abs/2409.11167)

Cite it in new docstrings that state the identity, and check it before changing any of the
mathematics. The README has the full citation. Theorem 4.1 characterises the family: a
likelihood is MGF-marginalisable **iff** it admits a gamma conjugate prior, i.e. iff it
factorises in exactly the form above. That is a testable criterion for anything added to
`LIKELIHOOD_REGISTRY`.

The paper also describes a second family, marginalisable by a derivative with lower terminal
**0** acting on `t^a M(log t)`, which covers Beta, Beta-prime and Dirichlet likelihoods.
That is a different operator, and this package does not implement it.

---

## The operator

`Dᵃ` is the **Liouville–Caputo fractional derivative with lower terminal at −∞**, written
`D^a_{(−∞)+}`. With `n = ⌊a⌋` and `γ = n+1−a ∈ (0,1]`:

```
Dᵃ M(t) = (1/Γ(γ)) ∫_{−∞}^{t} (t − x)^{γ−1} M^{(n+1)}(x) dx
```

**The lower terminal must not be changed.** The operator is required to satisfy
`Dᵃ e^{tθ} = θᵃ e^{tθ}`, which gives `Dᵃ M(t) = E[θᵃ e^{tθ}]` and hence the whole
construction. That property depends on the terminal being −∞, and on `θ > 0`: the inner
integral is a Gamma integral, convergent only for positive `θ`.

These alternatives are wrong:

- **Terminal 0 (ordinary Riemann–Liouville or Caputo).** The evaluation point is
  `t = −b(y) < 0`, so `∫₀ᵗ` runs backwards past the origin. Where it is defined it differs
  from the correct answer by a factor of the regularised incomplete gamma `P(1−a, θt)`.
- **The Riemann–Liouville form at −∞** (fractionally integrate, then differentiate). It has
  the right eigenfunction property, but it needs the prior's shape `c > γ` and **diverges**
  for priors with density mass piling up at `θ → 0`. Adaptive quadrature on the divergent
  integral returns a plausible wrong value without raising. The Caputo form differentiates
  first, which improves decay, and converges for all `c > 0`.
- **Requiring `E[Θ^{⌊a⌋+1}] < ∞`.** This is sufficient and not necessary at `t < 0`, where
  the exponential dominates any polynomial. Do not enforce it. It would reject heavy-tailed
  priors such as `pareto`, for which the identity holds.

**The one exception is `t = 0` exactly.** There the exponential is 1 and the identity
reduces to `Dᵃ M(0) = E[Θᵃ]`, so the moment has to exist. That boundary is reachable:
`b(y) = 0` whenever every observation sits at the value the likelihood subtracts, i.e.
`y ≡ mean` (laplace, normal), `y ≡ 0` (halfnormal), `y ≡ scale` (pareto). It has measure
zero for continuous data and is ordinary once data is rounded.

Admissibility at `t = 0` is a joint property of the order `a` and the prior. The same
`b = 0` is fine against a Gamma prior at every order and fatal against `pareto(α=2)` at
order 2. `like_stats` modules cannot see the prior, so they cannot decide it. The check is
`check_integral_exists` in `numeric_expectation.py`, which the dispatcher calls. The
constructors call it through `check_posterior_is_proper`, whose error says that the posterior
is improper.

The operator reads `M` only on `(−∞, t]`. It never needs `M` to the right of the evaluation
point, so it works for priors whose MGF exists only for `t ≤ 0`, Pareto and lognormal among
them.

---

## Architecture

```
                     ┌──────────────────────────────────┐
  user-facing  ───▶  │  MGFDerivative_class.py          │  inference API
                     │  (evidence, density, cdf, mgf,   │
                     │   moments, quantiles, samples,   │
                     │   predictive, update)            │
                     └────────────────┬─────────────────┘
                                      │  asks for Dᵃ M(t)
                     ┌────────────────▼─────────────────┐
  computation  ───▶  │  derivativeDispatch.py           │  backend selection
                     │   ├─ the prior's formula (auto)  │
                     │   ├─ numeric_expectation (auto)  │
                     │   ├─ symbolic_integerDeriv       │
                     │   ├─ numeric_integerDeriv_Bell   │
                     │   ├─ numeric_integerDeriv_JAX    │
                     │   ├─ symbolic_fractionalDeriv    │
                     │   ├─ numeric_fractionalDeriv_grid│
                     │   └─ numeric_fractionalDeriv_mpmath
                     └────────────────┬─────────────────┘
                                      │  reads MGF / CGF / density
                     ┌────────────────▼─────────────────┐
  data         ───▶  │  MGFPrior_class.py               │  prior container
                     │  registry.py + MGFdictionary/    │  prior registry
                     └──────────────────────────────────┘
```

| Beside the layers | Holds |
|---|---|
| `like_stats/` | the fourteen likelihood modules, which supply `a(y)`, `b(y)`, `c(y)`, and their shared input handling in `_common.py` |
| `MGFLinearModel_class.py` | several latent parameters behind `β = d + R Θ`. It splits the evidence into derivatives for one parameter each and refuses what does not split, unless `approximation="laplace"` allows an approximation. `clusters` reports the parts |
| `laplace_approximation.py` | the corrected Laplace approximation of one cluster, and the importance sampling that checks it. `docs/approximate_clusters.rst` states the errors, which `tests/benchmarks/laplace_errors.py` measures |
| `posterior_table.py` | the posterior density integrated over a grid of cells, for central moments, upper tails, quantile brackets, the CDF of a ratio and the one-dimensional integrals of `laplace_approximation.py`. `CentredPosterior`, for ratios of derivatives whose logarithms are large |
| `root_finding.py` | vectorised bisection and Newton solvers, NumPy and JAX |
| `special.py` | incomplete-gamma functions on the log scale, `expint`, the SymPy function `Expint` |
| `symbols.py`, `logsum.py`, `symbolic_cache.py` | canonical SymPy symbols, log-space subtraction, memo of derivatives and compiled functions |
| `numeric_symbolic_decision.py` | whether SymPy or JAX supplies the cumulants for `bell` |
| `data/`, `docs/tutorials/` | the NGC 2516 counts, and the tutorials. The cake, ship and coal-mining tutorials download their data. `choosing_prior.py` and `derivative_routes.py` are guides, listed in `docs/index.rst`. The others are listed in `docs/examples.rst` |
| `examples/`, `notebooks/` | a longer script for the NGC 2516 counts, the two notebooks |
| `proofs/` | Lean proofs of the exact identities. `proofs/THEOREM_MAP.md` has each result in words and names its Python code and its tests. `docs/_ext/proofs.py` builds the pages in `docs/proofs/` from it and from `proofs/STATEMENTS.md`, which Lean writes. `tests/test_proofs_page.py` fails on a name that does not exist. In the sdist and not in the wheel |

**Layer rules**

- `MGFDerivative` differentiates nothing itself: it asks `mgfDerivative`. The exceptions are
  `PosteriorTable` and `CentredPosterior`, which integrate the posterior density with
  `numeric_expectation`. A central moment as a difference of raw moments, an upper tail
  as `1 − CDF`, and a ratio of two derivatives with large logarithms lose their digits, and
  no backend offers those integrals.
- `MGFLinearModel` asks `mgfDerivative` for every derivative, except in a ratio of two with
  large logarithms. It looks at whether a prior declares a closed form only to choose between
  an expansion and one quadrature. A cluster that it approximates goes to
  `laplace_approximation`, which reads the prior's log density. An approximation is never
  used without `approximation="laplace"`, always warns, is refused where its estimated error
  exceeds `MAX_ERROR`, and gives the evidence alone.
- `derivativeDispatch` reads priors through the `MGFPrior` interface only. It must not know
  which distribution it is handling.
- Priors never import from the inference layer.
- `like_stats` modules are pure functions of the data. They know nothing about priors or
  derivatives.

---

## Design principles

These are **normative**. New code must satisfy them, and tests assert them.

1. **Symbol–numeric principle.** The return type depends only on whether unresolved symbols
   remain, never on which code path was taken. If `t` is `None` or free symbols survive
   substitution, return a `sympy.Expr`. Otherwise return a number, or a NumPy array for an
   array request, whichever backend ran.

2. **Log principle.** In the numeric state, whether a function returns `(log_abs, sign)` or
   a plain value depends only on the `log` argument, never on the backend or on whether the
   input was scalar or an array. A symbolic result is the quantity itself, whatever `log`
   says.

   Which of the two log shapes a posterior quantity uses is fixed by whether it can be
   negative. Everything the package returns is non-negative by construction, because
   `Dᵃ M(t) = E[θᵃe^{tθ}] > 0`, except a central moment of odd order: with Poisson counts
   [1, 2, 3], a Uniform(0.5, 2) prior gives `μ₃ = −0.0219` and a Gamma(2, 3) prior gives
   `+0.0741`. So `post_central_moment` returns a pair and the other methods return the log
   alone. A negative value anywhere else is a numerical failure and is **raised**.

3. **Tuple-vectorisation principle.** Evaluation points are the pair `(t, u)`. Both are
   broadcast to a common shape and evaluated as one batch. A function that accepts array `t`
   must accept array `u` and broadcast the two. "As one batch" is a claim about cost as well
   as shape. `tests/test_batch_evaluation.py` counts calls to the prior's density and fails
   if they grow with the number of points.

---

## Canonical symbols

Import from `jumufraktiv.symbols`. Never redefine them locally: SymPy substitution then
fails to match, without an error.

| Symbol  | Meaning                                       |
|---------|-----------------------------------------------|
| `t`     | MGF / CGF transform variable                  |
| `theta` | latent parameter (positive)                   |
| `r`     | posterior-MGF variable                        |
| `u`     | truncation point for the incomplete MGF (CDF) |
| `q`     | moment order                                  |

Hyperparameters are created with `symbols.param(name)`, which carries the
`real=True, positive=True` assumptions SymPy needs to simplify.

---

## Backend matrix

`resolve_backend` is the single place this table is encoded. `mgfDerivative` calls it to
dispatch, and anything that needs to know how a request will be served asks it.

| Order type | Valid `method`                             | `auto` resolves to |
|------------|--------------------------------------------|--------------------|
| integer    | `analytic`, `expectation`, `symbolic`, `bell`, `jax` | `symbolic` |
| fractional | `analytic`, `expectation`, `symbolic`, `scipy`, `mpmath` | `scipy` |
| symbolic   | refused                                    | refused            |

**With a numeric `t`, `auto` uses the closed form a prior declares, and the expectation
route where there is none.** This holds for both order types. `mgfDerivative` applies the
rule after `resolve_backend` has answered, because only there is `t` known.
`resolve_backend` answers `symbolic` or `scipy` for `auto` because it settles the
representation. Without `t`, `auto` returns an expression at an integer order and raises at a
fractional one.

- An order counts as integer when `|order − round(order)| < int_tol` (default `1e-12`).
  A SymPy number such as `sp.Integer(2)` works with `auto` and `symbolic`. The other
  methods refuse it, so convert it first.
- An order that carries free symbols is refused by decision. `sp.diff(expr, t, n)` needs a
  concrete `n`, and `a(y)` is always numeric because it comes from data.
- `bell` or `jax` at a fractional order is read as `integer_method`, with `scipy` as the
  method and a warning.
- `numeric` is another name for `expectation`. `canonical_method` makes the replacement, and
  the constructors store its result in `method`.
- `integer_method` (`symbolic`, `bell`, `jax`) selects the backend for the integer
  derivative inside `scipy` and `mpmath`.
- `symbolic` at a fractional order returns a closed form for the gamma and gamma mixture
  priors and raises `NotImplementedError` naming the prior where SymPy finds none.
- `jax` cannot serve the Pareto and broken power-law priors, whose MGFs need the exponential
  integral at real order, or the truncated log-uniform prior, which supplies no JAX form. It
  raises `NotImplementedError`.
- `BACKEND_OPTIONS` lists the tuning options and `ROUTE_OPTIONS` says which route reads
  which. An unknown option raises `TypeError`. An option that the chosen route does not read
  gives a `UserWarning`.

**An explicit `method=` is never replaced by another.** It can refuse.

### The closed forms

A prior may declare `log Dᵃ M(t)` as `log_mgf_derivative=f`, with `f(order, t)` for every
real order, or as `log_mgf_integer_derivative=f` for whole orders only. `CONTRIBUTING.md`
says what the function must do. The properties `integer_derivative_shortcut` and
`fractional_derivative_shortcut` of `MGFPrior` and `MGFDerivative` give the one that serves
each kind of order, or `None`.

- Every registry prior declares one for every real order, except the lognormal, Weibull,
  Burr XII and truncated normal priors, which declare none. That of the uniform prior gives
  `nan` for `t b > 500`.
- They cover the complete MGF. The incomplete one, and with it the posterior CDF, goes to
  the expectation route under `auto` and is refused under `analytic`.
- `auto` integrates the density at each point where the closed form gives `nan` or an
  infinity. `analytic` refuses there, and `expectation` never calls a closed form.
- That of the beta-prime prior is a trapezoidal rule with a fixed number of nodes, which gives
  `nan` where the sums over every third node disagree with it.
- That of the tempered stable prior is a contour integral by the trapezoidal rule, at whole
  orders too. It gives `nan` where the rule with twice the step disagrees with it.
- For a hand-built prior, the density is compared with the MGF at `t = 0` before the first
  use of a closed form, because the other posterior quantities integrate the density.

### The expectation route

`Dᵃ M(t) = E[θᵃ e^{tθ}] = ∫ θᵃ e^{tθ} p(θ) dθ`. The integrand is positive, so it cannot
cancel, and the route needs only the density. Those are the reasons it is the default for a
prior without a closed form.
`expectationDeriv` integrates in `log θ` on the prior's `support`, split at its
`breakpoints`: it scans for the mass, locates the peak of the integrand on each piece, and
subdivides until every requested point meets the tolerance on its own.

- `tol` is a relative tolerance per point, default `1e-10`. Rounding in the density is
  measured, and a point is refused where it exceeds `1e-2`.
- It raises when it finds no mass, does not converge, or meets a density that is undefined
  or has underflowed under the mass.
- An undeclared mode or gap narrower than a scan step, 0.25 in `log θ`, can be missed. A
  prior with one must declare `breakpoints`. `_check_against_mgf` compares a hand-built
  density with its MGF and reports most omissions. It allows for the rounding of the
  caller's formula, and skips a point where that formula has no value. It cannot see a part
  that is negligible at the points compared and matters at a high order.
- Give it a log density where possible. `p(θ)` underflows in the tails.
- At `t = 0` most of `E[Θᵃ]` can lie beyond the largest float64 when `a` is close to the
  tail index. `_add_tails` adds that mass from the measured power law. A longer integration
  range cannot replace it.

### When an explicit backend refuses

Where the prior has mass the answer is positive and finite, so a result that is negative,
zero, infinite or nan is never returned: `_check_result_is_possible` raises and the message
names `method='auto'`. `_check_request` first refuses what no route can answer: non-finite
`t` or order, nan `u`, `u` with `complete=True`, `t` past `mgf_finite_below`, and an order
whose moment does not exist at `t = 0`. Beyond those:

- **`symbolic`.** Differentiating an MGF whose CGF alternates in sign gives a sum whose
  leading digits cancel. The diagnostic is `Σ|term| / |Σ term|`, whose `log10` is the number
  of digits lost. Fewer than 8 surviving digits is a refusal. Gamma's ratio is 1 at every
  order, so the guard never fires for it. Uniform(0.5, 2) at `t = −1` is served to order 13
  and refused above.
- **`scipy`** measures the same loss in the integer derivative it integrates.
- **`mpmath` and `bell`** keep more digits and recover a cancelling sum. `mpmath` checks its
  own error estimate. `bell` evaluates the cumulants from SymPy with 40 digits and repeats
  with more, up to 360, until two evaluations agree. Agreement alone is not enough,
  because `1 + erf(t)` is exactly 0 at every precision too low for it, so each sum also
  checks that 17 of its digits are left. Both can take minutes where much cancels.
- **`jax`, and `bell` with cumulants from JAX,** evaluate at four neighbouring points and
  refuse where the values do not lie on a smooth curve.
- **`scipy` and `mpmath` at `t = 0`** need `M^{(n+1)}(0)`. Both refuse where the MGF has a
  removable singularity there (uniform). `scipy` also refuses where `E[Θ^{n+1}]` diverges.

### The representation held by `MGFDerivative`

Only `symbolic` can be built before `t` is known. The method `_deriv_numeric` runs the
dispatcher at a given `t`, and every representation has it. Where `resolve_backend` answers
`symbolic`, `_deriv_is_symbolic` is true and `_deriv` is also available as an expression.
Under `auto` that expression is built when it is first read, because a derivative of order
several hundred takes seconds to minutes and no numeric result uses it.

- With numeric hyperparameters, a numeric evaluation point always goes through the
  dispatcher. Never substitute it into `_deriv`: the result can cancel.
- `_is_symbolic` says that the evidence is an expression, because hyperparameters are free.
  `_deriv_is_symbolic` says that the derivative is available as an expression in `t`. They
  are different questions.
- The normalising constant is stored as `log_abs` whatever `log` says. `log` decides only
  what `evidence()` returns and whether `value` is set.

---

## Priors

A prior module in `MGFdictionary/` registers a factory with `@register_prior("name")`. The
factory reads its hyperparameters with `registry.read_hyperparameters`, which refuses
missing, unknown and out-of-range values by name, and returns `make_prior_spec(...)`.
Discovery is automatic for any module whose filename contains `MGF`. Import optional heavy
packages lazily, so that a missing one cannot stop other priors from registering.

`params` is keyword data for `from_registry` and must be numeric. A value is a number, or a
one-dimensional sequence of numbers where the factory names the hyperparameter in
`read_hyperparameters(..., sequences=...)`. The prior stores it as a float or a tuple of
floats. A prior with free hyperparameters is built by hand with `as_MGFPrior`.

A specification must hold a numeric density. Every other form is optional:

| Form | Without it |
|---|---|
| `logpdf_func` or `pdf_func` | refused. One is enough, and the log density is preferred |
| `mgf`, `cgf` | computed from the density by `expectationDeriv` at order 0 |
| `mgf_sym` | `symbolic` and `bell` refuse, `scipy` and `mpmath` do unless `integer_method="jax"`, and so do `t=None` and a symbolic `post_mgf` |
| `mgf_jax`, `cgf_jax` | functions that raise `NotImplementedError`, so `jax` refuses, and `bell` at order 0 and with JAX cumulants |
| `pdf_sym` | a symbolic `post_density` refuses |
| `imgf`, `logimgf`, `imgf_jax`, `logimgf_jax`, `imgf_sym` | the CDF refuses explicit differentiating methods and a symbolic `u` |
| `log_mgf_derivative`, `log_mgf_integer_derivative` | the derivative is integrated |

The lognormal, Weibull and Burr XII priors supply the density alone, numeric and symbolic.
The beta-prime and generalized inverse Gaussian priors add `log_mgf_derivative`. The
truncated normal prior adds the numeric CGF. None of the six has a form to differentiate:
SymPy writes the truncated normal's MGF with `erfc`, whose derivatives cancel, and `scipy`
can then return a wrong number without an error. The power and truncated log-uniform priors
supply no form of the incomplete MGF.

The tempered stable prior has every form of the MGF except the incomplete one. It has no
symbolic density. Its numeric density is a table of Chebyshev coefficients, computed once
for each `alpha`.

A refusal names the prior and `method='auto'`, through `missing_formula` in
`MGFPrior_class.py`. `_is_registered` says that a prior came from the registry, whose modules
vouch for the normalisation, the support and the MGF. Those are checked on a prior built by
hand. Do not infer it from the presence of a form.

Declare all four domain fields. They are properties of the prior that the inference layer
cannot work out. Without them some results are refused and some can be wrong.

| Field | Meaning |
|---|---|
| `max_finite_moment` | strict supremum of orders with a finite moment, read at `t = 0` only |
| `mgf_finite_below` | supremum of `t` with `M(t) < ∞` |
| `support` | smallest interval outside which the density is 0 |
| `breakpoints` | jumps, kinks and mode separators inside the support |

| Prior | `max_finite_moment` | `mgf_finite_below` | `support` | `breakpoints` |
|---|---|---|---|---|
| gamma | ∞ | `beta` | (0, ∞) | |
| gamma mixture | ∞ | smallest of `beta` with a positive weight | (0, ∞) | from `_breakpoints` |
| inverse gaussian | ∞ | `lam / (2 mu²)` | (0, ∞) | |
| pareto | `alpha` | 0 | (`xi`, ∞) | |
| uniform | ∞ | ∞ | (`a`, `b`) | |
| heaviside (improper) | 0 | 0 | (`k`, ∞) | |
| power (improper) | 0 | 0 | (0, ∞) | |
| truncated log uniform (improper) | 0 | 0 | (`lower`, ∞) | |
| broken power law | `gamma2` | 0 | (`g1`, ∞) | (`g2`,) |
| lognormal | ∞ | 0 | (0, ∞) | |
| weibull | ∞ | 0, `1 / scale` or ∞, for `shape` below, at or above 1 | (0, ∞) | |
| beta prime | `b` | 0 | (0, ∞) | |
| generalized inverse gaussian | ∞ | `psi / 2` | (0, ∞) | |
| truncated normal | ∞ | ∞ | (`lower`, ∞) | |
| burr xii | `c * k` | 0 | (0, ∞) | |
| tempered stable | ∞ | `lam` | (0, ∞) | |

The defaults for a custom prior are ∞, ∞, unknown and none. They defer to the numerical
result.

- The symbolic density must be zero outside the support, as a `Piecewise`. The default route
  integrates the density, and an update multiplies the symbolic one.
- `post_cdf`, and `post_quantile`, `post_interval` and `post_sample` built on it, need the
  **incomplete MGF**, `M(t, u) = ∫_{−∞}^{u} e^{tx}p(x)dx`. The expectation route integrates it
  from the density of any prior. The other methods differentiate the prior's formula for it,
  which a hand-built prior does not have. Test with `has_iMGF()`.
- Log-scale functions (`cgf`, `logimgf`, `logpdf_func`) stay finite where the quantity
  underflows, and take arrays.
- Freeze a SciPy distribution once in the factory. `pdf_func` and `logpdf_func` are called
  at every quadrature node, and building an `rv_frozen` takes longer than evaluating it.
- Add the prior to the README's table, to the groups and the tables of
  `docs/tutorials/choosing_prior.py`, and its reference data to `tests/prior_references/`,
  from which the suite takes its prior cases.

**An improper prior** declares `is_proper=False`. Its density has an infinite integral, so
its constant factor is arbitrary. `mgf`, `cgf` and the other forms hold the unnormalised
Laplace transform `∫ e^{tθ} p(θ) dθ`, because the backends read them and the constant cancels
in posterior quantities. `unnormalized_laplace_transform` is the public name of that transform,
and it refuses a proper prior.

- `MGFPrior` sets `max_finite_moment` to 0 and `mgf_finite_below` to at most 0. A transform
  that is finite at some `t < 0` leaves the infinite mass in the upper tail, so no moment
  exists. A module declares `mgf_finite_below` and leaves out `max_finite_moment`.
- The three in the registry are one kernel, a power of `θ` above a lower limit, and share the
  closed form `special.log_power_kernel_derivative`.
- `refuse_improper` guards the evidence: `evidence()` of both classes, and `clusters` and
  `log_constant` of `MGFLinearModel`. There is no way to opt in. `log_abs`, `value` and
  `value_numeric` stay readable. They are documented as the derivative `D^a M(-b)`, and hold
  the constant of the density. Posterior quantities are ratios of them or of `_log_evidence`.
- A posterior is proper, so a `_PosteriorPrior` is a proper prior and the evidence after an
  update is available.

**A posterior used as a prior** is a `_PosteriorPrior`. After any number of updates it holds
the first prior and three numbers (total order, total rate, log normaliser), because the
posterior is the first prior times `θ^order e^{−rate·θ}` over a constant. Its density stays
in log space, it hands on `support` and `breakpoints`, and `mgf_finite_below` moves up by
`b`. It lacks the forms the first prior lacks. With a `CentredPosterior` it also has no
closed form and no symbolic form.

**The origin.** The uniform MGF has `t` in a denominator, so its expression reads 0/0 at
`t = 0` where the value is finite. Values at the origin come from its closed form or from the
expectation route.

---

## Likelihoods

Each `like_stats/X.py` exports exactly three functions:

- `readyX(data, **kwargs) -> {'a', 'b', 'log_c'}`, aggregated over the sample.
- `eachX(data, **kwargs) -> {'a', 'b', 'log_c'}`, one entry per observation, for the
  vectorised predictive.
- `cX() -> sympy.Expr`, the symbolic normalising constant.

A new likelihood goes into `LIKELIHOOD_REGISTRY` in `MGFDerivative_class.py` **and** into
the README's table, which a test compares with the registry.

Entry points read their data with `_sample` and each known parameter with
`_known_parameter`, both from `like_stats/_common.py`, and are decorated with
`@_finite_statistics("Name")`. All values pass through `_extract_1d`, which
checks dimension and finiteness, and `_as_float_array`, which checks masks and type. A
module that implements any of that itself is a regression, and `tests/test_dimensionality.py` asserts that none does.

**Parameterisation is part of the claim.** Whether a likelihood is MGF-marginalisable
depends on the parameterisation. The factorisation must hold in
the particular `θ` that the package treats as unknown:

```
f(y; σ) = (y/σ²)·exp(−y²/(2σ²))

  in the rate θ = 1/σ² :  y·θ·exp(−θy²/2)      c(y)·θ^a·exp(−bθ) with a = 1, b = y²/2
  in the scale σ       :  (y/σ²)·exp(−y²/2σ²)  the exponent is −b/σ², which does not fit
```

Every `like_stats` module states its parameterisation in the module docstring. Read it
before comparing against any reference density.

**The `like_stats` modules are author-verified.** A discrepancy with an external reference
is far more likely a parameterisation mismatch on the checker's side than a defect.
`CONTRIBUTING.md` says what to check before reporting one.

---

## Conventions

**Imports** are fully qualified within the package: `from jumufraktiv.symbols import t`. A
bare `from symbols import t` works only when the package directory is on `sys.path`.

**Where an explanation goes depends on its reader.**

| reader | wants | where it goes |
|--------|-------|---------------|
| someone calling `help(f)` or reading the Sphinx page | what it does, what the arguments mean, and any caveat that changes how they would call it | the docstring |
| someone editing the next line | why the code is shaped this way, and what a plausible simplification would break | a short inline `#` comment |
| someone reviewing the change | what was wrong, by how much, and what fixed it | the commit message, the pull request, `CHANGELOG.md` |

A docstring is NumPyDoc and carries the contract and any limitation that is **still true**.
It describes what the code does. It carries no repository history: no pull request numbers,
no "this used to", no before and after tables. The same holds for module docstrings, which
may carry design rationale. `int(round(order))  # noqa: RUF046` with one line saying why the
cast is needed is the model for an inline comment.

Do not add `Attributes` or `Methods` sections that list a name `autodoc` can see. Napoleon
turns them into directives, and Sphinx then describes the member twice. `Parameters` are
listed in signature order. Tests check both.

**Mathematical statements are held to the standard of the paper.**

- Do not weaken a joint statement into a marginal one.
- Use the reference's terminology. The operator is the Liouville–Caputo derivative with
  lower terminal −∞. "Weyl" is a defensible name for the same object and is not the one to
  use.
- Name what is claimed about what: which variable is differentiated, which is integrated,
  what is held fixed, and over what domain the statement holds.

**Naming.** Identifiers are English. The package name stays `jumufraktiv`. `ready*`
aggregates over the sample and `each*` returns one entry per observation. Do not introduce a
third spelling for that distinction.

**Diagnostics.** Library code uses `logging` and `warnings`, never `print`, and has no
`if __name__ == "__main__":` block. `tests/test_diagnostics_policy.py` enforces both. Use
`warnings.warn(..., stacklevel=2)` when the caller's result is affected, so that the warning
names the caller's line, and `logger.debug` when recording which branch was taken.

**Errors.** Catch narrowly. Never let a broad `except` turn a failure into a warning or a
wrong number. Where the code knows that a number is wrong, raise and say what to do instead.
`NotImplementedError` means a deliberate refusal, and wrappers let it through unchanged.
Let no other type through: SymPy raises `ValueError` and `TypeError` for its own conversion
failures, and those get the wrapper.

**Lint.** `ruff check` and `ruff format` cover the whole tree, and no directory has an
exemption. A new exemption needs an argument. `lint.allowed-confusables` names the Greek
letters and the minus sign, so a look-alike hyphen in an error message is still caught.

---

## Commands

```bash
pip install -e ".[dev]"            # development install
pytest -m "not slow" -x -q         # quick pass, while working
pytest                             # full suite, before committing
ruff check --no-cache .            # lint
ruff format --check .              # formatting
python -m sphinx -W -E -b html docs docs/_build/html      # needs ".[docs]", runs the tutorials
python tests/benchmarks/bench_vectorisation.py            # timings, never collected
python tests/benchmarks/laplace_errors.py                 # error tables, never collected
```

`CONTRIBUTING.md` has the doctest and notebook commands and the reasons for the flags. Run
one long suite at a time.

`tests/test_packaging.py` builds in the working tree and leaves `jumufraktiv.egg-info`,
whose `SOURCES.txt` makes later builds include files that `MANIFEST.in` no longer names.
Delete that directory before testing a change to `MANIFEST.in`.

---

## Testing

Run the suite from the repository root. The rules for writing tests are in
`CONTRIBUTING.md`: closed-form or mpmath references written in the test, never another path
of the package, and a new test seen to fail without the fix. In short, by subject:

| Subject | Files in `tests/` |
|---|---|
| the default route | `test_analytic_route`, `test_closed_form_derivatives`, `test_default_quadrature`, `test_batch_evaluation`, `test_array_order` |
| named backends | `test_explicit_backends`, `test_fixed_grid_kernel`, `test_symbolic_*`, `test_cancellation_guard`, `test_deferred_construction`, `test_dispatch_imports`, `test_timeout` |
| posterior quantities | `test_analytic_reference`, `test_posterior_*`, `test_sequential_update`, `test_incomplete_mgf`, `test_mgf_domain`, `test_numerical_guards` |
| several latent parameters | `test_linear_model`, `test_laplace_approximation` |
| priors | `test_prior_functions`, `test_broken_power_law`, `test_*_prior` and `test_*_priors` (one kind of prior each), `test_registry`, `test_open_registry` (priors without some of their forms), `test_special_functions` |
| likelihoods and input | `test_likelihood_*`, `test_dimensionality`, `test_input_validation`, `test_constructor_kwargs` |
| the package as a whole | `test_design_principles`, `test_public_surface`, `test_diagnostics_policy`, `test_no_unreachable_code`, `test_documentation_runs`, `test_packaging`, `test_ngc2516_example`, `test_tutorials` |
| shared references | `canonical.py` (the Gamma/Poisson problem, `PRIOR_PARAMS`, `registry_prior`), `conftest.py` (closed forms), `likelihood_reference.py` (densities and known parameters of the fourteen likelihoods), `laplace_reference.py` (clusters and their integrals), `prior_references/` (one module per registry prior) |

**The command that collects a fixture decides which `conftest.py` holds it.**
`pytest --doctest-modules jumufraktiv` collects from the package directory and never
loads `tests/conftest.py`. The repository-root `conftest.py` is an ancestor of both trees,
so it holds the doctest namespace.

**Known defects** are strict `xfail` tests in `tests/test_known_broken.py` and entries in
"Open items" below. `CONTRIBUTING.md` describes the mechanism. No defect is recorded there
now.

**Costs are asserted by counting**, for example calls to the prior's density, never by the
clock. A wall-clock limit fails at random when it is tight and detects nothing when it is loose.

### Testing hazards

- **`filterwarnings = ["error"]` changes the code path.** A NumPy overflow warning is an
  exception under pytest only, so a numeric path can abort and fall back there and run on
  for a user. A test of a path that can overflow must not depend on the warning filter.
- **`per-file-ignores` can hide what `ruff check --select` is asked for.** Use `--isolated`
  to see the violations of one rule.
- **An installed copy can hide the checkout.** `docs/conf.py` puts the checkout first on
  `sys.path`, and other commands import what is installed. Install with `pip install -e .`,
  and print `jumufraktiv.__file__` when two commands disagree.

---

## Numerical policy

**The fixed grid** (`method="scipy"`). With `z = s·e^u`, where the length `s` is read off
the prior at each evaluation point, the kernel becomes `e^{γu} du`. The integrand then
decays exponentially on the whole real line, where a uniform trapezoid rule converges
geometrically. Gauss–Jacobi and product-integration rules are not needed.

**Near-integer orders** have an exact treatment. As `a → (n+1)⁻`, `γ → 0` and the answer is
`(1/Γ(γ)) × (a diverging integral)`. Subtracting a function with the same value at `z = 0`
and a known weighted integral removes the divergence, because `∫₀^∞ z^{γ−1}e^{−z}dz = Γ(γ)`.
With `s = 1`:

```
Dᵃ M(t) = M^{(n+1)}(t) + (1/Γ(γ)) ∫ e^{γu} [ M^{(n+1)}(t − e^u) − M^{(n+1)}(t)·e^{−e^u} ] du
```

The bracket is `O(z)` near zero, so the left tail decays like `e^{(γ+1)u}` independently of
`γ`. The left endpoint of the grid is computed from that rate. Interpolating in the order is
not a substitute.

**Subtraction in log space** goes through `logsum.logminus`, which switches between
`log(−expm1(−d))` and `log1p(−exp(−d))` at `d = log 2` (Mächler 2012). Where the difference
of two integrals can be written as one integral over the interval between them, use that:
`special.log_upper_gamma_scaled(a, z, span)` does it for the Pareto and broken power-law
priors, and for the derivatives of the uniform prior at `t ≤ 0` and of the heaviside and
truncated log-uniform priors.

**A ratio of two derivatives** (a raw moment, the posterior MGF, the predictive, the CDF, the
evidence of an update) is the exponential of a difference of two logarithms, and its relative
error is their absolute one. At `a = 2`, `b = 1e12` and a prior that starts at 3 they are
about 3e12, which leaves four digits. `digits_lost` in `posterior_table.py` estimates the
loss from the sizes of `log Dᵃ M(t)`, `a log a` and `a log|t|`. Past `1e-10`, `auto` and
`expectation` use `CentredPosterior`, which integrates `(θ/θ₀)^a e^{t(θ−θ₀)} p(θ)` with `θ₀`
at the peak and adds `q log θ₀ + r θ₀` for the changes `q` and `r` of the order and the
point. Every other method raises above `MAX_LOSS`. Pass `q` and `r` themselves, because
`t + r` rounds.
In `MGFLinearModel` a large power of `d + R θ` loses digits at a rounded `θ` in the same way,
so `_weighted` divides it by its value and slope at `θ₀`, and the slope joins the order.

- A `_PosteriorPrior` with such a normaliser holds a `CentredPosterior` in `_centred` and
  declares no closed form. Its own density, evaluated at a rounded `θ` on the side of a narrow
  peak, has few digits, so `over_first_prior` and `expectationDeriv` integrate the first prior.
- `MGFLinearModel` takes `θ₀` near the peak of its own posterior, which can be far from that
  of a posterior used as its prior.
- The result carries the rounding of the prior density, as every integral does, and is
  refused above `1e-2`.

**Quantiles are solved in log space.** Below the median `post_quantile` solves
`log F(x) = log p`, above it `log(1 − F(x)) = log(1 − p)`, and `tol` is a tolerance on that
logarithm. `F(x) − p` is flat wherever `F` underflows. Where `1 − F` is below 1e-4 it comes
from `PosteriorTable`. The bracket and the starting point come from the same table, so a
quantile costs one or two evaluations of the CDF.

**Central moments** are integrals of `(θ − μ)^k` over the posterior table. The binomial
formula in raw moments is used only for an explicit `numerator_method`, for free
hyperparameters, and at `b = 0` with a heavy-tailed prior. It raises once rounding leaves
too few digits.

**Compiling expressions.** Use `cached_lambdify`, which compiles with
`[LAMBDIFY_NAMESPACE, "scipy", "numpy"]`. NumPy alone has no `lowergamma`, `uppergamma`,
`polygamma` or `Ei`, and neither SciPy nor NumPy supplies the exponential integral at real
order under the name SymPy writes. SymPy compiles an unknown name without complaint, and the
function raises `NameError` when it is called, so pass a `probe`: a compiled function is
called once at setup and discarded if that fails. Values that overflow, underflow or are nan
in float64 are recomputed by SymPy, so the compiled path can skip work and never change an
answer.

**Precision of SymPy numbers.** Float64 coefficients of a differentiated expression have
lost what cancelled, and evaluating them with more digits does not bring it back.
`widen_floats` raises the precision of the coefficients before differentiation, which is
what `bell` and `mpmath` do.

**No absolute thresholds.** `θ` has a unit, and cumulants, evidences and densities scale
with powers of it. A test such as `abs(x) < 1e-300` or a step of 1 in `θ` makes the result
depend on that unit.

---

## Caching

Symbolic differentiation is memoised in `symbolic_cache.py`. Library code calls
`cached_diff`, never `sp.diff`: a prior's MGF is one fixed expression once its
hyperparameters are substituted, and every quantity and every quadrature node asks for the
same few derivatives of it.

The key is the expression object. Its `srepr` costs far more to build. The choice is
correct only because SymPy's equality is precision-aware: `Float(9.0, 53) == Float(9.0, 24)`
is `False`, so a derivative computed at one precision is never returned for another.
`tests/test_symbolic_cache.py` asserts the property. If it ever fails, the key must become
`srepr`.

No invalidation is needed. An expression is immutable and its derivative is a pure function
of it. `clear_derivative_cache()` exists for tests and for releasing memory.

---

## Open items and decisions

Settled:

- **`jax` and `pandas` stay mandatory dependencies.** `jax` is used only when a caller names
  it (`method="jax"`, `integer_method="jax"`, a JAX `root_method` of `solve_root`), or when
  `bell` takes its cumulants from JAX. It does that for `cgf_method="jet"` or `"grad"`, for a
  prior without a symbolic CGF, and where the symbolic cumulants are large.
- **The internal names are English, with no aliases for the earlier ones.**
- **The cake, ship and coal-mining tutorials download their tables.** The tables come from the R
  packages lme4, MASS and boot, which have their own licences, so this package does not carry a
  copy.

Open. None is scheduled:

- A list of length one gives a float from `post_predictive`, and from `post_mgf` where
  `_deriv_is_symbolic` is true. The other methods return an array.
- Poisson counts need not be whole. `y!` is then `Γ(y+1)`, and the result is not a
  probability.
- Replace the `(log_abs, sign)` pair with a small result type. Both parts are Python floats,
  so the `mpmath` backend returns float64 precision whatever `dps` is.
- The unit of `xEroi.txt`, and the terms of use of the NGC 2516 files, are to be confirmed.
  See `jumufraktiv/data/ngc2516/README.md`.
