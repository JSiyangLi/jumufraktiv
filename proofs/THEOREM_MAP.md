# Theorem map

Each result in words and as a formula, with its conditions, the Python code that uses it and the tests
that check the code. $M$ is the moment-generating function (MGF) of the prior $\mu$, and $D^a M$ is its
derivative of real order $a$. The names after "Lean" are in the namespace `Jumufraktiv`, and
[`STATEMENTS.md`](STATEMENTS.md) gives each of them in words and in Lean.

The documentation is built from this file. It adds a search box and a map of which result uses which.

## The derivative of the MGF

### The derivative is an integral over the prior

The derivative of order $a$ of the moment-generating function is the integral of $\theta^a e^{t\theta}$
over the prior. The order can be any real number of zero or more, and the prior can be improper.

$$ D^a M(t) = \int \theta^a\, e^{t\theta}\, \mu(d\theta) $$

- **Holds when:** the prior has only positive values, and $M$ is finite at $t$. A prior of finite mass meets
  the second condition at every $t \le 0$.
- **Used by:** `mgfDerivative` in `derivativeDispatch.py`, which chooses a method for the left side, and
  `numeric_expectation.py`, which computes the right side.
- **Tested by:** `test_closed_form_derivatives.py::test_a_declared_closed_form_is_the_derivative`,
  `test_explicit_backends.py::test_values_and_types_do_not_depend_on_the_backend`
- **Lean:** `caputoDeriv_priorMgf`, `priorMgf`, `integrable_exp_of_nonpos`

### One definition for every real order

At a whole order $D^a$ is the ordinary derivative, taken from the left. At any other order $a > 0$ it is the
Liouville-Caputo derivative with lower limit $-\infty$, where $n$ is the smallest whole number above $a$.

$$ D^a f(t) = \frac{1}{\Gamma(n-a)} \int_0^\infty u^{n-a-1}\, f^{(n)}(t-u)\, du $$

- **Holds when:** at a whole order $n$, the derivative from the left is the ordinary one for every function
  with $n$ continuous derivatives around $t$. For $M$ this is every $t$ below the last point where $M$ is
  finite.
- **Used by:** `mgfDerivative` in `derivativeDispatch.py`, which sends whole and fractional orders to
  different backends.
- **Tested by:** `test_explicit_backends.py::test_values_and_types_do_not_depend_on_the_backend`
- **Lean:** `caputoDeriv`, `caputoDeriv_natCast_of_contDiffAt`, `caputoDeriv_natCast_priorMgf`

### An exponential is multiplied by a power

The derivative of order $a$ multiplies $e^{t\theta}$ by $\theta^a$. This property makes the order of the
derivative match the power of $\theta$ in the likelihood.

$$ D^a e^{t\theta} = \theta^a\, e^{t\theta} $$

- **Holds when:** $a \ge 0$ and $\theta \ge 0$.
- **Used by:** `numeric_fractionalDeriv_grid.py` and `numeric_fractionalDeriv_mpmath.py`, which compute the
  integral in the definition.
- **Tested by:** `test_fixed_grid_kernel.py::test_cases_the_old_kernel_got_right_are_unchanged`
- **Lean:** `caputoDeriv_exp`, `integrableOn_iteratedDeriv_exp`

### One integral for every fractional order

The integral that defines the fractional derivative gives the same value with every whole number $n > a$.
The left integral is finite exactly when the right one is.

$$ \frac{1}{\Gamma(n-a)} \int_0^\infty u^{n-a-1}\, M^{(n)}(t-u)\, du
= \int \theta^a\, e^{t\theta}\, \mu(d\theta) $$

- **Holds when:** the prior has only positive values, $M$ is finite at $t$, and $n > a$.
- **Used by:** `numeric_fractionalDeriv_grid.py` and `numeric_fractionalDeriv_mpmath.py`, which use
  $n = \lfloor a \rfloor + 1$.
- **Tested by:** `test_fixed_grid_kernel.py::test_cases_the_old_kernel_got_right_are_unchanged`,
  `test_explicit_backends.py::test_mpmath_is_accurate_for_a_small_value`
- **Lean:** `integral_iteratedDeriv_priorMgf`, `integrableOn_iteratedDeriv_priorMgf_iff`

### When the derivative exists

Below the last point where $M$ is finite, every derivative exists. At the last point, which is $t = 0$ for a
heavy-tailed prior, the derivative of order $a$ exists exactly when the integral is finite. If it exists at one
order, it exists at every lower order.

$$ D^a M(0) \text{ exists} \iff \int \theta^a\, \mu(d\theta) < \infty $$

- **Holds when:** the prior has only positive values, and $M$ is finite at the point.
- **Used by:** `check_integral_exists` in `numeric_expectation.py`, which refuses an order whose integral is
  infinite.
- **Tested by:** `test_broken_power_law.py::test_an_integer_moment_between_the_slopes`,
  `test_broken_power_law.py::test_a_fractional_moment_between_the_slopes`
- **Lean:** `integrable_rpow_mul_exp`, `integrable_rpow_of_le`,
  `differentiableWithinAt_iteratedDerivWithin_priorMgf_iff`, `Example.differentiableWithinAt_heavyTail_iff`

### The derivatives are positive

Every derivative of $M$ that exists is above 0. A negative value or a zero in a calculation is therefore a
numerical failure.

$$ D^a M(t) > 0 $$

- **Holds when:** the prior has only positive values and is not zero, $M$ is finite at $t$, and the integral of
  $\theta^a e^{t\theta}$ is finite.
- **Used by:** `_check_result_is_possible` in `derivativeDispatch.py` and `MGFDerivative._store_result`, which
  refuse any other value.
- **Tested by:** `test_posterior_summaries.py::test_an_impossible_normalising_constant_is_refused`
- **Lean:** `caputoDeriv_priorMgf_pos_iff`

### The Riemann-Liouville derivative can be infinite

The Riemann-Liouville derivative integrates first and differentiates afterwards. Its integral is infinite for a
constant that is not 0, and for a gamma prior whose shape $\alpha$ is at most $\gamma$. The Liouville-Caputo
derivative of a constant is 0.

$$ \int_0^\infty u^{\gamma-1}\, M(t-u)\, du < \infty \iff \alpha > \gamma $$

- **Holds when:** the prior is the gamma distribution with shape $\alpha$ and rate $\beta$, $t < \beta$ and
  $\gamma > 0$.
- **Used by:** nothing in the package, which does not have the Riemann-Liouville derivative.
- **Tested by:** none
- **Lean:** `caputoDeriv_const`, `not_integrableOn_const`, `integrableOn_priorMgf_gammaMeasure_iff`

## From the prior to the evidence

### The evidence is a derivative of the MGF

The evidence is the integral of the likelihood over the prior. For the likelihood $c\,\theta^a e^{-b\theta}$ it
is $c$ times the derivative of order $a$ of the moment-generating function at $-b$.

$$ \int c\, \theta^a e^{-b\theta}\, \mu(d\theta) = c\; D^a M(-b) $$

- **Holds when:** the prior has only positive values, and $M$ is finite at $-b$. The prior may be improper.
- **Used by:** `MGFDerivative.evidence`
- **Tested by:** `test_analytic_reference.py::test_evidence_matches_closed_form`,
  `test_deferred_construction.py::TestConstruction::test_evidence_matches_the_closed_form`
- **Lean:** `integral_kernel`, `integral_prod_kernel`, `Example.caputoDeriv_flat`

### Several observations have one likelihood

The likelihoods of several observations multiply to one likelihood of the same form. The constants multiply,
and the orders and rates add up.

$$ \prod_i c_i\, \theta^{a_i} e^{-b_i\theta}
= \Big(\prod_i c_i\Big)\, \theta^{\sum_i a_i}\, e^{-(\sum_i b_i)\,\theta} $$

- **Holds when:** $\theta > 0$.
- **Used by:** the functions in `like_stats/`, which return the sums for each likelihood.
- **Tested by:** `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`
- **Lean:** `prod_kernel`, `kernel`

### The evidence is positive when it is finite

An infinite evidence means that the posterior does not exist. Otherwise the evidence is above 0, except for a
prior with all its mass at 0.

$$ 0 < \int c\, \theta^a e^{-b\theta}\, \mu(d\theta) < \infty $$

- **Holds when:** the prior gives positive mass to the positive numbers, $c > 0$, and the integral is finite. It
  is finite for $a \ge 0$ when $M$ is finite at a point above $-b$.
- **Used by:** `MGFDerivative._store_result`, which refuses an evidence of 0 or below.
- **Tested by:** `test_posterior_summaries.py::test_an_impossible_normalising_constant_is_refused`
- **Lean:** `integral_kernel_pos_iff`, `integrable_kernel`, `integral_kernel_dirac_zero`

## Likelihoods

### Poisson counts

Independent counts $y_i$ with means $E_i\theta$ have a derivative of whole order as their evidence. The order is
the total count, and the exposures $E_i$ add up.

$$ p(y) = \prod_i \frac{E_i^{y_i}}{y_i!}\; M^{(\sum_i y_i)}\Big(-\sum_i E_i\Big) $$

- **Holds when:** the prior has only positive values, and $M$ is finite at $-\sum_i E_i$.
- **Used by:** `like_stats/Poisson.py`, `MGFDerivative.evidence`
- **Tested by:** `test_analytic_reference.py::test_evidence_matches_closed_form`
- **Lean:** `poisson_eq_kernel`, `integral_prod_poisson`, `Example.evidence_flat`

### Gamma observations with an unknown rate

Observations $y_i$ from gamma distributions with known shapes $\alpha_i$ and the rate $\theta$ have a derivative
of real order $\sum_i \alpha_i$ as their evidence.

$$ p(y) = \prod_i \frac{y_i^{\alpha_i-1}}{\Gamma(\alpha_i)}\; D^{\sum_i \alpha_i} M\Big(-\sum_i y_i\Big) $$

- **Holds when:** the prior has only positive values, $M$ is finite at $-\sum_i y_i$, $\alpha_i > 0$ and
  $y_i > 0$.
- **Used by:** `like_stats/Gamma.py`, `MGFDerivative.evidence`
- **Tested by:** `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`
- **Lean:** `gammaPDFReal_eq_kernel`, `integral_prod_gammaPDFReal`, `Example.evidence_gammaLikelihood`

## The posterior

### The posterior is a distribution

The posterior has the density $L(\theta) / \int L\, d\mu$ with respect to the prior. Its total mass is 1 exactly
when the evidence is finite.

$$ \pi(d\theta \mid y) = \frac{c\, \theta^a e^{-b\theta}}{c\; D^a M(-b)}\, \mu(d\theta) $$

- **Holds when:** the prior gives positive mass to the positive numbers, and the evidence is finite.
- **Used by:** `MGFDerivative.post_density`, which multiplies by the density of the prior.
- **Tested by:** `test_analytic_reference.py::test_post_density_matches_conjugate_gamma`
- **Lean:** `posterior`, `isProbabilityMeasure_posterior`, `isProbabilityMeasure_posterior_kernel_iff`,
  `integral_posterior`, `integrable_posterior_iff`, `posterior_prod_poisson`, `posterior_prod_gammaPDFReal`

### Moments of the posterior

The moment of real order $q$ of the posterior is a ratio of two derivatives at the same point.

$$ \mathbb{E}[\theta^q \mid y] = \frac{D^{a+q} M(-b)}{D^a M(-b)} $$

- **Holds when:** the prior has only positive values, $M$ is finite at $-b$, and the evidence and the integral of
  $\theta^{a+q} e^{-b\theta}$ over the prior are finite.
- **Used by:** `MGFDerivative.post_raw_moment`
- **Tested by:** `test_analytic_reference.py::test_post_raw_moment_matches_conjugate_gamma`,
  `test_posterior_digits.py::test_a_large_order`
- **Lean:** `integral_rpow_posterior`, `integrable_rpow_posterior_iff`, `Example.posterior_half_moment`

### The MGF of the posterior

The moment-generating function of the posterior is a ratio of two derivatives of the same order.

$$ \mathbb{E}[e^{r\theta} \mid y] = \frac{D^a M(r-b)}{D^a M(-b)} $$

- **Holds when:** the prior has only positive values, $M$ is finite at $-b$ and at $r - b$, and the evidence is
  finite.
- **Used by:** `MGFDerivative.post_mgf`
- **Tested by:** `test_analytic_reference.py::test_post_mgf_matches_conjugate_gamma`,
  `test_sequential_update.py::test_the_mgf_at_the_end_of_its_domain_after_an_update`
- **Lean:** `priorMgf_posterior`, `Example.posterior_mgf_flat`

## Several parameters

### Groups with one parameter each

With independent priors, the evidence of observations in groups is a product with one factor for each group $j$.
The sums $A_j$ and $B_j$ of the orders and rates run over the observations of the group.

$$ p(y) = \prod_j c_j\; D^{A_j} M_j(-B_j) $$

- **Holds when:** each observation depends on the parameter of one group, and $M_j$ is finite at $-B_j$ for
  every group of order $A_j \ne 0$. The priors are σ-finite, as every prior with a density is.
- **Used by:** `MGFLinearModel.evidence` and `MGFLinearModel.clusters`
- **Tested by:** `test_linear_model.py::test_a_block_design_is_a_product_over_groups`
- **Lean:** `integral_pi_prod_comp`, `integral_pi_prod_kernel`, `Example.evidence_groups`
- **Limits:** an observation that depends on several parameters, or has an offset, is not covered.

### Poisson regression with group effects

Poisson counts with means $E_i e^{x_i\cdot\beta}\, \theta_{g(i)}$ have the same product form for known
coefficients $\beta$.

$$ A_j = \sum_{g(i)=j} y_i, \qquad B_j = \sum_{g(i)=j} E_i\, e^{x_i\cdot\beta} $$

- **Holds when:** the priors of the group effects are independent, σ-finite and on positive values, and $M_j$ is
  finite at $-B_j$ for every group with a count above 0.
- **Used by:** `MGFLinearModel.evidence`, with the entries $E_i e^{x_i\cdot\beta}$ in `design`.
- **Tested by:** `test_linear_model.py::test_a_block_design_is_a_product_over_groups`
- **Lean:** `integral_pi_poisson_regression`, `Example.evidence_regression`

### A group without observations

A group without observations has the factor 1, so the model can leave its parameter out.

$$ D^0 M_j(0) = 1 $$

- **Holds when:** the prior of the group is a probability distribution.
- **Used by:** `MGFLinearModel`, which leaves out a parameter that is in no row.
- **Tested by:** `test_linear_model.py::test_a_parameter_in_no_row_is_not_integrated`
- **Lean:** `group_factor_eq_one`

## Priors

### Gamma prior

The derivative of every real order has a closed form for the gamma distribution with shape $\alpha$ and rate
$\beta$.

$$ D^a M(t) = \frac{\Gamma(\alpha+a)}{\Gamma(\alpha)}\, \beta^\alpha\, (\beta-t)^{-\alpha-a} $$

- **Holds when:** $t < \beta$ and $a \ge 0$.
- **Used by:** `gamma_log_mgf_derivative` in `MGFdictionary/gammaMGF.py`
- **Tested by:** `test_closed_form_derivatives.py::test_a_declared_closed_form_is_the_derivative`,
  `test_closed_form_derivatives.py::test_the_gamma_closed_form_next_to_its_edge`
- **Lean:** `caputoDeriv_gammaMeasure`, `priorMgf_gammaMeasure`

### The gamma prior is conjugate

Under a gamma prior the posterior is the gamma distribution with shape $\alpha + a$ and rate $\beta + b$.

$$ \theta \mid y \sim \mathrm{Gamma}(\alpha + a,\; \beta + b) $$

- **Holds when:** $\alpha + a > 0$ and $\beta + b > 0$.
- **Used by:** `MGFDerivative.post_density`
- **Tested by:** `test_analytic_reference.py::test_post_density_matches_conjugate_gamma`,
  `test_analytic_route.py::test_an_update_keeps_the_closed_form`
- **Lean:** `posterior_gammaMeasure`, `posterior_prod_poisson_gammaMeasure`,
  `integral_prod_poisson_gammaMeasure`, `Example.posterior_gamma`

### Beta-prime prior

The beta-prime distribution with shapes $a$ and $b$ and scale $s$ has derivatives in terms of Tricomi's function
$U$, which is defined by its integral. At $t = 0$ they are the moments, which are finite for $q < b$.

$$ D^q M(t) = s^q\, \frac{\Gamma(a+b)\,\Gamma(a+q)}{\Gamma(a)\,\Gamma(b)}\; U(a+q,\, 1+q-b,\, -st) $$

- **Holds when:** $t < 0$ and $q > -a$.
- **Used by:** `beta_prime_log_mgf_derivative` in `MGFdictionary/betaPrimeMGF.py`, which evaluates the same
  integral.
- **Tested by:** `test_beta_prime_prior.py::test_the_derivatives_of_the_mgf`
- **Lean:** `caputoDeriv_betaPrimeMeasure`, `tricomiU`, `integrableOn_tricomiU`, `tricomiU_add_one`,
  `integral_rpow_betaPrimeMeasure`, `integrable_rpow_betaPrimeMeasure_iff`,
  `caputoDeriv_betaPrimeMeasure_zero`, `Example.caputoDeriv_betaPrime`
- **Limits:** the proof does not cover that `hyperu` in SciPy or mpmath is this integral.

### The beta-prime density has mass 1

The beta-prime density with shapes $a$ and $b$ and scale $s$ integrates to 1.

$$ \int_0^\infty \frac{(\theta/s)^{a-1}\,(1+\theta/s)^{-a-b}}{s\,B(a,b)}\, d\theta = 1 $$

- **Holds when:** $a$, $b$ and $s$ are positive.
- **Used by:** `beta_prime_logpdf` in `MGFdictionary/betaPrimeMGF.py`
- **Tested by:** `test_beta_prime_prior.py::test_the_log_density`
- **Lean:** `betaPrimePDF`, `betaPrimeMeasure`, `isProbabilityMeasure_betaPrimeMeasure`

## Not proved

- Observations that depend on several latent parameters or have an offset.
- The joint posterior of several latent parameters.
- The predictive distribution, and that updating in steps gives the posterior of all the data.
- The derivatives of the incomplete moment-generating function, which is the integral up to a point $u$ and
  gives the CDF of the posterior.
- The closed forms of the priors other than the gamma and the beta-prime distribution.
