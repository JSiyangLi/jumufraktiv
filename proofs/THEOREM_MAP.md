# Theorem map

Each result in words and as a formula, with its conditions, the Python code that uses it and the tests
that check the code. The names after "Lean" are in the namespace `Jumufraktiv`, and
[`STATEMENTS.md`](STATEMENTS.md) gives each of them in words and in Lean.

These symbols and terms have the same meaning in every result, unless the result says otherwise:

- **Prior $\mu$:** the distribution of the unknown parameter $\theta > 0$ before the data. A proper prior has
  the total mass 1. An improper prior has an infinite total mass.
- **Moment-generating function (MGF):** $M(t) = \int e^{t\theta}\, \mu(d\theta)$. If $M$ is finite at $t$, it is
  finite at every smaller point. The last point where $M$ is finite is the largest such $t$, if there is one.
- **Heavy-tailed prior:** a proper prior whose MGF is infinite at every $t > 0$.
- **Derivative $D^a M$:** the derivative of the order $a$. A whole order is 0, 1, 2 and so on, and $M^{(n)}$ is
  the ordinary derivative of the whole order $n$. At other orders it is the Liouville-Caputo derivative.
- **Moment of order $q$:** the integral of $\theta^q$ over a distribution.
- **Likelihood:** the probability or the density of the data for a given $\theta$. In the package it has the form
  $c\,\theta^a e^{-b\theta}$ with a constant $c$, an order $a$ and a rate $b$.
- **Evidence:** the integral of the likelihood over the prior.
- **Posterior:** the distribution of $\theta$ given the data $y$. It is the prior times the likelihood, divided
  by the evidence.
- **$\sigma$-finite prior:** its range can be divided into a sequence of sets with finite mass. Every prior with a
  density is $\sigma$-finite.

## From the prior to the evidence

### Derivatives of the moment-generating function are integrals

Let $M$ be the moment-generating function of a prior $\mu$ on positive values. Its derivative of any real order $a$ is an integral over the prior. Each ordinary derivative of $e^{t\theta}$ multiplies it by $\theta$. The derivative of order $a$ multiplies it by $\theta^a$, also when $a$ is not whole. The formulas for the evidence and the posterior follow from this identity. At a whole order, and below the last point where $M$ is finite, the derivative is the ordinary one. A prior of finite mass has a finite $M$ at every $t \le 0$.

$$ D^a M(t) = \int \theta^a e^{t\theta}\, \mu(d\theta) $$

- **Holds when:** the prior has only positive values and $M$ is finite at $t$. The prior may be improper. The point $t$ may be the last point where $M$ is finite. The derivative of a whole order is taken from the left.
- **Used by:** `mgfDerivative` in `derivativeDispatch.py`, and `numeric_expectation.py`, which computes the integral
- **Tested by:** `test_analytic_reference.py::test_integer_derivative_matches_closed_form`, `test_default_quadrature.py::test_unlike_points_do_not_hide_each_other`, `test_default_quadrature.py::test_a_request_larger_than_one_block_keeps_its_order`, `test_broken_power_law.py::test_an_integer_moment_between_the_slopes`
- **Lean:** `priorMgf`, `caputoDeriv_priorMgf`, `caputoDeriv_natCast_priorMgf`, `integrable_exp_of_nonpos`, `Example.flat`, `Example.caputoDeriv_flat`
- **Limits:** where the integral is infinite, the derivative does not exist, and Lean gives both sides the value 0. The package raises an error there. The package uses orders $a \ge 0$ only. For $a < 0$ the left side is an integral of $M$.

### When a derivative exists

Below the last point where $M$ is finite, every derivative exists. At the last point itself a derivative can fail to exist. This point is $t = 0$ for a heavy-tailed prior. The derivative of order $n + 1$ from the left exists exactly when the integral of $\theta^{n+1} e^{t\theta}$ is finite. If the integral is finite at one order, it is finite at every smaller order down to 0.

$$ M^{(n)} \text{ has a derivative from the left at } t \iff \int \theta^{n+1} e^{t\theta}\, \mu(d\theta) < \infty $$

- **Holds when:** the prior has only positive values and $M$ is finite at $t$
- **Used by:** `max_finite_moment` of `MGFPrior`, the strict upper bound of the orders with a finite moment, and `check_integral_exists` in `numeric_expectation.py`, which refuses the other orders at $t = 0$
- **Tested by:** `test_mgf_domain.py::test_the_origin_is_refused_when_the_moment_diverges`, `test_mgf_domain.py::test_a_moment_below_the_bound_is_still_admitted_at_the_origin`, `test_broken_power_law.py::test_an_integer_moment_between_the_slopes`, `test_broken_power_law.py::test_a_divergent_moment_is_refused`
- **Lean:** `integrable_rpow_mul_exp`, `integrable_rpow_of_le`, `differentiableWithinAt_iteratedDerivWithin_priorMgf_iff`, `Example.heavyTail`, `Example.differentiableWithinAt_heavyTail_iff`

### The derivatives are positive

A derivative of $M$ of any order is positive where it exists, because $\theta^a e^{t\theta}$ is positive. Where the integral is finite, a computed value that is negative, zero or infinite is wrong.

$$ D^a M(t) > 0 \iff \int \theta^a e^{t\theta}\, \mu(d\theta) < \infty $$

- **Holds when:** the prior has only positive values, and its total mass is not 0. $M$ is finite at $t$. In Lean the left side is 0 where the integral is infinite.
- **Used by:** `_check_result_is_possible` in `derivativeDispatch.py` and `MGFDerivative._store_result`, which refuse any other value
- **Tested by:** `test_explicit_backends.py::test_a_removable_singularity_is_refused`, `test_design_principles.py::test_a_negative_evidence_raises_rather_than_returning_a_sign`, `test_posterior_summaries.py::test_an_impossible_normalising_constant_is_refused`
- **Lean:** `caputoDeriv_priorMgf_pos_iff`

### Observations multiply to one likelihood

The package applies to likelihoods of the form $c\, \theta^a e^{-b\theta}$. The likelihood of several observations has this form again. The constants multiply, and the orders and the rates add.

$$ \prod_i c_i\, \theta^{a_i} e^{-b_i\theta} = \Big(\prod_i c_i\Big)\, \theta^{\sum_i a_i}\, e^{-(\sum_i b_i)\theta} $$

- **Holds when:** $\theta > 0$. All $c_i$, $a_i$ and $b_i$ are real numbers.
- **Used by:** the functions in `like_stats/`, which return the sums $a$ and $b$ and $\log c$
- **Tested by:** `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`
- **Lean:** `kernel`, `prod_kernel`

### The evidence is a derivative

The evidence is the integral of the likelihood over the prior. For a likelihood $c\, \theta^a e^{-b\theta}$ it is $c$ times the derivative of order $a$ of $M$ at $-b$. For several observations $c$ is the product of the constants, and $a$ and $b$ are the sums.

$$ \int c\, \theta^a e^{-b\theta}\, \mu(d\theta) = c\, D^a M(-b) $$

- **Holds when:** the prior has only positive values and $M$ is finite at $-b$. The prior may be improper, and $-b$ may be the last point where $M$ is finite.
- **Used by:** `MGFDerivative.evidence`
- **Tested by:** `test_analytic_reference.py::test_evidence_matches_closed_form`, `test_deferred_construction.py::TestConstruction::test_evidence_matches_the_closed_form`, `test_beta_prime_prior.py::test_the_posterior_without_exposure`
- **Lean:** `integral_kernel`, `integral_prod_kernel`
- **Limits:** if the evidence is infinite, Lean gives both sides the value 0. The package then raises an error.

### Poisson counts

A Poisson count $y$ with the exposure $E$ and the mean $E\theta$ has a likelihood of the form above, with $c = E^y / y!$, $a = y$ and $b = E$. The evidence of independent counts is a derivative of whole order.

$$ p(y_1, \ldots, y_n) = \Big(\prod_i \frac{E_i^{y_i}}{y_i!}\Big)\, M^{(A)}\Big(-\sum_i E_i\Big), \qquad A = \sum_i y_i $$

- **Holds when:** the prior has only positive values, and $M$ is finite at $-\sum_i E_i$. A prior of finite mass always meets the second condition.
- **Used by:** `like_stats/Poisson.py`, `MGFDerivative.evidence`
- **Tested by:** `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`, `test_analytic_reference.py::test_evidence_matches_closed_form`
- **Lean:** `poisson_eq_kernel`, `integral_prod_poisson`, `Example.evidence_flat`
- **Limits:** the evidence can be infinite only under an improper prior. Lean then gives both sides the value 0, and the package raises an error.

### Gamma observations with known shapes

An observation $y$ from a gamma distribution with the known shape $\alpha$ and the unknown rate $\theta$ has a likelihood of the form above, with $a = \alpha$ and $b = y$. The order of the derivative is the sum of the shapes, which need not be whole.

$$ p(y_1, \ldots, y_n) = \Big(\prod_i \frac{y_i^{\alpha_i-1}}{\Gamma(\alpha_i)}\Big)\, D^{A} M\Big(-\sum_i y_i\Big), \qquad A = \sum_i \alpha_i $$

- **Holds when:** every $y_i > 0$, the prior has only positive values, and $M$ is finite at $-\sum_i y_i$
- **Used by:** `like_stats/Gamma.py`, `MGFDerivative.evidence`
- **Tested by:** `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`, `test_deferred_construction.py::TestConstruction::test_evidence_matches_the_closed_form`
- **Lean:** `gammaPDFReal_eq_kernel`, `integral_prod_gammaPDFReal`, `Example.evidence_gammaLikelihood`
- **Limits:** if the evidence is infinite, Lean gives both sides the value 0. The package then raises an error.

## The posterior

### The posterior is a probability distribution

The posterior is the prior weighted by the likelihood and divided by the evidence. It has the total mass 1 exactly when the evidence is finite. The evidence is then positive. An improper prior can have a proper posterior, and a proper prior with a heavy tail can have an improper one.

$$ \mathrm{post}(d\theta) = \frac{L(\theta)\, \mu(d\theta)}{\int L\, d\mu}, \qquad L(\theta) = c\, \theta^a e^{-b\theta} $$

- **Holds when:** $c > 0$. The prior has no negative values and gives mass to positive numbers. For a prior with only positive values and $a \ge 0$, the evidence is finite if $M$ is finite at some $t_0 > -b$. For any other nonnegative likelihood, the posterior has the total mass 1 exactly when the evidence is finite and not 0. The parameter can then also be a vector.
- **Used by:** `MGFDerivative.post_density`, which multiplies by the density of the prior, and `check_posterior_is_proper` in `numeric_expectation.py`, which refuses an infinite evidence
- **Tested by:** `test_analytic_reference.py::test_post_density_matches_conjugate_gamma`, `test_improper_priors.py::test_data_that_add_no_decay_leave_the_posterior_improper`, `test_improper_priors.py::test_a_proper_prior_can_leave_the_posterior_improper`
- **Lean:** `posterior`, `isProbabilityMeasure_posterior_iff`, `integrable_kernel`, `integral_kernel_pos_iff`, `isProbabilityMeasure_posterior_kernel_iff`, `Example.isProbabilityMeasure_heavyTail_iff`

### Averages over the posterior

The average of a function $f$ over the posterior is a ratio of two integrals over the prior. It is finite exactly when the integral of $f L$ over the prior is finite.

$$ \int f\, d\,\mathrm{post} = \frac{\int f(\theta)\, L(\theta)\, \mu(d\theta)}{\int L\, d\mu} $$

- **Holds when:** the likelihood $L$ is nonnegative and measurable, and the evidence is finite and not 0
- **Used by:** `MGFDerivative.post_raw_moment` and `MGFDerivative.post_mgf`, with a power and an exponential as $f$
- **Tested by:** `test_analytic_reference.py::test_post_raw_moment_matches_conjugate_gamma`, `test_analytic_reference.py::test_post_mgf_matches_conjugate_gamma`
- **Lean:** `integral_posterior`, `integrable_posterior_iff`

### Moments of the posterior

The moment of any real order $q$, also a negative one, is a ratio of two derivatives of $M$ at $-b$. It is finite exactly when the integral of $\theta^{a+q} e^{-b\theta}$ over the prior is finite. At $b = 0$, if the prior has finite moments below the order $m$, the posterior has them below $m - a$.

$$ \int \theta^q\, \mathrm{post}(d\theta) = \frac{D^{a+q} M(-b)}{D^a M(-b)} $$

- **Holds when:** $c > 0$, and the prior has only positive values. $M$ is finite at $-b$, and the evidence is finite.
- **Used by:** `MGFDerivative.post_raw_moment`, and `_PosteriorPrior`, which lowers `max_finite_moment` by $a$ at $b = 0$
- **Tested by:** `test_analytic_reference.py::test_post_raw_moment_matches_conjugate_gamma`, `test_posterior_digits.py::test_a_large_order`, `test_beta_prime_prior.py::test_the_posterior_without_exposure`, `test_sequential_update.py::test_moments_at_the_origin_after_an_update`
- **Lean:** `integral_rpow_posterior`, `integrable_rpow_posterior_iff`, `Example.posterior_half_moment`, `Example.posterior_moment_heavyTail`, `Example.integrable_posterior_heavyTail_iff`
- **Limits:** the package takes only orders with $a + q \ge 0$

### The moment-generating function of the posterior

It is a ratio of two derivatives of the moment-generating function $M$ of the prior, at the same order and at two points.

$$ \int e^{r\theta}\, \mathrm{post}(d\theta) = \frac{D^a M(r - b)}{D^a M(-b)} $$

- **Holds when:** $c > 0$, and the prior has only positive values. $M$ is finite at $-b$ and at $r - b$. The evidence is finite. The point $r = b$ is included under a heavy-tailed prior.
- **Used by:** `MGFDerivative.post_mgf`
- **Tested by:** `test_analytic_reference.py::test_post_mgf_matches_conjugate_gamma`, `test_sequential_update.py::test_the_mgf_at_the_end_of_its_domain_after_an_update`, `test_mgf_domain.py::test_the_origin_is_exact_for_a_prior_whose_moment_exists`, `test_closed_form_derivatives.py::test_a_posterior_used_as_a_prior_inherits_a_power_law_form`
- **Lean:** `priorMgf_posterior`, `Example.posterior_mgf_flat`
- **Limits:** the package raises an error where $r - b$ is the last point at which $M$ is finite, unless this point is 0. Where the integral behind $D^a M(r - b)$ is infinite, Lean gives both sides the value 0, and the package raises an error.

### The posterior depends on sums of the data

The posterior depends on Poisson counts through the sums of the counts and of the exposures. It depends on gamma observations through the sums of the shapes and of the observations.

$$ \mathrm{post}\Big(\mu, \prod_i L_i\Big) = \mathrm{post}\big(\mu,\; c\, \theta^{A} e^{-B\theta}\big) $$

- **Holds when:** the prior has only positive values. For gamma observations every $y_i > 0$. Here $c$ is the product of the constants, and $A$ and $B$ are the sums of the $a_i$ and $b_i$.
- **Used by:** `MGFDerivative`, which keeps `a`, `b` and `log_c` in place of the data
- **Tested by:** `test_analytic_reference.py::test_post_density_matches_conjugate_gamma`, `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`
- **Lean:** `posterior_prod_poisson`, `posterior_prod_gammaPDFReal`

### A prior with all mass at zero

This prior, written $\delta_0$, gives the evidence 0 for every order $a > 0$. The results for the posterior therefore need a prior that gives mass to positive numbers.

$$ \int c\, \theta^a e^{-b\theta}\, \delta_0(d\theta) = 0 \quad \text{for } a > 0 $$

- **Holds when:** always. At the order 0 the evidence is $c$.
- **Used by:** `MGFPrior`, whose `support` starts at 0 or above, and `MGFDerivative._store_result`, which refuses an evidence of 0
- **Tested by:** `test_posterior_summaries.py::test_an_impossible_normalising_constant_is_refused`
- **Lean:** `integral_kernel_dirac_zero`

## Independent groups

### Independent groups give a product

Each group $j$ has its own parameter $\theta_j$ with its own prior $\mu_j$, and the priors are independent. If each observation depends on the parameter of one group, the evidence is a product with one factor for each group. The likelihoods may have any form.

$$ \int \prod_i f_i(\theta_{g(i)})\, \mu(d\theta) = \prod_j \int \prod_{i:\, g(i) = j} f_i(x)\, \mu_j(dx) $$

- **Holds when:** each prior is $\sigma$-finite, which every prior with a density is
- **Used by:** `MGFLinearModel.clusters`, for a design with one non-zero entry in each row and no offset
- **Tested by:** `test_linear_model.py::test_a_block_design_is_a_product_over_groups`
- **Lean:** `integral_pi_prod_comp`
- **Limits:** Lean gives an integral that is not finite the value 0. If the factor of a group is infinite, both sides are 0 in Lean, and the formula says nothing about the evidence.

### The evidence of independent groups

For likelihoods $c_i\, \theta^{a_i} e^{-b_i\theta}$ the factor of a group is a derivative for its own prior. The constant $c_j$ is the product over the observations of group $j$, and $A_j$ and $B_j$ are the sums. A group without observations has the factor 1 under a proper prior.

$$ p(y) = \prod_j c_j\, D^{A_j} M_j(-B_j) $$

- **Holds when:** each prior is $\sigma$-finite and has only positive values. $M_j$ is finite at $-B_j$ for every group with $A_j \ne 0$. The orders are real numbers, and the priors may be improper.
- **Used by:** `MGFLinearModel.evidence`, for a design with one non-zero entry in each row and no offset. For a parameter in no row, `MGFLinearModel` uses the factor 1 without an integral if its prior is a proper prior of the registry. It raises an error if the prior is improper.
- **Tested by:** `test_linear_model.py::test_a_block_design_is_a_product_over_groups`, `test_linear_model.py::test_known_parameters_are_split_between_the_groups`, `test_linear_model.py::test_a_parameter_in_no_row_is_not_integrated`, `test_improper_priors.py::test_a_linear_model_with_one_improper_prior`
- **Lean:** `integral_pi_prod_kernel`, `group_factor_eq_one`, `Example.evidence_groups`
- **Limits:** if the factor of a group is infinite, Lean gives both sides the value 0, and the formula says nothing about the evidence. A group without observations under an improper prior is such a case.

### Poisson regression with groups

Here $\beta$ is the vector of the known regression coefficients, and $x_i$ holds the covariates of observation $i$. The counts $y_i$ have the means $E_i\, e^{x_i\cdot\beta}\, \theta_{g(i)}$ with the exposures $E_i$. For group $j$, $A_j$ is the total count and $B_j$ is the total of $E_i\, e^{x_i\cdot\beta}$.

$$ p(y) = \prod_j \Big(\prod_{i:\, g(i) = j} \frac{(E_i\, e^{x_i\cdot\beta})^{y_i}}{y_i!}\Big)\, M_j^{(A_j)}(-B_j) $$

- **Holds when:** each prior is $\sigma$-finite and has only positive values. $M_j$ is finite at $-B_j$ for every group with a positive total count. Priors of finite mass always meet this condition. An exposure may be 0.
- **Used by:** `MGFLinearModel.evidence` with the entries $E_i\, e^{x_i\cdot\beta}$ in `design`
- **Tested by:** `test_linear_model.py::test_a_block_design_is_a_product_over_groups`, which takes the entries as given numbers
- **Lean:** `integral_pi_poisson_regression`, `Example.evidence_regression`
- **Limits:** if the factor of a group is infinite, Lean gives both sides the value 0, and the formula says nothing about the evidence. This can happen only under an improper prior.

## Priors

### The gamma prior

The gamma prior with the shape $\alpha$ and the rate $\beta$ has a formula for the derivative of every order. At order 0 it is the known moment-generating function.

$$ M(t) = \Big(\frac{\beta}{\beta - t}\Big)^{\alpha}, \qquad D^a M(t) = \frac{\Gamma(\alpha + a)}{\Gamma(\alpha)}\, \frac{\beta^\alpha}{(\beta - t)^{\alpha + a}} $$

- **Holds when:** $\alpha, \beta > 0$, $t < \beta$ and $a > -\alpha$
- **Used by:** `gamma_log_mgf_derivative` in `MGFdictionary/gammaMGF.py`
- **Tested by:** `test_closed_form_derivatives.py::test_a_declared_closed_form_is_the_derivative`, `test_closed_form_derivatives.py::test_the_gamma_closed_form_next_to_its_edge`
- **Lean:** `caputoDeriv_gammaMeasure`, `priorMgf_gammaMeasure`

### The posterior of a gamma prior

The posterior is a gamma distribution again. Its shape is larger by $a$, and its rate is larger by $b$. For Poisson counts the evidence has an explicit formula.

$$ \mathrm{Gamma}(\alpha, \beta) \to \mathrm{Gamma}(\alpha + a,\, \beta + b) $$

- **Holds when:** $\alpha, \beta, c > 0$, $a > -\alpha$ and $b > -\beta$. For Poisson counts, each positive count has a positive exposure.
- **Used by:** `MGFDerivative.evidence` and `MGFDerivative.post_density` with a gamma prior. The package does not use the conjugate form itself, and the tests use it as the reference.
- **Tested by:** `test_analytic_reference.py::test_evidence_matches_closed_form`, `test_analytic_reference.py::test_post_density_matches_conjugate_gamma`, `test_analytic_route.py::test_an_update_keeps_the_closed_form`
- **Lean:** `posterior_gammaMeasure`, `integral_prod_poisson_gammaMeasure`, `posterior_prod_poisson_gammaMeasure`, `Example.posterior_gamma`

### The beta-prime density

Here $a$ and $b$ are the shapes of the beta-prime prior, and $s$ is its scale. Its density has the total mass 1. The substitution $\theta = s\, u / (1 - u)$ turns it into the density of the beta distribution.

$$ p(\theta) = \frac{1}{B(a, b)\, s} \Big(\frac{\theta}{s}\Big)^{a-1} \Big(1 + \frac{\theta}{s}\Big)^{-a-b}, \qquad \theta > 0 $$

- **Holds when:** $a, b, s > 0$
- **Used by:** `beta_prime_logpdf` in `MGFdictionary/betaPrimeMGF.py`
- **Tested by:** `test_beta_prime_prior.py::test_the_log_density`
- **Lean:** `betaPrimePDF`, `betaPrimeMeasure`, `isProbabilityMeasure_betaPrimeMeasure`

### Derivatives for the beta-prime prior

Here $a$ and $b$ are the shapes of the prior, $s$ is its scale, and $q$ is the order of the derivative. Below $t = 0$ the derivatives are values of Tricomi's function $U(\alpha, \beta, z) = \frac{1}{\Gamma(\alpha)} \int_0^\infty x^{\alpha-1} (1 + x)^{\beta-\alpha-1} e^{-zx}\, dx$. The proofs define $U$ by this integral and show that the integral is finite.

$$ D^q M(t) = s^q\, \frac{\Gamma(a+b)\, \Gamma(a+q)}{\Gamma(a)\, \Gamma(b)}\, U(a+q,\, 1+q-b,\, -st) $$

- **Holds when:** $a, b, s > 0$, $t < 0$ and $q > -a$
- **Used by:** `beta_prime_log_mgf_derivative` in `MGFdictionary/betaPrimeMGF.py`, which evaluates the same integral
- **Tested by:** `test_beta_prime_prior.py::test_the_derivatives_of_the_mgf`
- **Lean:** `tricomiU`, `integrableOn_tricomiU`, `tricomiU_add_one`, `caputoDeriv_betaPrimeMeasure`, `Example.caputoDeriv_betaPrime`
- **Limits:** the proofs do not cover that `hyperu` in SciPy or mpmath is this integral

### Moments of the beta-prime prior

Here $a$ and $b$ are the shapes of the prior, and $s$ is its scale. $M$ is finite at $t$ exactly when $t \le 0$. The moment of order $q > -a$ is finite exactly when $q < b$. It is the derivative of $M$ of order $q$ at $t = 0$, which is the last point where $M$ is finite.

$$ D^q M(0) = \int \theta^q\, \mu(d\theta) = s^q\, \frac{\Gamma(a+q)\, \Gamma(b-q)}{\Gamma(a)\, \Gamma(b)} $$

- **Holds when:** $a, b, s > 0$ and $-a < q < b$
- **Used by:** `beta_prime_log_mgf_derivative` at $t = 0$, and `max_finite_moment`, which is $b$ for this prior
- **Tested by:** `test_beta_prime_prior.py::test_the_moments`, `test_beta_prime_prior.py::test_the_moment_of_order_b_is_refused`
- **Lean:** `integrable_exp_betaPrimeMeasure_iff`, `integral_rpow_betaPrimeMeasure`, `integrable_rpow_betaPrimeMeasure_iff`, `caputoDeriv_betaPrimeMeasure_zero`, `Example.caputoDeriv_betaPrime_zero`

## Fractional derivatives

### The derivative of real order

At a whole order $a = 0, 1, 2, \dots$ the derivative is the ordinary one, taken from the left. At any other order it is the Liouville-Caputo derivative with the lower limit $-\infty$. For $a > 0$ it takes an ordinary derivative of the next whole order $n$ and then an integral. For $a < 0$ the formula has $n = 0$ and is an integral of $f$. Every value uses $f$ on $(-\infty, t]$ only.

$$ D^a f(t) = \frac{1}{\Gamma(n-a)} \int_0^\infty u^{n-a-1}\, f^{(n)}(t-u)\, du, \qquad n = \lceil a \rceil \ \text{ for } a > 0, \quad n = 0 \ \text{ for } a < 0 $$

- **Holds when:** this is a definition. At a whole order it is the ordinary derivative of every function with $a$ continuous derivatives around $t$.
- **Used by:** `mgfDerivative` in `derivativeDispatch.py`, which sends whole and fractional orders to different methods
- **Tested by:** `test_explicit_backends.py::test_values_and_types_do_not_depend_on_the_backend`
- **Lean:** `caputoDeriv`, `caputoDeriv_natCast_of_contDiffAt`

### Exponentials are eigenfunctions

The derivative of order $a$ of $e^{t\theta}$ is $e^{t\theta}$ times the number $\theta^a$. A function that an operator multiplies by a number is called an eigenfunction of the operator. The formula for $M$ follows, because $M$ is an integral of such exponentials.

$$ D^a e^{t\theta} = \theta^a e^{t\theta} $$

- **Holds when:** $\theta \ge 0$ and $a \ge 0$. The integral in the derivative is finite for every whole $n > a$.
- **Used by:** every method for fractional orders in `mgfDerivative`
- **Tested by:** `test_fixed_grid_kernel.py::test_cases_the_old_kernel_got_right_are_unchanged`, where the prior is a gamma distribution
- **Lean:** `caputoDeriv_exp`, `integrableOn_iteratedDeriv_exp`

### The integral that the numerical methods compute

The formula for the derivative gives the same value with any whole number $n > a$. The integral on the left is finite exactly when the integral over the prior is.

$$ \frac{1}{\Gamma(n-a)} \int_0^\infty u^{n-a-1}\, M^{(n)}(t-u)\, du = \int \theta^a e^{t\theta}\, \mu(d\theta) $$

- **Holds when:** $n > a$, and the prior has only positive values. $M$ is finite at some $t_0 \ge t$, and the integral on the right is finite.
- **Used by:** `numeric_fractionalDeriv_grid.py` and `numeric_fractionalDeriv_mpmath.py`, which use $n = \lfloor a \rfloor + 1$
- **Tested by:** `test_fixed_grid_kernel.py::test_cases_the_old_kernel_got_right_are_unchanged`, `test_explicit_backends.py::test_mpmath_is_accurate_for_a_small_value`, `test_broken_power_law.py::test_a_fractional_moment_between_the_slopes`
- **Lean:** `integral_iteratedDeriv_priorMgf`, `integrableOn_iteratedDeriv_priorMgf_iff`
- **Limits:** at $t = 0$ the method `"scipy"` subtracts $M^{(n)}(0)$ and refuses an order for which this moment is infinite, although the integral is finite there

### The Riemann-Liouville derivative is a different operator

It integrates first and differentiates afterwards. Its first step can have an infinite integral where the Liouville-Caputo derivative exists. Two such cases are a constant function, and a gamma prior with the shape $\alpha \le \gamma$, where $u^{\gamma-1}$ is the weight in the integral.

$$ \int_0^\infty u^{\gamma-1}\, M(t-u)\, du < \infty \iff \gamma < \alpha $$

- **Holds when:** the prior is a gamma distribution with the shape $\alpha > 0$ and the rate $\beta > 0$, $t < \beta$ and $\gamma > 0$. The Liouville-Caputo derivative of a constant is 0 at every order $a > 0$.
- **Used by:** none. The package does not have the Riemann-Liouville derivative, and this result is the reason.
- **Tested by:** none, because no code computes it
- **Lean:** `caputoDeriv_const`, `not_integrableOn_const`, `integrableOn_priorMgf_gammaMeasure_iff`

## Not proved

- No proof covers models in which an observation depends on several latent parameters or has an offset.
- The closed forms of the other priors of the package have no proof.
- No proof covers the distribution function of the posterior, predictions, and updating in steps.
- No proof shows that the function of SciPy for Tricomi's function $U$ computes its integral.
- No proof covers the corrected Laplace approximation for clusters of latent parameters.
