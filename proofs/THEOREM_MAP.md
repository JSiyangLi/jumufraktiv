# Theorem map

Each result in words and as a formula, with its conditions, the Python code that uses it and the tests
that check the code. The names after "Lean" are in the namespace `Jumufraktiv`, and
[`STATEMENTS.md`](STATEMENTS.md) gives each of them in words and in Lean.

The documentation is built from this file. It adds a search box and a map of which result uses which.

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

### Known exposures and scale factors

An observation can depend on $s_i\theta$ with a known factor $s_i \ge 0$, such as an exposure. Its likelihood has the same form in $\theta$. The order $a_i$ stays the same, the rate becomes $b_i s_i$, and the constant becomes $c_i s_i^{a_i}$.

$$ \int \prod_i c_i\, (s_i\theta)^{a_i} e^{-b_i s_i\theta}\, \mu(d\theta) = \Big(\prod_i c_i s_i^{a_i}\Big)\, D^{A} M\Big(-\sum_i b_i s_i\Big), \qquad A = \sum_i a_i $$

- **Holds when:** the prior has only positive values, and $M$ is finite at $-\sum_i b_i s_i$. The orders $a_i$ are real numbers, with $a_i \ge 0$ where $s_i = 0$. The prior may be improper.
- **Used by:** `MGFDerivative._likelihood_statistics`, which applies `parameter_scale` to the statistics of each observation
- **Tested by:** `test_parameter_scale.py::test_the_statistics_are_those_of_the_scaled_likelihood`, `test_parameter_scale.py::test_the_evidence_is_an_integral_of_the_scaled_likelihood`
- **Lean:** `kernel_mul`, `integral_prod_kernel_mul`

## Likelihoods

### Each likelihood of the package fits the form

Twelve further likelihoods have the form $c\, \theta^a e^{-b\theta}$ in their unknown parameter. The Poisson and the gamma likelihood have entries of their own.

$$ f(y \mid \theta) = c(y)\, \theta^{a(y)} e^{-b(y)\theta} $$

| Likelihood | $\theta$ | $a$ | $b$ | $c$ |
|---|---|---|---|---|
| normal, known mean $m$ | $1/\sigma^2$ | $1/2$ | $(y-m)^2/2$ | $(2\pi)^{-1/2}$ |
| half-normal | $1/\sigma^2$ | $1/2$ | $y^2/2$ | $\sqrt{2/\pi}$ |
| Rayleigh | $1/\sigma^2$ | $1$ | $y^2/2$ | $y$ |
| Maxwell-Boltzmann | $1/(2s^2)$ | $3/2$ | $y^2$ | $4y^2/\sqrt{\pi}$ |
| Laplace, known mean $m$ | $1/s$ | $1$ | $\lvert y-m\rvert$ | $1/2$ |
| Lévy, known location $m$ | scale | $1/2$ | $1/(2(y-m))$ | $(2\pi)^{-1/2}(y-m)^{-3/2}$ |
| inverse gamma, known shape $\alpha$ | scale | $\alpha$ | $1/y$ | $y^{-\alpha-1}/\Gamma(\alpha)$ |
| Weibull, known shape $\rho$ | $s^{-\rho}$ | $1$ | $y^\rho$ | $\rho y^{\rho-1}$ |
| Pareto, known scale $\sigma$ | shape | $1$ | $\log(y/\sigma)$ | $1/y$ |
| Burr XII, known shape $k$ | shape | $1$ | $\log(1+y^k)$ | $k y^{k-1}/(1+y^k)$ |
| Dagum, known shape $r$, scale $s$ | shape | $1$ | $\log(1+(s/y)^r)$ | $(r/y)/(1+(y/s)^r)$ |
| Gompertz, known rate $\beta$ | shape | $1$ | $e^{\beta y}-1$ | $\beta e^{\beta y}$ |

- **Holds when:** the observation is in the support of the likelihood and the known parameters are in their range, as the package requires
- **Used by:** the functions in `like_stats/`, which return the totals $a$, $b$ and $\log c$ of the observations
- **Tested by:** `test_likelihood_correctness.py::test_pointwise_statistics_reconstruct_each_observation`, `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`
- **Lean:** `gaussianPDFReal_eq_kernel`, `halfNormal_eq_kernel`, `rayleigh_eq_kernel`, `maxwellBoltzmann_eq_kernel`, `laplace_eq_kernel`, `levy_eq_kernel`, `inverseGamma_eq_kernel`, `weibull_eq_kernel`, `paretoPDFReal_eq_kernel`, `burrXII_eq_kernel`, `dagum_eq_kernel`, `gompertz_eq_kernel`, `integral_prod_of_eq_kernel`
- **Limits:** the normal and the Pareto density are those of Mathlib. The other ten are written out in the theorems.

### Continuous likelihoods integrate to 1

With the $a$, $b$ and $c$ of the package, each continuous likelihood integrates to 1 over the observation, for every value of the unknown parameter. This confirms the constants $c$. The predictive density, which is the density of a new observation given the data, has the total 1 for this reason.

$$ \int c(y)\, \theta^{a(y)} e^{-b(y)\theta}\, dy = 1 \quad \text{for every } \theta > 0 $$

- **Holds when:** the known parameters are in their range. The integral runs over the support of the likelihood.
- **Used by:** no code. It is a check of the constants in `like_stats/`.
- **Tested by:** `test_likelihood_correctness.py::test_pointwise_statistics_reconstruct_each_observation`, which compares the constants with the densities of a reference table
- **Lean:** `integral_kernel_rpow`, `integral_kernel_deriv`, `integral_gamma_eq_one`, `integral_inverseGamma_eq_one`, `integral_weibull_eq_one`, `integral_rayleigh_eq_one`, `integral_halfNormal_eq_one`, `integral_maxwellBoltzmann_eq_one`, `integral_levy_eq_one`, `integral_normal_eq_one`, `integral_laplace_eq_one`, `integral_pareto_eq_one`, `integral_burrXII_eq_one`, `integral_gompertz_eq_one`, `integral_dagum_eq_one`

## The posterior

### The posterior is a probability distribution

The posterior is the prior weighted by the likelihood and divided by the evidence. It has the total mass 1 exactly when the evidence is finite. The evidence is then positive. An improper prior can have a proper posterior, and a proper prior with a heavy tail can have an improper one.

$$ \mathrm{post}(d\theta) = \frac{L(\theta)\, \mu(d\theta)}{\int L\, d\mu}, \qquad L(\theta) = c\, \theta^a e^{-b\theta} $$

- **Holds when:** $c > 0$. The prior has no negative values and gives mass to positive numbers. For a prior with only positive values and $a \ge 0$, the evidence is finite if $M$ is finite at some $t_0 > -b$. For any other nonnegative likelihood, the posterior has the total mass 1 exactly when the evidence is finite and not 0. The parameter can then also be a vector.
- **Used by:** `MGFDerivative.post_density`, which multiplies by the density of the prior, and `check_posterior_is_proper` in `numeric_expectation.py`, which refuses an infinite evidence
- **Tested by:** `test_analytic_reference.py::test_post_density_matches_conjugate_gamma`, `test_improper_priors.py::test_data_that_add_no_decay_leave_the_posterior_improper`, `test_improper_priors.py::test_a_proper_prior_can_leave_the_posterior_improper`
- **Lean:** `posterior`, `isProbabilityMeasure_posterior_iff`, `integrable_kernel`, `integral_kernel_pos_iff`, `isProbabilityMeasure_posterior_kernel_iff`, `Example.isProbabilityMeasure_heavyTail_iff`

### The density of the posterior

The density of the posterior is the density of the prior times the likelihood, divided by the evidence. The constant $c$ of the likelihood cancels.

$$ p(\theta \mid y) = \frac{p(\theta)\, \theta^a e^{-b\theta}}{D^a M(-b)} $$

- **Holds when:** $c > 0$. The prior has a density and only positive values. $M$ is finite at $-b$, and the evidence of the observations is finite. The order $a$ is any real number, and the prior may be improper.
- **Used by:** `MGFDerivative.post_density`, `MGFDerivative.to_prior_object`
- **Tested by:** `test_analytic_reference.py::test_post_density_matches_conjugate_gamma`, `test_improper_priors.py::test_the_posterior_does_not_depend_on_the_constant`
- **Lean:** `posterior_kernel_withDensity`, `posterior_withDensity`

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

### Derivatives of the posterior's MGF

The posterior can be the prior of the next data. The derivatives of its moment-generating function $M_{\mathrm{post}}$ are ratios of derivatives for the first prior. The order on the right is $a + q$, and the point is $t - b$. A formula for the first prior therefore also gives the derivatives after each update.

$$ D^q M_{\mathrm{post}}(t) = \frac{D^{a+q} M(t - b)}{D^a M(-b)} $$

- **Holds when:** $c > 0$, and the first prior has only positive values. $M$ is finite at $-b$ and at $t - b$, and $M_{\mathrm{post}}$ is finite at $t$. The evidence of the first observations is finite. The orders $a$ and $q$ are any real numbers.
- **Used by:** `_PosteriorPrior._shifted`, which turns the closed form of the first prior into one of the posterior
- **Tested by:** `test_closed_form_derivatives.py::test_a_posterior_used_as_a_prior_inherits_a_power_law_form`, `test_analytic_route.py::test_an_update_keeps_the_closed_form`
- **Lean:** `caputoDeriv_priorMgf_posterior`

### The distribution function of the posterior

The posterior probability of $\theta \le u$ is a ratio of two derivatives at $-b$. The numerator uses the incomplete moment-generating function, which integrates the prior up to $u$ only. Its derivatives follow the same formula as those of $M$.

$$ P(\theta \le u \mid y) = \frac{D^a M(-b; u)}{D^a M(-b)}, \qquad M(t; u) = \int_{\theta \le u} e^{t\theta}\, \mu(d\theta), \qquad D^a M(t; u) = \int_{\theta \le u} \theta^a e^{t\theta}\, \mu(d\theta) $$

- **Holds when:** $c > 0$, and the prior has only positive values. $M$ is finite at $-b$, and the evidence of the observations is finite. The order $a$ is any real number. The formula for $D^a M(t; u)$ holds at every real $t$ if the prior has finite mass on $\theta \le u$. This mass is finite if $M$ is finite at some point.
- **Used by:** `MGFDerivative.post_cdf`, and the incomplete functions in `MGFdictionary/`
- **Tested by:** `test_analytic_reference.py::test_post_cdf_matches_conjugate_gamma`, `test_incomplete_mgf.py::test_the_posterior_cdf_is_available_and_right_for_every_prior`, `test_incomplete_mgf.py::test_the_incomplete_mgf_matches_quadrature`
- **Lean:** `posterior_real_Iic`, `incompleteMgf`, `caputoDeriv_incompleteMgf`, `integrableOn_kernel_Iic`, `measure_Iic_ne_top`
- **Limits:** the closed forms of $M(t; u)$ for single priors are not part of this result. For $a < 0$ the integral up to $u$ can be infinite, and Lean then gives both sides the value 0.

### Quantiles and equal-tailed intervals

Let $F(u) = P(\theta \le u \mid y)$. The quantile at the probability $p$ is the $u$ with $F(u) = p$. The posterior has exactly one quantile at each probability between 0 and 1. Here $\alpha$ is the probability of an interval. The quantiles at $(1 - \alpha)/2$ and $(1 + \alpha)/2$ enclose the probability $\alpha$ and leave $(1 - \alpha)/2$ on each side.

$$ F(l) = \tfrac{1 - \alpha}{2},\quad F(u) = \tfrac{1 + \alpha}{2} \quad\Longrightarrow\quad P(l < \theta \le u \mid y) = \alpha $$

- **Holds when:** $c > 0$. The prior has only positive values, and its total mass is not 0. No single point has positive mass. No interval without mass lies between two parts of the prior. The evidence is finite. The statement on the interval holds for $\alpha \ge 0$ and every probability distribution that has these quantiles.
- **Used by:** `MGFDerivative.post_quantile`, which solves $F(u) = p$, and `MGFDerivative.post_interval`
- **Tested by:** `test_numerical_guards.py::test_post_quantile_matches_the_conjugate_quantile_function`, `test_numerical_guards.py::test_post_interval_brackets_the_requested_mass`
- **Lean:** `existsUnique_quantile`, `real_Ioc_of_quantiles`
- **Limits:** the result says that the quantile exists. It does not cover the convergence of the root finder.

### Central moments from raw moments

The binomial formula turns the raw moments of the posterior into its moments about any point $m$. With $m$ equal to the posterior mean these are the central moments, and $n = 2$ gives the variance.

$$ E\big[(\theta - m)^n \mid y\big] = \sum_{j=0}^n \binom{n}{j}\, \frac{D^{a+j} M(-b)}{D^a M(-b)}\, (-m)^{n-j} $$

- **Holds when:** $c > 0$, and the prior has only positive values. $M$ is finite at $-b$, and the evidence of the observations is finite. The posterior has a finite moment of the whole order $n$. The order $a$ is any real number.
- **Used by:** `MGFDerivative._central_from_raw`, which `MGFDerivative.post_central_moment` uses for an explicit `numerator_method`, for free hyperparameters, and at $b = 0$ with a heavy-tailed prior
- **Tested by:** `test_posterior_summaries.py::test_an_explicit_numerator_method_gives_the_same_central_moments`, `test_posterior_summaries.py::test_central_moments_with_a_power_law_tail`
- **Lean:** `integral_sub_pow_posterior`
- **Limits:** rounding is not covered. The terms cancel for a narrow posterior, and the package then raises an error.

### The predictive density of new observations

The predictive density of a new observation is the average of its likelihood over the posterior. It is a ratio of two derivatives. It is also the evidence of the new observation with the posterior as the prior. The new observation has the likelihood $c'\, \theta^{a'} e^{-b'\theta}$. Several new observations share the parameter, so their joint density uses the sums of their orders and rates.

$$ p(y_{\mathrm{new}} \mid y) = c'\, \frac{D^{a + a'} M(-b - b')}{D^a M(-b)} $$

- **Holds when:** $c > 0$, and the prior has only positive values. $M$ is finite at $-b$ and at $-b - b'$. The evidence of the first observations is finite. The orders $a$ and $a'$ are any real numbers, and the prior may be improper.
- **Used by:** `MGFDerivative.post_predictive`, with the joint density for `individual=False`
- **Tested by:** `test_analytic_reference.py::test_post_predictive_matches_negative_binomial`, `test_posterior_predictive.py::test_joint_predictive_equals_the_evidence_of_the_update`
- **Lean:** `integral_kernel_posterior`, `integral_prod_kernel_posterior`
- **Limits:** if the evidence of all observations together is infinite, Lean gives both sides the value 0

### Predictive densities have total 1

The formula for the predictive density gives the total 1 over the new observation. For Poisson counts it is a sum over $y = 0, 1, 2, \dots$, and for the continuous likelihoods it is an integral.

$$ \sum_{y=0}^\infty \frac{E^y}{y!}\, \frac{D^{a+y} M(-b - E)}{D^a M(-b)} = 1 $$

- **Holds when:** the prior has only positive values, and its total mass is not 0. $M$ is finite at $-b$, and the evidence of the first observations is finite and positive. The order $a$ is any real number. In the general form the new likelihood $c(y)\, \theta^{a(y)} e^{-b(y)\theta}$ is a density in $y$ for every $\theta > 0$. The functions $a$, $b$ and $c$ are measurable, with $b(y), c(y) \ge 0$.
- **Used by:** no code. It is a property of the values that `MGFDerivative.post_predictive` returns.
- **Tested by:** `test_analytic_reference.py::test_predictive_masses_sum_to_one`, `test_posterior_predictive.py::test_the_predictive_under_every_registry_prior`
- **Lean:** `hasSum_predictive_poisson`, `integral_predictive_kernel`, `integral_integral_density`

### Updating in steps

The posterior of the first data can be the prior of the next data. The result is the posterior of all data at once. For likelihoods of the package the orders and the rates add.

$$ \mathrm{post}\big(\mathrm{post}(\mu, L_1), L_2\big) = \mathrm{post}(\mu, L_1 L_2), \qquad (a, b) \to (a + a',\, b + b') $$

- **Holds when:** $L_1 \ge 0$, $L_2$ is measurable, and the first evidence $\int L_1\, d\mu$ is finite. The first prior may be improper, and the parameter can be a vector. The formula for the orders and rates needs a prior with only positive values.
- **Used by:** `MGFDerivative.update`, `MGFDerivative.to_prior_object`, and `_PosteriorPrior`, which keeps the first prior and adds the orders and rates
- **Tested by:** `test_sequential_update.py::test_updating_twice_matches_conditioning_on_everything_at_once`, `test_sequential_update.py::test_the_conjugate_update_lands_on_the_known_posterior`, `test_parameter_scale.py::test_updating_equals_conditioning_on_everything_at_once`
- **Lean:** `posterior_posterior`, `posterior_posterior_kernel`

### The evidence is a product over the steps

The evidence of all data is the evidence of the first data times the evidence of the next data with the first posterior as the prior.

$$ p(y_1, y_2) = p(y_1)\, p(y_2 \mid y_1) $$

- **Holds when:** the first likelihood is nonnegative and its evidence is finite. The parameter can be a vector.
- **Used by:** `MGFDerivative.update`, after which `MGFDerivative.evidence` returns $\log p(y_2 \mid y_1)$
- **Tested by:** `test_sequential_update.py::test_evidence_factorises_across_a_sequential_update`, `test_sequential_update.py::test_the_pareto_evidence_factorises`
- **Lean:** `integral_mul_eq_mul_integral_posterior`

### The posterior depends on sums of the data

The posterior depends on Poisson counts through the sums of the counts and of the exposures. It depends on gamma observations through the sums of the shapes and of the observations.

$$ \mathrm{post}\Big(\mu, \prod_i L_i\Big) = \mathrm{post}\big(\mu,\; c\, \theta^{A} e^{-B\theta}\big) $$

- **Holds when:** the prior has only positive values. For gamma observations every $y_i > 0$. Here $c$ is the product of the constants, and $A$ and $B$ are the sums of the $a_i$ and $b_i$.
- **Used by:** `MGFDerivative`, which keeps `a`, `b` and `log_c` in place of the data
- **Tested by:** `test_analytic_reference.py::test_post_density_matches_conjugate_gamma`, `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`
- **Lean:** `posterior_prod_poisson`, `posterior_prod_gammaPDFReal`

### The evidence of an improper prior is arbitrary

An improper prior is known only up to a constant factor $K$. The factor multiplies the evidence and cancels in the posterior. Every positive number is the evidence for some choice of $K$, and the posterior is the same for all of them.

$$ \int L\, d(K\mu) = K \int L\, d\mu, \qquad \mathrm{post}(K\mu, L) = \mathrm{post}(\mu, L) $$

- **Holds when:** $0 < K < \infty$. The likelihood $L$ can be any function, and the parameter can be a vector. Every positive number is the evidence for some $K$ if the evidence under $\mu$ is finite and positive.
- **Used by:** `refuse_improper` in `MGFPrior_class.py`, through which `MGFDerivative.evidence` raises an error when `is_proper` is false. The posterior quantities stay available.
- **Tested by:** `test_improper_priors.py::test_the_posterior_does_not_depend_on_the_constant`, `test_improper_priors.py::test_a_posterior_is_a_proper_prior`
- **Lean:** `posterior_smul`, `exists_smul_evidence_eq`, `posterior_const_mul`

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

## Several latent parameters

Observation $i$ has the parameter $\beta_i = d_i + \sum_j R_{ij}\, \theta_j$ and the likelihood
$c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$. The offsets $d_i$ and the entries of the design matrix $R$
are not negative. The latent parameters $\theta_j > 0$ have independent priors $\mu_j$ with the
moment-generating functions $M_j$. A coupled observation is one whose $\beta_i$ has several terms
that are not 0.

### The likelihood multiplied out

The powers $\beta_i^{a_i}$ of the coupled observations are multiplied out, which needs whole orders
$a_i$. The likelihood of all observations is then a finite sum of products with one factor for each
latent parameter. The sum is over the ways $k$ to divide the $a_i$ factors of each coupled
observation among its terms, and $|k|_j$ counts the factors that go to $\theta_j$.

$$ \prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i} = C \sum_k w(k) \prod_j \theta_j^{A_j + |k|_j}\, e^{-B_j \theta_j}, \qquad B_j = \sum_i b_i R_{ij} $$

The coefficient $w(k) \ge 0$ is a product of multinomial coefficients and powers of $d_i$ and
$R_{ij}$. An observation with one term $R_{ij}\, \theta_j$ adds its order $a_i$ to $A_j$.

An example is an observation with the order 2 and $\beta_i = \theta_1 + \theta_2$. Its power is
$(\theta_1 + \theta_2)^2 = \theta_1^2 + 2\,\theta_1\theta_2 + \theta_2^2$. The sum has three terms, with the
coefficients 1, 2 and 1.

- **Holds when:** every $\theta_j$ is positive, and the order of each coupled observation is a whole number. The order of an observation with one term can be any real number.
- **Used by:** `MGFLinearModel._classify`, which finds $C$, $A_j$ and $B_j$, and `MGFLinearModel._expansion`, which finds the coefficients
- **Tested by:** `test_linear_model.py::test_an_overlapping_design_with_offsets`, through the evidence
- **Lean:** `LinearModel`, `LinearModel.Valid`, `LinearModel.likelihood_eq`
- **Limits:** the code treats an order within `int_tol` of a whole number as whole, which the proof does not cover. An observation with an offset and one latent parameter can have a fractional order. Its power is not multiplied out, and the code computes one integral for this parameter. The code also computes one integral for a whole order beside an offset where this is faster.

### Adding terms with equal powers

Terms with equal powers of the latent parameters can be added first. The sum then has one term for
each monomial of a polynomial, and multiplying by one factor $\beta_i$ at a time gives its
coefficients.

$$ \sum_k w(k) \prod_j D^{q_j + |k|_j} M_j(t_j) = \sum_p w_p \prod_j D^{q_j + p_j} M_j(t_j), \qquad \prod_{i\ \text{coupled}} \Big(d_i + \sum_j R_{ij} X_j\Big)^{a_i} = \sum_p w_p \prod_j X_j^{p_j} $$

No power $p_j$ is above the sum of the orders $a_i$ of the coupled observations that involve
$\theta_j$.

- **Holds when:** the conditions of the expansion hold. The rule for one factor holds for any polynomial.
- **Used by:** `MGFLinearModel._expansion`, which holds $w_p$ in an array and multiplies by one factor at a time, and `MGFLinearModel._expansion_size`, which finds the size of the array
- **Tested by:** `test_linear_model.py::test_the_clusters_add_up_to_the_evidence`, which has the size and the value of one expansion
- **Lean:** `LinearModel.poly`, `LinearModel.coeff_poly`, `LinearModel.expansion_eq_sum_coeff`, `LinearModel.coeff_linear_mul`, `LinearModel.le_reach_of_mem_support`

### Evidence with several latent parameters

The evidence is a finite sum of products of derivatives, one derivative for each latent parameter.
No term of the sum is negative.

$$ \int \prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}\, \mu(d\theta) = C \sum_k w(k) \prod_j D^{A_j + |k|_j} M_j(-B_j) $$

- **Holds when:** each prior has only positive values, and each $M_j$ is finite at $-B_j$. The evidence is finite. The order of each coupled observation is a whole number. The priors may be improper.
- **Used by:** `MGFLinearModel.evidence`
- **Tested by:** `test_linear_model.py::test_an_overlapping_design_with_offsets`, `test_linear_model.py::test_an_offset_with_a_whole_order`
- **Lean:** `LinearModel.integral_likelihood`, `LinearModel.integral_tilt`, `LinearModel.integral_tilt_eq_sum`, `Example.evidence_coupled`
- **Limits:** with integrals $\int \theta^{A_j + |k|_j} e^{-B_j\theta}\, \mu_j(d\theta)$ in place of derivatives, the formula also holds when $M_j(-B_j)$ is infinite (`LinearModel.integral_tilt_eq_sum`).

### When the evidence is finite

The evidence is finite exactly when the largest power of each latent parameter has a finite
integral. The moments and the moment-generating function of the joint posterior have the same
criterion, with the order $A_j + q_j$ and the rate $B_j - r_j$ in place of $A_j$ and $B_j$. For the evidence,
$q_j = r_j = 0$.

$$ \int \prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}\, \mu(d\theta) < \infty \iff \int \theta^{A_j + E_j} e^{-B_j\theta}\, \mu_j(d\theta) < \infty \ \text{ for every } j $$

Here $E_j$ is the sum of the orders $a_i$ of the coupled observations that involve $\theta_j$.

- **Holds when:** each $c_i$ is positive, and no $\beta_i$ is identically 0. The order of each coupled observation is any real number $a_i \ge 0$, whole or not. Each prior has only positive values, and its total mass is not 0. For every $j$, $M_j$ is finite at $r_j - B_j$ and $q_j + A_j \ge 0$.
- **Used by:** the constructor of `MGFLinearModel`, which calls `check_posterior_is_proper` at the order $A_j + E_j$
- **Tested by:** `test_improper_priors.py::test_a_linear_model_refuses_an_improper_posterior`
- **Lean:** `LinearModel.integrable_tilt_iff`, `Example.integrable_halfOrder`

### Poisson counts with offsets

Independent counts $y_i$ have the means $E_i \beta_i$ with the exposures $E_i$. The sum is over all
ways to divide the events of each count among the offset and the latent parameters.

$$ p(y) = \prod_i \frac{E_i^{y_i}}{y_i!}\, e^{-E_i d_i} \sum_k w(k) \prod_j M_j^{(|k|_j)}\Big(-\sum_i E_i R_{ij}\Big) $$

- **Holds when:** no exposure, no offset and no entry of the design matrix is negative. Each prior has only positive values. Priors of finite mass need no other condition. With improper priors, each $M_j$ is finite at $-\sum_i E_i R_{ij}$, and the evidence is finite.
- **Used by:** `MGFLinearModel.evidence` with `likelihood="poisson"` and the exposures in `scale`
- **Tested by:** `test_linear_model.py::test_an_overlapping_design_with_offsets`, `test_linear_model.py::test_the_clusters_add_up_to_the_evidence`, which has an exposure of 2
- **Lean:** `LinearModel.integral_poisson`, `LinearModel.integral_poisson_of_isFiniteMeasure`, `Example.evidence_offset`

### The evidence as a product over clusters

If no observation of an order other than 0 connects two clusters of latent parameters, the evidence is a
product with one factor for each cluster and one constant. This holds for any likelihood functions.

$$ \int \prod_i C_i \prod_\kappa f_{i\kappa}(\theta_\kappa)\, \mu(d\theta) = \prod_i C_i \prod_\kappa \int \prod_i f_{i\kappa}(\theta_\kappa)\, \mu_\kappa(d\theta_\kappa) $$

In the model with $c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$, an observation without a latent parameter
adds $c_i\, d_i^{a_i} e^{-b_i d_i}$ to the constant. An observation of order 0 can involve several
clusters. It adds $c_i e^{-b_i d_i}$ to the constant and one exponential to each cluster.

- **Holds when:** the priors are independent and $\sigma$-finite. Each observation of an order other than 0 involves parameters of at most one cluster. The orders can be any real numbers, and the priors may be improper.
- **Used by:** `MGFLinearModel.clusters` and `MGFLinearModel.log_constant`
- **Tested by:** `test_linear_model.py::test_the_clusters_add_up_to_the_evidence`, `test_linear_model.py::test_a_zero_count_couples_nothing`
- **Lean:** `integral_clusters`, `integral_linear_clusters`, `Example.evidence_separate`
- **Limits:** the proof does not cover how the code finds the clusters. Lean gives the value 0 to an infinite integral, so the formula does not show that the evidence is finite.

### Joint posterior moments and MGF

A joint moment shifts the orders in the sum by $q_j$, and the joint moment-generating function shifts
the rates by $r_j$. The constant $C$ cancels in the ratio. The joint posterior has the total mass 1
exactly when the evidence is finite.

$$ \mathbb{E}\Big[\prod_j \theta_j^{q_j} e^{r_j \theta_j} \,\Big|\, y\Big] = \frac{S(A + q,\, r - B)}{S(A,\, -B)}, \qquad S(q, t) = \sum_k w(k) \prod_j D^{q_j + |k|_j} M_j(t_j) $$

- **Holds when:** each $c_i$ is positive, and the order of each coupled observation is a whole number. Each prior has only positive values, and each $M_j$ is finite at $-B_j$ and at $r_j - B_j$. The evidence and the integral behind the moment are finite. The orders $q_j$ are any real numbers, and the priors may be improper. The statement on the total mass holds for orders that are not whole too. It also needs that no $\beta_i$ is identically 0 and that no prior has the total mass 0.
- **Used by:** `MGFLinearModel.post_raw_moment` with $r = 0$, and `MGFLinearModel.post_mgf` with $q = 0$
- **Tested by:** `test_linear_model.py::test_an_overlapping_design_with_offsets`, `test_improper_priors.py::test_a_coupled_model_with_an_improper_prior`
- **Lean:** `LinearModel.integral_tilt_posterior`, `LinearModel.integral_rpow_posterior`, `LinearModel.integral_exp_posterior`, `LinearModel.isProbabilityMeasure_posterior_iff`, `Example.mean_coupled`, `Example.mgf_coupled`
- **Limits:** the package takes only orders with $A_j + q_j \ge 0$. It gives no moments and no moment-generating function for the parameters of an approximated cluster.

### The posterior of one latent parameter

If no observation of an order other than 0 ties $\theta_j$ to an offset or to another latent parameter, its
posterior is that of a model with one parameter. Observations of order 0 that involve $\theta_j$
count in its rate.

$$ p(\theta_j \mid y)\, d\theta_j \propto \theta_j^{A_j} e^{-B_j \theta_j}\, \mu_j(d\theta_j) $$

- **Holds when:** the evidence is finite and not 0, and each $c_i$ is positive. The priors are $\sigma$-finite and have only positive values. The other observations have whole orders where they are coupled.
- **Used by:** `MGFLinearModel.posterior`, and `MGFLinearModel.post_ratio_cdf` for each of its two parameters
- **Tested by:** `test_linear_model.py::test_a_zero_count_couples_nothing`, `test_linear_model.py::test_a_block_design_is_a_product_over_groups`
- **Lean:** `LinearModel.map_eval_posterior`, `map_eval_posterior`, `Example.mean_separate`
- **Limits:** the independence of two latent parameters given the data, which `post_ratio_cdf` uses, has no theorem here.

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

### Power laws on an interval

A power-law prior has the density $C\,\theta^{p-1}$ between a lower limit $\ell \ge 0$ and an upper limit $u$, which may be infinite. At $t < 0$ the derivatives of its moment-generating function are upper incomplete gamma functions $\Gamma(a, z) = \int_z^\infty x^{a-1} e^{-x}\, dx$. The Pareto, heaviside, power, truncated log-uniform and uniform priors are special cases. The broken power-law prior is a sum of two power laws. The integral $\Gamma(a, z)$ is finite for $z > 0$, and $\Gamma(a, 0) = \Gamma(a)$ for $a > 0$ and $\Gamma(1, z) = e^{-z}$.

$$ D^a M(t) = C\, s^{-(p+a)} \big(\Gamma(p + a, s\ell) - \Gamma(p + a, su)\big), \qquad s = -t $$

- **Holds when:** $C > 0$ and $t < 0$. Either $\ell > 0$ and $p$ and $a$ are any real numbers, or $\ell = 0$, $p > 0$ and $a > -p$. Without an upper limit the second term is absent, and the prior may be improper.
- **Used by:** `log_power_kernel_derivative` and `log_upper_gamma_scaled` in `special.py`, which compute this integral for the priors of this type
- **Tested by:** `test_closed_form_derivatives.py::test_a_declared_closed_form_is_the_derivative`, `test_closed_form_derivatives.py::test_power_law_forms_at_extreme_values`
- **Lean:** `caputoDeriv_powerLawMeasure_Ioi`, `caputoDeriv_powerLawMeasure_Ioc`, `integral_Ioi_rpow_mul_exp`, `upperGamma`, `integrableOn_upperGamma`, `upperGamma_zero`, `upperGamma_one`
- **Limits:** $\Gamma(a, z)$ is defined by its integral. The link to the functions of SciPy is not proved.

### Where a power law has a finite MGF

Without an upper limit, the moment-generating function of a power-law prior is finite below 0 and infinite above 0. At 0 it is finite exactly for a proper prior. The prior is improper exactly when $\ell = 0$ or $p \ge 0$.

$$ M(t) < \infty \iff t < 0 \ \text{ or } \ (t = 0 \text{ and } p < 0) $$

- **Holds when:** the density is $C\,\theta^{p-1}$ on $\theta > \ell$ with $C > 0$. Either $\ell > 0$, or $\ell = 0$ and $p > 0$. For the Pareto and the broken power-law prior the result is $t \le 0$.
- **Used by:** the value `mgf_finite_below=0.0` that the Pareto, broken power-law, heaviside, power and truncated log-uniform priors declare, and `is_proper=False` of the last three
- **Tested by:** `test_improper_priors.py::test_each_registry_prior_says_whether_it_is_proper`, `test_improper_priors.py::test_where_the_unnormalised_transform_is_refused`, `test_closed_form_derivatives.py::test_a_closed_form_refuses_what_it_does_not_cover`
- **Lean:** `integrable_exp_powerLawMeasure_Ioi_iff`, `integrable_exp_paretoPrior_iff`, `integrable_exp_brokenPowerLawPrior_iff`, `powerLawMeasure_Ioi_univ_eq_top_iff`, `not_integrable_exp_of_univ_eq_top`

### The Pareto prior

The Pareto prior with shape $\alpha$ and minimum $\xi$ has total mass 1. Its derivatives are incomplete gamma functions at $t < 0$ and moments at $t = 0$. The moment of order $q$ is finite exactly for $q < \alpha$.

$$ D^a M(t) = \alpha\, \xi^\alpha\, s^{\alpha-a}\, \Gamma(a - \alpha, s\xi), \quad s = -t > 0, \qquad D^q M(0) = \frac{\alpha\, \xi^q}{\alpha - q} $$

- **Holds when:** $\alpha, \xi > 0$ and $a$ is any real number. The second formula needs $q < \alpha$.
- **Used by:** `pareto_log_mgf_derivative` in `MGFdictionary/paretoMGF.py`, and `max_finite_moment`, which is $\alpha$
- **Tested by:** `test_closed_form_derivatives.py::test_a_declared_closed_form_is_the_derivative`, `test_closed_form_derivatives.py::test_the_moments_of_a_pareto_prior`
- **Lean:** `caputoDeriv_paretoPrior`, `caputoDeriv_paretoPrior_zero`, `integrable_rpow_paretoPrior_iff`, `isProbabilityMeasure_paretoPrior`

### Three improper priors

The heaviside prior has the density 1 above a threshold $k$. The power prior has the density $\theta^{c-1}$ on the positive numbers, where $c$ gives the exponent. The truncated log-uniform prior has the density $1/\theta$ above a limit $\ell$. Each has infinite total mass, and its MGF $M$ is finite for $t < 0$. With $s = -t$ the derivatives are, in this order:

$$ \frac{\Gamma(a + 1, sk)}{s^{a+1}}, \qquad \frac{\Gamma(a + c)}{s^{a+c}}, \qquad \frac{\Gamma(a, s\ell)}{s^a} $$

- **Holds when:** $t < 0$, $k \ge 0$, $c > 0$ and $\ell > 0$. The order $a$ is a real number, above $-1$ for the heaviside prior with $k = 0$ and above $-c$ for the power prior.
- **Used by:** `heaviside_log_mgf_derivative` in `MGFdictionary/heavisideMGF.py`, and the function `log_mgf_derivative` that `power_factory` and `truncated_log_uniform_factory` declare
- **Tested by:** `test_closed_form_derivatives.py::test_a_declared_closed_form_is_the_derivative`, `test_reference_priors.py::test_the_derivatives_of_the_power_prior`, `test_reference_priors.py::test_the_derivatives_of_the_log_uniform_prior`, `test_improper_priors.py::test_the_unnormalised_transform_of_the_flat_prior`
- **Lean:** `caputoDeriv_heavisidePrior`, `priorMgf_heavisidePrior`, `caputoDeriv_powerPrior`, `caputoDeriv_logUniformPrior`, `heavisidePrior_univ`, `powerPrior_univ`, `logUniformPrior_univ`

### The uniform prior

Here $a$ and $b$ are the limits of the interval, and $q$ is the order of the derivative. The uniform prior from $a$ to $b$ has total mass 1 and a moment-generating function that is finite at every $t$. For $t < 0$ the derivatives are differences of incomplete gamma functions. At every real $t$ they are also a power series, whose terms are positive for $t > 0$.

$$ D^q M(t) = \frac{\Gamma(q + 1, sa) - \Gamma(q + 1, sb)}{(b - a)\, s^{q+1}}, \quad s = -t > 0, \qquad D^q M(t) = \frac{1}{b - a} \sum_{k=0}^\infty \frac{t^k}{k!}\, \frac{b^{q+1+k} - a^{q+1+k}}{q + 1 + k} $$

- **Holds when:** $0 \le a < b$ and $q > -1$. The first formula needs $t < 0$. At $t = 0$ the series has one term, which is the moment of order $q$.
- **Used by:** `uniform_log_mgf_derivative` in `MGFdictionary/uniformMGF.py`, which integrates over $[a, b]$ for $t \le 0$ and sums the series for $t > 0$, and `uniform_mgf`
- **Tested by:** `test_closed_form_derivatives.py::test_a_declared_closed_form_is_the_derivative`, `test_closed_form_derivatives.py::test_the_uniform_form_at_a_positive_t`, `test_closed_form_derivatives.py::test_the_moments_of_a_uniform_prior`
- **Lean:** `caputoDeriv_uniformPrior`, `hasSum_caputoDeriv_uniformPrior`, `caputoDeriv_uniformPrior_zero`, `priorMgf_uniformPrior`, `integrable_exp_uniformPrior`, `isProbabilityMeasure_uniformPrior`, `hasSum_caputoDeriv_powerLawMeasure_Ioc`
- **Limits:** the error from cutting off the series is not bounded.

### The broken power-law prior

The density is a power law with slope $\gamma_1$ between $g_1$ and $g_2$, and another one with slope $\gamma_2$ above $g_2$. It has total mass 1. Each derivative is the sum of two power-law formulas. Here $c = -t$ is positive. The moment of order $q$ is finite exactly for $q < \gamma_2$, also where $q$ lies between the two slopes.

$$ D^a M(-c) = c^{-a} \Big\{ \gamma_1 z_1^{\gamma_1} \big[\Gamma(a - \gamma_1, z_1) - \Gamma(a - \gamma_1, z_2)\big] + \gamma_2 (g_1/g_2)^{\gamma_1} z_2^{\gamma_2}\, \Gamma(a - \gamma_2, z_2) \Big\}, \qquad z_i = c\, g_i $$

- **Holds when:** $\gamma_1, \gamma_2 > 0$, $0 < g_1 < g_2$, $c > 0$ and $a$ is any real number. At $t = 0$ the moments have closed forms for $q < \gamma_2$. The case $q = \gamma_1$ has its own formula with $\log(g_2/g_1)$.
- **Used by:** `broken_power_law_log_mgf_derivative` in `MGFdictionary/brokenPowerLawMGF.py`, and `max_finite_moment`, which is $\gamma_2$
- **Tested by:** `test_broken_power_law.py::test_the_closed_form_derivative_matches_quadrature`, `test_broken_power_law.py::test_log_derivative`, `test_broken_power_law.py::test_moments_at_the_origin`, `test_broken_power_law.py::test_density_integrates_to_one`
- **Lean:** `caputoDeriv_brokenPowerLawPrior`, `caputoDeriv_brokenPowerLawPrior_zero`, `caputoDeriv_brokenPowerLawPrior_zero_slope`, `integrable_rpow_brokenPowerLawPrior_iff`, `isProbabilityMeasure_brokenPowerLawPrior`

### The Bessel function in the closed forms

The modified Bessel function of the second kind is defined here by an integral over the positive numbers. This integral is finite and positive, it does not change when the sign of the order changes, and it is elementary at the order $1/2$.

$$ K_\nu(z) = \frac{1}{2} \int_0^\infty x^{\nu-1}\, e^{-\frac{z}{2}(x + 1/x)}\, dx, \qquad K_{-\nu} = K_\nu, \qquad K_{1/2}(z) = \sqrt{\frac{\pi}{2z}}\, e^{-z} $$

- **Holds when:** $z > 0$, for every real order $\nu$.
- **Used by:** `_kve` in `MGFdictionary/generalizedInverseGaussianMGF.py`, which uses the elementary form at the order $1/2$, and `_log_tilted_moment`, which uses $K_{|\nu|}$
- **Tested by:** `test_generalized_inverse_gaussian_prior.py::test_the_bessel_function_keeps_every_digit`
- **Lean:** `besselK`, `integrableOn_besselK`, `besselK_pos`, `besselK_neg`, `besselK_one_half`
- **Limits:** the link to the function `kv` of SciPy and to other definitions of $K$ is not proved. The expansions and recurrences in the code are not proved.

### The generalized inverse Gaussian prior

The prior with the density proportional to $\theta^{p-1} e^{-(\chi/\theta + \psi\theta)/2}$ has total mass 1 with the constant that the package uses. The derivatives of its moment-generating function are ratios of Bessel functions. The last point $t = \psi/2$ has a separate formula with the gamma function.

$$ D^a M(t) = \Big(\frac{\psi}{\psi - 2t}\Big)^{\frac{p+a}{2}} \Big(\frac{\chi}{\psi}\Big)^{\frac{a}{2}}\, \frac{K_{p+a}\big(\sqrt{\chi(\psi - 2t)}\big)}{K_p(\sqrt{\chi\psi})}, \qquad D^a M\Big(\frac{\psi}{2}\Big) = \frac{(\psi/\chi)^{p/2}}{2 K_p(\sqrt{\chi\psi})} \Big(\frac{\chi}{2}\Big)^{p+a}\, \Gamma(-p - a) $$

- **Holds when:** $\chi, \psi > 0$, and $p$ and $a$ are any real numbers. The first formula needs $t < \psi/2$, and the second needs $p < 0$ and $p + a < 0$. At $t = \psi/2$ the integral behind $D^a M$ is finite exactly for $p + a < 0$. Above $\psi/2$ the function $M$ is infinite.
- **Used by:** `generalized_inverse_gaussian_log_mgf_derivative` in `MGFdictionary/generalizedInverseGaussianMGF.py`, and `mgf_finite_below`, which is $\psi/2$
- **Tested by:** `test_generalized_inverse_gaussian_prior.py::test_the_derivative_keeps_its_digits`, `test_generalized_inverse_gaussian_prior.py::test_the_domain_ends_at_half_of_psi`, `test_generalized_inverse_gaussian_prior.py::test_the_density_keeps_its_digits`, `test_closed_form_derivatives.py::test_a_declared_closed_form_is_the_derivative`
- **Lean:** `caputoDeriv_gigPrior`, `caputoDeriv_gigPrior_edge`, `integrable_gigPrior_edge_iff`, `integrable_exp_gigPrior_iff`, `isProbabilityMeasure_gigPrior`, `integral_gig`, `integrableOn_gig`

### The posterior stays generalized inverse Gaussian

A likelihood $c\,\theta^a e^{-b\theta}$ turns a generalized inverse Gaussian prior into a generalized inverse Gaussian posterior with new parameters.

$$ (p,\ \chi,\ \psi) \;\to\; (p + a,\ \chi,\ \psi + 2b) $$

- **Holds when:** $\chi, \psi, c > 0$, $\psi + 2b > 0$, and $a$ and $p$ are any real numbers.
- **Used by:** `MGFDerivative.post_density`, which multiplies the prior density by the likelihood. The code does not use the new parameters.
- **Tested by:** `test_generalized_inverse_gaussian_prior.py::test_the_poisson_posterior_is_of_the_same_family`
- **Lean:** `posterior_gigPrior`

### The inverse Gaussian prior

Here $\mu$ is the mean of the inverse Gaussian prior, and $\lambda$ is its shape. The prior is the generalized inverse Gaussian prior with $p = -1/2$, $\chi = \lambda$ and $\psi = \lambda/\mu^2$. Its moment-generating function is elementary, and its derivatives contain a ratio of Bessel functions.

$$ M(t) = \exp\!\Big(\frac{\lambda}{\mu} \big(1 - r\big)\Big), \quad r = \sqrt{1 - \frac{2\mu^2 t}{\lambda}}, \qquad D^a M(t) = M(t)\, m^a\, \frac{K_{a-1/2}(\lambda/m)}{K_{1/2}(\lambda/m)}, \quad m = \frac{\mu}{r} $$

- **Holds when:** $\mu, \lambda > 0$ and $a$ is any real number. The formula for $M$ holds for $t \le \lambda/(2\mu^2)$, and $M$ is infinite beyond this point. The formula for the derivatives needs $t < \lambda/(2\mu^2)$.
- **Used by:** `inverse_gaussian_cgf` and `inverse_gaussian_log_mgf_derivative` in `MGFdictionary/inverseGaussianMGF.py`
- **Tested by:** `test_inverse_gaussian_prior.py::test_whole_orders_match_the_finite_sum`, `test_inverse_gaussian_prior.py::test_large_orders_match_the_bessel_function`, `test_inverse_gaussian_prior.py::test_the_edge_of_the_domain`, `test_generalized_inverse_gaussian_prior.py::test_the_inverse_gaussian_prior_is_a_special_case`
- **Lean:** `priorMgf_inverseGaussianPrior`, `caputoDeriv_inverseGaussianPrior`, `inverseGaussianPrior_eq_gigPrior`, `isProbabilityMeasure_inverseGaussianPrior`, `integrable_exp_inverseGaussianPrior_iff`, `integrable_inverseGaussianPrior_edge_iff`
- **Limits:** at $t = \lambda/(2\mu^2)$ the integral behind $D^a M$ is finite exactly for $a < 1/2$. The code computes $a = 0$ there and raises an error for every $a > 0$.

### Mixtures of priors

The derivatives of the moment-generating function of a weighted sum of priors are the weighted sums of those of the components. For gamma components they are in closed form.

$$ D^a M(t) = \sum_k w_k\, D^a M_k(t) = \sum_k w_k\, \frac{\Gamma(\alpha_k + a)}{\Gamma(\alpha_k)}\, \frac{\beta_k^{\alpha_k}}{(\beta_k - t)^{\alpha_k + a}} $$

- **Holds when:** the number of components is finite and $w_k \ge 0$. The first equation needs components on positive values whose integrals of $e^{t\theta}$ and $\theta^a e^{t\theta}$ are finite. The second needs $\alpha_k, \beta_k > 0$, $a > -\alpha_k$ and $t < \beta_k$. Components of weight 0 are exempt from the conditions on $t$.
- **Used by:** `gamma_mixture_factory` in `MGFdictionary/gammaMixtureMGF.py`, which adds the components on the log scale and leaves out those of weight 0
- **Tested by:** `test_gamma_mixture_prior.py::test_the_derivative_keeps_its_digits`, `test_gamma_mixture_prior.py::test_a_component_of_weight_zero_has_no_effect`
- **Lean:** `caputoDeriv_mixture`, `caputoDeriv_mixture_of_lt`, `caputoDeriv_gammaMixture`, `integrable_mixture_iff`, `integral_mixture`, `isProbabilityMeasure_mixture`

### The posterior of a mixture

The posterior of a mixture is the mixture of the posteriors of its components. Each new weight is the old weight times the evidence of that component, divided by the sum of these products. A gamma mixture stays a gamma mixture.

$$ w_k \;\to\; \frac{w_k\, D^a M_k(-b)}{\sum_j w_j\, D^a M_j(-b)}, \qquad (\alpha_k, \beta_k) \;\to\; (\alpha_k + a,\ \beta_k + b) $$

- **Holds when:** the likelihood is $c\,\theta^a e^{-b\theta}$ with $c > 0$ and a real $a$. Every component with a positive weight has only positive values. Its $M_k$ is finite at $-b$, and its evidence is finite. The general version, `posterior_mixture`, allows any nonnegative likelihood. Gamma components need $a > -\alpha_k$, and those with a positive weight need $b > -\beta_k$.
- **Used by:** the posterior methods of `MGFDerivative` under the `"gamma mixture"` prior. The code integrates the mixture density and does not compute the new weights.
- **Tested by:** `test_gamma_mixture_prior.py::test_the_posterior_is_the_conjugate_mixture`
- **Lean:** `posterior_mixture`, `posterior_mixture_kernel`, `posterior_gammaMixture`

### The truncated normal prior

Here $\mu$ and $\sigma$ are the mean and the standard deviation of a normal distribution, and $\ell$ is the lower limit of the prior. The prior is this normal distribution conditioned on $\theta > \ell$. Its moment-generating function is finite at every $t$. It contains the probability $S(x) = \frac{1}{\sqrt{2\pi}} \int_x^\infty e^{-y^2/2}\, dy$ that a standard normal variable exceeds $x$.

$$ M(t) = e^{\mu t + \sigma^2 t^2/2}\, \frac{S(\alpha - \sigma t)}{S(\alpha)}, \qquad E[\theta] = \mu + \sigma\, \frac{e^{-\alpha^2/2}}{\sqrt{2\pi}\, S(\alpha)}, \qquad \alpha = \frac{\ell - \mu}{\sigma} $$

- **Holds when:** $\sigma > 0$, for every real $\mu$, $\ell$ and $t$.
- **Used by:** `truncated_normal_cgf` in `MGFdictionary/truncatedNormalMGF.py`. The package does not compute the mean with this formula.
- **Tested by:** `test_truncated_normal_prior.py::test_the_cgf`, `test_truncated_normal_prior.py::test_the_frailty_has_mean_one`
- **Lean:** `priorMgf_truncatedNormalPrior`, `integral_id_truncatedNormalPrior`, `integrable_exp_truncatedNormalPrior`, `isProbabilityMeasure_truncatedNormalPrior`, `truncatedNormalPrior_eq_cond`, `truncatedNormalPrior_pos`, `normalTail`, `normalTail_eq_integral`
- **Limits:** the package has no closed form for the derivatives of order $a > 0$ and computes them by quadrature. `caputoDeriv_priorMgf` covers the integral when $\ell \ge 0$.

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

- No proof shows that the functions of SciPy and mpmath compute the integrals in the closed forms. These
  integrals are Tricomi's function $U$, the incomplete gamma function $\Gamma(a, z)$ and the Bessel function $K$.
- No formula for the derivatives of the truncated normal prior is proved. The package computes them by numerical
  integration.
- The closed forms of the incomplete moment-generating functions of single priors have no proof. An incomplete
  moment-generating function gives the distribution function of the posterior.
- The closed form of the tempered stable prior has no proof. The package has no closed form for the lognormal,
  Weibull and Burr XII priors.
- No proof covers the corrected Laplace approximation for clusters of latent parameters.
- No proof covers the value of the integral that `MGFLinearModel` computes for a fractional order beside an
  offset.
- No proof shows that two latent parameters are independent given the data. `MGFLinearModel.post_ratio_cdf` uses
  this.
- No proof covers how `MGFLinearModel` finds the clusters of latent parameters.
