# Theorem map

$M$ is the moment-generating function of the prior $\mu$, and $M^{(n)}$ its derivative of whole
order $n$. The theorems are in the namespace `Jumufraktiv`, and [`STATEMENTS.md`](STATEMENTS.md)
gives their conditions. "Proved" means that the proof has no gap and no added axiom.

| Lean theorem | Mathematical statement | Python implementation | Test | Status |
|---|---|---|---|---|
| `iteratedDeriv_priorMgf`, `iteratedDeriv_priorMgf_of_neg` | $M^{(n)}(t) = \int \theta^n e^{t\theta}\, \mu(d\theta)$ below the last point where $M$ is finite | `mgfDerivative` in `derivativeDispatch.py`, and `numeric_expectation.py`, which computes the integral. `mgf_finite_below` declares the point. | `test_analytic_reference.py::test_integer_derivative_matches_closed_form`, `test_default_quadrature.py::test_unlike_points_do_not_hide_each_other` | proved |
| `iteratedDerivWithin_priorMgf` | the same at the last point, for the derivative from the left, when the integral is finite | the integral at $t = 0$, which `check_integral_exists` in `numeric_expectation.py` allows below `max_finite_moment` | `test_broken_power_law.py::test_an_integer_moment_between_the_slopes` | proved |
| `prod_kernel` | observations with likelihoods $c_i \theta^{a_i} e^{-b_i\theta}$ have the product of the $c_i$ and the sums of the $a_i$ and $b_i$ | the functions in `like_stats/`, where each $a_i$ is whole (Poisson, Pareto, Weibull and others) | `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood` | proved |
| `integral_kernel`, `integral_prod_kernel`, `integral_kernel_boundary` | $\int c\, \theta^a e^{-b\theta}\, \mu(d\theta) = c\, M^{(a)}(-b)$ | `MGFDerivative.evidence` | `test_analytic_reference.py::test_evidence_matches_closed_form` | proved |
| `poisson_eq_kernel`, `integral_prod_poisson` | the evidence of Poisson counts $y_i$ with exposures $E_i$ is $\prod_i (E_i^{y_i} / y_i!)\, M^{(\sum y_i)}(-\sum E_i)$ | `like_stats/Poisson.py`, `MGFDerivative.evidence` | `test_likelihood_correctness.py::test_statistics_reconstruct_the_likelihood`, `test_analytic_reference.py::test_evidence_matches_closed_form` | proved |
| `Example.iteratedDeriv_flat`, `Example.evidence_flat` | $M^{(n)}(-b) = n! / b^{n+1}$ for the flat prior, and a numerical evidence of 80/729 | none, a check that the conditions can hold together | none | proved |

Not proved yet: several latent parameters, the posterior and its moments, the closed forms of the
priors, and fractional orders.
