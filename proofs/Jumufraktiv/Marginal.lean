import Jumufraktiv.Boundary
import Mathlib.Probability.Distributions.Poisson.Basic

/-!
# The evidence as a derivative

The package applies to a likelihood of the form `c θᵃ exp(-b θ)`. The likelihood of several
observations has this form again, and its integral over the prior is a derivative of the
moment-generating function. Here the order `a` is a whole number.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

variable {μ : Measure ℝ} {t₀ : ℝ} {ι : Type*}

/-- The likelihood of the parameter $\theta$ for one observation, $c\, \theta^a e^{-b\theta}$. The
numbers $c$, $a$ and $b$ depend on the observation, and $a$ is a whole number. -/
noncomputable def kernel (c : ℝ) (a : ℕ) (b θ : ℝ) : ℝ := c * θ ^ a * exp (-b * θ)

/-- The likelihood of several observations is the product of theirs. It has the same form, with the
product of the $c_i$, the sum of the $a_i$ and the sum of the $b_i$. -/
theorem prod_kernel (s : Finset ι) (c : ι → ℝ) (a : ι → ℕ) (b : ι → ℝ) (θ : ℝ) :
    ∏ i ∈ s, kernel (c i) (a i) (b i) θ
      = kernel (∏ i ∈ s, c i) (∑ i ∈ s, a i) (∑ i ∈ s, b i) θ := by
  simp only [kernel, Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum, ← exp_sum,
    Finset.sum_neg_distrib, Finset.sum_mul, neg_mul]

/-- Let the prior have only positive values and let its moment-generating function be finite at some
$t_0 > -b$. Then the evidence of the likelihood $c\, \theta^a e^{-b\theta}$ is
$\int c\, \theta^a e^{-b\theta}\, \mu(d\theta) = c\, M^{(a)}(-b)$. -/
theorem integral_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (c : ℝ) (a : ℕ) {b : ℝ} (hb : -b < t₀) :
    ∫ θ, kernel c a b θ ∂μ = c * iteratedDeriv a (priorMgf μ) (-b) := by
  simp only [kernel, mul_assoc, integral_const_mul, iteratedDeriv_priorMgf hpos hint hb]

/-- Let the prior have only positive values, and let $e^{-b\theta}$ and $\theta^a e^{-b\theta}$ have
finite integrals. Then the evidence of the likelihood $c\, \theta^a e^{-b\theta}$ is $c$ times the
$a$-th derivative from the left of the moment-generating function at $-b$. This covers $b = 0$ under
a heavy-tailed prior. -/
theorem integral_kernel_boundary (hpos : ∀ᵐ θ ∂μ, 0 < θ) (c : ℝ) (a : ℕ) {b : ℝ}
    (hint : Integrable (fun θ => exp (-b * θ)) μ)
    (hmom : Integrable (fun θ => θ ^ a * exp (-b * θ)) μ) :
    ∫ θ, kernel c a b θ ∂μ = c * iteratedDerivWithin a (priorMgf μ) (Iic (-b)) (-b) := by
  simp only [kernel, mul_assoc, integral_const_mul,
    iteratedDerivWithin_priorMgf hpos hint hmom le_rfl]

/-- The evidence of several observations that share one parameter,
$\int \prod_i c_i\, \theta^{a_i} e^{-b_i\theta}\, \mu(d\theta)
= \big(\prod_i c_i\big)\, M^{(\sum_i a_i)}\big(-\sum_i b_i\big)$. The prior has only positive values
and its moment-generating function is finite at some $t_0 > -\sum_i b_i$. -/
theorem integral_prod_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (s : Finset ι) (c : ι → ℝ) (a : ι → ℕ) (b : ι → ℝ) (hb : -∑ i ∈ s, b i < t₀) :
    ∫ θ, ∏ i ∈ s, kernel (c i) (a i) (b i) θ ∂μ
      = (∏ i ∈ s, c i) * iteratedDeriv (∑ i ∈ s, a i) (priorMgf μ) (-∑ i ∈ s, b i) := by
  simp only [prod_kernel, integral_kernel hpos hint _ _ hb]

/-- The probability of the count $y$ under a Poisson distribution with mean $E\theta$, where $E$ is
the exposure, is the likelihood above with $c = E^y / y!$, $a = y$ and $b = E$. -/
theorem poisson_eq_kernel (E : ℝ≥0) (y : ℕ) (θ : ℝ≥0) :
    (poissonMeasure (E * θ)).real {y} = kernel (E ^ y / y !) y E θ := by
  simp [poissonMeasure_real_singleton, kernel, mul_pow]
  ring

theorem prod_poisson_ae_eq_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (E : ι → ℝ≥0)
    (y : ι → ℕ) :
    (fun θ => ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i})
      =ᵐ[μ] kernel (∏ i ∈ s, (E i : ℝ) ^ y i / (y i) !) (∑ i ∈ s, y i) (∑ i ∈ s, (E i : ℝ)) :=
  hpos.mono fun θ hθ => by simp only [poisson_eq_kernel, coe_toNNReal θ hθ.le, prod_kernel]

/-- The evidence of independent Poisson counts $y_i$ with means $E_i\theta$ is
$\big(\prod_i E_i^{y_i} / y_i!\big)\, M^{(\sum_i y_i)}\big(-\sum_i E_i\big)$. The prior has only
positive values and its moment-generating function is finite at some $t_0 > -\sum_i E_i$. A prior of
finite mass meets the second condition with $t_0 = 0$ when an exposure is positive. -/
theorem integral_prod_poisson (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (s : Finset ι) (E : ι → ℝ≥0) (y : ι → ℕ) (hE : -∑ i ∈ s, (E i : ℝ) < t₀) :
    ∫ θ, ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i} ∂μ
      = (∏ i ∈ s, (E i : ℝ) ^ y i / (y i) !)
        * iteratedDeriv (∑ i ∈ s, y i) (priorMgf μ) (-∑ i ∈ s, (E i : ℝ)) := by
  rw [integral_congr_ae (prod_poisson_ae_eq_kernel hpos s E y), integral_kernel hpos hint _ _ hE]

end Jumufraktiv
