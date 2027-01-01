import Jumufraktiv.Mgf
import Mathlib.Probability.Distributions.Gamma
import Mathlib.Probability.Distributions.Poisson.Basic

/-!
# The evidence as a derivative

The package applies to a likelihood of the form `c θᵃ exp(-b θ)`. The likelihood of several
observations has this form again, and its integral over the prior is a derivative of the
moment-generating function. The order `a` is a real number.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

variable {μ : Measure ℝ} {ι : Type*}

/-- The likelihood of the parameter $\theta > 0$ for one observation, $c\, \theta^a e^{-b\theta}$.
The numbers $c$, $a$ and $b$ depend on the observation. -/
noncomputable def kernel (c a b θ : ℝ) : ℝ := c * θ ^ a * exp (-b * θ)

/-- The likelihood of several observations is the product of theirs. For $\theta > 0$ it has the
same form, with the product of the $c_i$, the sum of the $a_i$ and the sum of the $b_i$. -/
theorem prod_kernel (s : Finset ι) (c a b : ι → ℝ) {θ : ℝ} (hθ : 0 < θ) :
    ∏ i ∈ s, kernel (c i) (a i) (b i) θ
      = kernel (∏ i ∈ s, c i) (∑ i ∈ s, a i) (∑ i ∈ s, b i) θ := by
  simp only [kernel, Finset.prod_mul_distrib, ← rpow_sum_of_pos hθ, ← exp_sum,
    Finset.sum_neg_distrib, Finset.sum_mul, neg_mul]

theorem measurable_kernel (c a b : ℝ) : Measurable (kernel c a b) := by
  unfold kernel
  fun_prop

theorem kernel_nonneg {c : ℝ} (hc : 0 ≤ c) (a b : ℝ) {θ : ℝ} (hθ : 0 ≤ θ) : 0 ≤ kernel c a b θ := by
  unfold kernel
  positivity

theorem kernel_pos {c : ℝ} (hc : 0 < c) (a b : ℝ) {θ : ℝ} (hθ : 0 < θ) : 0 < kernel c a b θ := by
  unfold kernel
  positivity

theorem integrable_kernel_iff {a b c : ℝ} (hc : c ≠ 0) :
    Integrable (kernel c a b) μ ↔ Integrable (fun θ => θ ^ a * exp (-b * θ)) μ := by
  unfold kernel
  simpa only [mul_assoc] using integrable_const_mul_iff hc.isUnit _

/-- The evidence of the likelihood $c\, \theta^a e^{-b\theta}$ is $\int c\, \theta^a e^{-b\theta}\,
\mu(d\theta) = c\, D^a M(-b)$ for every real $a$. The prior has only positive values and may be
improper, and its moment-generating function $M$ is finite at $-b$. If the evidence is infinite,
Lean gives both sides the value 0. -/
theorem integral_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (c a : ℝ) {b : ℝ}
    (hint : Integrable (fun θ => exp (-b * θ)) μ) :
    ∫ θ, kernel c a b θ ∂μ = c * caputoDeriv a (priorMgf μ) (-b) := by
  simp only [kernel, mul_assoc, integral_const_mul, caputoDeriv_priorMgf hpos hint a]

/-- The evidence of several observations that share one parameter,
$\int \prod_i c_i\, \theta^{a_i} e^{-b_i\theta}\, \mu(d\theta)
= \big(\prod_i c_i\big)\, D^A M\big(-\sum_i b_i\big)$ with the order $A = \sum_i a_i$. The
prior has only positive values, and its moment-generating function is finite at $-\sum_i b_i$. If
the evidence is infinite, Lean gives both sides the value 0. -/
theorem integral_prod_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (c a b : ι → ℝ)
    (hint : Integrable (fun θ => exp (-(∑ i ∈ s, b i) * θ)) μ) :
    ∫ θ, ∏ i ∈ s, kernel (c i) (a i) (b i) θ ∂μ
      = (∏ i ∈ s, c i) * caputoDeriv (∑ i ∈ s, a i) (priorMgf μ) (-∑ i ∈ s, b i) := by
  rw [integral_congr_ae (hpos.mono fun _ => prod_kernel s c a b), integral_kernel hpos _ _ hint]

/-- The probability of the count $y$ under a Poisson distribution with mean $E\theta$, where $E$ is
the exposure, is the likelihood above with $c = E^y / y!$, $a = y$ and $b = E$. -/
theorem poisson_eq_kernel (E : ℝ≥0) (y : ℕ) (θ : ℝ≥0) :
    (poissonMeasure (E * θ)).real {y} = kernel (E ^ y / y !) y E θ := by
  simp [poissonMeasure_real_singleton, kernel, mul_pow]
  ring

theorem prod_poisson_ae_eq_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (E : ι → ℝ≥0)
    (y : ι → ℕ) :
    (fun θ => ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i})
      =ᵐ[μ] kernel (∏ i ∈ s, (E i : ℝ) ^ y i / (y i) !) (∑ i ∈ s, (y i : ℝ))
        (∑ i ∈ s, (E i : ℝ)) :=
  hpos.mono fun θ hθ => by
    simp only [poisson_eq_kernel, coe_toNNReal θ hθ.le, prod_kernel s _ _ _ hθ]

/-- The evidence of independent Poisson counts $y_i$ with means $E_i\theta$ is
$\big(\prod_i E_i^{y_i} / y_i!\big)\, M^{(A)}\big(-\sum_i E_i\big)$ with the whole order
$A = \sum_i y_i$. The prior has only positive values, and its moment-generating function is finite
at $-\sum_i E_i$. A prior of finite mass always meets the second condition. If the evidence is
infinite, Lean gives both sides the value 0. -/
theorem integral_prod_poisson (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (E : ι → ℝ≥0) (y : ι → ℕ)
    (hint : Integrable (fun θ => exp (-(∑ i ∈ s, (E i : ℝ)) * θ)) μ) :
    ∫ θ, ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i} ∂μ
      = (∏ i ∈ s, (E i : ℝ) ^ y i / (y i) !)
        * caputoDeriv (∑ i ∈ s, (y i : ℝ)) (priorMgf μ) (-∑ i ∈ s, (E i : ℝ)) := by
  rw [integral_congr_ae (prod_poisson_ae_eq_kernel hpos s E y),
    integral_kernel hpos _ _ hint]

/-- The density of the gamma distribution with the known shape $\alpha$ and the rate $\theta$ at
$y \ge 0$ is the likelihood above with $c = y^{\alpha-1} / \Gamma(\alpha)$, $a = \alpha$ and
$b = y$. For $\alpha < 1$ the density is infinite at $y = 0$, where Lean gives it the value 0. The
package requires $y > 0$. -/
theorem gammaPDFReal_eq_kernel (α θ : ℝ) {y : ℝ} (hy : 0 ≤ y) :
    gammaPDFReal α θ y = kernel (y ^ (α - 1) / Gamma α) α y θ := by
  rw [gammaPDFReal, ite_eq_left hy, kernel]
  ring_nf

theorem prod_gammaPDFReal_ae_eq (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (α y : ι → ℝ)
    (hy : ∀ i ∈ s, 0 < y i) :
    (fun θ => ∏ i ∈ s, gammaPDFReal (α i) θ (y i))
      =ᵐ[μ] kernel (∏ i ∈ s, y i ^ (α i - 1) / Gamma (α i)) (∑ i ∈ s, α i) (∑ i ∈ s, y i) :=
  hpos.mono fun θ hθ => by
    simp only [← prod_kernel s _ α y hθ]
    exact Finset.prod_congr rfl fun i hi => gammaPDFReal_eq_kernel (α i) θ (hy i hi).le

/-- The evidence of independent observations $y_i > 0$ from gamma distributions with known shapes
$\alpha_i$ and the unknown rate $\theta$ is
$\Big(\prod_i \frac{y_i^{\alpha_i-1}}{\Gamma(\alpha_i)}\Big)\, D^A M\big(-\sum_i y_i\big)$ with the
order $A = \sum_i \alpha_i$, which need not be whole. The prior has only positive values, and its
moment-generating function is finite at $-\sum_i y_i$. If the evidence is infinite, Lean gives both
sides the value 0. -/
theorem integral_prod_gammaPDFReal (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (α y : ι → ℝ)
    (hy : ∀ i ∈ s, 0 < y i)
    (hint : Integrable (fun θ => exp (-(∑ i ∈ s, y i) * θ)) μ) :
    ∫ θ, ∏ i ∈ s, gammaPDFReal (α i) θ (y i) ∂μ
      = (∏ i ∈ s, y i ^ (α i - 1) / Gamma (α i))
        * caputoDeriv (∑ i ∈ s, α i) (priorMgf μ) (-∑ i ∈ s, y i) := by
  rw [integral_congr_ae (prod_gammaPDFReal_ae_eq hpos s α y hy),
    integral_kernel hpos _ _ hint]

end Jumufraktiv
