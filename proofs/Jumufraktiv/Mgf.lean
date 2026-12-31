import Mathlib.Probability.Moments.MGFAnalytic

/-!
# Derivatives of the moment-generating function

A prior is a measure `μ` on the real line that gives all its mass to positive values. It need not
be finite, so an improper prior is included. Its moment-generating function `M` is finite up to some
point `t₀`, which the package calls `mgf_finite_below`. This file gives the derivatives of `M` of
whole order below `t₀`.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real

variable {μ : Measure ℝ} {t t₀ : ℝ}

/-- The moment-generating function of the prior, $M(t) = \int e^{t\theta}\, \mu(d\theta)$. Lean
gives it the value 0 where the integral is infinite. -/
noncomputable def priorMgf (μ : Measure ℝ) (t : ℝ) : ℝ := ∫ θ, exp (t * θ) ∂μ

theorem integrable_exp_of_le (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (ht : t ≤ t₀) : Integrable (fun θ => exp (t * θ)) μ := by
  refine hint.mono' (by fun_prop) (hpos.mono fun θ hθ => ?_)
  rw [norm_of_nonneg (exp_pos _).le]
  gcongr

theorem mem_interior_integrableExpSet (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) :
    t ∈ interior (integrableExpSet id μ) :=
  mem_interior.2 ⟨Iio t₀, fun _ hs => integrable_exp_of_le hpos hint (le_of_lt hs), isOpen_Iio, ht⟩

/-- Let the prior have only positive values and let $\int e^{t_0\theta}\, \mu(d\theta)$ be finite.
Then $\theta^n e^{t\theta}$ has a finite integral for every $t < t_0$ and every whole $n$. -/
theorem integrable_pow_mul_exp (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
    Integrable (fun θ => θ ^ n * exp (t * θ)) μ :=
  integrable_pow_mul_exp_of_mem_interior_integrableExpSet
    (mem_interior_integrableExpSet hpos hint ht) n

/-- Let the prior have only positive values and let $\int e^{t_0\theta}\, \mu(d\theta)$ be finite.
Then for every $t < t_0$ and every whole $n$, the $n$-th derivative of the moment-generating
function is $M^{(n)}(t) = \int \theta^n e^{t\theta}\, \mu(d\theta)$. -/
theorem iteratedDeriv_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
    iteratedDeriv n (priorMgf μ) t = ∫ θ, θ ^ n * exp (t * θ) ∂μ :=
  iteratedDeriv_mgf (mem_interior_integrableExpSet hpos hint ht) n

/-- For a prior of finite mass on positive values, such as a probability distribution, the formula
$M^{(n)}(t) = \int \theta^n e^{t\theta}\, \mu(d\theta)$ holds at every $t < 0$ without a further
condition. -/
theorem iteratedDeriv_priorMgf_of_neg [IsFiniteMeasure μ] (hpos : ∀ᵐ θ ∂μ, 0 < θ) (ht : t < 0)
    (n : ℕ) : iteratedDeriv n (priorMgf μ) t = ∫ θ, θ ^ n * exp (t * θ) ∂μ :=
  iteratedDeriv_priorMgf hpos (t₀ := 0) (by simp) ht n

end Jumufraktiv
