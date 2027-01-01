import Jumufraktiv.Mgf
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap

/-!
# Priors with a density

A prior with a density is a measure on a set of positive numbers. Its density need not integrate to
1, so an improper prior is included. Integrals over the prior are integrals of the density times the
integrand.
-/

namespace Jumufraktiv

open MeasureTheory Set Real

section Integrals

variable {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} {p : Ω → ℝ}

theorem integral_withDensity_ofReal (hp : AEMeasurable p ν) (hp0 : 0 ≤ᵐ[ν] p) (f : Ω → ℝ) :
    ∫ θ, f θ ∂ν.withDensity (fun θ => ENNReal.ofReal (p θ)) = ∫ θ, p θ * f θ ∂ν := by
  rw [integral_withDensity_eq_integral_toReal_smul₀ hp.ennreal_ofReal (by simp)]
  exact integral_congr_ae (hp0.mono fun θ hθ => by
    simp only [ENNReal.toReal_ofReal hθ, smul_eq_mul])

theorem integrable_withDensity_ofReal_iff (hp : AEMeasurable p ν) (hp0 : 0 ≤ᵐ[ν] p) (f : Ω → ℝ) :
    Integrable f (ν.withDensity fun θ => ENNReal.ofReal (p θ))
      ↔ Integrable (fun θ => p θ * f θ) ν := by
  rw [integrable_withDensity_iff_integrable_smul₀' hp.ennreal_ofReal (by simp)]
  exact integrable_congr (hp0.mono fun θ hθ => by
    simp only [ENNReal.toReal_ofReal hθ, smul_eq_mul])

end Integrals

theorem integrableOn_rpow_mul_exp {a z : ℝ} (ha : 0 < a) (hz : 0 < z) :
    IntegrableOn (fun x => x ^ (a - 1) * exp (-(z * x))) (Ioi 0) := by
  refine .of_integral_ne_zero ?_
  rw [integral_rpow_mul_exp_neg_mul_Ioi ha hz]
  positivity

variable {S : Set ℝ} {p : ℝ → ℝ} {μ : Measure ℝ} {t : ℝ}

/-- The prior with the density $p(\theta)$ for $\theta$ in the set $S$ and the density 0 outside
it. Lean replaces a negative value of $p$ by 0. -/
noncomputable def densityMeasure (S : Set ℝ) (p : ℝ → ℝ) : Measure ℝ :=
  (volume.restrict S).withDensity fun θ => ENNReal.ofReal (p θ)

theorem densityMeasure_ae_mem (hS : MeasurableSet S) : ∀ᵐ θ ∂densityMeasure S p, θ ∈ S :=
  (withDensity_absolutelyContinuous _ _).ae_le (ae_restrict_mem hS)

theorem densityMeasure_pos (hS : MeasurableSet S) (h0 : S ⊆ Ioi 0) :
    ∀ᵐ θ ∂densityMeasure S p, 0 < θ :=
  (densityMeasure_ae_mem hS).mono fun _ hθ => h0 hθ

theorem densityMeasure_congr (hS : MeasurableSet S) {q : ℝ → ℝ} (h : EqOn p q S) :
    densityMeasure S p = densityMeasure S q :=
  withDensity_congr_ae ((ae_restrict_mem hS).mono fun θ hθ => by simp only [h hθ])

theorem integral_densityMeasure (hS : MeasurableSet S) (hp : Measurable p)
    (hp0 : ∀ θ ∈ S, 0 ≤ p θ) (f : ℝ → ℝ) :
    ∫ θ, f θ ∂densityMeasure S p = ∫ θ in S, p θ * f θ :=
  integral_withDensity_ofReal hp.aemeasurable ((ae_restrict_mem hS).mono hp0) f

theorem integrable_densityMeasure_iff (hS : MeasurableSet S) (hp : Measurable p)
    (hp0 : ∀ θ ∈ S, 0 ≤ p θ) (f : ℝ → ℝ) :
    Integrable f (densityMeasure S p) ↔ IntegrableOn (fun θ => p θ * f θ) S :=
  integrable_withDensity_ofReal_iff hp.aemeasurable ((ae_restrict_mem hS).mono hp0) f

theorem isProbabilityMeasure_densityMeasure (hS : MeasurableSet S) (hp0 : ∀ θ ∈ S, 0 ≤ p θ)
    (h1 : ∫ θ in S, p θ = 1) : IsProbabilityMeasure (densityMeasure S p) := by
  refine ⟨?_⟩
  rw [densityMeasure, withDensity_apply _ .univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal (.of_integral_ne_zero (by simp [h1]))
      ((ae_restrict_mem hS).mono hp0), h1, ENNReal.ofReal_one]

theorem densityMeasure_univ_eq_top (hS : MeasurableSet S) (hp : Measurable p)
    (hp0 : ∀ θ ∈ S, 0 ≤ p θ) (h : ¬ IntegrableOn p S) : densityMeasure S p univ = ⊤ := by
  by_contra hne
  have : IsFiniteMeasure (densityMeasure S p) := ⟨lt_top_iff_ne_top.2 hne⟩
  exact h (by simpa using
    (integrable_densityMeasure_iff hS hp hp0 fun _ => 1).1 (integrable_const 1))

/-- The moment-generating function of an improper prior is infinite at every $t \ge 0$. The prior
has only positive values, and its total mass is infinite. -/
theorem not_integrable_exp_of_univ_eq_top (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ univ = ⊤)
    (ht : 0 ≤ t) : ¬ Integrable (fun θ => exp (t * θ)) μ := by
  intro h
  have h1 : Integrable (fun _ => (1 : ℝ)) μ := h.mono' (by fun_prop) (hpos.mono fun θ hθ => by
    rw [norm_one]
    exact one_le_exp (by positivity))
  have h2 := (integrable_const_iff.1 h1).resolve_left one_ne_zero
  exact measure_ne_top μ univ hμ

theorem caputoDeriv_densityMeasure (hS : MeasurableSet S) (h0 : S ⊆ Ioi 0) (hp : Measurable p)
    (hp0 : ∀ θ ∈ S, 0 ≤ p θ) (hint : IntegrableOn (fun θ => p θ * exp (t * θ)) S) (a : ℝ) :
    caputoDeriv a (priorMgf (densityMeasure S p)) t
      = ∫ θ in S, p θ * (θ ^ a * exp (t * θ)) := by
  rw [caputoDeriv_priorMgf (densityMeasure_pos hS h0)
    ((integrable_densityMeasure_iff hS hp hp0 _).2 hint), integral_densityMeasure hS hp hp0]

end Jumufraktiv
