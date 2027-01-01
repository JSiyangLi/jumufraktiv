import Jumufraktiv.Groups
import Jumufraktiv.Posterior
import Mathlib.Probability.Distributions.Gamma

/-!
# The gamma prior

Mathlib's `gammaMeasure α β` is the gamma distribution with shape `α` and rate `β`. Its density at
`θ > 0` is `β ^ α / Γ(α) * θ ^ (α - 1) * exp (-β θ)`.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

variable {α β t : ℝ} {ι : Type*}

theorem measurable_gammaPDF (α β : ℝ) : Measurable (gammaPDF α β) :=
  (measurable_gammaPDFReal α β).ennreal_ofReal

theorem gammaMeasure_pos : ∀ᵐ θ ∂gammaMeasure α β, 0 < θ := by
  rw [gammaMeasure, ae_withDensity_iff (measurable_gammaPDF α β)]
  filter_upwards [Measure.ae_ne volume 0] with θ hθ h
  exact lt_of_le_of_ne (not_lt.1 fun h' => h (gammaPDF_of_neg h')) hθ.symm

theorem integral_gammaMeasure (hα : 0 < α) (hβ : 0 < β) (f : ℝ → ℝ) :
    ∫ θ, f θ ∂gammaMeasure α β
      = ∫ θ in Ioi 0, β ^ α / Gamma α * θ ^ (α - 1) * exp (-(β * θ)) * f θ := by
  rw [← integral_Ici_eq_integral_Ioi, ← integral_indicator measurableSet_Ici, gammaMeasure,
    integral_withDensity_eq_integral_toReal_smul (measurable_gammaPDF α β) (by simp [gammaPDF])]
  refine integral_congr_ae (.of_forall fun θ => ?_)
  simp only [gammaPDF, ENNReal.toReal_ofReal (gammaPDFReal_nonneg hα hβ θ)]
  simp only [gammaPDFReal, indicator, mem_Ici, smul_eq_mul, ite_mul, zero_mul]

theorem integral_pow_mul_exp_gammaMeasure (hα : 0 < α) (hβ : 0 < β) (ht : t < β) (n : ℕ) :
    ∫ θ, θ ^ n * exp (t * θ) ∂gammaMeasure α β
      = Gamma (α + n) / Gamma α * (β ^ α / (β - t) ^ (α + n)) := by
  have h : ∫ θ in Ioi 0, β ^ α / Gamma α * θ ^ (α - 1) * exp (-(β * θ)) * (θ ^ n * exp (t * θ))
      = ∫ θ in Ioi 0, β ^ α / Gamma α * (θ ^ (α + n - 1) * exp (-((β - t) * θ))) := by
    refine setIntegral_congr_fun measurableSet_Ioi fun θ (hθ : 0 < θ) => ?_
    simp only [show α + n - 1 = α - 1 + n by ring, rpow_add_natCast hθ.ne',
      show -((β - t) * θ) = -(β * θ) + t * θ by ring, exp_add]
    ring
  rw [integral_gammaMeasure hα hβ, h, integral_const_mul,
    integral_rpow_mul_exp_neg_mul_Ioi (by positivity) (sub_pos.2 ht), one_div,
    inv_rpow (sub_pos.2 ht).le]
  ring

theorem integrable_exp_gammaMeasure (hα : 0 < α) (hβ : 0 < β) (ht : t < β) :
    Integrable (fun θ => exp (t * θ)) (gammaMeasure α β) := by
  refine .of_integral_ne_zero ?_
  have h := integral_pow_mul_exp_gammaMeasure hα hβ ht 0
  simp only [pow_zero, one_mul] at h
  rw [h]
  have := sub_pos.2 ht
  positivity

/-- The $n$-th derivative of the moment-generating function of the gamma prior with shape
$\alpha > 0$ and rate $\beta > 0$ is, at every $t < \beta$,
$M^{(n)}(t)
= \frac{\Gamma(\alpha + n)}{\Gamma(\alpha)}\, \frac{\beta^\alpha}{(\beta - t)^{\alpha + n}}$. -/
theorem iteratedDeriv_gammaMeasure (hα : 0 < α) (hβ : 0 < β) (ht : t < β) (n : ℕ) :
    iteratedDeriv n (priorMgf (gammaMeasure α β)) t
      = Gamma (α + n) / Gamma α * (β ^ α / (β - t) ^ (α + n)) := by
  obtain ⟨t₀, h, h₀⟩ := exists_between ht
  rw [iteratedDeriv_priorMgf gammaMeasure_pos (integrable_exp_gammaMeasure hα hβ h₀) h,
    integral_pow_mul_exp_gammaMeasure hα hβ ht]

/-- The moment-generating function of the gamma prior with shape $\alpha > 0$ and rate $\beta > 0$
is $M(t) = \big(\beta / (\beta - t)\big)^\alpha$ at every $t < \beta$. -/
theorem priorMgf_gammaMeasure (hα : 0 < α) (hβ : 0 < β) (ht : t < β) :
    priorMgf (gammaMeasure α β) t = (β / (β - t)) ^ α := by
  have h := iteratedDeriv_gammaMeasure hα hβ ht 0
  rwa [iteratedDeriv_zero, Nat.cast_zero, add_zero, div_self (Gamma_pos_of_pos hα).ne', one_mul,
    ← div_rpow hβ.le (sub_pos.2 ht).le] at h

/-- Under the gamma prior with shape $\alpha > 0$ and rate $\beta > 0$, independent Poisson counts
$y_i$ with means $E_i\theta$ have the evidence
$\Big(\prod_i \frac{E_i^{y_i}}{y_i!}\Big)\, \frac{\Gamma(\alpha + A)}{\Gamma(\alpha)}\,
\frac{\beta^\alpha}{(\beta + B)^{\alpha + A}}$ with $A = \sum_i y_i$ and $B = \sum_i E_i$. -/
theorem integral_prod_poisson_gammaMeasure (hα : 0 < α) (hβ : 0 < β) (s : Finset ι) (E : ι → ℝ≥0)
    (y : ι → ℕ) :
    ∫ θ, ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i} ∂gammaMeasure α β
      = (∏ i ∈ s, (E i : ℝ) ^ y i / (y i) !)
        * (Gamma (α + ∑ i ∈ s, y i) / Gamma α
          * (β ^ α / (β + ∑ i ∈ s, (E i : ℝ)) ^ (α + ∑ i ∈ s, y i))) := by
  have := isProbabilityMeasure_gammaMeasure hα hβ
  have hE : 0 ≤ ∑ i ∈ s, (E i : ℝ) := Finset.sum_nonneg fun _ _ => NNReal.coe_nonneg _
  rw [integral_prod_poisson_of_finite gammaMeasure_pos, iteratedDeriv_gammaMeasure hα hβ
    (by linarith), sub_neg_eq_add, Nat.cast_sum]

/-- The posterior of a gamma prior is a gamma distribution. With shape $\alpha > 0$, rate
$\beta > 0$ and the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ and $b > -\beta$, the
posterior has the shape $\alpha + a$ and the rate $\beta + b$. -/
theorem posterior_gammaMeasure (hα : 0 < α) (hβ : 0 < β) {c : ℝ} (hc : 0 < c) (a : ℕ) {b : ℝ}
    (hb : -b < β) : posterior (gammaMeasure α β) (kernel c a b) = gammaMeasure (α + a) (β + b) := by
  have hb' : 0 < β + b := by linarith
  have hN : ∫ θ, kernel c a b θ ∂gammaMeasure α β
      = c * (Gamma (α + a) / Gamma α * (β ^ α / (β + b) ^ (α + a))) := by
    obtain ⟨t₀, h, h₀⟩ := exists_between hb
    rw [integral_kernel gammaMeasure_pos (integrable_exp_gammaMeasure hα hβ h₀) c a h,
      iteratedDeriv_gammaMeasure hα hβ hb, sub_neg_eq_add]
  rw [posterior, hN, gammaMeasure, gammaMeasure,
    ← withDensity_mul _ (measurable_gammaPDF α β) (by unfold kernel; fun_prop)]
  refine withDensity_congr_ae ?_
  filter_upwards [Measure.ae_ne volume 0] with θ hθ
  obtain hθ | hθ := lt_or_gt_of_ne hθ
  · simp [gammaPDF_of_neg hθ]
  · rw [Pi.mul_apply, gammaPDF, gammaPDF, ← ENNReal.ofReal_mul (gammaPDFReal_nonneg hα hβ θ)]
    congr 1
    have := (Gamma_pos_of_pos hα).ne'
    have := (Gamma_pos_of_pos (show 0 < α + a by positivity)).ne'
    have := (rpow_pos_of_pos hβ α).ne'
    have := (rpow_pos_of_pos hb' (α + a)).ne'
    simp only [gammaPDFReal, ite_eq_left hθ.le, kernel, show α + a - 1 = α - 1 + a by ring,
      rpow_add_natCast hθ.ne', show -((β + b) * θ) = -(β * θ) + -b * θ by ring, exp_add]
    field_simp

/-- Under the gamma prior with shape $\alpha > 0$ and rate $\beta > 0$, the posterior given
independent Poisson counts $y_i$ with means $E_i\theta$ is the gamma distribution with shape
$\alpha + \sum_i y_i$ and rate $\beta + \sum_i E_i$. Each observation with a
positive count has a positive exposure. Otherwise the counts have probability 0 and there is no
posterior. -/
theorem posterior_prod_poisson_gammaMeasure (hα : 0 < α) (hβ : 0 < β) (s : Finset ι) (E : ι → ℝ≥0)
    (y : ι → ℕ) (hE : ∀ i ∈ s, y i ≠ 0 → E i ≠ 0) :
    posterior (gammaMeasure α β)
        (fun θ => ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i})
      = gammaMeasure (α + ∑ i ∈ s, y i) (β + ∑ i ∈ s, (E i : ℝ)) := by
  have hB : 0 ≤ ∑ i ∈ s, (E i : ℝ) := Finset.sum_nonneg fun _ _ => NNReal.coe_nonneg _
  have hc : 0 < ∏ i ∈ s, (E i : ℝ) ^ y i / (y i) ! := by
    refine Finset.prod_pos fun i hi => div_pos ?_ (by positivity)
    obtain h | h := eq_or_ne (y i) 0
    · simp [h]
    · exact pow_pos (NNReal.coe_pos.2 (pos_iff_ne_zero.2 (hE i hi h))) _
  rw [posterior_prod_poisson gammaMeasure_pos, posterior_gammaMeasure hα hβ hc _ (by linarith),
    Nat.cast_sum]

end Jumufraktiv
