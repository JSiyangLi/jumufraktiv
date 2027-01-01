import Jumufraktiv.Priors.Density
import Mathlib.Probability.Distributions.Gaussian.Real

/-!
# The truncated normal prior

The normal distribution with location `m` and scale `σ`, conditioned on values above a lower limit
`ℓ ≥ 0`. Its moment-generating function is finite at every real `t`.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real

variable {m σ ℓ t : ℝ}

/-- The tail probability $S(x)$ of the standard normal distribution, which is the probability that a
standard normal variable exceeds $x$. -/
noncomputable def normalTail (x : ℝ) : ℝ := (gaussianReal 0 1).real (Ioi x)

theorem integrableOn_exp_neg_sq (hσ : 0 < σ) (m ℓ : ℝ) :
    IntegrableOn (fun θ => exp (-((θ - m) ^ 2 / (2 * σ ^ 2)))) (Ioi ℓ) := by
  have h := (integrable_exp_neg_mul_sq (b := 1 / (2 * σ ^ 2)) (by positivity)).comp_sub_right m
  refine (h.congr (.of_forall fun θ => ?_)).integrableOn
  ring_nf

/-- $S(x) = \frac{1}{\sqrt{2\pi}} \int_x^\infty e^{-y^2/2}\, dy$. -/
theorem normalTail_eq_integral (x : ℝ) :
    normalTail x = (√(2 * π))⁻¹ * ∫ y in Ioi x, exp (-(y ^ 2 / 2)) := by
  rw [normalTail, measureReal_def, gaussianReal_apply_eq_integral _ one_ne_zero,
    ENNReal.toReal_ofReal (integral_nonneg fun y => gaussianPDFReal_nonneg _ _ _),
    ← integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ioi fun y _ => ?_
  simp [gaussianPDFReal, neg_div]

/-- $S(0) = 1/2$. -/
theorem normalTail_zero : normalTail 0 = 1 / 2 := by
  have h := integral_gaussian_Ioi (1 / 2)
  simp only [show ∀ x : ℝ, -(1 / 2) * x ^ 2 = -(x ^ 2 / 2) by intro x; ring] at h
  rw [normalTail_eq_integral, h, show π / (1 / 2) = 2 * π by ring, ← mul_div_assoc,
    inv_mul_cancel₀ (by positivity)]

theorem normalTail_pos (x : ℝ) : 0 < normalTail x := by
  have h : IntegrableOn (fun y => exp (-(y ^ 2 / 2))) (Ioi x) := by
    simpa using integrableOn_exp_neg_sq one_pos 0 x
  rw [normalTail_eq_integral]
  refine mul_pos (by positivity) ((setIntegral_pos_iff_support_of_nonneg_ae
    (.of_forall fun y => (exp_pos _).le) h).2 ?_)
  rw [show Function.support (fun y : ℝ => exp (-(y ^ 2 / 2))) = univ from
    eq_univ_of_forall fun y => (exp_pos _).ne']
  simp

theorem integral_Ioi_exp_neg_sq (hσ : 0 < σ) (m ℓ : ℝ) :
    ∫ θ in Ioi ℓ, exp (-((θ - m) ^ 2 / (2 * σ ^ 2)))
      = σ * √(2 * π) * normalTail ((ℓ - m) / σ) := by
  have h1 := integral_comp_mul_left_Ioi (fun u => exp (-((u / σ) ^ 2 / 2))) ((ℓ - m) / σ) hσ
  have h2 := (measurePreserving_sub_right volume m).setIntegral_preimage_emb
    (MeasurableEquiv.subRight m).measurableEmbedding (fun u => exp (-((u / σ) ^ 2 / 2)))
    (Ioi (ℓ - m))
  rw [preimage_sub_const_Ioi, sub_add_cancel] at h2
  simp only [mul_div_cancel_left₀ _ hσ.ne', mul_div_cancel₀ _ hσ.ne', smul_eq_mul] at h1
  rw [normalTail_eq_integral, h1, ← h2]
  field_simp

/-- The density of the truncated normal prior with location $\mu$, scale $\sigma > 0$ and lower
limit $\ell \ge 0$ at $\theta > \ell$, $\frac{1}{\sigma \sqrt{2\pi}\, S(\alpha)}\,
\exp\!\Big(-\frac{(\theta - \mu)^2}{2\sigma^2}\Big)$ with $\alpha = (\ell - \mu) / \sigma$. -/
noncomputable def truncatedNormalPDF (m σ ℓ θ : ℝ) : ℝ :=
  1 / (σ * √(2 * π) * normalTail ((ℓ - m) / σ)) * exp (-((θ - m) ^ 2 / (2 * σ ^ 2)))

/-- The truncated normal prior, the distribution on $\theta > \ell$ with the density above. -/
noncomputable def truncatedNormalPrior (m σ ℓ : ℝ) : Measure ℝ :=
  densityMeasure (Ioi ℓ) (truncatedNormalPDF m σ ℓ)

theorem truncatedNormalPrior_pos (hℓ : 0 ≤ ℓ) : ∀ᵐ θ ∂truncatedNormalPrior m σ ℓ, 0 < θ :=
  densityMeasure_pos measurableSet_Ioi (Ioi_subset_Ioi hℓ)

theorem truncatedNormalPDF_nonneg (hσ : 0 < σ) (θ : ℝ) : 0 ≤ truncatedNormalPDF m σ ℓ θ := by
  have := normalTail_pos ((ℓ - m) / σ)
  unfold truncatedNormalPDF
  positivity

/-- The truncated normal prior is a probability distribution for every real $\mu$ and $\ell$ and
every $\sigma > 0$. -/
theorem isProbabilityMeasure_truncatedNormalPrior (hσ : 0 < σ) (m ℓ : ℝ) :
    IsProbabilityMeasure (truncatedNormalPrior m σ ℓ) := by
  refine isProbabilityMeasure_densityMeasure measurableSet_Ioi
    (fun θ _ => truncatedNormalPDF_nonneg hσ θ) ?_
  have := (normalTail_pos ((ℓ - m) / σ)).ne'
  simp only [truncatedNormalPDF, integral_const_mul, integral_Ioi_exp_neg_sq hσ]
  field_simp

theorem truncatedNormalPDF_mul_exp (hσ : 0 < σ) (m ℓ t θ : ℝ) :
    truncatedNormalPDF m σ ℓ θ * exp (t * θ)
      = 1 / (σ * √(2 * π) * normalTail ((ℓ - m) / σ)) * exp (m * t + σ ^ 2 * t ^ 2 / 2)
        * exp (-((θ - (m + σ ^ 2 * t)) ^ 2 / (2 * σ ^ 2))) := by
  rw [truncatedNormalPDF]
  generalize 1 / (σ * √(2 * π) * normalTail ((ℓ - m) / σ)) = C
  rw [mul_assoc, mul_assoc, ← exp_add, ← exp_add]
  congr 2
  field_simp
  ring

/-- The moment-generating function of the truncated normal prior is finite at every real $t$. -/
theorem integrable_exp_truncatedNormalPrior (hσ : 0 < σ) (m ℓ t : ℝ) :
    Integrable (fun θ => exp (t * θ)) (truncatedNormalPrior m σ ℓ) := by
  rw [truncatedNormalPrior, integrable_densityMeasure_iff measurableSet_Ioi
    (by unfold truncatedNormalPDF; fun_prop) fun θ _ => truncatedNormalPDF_nonneg hσ θ]
  simp only [truncatedNormalPDF_mul_exp hσ]
  exact (integrableOn_exp_neg_sq hσ _ ℓ).const_mul _

/-- The moment-generating function of the truncated normal prior with location $\mu$, scale
$\sigma > 0$ and lower limit $\ell$ is, at every real $t$ and with $\alpha = (\ell - \mu)/\sigma$,
$M(t) = \exp\!\big(\mu t + \frac{1}{2} \sigma^2 t^2\big)\,
\frac{S(\alpha - \sigma t)}{S(\alpha)}$. -/
theorem priorMgf_truncatedNormalPrior (hσ : 0 < σ) (m ℓ t : ℝ) :
    priorMgf (truncatedNormalPrior m σ ℓ) t
      = exp (m * t + σ ^ 2 * t ^ 2 / 2)
        * (normalTail ((ℓ - m) / σ - σ * t) / normalTail ((ℓ - m) / σ)) := by
  rw [priorMgf, truncatedNormalPrior, integral_densityMeasure measurableSet_Ioi
    (by unfold truncatedNormalPDF; fun_prop) fun θ _ => truncatedNormalPDF_nonneg hσ θ]
  simp only [truncatedNormalPDF_mul_exp hσ, integral_const_mul, integral_Ioi_exp_neg_sq hσ]
  rw [show (ℓ - (m + σ ^ 2 * t)) / σ = (ℓ - m) / σ - σ * t by field_simp; ring]
  have := (normalTail_pos ((ℓ - m) / σ)).ne'
  field_simp

end Jumufraktiv
