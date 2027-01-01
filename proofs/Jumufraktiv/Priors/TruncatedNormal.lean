import Jumufraktiv.Priors.Density
import Mathlib.Probability.Distributions.Gaussian.Real

/-!
# The truncated normal prior

The normal distribution with location `μ` and scale `σ`, conditioned on values above a lower limit
`ℓ`. Its moment-generating function is finite at every real `t`. The package needs `ℓ ≥ 0`, because
its latent parameter is positive.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real

variable {μ σ ℓ t : ℝ}

/-- The tail probability $S(x)$ of the standard normal distribution, which is the probability that a
standard normal variable exceeds $x$. -/
noncomputable def normalTail (x : ℝ) : ℝ := (gaussianReal 0 1).real (Ioi x)

theorem integrableOn_exp_neg_sq (hσ : 0 < σ) (μ ℓ : ℝ) :
    IntegrableOn (fun θ => exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))) (Ioi ℓ) := by
  have h := (integrable_exp_neg_mul_sq (b := 1 / (2 * σ ^ 2)) (by positivity)).comp_sub_right μ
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

theorem integral_Ioi_exp_neg_sq (hσ : 0 < σ) (μ ℓ : ℝ) :
    ∫ θ in Ioi ℓ, exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))
      = σ * √(2 * π) * normalTail ((ℓ - μ) / σ) := by
  have h1 := integral_comp_mul_left_Ioi (fun u => exp (-((u / σ) ^ 2 / 2))) ((ℓ - μ) / σ) hσ
  have h2 := (measurePreserving_sub_right volume μ).setIntegral_preimage_emb
    (MeasurableEquiv.subRight μ).measurableEmbedding (fun u => exp (-((u / σ) ^ 2 / 2)))
    (Ioi (ℓ - μ))
  rw [preimage_sub_const_Ioi, sub_add_cancel] at h2
  simp only [mul_div_cancel_left₀ _ hσ.ne', mul_div_cancel₀ _ hσ.ne', smul_eq_mul] at h1
  rw [normalTail_eq_integral, h1, ← h2]
  field_simp

/-- The density of the truncated normal prior with location $\mu$, scale $\sigma > 0$ and lower
limit $\ell$ at $\theta > \ell$, $\frac{1}{\sigma \sqrt{2\pi}\, S(\alpha)}\,
\exp\!\Big(-\frac{(\theta - \mu)^2}{2\sigma^2}\Big)$ with $\alpha = (\ell - \mu) / \sigma$. -/
noncomputable def truncatedNormalPDF (μ σ ℓ θ : ℝ) : ℝ :=
  1 / (σ * √(2 * π) * normalTail ((ℓ - μ) / σ)) * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))

/-- The truncated normal prior, the distribution on $\theta > \ell$ with the density above. -/
noncomputable def truncatedNormalPrior (μ σ ℓ : ℝ) : Measure ℝ :=
  densityMeasure (Ioi ℓ) (truncatedNormalPDF μ σ ℓ)

/-- The truncated normal prior with a lower limit $\ell \ge 0$ has only positive values, so the
general results for priors apply to it. -/
theorem truncatedNormalPrior_pos (hℓ : 0 ≤ ℓ) : ∀ᵐ θ ∂truncatedNormalPrior μ σ ℓ, 0 < θ :=
  densityMeasure_pos measurableSet_Ioi (Ioi_subset_Ioi hℓ)

theorem truncatedNormalPDF_nonneg (hσ : 0 < σ) (θ : ℝ) : 0 ≤ truncatedNormalPDF μ σ ℓ θ := by
  have := normalTail_pos ((ℓ - μ) / σ)
  unfold truncatedNormalPDF
  positivity

/-- The truncated normal prior is a probability distribution for every real $\mu$ and $\ell$ and
every $\sigma > 0$. -/
theorem isProbabilityMeasure_truncatedNormalPrior (hσ : 0 < σ) (μ ℓ : ℝ) :
    IsProbabilityMeasure (truncatedNormalPrior μ σ ℓ) := by
  refine isProbabilityMeasure_densityMeasure measurableSet_Ioi
    (fun θ _ => truncatedNormalPDF_nonneg hσ θ) ?_
  have := (normalTail_pos ((ℓ - μ) / σ)).ne'
  simp only [truncatedNormalPDF, integral_const_mul, integral_Ioi_exp_neg_sq hσ]
  field_simp

/-- The truncated normal prior with location $\mu$, scale $\sigma > 0$ and lower limit $\ell$ is the
normal distribution with mean $\mu$ and variance $\sigma^2$, conditioned on $\theta > \ell$. -/
theorem truncatedNormalPrior_eq_cond (hσ : 0 < σ) (μ ℓ : ℝ) :
    truncatedNormalPrior μ σ ℓ
      = ProbabilityTheory.cond (gaussianReal μ (σ ^ 2).toNNReal) (Ioi ℓ) := by
  have hv : (σ ^ 2).toNNReal ≠ 0 := by simpa using hσ.ne'
  have hpdf (θ : ℝ) : gaussianPDFReal μ (σ ^ 2).toNNReal θ
      = (σ * √(2 * π))⁻¹ * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2))) := by
    rw [gaussianPDFReal, coe_toNNReal _ (sq_nonneg σ), sqrt_mul (by positivity), sqrt_sq hσ.le,
      neg_div, mul_comm σ]
  have hS := normalTail_pos ((ℓ - μ) / σ)
  have hmass : gaussianReal μ (σ ^ 2).toNNReal (Ioi ℓ)
      = ENNReal.ofReal (normalTail ((ℓ - μ) / σ)) := by
    simp only [gaussianReal_apply_eq_integral _ hv, hpdf, integral_const_mul,
      integral_Ioi_exp_neg_sq hσ]
    field_simp
  rw [truncatedNormalPrior, densityMeasure, ProbabilityTheory.cond, hmass,
    gaussianReal_of_var_ne_zero _ hv, restrict_withDensity measurableSet_Ioi,
    ← ENNReal.ofReal_inv_of_pos hS, ← withDensity_smul _ (measurable_gaussianPDF _ _)]
  congr 1 with θ
  rw [Pi.smul_apply, smul_eq_mul, gaussianPDF, ← ENNReal.ofReal_mul (by positivity), hpdf,
    truncatedNormalPDF]
  congr 1
  field_simp

theorem truncatedNormalPDF_mul_exp (hσ : 0 < σ) (μ ℓ t θ : ℝ) :
    truncatedNormalPDF μ σ ℓ θ * exp (t * θ)
      = 1 / (σ * √(2 * π) * normalTail ((ℓ - μ) / σ)) * exp (μ * t + σ ^ 2 * t ^ 2 / 2)
        * exp (-((θ - (μ + σ ^ 2 * t)) ^ 2 / (2 * σ ^ 2))) := by
  rw [truncatedNormalPDF]
  generalize 1 / (σ * √(2 * π) * normalTail ((ℓ - μ) / σ)) = C
  rw [mul_assoc, mul_assoc, ← exp_add, ← exp_add]
  congr 2
  field_simp
  ring

/-- The moment-generating function of the truncated normal prior is finite at every real $t$. -/
theorem integrable_exp_truncatedNormalPrior (hσ : 0 < σ) (μ ℓ t : ℝ) :
    Integrable (fun θ => exp (t * θ)) (truncatedNormalPrior μ σ ℓ) := by
  rw [truncatedNormalPrior, integrable_densityMeasure_iff measurableSet_Ioi
    (by unfold truncatedNormalPDF; fun_prop) fun θ _ => truncatedNormalPDF_nonneg hσ θ]
  simp only [truncatedNormalPDF_mul_exp hσ]
  exact (integrableOn_exp_neg_sq hσ _ ℓ).const_mul _

/-- The moment-generating function of the truncated normal prior with location $\mu$, scale
$\sigma > 0$ and lower limit $\ell$ is, at every real $t$ and with $\alpha = (\ell - \mu)/\sigma$,
$M(t) = \exp\!\big(\mu t + \frac{1}{2} \sigma^2 t^2\big)\,
\frac{S(\alpha - \sigma t)}{S(\alpha)}$. -/
theorem priorMgf_truncatedNormalPrior (hσ : 0 < σ) (μ ℓ t : ℝ) :
    priorMgf (truncatedNormalPrior μ σ ℓ) t
      = exp (μ * t + σ ^ 2 * t ^ 2 / 2)
        * (normalTail ((ℓ - μ) / σ - σ * t) / normalTail ((ℓ - μ) / σ)) := by
  rw [priorMgf, truncatedNormalPrior, integral_densityMeasure measurableSet_Ioi
    (by unfold truncatedNormalPDF; fun_prop) fun θ _ => truncatedNormalPDF_nonneg hσ θ]
  simp only [truncatedNormalPDF_mul_exp hσ, integral_const_mul, integral_Ioi_exp_neg_sq hσ]
  rw [show (ℓ - (μ + σ ^ 2 * t)) / σ = (ℓ - μ) / σ - σ * t by field_simp; ring]
  have := (normalTail_pos ((ℓ - μ) / σ)).ne'
  field_simp

theorem integrableOn_sub_mul_exp_neg_sq (hσ : 0 < σ) (μ ℓ : ℝ) :
    IntegrableOn (fun θ => (θ - μ) * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))) (Ioi ℓ) := by
  have h := (integrable_mul_exp_neg_mul_sq (b := 1 / (2 * σ ^ 2)) (by positivity)).comp_sub_right μ
  refine (h.congr (.of_forall fun θ => ?_)).integrableOn
  ring_nf

theorem integral_Ioi_sub_mul_exp_neg_sq (hσ : 0 < σ) (μ ℓ : ℝ) :
    ∫ θ in Ioi ℓ, (θ - μ) * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))
      = σ ^ 2 * exp (-(((ℓ - μ) / σ) ^ 2 / 2)) := by
  have hd (θ : ℝ) : HasDerivAt (fun θ => -σ ^ 2 * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2))))
      ((θ - μ) * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))) θ := by
    have h1 : HasDerivAt (fun θ => -((θ - μ) ^ 2 / (2 * σ ^ 2)))
        (-(2 * (θ - μ) / (2 * σ ^ 2))) θ := by
      simpa using ((((hasDerivAt_id' θ).sub_const μ).fun_pow 2).div_const (2 * σ ^ 2)).fun_neg
    convert! h1.exp.const_mul (-σ ^ 2) using 1
    field_simp
  have hl : Filter.Tendsto (fun θ => -σ ^ 2 * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))) Filter.atTop
      (nhds (-σ ^ 2 * 0)) := by
    refine (tendsto_exp_neg_atTop_nhds_zero.comp ?_).const_mul _
    refine Filter.Tendsto.atTop_div_const (by positivity) ?_
    exact (Filter.tendsto_pow_atTop two_ne_zero).comp (Filter.tendsto_atTop_add_const_right _ _
      Filter.tendsto_id)
  rw [integral_Ioi_of_hasDerivAt_of_tendsto' (fun θ _ => hd θ)
    (integrableOn_sub_mul_exp_neg_sq hσ μ ℓ) hl, div_pow, div_div, mul_comm (σ ^ 2) 2]
  ring

/-- The mean of the truncated normal prior with location $\mu$, scale $\sigma > 0$ and lower limit
$\ell$ is $\mu + \sigma\, \frac{e^{-\alpha^2/2}}{\sqrt{2\pi}\, S(\alpha)}$ with
$\alpha = (\ell - \mu)/\sigma$. -/
theorem integral_id_truncatedNormalPrior (hσ : 0 < σ) (μ ℓ : ℝ) :
    ∫ θ, θ ∂truncatedNormalPrior μ σ ℓ
      = μ + σ * (exp (-(((ℓ - μ) / σ) ^ 2 / 2)) / (√(2 * π) * normalTail ((ℓ - μ) / σ))) := by
  rw [truncatedNormalPrior, integral_densityMeasure measurableSet_Ioi
    (by unfold truncatedNormalPDF; fun_prop) fun θ _ => truncatedNormalPDF_nonneg hσ θ]
  have h (θ : ℝ) : truncatedNormalPDF μ σ ℓ θ * θ
      = 1 / (σ * √(2 * π) * normalTail ((ℓ - μ) / σ))
        * ((θ - μ) * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))
          + μ * exp (-((θ - μ) ^ 2 / (2 * σ ^ 2)))) := by
    rw [truncatedNormalPDF]
    ring
  simp only [h]
  rw [integral_const_mul, integral_add (integrableOn_sub_mul_exp_neg_sq hσ μ ℓ)
    ((integrableOn_exp_neg_sq hσ μ ℓ).const_mul μ), integral_const_mul,
    integral_Ioi_exp_neg_sq hσ, integral_Ioi_sub_mul_exp_neg_sq hσ]
  have := (normalTail_pos ((ℓ - μ) / σ)).ne'
  field_simp
  ring

end Jumufraktiv
