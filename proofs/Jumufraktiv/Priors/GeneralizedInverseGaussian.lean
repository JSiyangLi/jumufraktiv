import Jumufraktiv.Posterior
import Jumufraktiv.Priors.PowerLaw
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

/-!
# The generalized inverse Gaussian and inverse Gaussian priors

The derivatives of the moment-generating function of the generalized inverse Gaussian prior are
ratios of modified Bessel functions of the second kind. Mathlib does not have this function, so it
is defined here by its integral. The proofs do not show that a program which names a function `K`
or `kv` computes the same integral.
-/

namespace Jumufraktiv

open MeasureTheory Set Real

variable {ν z χ ψ s p t a : ℝ}

/-- The modified Bessel function of the second kind for $z > 0$ and every real order $\nu$, defined
by the integral $K_\nu(z) = \frac{1}{2} \int_0^\infty x^{\nu-1}\,
\exp\!\big(-\frac{z}{2}\, (x + \frac{1}{x})\big)\, dx$. With $x = e^y$ this is the integral
$\int_0^\infty e^{-z\cosh y} \cosh(\nu y)\, dy$ in the Digital Library of Mathematical Functions
(DLMF, section 10.32). The proofs do not cover this step or the link to other definitions of $K$,
such as the function `kv` of SciPy. -/
noncomputable def besselK (ν z : ℝ) : ℝ :=
  1 / 2 * ∫ x in Ioi 0, x ^ (ν - 1) * exp (-(z / 2 * (x + 1 / x)))

theorem exp_neg_div_le (hχ : 0 < χ) (m : ℕ) {θ : ℝ} (hθ : 0 < θ) :
    exp (-(χ / θ / 2)) ≤ m.factorial * (2 / χ) ^ m * θ ^ m := by
  have h := pow_div_factorial_le_exp (χ / θ / 2) (by positivity) m
  rw [exp_neg, inv_le_comm₀ (exp_pos _) (by positivity)]
  refine le_of_eq_of_le ?_ h
  rw [show χ / θ / 2 = (2 / χ * θ)⁻¹ by field_simp, inv_pow, mul_pow]
  field_simp

/-- The integral of the generalized inverse Gaussian density without its constant,
$\int_0^\infty \theta^{\nu-1} e^{-(\chi/\theta + s\theta)/2}\, d\theta$, is finite for
$\chi, s > 0$ and every real $\nu$. -/
theorem integrableOn_gig (hχ : 0 < χ) (hs : 0 < s) (ν : ℝ) :
    IntegrableOn (fun θ => θ ^ (ν - 1) * exp (-((χ / θ + s * θ) / 2))) (Ioi 0) := by
  obtain ⟨m, hm⟩ := exists_nat_gt (-ν)
  refine ((integrableOn_Ioi_rpow_mul_exp (p := ν + m) (half_pos hs) le_rfl
    (.inr (by linarith))).const_mul (m.factorial * (2 / χ) ^ m)).mono'
    (Measurable.aestronglyMeasurable (by fun_prop)) ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with θ (hθ : 0 < θ)
  rw [norm_of_nonneg (by positivity), show ν + m - 1 = ν - 1 + m by ring,
    rpow_add_natCast hθ.ne', show -((χ / θ + s * θ) / 2) = -(χ / θ / 2) + -(s / 2 * θ) by ring,
    exp_add]
  have h := exp_neg_div_le hχ m hθ
  calc θ ^ (ν - 1) * (exp (-(χ / θ / 2)) * exp (-(s / 2 * θ)))
      ≤ θ ^ (ν - 1) * (m.factorial * (2 / χ) ^ m * θ ^ m * exp (-(s / 2 * θ))) := by gcongr
    _ = _ := by ring

/-- The integral that defines $K_\nu(z)$ is finite for $z > 0$ and every real $\nu$. -/
theorem integrableOn_besselK (hz : 0 < z) (ν : ℝ) :
    IntegrableOn (fun x => x ^ (ν - 1) * exp (-(z / 2 * (x + 1 / x)))) (Ioi 0) := by
  refine (integrableOn_gig hz hz ν).congr (.of_forall fun x => ?_)
  ring_nf

/-- $K_\nu(z) > 0$ for $z > 0$ and every real $\nu$. -/
theorem besselK_pos (hz : 0 < z) (ν : ℝ) : 0 < besselK ν z := by
  refine mul_pos one_half_pos ((setIntegral_pos_iff_support_of_nonneg_ae
    ((ae_restrict_mem measurableSet_Ioi).mono fun x (hx : 0 < x) => ?_)
    (integrableOn_besselK hz ν)).2 ?_)
  · simp only [Pi.zero_apply]; positivity
  · have h : Ioi 0 ⊆ Function.support fun x => x ^ (ν - 1) * exp (-(z / 2 * (x + 1 / x))) :=
      fun x (hx : 0 < x) =>
        (by positivity : 0 < x ^ (ν - 1) * exp (-(z / 2 * (x + 1 / x)))).ne'
    rw [inter_eq_self_of_subset_right h]
    simp

/-- $K_{-\nu}(z) = K_\nu(z)$. The substitution is $x \to 1/x$. -/
theorem besselK_neg (ν z : ℝ) : besselK (-ν) z = besselK ν z := by
  rw [besselK, besselK, ← integral_comp_rpow_Ioi
    (fun x => x ^ (-ν - 1) * exp (-(z / 2 * (x + 1 / x)))) (neg_ne_zero.2 one_ne_zero)]
  congr 1
  refine setIntegral_congr_fun measurableSet_Ioi fun x (hx : 0 < x) => ?_
  simp only [abs_neg, abs_one, one_mul, smul_eq_mul, rpow_neg_one, one_div, inv_inv]
  rw [← mul_assoc, inv_rpow hx.le, ← rpow_neg hx.le, ← rpow_add hx, add_comm x⁻¹ x]
  ring_nf

theorem image_rpow_sub_rpow :
    (fun x : ℝ => x ^ (1 / 2 : ℝ) - x ^ (-(1 / 2) : ℝ)) '' Ioi 0 = univ := by
  refine eq_univ_of_forall fun u => ?_
  have hr := sq_sqrt (show 0 ≤ u ^ 2 + 4 by positivity)
  have hw : 0 < (u + √(u ^ 2 + 4)) / 2 := by
    have : |u| < √(u ^ 2 + 4) := by rw [← sqrt_sq_eq_abs]; gcongr; linarith
    linarith [neg_abs_le u]
  obtain ⟨w, hwd⟩ : ∃ w, w = (u + √(u ^ 2 + 4)) / 2 := ⟨_, rfl⟩
  rw [← hwd] at hw
  refine ⟨w ^ (2 : ℝ), rpow_pos_of_pos hw _, ?_⟩
  simp only [← rpow_mul hw.le]
  norm_num [rpow_neg_one]
  field_simp
  rw [hwd]
  linarith

/-- $K_{1/2}(z) = \sqrt{\pi / (2z)}\, e^{-z}$ for $z > 0$. The mean of the integrals for the orders
$1/2$ and $-1/2$ becomes a Gaussian integral in $u = \sqrt{x} - 1/\sqrt{x}$. -/
theorem besselK_one_half (hz : 0 < z) : besselK (1 / 2) z = √(π / (2 * z)) * exp (-z) := by
  have hd (x : ℝ) (hx : x ∈ Ioi 0) :
      HasDerivWithinAt (fun x : ℝ => x ^ (1 / 2 : ℝ) - x ^ (-(1 / 2) : ℝ))
        (1 / 2 * x ^ (1 / 2 - 1 : ℝ) - -(1 / 2) * x ^ (-(1 / 2) - 1 : ℝ)) (Ioi 0) x :=
    ((hasDerivAt_rpow_const (.inl (ne_of_gt hx))).sub
      (hasDerivAt_rpow_const (.inl (ne_of_gt hx)))).hasDerivWithinAt
  have hinj : InjOn (fun x : ℝ => x ^ (1 / 2 : ℝ) - x ^ (-(1 / 2) : ℝ)) (Ioi 0) := by
    refine StrictMonoOn.injOn fun x (hx : 0 < x) y _ hxy => sub_lt_sub ?_ ?_
    · exact rpow_lt_rpow hx.le hxy (by norm_num)
    · exact rpow_lt_rpow_of_neg hx hxy (by norm_num)
  have h := integral_image_eq_integral_abs_deriv_smul measurableSet_Ioi hd hinj
    fun u => exp (-(z / 2 * (u ^ 2 + 2)))
  have hl : ∫ u : ℝ, exp (-(z / 2 * (u ^ 2 + 2))) = 2 * √(π / (2 * z)) * exp (-z) := by
    simp only [show ∀ u : ℝ, -(z / 2 * (u ^ 2 + 2)) = -(z / 2) * u ^ 2 + -z by intro u; ring,
      exp_add, integral_mul_const, integral_gaussian]
    rw [show π / (z / 2) = 2 ^ 2 * (π / (2 * z)) by field_simp, sqrt_mul (by positivity),
      sqrt_sq zero_le_two]
  have hr : ∫ x in Ioi 0, |1 / 2 * x ^ (1 / 2 - 1 : ℝ) - -(1 / 2) * x ^ (-(1 / 2) - 1 : ℝ)|
      • exp (-(z / 2 * ((x ^ (1 / 2 : ℝ) - x ^ (-(1 / 2) : ℝ)) ^ 2 + 2)))
      = besselK (1 / 2) z + besselK (-(1 / 2)) z := by
    rw [besselK, besselK, ← mul_add, ← integral_add (integrableOn_besselK hz _)
      (integrableOn_besselK hz _), ← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ioi fun x (hx : 0 < x) => ?_
    have h1 : x ^ (1 / 2 : ℝ) * x ^ (1 / 2 : ℝ) = x := by rw [← rpow_add hx]; norm_num
    have h2 : x ^ (-(1 / 2) : ℝ) * x ^ (-(1 / 2) : ℝ) = 1 / x := by
      rw [← rpow_add hx]; norm_num [rpow_neg_one]
    have h3 : x ^ (1 / 2 : ℝ) * x ^ (-(1 / 2) : ℝ) = 1 := by rw [← rpow_add hx]; norm_num
    have h4 : (x ^ (1 / 2 : ℝ) - x ^ (-(1 / 2) : ℝ)) ^ 2 + 2 = x + 1 / x := by
      linear_combination h1 + h2 - 2 * h3
    have h5 : 0 < 1 / 2 * x ^ (1 / 2 - 1 : ℝ) - -(1 / 2) * x ^ (-(1 / 2) - 1 : ℝ) := by
      rw [neg_mul, sub_neg_eq_add]; positivity
    simp only [h4, abs_of_pos h5, smul_eq_mul]
    ring
  rw [image_rpow_sub_rpow, setIntegral_univ, hl, hr, besselK_neg] at h
  linarith

/-- The integral of the generalized inverse Gaussian density without its constant is
$\int_0^\infty \theta^{\nu-1} e^{-(\chi/\theta + s\theta)/2}\, d\theta
= 2\, (\chi/s)^{\nu/2}\, K_\nu(\sqrt{\chi s})$ for $\chi, s > 0$ and every real $\nu$. -/
theorem integral_gig (hχ : 0 < χ) (hs : 0 < s) (ν : ℝ) :
    ∫ θ in Ioi 0, θ ^ (ν - 1) * exp (-((χ / θ + s * θ) / 2))
      = 2 * (χ / s) ^ (ν / 2) * besselK ν (√(χ * s)) := by
  obtain ⟨c, hc, rfl⟩ : ∃ c, 0 < c ∧ χ = c ^ 2 := ⟨√χ, sqrt_pos.2 hχ, (sq_sqrt hχ.le).symm⟩
  obtain ⟨d, hd, rfl⟩ : ∃ d, 0 < d ∧ s = d ^ 2 := ⟨√s, sqrt_pos.2 hs, (sq_sqrt hs.le).symm⟩
  have hr : 0 < c / d := by positivity
  have h := integral_comp_mul_left_Ioi
    (fun θ => θ ^ (ν - 1) * exp (-((c ^ 2 / θ + d ^ 2 * θ) / 2))) 0 hr
  have e : ∫ x in Ioi 0, (c / d * x) ^ (ν - 1)
        * exp (-((c ^ 2 / (c / d * x) + d ^ 2 * (c / d * x)) / 2))
      = (c / d) ^ (ν - 1) * (2 * besselK ν (c * d)) := by
    rw [besselK, ← mul_assoc 2, mul_one_div_cancel two_ne_zero, one_mul, ← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ioi fun x (hx : 0 < x) => ?_
    rw [mul_rpow hr.le hx.le, mul_assoc]
    congr 3
    field_simp
    ring
  have e' : ((c / d) ^ 2) ^ (ν / 2) = (c / d) ^ ν := by
    rw [← rpow_natCast, ← rpow_mul hr.le]
    ring_nf
  rw [e, mul_zero, smul_eq_mul, rpow_sub_one hr.ne'] at h
  rw [← mul_pow, sqrt_sq (by positivity), ← div_pow, e']
  rw [div_eq_inv_mul, mul_assoc] at h
  rw [← mul_left_cancel₀ (inv_ne_zero hr.ne') h]
  ring

theorem gig_zero_eq (χ ν : ℝ) {θ : ℝ} (hθ : 0 < θ) :
    θ ^ (-1 - 1 : ℝ) * ((θ ^ (-1 : ℝ)) ^ (-ν - 1) * exp (-(χ / 2 * θ ^ (-1 : ℝ))))
      = θ ^ (ν - 1) * exp (-(χ / θ / 2)) := by
  rw [← rpow_mul hθ.le, ← mul_assoc, ← rpow_add hθ, rpow_neg_one]
  ring_nf

/-- The same integral at $s = 0$, $\int_0^\infty \theta^{\nu-1} e^{-\chi/(2\theta)}\, d\theta$ with
$\chi > 0$, is finite exactly when $\nu < 0$. -/
theorem integrableOn_gig_zero_iff (hχ : 0 < χ) :
    IntegrableOn (fun θ => θ ^ (ν - 1) * exp (-(χ / θ / 2))) (Ioi 0) ↔ ν < 0 := by
  have h := integrableOn_Ioi_comp_rpow_iff' (fun y => y ^ (-ν - 1) * exp (-(χ / 2 * y)))
    (p := -1) (by norm_num)
  simp only [smul_eq_mul] at h
  rw [integrableOn_congr_fun (fun θ hθ => gig_zero_eq χ ν hθ) measurableSet_Ioi] at h
  rw [h]
  refine ⟨fun h => ?_, fun h => integrableOn_Ioi_rpow_mul_exp (half_pos hχ) le_rfl
    (.inr (by linarith))⟩
  have h1 : IntegrableOn (fun y : ℝ => y ^ (-ν - 1)) (Ioo 0 1) := by
    refine ((h.mono_set Ioo_subset_Ioi_self).const_mul (exp (χ / 2))).mono'
      (Measurable.aestronglyMeasurable (by fun_prop)) ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioo] with y hy
    have hy0 := hy.1
    rw [norm_of_nonneg (by positivity), mul_left_comm, ← exp_add]
    refine le_mul_of_one_le_right (by positivity) (one_le_exp ?_)
    nlinarith [hy.2]
  linarith [(intervalIntegral.integrableOn_Ioo_rpow_iff one_pos).1 h1]

theorem integral_gig_zero (hχ : 0 < χ) (hν : ν < 0) :
    ∫ θ in Ioi 0, θ ^ (ν - 1) * exp (-(χ / θ / 2)) = (χ / 2) ^ ν * Gamma (-ν) := by
  have h := integral_comp_rpow_Ioi (fun y => y ^ (-ν - 1) * exp (-(χ / 2 * y)))
    (p := -1) (by norm_num)
  simp only [smul_eq_mul, abs_neg, abs_one, one_mul] at h
  rw [setIntegral_congr_fun measurableSet_Ioi (fun θ hθ => gig_zero_eq χ ν hθ),
    integral_rpow_mul_exp_neg_mul_Ioi (neg_pos.2 hν) (half_pos hχ)] at h
  rw [h, one_div, inv_rpow (half_pos hχ).le, rpow_neg (half_pos hχ).le, inv_inv]

/-! ### The generalized inverse Gaussian prior -/

/-- The density of the generalized inverse Gaussian prior at $\theta > 0$ for a real $p$ and
$\chi, \psi > 0$, $\frac{(\psi/\chi)^{p/2}}{2 K_p(\sqrt{\chi\psi})}\, \theta^{p-1}\,
\exp\!\big(-\frac{1}{2} (\chi/\theta + \psi\theta)\big)$. -/
noncomputable def gigPDF (p χ ψ θ : ℝ) : ℝ :=
  (ψ / χ) ^ (p / 2) / (2 * besselK p (√(χ * ψ))) * (θ ^ (p - 1) * exp (-((χ / θ + ψ * θ) / 2)))

/-- The generalized inverse Gaussian prior, the distribution on the positive numbers with the
density above. -/
noncomputable def gigPrior (p χ ψ : ℝ) : Measure ℝ := densityMeasure (Ioi 0) (gigPDF p χ ψ)

theorem gigPrior_pos : ∀ᵐ θ ∂gigPrior p χ ψ, 0 < θ :=
  densityMeasure_pos measurableSet_Ioi Subset.rfl

theorem gigPDF_nonneg (hχ : 0 < χ) (hψ : 0 < ψ) : ∀ θ ∈ Ioi 0, 0 ≤ gigPDF p χ ψ θ := by
  intro θ (hθ : 0 < θ)
  have := besselK_pos (sqrt_pos.2 (mul_pos hχ hψ)) p
  unfold gigPDF
  positivity

theorem gigPDF_mul (p χ ψ a t : ℝ) {θ : ℝ} (hθ : 0 < θ) :
    gigPDF p χ ψ θ * (θ ^ a * exp (t * θ))
      = (ψ / χ) ^ (p / 2) / (2 * besselK p (√(χ * ψ)))
        * (θ ^ (p + a - 1) * exp (-((χ / θ + (ψ - 2 * t) * θ) / 2))) := by
  rw [gigPDF, show p + a - 1 = p - 1 + a by ring, rpow_add hθ,
    show -((χ / θ + (ψ - 2 * t) * θ) / 2) = -((χ / θ + ψ * θ) / 2) + t * θ by ring, exp_add]
  ring

theorem integral_gigPDF (hχ : 0 < χ) (hψ : 0 < ψ) (p : ℝ) :
    ∫ θ in Ioi 0, gigPDF p χ ψ θ = 1 := by
  have hK := (besselK_pos (sqrt_pos.2 (mul_pos hχ hψ)) p).ne'
  have hr := (rpow_pos_of_pos (div_pos hχ hψ) (p / 2)).ne'
  simp only [gigPDF, integral_const_mul, integral_gig hχ hψ]
  rw [← inv_div χ ψ, inv_rpow (by positivity)]
  field_simp

/-- The generalized inverse Gaussian prior is a probability distribution for every real $p$ and
$\chi, \psi > 0$. -/
theorem isProbabilityMeasure_gigPrior (hχ : 0 < χ) (hψ : 0 < ψ) (p : ℝ) :
    IsProbabilityMeasure (gigPrior p χ ψ) :=
  isProbabilityMeasure_densityMeasure measurableSet_Ioi (gigPDF_nonneg hχ hψ)
    (integral_gigPDF hχ hψ p)

theorem integrable_gigPrior_iff (hχ : 0 < χ) (hψ : 0 < ψ) (p a t : ℝ) :
    Integrable (fun θ => θ ^ a * exp (t * θ)) (gigPrior p χ ψ) ↔
      IntegrableOn (fun θ => θ ^ (p + a - 1) * exp (-((χ / θ + (ψ - 2 * t) * θ) / 2)))
        (Ioi 0) := by
  have hK := besselK_pos (sqrt_pos.2 (mul_pos hχ hψ)) p
  rw [gigPrior, integrable_densityMeasure_iff measurableSet_Ioi (by unfold gigPDF; fun_prop)
    (gigPDF_nonneg hχ hψ)]
  exact (integrableOn_congr_fun (fun θ hθ => gigPDF_mul p χ ψ a t hθ) measurableSet_Ioi).trans
    (integrable_const_mul_iff (by positivity :
      0 < (ψ / χ) ^ (p / 2) / (2 * besselK p (√(χ * ψ)))).ne'.isUnit _)

theorem caputoDeriv_gigPrior_eq (hχ : 0 < χ) (hψ : 0 < ψ)
    (hint : Integrable (fun θ => exp (t * θ)) (gigPrior p χ ψ)) (ha : 0 ≤ a) :
    caputoDeriv a (priorMgf (gigPrior p χ ψ)) t
      = (ψ / χ) ^ (p / 2) / (2 * besselK p (√(χ * ψ)))
        * ∫ θ in Ioi 0, θ ^ (p + a - 1) * exp (-((χ / θ + (ψ - 2 * t) * θ) / 2)) := by
  rw [caputoDeriv_priorMgf gigPrior_pos hint ha, gigPrior, integral_densityMeasure measurableSet_Ioi
    (by unfold gigPDF; fun_prop) (gigPDF_nonneg hχ hψ), ← integral_const_mul]
  exact setIntegral_congr_fun measurableSet_Ioi fun θ hθ => gigPDF_mul p χ ψ a t hθ

theorem integrable_exp_gigPrior (hχ : 0 < χ) (hψ : 0 < ψ) (p : ℝ) (ht : t < ψ / 2) :
    Integrable (fun θ => exp (t * θ)) (gigPrior p χ ψ) := by
  simpa using (integrable_gigPrior_iff hχ hψ p 0 t).2 (integrableOn_gig hχ (by linarith) _)

/-- The derivative of real order $a \ge 0$ of the moment-generating function of the generalized
inverse Gaussian prior with a real $p$ and $\chi, \psi > 0$ is, at every $t < \psi/2$,
$D^a M(t) = \Big(\frac{\psi}{\psi - 2t}\Big)^{(p+a)/2} \Big(\frac{\chi}{\psi}\Big)^{a/2}\,
\frac{K_{p+a}\big(\sqrt{\chi(\psi - 2t)}\big)}{K_p(\sqrt{\chi\psi})}$. -/
theorem caputoDeriv_gigPrior (hχ : 0 < χ) (hψ : 0 < ψ) (ht : t < ψ / 2) (ha : 0 ≤ a) :
    caputoDeriv a (priorMgf (gigPrior p χ ψ)) t
      = (ψ / (ψ - 2 * t)) ^ ((p + a) / 2) * (χ / ψ) ^ (a / 2)
        * (besselK (p + a) (√(χ * (ψ - 2 * t))) / besselK p (√(χ * ψ))) := by
  have hs : 0 < ψ - 2 * t := by linarith
  rw [caputoDeriv_gigPrior_eq hχ hψ (integrable_exp_gigPrior hχ hψ p ht) ha, integral_gig hχ hs]
  have hpow : (ψ / χ) ^ (p / 2) * (χ / (ψ - 2 * t)) ^ ((p + a) / 2)
      = (ψ / (ψ - 2 * t)) ^ ((p + a) / 2) * (χ / ψ) ^ (a / 2) := by
    rw [show χ / (ψ - 2 * t) = ψ / (ψ - 2 * t) * (χ / ψ) by field_simp,
      mul_rpow (by positivity) (by positivity), mul_left_comm, ← inv_div χ ψ,
      inv_rpow (by positivity), ← rpow_neg (by positivity), ← rpow_add (by positivity)]
    ring_nf
  have hK := (besselK_pos (sqrt_pos.2 (mul_pos hχ hψ)) p).ne'
  rw [← hpow]
  field_simp

/-- The integral of $\theta^a e^{t\theta}$ over the generalized inverse Gaussian prior at the last
point $t = \psi/2$ is finite exactly when $p + a < 0$. -/
theorem integrable_gigPrior_edge_iff (hχ : 0 < χ) (hψ : 0 < ψ) (p a : ℝ) :
    Integrable (fun θ => θ ^ a * exp (ψ / 2 * θ)) (gigPrior p χ ψ) ↔ p + a < 0 := by
  rw [integrable_gigPrior_iff hχ hψ, ← integrableOn_gig_zero_iff hχ]
  simp [mul_div_cancel₀]

/-- The derivative of real order $a \ge 0$ of the moment-generating function of the generalized
inverse Gaussian prior at the last point $t = \psi/2$, for $p + a < 0$:
$D^a M(\psi/2) = \frac{(\psi/\chi)^{p/2}}{2 K_p(\sqrt{\chi\psi})}\,
\Big(\frac{\chi}{2}\Big)^{p+a}\, \Gamma(-p - a)$. -/
theorem caputoDeriv_gigPrior_edge (hχ : 0 < χ) (hψ : 0 < ψ) (ha : 0 ≤ a) (hpa : p + a < 0) :
    caputoDeriv a (priorMgf (gigPrior p χ ψ)) (ψ / 2)
      = (ψ / χ) ^ (p / 2) / (2 * besselK p (√(χ * ψ)))
        * ((χ / 2) ^ (p + a) * Gamma (-p - a)) := by
  have hint := (integrable_gigPrior_edge_iff hχ hψ p 0).2 (by linarith)
  simp only [rpow_zero, one_mul] at hint
  have h := integral_gig_zero hχ hpa
  rw [caputoDeriv_gigPrior_eq hχ hψ hint ha, ← neg_add', ← h]
  simp [mul_div_cancel₀]

/-- The moment-generating function of the generalized inverse Gaussian prior is finite exactly for
$t < \psi/2$, and also at $t = \psi/2$ when $p < 0$. -/
theorem integrable_exp_gigPrior_iff (hχ : 0 < χ) (hψ : 0 < ψ) :
    Integrable (fun θ => exp (t * θ)) (gigPrior p χ ψ) ↔ t < ψ / 2 ∨ t = ψ / 2 ∧ p < 0 := by
  obtain ht | rfl | ht := lt_trichotomy t (ψ / 2)
  · simp [ht, integrable_exp_gigPrior hχ hψ p ht]
  · simpa using integrable_gigPrior_edge_iff hχ hψ p 0
  · simp only [ht.not_gt, ht.ne', false_and, or_false, iff_false]
    intro h
    have h1 := (integrable_gigPrior_iff hχ hψ p 0 t).1 (by simpa using h)
    refine not_integrableOn_Ioi_rpow_mul_exp (sub_pos.2 ht) zero_le_one p
      (((h1.mono_set (Ioi_subset_Ioi zero_le_one)).const_mul (exp (χ / 2))).mono'
        (Measurable.aestronglyMeasurable (by fun_prop)) ?_)
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with θ (hθ : 1 < θ)
    have hθ0 := one_pos.trans hθ
    rw [norm_of_nonneg (by positivity), add_zero, mul_left_comm, ← exp_add]
    have h2 : χ / θ ≤ χ := div_le_self hχ.le hθ.le
    gcongr
    linarith

theorem posterior_densityMeasure_eq {S : Set ℝ} {f g L : ℝ → ℝ} {K : ℝ} (hS : MeasurableSet S)
    (hf : Measurable f) (hL : Measurable L) (hf0 : ∀ θ ∈ S, 0 ≤ f θ) (hK : K ≠ 0)
    (hfg : ∀ θ ∈ S, f θ * L θ = K * g θ) (hg : ∫ θ in S, g θ = 1) :
    posterior (densityMeasure S f) L = densityMeasure S g := by
  rw [posterior, integral_densityMeasure hS hf hf0, setIntegral_congr_fun hS hfg,
    integral_const_mul, hg, mul_one, densityMeasure,
    ← withDensity_mul _ hf.ennreal_ofReal (hL.div_const _).ennreal_ofReal]
  refine withDensity_congr_ae ((ae_restrict_mem hS).mono fun θ hθ => ?_)
  rw [Pi.mul_apply, ← ENNReal.ofReal_mul (hf0 θ hθ), ← mul_div_assoc, hfg θ hθ,
    mul_div_cancel_left₀ _ hK]

/-- The posterior of a generalized inverse Gaussian prior is a generalized inverse Gaussian
distribution. Under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$, a real $a$ and
$\psi + 2b > 0$, the parameters $(p, \chi, \psi)$ become $(p + a, \chi, \psi + 2b)$. -/
theorem posterior_gigPrior (hχ : 0 < χ) (hψ : 0 < ψ) {b c : ℝ} (hc : 0 < c) (a : ℝ)
    (hb : 0 < ψ + 2 * b) :
    posterior (gigPrior p χ ψ) (kernel c a b) = gigPrior (p + a) χ (ψ + 2 * b) := by
  have hK₁ := besselK_pos (sqrt_pos.2 (mul_pos hχ hψ)) p
  have hK₂ := besselK_pos (sqrt_pos.2 (mul_pos hχ hb)) (p + a)
  have hN₁ : 0 < (ψ / χ) ^ (p / 2) / (2 * besselK p (√(χ * ψ))) := by positivity
  have hN₂ : 0 < ((ψ + 2 * b) / χ) ^ ((p + a) / 2)
      / (2 * besselK (p + a) (√(χ * (ψ + 2 * b)))) := by positivity
  refine posterior_densityMeasure_eq measurableSet_Ioi (by unfold gigPDF; fun_prop)
    (by unfold kernel; fun_prop) (gigPDF_nonneg hχ hψ)
    (mul_ne_zero hc.ne' (div_pos hN₁ hN₂).ne') (fun θ hθ => ?_) (integral_gigPDF hχ hb _)
  rw [kernel, mul_assoc c, mul_left_comm, gigPDF_mul p χ ψ a (-b) hθ,
    show ψ - 2 * -b = ψ + 2 * b by ring, gigPDF]
  generalize (ψ / χ) ^ (p / 2) / (2 * besselK p (√(χ * ψ))) = A
  generalize ((ψ + 2 * b) / χ) ^ ((p + a) / 2)
    / (2 * besselK (p + a) (√(χ * (ψ + 2 * b)))) = B at hN₂ ⊢
  field_simp

/-! ### The inverse Gaussian prior -/

variable {μ lam : ℝ}

/-- The density of the inverse Gaussian prior with mean $\mu > 0$ and shape $\lambda > 0$ at
$\theta > 0$, $\sqrt{\frac{\lambda}{2\pi\theta^3}}\,
\exp\!\Big(-\frac{\lambda (\theta - \mu)^2}{2\mu^2\theta}\Big)$. -/
noncomputable def inverseGaussianPDF (μ lam θ : ℝ) : ℝ :=
  √(lam / (2 * π * θ ^ 3)) * exp (-(lam * (θ - μ) ^ 2 / (2 * μ ^ 2 * θ)))

/-- The inverse Gaussian prior, the distribution on the positive numbers with the density above. -/
noncomputable def inverseGaussianPrior (μ lam : ℝ) : Measure ℝ :=
  densityMeasure (Ioi 0) (inverseGaussianPDF μ lam)

theorem besselK_neg_one_half (hz : 0 < z) :
    besselK (-(1 / 2)) z = √(π / (2 * z)) * exp (-z) := by
  rw [besselK_neg, besselK_one_half hz]

theorem sqrt_mul_div_sq (hμ : 0 < μ) (hl : 0 < lam) : √(lam * (lam / μ ^ 2)) = lam / μ := by
  rw [show lam * (lam / μ ^ 2) = (lam / μ) ^ 2 by ring, sqrt_sq (by positivity)]

theorem gig_constant_neg_one_half (hμ : 0 < μ) (hl : 0 < lam) :
    (lam / μ ^ 2 / lam) ^ (-(1 / 2) / 2 : ℝ) / (2 * besselK (-(1 / 2)) (√(lam * (lam / μ ^ 2))))
      = √(lam / (2 * π)) * exp (lam / μ) := by
  have e : (lam / μ ^ 2 / lam) ^ (-(1 / 2) / 2 : ℝ) = √μ := by
    rw [show lam / μ ^ 2 / lam = (μ ^ 2)⁻¹ by field_simp, inv_rpow (by positivity),
      ← rpow_neg (by positivity), ← rpow_natCast, ← rpow_mul hμ.le, sqrt_eq_rpow]
    norm_num
  have e2 : √μ = √(lam / (2 * π)) * (2 * √(π / (2 * (lam / μ)))) := by
    rw [mul_left_comm, ← sqrt_mul (by positivity),
      show lam / (2 * π) * (π / (2 * (lam / μ))) = (1 / 2) ^ 2 * μ by field_simp,
      sqrt_mul (by positivity), sqrt_sq (by norm_num)]
    ring
  rw [sqrt_mul_div_sq hμ hl, besselK_neg_one_half (by positivity), e, exp_neg, e2]
  field_simp

/-- The inverse Gaussian prior with mean $\mu > 0$ and shape $\lambda > 0$ is the generalized
inverse Gaussian prior with $p = -1/2$, $\chi = \lambda$ and $\psi = \lambda / \mu^2$. -/
theorem inverseGaussianPrior_eq_gigPrior (hμ : 0 < μ) (hl : 0 < lam) :
    inverseGaussianPrior μ lam = gigPrior (-(1 / 2)) lam (lam / μ ^ 2) := by
  refine densityMeasure_congr measurableSet_Ioi fun θ (hθ : 0 < θ) => ?_
  have e : √(lam / (2 * π * θ ^ 3)) = √(lam / (2 * π)) * θ ^ (-(1 / 2) - 1 : ℝ) := by
    rw [← div_div, sqrt_div (by positivity), div_eq_mul_inv, sqrt_eq_rpow (θ ^ 3), ← rpow_natCast,
      ← rpow_mul hθ.le, ← rpow_neg hθ.le]
    norm_num
  rw [gigPDF, gig_constant_neg_one_half hμ hl, inverseGaussianPDF, e,
    show -(lam * (θ - μ) ^ 2 / (2 * μ ^ 2 * θ)) = lam / μ + -((lam / θ + lam / μ ^ 2 * θ) / 2) by
      field_simp; ring, exp_add]
  ring

theorem inverseGaussianPrior_pos : ∀ᵐ θ ∂inverseGaussianPrior μ lam, 0 < θ :=
  densityMeasure_pos measurableSet_Ioi Subset.rfl

/-- The inverse Gaussian prior is a probability distribution for $\mu, \lambda > 0$. -/
theorem isProbabilityMeasure_inverseGaussianPrior (hμ : 0 < μ) (hl : 0 < lam) :
    IsProbabilityMeasure (inverseGaussianPrior μ lam) := by
  rw [inverseGaussianPrior_eq_gigPrior hμ hl]
  exact isProbabilityMeasure_gigPrior hl (by positivity) _

theorem one_sub_eq_of_lt (hμ : 0 < μ) (hl : 0 < lam) (ht : t < lam / (2 * μ ^ 2)) :
    0 < √(1 - 2 * μ ^ 2 * t / lam)
      ∧ lam / μ ^ 2 - 2 * t = lam / μ ^ 2 * √(1 - 2 * μ ^ 2 * t / lam) ^ 2 := by
  have h : 0 < 1 - 2 * μ ^ 2 * t / lam := by
    rw [sub_pos, div_lt_one hl]
    rwa [lt_div_iff₀ (by positivity), mul_comm] at ht
  refine ⟨sqrt_pos.2 h, ?_⟩
  rw [sq_sqrt h.le]
  field_simp

theorem caputoDeriv_inverseGaussianPrior_aux (hμ : 0 < μ) (hl : 0 < lam)
    (ht : t < lam / (2 * μ ^ 2)) (ha : 0 ≤ a) {r : ℝ} (hr : r = √(1 - 2 * μ ^ 2 * t / lam)) :
    caputoDeriv a (priorMgf (inverseGaussianPrior μ lam)) t
      = exp (lam / μ * (1 - r)) * (μ / r) ^ a
        * (besselK (a - 1 / 2) (lam * r / μ) / besselK (1 / 2) (lam * r / μ)) := by
  obtain ⟨hr0, hs⟩ := one_sub_eq_of_lt hμ hl ht
  rw [← hr] at hr0 hs
  have hz : 0 < lam * r / μ := by positivity
  have hK := besselK_pos hz (1 / 2)
  have e1 : √(lam * (lam / μ ^ 2 * r ^ 2)) = lam * r / μ := by
    rw [show lam * (lam / μ ^ 2 * r ^ 2) = (lam * r / μ) ^ 2 by ring, sqrt_sq hz.le]
  have e2 : (lam / μ ^ 2 / (lam / μ ^ 2 * r ^ 2)) ^ ((-(1 / 2) + a) / 2) = √r / r ^ a := by
    rw [show lam / μ ^ 2 / (lam / μ ^ 2 * r ^ 2) = (r ^ 2)⁻¹ by field_simp,
      inv_rpow (by positivity), ← rpow_neg (by positivity), ← rpow_natCast, ← rpow_mul hr0.le, sqrt_eq_rpow,
      ← rpow_sub hr0]
    congr 1
    push_cast
    ring
  have e3 : (lam / (lam / μ ^ 2)) ^ (a / 2) = μ ^ a := by
    rw [show lam / (lam / μ ^ 2) = μ ^ 2 by field_simp, ← rpow_natCast, ← rpow_mul hμ.le]
    congr 1
    push_cast
    ring
  have e4 : √r * besselK (1 / 2) (lam * r / μ)
      = exp (lam / μ * (1 - r)) * besselK (1 / 2) (lam / μ) := by
    rw [besselK_one_half hz, besselK_one_half (by positivity), ← mul_assoc,
      ← sqrt_mul hr0.le, show r * (π / (2 * (lam * r / μ))) = π / (2 * (lam / μ)) by field_simp,
      mul_left_comm, ← exp_add]
    ring_nf
  have hK2 := besselK_pos (by positivity : 0 < lam / μ) (1 / 2)
  have ht' : t < lam / μ ^ 2 / 2 := by rwa [div_div, mul_comm (μ ^ 2)]
  rw [inverseGaussianPrior_eq_gigPrior hμ hl, caputoDeriv_gigPrior hl (by positivity) ht' ha, hs,
    e1, e2, e3, sqrt_mul_div_sq hμ hl, besselK_neg, div_rpow hμ.le hr0.le, neg_add_eq_sub]
  have := (rpow_pos_of_pos hr0 a).ne'
  generalize besselK (a - 1 / 2) (lam * r / μ) = A
  generalize besselK (1 / 2) (lam * r / μ) = B at hK e4 ⊢
  generalize besselK (1 / 2) (lam / μ) = D at hK2 e4 ⊢
  generalize exp (lam / μ * (1 - r)) = E at e4 ⊢
  field_simp
  linear_combination A * e4

/-- The moment-generating function of the inverse Gaussian prior with mean $\mu > 0$ and shape
$\lambda > 0$ is
$M(t) = \exp\!\Big(\frac{\lambda}{\mu} \big(1 - \sqrt{1 - 2\mu^2 t/\lambda}\big)\Big)$ at every
$t \le \lambda / (2\mu^2)$. This includes the last point where $M$ is finite. -/
theorem priorMgf_inverseGaussianPrior (hμ : 0 < μ) (hl : 0 < lam) (ht : t ≤ lam / (2 * μ ^ 2)) :
    priorMgf (inverseGaussianPrior μ lam) t
      = exp (lam / μ * (1 - √(1 - 2 * μ ^ 2 * t / lam))) := by
  rw [← caputoDeriv_zero (priorMgf _)]
  obtain ht | rfl := ht.lt_or_eq
  · have hz : 0 < lam * √(1 - 2 * μ ^ 2 * t / lam) / μ := by
      have := (one_sub_eq_of_lt hμ hl ht).1
      positivity
    rw [caputoDeriv_inverseGaussianPrior_aux hμ hl ht le_rfl rfl, rpow_zero, zero_sub, besselK_neg,
      div_self (besselK_pos hz _).ne', mul_one, mul_one]
  · rw [show lam / (2 * μ ^ 2) = lam / μ ^ 2 / 2 by rw [div_div, mul_comm (μ ^ 2)],
      inverseGaussianPrior_eq_gigPrior hμ hl, caputoDeriv_gigPrior_edge hl (by positivity) le_rfl
      (by norm_num), gig_constant_neg_one_half hμ hl,
      show 1 - 2 * μ ^ 2 * (lam / μ ^ 2 / 2) / lam = 0 by field_simp; ring, sqrt_zero, sub_zero,
      sub_zero, mul_one, add_zero, neg_neg, Gamma_one_half_eq, rpow_neg (by positivity),
      ← sqrt_eq_rpow, mul_right_comm]
    convert one_mul _
    rw [← sqrt_inv, ← sqrt_mul (by positivity), ← sqrt_mul (by positivity), sqrt_eq_one]
    field_simp

/-- The derivative of real order $a \ge 0$ of the moment-generating function of the inverse Gaussian
prior with mean $\mu > 0$ and shape $\lambda > 0$, at every $t < \lambda / (2\mu^2)$. With
$m = \mu / \sqrt{1 - 2\mu^2 t/\lambda}$ and $z = \lambda / m$ it is
$D^a M(t) = M(t)\, m^a\, K_{a-1/2}(z) / K_{1/2}(z)$. -/
theorem caputoDeriv_inverseGaussianPrior (hμ : 0 < μ) (hl : 0 < lam) (ht : t < lam / (2 * μ ^ 2))
    (ha : 0 ≤ a) {m : ℝ} (hm : m = μ / √(1 - 2 * μ ^ 2 * t / lam)) :
    caputoDeriv a (priorMgf (inverseGaussianPrior μ lam)) t
      = priorMgf (inverseGaussianPrior μ lam) t * m ^ a
        * (besselK (a - 1 / 2) (lam / m) / besselK (1 / 2) (lam / m)) := by
  rw [caputoDeriv_inverseGaussianPrior_aux hμ hl ht ha rfl,
    priorMgf_inverseGaussianPrior hμ hl ht.le, hm, div_div_eq_mul_div]

/-- The integral of $\theta^a e^{t\theta}$ over the inverse Gaussian prior at the last point
$t = \lambda / (2\mu^2)$ is finite exactly when $a < 1/2$. -/
theorem integrable_inverseGaussianPrior_edge_iff (hμ : 0 < μ) (hl : 0 < lam) (a : ℝ) :
    Integrable (fun θ => θ ^ a * exp (lam / (2 * μ ^ 2) * θ)) (inverseGaussianPrior μ lam)
      ↔ a < 1 / 2 := by
  rw [show lam / (2 * μ ^ 2) = lam / μ ^ 2 / 2 by rw [div_div, mul_comm (μ ^ 2)],
    inverseGaussianPrior_eq_gigPrior hμ hl, integrable_gigPrior_edge_iff hl (by positivity)]
  constructor <;> intro h <;> linarith

/-- The moment-generating function of the inverse Gaussian prior is finite exactly for
$t \le \lambda / (2\mu^2)$. -/
theorem integrable_exp_inverseGaussianPrior_iff (hμ : 0 < μ) (hl : 0 < lam) :
    Integrable (fun θ => exp (t * θ)) (inverseGaussianPrior μ lam) ↔ t ≤ lam / (2 * μ ^ 2) := by
  rw [inverseGaussianPrior_eq_gigPrior hμ hl, integrable_exp_gigPrior_iff hl (by positivity),
    and_iff_left (by norm_num), ← le_iff_lt_or_eq, div_div, mul_comm (μ ^ 2)]

end Jumufraktiv
