import Jumufraktiv.Likelihoods

/-!
# The likelihoods are probability densities

For every value of the unknown parameter, each continuous likelihood of the package has the integral
1 over the observation. The Poisson probabilities are those of Mathlib and sum to 1. Two general
results cover most of the families. The integral is the condition of
`Jumufraktiv.integral_predictive_kernel`, so the predictive densities have the total 1 too.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real Filter
open scoped NNReal Topology

variable {θ : ℝ}

/-! ## Two general forms -/

/-- Let $p \ne 0$, $k > 0$ and $\alpha > 0$. The function
$\frac{|p|\, k^\alpha}{\Gamma(\alpha)}\, y^{p\alpha-1}\, \theta^\alpha\, e^{-k y^p \theta}$ has
the integral 1 over $y > 0$, for every $\theta > 0$. The gamma, inverse-gamma, Weibull, Rayleigh,
half-normal, Maxwell-Boltzmann and Lévy densities have this form. -/
theorem integral_kernel_rpow {p k α : ℝ} (hp : p ≠ 0) (hk : 0 < k) (hα : 0 < α) (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel (|p| * k ^ α * y ^ (p * α - 1) / Gamma α) α (k * y ^ p) θ = 1 := by
  have hΓ := Gamma_pos_of_pos hα
  have h := integral_comp_rpow_Ioi (fun x => x ^ (α - 1) * exp (-(k * θ * x))) hp
  rw [integral_rpow_mul_exp_neg_mul_Ioi hα (by positivity), one_div, inv_rpow (by positivity),
    mul_rpow hk.le hθ.le] at h
  calc _ = ∫ y in Ioi 0, k ^ α * θ ^ α / Gamma α
        * ((|p| * y ^ (p - 1)) • ((y ^ p) ^ (α - 1) * exp (-(k * θ * y ^ p)))) :=
      setIntegral_congr_fun measurableSet_Ioi fun y (hy : 0 < y) => by
        rw [kernel, smul_eq_mul, ← rpow_mul hy.le,
          show p * α - 1 = (p - 1) + p * (α - 1) by ring, rpow_add hy]
        ring_nf
    _ = 1 := by
      rw [integral_const_mul, h]
      field_simp

/-- Let $b$ be continuous at $l$ with $b(l) = 0$, and let it increase to infinity on $y > l$, with
the derivative $b' \ge 0$. Then $b'(y)\, \theta\, e^{-b(y)\theta}$ has the integral 1 over
$y > l$, for every $\theta > 0$. The Pareto, Burr XII and Gompertz densities have this form. -/
theorem integral_kernel_deriv {b b' : ℝ → ℝ} {l : ℝ} (hcont : ContinuousWithinAt b (Ici l) l)
    (hderiv : ∀ y ∈ Ioi l, HasDerivAt b (b' y) y) (hnonneg : ∀ y ∈ Ioi l, 0 ≤ b' y)
    (h₀ : b l = 0) (htop : Tendsto b atTop atTop) (hθ : 0 < θ) :
    ∫ y in Ioi l, kernel (b' y) 1 (b y) θ = 1 := by
  have h := integral_Ioi_of_hasDerivAt_of_nonneg (a := l) (g := fun y => -exp (-b y * θ))
    (g' := fun y => kernel (b' y) 1 (b y) θ) (l := 0) (by fun_prop)
    (fun y hy => by
      convert! (((hderiv y hy).neg.mul_const θ).exp).neg using 1
      simp only [kernel, rpow_one, Pi.neg_apply]
      ring)
    (fun y hy => kernel_nonneg (hnonneg y hy) _ _ hθ.le) ?_
  · simpa [h₀] using h
  · rw [← neg_zero]
    refine (tendsto_exp_atBot.comp ?_).neg
    simpa only [neg_mul, Function.comp_def] using
      tendsto_neg_atTop_atBot.comp (htop.atTop_mul_const hθ)

/-! ## The families -/

/-- The gamma density with the shape $\alpha > 0$ and the rate $\theta > 0$ has the integral 1. -/
theorem integral_gamma_eq_one {α : ℝ} (hα : 0 < α) (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel (y ^ (α - 1) / Gamma α) α y θ = 1 := by
  simpa using integral_kernel_rpow one_ne_zero one_pos hα hθ

/-- The inverse-gamma density with the shape $\alpha > 0$ and the scale $\theta > 0$ has the
integral 1. -/
theorem integral_inverseGamma_eq_one {α : ℝ} (hα : 0 < α) (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel (y ^ (-α - 1) / Gamma α) α (1 / y) θ = 1 := by
  simpa [rpow_neg_one] using integral_kernel_rpow (p := -1) (by norm_num) one_pos hα hθ

/-- The Weibull density with the shape $\rho > 0$ and the rate $\theta > 0$ has the integral 1. -/
theorem integral_weibull_eq_one {ρ : ℝ} (hρ : 0 < ρ) (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel (ρ * y ^ (ρ - 1)) 1 (y ^ ρ) θ = 1 := by
  simpa [abs_of_pos hρ] using integral_kernel_rpow hρ.ne' one_pos one_pos hθ

/-- The Rayleigh density with the rate $\theta > 0$ has the integral 1. -/
theorem integral_rayleigh_eq_one (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel y 1 (y ^ 2 / 2) θ = 1 := by
  refine (integral_congr_ae (.of_forall fun y => ?_)).trans
    (integral_kernel_rpow two_ne_zero one_half_pos one_pos hθ)
  norm_num
  ring_nf

/-- The half-normal density with the precision $\theta > 0$ has the integral 1. -/
theorem integral_halfNormal_eq_one (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel √(2 / π) (1 / 2) (y ^ 2 / 2) θ = 1 := by
  refine (integral_congr_ae (.of_forall fun y => ?_)).trans
    (integral_kernel_rpow two_ne_zero one_half_pos one_half_pos hθ)
  have h : |(2 : ℝ)| * (1 / 2) ^ (1 / 2 : ℝ) * y ^ (2 * (1 / 2) - 1 : ℝ) / Gamma (1 / 2)
      = √(2 / π) := by
    rw [Gamma_one_half_eq, ← sqrt_eq_rpow, sqrt_div zero_le_two, sqrt_div zero_le_one]
    norm_num
    field_simp
    norm_num
  simp only [h, rpow_two]
  ring_nf

/-- The Maxwell-Boltzmann density with the rate $\theta > 0$ has the integral 1. -/
theorem integral_maxwellBoltzmann_eq_one (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel (4 / √π * y ^ 2) (3 / 2) (y ^ 2) θ = 1 := by
  refine (integral_congr_ae (.of_forall fun y => ?_)).trans
    (integral_kernel_rpow (α := 3 / 2) two_ne_zero one_pos (by norm_num) hθ)
  have h : Gamma (3 / 2) = √π / 2 := by
    rw [show (3 / 2 : ℝ) = 1 / 2 + 1 by norm_num, Gamma_add_one (by norm_num), Gamma_one_half_eq]
    ring
  simp only [h, rpow_two, one_rpow, show (2 * (3 / 2) - 1 : ℝ) = 2 by norm_num, abs_two, one_mul]
  congr 1
  field_simp
  ring

/-- The Lévy density with the location $m$ and the scale $\theta > 0$ has the integral 1 over
$y > m$. -/
theorem integral_levy_eq_one (m : ℝ) (hθ : 0 < θ) :
    ∫ y in Ioi m, kernel ((2 * π) ^ (-1 / 2 : ℝ) * (y - m) ^ (-3 / 2 : ℝ)) (1 / 2)
      (1 / (2 * (y - m))) θ = 1 := by
  have h := integral_sub_right_eq_self (fun y => (Ioi 0).indicator (fun y =>
    kernel ((2 * π) ^ (-1 / 2 : ℝ) * y ^ (-3 / 2 : ℝ)) (1 / 2) (1 / (2 * y)) θ) y) m (μ := volume)
  rw [integral_indicator measurableSet_Ioi] at h
  rw [← integral_indicator measurableSet_Ioi]
  refine (Eq.trans (integral_congr_ae (.of_forall fun y => ?_)) h).trans
    ((integral_congr_ae (.of_forall fun y => ?_)).trans
      (integral_kernel_rpow (p := -1) (by norm_num) one_half_pos one_half_pos hθ))
  · simp [indicator]
  · have h : |(-1 : ℝ)| * (1 / 2) ^ (1 / 2 : ℝ) * y ^ (-1 * (1 / 2) - 1 : ℝ) / Gamma (1 / 2)
        = (2 * π) ^ (-1 / 2 : ℝ) * y ^ (-3 / 2 : ℝ) := by
      rw [Gamma_one_half_eq, ← sqrt_eq_rpow, sqrt_div zero_le_one, neg_div 2 (1 : ℝ),
        rpow_neg (by positivity), ← sqrt_eq_rpow, sqrt_mul zero_le_two]
      norm_num
      field_simp
    simp only [h, rpow_neg_one]
    congr 1
    ring

/-- The normal density with the mean $m$ and the precision $\theta > 0$ has the integral 1. -/
theorem integral_normal_eq_one (m : ℝ) (hθ : 0 < θ) :
    ∫ y, kernel ((2 * π) ^ (-1 / 2 : ℝ)) (1 / 2) ((y - m) ^ 2 / 2) θ = 1 := by
  lift θ to ℝ≥0 using hθ.le
  simp only [← gaussianPDFReal_eq_kernel]
  exact integral_gaussianPDFReal_eq_one m (inv_ne_zero (by exact_mod_cast hθ.ne'))

/-- The Laplace density with the mean $m$ and the rate $\theta > 0$ has the integral 1. -/
theorem integral_laplace_eq_one (m : ℝ) (hθ : 0 < θ) :
    ∫ y, kernel (1 / 2) 1 |y - m| θ = 1 := by
  rw [integral_sub_right_eq_self (fun y => kernel (1 / 2) 1 |y| θ) m,
    integral_comp_abs (f := fun y => kernel (1 / 2) 1 y θ), ← integral_const_mul]
  refine (integral_congr_ae (.of_forall fun y => ?_)).trans (integral_gamma_eq_one one_pos hθ)
  simp only [kernel, rpow_one, sub_self, rpow_zero, Gamma_one]
  ring

/-- The Pareto density with the scale $\sigma > 0$ and the shape $\theta > 0$ has the integral 1
over $y > \sigma$. -/
theorem integral_pareto_eq_one {σ : ℝ} (hσ : 0 < σ) (hθ : 0 < θ) :
    ∫ y in Ioi σ, kernel (1 / y) 1 (log (y / σ)) θ = 1 := by
  have h {y : ℝ} (hy : 0 < y) : HasDerivAt (fun y => log (y / σ)) (1 / y) y := by
    convert! ((hasDerivAt_id y).div_const σ).log (div_pos hy hσ).ne' using 1
    simp
    field_simp
  refine integral_kernel_deriv (h hσ).continuousAt.continuousWithinAt
    (fun y hy => h (hσ.trans hy)) (fun y hy => ?_) (by simp [hσ.ne'])
    (tendsto_log_atTop.comp (tendsto_id.atTop_div_const hσ)) hθ
  have : 0 < y := hσ.trans hy
  positivity

/-- The Burr XII density with the shapes $c > 0$ and $\theta > 0$ has the integral 1. -/
theorem integral_burrXII_eq_one {c : ℝ} (hc : 0 < c) (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel (c * y ^ (c - 1) / (1 + y ^ c)) 1 (log (1 + y ^ c)) θ = 1 := by
  refine integral_kernel_deriv ?_ (fun y (hy : 0 < y) => ?_) (fun y (hy : 0 < y) => by positivity)
    (by simp [hc.ne']) ?_ hθ
  · have : Continuous fun y : ℝ => 1 + y ^ c := by fun_prop (disch := exact hc.le)
    exact (this.continuousAt.log (by simp [hc.ne'])).continuousWithinAt
  · exact ((hasDerivAt_rpow_const (.inl hy.ne')).const_add 1).log (by positivity)
  · exact tendsto_log_atTop.comp (tendsto_atTop_add_const_left _ 1 (tendsto_rpow_atTop hc))

/-- The Gompertz density with the rate $\beta > 0$ and the shape $\theta > 0$ has the integral 1. -/
theorem integral_gompertz_eq_one {β : ℝ} (hβ : 0 < β) (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel (β * exp (β * y)) 1 (exp (β * y) - 1) θ = 1 := by
  refine integral_kernel_deriv (by fun_prop) (fun y _ => ?_) (fun y _ => by positivity) (by simp)
    ?_ hθ
  · convert! (((hasDerivAt_id y).const_mul β).exp).sub_const 1 using 1
    simp [mul_comm]
  · exact tendsto_atTop_add_const_right _ (-1)
      (tendsto_exp_atTop.comp (tendsto_id.const_mul_atTop hβ))

/-- The Dagum density with the shapes $r > 0$ and $\theta > 0$ and the scale $s > 0$ has the
integral 1. -/
theorem integral_dagum_eq_one {r s : ℝ} (hr : 0 < r) (hs : 0 < s) (hθ : 0 < θ) :
    ∫ y in Ioi 0, kernel (r / y / (1 + (y / s) ^ r)) 1 (log (1 + (s / y) ^ r)) θ = 1 := by
  have hg {y : ℝ} (hy : 0 < y) : ((y / s) ^ r / (1 + (y / s) ^ r)) ^ θ
      = exp (-log (1 + (s / y) ^ r) * θ) := by
    have hx : 0 < (y / s) ^ r := by positivity
    rw [← log_inv, ← rpow_def_of_pos (by positivity), ← inv_div y s,
      inv_rpow (div_pos hy hs).le]
    congr 1
    field_simp
    ring
  have hcont : Continuous fun y : ℝ => (y / s) ^ r := by fun_prop (disch := exact hr.le)
  have h := integral_Ioi_of_hasDerivAt_of_nonneg (a := 0) (l := 1)
    (g := fun y => ((y / s) ^ r / (1 + (y / s) ^ r)) ^ θ)
    (g' := fun y => kernel (r / y / (1 + (y / s) ^ r)) 1 (log (1 + (s / y) ^ r)) θ)
    (((hcont.continuousAt.div (hcont.const_add 1).continuousAt (by simp [hr.ne'])).rpow_const
      (.inr hθ.le)).continuousWithinAt) (fun y (hy : 0 < y) => ?_)
    (fun y (hy : 0 < y) => kernel_nonneg (by positivity) _ _ hθ.le) ?_
  · simpa [hr.ne', hθ.ne'] using h
  · have hd : HasDerivAt (fun y => exp (-log (1 + (s / y) ^ r) * θ))
        (kernel (r / y / (1 + (y / s) ^ r)) 1 (log (1 + (s / y) ^ r)) θ) y := by
      have h₁ := ((((hasDerivAt_const y s).fun_div (hasDerivAt_id y) hy.ne').rpow_const
        (p := r) (.inl (div_pos hs hy).ne')).const_add 1).log
          (add_pos one_pos (rpow_pos_of_pos (div_pos hs hy) r)).ne'
      convert! (h₁.neg.mul_const θ).exp using 1
      have hw : 0 < (s / y) ^ r := by positivity
      have hw' : (y / s) ^ r = ((s / y) ^ r)⁻¹ := by
        rw [← inv_div s y, inv_rpow (div_pos hs hy).le]
      simp only [kernel, rpow_one, id, hw', rpow_sub_one (div_pos hs hy).ne', Pi.neg_apply]
      field_simp
      ring
    refine hd.congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hy] with z hz using hg hz
  · have h₁ : Tendsto (fun y => exp (-log (1 + (s / y) ^ r) * θ)) atTop (𝓝 1) := by
      have h₂ : Tendsto (fun y => 1 + (s / y) ^ r) atTop (𝓝 1) := by
        simpa [hr.ne'] using ((tendsto_const_nhds.div_atTop tendsto_id).rpow_const
          (.inr hr.le)).const_add 1
      simpa using ((h₂.log one_ne_zero).neg.mul_const θ).rexp
    exact h₁.congr' ((eventually_gt_atTop 0).mono fun y hy => (hg hy).symm)

end Jumufraktiv
