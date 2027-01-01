import Jumufraktiv.Inference
import Mathlib.Probability.CDF

/-!
# Distribution function, quantiles, density and central moments of the posterior

The probability that the posterior gives to $\theta \le u$ comes from the incomplete
moment-generating function of the prior, whose integral stops at $u$. Equal-tailed intervals,
densities and central moments follow from the posterior itself.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real Filter
open scoped NNReal ENNReal Topology

variable {μ P : Measure ℝ} {L : ℝ → ℝ} {a b c u : ℝ}

/-! ## The distribution function -/

/-- The incomplete moment-generating function of the prior,
$M(t; u) = \int_{\theta \le u} e^{t\theta}\, \mu(d\theta)$. -/
noncomputable def incompleteMgf (μ : Measure ℝ) (u t : ℝ) : ℝ := ∫ θ in Iic u, exp (t * θ) ∂μ

theorem measure_Iic_ne_top (hpos : ∀ᵐ θ ∂μ, 0 < θ) {t : ℝ}
    (hint : Integrable (fun θ => exp (t * θ)) μ) (u : ℝ) : μ (Iic u) ≠ ∞ := by
  refine ((measure_mono_ae ?_).trans_lt
    (hint.measure_ge_lt_top (exp_pos (-(|t| * u))))).ne
  filter_upwards [hpos] with θ hθ (hu : θ ≤ u)
  refine exp_le_exp.2 ?_
  nlinarith [neg_abs_le t, abs_nonneg t]

/-- The integral of $c\, \theta^a e^{-b\theta}$ over $\theta \le u$ is finite for every real
$a \ge 0$ and every $b$, positive or not. The prior has only positive values, and its mass on
$\theta \le u$ is finite. -/
theorem integrableOn_kernel_Iic (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hu : μ (Iic u) ≠ ∞) (ha : 0 ≤ a)
    (c b : ℝ) : IntegrableOn (kernel c a b) (Iic u) μ := by
  refine Integrable.mono' (g := fun _ => |c| * u ^ a * exp (|b| * u)) (integrableOn_const hu)
    (measurable_kernel c a b).aestronglyMeasurable ?_
  filter_upwards [ae_restrict_of_ae hpos, ae_restrict_mem measurableSet_Iic] with θ hθ (hθu : θ ≤ u)
  rw [kernel, norm_mul, norm_mul, norm_eq_abs, norm_of_nonneg (by positivity : 0 ≤ θ ^ a),
    norm_of_nonneg (exp_pos _).le]
  have : -b * θ ≤ |b| * u := by nlinarith [neg_abs_le b, abs_nonneg b]
  have : 0 ≤ u := hθ.le.trans hθu
  gcongr

/-- The derivatives of the incomplete moment-generating function are
$D^a M(t; u) = \int_{\theta \le u} \theta^a e^{t\theta}\, \mu(d\theta)$ for every real $a \ge 0$ and
at every $t$, positive or not. The prior has only positive values, and its mass on $\theta \le u$ is
finite. This is so whenever its moment-generating function is finite at some point. -/
theorem caputoDeriv_incompleteMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hu : μ (Iic u) ≠ ∞) (ha : 0 ≤ a)
    (t : ℝ) : caputoDeriv a (incompleteMgf μ u) t = ∫ θ in Iic u, θ ^ a * exp (t * θ) ∂μ := by
  refine caputoDeriv_priorMgf (μ := μ.restrict (Iic u)) (ae_restrict_of_ae hpos) ?_ ha
  refine (integrableOn_kernel_Iic hpos hu le_rfl 1 (-t)).congr (.of_forall fun θ => ?_)
  simp [kernel]

/-- The distribution function of the posterior. Under the likelihood $c\, \theta^a e^{-b\theta}$ the
posterior probability of $\theta \le u$ is $D^a M(-b; u) / D^a M(-b)$, where the numerator is the
derivative in $t$ of the incomplete moment-generating function at $t = -b$. The prior has only
positive values and may be improper, $c > 0$, $a \ge 0$ is a real number, and $M$ is finite at
$-b$. If the evidence is infinite, Lean gives both sides the value 0. -/
theorem posterior_real_Iic (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) (ha : 0 ≤ a)
    (hint : Integrable (fun θ => exp (-b * θ)) μ) (u : ℝ) :
    (posterior μ (kernel c a b)).real (Iic u)
      = caputoDeriv a (incompleteMgf μ u) (-b) / caputoDeriv a (priorMgf μ) (-b) := by
  have h : ∫ θ in Iic u, kernel c a b θ ∂μ = c * caputoDeriv a (incompleteMgf μ u) (-b) :=
    integral_kernel (ae_restrict_of_ae hpos) c ha hint.integrableOn
  rw [← mul_div_mul_left _ _ hc.ne', ← h, ← integral_kernel hpos c ha hint,
    ← integral_indicator_one measurableSet_Iic, integral_posterior_kernel hpos hc.le,
    ← integral_indicator measurableSet_Iic]
  congr 2 with θ
  by_cases hθ : θ ∈ Iic u <;> simp [hθ]

/-! ## Quantiles and intervals -/

/-- The equal-tailed interval. Let $l$ and $u$ be the quantiles of a distribution at the
probabilities $(1 - \alpha)/2$ and $(1 + \alpha)/2$, with $\alpha \ge 0$. Then the distribution
gives the probability $\alpha$ to $l < \theta \le u$ and the probability $(1 - \alpha)/2$ to each
side. -/
theorem real_Ioc_of_quantiles [IsProbabilityMeasure P] {α l : ℝ} (hα : 0 ≤ α)
    (hl : P.real (Iic l) = (1 - α) / 2) (hu : P.real (Iic u) = (1 + α) / 2) :
    P.real (Ioc l u) = α ∧ P.real (Ioi u) = (1 - α) / 2 := by
  constructor
  · obtain h | h := le_total l u
    · rw [← Iic_sdiff_Iic, measureReal_sdiff (Iic_subset_Iic.2 h) measurableSet_Iic, hl, hu]
      ring
    · have := measureReal_mono (μ := P) (Iic_subset_Iic.2 h)
      rw [Ioc_eq_empty_of_le h, measureReal_empty]
      linarith
  · rw [← compl_Iic, probReal_compl_eq_one_sub measurableSet_Iic, hu]
    ring

theorem exists_real_Iic_eq [IsProbabilityMeasure P] (hP : ∀ x, P {x} = 0) {p : ℝ} (hp : 0 < p)
    (hp' : p < 1) : ∃ u, P.real (Iic u) = p := by
  have hcont : Continuous (cdf P) := continuous_iff_continuousAt.2 fun x =>
    continuousAt_iff_continuous_left_right.2 ⟨by
      rw [← continuousWithinAt_Iio_iff_Iic, (cdf P).mono.continuousWithinAt_Iio_iff_leftLim_eq]
      have h := (cdf P).measure_singleton x
      rw [measure_cdf, hP, eq_comm, ENNReal.ofReal_eq_zero, sub_nonpos] at h
      exact ((cdf P).mono.leftLim_le le_rfl).antisymm h, (cdf P).right_continuous x⟩
  obtain ⟨l, hl⟩ := ((tendsto_cdf_atBot P).eventually_le_const hp).exists
  obtain ⟨r, hr⟩ := ((tendsto_cdf_atTop P).eventually_const_le hp').exists
  obtain ⟨u, hu⟩ := mem_range_of_exists_le_of_exists_ge hcont ⟨l, hl⟩ ⟨r, hr⟩
  exact ⟨u, by rw [← cdf_eq_real, hu]⟩

/-- The posterior has exactly one quantile at every probability $0 < p < 1$. The prior has only
positive values, is not the zero measure, and may be improper. It gives no mass to a single point,
and no interval without mass lies between two parts of it. The likelihood is
$c\, \theta^a e^{-b\theta}$ with $c > 0$, and its evidence is finite. -/
theorem existsUnique_quantile (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0) (hpoint : ∀ x, μ {x} = 0)
    (hgap : ∀ u v, u < v → μ (Iic u) ≠ 0 → μ (Ioi v) ≠ 0 → μ (Ioc u v) ≠ 0) (hc : 0 < c)
    (hevid : Integrable (kernel c a b) μ) {p : ℝ} (hp : 0 < p) (hp' : p < 1) :
    ∃! u, (posterior μ (kernel c a b)).real (Iic u) = p := by
  have hE := integral_kernel_pos_of_pos hpos hμ hc hevid
  have := isProbabilityMeasure_posterior_of_integrable hpos hμ hc hevid
  have hle : posterior μ (kernel c a b) ≪ μ := withDensity_absolutelyContinuous _ _
  have hge : μ ≪ posterior μ (kernel c a b) := by
    refine withDensity_absolutelyContinuous' (by have := measurable_kernel c a b; fun_prop) ?_
    filter_upwards [hpos] with θ hθ
    have : 0 < kernel c a b θ := by unfold kernel; positivity
    exact (ENNReal.ofReal_pos.2 (by positivity)).ne'
  have key (u v : ℝ) (huv : u < v) (hu : (posterior μ (kernel c a b)).real (Iic u) = p)
      (hv : (posterior μ (kernel c a b)).real (Iic v) = p) : False := by
    refine hgap u v huv (fun h => ?_) (fun h => ?_) (hge ?_)
    · rw [measureReal_def, hle h] at hu
      exact hp.ne hu
    · have h := probReal_compl_eq_one_sub (μ := posterior μ (kernel c a b))
        (measurableSet_Iic (a := v))
      rw [compl_Iic, measureReal_def, hle ‹_›, hv, ENNReal.toReal_zero] at h
      linarith
    · rw [← measureReal_eq_zero_iff, ← Iic_sdiff_Iic,
        measureReal_sdiff (Iic_subset_Iic.2 huv.le) measurableSet_Iic, hu, hv, sub_self]
  obtain ⟨u, hu⟩ := exists_real_Iic_eq (fun x => hle (hpoint x)) hp hp'
  refine ⟨u, hu, fun v hv => ?_⟩
  obtain h | h | h := lt_trichotomy v u
  exacts [(key v u h hv hu).elim, h, (key u v h hu hv).elim]

/-! ## The density -/

/-- The density of the posterior. If the prior has the density $f \ge 0$ with respect to a measure
$\nu$, such as length, then the posterior has the density $f(\theta)\, L(\theta) / p$ with
respect to $\nu$, where $p = \int f L\, d\nu$ is the evidence. The functions $f$ and $L$ are
measurable. The prior may be improper. If $p$ is infinite, both sides are the zero measure in
Lean. -/
theorem posterior_withDensity {ν : Measure ℝ} {f : ℝ → ℝ} (hf : ∀ θ, 0 ≤ f θ) (hmf : Measurable f)
    (hL : Measurable L) :
    posterior (ν.withDensity fun θ => ENNReal.ofReal (f θ)) L
      = ν.withDensity fun θ => ENNReal.ofReal (f θ * L θ / ∫ x, f x * L x ∂ν) := by
  have h : ∫ θ, L θ ∂ν.withDensity (fun θ => ENNReal.ofReal (f θ)) = ∫ θ, f θ * L θ ∂ν := by
    rw [integral_withDensity_eq_integral_toReal_smul (by fun_prop) (by simp)]
    simp only [ENNReal.toReal_ofReal (hf _), smul_eq_mul]
  rw [posterior, h, ← withDensity_mul _ (by fun_prop) (by fun_prop)]
  congr 1 with θ
  rw [Pi.mul_apply, ← ENNReal.ofReal_mul (hf θ), mul_div_assoc]

/-- The density of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$ is
$f(\theta)\, \theta^a e^{-b\theta} / D^a M(-b)$, where $f \ge 0$ is the density of the prior. The
constant $c > 0$ cancels. The prior has only positive values and may be improper, $a \ge 0$ is a
real number, and $M$ is finite at $-b$. If the evidence is infinite, both sides are the zero
measure in Lean. -/
theorem posterior_kernel_withDensity {f : ℝ → ℝ} (hf : ∀ θ, 0 ≤ f θ) (hmf : Measurable f)
    (hμ : μ = volume.withDensity fun θ => ENNReal.ofReal (f θ)) (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hc : 0 < c) (ha : 0 ≤ a) (hint : Integrable (fun θ => exp (-b * θ)) μ) :
    posterior μ (kernel c a b) = volume.withDensity fun θ =>
      ENNReal.ofReal (f θ * (θ ^ a * exp (-b * θ)) / caputoDeriv a (priorMgf μ) (-b)) := by
  have h (θ : ℝ) : kernel c a b θ = c * (θ ^ a * exp (-b * θ)) := mul_assoc _ _ _
  rw [caputoDeriv_priorMgf hpos hint ha]
  subst hμ
  rw [funext h, posterior_const_mul hc.ne', posterior_withDensity hf hmf (by fun_prop),
    integral_withDensity_eq_integral_toReal_smul (by fun_prop) (by simp)]
  simp only [ENNReal.toReal_ofReal (hf _), smul_eq_mul]

/-! ## Central moments -/

theorem isFiniteMeasure_posterior (μ : Measure ℝ) (L : ℝ → ℝ) :
    IsFiniteMeasure (posterior μ L) := by
  by_cases h : Integrable L μ
  · exact isFiniteMeasure_withDensity_ofReal (h.div_const _).2
  · simp only [posterior, integral_undef h, div_zero, ENNReal.ofReal_zero, withDensity_const,
      zero_smul]
    infer_instance

/-- The moments about a point $m$ from the moments about 0. Under the likelihood
$c\, \theta^a e^{-b\theta}$ and for a whole number $n$, the mean of $(\theta - m)^n$ over the
posterior is
$\sum_{j=0}^n \binom{n}{j} \frac{D^{a+j} M(-b)}{D^a M(-b)}\, (-m)^{n-j}$. With the mean
$m = D^{a+1} M(-b) / D^a M(-b)$ it is the central moment of order $n$. The prior has only positive
values and may be improper, $c > 0$, $a \ge 0$, $M$ is finite at $-b$, and the posterior has a
finite moment of order $n$. -/
theorem integral_sub_pow_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) (ha : 0 ≤ a)
    (hint : Integrable (fun θ => exp (-b * θ)) μ) (m : ℝ) {n : ℕ}
    (hmom : Integrable (fun θ => θ ^ n) (posterior μ (kernel c a b))) :
    ∫ θ, (θ - m) ^ n ∂posterior μ (kernel c a b)
      = ∑ j ∈ Finset.range (n + 1), n.choose j
          * (caputoDeriv (a + j) (priorMgf μ) (-b) / caputoDeriv a (priorMgf μ) (-b))
          * (-m) ^ (n - j) := by
  have := isFiniteMeasure_posterior μ (kernel c a b)
  have hj {j : ℕ} (h : j ≤ n) : Integrable (fun θ => θ ^ j) (posterior μ (kernel c a b)) := by
    simpa using integrable_pow_of_le (t₀ := 0) (t := 0) (ae_posterior hpos) (by simp)
      (by simpa using hmom) h le_rfl
  have hraw (j : ℕ) : ∫ θ, θ ^ j ∂posterior μ (kernel c a b)
      = caputoDeriv (a + j) (priorMgf μ) (-b) / caputoDeriv a (priorMgf μ) (-b) := by
    have h := integral_kernel_posterior hpos hc ha (a' := j) (b' := 0) (by positivity) hint
      (by simpa using hint) 1
    simpa [kernel] using h
  simp only [sub_eq_add_neg, add_pow, ← hraw]
  rw [integral_finsetSum _ fun j hj' =>
    ((hj (Finset.mem_range_succ_iff.1 hj')).mul_const _).mul_const _]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_mul_const, integral_mul_const]
  ring

end Jumufraktiv
