import Jumufraktiv.Evidence

/-!
# Updating, prediction, scales and improper priors

The posterior of some observations can be the prior of the next ones. The result is the posterior of
all observations, and the evidence of all observations is the product of the evidence at each step.
The evidence at the second step is also the predictive density of the second observations.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real Filter
open scoped NNReal ENNReal Nat

variable {μ : Measure ℝ} {L L₁ L₂ : ℝ → ℝ} {a a' b b' c c' : ℝ} {ι Y : Type*}

-- TEMP from Posterior: start

/-- The posterior of the parameter under the prior $\mu$ and the likelihood $L$. It is the measure
with the density $L(\theta) / \int L\, d\mu$ with respect to the prior. Lean divides by 0 with the
result 0, so it is the zero measure when the evidence is 0 or infinite. -/
noncomputable def posterior (μ : Measure ℝ) (L : ℝ → ℝ) : Measure ℝ :=
  μ.withDensity fun θ => ENNReal.ofReal (L θ / ∫ x, L x ∂μ)

theorem posterior_congr_ae {L' : ℝ → ℝ} (h : L =ᵐ[μ] L') : posterior μ L = posterior μ L' := by
  rw [posterior, integral_congr_ae h]
  exact withDensity_congr_ae (h.mono fun θ hθ => by simp only [hθ])

/-- When the evidence is finite and not 0, the posterior is a probability distribution. The
likelihood is nonnegative. An integral that is not 0 in Lean is finite. -/
theorem isProbabilityMeasure_posterior (hL : 0 ≤ᵐ[μ] L) (hne : ∫ θ, L θ ∂μ ≠ 0) :
    IsProbabilityMeasure (posterior μ L) := by
  refine ⟨?_⟩
  rw [posterior, withDensity_apply _ .univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal ((Integrable.of_integral_ne_zero hne).div_const _)
      (hL.mono fun θ hθ => div_nonneg hθ (integral_nonneg_of_ae hL)),
    integral_div, div_self hne, ENNReal.ofReal_one]

/-- Let the likelihood be nonnegative and measurable. The integral of $f$ over the posterior is
$\int f(\theta)\, L(\theta)\, \mu(d\theta) / \int L\, d\mu$. Lean gives both sides the value 0 when
the evidence is 0 or infinite, or when $f L$ has no finite integral. -/
theorem integral_posterior (hL : 0 ≤ᵐ[μ] L) (hm : AEMeasurable L μ) (f : ℝ → ℝ) :
    ∫ θ, f θ ∂posterior μ L = (∫ θ, f θ * L θ ∂μ) / ∫ θ, L θ ∂μ := by
  rw [posterior, integral_withDensity_eq_integral_toReal_smul₀ (by fun_prop) (by simp),
    ← integral_div]
  refine integral_congr_ae (hL.mono fun θ hθ => ?_)
  simp only [ENNReal.toReal_ofReal (div_nonneg hθ (integral_nonneg_of_ae hL)), smul_eq_mul]
  ring

-- Not in Posterior, or there with a whole order.

theorem ae_posterior {p : ℝ → Prop} (h : ∀ᵐ θ ∂μ, p θ) : ∀ᵐ θ ∂posterior μ L, p θ :=
  (withDensity_absolutelyContinuous _ _).ae_le h

theorem measurable_kernel (c a b : ℝ) : Measurable (kernel c a b) := by
  unfold kernel
  fun_prop

theorem kernel_nonneg_ae (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 ≤ c) : 0 ≤ᵐ[μ] kernel c a b :=
  hpos.mono fun θ hθ => by simp only [Pi.zero_apply, kernel]; positivity

theorem integral_posterior_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 ≤ c) (f : ℝ → ℝ) :
    ∫ θ, f θ ∂posterior μ (kernel c a b)
      = (∫ θ, f θ * kernel c a b θ ∂μ) / ∫ θ, kernel c a b θ ∂μ :=
  integral_posterior (kernel_nonneg_ae hpos hc) (measurable_kernel c a b).aemeasurable f

theorem integral_kernel_pos_of_pos (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0) (hc : 0 < c)
    (hint : Integrable (kernel c a b) μ) : 0 < ∫ θ, kernel c a b θ ∂μ := by
  refine (integral_nonneg_of_ae (kernel_nonneg_ae hpos hc.le)).lt_of_ne' fun h => hμ ?_
  rw [integral_eq_zero_iff_of_nonneg_ae (kernel_nonneg_ae hpos hc.le) hint] at h
  rw [← ae_eq_bot, ← eventually_false_iff_eq_bot]
  filter_upwards [h, hpos] with θ hθ hθ'
  have : 0 < kernel c a b θ := by unfold kernel; positivity
  exact this.ne' hθ

theorem isProbabilityMeasure_posterior_of_integrable (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0)
    (hc : 0 < c) (hint : Integrable (kernel c a b) μ) :
    IsProbabilityMeasure (posterior μ (kernel c a b)) :=
  isProbabilityMeasure_posterior (kernel_nonneg_ae hpos hc.le)
    (integral_kernel_pos_of_pos hpos hμ hc hint).ne'

-- TEMP from Posterior: end

/-! ## Updating in steps -/

/-- Updating in two steps. Let $L_1 \ge 0$ and $L_2$ be the likelihoods of two sets of observations,
and let the first evidence $\int L_1\, d\mu$ be finite. The posterior under $L_2$, with the
posterior under $L_1$ as its prior, is the posterior under the product $L_1 L_2$ with the prior
$\mu$. The first prior may be improper. If $\int L_1 L_2\, d\mu$ is infinite, both sides are the
zero measure in Lean. -/
theorem posterior_posterior (hL₁ : 0 ≤ᵐ[μ] L₁) (hint : Integrable L₁ μ)
    (hm : AEMeasurable L₂ μ) :
    posterior (posterior μ L₁) L₂ = posterior μ fun θ => L₁ θ * L₂ θ := by
  have hp : 0 ≤ ∫ θ, L₁ θ ∂μ := integral_nonneg_of_ae hL₁
  have hm₁ := hint.aemeasurable
  rw [posterior, integral_posterior hL₁ hm₁, posterior, posterior,
    ← withDensity_mul₀ (by fun_prop) (by fun_prop)]
  refine withDensity_congr_ae ?_
  simp only [mul_comm (L₂ _)]
  obtain h | h := hp.eq_or_lt
  · filter_upwards [(integral_eq_zero_iff_of_nonneg_ae hL₁ hint).1 h.symm] with θ hθ
    simp [hθ]
  · filter_upwards [hL₁] with θ hθ
    have hθ : 0 ≤ L₁ θ := hθ
    rw [Pi.mul_apply, ← ENNReal.ofReal_mul (by positivity)]
    congr 1
    field_simp

/-- The evidence of two sets of observations is the product of the evidence at each step,
$\int L_1 L_2\, d\mu = \int L_1\, d\mu \cdot \int L_2\, d\pi_1$, where $\pi_1$ is the posterior
under $L_1$. This is $p(y_1, y_2) = p(y_1)\, p(y_2 \mid y_1)$. The likelihood $L_1$ is nonnegative
and its evidence is finite. The prior may be improper. If the evidence of both sets is infinite,
Lean gives both sides the value 0. -/
theorem integral_mul_eq_mul_integral_posterior (hL₁ : 0 ≤ᵐ[μ] L₁) (hint : Integrable L₁ μ)
    (L₂ : ℝ → ℝ) :
    ∫ θ, L₁ θ * L₂ θ ∂μ = (∫ θ, L₁ θ ∂μ) * ∫ θ, L₂ θ ∂posterior μ L₁ := by
  rw [integral_posterior hL₁ hint.aemeasurable]
  simp only [mul_comm (L₂ _)]
  obtain h | h := eq_or_ne (∫ θ, L₁ θ ∂μ) 0
  · rw [h, zero_mul]
    exact integral_eq_zero_of_ae (((integral_eq_zero_iff_of_nonneg_ae hL₁ hint).1 h).mono
      fun θ hθ => by simp_all)
  · rw [mul_div_cancel₀ _ h]

theorem kernel_mul_kernel (c a b c' a' b' : ℝ) {θ : ℝ} (hθ : 0 < θ) :
    kernel c a b θ * kernel c' a' b' θ = kernel (c * c') (a + a') (b + b') θ := by
  simp only [kernel, rpow_add hθ, neg_add, add_mul, exp_add]
  ring

/-- Updating in two steps with the likelihoods $c\, \theta^a e^{-b\theta}$ and
$c'\, \theta^{a'} e^{-b'\theta}$ adds the orders and the rates. The result is the posterior under
$c c'\, \theta^{a+a'} e^{-(b+b')\theta}$. The prior has only positive values and may be improper,
$c \ge 0$, and the first evidence is finite. -/
theorem posterior_posterior_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 ≤ c)
    (hint : Integrable (kernel c a b) μ) (c' a' b' : ℝ) :
    posterior (posterior μ (kernel c a b)) (kernel c' a' b')
      = posterior μ (kernel (c * c') (a + a') (b + b')) := by
  rw [posterior_posterior (kernel_nonneg_ae hpos hc) hint (measurable_kernel _ _ _).aemeasurable]
  exact posterior_congr_ae (hpos.mono fun θ hθ => kernel_mul_kernel _ _ _ _ _ _ hθ)

/-! ## Prediction -/

/-- The predictive density. After observations with the likelihood $c\, \theta^a e^{-b\theta}$, a
new observation with the likelihood $c'\, \theta^{a'} e^{-b'\theta}$ has the density
$c'\, D^{a+a'} M(-b-b') / D^a M(-b)$, which is the average of its likelihood over the posterior. It
is also the evidence of the new observation when the posterior is used as its prior. The prior has
only positive values and may be improper, $c > 0$, both orders $a$ and $a + a'$ are at least 0, and
$M$ is finite at $-b$ and at $-b - b'$. If the evidence of the first observations is infinite, Lean
gives both sides the value 0. -/
theorem integral_kernel_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) (ha : 0 ≤ a)
    (ha' : 0 ≤ a + a') (hint : Integrable (fun θ => exp (-b * θ)) μ)
    (hint' : Integrable (fun θ => exp ((-b - b') * θ)) μ) (c' : ℝ) :
    ∫ θ, kernel c' a' b' θ ∂posterior μ (kernel c a b)
      = c' * (caputoDeriv (a + a') (priorMgf μ) (-b - b') / caputoDeriv a (priorMgf μ) (-b)) := by
  rw [← neg_add'] at hint' ⊢
  rw [integral_posterior_kernel hpos hc.le, integral_kernel hpos c ha hint,
    integral_congr_ae (hpos.mono fun θ hθ => (mul_comm _ _).trans
      (kernel_mul_kernel c a b c' a' b' hθ)), integral_kernel hpos _ ha' hint', mul_assoc,
    mul_div_mul_left _ _ hc.ne', mul_div_assoc]

/-- The joint predictive density of several new observations, which share the parameter. With the
likelihoods $c_i\, \theta^{a_i} e^{-b_i\theta}$ it is
$\big(\prod_i c_i\big)\, D^{a+A} M(-b-B) / D^a M(-b)$, where $A = \sum_i a_i$ and $B = \sum_i b_i$.
The conditions are those for one observation with the order $A$ and the rate $B$. -/
theorem integral_prod_kernel_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) (ha : 0 ≤ a)
    (s : Finset ι) (c' a' b' : ι → ℝ) (ha' : 0 ≤ a + ∑ i ∈ s, a' i)
    (hint : Integrable (fun θ => exp (-b * θ)) μ)
    (hint' : Integrable (fun θ => exp ((-b - ∑ i ∈ s, b' i) * θ)) μ) :
    ∫ θ, ∏ i ∈ s, kernel (c' i) (a' i) (b' i) θ ∂posterior μ (kernel c a b)
      = (∏ i ∈ s, c' i) * (caputoDeriv (a + ∑ i ∈ s, a' i) (priorMgf μ) (-b - ∑ i ∈ s, b' i)
          / caputoDeriv a (priorMgf μ) (-b)) := by
  rw [← integral_kernel_posterior hpos hc ha ha' hint hint']
  exact integral_congr_ae ((ae_posterior hpos).mono fun θ hθ => prod_kernel s c' a' b' hθ)

/-- The posterior as a prior. The derivative of order $q \ge 0$ of its moment-generating function at
$t$ is $D^{a+q} M(t - b) / D^a M(-b)$, where $M$ belongs to the first prior. The first prior has
only positive values and may be improper, $c > 0$ and $a \ge 0$. The function $M$ is finite at $-b$
and at $t - b$, and the moment-generating function of the posterior is finite at $t$. -/
theorem caputoDeriv_priorMgf_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) (ha : 0 ≤ a) {q t : ℝ}
    (hq : 0 ≤ q) (hint : Integrable (fun θ => exp (-b * θ)) μ)
    (hint' : Integrable (fun θ => exp ((t - b) * θ)) μ)
    (hpost : Integrable (fun θ => exp (t * θ)) (posterior μ (kernel c a b))) :
    caputoDeriv q (priorMgf (posterior μ (kernel c a b))) t
      = caputoDeriv (a + q) (priorMgf μ) (t - b) / caputoDeriv a (priorMgf μ) (-b) := by
  have h := integral_kernel_posterior hpos hc ha (add_nonneg ha hq) hint (b' := -t)
    (by convert! hint' using 4; ring) 1
  rw [caputoDeriv_priorMgf (ae_posterior hpos) hpost hq,
    show t - b = -b - -t by ring, ← one_mul (_ / _), ← h]
  simp [kernel]

/-- A predictive density has the total 1. Let $f(y \mid \theta) \ge 0$ be a density in $y$ with
respect to a measure $\nu$, for almost every $\theta$ under a probability distribution $P$. Then
$\int\!\int f(y \mid \theta)\, P(d\theta)\, \nu(dy) = 1$. For counts $\nu$ counts points and the
integral over $y$ is a sum. -/
theorem integral_integral_density [MeasurableSpace Y] {ν : Measure Y} [SFinite ν] {P : Measure ℝ}
    [IsProbabilityMeasure P] {f : Y → ℝ → ℝ} (hf : Measurable (Function.uncurry f))
    (hf₀ : ∀ᵐ θ ∂P, ∀ᵐ y ∂ν, 0 ≤ f y θ) (hf₁ : ∀ᵐ θ ∂P, ∫ y, f y θ ∂ν = 1) :
    ∫ y, ∫ θ, f y θ ∂P ∂ν = 1 := by
  have hnorm : (fun θ => ∫ y, ‖f y θ‖ ∂ν) =ᵐ[P] fun _ => 1 := by
    filter_upwards [hf₀, hf₁] with θ h₀ h₁
    rw [integral_congr_ae (h₀.mono fun y hy => norm_of_nonneg hy), h₁]
  rw [integral_integral_swap, integral_congr_ae hf₁]
  · simp
  · refine (integrable_prod_iff' hf.aestronglyMeasurable).2 ⟨?_, ?_⟩
    · exact hf₁.mono fun θ h => Integrable.of_integral_ne_zero (by simp [h])
    · exact (integrable_congr hnorm).2 (integrable_const 1)

/-- The formula for the predictive density has the total 1. Let a new observation $y$ have the
likelihood $c(y)\, \theta^{a(y)} e^{-b(y)\theta}$, which for every $\theta > 0$ is a density in $y$
with respect to $\nu$, with $c(y)$, $a(y)$ and $b(y)$ at least 0. Then
$\int c(y)\, D^{a+a(y)} M(-b-b(y)) / D^a M(-b)\, \nu(dy) = 1$. The prior has only positive values,
is not the zero measure, and may be improper. The first observations have the order $a \ge 0$ and
the constant $c > 0$, $M$ is finite at $-b$, and the first evidence is finite. -/
theorem integral_predictive_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0) (hc : 0 < c) (ha : 0 ≤ a)
    (hint : Integrable (fun θ => exp (-b * θ)) μ) (hevid : Integrable (kernel c a b) μ)
    [MeasurableSpace Y] {ν : Measure Y} [SFinite ν] {c' a' b' : Y → ℝ} (hmc : Measurable c')
    (hma : Measurable a') (hmb : Measurable b') (hc' : ∀ᵐ y ∂ν, 0 ≤ c' y)
    (ha' : ∀ᵐ y ∂ν, 0 ≤ a' y) (hb' : ∀ᵐ y ∂ν, 0 ≤ b' y)
    (hdens : ∀ θ, 0 < θ → ∫ y, kernel (c' y) (a' y) (b' y) θ ∂ν = 1) :
    ∫ y, c' y * (caputoDeriv (a + a' y) (priorMgf μ) (-b - b' y) / caputoDeriv a (priorMgf μ) (-b))
      ∂ν = 1 := by
  have := isProbabilityMeasure_posterior_of_integrable hpos hμ hc hevid
  rw [← integral_integral_density (P := posterior μ (kernel c a b)) (ν := ν)
    (f := fun y θ => kernel (c' y) (a' y) (b' y) θ) (by unfold kernel; fun_prop)
    ((ae_posterior hpos).mono fun θ hθ => hc'.mono fun y hy => by unfold kernel; positivity)
    ((ae_posterior hpos).mono hdens)]
  refine integral_congr_ae ?_
  filter_upwards [ha', hb'] with y hy hy'
  exact (integral_kernel_posterior hpos hc ha (add_nonneg ha hy) hint
    (integrable_exp_of_le hpos hint (by linarith)) _).symm

theorem hasSum_integral_count {f : ℕ → ℝ} (hf : Summable f) :
    HasSum f (∫ y, f y ∂Measure.count) := by
  have h := hasSum_integral_measure (μ := fun y : ℕ => Measure.dirac y)
    (integrable_count_iff.2 hf.norm)
  simp only [integral_dirac] at h
  exact h

/-- The predictive probabilities of a new Poisson count with the mean $E\theta$ sum to 1,
$\sum_y \frac{E^y}{y!}\, D^{a+y} M(-b-E) / D^a M(-b) = 1$. The prior has only positive values, is
not the zero measure, and may be improper. The order $a \ge 0$ is a real number, $c > 0$, $M$ is
finite at $-b$, and the evidence of the first observations is finite. -/
theorem hasSum_predictive_poisson (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0) (hc : 0 < c) (ha : 0 ≤ a)
    (hint : Integrable (fun θ => exp (-b * θ)) μ) (hevid : Integrable (kernel c a b) μ) (E : ℝ≥0) :
    HasSum (fun y : ℕ => (E : ℝ) ^ y / y !
      * (caputoDeriv (a + y) (priorMgf μ) (-b - E) / caputoDeriv a (priorMgf μ) (-b))) 1 := by
  have hsum {θ : ℝ} (hθ : 0 < θ) : HasSum (fun y : ℕ => kernel ((E : ℝ) ^ y / y !) y E θ) 1 := by
    convert! hasSum_one_poissonMeasure (E * θ.toNNReal) using 2 with y
    rw [← poissonMeasure_real_singleton, poisson_eq_kernel, coe_toNNReal θ hθ.le]
  have h := integral_predictive_kernel hpos hμ hc ha hint hevid (ν := Measure.count)
    (c' := fun y : ℕ => (E : ℝ) ^ y / y !) (a' := fun y => y) (b' := fun _ => E)
    (by fun_prop) (by fun_prop) (by fun_prop) (.of_forall fun y => by positivity)
    (.of_forall fun y => by positivity) (.of_forall fun _ => E.coe_nonneg) fun θ hθ =>
      (hasSum_integral_count (hsum hθ).summable).unique (hsum hθ)
  have hi := integrable_count_iff.1 (Integrable.of_integral_ne_zero (h ▸ one_ne_zero))
  exact h ▸ hasSum_integral_count hi.of_norm

/-! ## Multiples of the parameter -/

/-- An observation that depends on the multiple $s\theta$ of the parameter, with a known $s \ge 0$.
Its likelihood $c\, (s\theta)^a e^{-b s\theta}$ has the same form in $\theta \ge 0$, with the
constant $c s^a$, the order $a$ and the rate $b s$. -/
theorem kernel_mul (c a b : ℝ) {s θ : ℝ} (hs : 0 ≤ s) (hθ : 0 ≤ θ) :
    kernel c a b (s * θ) = kernel (c * s ^ a) a (b * s) θ := by
  rw [kernel, kernel, mul_rpow hs hθ]
  ring_nf

/-- The evidence of several observations that depend on known multiples $s_i\theta$ of one
parameter, with $s_i \ge 0$, is
$\big(\prod_i c_i s_i^{a_i}\big)\, D^A M\big(-\sum_i b_i s_i\big)$ with $A = \sum_i a_i \ge 0$. The
prior has only positive values, and $M$ is finite at $-\sum_i b_i s_i$. -/
theorem integral_prod_kernel_mul (hpos : ∀ᵐ θ ∂μ, 0 < θ) (S : Finset ι) (c a b s : ι → ℝ)
    (hs : ∀ i ∈ S, 0 ≤ s i) (ha : 0 ≤ ∑ i ∈ S, a i)
    (hint : Integrable (fun θ => exp (-(∑ i ∈ S, b i * s i) * θ)) μ) :
    ∫ θ, ∏ i ∈ S, kernel (c i) (a i) (b i) (s i * θ) ∂μ
      = (∏ i ∈ S, c i * s i ^ a i)
        * caputoDeriv (∑ i ∈ S, a i) (priorMgf μ) (-∑ i ∈ S, b i * s i) := by
  rw [← integral_prod_kernel hpos S _ _ _ ha hint]
  exact integral_congr_ae (hpos.mono fun θ hθ => Finset.prod_congr rfl fun i hi =>
    kernel_mul _ _ _ (hs i hi) hθ.le)

/-! ## The constant of an improper prior -/

/-- A constant factor $k \ne 0$ of the likelihood does not change the posterior. -/
theorem posterior_const_mul {k : ℝ} (hk : k ≠ 0) (L : ℝ → ℝ) :
    posterior μ (fun θ => k * L θ) = posterior μ L := by
  simp only [posterior, integral_const_mul, mul_div_mul_left _ _ hk]

/-- A prior multiplied by a constant $0 < K < \infty$ gives the same posterior, for every
likelihood. An improper prior is known only up to such a constant. -/
theorem posterior_smul {K : ℝ≥0∞} (hK : K ≠ 0) (hK' : K ≠ ∞) (L : ℝ → ℝ) :
    posterior (K • μ) L = posterior μ L := by
  have hk : 0 < K.toReal := ENNReal.toReal_pos hK hK'
  rw [posterior, withDensity_smul_measure, ← withDensity_smul' _ _ hK', integral_smul_measure,
    posterior]
  congr 1 with θ
  rw [Pi.smul_apply, smul_eq_mul, smul_eq_mul, ← ENNReal.ofReal_toReal hK',
    ← ENNReal.ofReal_mul hk.le, ENNReal.toReal_ofReal hk.le]
  congr 1
  field_simp

/-- The evidence under an improper prior is arbitrary, and the posterior is not. Let the evidence
$\int L\, d\mu$ be positive. For every $e > 0$ there is a constant $0 < K < \infty$ such that the
prior $K\mu$ has the evidence $e$ and the same posterior as $\mu$. -/
theorem exists_smul_evidence_eq (hL : 0 < ∫ θ, L θ ∂μ) {e : ℝ} (he : 0 < e) :
    ∃ K : ℝ≥0∞, K ≠ 0 ∧ K ≠ ∞ ∧ ∫ θ, L θ ∂(K • μ) = e ∧ posterior (K • μ) L = posterior μ L := by
  have h : ENNReal.ofReal (e / ∫ θ, L θ ∂μ) ≠ 0 := (ENNReal.ofReal_pos.2 (by positivity)).ne'
  refine ⟨_, h, ENNReal.ofReal_ne_top, ?_, posterior_smul h ENNReal.ofReal_ne_top L⟩
  rw [integral_smul_measure, ENNReal.toReal_ofReal (by positivity), smul_eq_mul,
    div_mul_cancel₀ _ hL.ne']

end Jumufraktiv
