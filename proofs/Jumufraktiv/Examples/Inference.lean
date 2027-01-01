import Jumufraktiv.Densities
import Jumufraktiv.Distribution

/-!
# Updating, prediction and posterior summaries with numbers

The prior is the flat one on the positive numbers, which is improper. Each example applies a general
result to numbers, so the conditions of the result can hold together.
-/

namespace Jumufraktiv.Example

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal ENNReal Nat

-- TEMP from Examples.Core: start

/-- The flat prior on the positive numbers, $\mu(d\theta) = d\theta$ for $\theta > 0$. -/
noncomputable def flat : Measure ℝ := volume.restrict (Ioi 0)

theorem flat_pos : ∀ᵐ θ ∂flat, 0 < θ := ae_restrict_mem measurableSet_Ioi

theorem integrable_exp_flat {t : ℝ} (ht : t < 0) : Integrable (fun θ => exp (t * θ)) flat :=
  integrableOn_exp_mul_Ioi ht 0

/-- Under the flat prior, $D^a M(-b) = \Gamma(a + 1) / b^{a+1}$ for every $b > 0$ and every real
$a \ge 0$. -/
theorem caputoDeriv_flat {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) :
    caputoDeriv a (priorMgf flat) (-b) = Gamma (a + 1) / b ^ (a + 1) := by
  have h := integral_rpow_mul_exp_neg_mul_Ioi (a := a + 1) (by positivity) hb
  simp only [add_sub_cancel_right, ← neg_mul, one_div, inv_rpow hb.le] at h
  rw [caputoDeriv_priorMgf flat_pos (integrable_exp_flat (by linarith)) ha, flat, h,
    inv_mul_eq_div]

theorem caputoDeriv_flat_natCast (n : ℕ) {b : ℝ} (hb : 0 < b) :
    caputoDeriv n (priorMgf flat) (-b) = n ! / b ^ (n + 1) := by
  rw [caputoDeriv_flat n.cast_nonneg hb, Gamma_nat_eq_factorial, ← Nat.cast_succ, rpow_natCast]

-- TEMP from Examples.Core: end

theorem flat_ne_zero : flat ≠ 0 := by simp [flat]

theorem integral_kernel_flat (c : ℝ) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) :
    ∫ θ, kernel c a b θ ∂flat = c * (Gamma (a + 1) / b ^ (a + 1)) := by
  rw [integral_kernel flat_pos c ha (integrable_exp_flat (by linarith)), caputoDeriv_flat ha hb]

theorem integrable_kernel_flat {c a b : ℝ} (hc : 0 < c) (ha : 0 ≤ a) (hb : 0 < b) :
    Integrable (kernel c a b) flat := by
  refine .of_integral_ne_zero ?_
  rw [integral_kernel_flat c ha hb]
  positivity

/-- The counts 2 and 1 with exposure 1 have the likelihoods $\theta^2 e^{-\theta} / 2$ and
$\theta e^{-\theta}$. Updating with the first count and then the second gives the posterior under
$\theta^3 e^{-2\theta} / 2$. -/
theorem posterior_in_steps :
    posterior (posterior flat (kernel (1 / 2) 2 1)) (kernel 1 1 1)
      = posterior flat (kernel (1 / 2) 3 2) := by
  rw [posterior_posterior_kernel flat_pos (by norm_num)
    (integrable_kernel_flat (by norm_num) (by norm_num) one_pos)]
  norm_num

/-- After the count 2, the next count is 1 with the predictive probability 3/16. -/
theorem predictive_flat :
    ∫ θ, kernel 1 1 1 θ ∂posterior flat (kernel (1 / 2) 2 1) = 3 / 16 := by
  have h := caputoDeriv_flat_natCast 3 (b := 2) (by norm_num)
  have h' := caputoDeriv_flat_natCast 2 (b := 1) one_pos
  rw [integral_kernel_posterior flat_pos (by norm_num) (by norm_num) (by norm_num)
    (integrable_exp_flat (by norm_num)) (integrable_exp_flat (by norm_num))]
  norm_num [Nat.factorial] at h h' ⊢
  norm_num [h, h']

/-- After the count 2, the next two counts are 1 and 0 with the joint predictive probability 1/27.
The two counts share $\theta$, so this is not the product of their separate probabilities. -/
theorem joint_predictive_flat :
    ∫ θ, ∏ i : Fin 2, kernel 1 ((![1, 0] : Fin 2 → ℝ) i) 1 θ ∂posterior flat (kernel (1 / 2) 2 1)
      = 1 / 27 := by
  have h := caputoDeriv_flat_natCast 3 (b := 3) three_pos
  have h' := caputoDeriv_flat_natCast 2 (b := 1) one_pos
  rw [integral_prod_kernel_posterior flat_pos one_half_pos zero_le_two Finset.univ _ _ _
    (by norm_num [Fin.sum_univ_two]) (integrable_exp_flat (by norm_num))
    (integrable_exp_flat (by norm_num [Fin.sum_univ_two]))]
  norm_num [Fin.sum_univ_two, Nat.factorial] at h h' ⊢
  norm_num [h, h']

/-- The evidence of both counts is $1 \cdot 3/16$, the evidence of the first times the predictive
probability of the second. -/
theorem evidence_in_steps : ∫ θ, kernel (1 / 2) 2 1 θ * kernel 1 1 1 θ ∂flat = 3 / 16 := by
  have hint := integrable_kernel_flat (c := 1 / 2) (a := 2) (b := 1) (by norm_num) (by norm_num)
    one_pos
  have h : ∫ θ, kernel (1 / 2) 2 1 θ ∂flat = 1 := by
    have h := caputoDeriv_flat_natCast 2 (b := 1) one_pos
    rw [integral_kernel flat_pos _ (by norm_num) (integrable_exp_flat (by norm_num))]
    norm_num [Nat.factorial] at h ⊢
    norm_num [h]
  rw [integral_mul_eq_mul_integral_posterior (kernel_nonneg_ae flat_pos (by norm_num)) hint, h,
    predictive_flat, one_mul]

/-- The predictive probabilities of the next count, after the count 2 with exposure 1, sum to 1. -/
theorem hasSum_predictive_flat :
    HasSum (fun y : ℕ => ((1 : ℝ≥0) : ℝ) ^ y / y ! * (caputoDeriv (2 + y) (priorMgf flat)
      (-1 - (1 : ℝ≥0)) / caputoDeriv 2 (priorMgf flat) (-1))) 1 :=
  hasSum_predictive_poisson flat_pos flat_ne_zero one_half_pos zero_le_two
    (integrable_exp_flat (by norm_num))
    (integrable_kernel_flat one_half_pos zero_le_two one_pos) 1

/-- After one observation $e$ from a Pareto distribution with the scale 1, the predictive density of
the next one has the integral 1 over $y > 1$. -/
theorem integral_predictive_pareto :
    ∫ y in Ioi 1, 1 / y * (caputoDeriv (1 + 1) (priorMgf flat) (-1 - log (y / 1))
      / caputoDeriv 1 (priorMgf flat) (-1)) = 1 :=
  integral_predictive_kernel flat_pos flat_ne_zero (c := 1 / exp 1) (by positivity) zero_le_one
    (integrable_exp_flat (by norm_num))
    (integrable_kernel_flat (by positivity) zero_le_one one_pos) (by fun_prop) (by fun_prop)
    (by fun_prop)
    ((ae_restrict_mem measurableSet_Ioi).mono fun y (hy : 1 < y) => by positivity)
    (.of_forall fun _ => zero_le_one)
    ((ae_restrict_mem measurableSet_Ioi).mono fun y (hy : 1 < y) =>
      log_nonneg (by simpa using hy.le))
    fun _ => integral_pareto_eq_one one_pos

/-- The posterior after the count 2 is the gamma distribution with shape 3 and rate 1. The first
derivative of its moment-generating function at $-1$ is 3/16. -/
theorem caputoDeriv_posterior_flat :
    caputoDeriv 1 (priorMgf (posterior flat (kernel (1 / 2) 2 1))) (-1) = 3 / 16 := by
  have := isFiniteMeasure_posterior flat (kernel (1 / 2) 2 1)
  have h := caputoDeriv_flat_natCast 3 (b := 2) two_pos
  have h' := caputoDeriv_flat_natCast 2 (b := 1) one_pos
  rw [caputoDeriv_priorMgf_posterior flat_pos one_half_pos zero_le_two zero_le_one
    (integrable_exp_flat (by norm_num)) (integrable_exp_flat (by norm_num))
    (integrable_exp_of_le (t₀ := 0) (ae_posterior flat_pos)
      (by simp only [zero_mul, exp_zero]; exact integrable_const 1) (by norm_num))]
  norm_num [Nat.factorial] at h h' ⊢
  norm_num [h, h']

/-- Two counts of 1, whose means are $\theta/2$ and $3\theta/2$, have the evidence 3/16. -/
theorem evidence_multiples :
    ∫ θ, ∏ i : Fin 2, kernel 1 1 1 ((![1 / 2, 3 / 2] : Fin 2 → ℝ) i * θ) ∂flat = 3 / 16 := by
  have h := caputoDeriv_flat_natCast 2 (b := 2) two_pos
  rw [integral_prod_kernel_mul flat_pos Finset.univ (fun _ => 1) (fun _ => 1) (fun _ => 1) _
    (by simp [Fin.forall_fin_two]; norm_num) (by simp)
    (integrable_exp_flat (by norm_num [Fin.sum_univ_two]))]
  norm_num [Fin.sum_univ_two, Fin.prod_univ_two, Nat.factorial] at h ⊢
  norm_num [h]

/-- The flat prior with the density 7 in place of 1 gives the count 2 the evidence 7 in place of 1,
and the same posterior. -/
theorem evidence_of_multiple :
    ∫ θ, kernel (1 / 2) 2 1 θ ∂((7 : ℝ≥0∞) • flat) = 7
      ∧ posterior ((7 : ℝ≥0∞) • flat) (kernel (1 / 2) 2 1)
        = posterior flat (kernel (1 / 2) 2 1) := by
  have h := caputoDeriv_flat_natCast 2 (b := 1) one_pos
  refine ⟨?_, posterior_smul (by simp) (by simp) _⟩
  rw [integral_smul_measure, integral_kernel flat_pos _ (by norm_num)
    (integrable_exp_flat (by norm_num))]
  norm_num [Nat.factorial] at h ⊢
  norm_num [h]

/-- The first derivative of the incomplete moment-generating function of the flat prior with $u = 1$
is $\int_0^1 \theta e^\theta\, d\theta = 1$ at $t = 1$. The complete one is infinite there. -/
theorem caputoDeriv_incompleteMgf_flat : caputoDeriv 1 (incompleteMgf flat 1) 1 = 1 := by
  rw [caputoDeriv_incompleteMgf flat_pos (by simp [flat, Measure.restrict_apply, Iic_inter_Ioi])
    zero_le_one, flat, Measure.restrict_restrict measurableSet_Iic, Iic_inter_Ioi,
    ← intervalIntegral.integral_of_le zero_le_one,
    intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun θ => (θ - 1) * exp θ)
      (fun θ _ => ?_) ((Continuous.intervalIntegrable (by fun_prop (disch := norm_num)) _ _))]
  · simp
  · convert! ((hasDerivAt_id θ).sub_const 1).mul (Real.hasDerivAt_exp θ) using 1
    simp
    ring

theorem posterior_exponential_Iic {u : ℝ} (hu : 0 ≤ u) :
    (posterior flat (kernel 1 0 1)).real (Iic u) = 1 - exp (-u) := by
  have h := caputoDeriv_flat_natCast 0 (b := 1) one_pos
  have h' (f : ℝ → ℝ) (t : ℝ) : caputoDeriv 0 f t = f t := by
    simpa using caputoDeriv_natCast 0 f t
  rw [posterior_real_Iic flat_pos one_pos le_rfl (integrable_exp_flat (by norm_num)), h',
    incompleteMgf, flat, Measure.restrict_restrict measurableSet_Iic, Iic_inter_Ioi,
    ← intervalIntegral.integral_of_le hu, ← flat]
  norm_num [Nat.factorial] at h ⊢
  rw [h, div_one]

/-- After the count 0 with exposure 1, the posterior under the flat prior is the exponential
distribution with rate 1, and its median is $\log 2$. -/
theorem posterior_median : (posterior flat (kernel 1 0 1)).real (Iic (log 2)) = 1 / 2 := by
  rw [posterior_exponential_Iic (log_nonneg one_le_two), exp_neg, exp_log two_pos]
  norm_num

/-- The median is the only point with this probability. -/
theorem existsUnique_median :
    ∃! u, (posterior flat (kernel 1 0 1)).real (Iic u) = 1 / 2 := by
  refine existsUnique_quantile flat_pos flat_ne_zero (fun x => ?_) (fun u v huv hu _ => ?_) one_pos
    (integrable_kernel_flat one_pos le_rfl one_pos) one_half_pos one_half_lt_one
  · simp [flat]
  · have hu : 0 < u := by
      by_contra! h
      exact hu (by simp [flat, Measure.restrict_apply, Iic_inter_Ioi, Ioc_eq_empty_of_le h])
    have h : Ioc u v ⊆ Ioi 0 := fun x hx => hu.trans hx.1
    simp [flat, Measure.restrict_apply, inter_eq_left.2 h, huv]

/-- The equal-tailed interval with the probability 1/2 is $\log(4/3) < \theta \le \log 4$. -/
theorem posterior_interval :
    (posterior flat (kernel 1 0 1)).real (Ioc (log (4 / 3)) (log 4)) = 1 / 2
      ∧ (posterior flat (kernel 1 0 1)).real (Ioi (log 4)) = (1 - 1 / 2) / 2 := by
  have := isProbabilityMeasure_posterior_of_integrable flat_pos flat_ne_zero one_pos
    (integrable_kernel_flat (c := 1) (a := 0) (b := 1) one_pos le_rfl one_pos)
  refine real_Ioc_of_quantiles (by norm_num) ?_ ?_
  · rw [posterior_exponential_Iic (log_nonneg (by norm_num)), exp_neg, exp_log (by norm_num)]
    norm_num
  · rw [posterior_exponential_Iic (log_nonneg (by norm_num)), exp_neg, exp_log (by norm_num)]
    norm_num

/-- After the count 2 with exposure 1, the posterior has the density $\theta^2 e^{-\theta} / 2$ at
$\theta > 0$. -/
theorem posterior_density_flat :
    posterior flat (kernel (1 / 2) 2 1) = volume.withDensity fun θ =>
      ENNReal.ofReal ((Ioi 0).indicator 1 θ * (θ ^ (2 : ℝ) * exp (-1 * θ)) / 2) := by
  have h := caputoDeriv_flat_natCast 2 (b := 1) one_pos
  rw [posterior_kernel_withDensity (f := (Ioi 0).indicator 1)
    (fun θ => indicator_nonneg (fun _ _ => zero_le_one) θ)
    (measurable_one.indicator measurableSet_Ioi) ?_ flat_pos (by norm_num) (by norm_num)
    (integrable_exp_flat (by norm_num))]
  · norm_num [Nat.factorial] at h ⊢
    norm_num [h]
  · rw [flat, ← withDensity_indicator_one measurableSet_Ioi]
    congr 1 with θ
    by_cases hθ : θ ∈ Ioi 0 <;> simp [hθ]

/-- This posterior has the mean 3, and its variance, the mean of $(\theta - 3)^2$, is 3. -/
theorem posterior_variance_flat :
    ∫ θ, (θ - 3) ^ 2 ∂posterior flat (kernel (1 / 2) 2 1) = 3 := by
  have h2 := caputoDeriv_flat_natCast 2 (b := 1) one_pos
  have h3 := caputoDeriv_flat_natCast 3 (b := 1) one_pos
  have h4 := caputoDeriv_flat_natCast 4 (b := 1) one_pos
  have hint := integrable_exp_flat (t := -1) (by norm_num)
  have hmom : Integrable (fun θ => θ ^ 2) (posterior flat (kernel (1 / 2) 2 1)) := by
    have h := integral_kernel_posterior flat_pos one_half_pos zero_le_two (a' := 2) (b' := 0)
      (by norm_num) hint (by simpa using hint) 1
    refine .of_integral_ne_zero ?_
    norm_num [kernel, Nat.factorial] at h h2 h4 ⊢
    norm_num [h, h2, h4]
  rw [integral_sub_pow_posterior flat_pos one_half_pos zero_le_two hint 3 hmom]
  norm_num [Finset.sum_range_succ, Nat.factorial] at h2 h3 h4 ⊢
  norm_num [h2, h3, h4]

/-- Two observations $e$ from a Pareto distribution with the scale 1 have the evidence $e^{-2} / 4$
under the flat prior for the shape. -/
theorem evidence_pareto :
    ∫ θ, ∏ _i : Fin 2, paretoPDFReal 1 θ (exp 1) ∂flat = exp (-2) / 4 := by
  have h := caputoDeriv_flat_natCast 2 (b := 2) two_pos
  rw [integral_prod_of_eq_kernel flat_pos Finset.univ (fun _ => 1 / exp 1) (fun _ => 1) (fun _ => 1)
    (fun i _ θ _ => ?_) (by simp) (integrable_exp_flat (by simp))]
  · norm_num [Nat.factorial] at h ⊢
    rw [h, exp_neg]
    ring
  · rw [paretoPDFReal_eq_kernel one_pos (one_le_exp zero_le_one)]
    simp

end Jumufraktiv.Example
