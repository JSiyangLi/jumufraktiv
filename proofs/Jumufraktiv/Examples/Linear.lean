import Jumufraktiv.LinearPosterior

/-!
# Examples with two latent parameters

Each latent parameter has the exponential prior of rate 1, whose moment-generating function is
`1 / (1 - t)` for `t < 1`. The first model has a count that involves both parameters and an offset.
In the second model no observation of positive order involves both.
-/

namespace Jumufraktiv.Example

open MeasureTheory ProbabilityTheory Set Real Finset
open scoped NNReal Nat

/-- The exponential prior of rate 1, with the density $e^{-\theta}$ on $\theta > 0$. -/
noncomputable def expPrior : Measure ℝ :=
  (volume.restrict (Ioi 0)).withDensity fun θ => ENNReal.ofReal (exp (-θ))

theorem expPrior_pos : ∀ᵐ θ ∂expPrior, 0 < θ :=
  (withDensity_absolutelyContinuous _ _).ae_le (ae_restrict_mem measurableSet_Ioi)

theorem integral_expPrior (n : ℕ) {t : ℝ} (ht : t < 1) :
    ∫ θ, θ ^ (n : ℝ) * exp (t * θ) ∂expPrior = n ! / (1 - t) ^ (n + 1) := by
  have h := integral_rpow_mul_exp_neg_mul_Ioi (a := n + 1) (r := 1 - t) (by positivity)
    (sub_pos.2 ht)
  rw [Gamma_nat_eq_factorial, add_sub_cancel_right] at h
  rw [expPrior, integral_withDensity_eq_integral_toReal_smul (by fun_prop) (by simp)]
  simp only [ENNReal.toReal_ofReal (exp_pos _).le, smul_eq_mul, mul_left_comm (exp _), ← exp_add]
  convert h using 1
  · refine integral_congr_ae (.of_forall fun θ => ?_)
    ring_nf
  · rw [one_div, ← Nat.cast_add_one, rpow_natCast, inv_pow]
    ring

theorem integrable_expPrior (n : ℕ) {t : ℝ} (ht : t < 1) :
    Integrable (fun θ => θ ^ (n : ℝ) * exp (t * θ)) expPrior :=
  .of_integral_ne_zero (by rw [integral_expPrior n ht]; have := sub_pos.2 ht; positivity)

theorem integrable_exp_expPrior {t : ℝ} (ht : t < 1) :
    Integrable (fun θ => exp (t * θ)) expPrior := by
  simpa using integrable_expPrior 0 ht

theorem caputoDeriv_expPrior (n : ℕ) {t : ℝ} (ht : t < 1) :
    caputoDeriv n (priorMgf expPrior) t = n ! / (1 - t) ^ (n + 1) := by
  rw [caputoDeriv_priorMgf expPrior_pos (integrable_exp_expPrior ht) (Nat.cast_nonneg n),
    integral_expPrior n ht]

instance : IsProbabilityMeasure expPrior := ⟨by
  have h := integral_expPrior 0 one_pos
  simp only [Nat.cast_zero, rpow_zero, zero_mul, exp_zero, mul_one, integral_const] at h
  simpa [measureReal_def, ENNReal.toReal_eq_one_iff] using h⟩

/-- Two Poisson counts, 1 with the mean $\theta_0$ and 2 with the mean $1 + \theta_0 + \theta_1$.
The power of the second is multiplied out, and the first has one term. -/
noncomputable def coupled : LinearModel (Fin 2) (Fin 2) where
  c := ![1, 1 / 2]
  a := ![1, 2]
  b := ![1, 1]
  d := ![0, 1]
  R := ![![1, 0], ![1, 1]]
  expanded := {1}
  term := ![some 0, none]

theorem valid_coupled : coupled.Valid where
  order_nonneg i := by fin_cases i <;> simp [coupled]
  slope_nonneg i o := by
    match i, o with
    | 0, none | 0, some 0 | 0, some 1 | 1, none | 1, some 0 | 1, some 1 =>
      simp [coupled, LinearModel.slope]
  whole i hi := ⟨2, by simp_all [coupled]⟩
  term_ne_zero i hi := by fin_cases i <;> simp_all [coupled, LinearModel.slope]
  eq_term i hi o ho := by
    match i, o with
    | 0, none | 0, some 0 | 0, some 1 | 1, _ => simp_all [coupled, LinearModel.slope]

theorem rate_coupled : coupled.rate = ![2, 1] := by
  ext j; fin_cases j <;> norm_num [coupled, LinearModel.rate]

theorem order_coupled : coupled.order = ![1, 0] := by
  ext j; fin_cases j <;> simp [coupled, LinearModel.order, sum_filter]

theorem reach_coupled : coupled.reach = ![2, 2] := by
  ext j; fin_cases j <;> simp [coupled, LinearModel.reach, sum_filter]

theorem const_coupled : coupled.const = exp (-1) / 2 := by
  simp [coupled, LinearModel.const, LinearModel.slope, prod_filter]
  ring

theorem splits_coupled : coupled.splits
    = ({(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)} :
      Finset (ℕ × ℕ × ℕ)).image fun v => ![0, fun o => o.elim v.1 ![v.2.1, v.2.2]] := by
  have h : (fun i => if i ∈ coupled.expanded then ⌊coupled.a i⌋₊ else 0)
      = fun i : Fin 2 => if i = 1 then 2 else 0 := by
    ext i; fin_cases i <;> simp [coupled]
  rw [LinearModel.splits]
  simp only [congrFun h]
  decide +kernel

theorem expansion_coupled (m n : ℕ) (s t : ℝ) {v w : Fin 2 → ℝ} (hv : v = ![(m : ℝ), n])
    (hw : w = ![s, t]) (hs : s < 1) (ht : t < 1) : coupled.expansion (fun _ => expPrior) v w
      = (m ! / (1 - s) ^ (m + 1) + (m + 2)! / (1 - s) ^ (m + 3) + 2 * (m + 1)! / (1 - s) ^ (m + 2))
          * (n ! / (1 - t) ^ (n + 1))
        + (2 * m ! / (1 - s) ^ (m + 1) + 2 * (m + 1)! / (1 - s) ^ (m + 2))
          * ((n + 1)! / (1 - t) ^ (n + 2))
        + m ! / (1 - s) ^ (m + 1) * ((n + 2)! / (1 - t) ^ (n + 3)) := by
  subst hv hw
  have h1 (k : ℕ) {t : ℝ} (ht : t < 1) := by simpa using caputoDeriv_expPrior (k + 1) ht
  have h2 (k : ℕ) {t : ℝ} (ht : t < 1) := by simpa using caputoDeriv_expPrior (k + 2) ht
  rw [LinearModel.expansion, splits_coupled, sum_image (by decide +kernel)]
  simp [LinearModel.coeff, LinearModel.power, coupled, LinearModel.slope, Fintype.sum_option,
    Fintype.prod_option, Nat.multinomial, caputoDeriv_expPrior _ hs, caputoDeriv_expPrior _ ht,
    h1 _ hs, h1 _ ht, h2 _ hs, h2 _ ht]
  ring

theorem integrable_tilt_coupled (m n : ℕ) {s t : ℝ} (hs : s < 3) (ht : t < 2) :
    Integrable (fun θ : Fin 2 → ℝ => (∏ j, θ j ^ (![(m : ℝ), n] j) * exp (![s, t] j * θ j))
      * coupled.likelihood θ) (Measure.pi fun _ => expPrior) := by
  refine (LinearModel.integrable_tilt_iff valid_coupled (fun i => ?_) (fun i _ => ?_)
    (fun _ => expPrior_pos) (fun _ => IsProbabilityMeasure.ne_zero _) (fun j => ?_)
    fun j => ?_).2 fun j => ?_
  · fin_cases i <;> simp [coupled]
  · exact ⟨some 0, by fin_cases i <;> simp [coupled, LinearModel.slope]⟩
  · fin_cases j
    · exact integrable_exp_expPrior (by simpa [rate_coupled] using by linarith)
    · exact integrable_exp_expPrior (by simpa [rate_coupled] using by linarith)
  · refine add_nonneg ?_ (LinearModel.order_nonneg valid_coupled j)
    fin_cases j <;> simp
  · fin_cases j
    · simpa [rate_coupled, order_coupled, reach_coupled] using
        integrable_expPrior (m + 1 + 2) (t := s - 2) (by linarith)
    · simpa [rate_coupled, order_coupled, reach_coupled] using
        integrable_expPrior (n + 2) (t := t - 1) (by linarith)

theorem integrable_coupled :
    Integrable coupled.likelihood (Measure.pi fun _ => expPrior) := by
  simpa using integrable_tilt_coupled 0 0 (s := 0) (t := 0) (by norm_num) (by norm_num)

/-- The evidence of the counts 1 and 2 is $\frac{31}{216}\, e^{-1}$. -/
theorem evidence_coupled :
    ∫ θ, coupled.likelihood θ ∂Measure.pi (fun _ => expPrior) = 31 / 216 * exp (-1) := by
  rw [LinearModel.integral_likelihood valid_coupled (fun _ => expPrior_pos)
    (fun j => integrable_exp_expPrior (by fin_cases j <;> norm_num [rate_coupled]))
    integrable_coupled, const_coupled, order_coupled, rate_coupled,
    expansion_coupled 1 0 (-2) (-1) (by ext j; fin_cases j <;> norm_num)
      (by ext j; fin_cases j <;> norm_num) (by norm_num) (by norm_num)]
  norm_num [Nat.factorial]
  ring

/-- The posterior mean of $\theta_0$ given the counts 1 and 2 is 82/93. -/
theorem mean_coupled :
    ∫ θ, ∏ j, θ j ^ (![1, 0] : Fin 2 → ℝ) j
        ∂jointPosterior (Measure.pi fun _ => expPrior) coupled.likelihood = 82 / 93 := by
  rw [LinearModel.integral_rpow_posterior valid_coupled (by simp [Fin.forall_fin_two, coupled])
    (fun _ => expPrior_pos)
    (fun j => integrable_exp_expPrior (by fin_cases j <;> norm_num [rate_coupled]))
    (by norm_num [Fin.forall_fin_two, order_coupled]) integrable_coupled
    (by simpa using integrable_tilt_coupled 1 0 (s := 0) (t := 0) (by norm_num) (by norm_num)),
    order_coupled, rate_coupled,
    expansion_coupled 2 0 (-2) (-1) (by ext j; fin_cases j <;> norm_num)
      (by ext j; fin_cases j <;> norm_num) (by norm_num) (by norm_num),
    expansion_coupled 1 0 (-2) (-1) (by ext j; fin_cases j <;> norm_num)
      (by ext j; fin_cases j <;> norm_num) (by norm_num) (by norm_num)]
  norm_num [Nat.factorial]

/-- The joint moment-generating function of the posterior given the counts 1 and 2 has the value
567/62 at $r = (1, 1)$. -/
theorem mgf_coupled :
    ∫ θ, exp (∑ j, (![1, 1] : Fin 2 → ℝ) j * θ j)
        ∂jointPosterior (Measure.pi fun _ => expPrior) coupled.likelihood = 567 / 62 := by
  rw [LinearModel.integral_exp_posterior valid_coupled (by simp [Fin.forall_fin_two, coupled])
    (fun _ => expPrior_pos)
    (fun j => integrable_exp_expPrior (by fin_cases j <;> norm_num [rate_coupled]))
    (fun j => integrable_exp_expPrior (by fin_cases j <;> norm_num [rate_coupled]))
    integrable_coupled (by
      simpa [exp_add] using
        integrable_tilt_coupled 0 0 (s := 1) (t := 1) (by norm_num) (by norm_num)),
    order_coupled, rate_coupled,
    expansion_coupled 1 0 (-1) (0) (by ext j; fin_cases j <;> norm_num)
      (by ext j; fin_cases j <;> norm_num) (by norm_num) (by norm_num),
    expansion_coupled 1 0 (-2) (-1) (by ext j; fin_cases j <;> norm_num)
      (by ext j; fin_cases j <;> norm_num) (by norm_num) (by norm_num)]
  norm_num [Nat.factorial]

/-- The evidence of one Poisson count 1 with the mean $1 + \theta$ is $\frac{3}{4}\, e^{-1}$. It is
$e^{-1} \big(M(-1) + M'(-1)\big)$. -/
theorem evidence_offset :
    ∫ θ : Fin 1 → ℝ, ∏ _i : Fin 1, (poissonMeasure
        (1 * (1 + ∑ j, 1 * (θ j).toNNReal))).real {1} ∂Measure.pi (fun _ => expPrior)
      = 3 / 4 * exp (-1) := by
  have h0 := caputoDeriv_expPrior 0 (t := -1) (by norm_num)
  have h1 := caputoDeriv_expPrior 1 (t := -1) (by norm_num)
  have hs : (LinearModel.poisson (ι := Fin 1) (G := Fin 1) 1 1 1 1).splits
      = ({(1, 0), (0, 1)} : Finset (ℕ × ℕ)).image fun v _ o => o.elim v.1 fun _ => v.2 := by
    simp only [LinearModel.splits, LinearModel.poisson, Finset.mem_univ, ite_true, Pi.one_apply,
      Nat.cast_one, Nat.floor_one]
    decide +kernel
  have h := LinearModel.integral_poisson (ι := Fin 1) (G := Fin 1) (fun _ => expPrior_pos) 1 1 1 1
  simp only [Pi.one_apply] at h
  rw [h, LinearModel.expansion, hs, sum_image (by decide +kernel)]
  simp only [Nat.cast_zero, Nat.cast_one] at h0 h1
  simp [LinearModel.coeff, LinearModel.power, LinearModel.slope, LinearModel.poisson,
    Fintype.sum_option, Fintype.prod_option, Nat.multinomial, h0, h1]
  ring

/-! ### Two clusters -/

/-- Three Poisson counts. The first is 1 with the mean $\theta_0$, the second is 1 with the mean
$1 + \theta_1$, and the third is 0 with the mean $\theta_0 + \theta_1$. -/
noncomputable def separate : LinearModel (Fin 3) (Fin 2) where
  c := 1
  a := ![1, 1, 0]
  b := 1
  d := ![0, 1, 0]
  R := ![![1, 0], ![0, 1], ![1, 1]]
  expanded := {1, 2}
  term := ![some 0, none, none]

theorem valid_separate : separate.Valid where
  order_nonneg i := by fin_cases i <;> simp [separate]
  slope_nonneg i o := by
    match i, o with
    | 0, none | 0, some 0 | 0, some 1 | 1, none | 1, some 0 | 1, some 1 | 2, none | 2, some 0
    | 2, some 1 => simp [separate, LinearModel.slope]
  whole i hi := by
    fin_cases i
    · simp [separate] at hi
    · exact ⟨1, by simp [separate]⟩
    · exact ⟨0, by simp [separate]⟩
  term_ne_zero i hi := by fin_cases i <;> simp_all [separate, LinearModel.slope]
  eq_term i hi o ho := by
    match i, o with
    | 0, none | 0, some 0 | 0, some 1 | 1, _ | 2, _ => simp_all [separate, LinearModel.slope]

theorem integral_one_parameter (κ : Fin 2) {f : ℝ → ℝ} (hf : Continuous f) :
    ∫ x : {j // j = κ} → ℝ, f (x default) ∂Measure.pi (fun _ => expPrior)
      = ∫ x, f x ∂expPrior :=
  integral_comp_eval (X := fun _ => ℝ) hf.aestronglyMeasurable

/-- The third count is 0, so it does not couple the two latent parameters, and each is a cluster.
The evidence is $\frac{1}{9} \cdot \frac{4}{9}\, e^{-1}$. -/
theorem evidence_separate :
    ∫ θ, separate.likelihood θ ∂Measure.pi (fun _ => expPrior) = 4 / 81 * exp (-1) := by
  have h0 := integral_expPrior 0 (t := -2) (by norm_num)
  have h1 := integral_expPrior 1 (t := -2) (by norm_num)
  have hint0 := integrable_expPrior 0 (t := -2) (by norm_num)
  have hint1 := integrable_expPrior 1 (t := -2) (by norm_num)
  simp only [Nat.cast_zero, Nat.cast_one, rpow_zero, rpow_one, one_mul] at h0 h1 hint0 hint1
  have h2 : ∫ x : {j : Fin 2 // j = 0} → ℝ, x default * exp (-2 * x default)
      ∂Measure.pi (fun _ => expPrior) = 1 / 9 := by
    rw [integral_one_parameter 0 (f := fun x => x * exp (-2 * x)) (by fun_prop), h1]
    norm_num
  have h3 : ∫ x : {j : Fin 2 // j = 1} → ℝ,
      exp (-1) * (exp (-2 * x default) + x default * exp (-2 * x default))
      ∂Measure.pi (fun _ => expPrior) = exp (-1) * (4 / 9) := by
    rw [integral_const_mul, integral_one_parameter 1
      (f := fun x => exp (-2 * x) + x * exp (-2 * x)) (by fun_prop),
      integral_add hint0 hint1, h0, h1]
    norm_num
  simp only [LinearModel.likelihood, LinearModel.param]
  rw [integral_linear_clusters separate.c separate.a separate.b separate.d separate.R (fun j => j)
    ![some 0, some 1, none]
    (fun i κ h j hj => by fin_cases i <;> fin_cases j <;> simp_all [separate])
    (fun i hi => by fin_cases i <;> simp_all [separate]), Fin.prod_univ_two]
  trans 1 * ((1 / 9) * (exp (-1) * (4 / 9)))
  · rw [← h2, ← h3]
    congr 1
    · simp [separate, prod_filter, Fin.prod_univ_succ, kernel]
    · congr 1 <;> refine integral_congr_ae (.of_forall fun x => ?_)
      · simp [separate, prod_filter, Fin.prod_univ_succ, kernel, mul_assoc, ← exp_add,
          -mul_eq_mul_left_iff]
        ring_nf
      · simp [separate, prod_filter, Fin.prod_univ_succ, kernel, mul_assoc, ← exp_add, mul_add,
          add_mul, mul_left_comm (exp _)]
        ring_nf
  · ring

/-- The posterior of $\theta_0$ given these counts is the posterior under the likelihood
$\theta\, e^{-2\theta}$ of one parameter, and its mean is 2/3. -/
theorem mean_separate :
    ∫ x, x ∂(jointPosterior (Measure.pi fun _ => expPrior) separate.likelihood).map (fun θ => θ 0)
      = 2 / 3 := by
  have horder : separate.order 0 = 1 := by
    simp [separate, LinearModel.order, sum_filter, Fin.sum_univ_succ]
  have hrate : separate.rate 0 = 2 := by
    norm_num [separate, LinearModel.rate, Fin.sum_univ_succ]
  rw [LinearModel.map_eval_posterior valid_separate (by simp [separate]) (fun _ => expPrior_pos)
    (by rw [evidence_separate]; positivity) 0
    (fun i hi h => by fin_cases i <;> simp_all [separate]), horder, hrate,
    integral_jointPosterior
      (expPrior_pos.mono fun x hx => by simp only [kernel, Pi.zero_apply]; positivity)
      (by unfold kernel; fun_prop)]
  have h1 := integral_expPrior 1 (t := -2) (by norm_num)
  have h2 := integral_expPrior 2 (t := -2) (by norm_num)
  simp only [Nat.cast_one, Nat.cast_ofNat, rpow_one, rpow_two] at h1 h2
  simp only [kernel, one_mul, rpow_one, h1, ← mul_assoc, ← sq, h2]
  norm_num [Nat.factorial]

end Jumufraktiv.Example
