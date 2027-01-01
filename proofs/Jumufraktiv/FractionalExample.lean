import Jumufraktiv.ModelExample

/-!
# Examples with numbers at a fractional order

Each example applies a general result to numbers, so the conditions of the result hold together for
these numbers. The first likelihood is that of two observations from gamma distributions with the
known shapes 1/2 and 1, which gives the order 3/2. The other examples have two groups and a
heavy-tailed prior at the last point where its moment-generating function is finite. The conditions
of `priorMgf_posterior_realKernel_boundary` for `t₀ = 0` and `a = 1/2` are the two finite integrals
`h₀` and `h₁` in the last proof, for any `b ≥ 0` and `r ≤ b`.
-/

namespace Jumufraktiv.Example

open MeasureTheory ProbabilityTheory Set Real

/-- Under the flat prior, the derivative of order 1/2 is $D^{1/2} M(-4) = \sqrt{\pi} / 16$. -/
theorem caputoDeriv_flat : caputoDeriv (1 / 2) (priorMgf flat) (-4) = √π / 16 := by
  have h := integral_rpow_mul_exp_neg_mul_Ioi (a := 3 / 2) (r := 4) (by norm_num) (by norm_num)
  simp only [show (3 / 2 - 1 : ℝ) = 1 / 2 by norm_num, Gamma_three_halves, ← neg_mul,
    show (1 / 4 : ℝ) ^ (3 / 2 : ℝ) = 1 / 8 by norm_num] at h
  rw [caputoDeriv_priorMgf flat_pos (integrable_flat (t := -1) (by norm_num)) (by norm_num)
    (by norm_num), flat, h]
  ring

theorem caputoDeriv_gamma_three_halves :
    caputoDeriv (3 / 2) (priorMgf (gammaMeasure (1 / 2) 1)) (-1) = 1 / (4 * √π) := by
  rw [caputoDeriv_gammaMeasure (by norm_num) one_pos (by norm_num) (by norm_num),
    Gamma_one_half_eq, show (1 / 2 + 3 / 2 : ℝ) = 2 by norm_num, Gamma_two]
  norm_num [field]

theorem caputoDeriv_gamma_two :
    caputoDeriv 2 (priorMgf (gammaMeasure (1 / 2) 1)) (-1) = 3 / (16 * √2) := by
  have h : (2 : ℝ) ^ (5 / 2 : ℝ) = 4 * √2 := by
    rw [show (5 / 2 : ℝ) = 1 / 2 + (2 : ℕ) by norm_num, rpow_add_natCast two_ne_zero, sqrt_eq_rpow]
    ring
  rw [caputoDeriv_gammaMeasure (by norm_num) one_pos zero_le_two (by norm_num),
    Gamma_one_half_eq, show (1 / 2 + 2 : ℝ) = 5 / 2 by norm_num, Gamma_five_halves, one_rpow,
    show (1 - -1 : ℝ) = 2 by norm_num, h]
  field

/-- Under the gamma prior with shape 1/2 and rate 1, the observations 1/2 and 1/2 from gamma
distributions with the shapes 1/2 and 1 have the evidence $\sqrt{2} / (4\pi)$. -/
theorem evidence_gammaLikelihood :
    ∫ θ, ∏ i : Fin 2, gammaPDFReal (![1 / 2, 1] i) θ (![1 / 2, 1 / 2] i) ∂gammaMeasure (1 / 2) 1
      = √2 / (4 * π) := by
  rw [integral_prod_gammaPDFReal gammaMeasure_pos
    (integrable_exp_gammaMeasure (t := 0) (by norm_num) one_pos one_pos) _ _ _
    (by simp [Fin.forall_fin_two]) (by simp [Fin.forall_fin_two])
    (by norm_num [Fin.sum_univ_two])]
  have h : ((1 : ℝ) / 2) ^ (1 / 2 - 1 : ℝ) = √2 := by
    rw [one_div, inv_rpow zero_le_two, ← rpow_neg zero_le_two, sqrt_eq_rpow]
    norm_num
  simp only [Fin.sum_univ_two, Fin.prod_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    h, sub_self, rpow_zero, Gamma_one, Gamma_one_half_eq, show (1 / 2 + 1 : ℝ) = 3 / 2 by norm_num,
    show (1 / 2 + 1 / 2 : ℝ) = 1 by norm_num, caputoDeriv_gamma_three_halves]
  have := mul_self_sqrt pi_pos.le
  field_simp
  linarith

/-- The posterior of this example has the moment of order 1/2 equal to $3\sqrt{2\pi} / 8$. -/
theorem posterior_half_moment :
    ∫ θ, θ ^ (1 / 2 : ℝ) ∂posterior (gammaMeasure (1 / 2) 1)
        (fun θ => ∏ i : Fin 2, gammaPDFReal (![1 / 2, 1] i) θ (![1 / 2, 1 / 2] i))
      = 3 * √(2 * π) / 8 := by
  have hc : 0 < ∏ i : Fin 2, (![1 / 2, 1 / 2] i : ℝ) ^ ((![1 / 2, 1] i : ℝ) - 1)
      / Gamma (![1 / 2, 1] i) := by
    simp only [Fin.prod_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    positivity
  rw [posterior_prod_gammaPDFReal gammaMeasure_pos _ _ _ (by simp [Fin.forall_fin_two]),
    integral_rpow_posterior gammaMeasure_pos
      (integrable_exp_gammaMeasure (t := 0) (by norm_num) one_pos one_pos) hc
      (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])
      (by norm_num [Fin.sum_univ_two])]
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    show (1 / 2 + 1 : ℝ) = 3 / 2 by norm_num, show (3 / 2 + 1 / 2 : ℝ) = 2 by norm_num,
    show (1 / 2 + 1 / 2 : ℝ) = 1 by norm_num, caputoDeriv_gamma_three_halves, caputoDeriv_gamma_two,
    sqrt_mul zero_le_two]
  have := mul_self_sqrt (zero_le_two (α := ℝ))
  field_simp
  linarith

/-- Two groups with one observation each. The first has the likelihood
$\theta_1^{3/2} e^{-\theta_1}$ and the gamma prior with shape 1/2 and rate 1. The second has the
likelihood $\theta_2^{1/2} e^{-4\theta_2}$ and the flat prior. The evidence is 1/64. The factors of
the groups are $1 / (4\sqrt{\pi})$ and $\sqrt{\pi} / 16$. -/
theorem evidence_groups_real :
    ∫ θ, ∏ i : Fin 2, realKernel 1 (![3 / 2, 1 / 2] i) (![1, 4] i) (θ i)
      ∂Measure.pi (![gammaMeasure (1 / 2) 1, flat] : Fin 2 → Measure ℝ) = 1 / 64 := by
  have := isProbabilityMeasure_gammaMeasure one_half_pos one_pos
  have : SigmaFinite flat := by unfold flat; infer_instance
  have : ∀ j, SigmaFinite ((![gammaMeasure (1 / 2) 1, flat] : Fin 2 → Measure ℝ) j) :=
    Fin.forall_fin_two.2 ⟨inferInstanceAs (SigmaFinite (gammaMeasure (1 / 2) 1)), this⟩
  refine (integral_pi_prod_realKernel ?_ Finset.univ id (fun _ => 1) _ _ ?_ ?_).trans ?_
  · simp [Fin.forall_fin_two, gammaMeasure_pos, flat_pos]
  · norm_num [Fin.forall_fin_two, Finset.sum_filter, Fin.sum_univ_two]
  · intro j _
    fin_cases j
    · exact ⟨0, by norm_num [Finset.sum_filter, Fin.sum_univ_two],
        integrable_exp_gammaMeasure one_half_pos one_pos one_pos⟩
    · exact ⟨-1, by norm_num [Finset.sum_filter, Fin.sum_univ_two],
        integrable_flat (by norm_num)⟩
  · simp only [Fin.prod_univ_two, Finset.prod_const_one, one_mul, id, Finset.sum_filter,
      Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    norm_num [-one_div, caputoDeriv_gamma_three_halves, caputoDeriv_flat]
    field_simp
    norm_num

/-- Under the prior with the density $\theta^{-9/2}$ at $\theta > 1$ and the likelihood
$\theta^{1/2}$, which has $c = 1$, $a = 1/2$ and $b = 0$, the second moment of the posterior is 3.
It is the ratio of $D^{5/2} M(0) = 1$ and $D^{1/2} M(0) = 1/3$. The moment-generating function of
the prior is infinite at every $t > 0$. -/
theorem posterior_second_moment_heavyTail_half :
    ∫ θ, θ ^ (2 : ℝ) ∂posterior heavyTail (realKernel 1 (1 / 2) 0) = 3 := by
  have h₀ := integrable_exp_heavyTail
  have h₁ := integrable_rpow_heavyTail (p := 1 / 2) (by norm_num)
  have h₂ := integrable_rpow_heavyTail (p := 1 / 2 + 2) (by norm_num)
  have ha (n : ℕ) : (1 / 2 : ℝ) ≠ n := by intro h; field_simp at h; norm_cast at h; lia
  have hq (n : ℕ) : (1 / 2 + 2 : ℝ) ≠ n := by intro h; field_simp at h; norm_cast at h; lia
  rw [integral_rpow_posterior_boundary heavyTail_pos one_pos h₀ h₁ h₂ ha hq,
    caputoDeriv_priorMgf_boundary heavyTail_pos h₀ h₂ hq,
    caputoDeriv_priorMgf_boundary heavyTail_pos h₀ h₁ ha,
    integral_rpow_heavyTail (by norm_num), integral_rpow_heavyTail (by norm_num)]
  norm_num

end Jumufraktiv.Example
