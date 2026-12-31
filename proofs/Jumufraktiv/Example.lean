import Jumufraktiv.Marginal
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic

/-!
# An example with numbers

The conditions of the results hold together for a prior and data that are easy to compute by hand.
The prior is the flat one on the positive numbers. It has infinite mass, and its moment-generating
function is `-1/t` for `t < 0`.
-/

namespace Jumufraktiv.Example

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

/-- The flat prior on the positive numbers, $\mu(d\theta) = d\theta$ for $\theta > 0$. -/
noncomputable def flat : Measure ℝ := volume.restrict (Ioi 0)

theorem flat_pos : ∀ᵐ θ ∂flat, 0 < θ := ae_restrict_mem measurableSet_Ioi

theorem integral_flat (n : ℕ) {b : ℝ} (hb : 0 < b) :
    ∫ θ, θ ^ n * exp (-b * θ) ∂flat = n ! / b ^ (n + 1) := by
  have h := integral_rpow_mul_exp_neg_mul_Ioi (a := n + 1) (r := b) (by positivity) hb
  simp only [add_sub_cancel_right, rpow_natCast, Gamma_nat_eq_factorial, ← neg_mul] at h
  rw [flat, h, ← Nat.cast_succ, rpow_natCast, one_div, inv_pow, inv_mul_eq_div]

theorem integrable_flat {t : ℝ} (ht : t < 0) : Integrable (fun θ => exp (t * θ)) flat :=
  integrableOn_exp_mul_Ioi ht 0

/-- Under the flat prior, $M^{(n)}(-b) = n! / b^{n+1}$ for every $b > 0$. -/
theorem iteratedDeriv_flat (n : ℕ) {b : ℝ} (hb : 0 < b) :
    iteratedDeriv n (priorMgf flat) (-b) = n ! / b ^ (n + 1) := by
  rw [iteratedDeriv_priorMgf flat_pos (integrable_flat (t := -(b / 2)) (by linarith)) (by linarith),
    integral_flat n hb]

/-- The counts 2 and 3 with exposures 1 and 2 have the evidence 80/729 under the flat prior. -/
theorem evidence_flat :
    ∫ θ, ∏ i : Fin 2, (poissonMeasure (![1, 2] i * θ.toNNReal)).real {![2, 3] i} ∂flat
      = 80 / 729 := by
  rw [integral_prod_poisson flat_pos (integrable_flat (t := -1) (by norm_num)) _ _ _
    (by simp [Fin.sum_univ_two])]
  have h := iteratedDeriv_flat 5 (b := 3) (by norm_num)
  norm_num [Fin.sum_univ_two, Fin.prod_univ_two, Nat.factorial] at h ⊢
  rw [h]
  norm_num

end Jumufraktiv.Example
