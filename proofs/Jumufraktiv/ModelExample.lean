import Jumufraktiv.Example
import Jumufraktiv.Priors.BetaPrime
import Jumufraktiv.Priors.Gamma

/-!
# Examples with numbers for groups, posteriors and priors

Each example applies a general result to numbers, so the conditions of the result hold together for
these numbers. The examples use the Poisson regression with groups under gamma and under flat
priors, the mean and the moment-generating function of the posterior under the flat prior, the
posterior under a gamma prior, a moment of the posterior under a heavy-tailed prior at the last
point where the moment-generating function of the prior is finite, and a derivative for the
beta-prime prior.

These numbers also meet the conditions of two results that no example uses. The conditions of
`integral_pi_prod_kernel` are those of the regression under the flat priors. The conditions of
`priorMgf_posterior_boundary` for `t₀ = 0` and `a = 3` are the two finite integrals `h₀` and `h₃` in
the proof of `posterior_second_moment_heavyTail`, for any `b ≥ 0` and `r ≤ b`.
-/

namespace Jumufraktiv.Example

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

/-- A Poisson regression with three groups, one covariate and the coefficient $\log 2$. The counts 1
and 2 belong to the first group, with exposures 1 and 1 and covariates 1 and 0. The count 0 belongs
to the second group, with exposure 3 and covariate 1. The third group has no observations. The gamma
priors have shapes 2, 1 and 1/2 and rates 3, 2 and 1. The evidence is 1/144. The factors of the
groups are 1/36, 1/4 and 1. -/
theorem evidence_groups :
    ∫ θ, ∏ i : Fin 3, (poissonMeasure (![1, 1, 3] i
        * (exp (![![1], ![0], ![1]] i ⬝ᵥ (![log 2] : Fin 1 → ℝ))).toNNReal
        * (θ ((![0, 0, 1] : Fin 3 → Fin 3) i)).toNNReal)).real {![1, 2, 0] i}
      ∂Measure.pi
        (![gammaMeasure 2 3, gammaMeasure 1 2, gammaMeasure (1 / 2) 1] : Fin 3 → Measure ℝ)
      = 1 / 144 := by
  have (j : Fin 3) : IsProbabilityMeasure
      ((![gammaMeasure 2 3, gammaMeasure 1 2, gammaMeasure (1 / 2) 1] : Fin 3 → Measure ℝ) j) := by
    fin_cases j <;> exact isProbabilityMeasure_gammaMeasure (by norm_num) (by norm_num)
  have h : Gamma (2 + 3) = 24 := by
    rw [show (2 + 3 : ℝ) = (4 : ℕ) + 1 by norm_num, Gamma_nat_eq_factorial]
    norm_num [Nat.factorial]
  have h' : Gamma (1 / 2) ≠ 0 := (Gamma_pos_of_pos (by norm_num)).ne'
  rw [integral_pi_poisson_regression (by simp [Fin.forall_fin_succ, gammaMeasure_pos])]
  simp only [Fin.prod_univ_three, Finset.prod_filter, Finset.sum_filter, Fin.sum_univ_three]
  norm_num [exp_log, iteratedDeriv_gammaMeasure, priorMgf_gammaMeasure, h, h']

/-- The counts, exposures, covariates and coefficient of `evidence_groups` in two groups with flat
priors, which are improper. The evidence is 1/81. The factors of the groups are 2/27 and 1/6. -/
theorem evidence_groups_flat :
    ∫ θ, ∏ i : Fin 3, (poissonMeasure (![1, 1, 3] i
        * (exp (![![1], ![0], ![1]] i ⬝ᵥ (![log 2] : Fin 1 → ℝ))).toNNReal
        * (θ ((![0, 0, 1] : Fin 3 → Fin 2) i)).toNNReal)).real {![1, 2, 0] i}
      ∂Measure.pi (fun _ => flat)
      = 1 / 81 := by
  have : SigmaFinite flat := by unfold flat; infer_instance
  have h := iteratedDeriv_flat 3 (b := 3) (by norm_num)
  have h' := iteratedDeriv_flat 0 (b := 6) (by norm_num)
  rw [integral_pi_poisson_regression_of_sigmaFinite (fun _ => flat_pos)]
  · simp only [Fin.prod_univ_two, Fin.prod_univ_three, Finset.prod_filter, Finset.sum_filter,
      Fin.sum_univ_three]
    norm_num [exp_log, Nat.factorial] at h h' ⊢
    norm_num [h, h']
  · refine fun j _ => ⟨-1, ?_, integrable_flat (by norm_num)⟩
    fin_cases j <;> norm_num [Finset.sum_filter, Fin.sum_univ_three, exp_log]

/-- The counts 2 and 3 with exposures 1 and 2 give the posterior mean 2 under the flat prior, which
is improper. -/
theorem posterior_mean_flat :
    ∫ θ, θ ∂posterior flat
        (fun θ => ∏ i : Fin 2, (poissonMeasure (![1, 2] i * θ.toNNReal)).real {![2, 3] i})
      = 2 := by
  rw [← integral_congr_ae (.of_forall pow_one), posterior_prod_poisson flat_pos,
    integral_pow_posterior flat_pos
    (integrable_flat (t := -1) (by norm_num)) (by simp [Fin.prod_univ_two, Nat.factorial]) _ _
    (by simp [Fin.sum_univ_two])]
  have h (n : ℕ) := iteratedDeriv_flat n (b := 3) (by norm_num)
  norm_num [Fin.sum_univ_two, h, Nat.factorial]

/-- The moment-generating function of the same posterior is $(3/2)^6 = 729/64$ at $r = 1$. -/
theorem posterior_mgf_flat :
    priorMgf (posterior flat
        (fun θ => ∏ i : Fin 2, (poissonMeasure (![1, 2] i * θ.toNNReal)).real {![2, 3] i})) 1
      = 729 / 64 := by
  rw [posterior_prod_poisson flat_pos, priorMgf_posterior flat_pos
    (integrable_flat (t := -1) (by norm_num)) (by simp [Fin.prod_univ_two, Nat.factorial]) _
    (by simp [Fin.sum_univ_two]) (by simp [Fin.sum_univ_two])]
  have h := iteratedDeriv_flat 5 (b := 3) (by norm_num)
  have h' := iteratedDeriv_flat 5 (b := 2) (by norm_num)
  norm_num [Fin.sum_univ_two, h, h', Nat.factorial]

/-- The same counts and exposures under the gamma prior with shape 2 and rate 3 give the gamma
distribution with shape 7 and rate 6 as the posterior. -/
theorem posterior_gamma :
    posterior (gammaMeasure 2 3)
        (fun θ => ∏ i : Fin 2, (poissonMeasure (![1, 2] i * θ.toNNReal)).real {![2, 3] i})
      = gammaMeasure 7 6 := by
  rw [posterior_prod_poisson_gammaMeasure (by norm_num) (by norm_num) _ _ _
    (by simp [Fin.forall_fin_two])]
  norm_num [Fin.sum_univ_two]

/-- A heavy-tailed prior with the density $\theta^{-9/2}$ at $\theta > 1$ and no mass elsewhere. -/
noncomputable def heavyTail : Measure ℝ :=
  (volume.restrict (Ioi 1)).withDensity fun θ => ENNReal.ofReal (θ ^ (-(9 / 2) : ℝ))

theorem heavyTail_pos : ∀ᵐ θ ∂heavyTail, 0 < θ :=
  (withDensity_absolutelyContinuous _ _).ae_le
    ((ae_restrict_mem measurableSet_Ioi).mono fun _ (h : 1 < _) => one_pos.trans h)

theorem integral_rpow_heavyTail {p : ℝ} (hp : p < 7 / 2) :
    ∫ θ, θ ^ p * exp (-0 * θ) ∂heavyTail = 1 / (7 / 2 - p) := by
  have h : ∫ θ : ℝ in Ioi 1, θ ^ (-(9 / 2) + p : ℝ) = 1 / (7 / 2 - p) := by
    rw [integral_Ioi_rpow_of_lt (by linarith) one_pos, one_rpow, ← neg_div_neg_eq]
    ring_nf
  rw [heavyTail, integral_withDensity_eq_integral_toReal_smul (by fun_prop) (by simp), ← h]
  refine setIntegral_congr_fun measurableSet_Ioi fun θ (hθ : 1 < θ) => ?_
  have hθ' : 0 < θ := one_pos.trans hθ
  simp [ENNReal.toReal_ofReal (rpow_nonneg hθ'.le _), rpow_add hθ']

theorem integrable_rpow_heavyTail {p : ℝ} (hp : p < 7 / 2) :
    Integrable (fun θ => θ ^ p * exp (-0 * θ)) heavyTail := by
  refine .of_integral_ne_zero ?_
  rw [integral_rpow_heavyTail hp]
  exact (one_div_pos.2 (sub_pos.2 hp)).ne'

theorem integrable_exp_heavyTail : Integrable (fun θ => exp (-0 * θ)) heavyTail := by
  simpa using integrable_rpow_heavyTail (p := 0) (by norm_num)

/-- Under the prior with the density $\theta^{-9/2}$ at $\theta > 1$ and the likelihood $\theta$,
which has $c = 1$, $a = 1$ and $b = 0$, the second moment of the posterior is 5. The
moment-generating function of the prior is infinite at every $t > 0$, so its derivatives at 0 are
derivatives from the left. -/
theorem posterior_second_moment_heavyTail :
    ∫ θ, θ ^ 2 ∂posterior heavyTail (kernel 1 1 0) = 5 := by
  have h₀ := integrable_exp_heavyTail
  have h₁ := integrable_rpow_heavyTail (p := (1 : ℕ)) (by norm_num)
  have h₃ := integrable_rpow_heavyTail (p := (3 : ℕ)) (by norm_num)
  have e₁ := integral_rpow_heavyTail (p := (1 : ℕ)) (by norm_num)
  have e₃ := integral_rpow_heavyTail (p := (3 : ℕ)) (by norm_num)
  simp only [rpow_natCast] at h₁ h₃ e₁ e₃
  rw [integral_pow_posterior_boundary heavyTail_pos one_pos 1 2 h₀ h₃,
    iteratedDerivWithin_priorMgf heavyTail_pos h₀ h₃ le_rfl,
    iteratedDerivWithin_priorMgf heavyTail_pos h₀ h₁ le_rfl, e₁, e₃]
  norm_num

theorem Gamma_three_halves : Gamma (3 / 2) = √π / 2 := by
  rw [show (3 / 2 : ℝ) = 1 / 2 + 1 by norm_num, Gamma_add_one (by norm_num), Gamma_one_half_eq]
  ring

theorem Gamma_five_halves : Gamma (5 / 2) = 3 * √π / 4 := by
  rw [show (5 / 2 : ℝ) = 3 / 2 + 1 by norm_num, Gamma_add_one (by norm_num), Gamma_three_halves]
  ring

/-- For the beta-prime prior with shapes 1/2 and 3/2 and scale 2,
$M''(-1) = \frac{6}{\sqrt{\pi}}\, U(5/2, 3/2, 2)$. -/
theorem iteratedDeriv_betaPrime :
    iteratedDeriv 2 (priorMgf (betaPrimeMeasure (1 / 2) (3 / 2) 2)) (-1)
      = 6 / √π * tricomiU (5 / 2) (3 / 2) 2 := by
  rw [iteratedDeriv_betaPrimeMeasure (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  norm_num [Gamma_three_halves, Gamma_five_halves, -one_div, Gamma_one_half_eq, Gamma_two]
  field_simp
  norm_num

end Jumufraktiv.Example
