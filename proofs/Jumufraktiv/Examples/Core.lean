import Jumufraktiv.Groups
import Jumufraktiv.Priors.BetaPrime
import Jumufraktiv.Priors.Gamma

/-!
# Examples with numbers

Each example applies a general result to numbers, so the conditions of the result can hold together.
The priors are the flat prior, which is improper, gamma distributions, a heavy-tailed prior and a
beta-prime distribution.
-/

namespace Jumufraktiv.Example

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

/-- The flat prior on the positive numbers, $\mu(d\theta) = d\theta$ for $\theta > 0$. -/
noncomputable def flat : Measure ℝ := volume.restrict (Ioi 0)

instance : SigmaFinite flat := by unfold flat; infer_instance

theorem flat_pos : ∀ᵐ θ ∂flat, 0 < θ := ae_restrict_mem measurableSet_Ioi

theorem integrable_exp_flat {t : ℝ} (ht : t < 0) : Integrable (fun θ => exp (t * θ)) flat :=
  integrableOn_exp_mul_Ioi ht 0

/-- Under the flat prior, $D^a M(-b) = \Gamma(a + 1) / b^{a+1}$ for every $b > 0$ and every real
$a > -1$. -/
theorem caputoDeriv_flat {a b : ℝ} (ha : 0 < a + 1) (hb : 0 < b) :
    caputoDeriv a (priorMgf flat) (-b) = Gamma (a + 1) / b ^ (a + 1) := by
  have h := integral_rpow_mul_exp_neg_mul_Ioi ha hb
  simp only [add_sub_cancel_right, ← neg_mul, one_div, inv_rpow hb.le] at h
  rw [caputoDeriv_priorMgf flat_pos (integrable_exp_flat (by linarith)), flat, h,
    inv_mul_eq_div]

theorem caputoDeriv_flat_natCast (n : ℕ) {b : ℝ} (hb : 0 < b) :
    caputoDeriv n (priorMgf flat) (-b) = n ! / b ^ (n + 1) := by
  rw [caputoDeriv_flat n.cast_add_one_pos hb, Gamma_nat_eq_factorial, ← Nat.cast_succ, rpow_natCast]

/-- The counts 2 and 3 with exposures 1 and 2 have the evidence 80/729 under the flat prior. -/
theorem evidence_flat :
    ∫ θ, ∏ i : Fin 2, (poissonMeasure (![1, 2] i * θ.toNNReal)).real {![2, 3] i} ∂flat
      = 80 / 729 := by
  have h := caputoDeriv_flat_natCast 5 (b := 3) (by norm_num)
  rw [integral_prod_poisson flat_pos _ _ _ (integrable_exp_flat (by norm_num [Fin.sum_univ_two]))]
  norm_num [Fin.sum_univ_two, Fin.prod_univ_two, Nat.factorial] at h ⊢
  rw [h]
  norm_num

/-- The moment-generating function of the posterior of this example is $(3/2)^6 = 729/64$ at
$r = 1$. -/
theorem posterior_mgf_flat :
    priorMgf (posterior flat
        (fun θ => ∏ i : Fin 2, (poissonMeasure (![1, 2] i * θ.toNNReal)).real {![2, 3] i})) 1
      = 729 / 64 := by
  have h := caputoDeriv_flat_natCast 5 (b := 3) (by norm_num)
  have h' := caputoDeriv_flat_natCast 5 (b := 2) (by norm_num)
  rw [posterior_prod_poisson flat_pos, priorMgf_posterior flat_pos
    (by simp [Fin.prod_univ_two, Nat.factorial]) _
    (integrable_exp_flat (by norm_num [Fin.sum_univ_two]))
    (integrable_exp_flat (by norm_num [Fin.sum_univ_two]))]
  norm_num [Fin.sum_univ_two, Nat.factorial] at h h' ⊢
  norm_num [h, h']

/-- The same counts and exposures under the gamma prior with shape 2 and rate 3 give the gamma
distribution with shape 7 and rate 6 as the posterior. -/
theorem posterior_gamma :
    posterior (gammaMeasure 2 3)
        (fun θ => ∏ i : Fin 2, (poissonMeasure (![1, 2] i * θ.toNNReal)).real {![2, 3] i})
      = gammaMeasure 7 6 := by
  rw [posterior_prod_poisson_gammaMeasure (by norm_num) (by norm_num) _ _ _
    (by simp [Fin.forall_fin_two])]
  norm_num [Fin.sum_univ_two]

theorem Gamma_three_halves : Gamma (3 / 2) = √π / 2 := by
  rw [show (3 / 2 : ℝ) = 1 / 2 + 1 by norm_num, Gamma_add_one (by norm_num), Gamma_one_half_eq]
  ring

theorem Gamma_five_halves : Gamma (5 / 2) = 3 * √π / 4 := by
  rw [show (5 / 2 : ℝ) = 3 / 2 + 1 by norm_num, Gamma_add_one (by norm_num), Gamma_three_halves]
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
  rw [caputoDeriv_gammaMeasure (by norm_num) one_pos (by norm_num) (by norm_num),
    Gamma_one_half_eq, show (1 / 2 + 2 : ℝ) = 5 / 2 by norm_num, Gamma_five_halves, one_rpow,
    show (1 - -1 : ℝ) = 2 by norm_num, h]
  field

/-- Under the gamma prior with shape 1/2 and rate 1, the observations 1/2 and 1/2 from gamma
distributions with the shapes 1/2 and 1 have the evidence $\sqrt{2} / (4\pi)$. The order of the
derivative is 3/2. -/
theorem evidence_gammaLikelihood :
    ∫ θ, ∏ i : Fin 2, gammaPDFReal (![1 / 2, 1] i) θ (![1 / 2, 1 / 2] i) ∂gammaMeasure (1 / 2) 1
      = √2 / (4 * π) := by
  rw [integral_prod_gammaPDFReal gammaMeasure_pos _ _ _ (by simp [Fin.forall_fin_two])
    (integrable_exp_gammaMeasure (by norm_num) one_pos (by norm_num [Fin.sum_univ_two]))]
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
    integral_rpow_posterior gammaMeasure_pos hc _ _
      (integrable_exp_gammaMeasure (by norm_num) one_pos (by norm_num [Fin.sum_univ_two]))]
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    show (1 / 2 + 1 : ℝ) = 3 / 2 by norm_num, show (3 / 2 + 1 / 2 : ℝ) = 2 by norm_num,
    show (1 / 2 + 1 / 2 : ℝ) = 1 by norm_num, caputoDeriv_gamma_three_halves, caputoDeriv_gamma_two,
    sqrt_mul zero_le_two]
  have := mul_self_sqrt (zero_le_two (α := ℝ))
  field_simp
  linarith

/-- Two groups with one observation each. The first has the likelihood
$\theta_1^{3/2} e^{-\theta_1}$ and the gamma prior with shape 1/2 and rate 1. The second has the
likelihood $\theta_2^{1/2} e^{-4\theta_2}$ and the flat prior, which is improper. The evidence is
1/64. The factors of the groups are $1 / (4\sqrt{\pi})$ and $\sqrt{\pi} / 16$. -/
theorem evidence_groups :
    ∫ θ, ∏ i : Fin 2, kernel 1 (![3 / 2, 1 / 2] i) (![1, 4] i) (θ i)
      ∂Measure.pi (![gammaMeasure (1 / 2) 1, flat] : Fin 2 → Measure ℝ) = 1 / 64 := by
  have := isProbabilityMeasure_gammaMeasure one_half_pos one_pos
  have : ∀ j, SigmaFinite ((![gammaMeasure (1 / 2) 1, flat] : Fin 2 → Measure ℝ) j) :=
    Fin.forall_fin_two.2 ⟨inferInstanceAs (SigmaFinite (gammaMeasure (1 / 2) 1)),
      inferInstanceAs (SigmaFinite flat)⟩
  refine (integral_pi_prod_kernel ?_ Finset.univ id (fun _ => 1) _ _ ?_).trans ?_
  · simp [Fin.forall_fin_two, gammaMeasure_pos, flat_pos]
  · intro j _
    fin_cases j
    · exact integrable_exp_gammaMeasure one_half_pos one_pos
        (by norm_num [Finset.sum_filter, Fin.sum_univ_two])
    · exact integrable_exp_flat (by norm_num [Finset.sum_filter, Fin.sum_univ_two])
  · have h4 : (4 : ℝ) ^ (3 / 2 : ℝ) = 8 := by
      rw [show (4 : ℝ) = 2 ^ (2 : ℝ) by norm_num, ← rpow_mul zero_le_two]; norm_num
    have hf := caputoDeriv_flat (a := 1 / 2) (b := 4) (by norm_num) (by norm_num)
    rw [show (1 / 2 + 1 : ℝ) = 3 / 2 by norm_num, Gamma_three_halves, h4] at hf
    simp only [Fin.prod_univ_two, Finset.prod_const_one, one_mul, id, Finset.sum_filter,
      Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    norm_num [-one_div, caputoDeriv_gamma_three_halves, hf]
    field_simp
    norm_num

/-- A Poisson regression with three groups, one covariate and the coefficient $\log 2$. The counts 1
and 2 belong to the first group, with exposures 1 and 1 and covariates 1 and 0. The count 0 belongs
to the second group, with exposure 3 and covariate 1. The third group has no observations. The gamma
priors have shapes 2, 1 and 1/2 and rates 3, 2 and 1. The evidence is 1/144. The factors of the
groups are 1/36, 1/4 and 1. -/
theorem evidence_regression :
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
  have hpos : ∀ j, ∀ᵐ θ ∂(![gammaMeasure 2 3, gammaMeasure 1 2, gammaMeasure (1 / 2) 1] :
      Fin 3 → Measure ℝ) j, 0 < θ := by simp [Fin.forall_fin_succ, gammaMeasure_pos]
  rw [integral_pi_poisson_regression hpos _ _ _ _ _ _ fun j _ =>
    integrable_exp_of_nonpos (hpos j) (neg_nonpos.2 (by positivity))]
  simp only [Fin.prod_univ_three, Finset.prod_filter, Finset.sum_filter, Fin.sum_univ_three]
  norm_num [exp_log, caputoDeriv_gammaMeasure, caputoDeriv_zero, priorMgf_gammaMeasure, h, h']

/-- A heavy-tailed prior with the density $\theta^{-9/2}$ at $\theta > 1$ and no mass elsewhere. Its
moment-generating function is finite for $t \le 0$ only. -/
noncomputable def heavyTail : Measure ℝ :=
  (volume.restrict (Ioi 1)).withDensity fun θ => ENNReal.ofReal (θ ^ (-(9 / 2) : ℝ))

theorem heavyTail_pos : ∀ᵐ θ ∂heavyTail, 0 < θ :=
  (withDensity_absolutelyContinuous _ _).ae_le
    ((ae_restrict_mem measurableSet_Ioi).mono fun _ (h : 1 < _) => one_pos.trans h)

theorem rpow_heavyTail {p θ : ℝ} (hθ : θ ∈ Ioi 1) :
    (ENNReal.ofReal (θ ^ (-(9 / 2) : ℝ))).toReal • (θ ^ p * exp (-0 * θ))
      = θ ^ (-(9 / 2) + p : ℝ) := by
  have hθ' : 0 < θ := one_pos.trans hθ
  simp [ENNReal.toReal_ofReal (rpow_nonneg hθ'.le _), rpow_add hθ']

theorem integral_rpow_heavyTail {p : ℝ} (hp : p < 7 / 2) :
    ∫ θ, θ ^ p * exp (-0 * θ) ∂heavyTail = 1 / (7 / 2 - p) := by
  rw [heavyTail, integral_withDensity_eq_integral_toReal_smul (by fun_prop) (by simp),
    setIntegral_congr_fun measurableSet_Ioi fun θ => rpow_heavyTail,
    integral_Ioi_rpow_of_lt (by linarith) one_pos, one_rpow, ← neg_div_neg_eq]
  ring_nf

theorem integrable_rpow_heavyTail_iff {p : ℝ} :
    Integrable (fun θ => θ ^ p * exp (-0 * θ)) heavyTail ↔ p < 7 / 2 := by
  rw [heavyTail, integrable_withDensity_iff_integrable_smul' (by fun_prop) (by simp)]
  refine (integrableOn_congr_fun (fun θ => rpow_heavyTail) measurableSet_Ioi).trans ?_
  rw [integrableOn_Ioi_rpow_iff one_pos]
  constructor <;> intro h <;> linarith

theorem integrable_exp_heavyTail : Integrable (fun θ => exp (-0 * θ)) heavyTail := by
  simpa using (integrable_rpow_heavyTail_iff (p := 0)).2 (by norm_num)

/-- The moment-generating function of this heavy-tailed prior has three derivatives from the left at
0 and no fourth one. -/
theorem differentiableWithinAt_heavyTail_iff (n : ℕ) :
    DifferentiableWithinAt ℝ (iteratedDerivWithin n (priorMgf heavyTail) (Iic 0)) (Iic 0) 0
      ↔ n + 1 ≤ 3 := by
  have h := integrable_rpow_heavyTail_iff (p := (n + 1 : ℕ))
  simp only [rpow_natCast, neg_zero] at h
  rw [differentiableWithinAt_iteratedDerivWithin_priorMgf_iff heavyTail_pos
    (by simpa using integrable_exp_heavyTail), h, lt_div_iff₀ two_pos]
  norm_cast
  lia

/-- Under this heavy-tailed prior and the likelihood $\theta^a$, which has $c = 1$ and $b = 0$, the
posterior is a probability distribution exactly when $a < 7/2$. -/
theorem isProbabilityMeasure_heavyTail_iff (a : ℝ) :
    IsProbabilityMeasure (posterior heavyTail (kernel 1 a 0)) ↔ a < 7 / 2 := by
  have h0 : heavyTail ≠ 0 := fun h => by
    have := integral_rpow_heavyTail (p := 0) (by norm_num)
    norm_num [h] at this
  rw [isProbabilityMeasure_posterior_kernel_iff (heavyTail_pos.mono fun _ => le_of_lt)
    (measure_Ioi_ne_zero heavyTail_pos h0) one_pos, ← integrable_rpow_heavyTail_iff]
  unfold kernel
  simp

/-- Under this heavy-tailed prior and the likelihood $\theta$, which has $c = 1$, $a = 1$ and
$b = 0$, the posterior has the moment of order 3/2 equal to 5/2. It is the ratio of
$D^{5/2} M(0) = 1$ and $M'(0) = 2/5$, where $M'(0)$ is a derivative from the left. -/
theorem posterior_moment_heavyTail :
    ∫ θ, θ ^ (3 / 2 : ℝ) ∂posterior heavyTail (kernel 1 1 0) = 5 / 2 := by
  have h := integrable_exp_heavyTail
  rw [integral_rpow_posterior heavyTail_pos one_pos _ _ h,
    caputoDeriv_priorMgf heavyTail_pos h,
    caputoDeriv_priorMgf heavyTail_pos h, integral_rpow_heavyTail (by norm_num),
    integral_rpow_heavyTail (by norm_num)]
  norm_num

/-- The moment of order $q$ of this posterior is finite exactly when $q < 5/2$. -/
theorem integrable_posterior_heavyTail_iff (q : ℝ) :
    Integrable (fun θ => θ ^ q) (posterior heavyTail (kernel 1 1 0)) ↔ q < 5 / 2 := by
  have hev : Integrable (kernel 1 1 0) heavyTail := by
    unfold kernel
    simpa using (integrable_rpow_heavyTail_iff (p := 1)).2 (by norm_num)
  rw [integrable_rpow_posterior_iff heavyTail_pos one_pos hev, integrable_rpow_heavyTail_iff]
  constructor <;> intro h <;> linarith

/-- For the beta-prime prior with shapes 1/2 and 3/2 and scale 2,
$M''(-1) = \frac{6}{\sqrt{\pi}}\, U(5/2, 3/2, 2)$. -/
theorem caputoDeriv_betaPrime :
    caputoDeriv 2 (priorMgf (betaPrimeMeasure (1 / 2) (3 / 2) 2)) (-1)
      = 6 / √π * tricomiU (5 / 2) (3 / 2) 2 := by
  rw [caputoDeriv_betaPrimeMeasure (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)]
  norm_num [Gamma_three_halves, Gamma_five_halves, -one_div, Gamma_one_half_eq, Gamma_two]
  field_simp
  norm_num

/-- This beta-prime prior has the mean $M'(0) = 2$. -/
theorem caputoDeriv_betaPrime_zero :
    caputoDeriv 1 (priorMgf (betaPrimeMeasure (1 / 2) (3 / 2) 2)) 0 = 2 := by
  rw [caputoDeriv_betaPrimeMeasure_zero (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)]
  norm_num [Gamma_three_halves, -one_div, Gamma_one_half_eq]
  field_simp

end Jumufraktiv.Example
