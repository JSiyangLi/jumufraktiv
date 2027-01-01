import Jumufraktiv.Priors.Density
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# Power-law priors

A power-law prior has the density `C * θ ^ (p - 1)` on an interval of positive numbers, with a real
exponent `p`. Six priors of the package are of this type: Pareto, heaviside, power, truncated
log-uniform, uniform and the broken power law, which has one power law on each side of its break.
The derivatives of their moment-generating functions are values of the upper incomplete gamma
function at `t < 0`. At `t = 0` they are moments, which are powers of the limits of the interval.

Mathlib does not have the upper incomplete gamma function, so it is defined here by its integral.
-/

namespace Jumufraktiv

open MeasureTheory Set Real

variable {C p ℓ u s t a : ℝ}

/-- The upper incomplete gamma function $\Gamma(a, z) = \int_z^\infty x^{a-1}\, e^{-x}\, dx$ for
$z > 0$ and every real $a$, and for $z = 0$ and $a > 0$. The exponential integral is
$E_n(z) = z^{n-1}\, \Gamma(1 - n, z)$. The proofs do not cover the link to the
functions of SciPy. -/
noncomputable def upperGamma (a z : ℝ) : ℝ := ∫ x in Ioi z, x ^ (a - 1) * exp (-x)

/-- $\Gamma(a, 0) = \Gamma(a)$ for $a > 0$. -/
theorem upperGamma_zero (ha : 0 < a) : upperGamma a 0 = Gamma a := by
  rw [upperGamma, Gamma_eq_integral ha]
  simp only [mul_comm]

/-- $\Gamma(1, z) = e^{-z}$. -/
theorem upperGamma_one (z : ℝ) : upperGamma 1 z = exp (-z) := by
  simpa [upperGamma] using integral_exp_neg_Ioi z

theorem integrableOn_Ioi_rpow_mul_exp (hs : 0 < s) (hℓ : 0 ≤ ℓ) (h : 0 < ℓ ∨ 0 < p) :
    IntegrableOn (fun θ => θ ^ (p - 1) * exp (-(s * θ))) (Ioi ℓ) := by
  obtain h | h := h.symm
  · exact (integrableOn_rpow_mul_exp h hs).mono_set (Ioi_subset_Ioi hℓ)
  obtain ⟨m, hm⟩ := exists_nat_gt (-p)
  refine (((integrableOn_rpow_mul_exp (a := p + m) (by linarith) hs).mono_set
    (Ioi_subset_Ioi hℓ)).const_mul (ℓ ^ m)⁻¹).mono'
      (Measurable.aestronglyMeasurable (by fun_prop)) ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with θ (hθ : ℓ < θ)
  have hθ0 := h.trans hθ
  rw [norm_of_nonneg (by positivity), show p + m - 1 = p - 1 + m by ring, rpow_add_natCast hθ0.ne',
    ← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (exp_pos _).le
  rw [mul_left_comm]
  refine le_mul_of_one_le_right (by positivity) ?_
  rw [← div_eq_inv_mul, one_le_div (by positivity)]
  gcongr

/-- The integral that defines $\Gamma(a, z)$ is finite for $z > 0$ and every real $a$. -/
theorem integrableOn_upperGamma {z : ℝ} (hz : 0 < z) (a : ℝ) :
    IntegrableOn (fun x => x ^ (a - 1) * exp (-x)) (Ioi z) := by
  simpa using integrableOn_Ioi_rpow_mul_exp (p := a) one_pos hz.le (.inl hz)

/-- The integral of a power law times an exponential above a limit $\ell \ge 0$ is
$\int_\ell^\infty \theta^{p-1} e^{-s\theta}\, d\theta = s^{-p}\, \Gamma(p, s\ell)$ for $s > 0$. -/
theorem integral_Ioi_rpow_mul_exp (hs : 0 < s) (hℓ : 0 ≤ ℓ) (p : ℝ) :
    ∫ θ in Ioi ℓ, θ ^ (p - 1) * exp (-(s * θ)) = s ^ (-p) * upperGamma p (s * ℓ) := by
  have h : ∫ θ in Ioi ℓ, (s * θ) ^ (p - 1) * exp (-(s * θ))
      = s ^ (p - 1) * ∫ θ in Ioi ℓ, θ ^ (p - 1) * exp (-(s * θ)) := by
    rw [← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ioi fun θ (hθ : ℓ < θ) => ?_
    rw [mul_rpow hs.le (hℓ.trans hθ.le), mul_assoc]
  rw [integral_comp_mul_left_Ioi (fun x => x ^ (p - 1) * exp (-x)) ℓ hs, smul_eq_mul,
    ← upperGamma, rpow_sub_one hs.ne'] at h
  rw [rpow_neg hs.le]
  have := (rpow_pos_of_pos hs p).ne'
  field_simp at h ⊢
  linarith

theorem integral_Ioc_rpow_mul_exp (hs : 0 < s) (hℓ : 0 ≤ ℓ) (hu : ℓ ≤ u) (h : 0 < ℓ ∨ 0 < p) :
    ∫ θ in Ioc ℓ u, θ ^ (p - 1) * exp (-(s * θ))
      = s ^ (-p) * (upperGamma p (s * ℓ) - upperGamma p (s * u)) := by
  rw [← intervalIntegral.integral_of_le hu, ← intervalIntegral.integral_Ioi_sub_Ioi
    (integrableOn_Ioi_rpow_mul_exp hs hℓ h) hu, integral_Ioi_rpow_mul_exp hs hℓ,
    integral_Ioi_rpow_mul_exp hs (hℓ.trans hu), mul_sub]

theorem integrableOn_Ioc_rpow (h : 0 < ℓ ∨ 0 < p) (u : ℝ) :
    IntegrableOn (fun θ => θ ^ (p - 1)) (Ioc ℓ u) := by
  obtain h | h := h
  · refine (ContinuousOn.integrableOn_Icc fun θ hθ => ?_).mono_set Ioc_subset_Icc_self
    exact (continuousAt_rpow_const _ _ (.inl (h.trans_le hθ.1).ne')).continuousWithinAt
  · obtain hu | hu := le_or_gt ℓ u
    · exact (intervalIntegrable_iff_integrableOn_Ioc_of_le hu).1
        (intervalIntegral.intervalIntegrable_rpow' (by linarith))
    · simp [Ioc_eq_empty_of_le hu.le]

theorem integrableOn_Ioc_rpow_mul_exp (h : 0 < ℓ ∨ 0 < p) (u t : ℝ) :
    IntegrableOn (fun θ => θ ^ (p - 1) * exp (t * θ)) (Ioc ℓ u) :=
  (integrableOn_Ioc_rpow h u).mul_continuousOn_of_subset (K := Icc ℓ u) (by fun_prop)
    measurableSet_Ioc isCompact_Icc Ioc_subset_Icc_self

theorem integral_Ioc_rpow (hu : ℓ ≤ u) (h : 0 < p ∨ p ≠ 0 ∧ 0 < ℓ) :
    ∫ θ in Ioc ℓ u, θ ^ (p - 1) = (u ^ p - ℓ ^ p) / p := by
  rw [← intervalIntegral.integral_of_le hu, integral_rpow, sub_add_cancel]
  refine h.imp (fun h => by linarith) fun h => ⟨fun h' => h.1 (by linarith), fun h' => ?_⟩
  rw [uIcc_of_le hu] at h'
  exact h'.1.not_gt h.2

theorem integral_Ioi_rpow (hℓ : 0 < ℓ) (hp : p < 0) :
    ∫ θ in Ioi ℓ, θ ^ (p - 1) = -ℓ ^ p / p := by
  rw [integral_Ioi_rpow_of_lt (by linarith) hℓ, sub_add_cancel]

/-- The power-law prior with the density $C\, \theta^{p-1}$ for $\theta$ in the set $S$, which is an
interval of positive numbers in every use. -/
noncomputable def powerLawMeasure (C p : ℝ) (S : Set ℝ) : Measure ℝ :=
  densityMeasure S fun θ => C * θ ^ (p - 1)

theorem Ioc_subset_Ioi_zero (hℓ : 0 ≤ ℓ) : Ioc ℓ u ⊆ Ioi 0 := fun _ hθ => hℓ.trans_lt hθ.1

section General

variable {S : Set ℝ}

theorem powerLawMeasure_pos (hS : MeasurableSet S) (h0 : S ⊆ Ioi 0) :
    ∀ᵐ θ ∂powerLawMeasure C p S, 0 < θ :=
  densityMeasure_pos hS h0

theorem powerLaw_nonneg (hC : 0 ≤ C) (h0 : S ⊆ Ioi 0) (p : ℝ) : ∀ θ ∈ S, 0 ≤ C * θ ^ (p - 1) :=
  fun _ hθ => mul_nonneg hC (rpow_nonneg (h0 hθ).le _)

theorem integrable_powerLawMeasure_iff (hC : 0 < C) (hS : MeasurableSet S) (h0 : S ⊆ Ioi 0)
    (q t : ℝ) : Integrable (fun θ => θ ^ q * exp (t * θ)) (powerLawMeasure C p S)
      ↔ IntegrableOn (fun θ => θ ^ (p + q - 1) * exp (t * θ)) S := by
  rw [powerLawMeasure, integrable_densityMeasure_iff hS (by fun_prop) (powerLaw_nonneg hC.le h0 p)]
  refine (integrableOn_congr_fun (fun θ hθ => ?_) hS).trans
    (integrable_const_mul_iff hC.ne'.isUnit _)
  simp only [show p + q - 1 = p - 1 + q by ring, rpow_add (h0 hθ)]
  ring

theorem caputoDeriv_powerLawMeasure (hC : 0 < C) (hS : MeasurableSet S) (h0 : S ⊆ Ioi 0)
    (hint : IntegrableOn (fun θ => θ ^ (p - 1) * exp (t * θ)) S) (a : ℝ) :
    caputoDeriv a (priorMgf (powerLawMeasure C p S)) t
      = C * ∫ θ in S, θ ^ (p + a - 1) * exp (t * θ) := by
  have h := (hint.const_mul C).congr (.of_forall fun θ => (mul_assoc C _ _).symm)
  rw [powerLawMeasure, caputoDeriv_densityMeasure hS h0 (by fun_prop)
    (powerLaw_nonneg hC.le h0 p) h, ← integral_const_mul]
  refine setIntegral_congr_fun hS fun θ hθ => ?_
  simp only [show p + a - 1 = p - 1 + a by ring, rpow_add (h0 hθ)]
  ring

theorem isProbabilityMeasure_powerLawMeasure (hC : 0 ≤ C) (hS : MeasurableSet S) (h0 : S ⊆ Ioi 0)
    (h1 : C * ∫ θ in S, θ ^ (p - 1) = 1) : IsProbabilityMeasure (powerLawMeasure C p S) :=
  isProbabilityMeasure_densityMeasure hS (powerLaw_nonneg hC h0 p) (by rwa [integral_const_mul])

end General

/-- When a power-law prior without an upper limit is improper. Let the density be
$C\, \theta^{p-1}$ on $\theta > \ell$ with $C > 0$ and $\ell \ge 0$. The total mass is infinite
exactly when $\ell = 0$ or $p \ge 0$. -/
theorem powerLawMeasure_Ioi_univ_eq_top_iff (hC : 0 < C) (hℓ : 0 ≤ ℓ) :
    powerLawMeasure C p (Ioi ℓ) univ = ⊤ ↔ ℓ = 0 ∨ 0 ≤ p := by
  rw [powerLawMeasure, densityMeasure_univ_eq_top_iff measurableSet_Ioi (by fun_prop)
    (powerLaw_nonneg hC.le (Ioi_subset_Ioi hℓ) p), IntegrableOn,
    integrable_const_mul_iff hC.ne'.isUnit, ← IntegrableOn]
  obtain rfl | hℓ := hℓ.eq_or_lt
  · simpa using not_integrableOn_Ioi_rpow (p - 1)
  · simp [integrableOn_Ioi_rpow_iff hℓ, hℓ.ne']

theorem not_integrableOn_Ioi_rpow_mul_exp (ht : 0 < t) (hℓ : 0 ≤ ℓ) (p : ℝ) :
    ¬ IntegrableOn (fun θ => θ ^ (p - 1) * exp (t * θ)) (Ioi ℓ) := by
  intro h
  obtain ⟨m, hm⟩ := exists_nat_gt (-p)
  refine not_integrableOn_Ioi_rpow_of_neg_one_le (a := ℓ) (s := p + m - 1) (by linarith)
    ((h.const_mul (m.factorial / t ^ m)).mono' (Measurable.aestronglyMeasurable (by fun_prop)) ?_)
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with θ (hθ : ℓ < θ)
  have hθ0 := hℓ.trans_lt hθ
  have h1 := pow_div_factorial_le_exp (t * θ) (by positivity) m
  rw [norm_of_nonneg (by positivity), show p + m - 1 = p - 1 + m by ring, rpow_add_natCast hθ0.ne',
    mul_left_comm]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  refine le_of_eq_of_le ?_ (mul_le_mul_of_nonneg_left h1 (by positivity))
  rw [mul_pow]
  field_simp

/-- Where the moment-generating function of a power-law prior without an upper limit is finite. Let
the density be $C\, \theta^{p-1}$ on $\theta > \ell$ with $C > 0$, where either $\ell > 0$ and
$p$ is any real number, or $\ell = 0$ and $p > 0$. Then $M(t)$ is finite for $t < 0$, and at $t = 0$
exactly when $p < 0$. It is infinite for $t > 0$. -/
theorem integrable_exp_powerLawMeasure_Ioi_iff (hC : 0 < C) (hℓ : 0 ≤ ℓ) (h : 0 < ℓ ∨ 0 < p) :
    Integrable (fun θ => exp (t * θ)) (powerLawMeasure C p (Ioi ℓ)) ↔ t < 0 ∨ t = 0 ∧ p < 0 := by
  have h0 := integrable_powerLawMeasure_iff (p := p) hC measurableSet_Ioi (Ioi_subset_Ioi hℓ) 0 t
  simp only [rpow_zero, one_mul, add_zero] at h0
  rw [h0]
  obtain ht | rfl | ht := lt_trichotomy t 0
  · simpa [ht] using integrableOn_Ioi_rpow_mul_exp (p := p) (neg_pos.2 ht) hℓ h
  · simp only [zero_mul, exp_zero, mul_one, lt_self_iff_false, true_and, false_or]
    refine ⟨fun h1 => ?_, fun hp => integrableOn_Ioi_rpow_of_lt (by linarith) (h.resolve_right
      hp.not_gt)⟩
    by_contra! hp
    exact not_integrableOn_Ioi_rpow_of_neg_one_le (by linarith) h1
  · simpa [ht.not_gt, ht.ne'] using not_integrableOn_Ioi_rpow_mul_exp ht hℓ p

/-- The derivatives of a power-law prior without an upper limit. Let the density be
$C\, \theta^{p-1}$ on $\theta > \ell$ with $C > 0$, where either $\ell > 0$ and $p$ is any real
number, or $\ell = 0$ and $p > 0$. Then, for every $t < 0$ and every real $a$,
$D^a M(t) = C\, (-t)^{-(p+a)}\, \Gamma(p + a, -t\ell)$. The prior may be improper. For $\ell = 0$
and $a \le -p$ the integrals on both sides are infinite, and Lean gives both sides the value 0. -/
theorem caputoDeriv_powerLawMeasure_Ioi (hC : 0 < C) (hℓ : 0 ≤ ℓ) (h : 0 < ℓ ∨ 0 < p) (ht : t < 0)
    (a : ℝ) : caputoDeriv a (priorMgf (powerLawMeasure C p (Ioi ℓ))) t
      = C * ((-t) ^ (-(p + a)) * upperGamma (p + a) (-t * ℓ)) := by
  have ht' := neg_pos.2 ht
  have h1 := integral_Ioi_rpow_mul_exp ht' hℓ (p + a)
  have h2 := integrableOn_Ioi_rpow_mul_exp ht' hℓ h
  simp only [neg_mul, neg_neg] at h1 h2
  rw [caputoDeriv_powerLawMeasure hC measurableSet_Ioi (Ioi_subset_Ioi hℓ) h2, h1, neg_mul]

/-- The derivatives of a power-law prior with an upper limit. Let the density be $C\, \theta^{p-1}$
on $\ell < \theta \le u$ with $C > 0$, where either $\ell > 0$ and $p$ and $a$ are any real numbers,
or $\ell = 0$, $p > 0$ and $a > -p$. Then, for every $t < 0$, $D^a M(t)
= C\, (-t)^{-(p+a)}\, \big(\Gamma(p + a, -t\ell) - \Gamma(p + a, -tu)\big)$. -/
theorem caputoDeriv_powerLawMeasure_Ioc (hC : 0 < C) (hℓ : 0 ≤ ℓ) (hu : ℓ ≤ u)
    (h : 0 < ℓ ∨ 0 < p ∧ 0 < p + a) (ht : t < 0) :
    caputoDeriv a (priorMgf (powerLawMeasure C p (Ioc ℓ u))) t
      = C * ((-t) ^ (-(p + a)) * (upperGamma (p + a) (-t * ℓ) - upperGamma (p + a) (-t * u))) := by
  have h1 := integral_Ioc_rpow_mul_exp (p := p + a) (neg_pos.2 ht) hℓ hu
    (h.imp_right And.right)
  simp only [neg_mul, neg_neg] at h1
  rw [caputoDeriv_powerLawMeasure hC measurableSet_Ioc (Ioc_subset_Ioi_zero hℓ)
    (integrableOn_Ioc_rpow_mul_exp (h.imp_right And.left) u t), h1, neg_mul, neg_mul]

/-- The derivatives of a power-law prior with an upper limit as a power series, at every real $t$.
Let either $\ell > 0$, or $\ell = 0$ and $p > 0$. For every real $a > -p$,
$D^a M(t) = C \sum_{k=0}^\infty \frac{t^k}{k!}\, \frac{u^{p+a+k} - \ell^{p+a+k}}{p + a + k}$. Every
term is nonnegative for $t > 0$, where the incomplete gamma functions would have a negative
argument. At $t = 0$ only the term $k = 0$ is left, and it is the moment of order $a$. -/
theorem hasSum_caputoDeriv_powerLawMeasure_Ioc (hC : 0 < C) (hℓ : 0 ≤ ℓ) (hu : ℓ ≤ u)
    (h : 0 < ℓ ∨ 0 < p) (hpa : 0 < p + a) (t : ℝ) :
    HasSum (fun k : ℕ => C * (t ^ k / k.factorial
        * ((u ^ (p + a + k) - ℓ ^ (p + a + k)) / (p + a + k))))
      (caputoDeriv a (priorMgf (powerLawMeasure C p (Ioc ℓ u))) t) := by
  rw [caputoDeriv_powerLawMeasure hC measurableSet_Ioc (Ioc_subset_Ioi_zero hℓ)
    (integrableOn_Ioc_rpow_mul_exp h u t)]
  refine HasSum.mul_left C ?_
  have hterm (k : ℕ) (θ : ℝ) (hθ : θ ∈ Ioc ℓ u) : θ ^ (p + a - 1) * ((t * θ) ^ k / k.factorial)
      = t ^ k / k.factorial * θ ^ (p + a + k - 1) := by
    rw [show p + a + k - 1 = p + a - 1 + k by ring,
      rpow_add_natCast (hℓ.trans_lt hθ.1).ne', mul_pow]
    ring
  have hint (k : ℕ) : ∫ θ in Ioc ℓ u, θ ^ (p + a - 1) * ((t * θ) ^ k / k.factorial)
      = t ^ k / k.factorial * ((u ^ (p + a + k) - ℓ ^ (p + a + k)) / (p + a + k)) := by
    rw [setIntegral_congr_fun measurableSet_Ioc (hterm k), integral_const_mul,
      integral_Ioc_rpow hu (.inl (by positivity))]
  simp only [← hint]
  have hi := integrableOn_Ioc_rpow (p := p + a) (ℓ := ℓ) (.inr hpa) u
  refine hasSum_integral_of_dominated_convergence
    (fun k θ => θ ^ (p + a - 1) * ((|t| * u) ^ k / k.factorial)) (fun k =>
      Measurable.aestronglyMeasurable (by fun_prop)) (fun k => ?_) ?_ ?_ ?_
  · filter_upwards [ae_restrict_mem measurableSet_Ioc] with θ hθ
    have hθ0 := hℓ.trans_lt hθ.1
    rw [norm_mul, norm_div, norm_pow, norm_mul, norm_of_nonneg (rpow_nonneg hθ0.le _),
      norm_of_nonneg hθ0.le, norm_eq_abs, norm_of_nonneg (by positivity : (0 : ℝ) ≤ k.factorial)]
    have := hθ.2
    gcongr
  · exact .of_forall fun θ => (summable_pow_div_factorial _).mul_left _
  · simp only [tsum_mul_left]
    exact hi.mul_const _
  · exact .of_forall fun θ => by
      simpa [exp_eq_exp_ℝ] using (NormedSpace.expSeries_div_hasSum_exp (t * θ)).mul_left _

/-! ### The Pareto prior -/

variable {α ξ : ℝ}

/-- The Pareto prior with shape $\alpha > 0$ and minimum $\xi > 0$. Its density is
$\alpha\, \xi^\alpha\, \theta^{-\alpha-1}$ for $\theta > \xi$. -/
noncomputable def paretoPrior (α ξ : ℝ) : Measure ℝ := powerLawMeasure (α * ξ ^ α) (-α) (Ioi ξ)

/-- The Pareto prior is a probability distribution for $\alpha > 0$ and $\xi > 0$. -/
theorem isProbabilityMeasure_paretoPrior (hα : 0 < α) (hξ : 0 < ξ) :
    IsProbabilityMeasure (paretoPrior α ξ) := by
  refine isProbabilityMeasure_powerLawMeasure (by positivity) measurableSet_Ioi
    (Ioi_subset_Ioi hξ.le) ?_
  rw [integral_Ioi_rpow hξ (by linarith), rpow_neg hξ.le]
  field_simp

/-- The derivative of real order $a$ of the moment-generating function of the Pareto prior with
shape $\alpha > 0$ and minimum $\xi > 0$ is, at every $t < 0$,
$D^a M(t) = \alpha\, \xi^\alpha\, (-t)^{\alpha-a}\, \Gamma(a - \alpha, -t\xi)$. -/
theorem caputoDeriv_paretoPrior (hα : 0 < α) (hξ : 0 < ξ) (ht : t < 0) (a : ℝ) :
    caputoDeriv a (priorMgf (paretoPrior α ξ)) t
      = α * ξ ^ α * (-t) ^ (α - a) * upperGamma (a - α) (-t * ξ) := by
  rw [paretoPrior, caputoDeriv_powerLawMeasure_Ioi (by positivity) hξ.le (.inl hξ) ht,
    show -(-α + a) = α - a by ring, show -α + a = a - α by ring, mul_assoc (α * ξ ^ α)]

/-- The moment-generating function of the Pareto prior is finite exactly for $t \le 0$. -/
theorem integrable_exp_paretoPrior_iff (hα : 0 < α) (hξ : 0 < ξ) :
    Integrable (fun θ => exp (t * θ)) (paretoPrior α ξ) ↔ t ≤ 0 := by
  rw [paretoPrior, integrable_exp_powerLawMeasure_Ioi_iff (by positivity) hξ.le (.inl hξ),
    le_iff_lt_or_eq, and_iff_left (by linarith)]

/-- The moment of real order $q$ of the Pareto prior is finite exactly when $q < \alpha$. -/
theorem integrable_rpow_paretoPrior_iff (hα : 0 < α) (hξ : 0 < ξ) (q : ℝ) :
    Integrable (fun θ => θ ^ q) (paretoPrior α ξ) ↔ q < α := by
  have h := integrable_powerLawMeasure_iff (C := α * ξ ^ α) (p := -α) (by positivity)
    measurableSet_Ioi (Ioi_subset_Ioi hξ.le) q 0
  simp only [zero_mul, exp_zero, mul_one] at h
  rw [paretoPrior, h, integrableOn_Ioi_rpow_iff hξ]
  constructor <;> intro h <;> linarith

/-- At $t = 0$ the derivative of real order $q < \alpha$ of the moment-generating function of the
Pareto prior with shape $\alpha > 0$ and minimum $\xi > 0$ is the moment
$E[\theta^q] = \alpha\, \xi^q / (\alpha - q)$. -/
theorem caputoDeriv_paretoPrior_zero (hα : 0 < α) (hξ : 0 < ξ) {q : ℝ} (hqα : q < α) :
    caputoDeriv q (priorMgf (paretoPrior α ξ)) 0 = α * ξ ^ q / (α - q) := by
  have h1 : IntegrableOn (fun θ : ℝ => θ ^ (-α - 1)) (Ioi ξ) :=
    integrableOn_Ioi_rpow_of_lt (by linarith) hξ
  rw [paretoPrior, caputoDeriv_powerLawMeasure (by positivity) measurableSet_Ioi
    (Ioi_subset_Ioi hξ.le) (by simpa using h1)]
  simp only [zero_mul, exp_zero, mul_one]
  have := (sub_pos.2 hqα).ne'
  have := (show -α + q < 0 by linarith).ne
  rw [integral_Ioi_rpow hξ (by linarith), rpow_add hξ, rpow_neg hξ.le,
    show -α + q = -(α - q) by ring]
  field_simp

/-! ### The improper priors: heaviside, power and truncated log-uniform -/

variable {k c : ℝ}

/-- The heaviside prior with threshold $k \ge 0$. Its density is 1 for $\theta > k$. -/
noncomputable def heavisidePrior (k : ℝ) : Measure ℝ := powerLawMeasure 1 1 (Ioi k)

/-- The power prior with the parameter $c > 0$. Its density is $\theta^{c-1}$ for $\theta > 0$. -/
noncomputable def powerPrior (c : ℝ) : Measure ℝ := powerLawMeasure 1 c (Ioi 0)

/-- The truncated log-uniform prior with lower limit $\ell > 0$. Its density is $1/\theta$ for
$\theta > \ell$. -/
noncomputable def logUniformPrior (ℓ : ℝ) : Measure ℝ := powerLawMeasure 1 0 (Ioi ℓ)

/-- The heaviside prior is improper: its total mass is infinite. -/
theorem heavisidePrior_univ (hk : 0 ≤ k) : heavisidePrior k univ = ⊤ :=
  (powerLawMeasure_Ioi_univ_eq_top_iff one_pos hk).2 (.inr zero_le_one)

/-- The power prior is improper: its total mass is infinite. This holds for every real $c$. -/
theorem powerPrior_univ (c : ℝ) : powerPrior c univ = ⊤ :=
  (powerLawMeasure_Ioi_univ_eq_top_iff one_pos le_rfl).2 (.inl rfl)

/-- The truncated log-uniform prior is improper: its total mass is infinite. -/
theorem logUniformPrior_univ (hℓ : 0 < ℓ) : logUniformPrior ℓ univ = ⊤ :=
  (powerLawMeasure_Ioi_univ_eq_top_iff one_pos hℓ.le).2 (.inr le_rfl)

/-- The derivative of real order $a$ of the Laplace transform of the heaviside prior with threshold
$k \ge 0$ is, at every $t < 0$, $D^a M(t) = (-t)^{-(a+1)}\, \Gamma(a + 1, -tk)$. For $k = 0$ and
$a \le -1$ the integrals on both sides are infinite, and Lean gives both sides the value 0. -/
theorem caputoDeriv_heavisidePrior (hk : 0 ≤ k) (ht : t < 0) (a : ℝ) :
    caputoDeriv a (priorMgf (heavisidePrior k)) t
      = (-t) ^ (-(a + 1)) * upperGamma (a + 1) (-t * k) := by
  rw [heavisidePrior, caputoDeriv_powerLawMeasure_Ioi one_pos hk (.inr one_pos) ht, one_mul,
    add_comm 1 a]

/-- The Laplace transform of the heaviside prior is $M(t) = -e^{kt} / t$ at every $t < 0$. -/
theorem priorMgf_heavisidePrior (hk : 0 ≤ k) (ht : t < 0) :
    priorMgf (heavisidePrior k) t = -exp (k * t) / t := by
  rw [← caputoDeriv_zero (priorMgf _), caputoDeriv_heavisidePrior hk ht, zero_add,
    upperGamma_one, rpow_neg_one]
  ring_nf

/-- The derivative of real order $a > -c$ of the Laplace transform of the power prior with the
parameter $c > 0$ is, at every $t < 0$, $D^a M(t) = \Gamma(a + c)\, (-t)^{-(a+c)}$. -/
theorem caputoDeriv_powerPrior (hc : 0 < c) (ht : t < 0) (ha : 0 < c + a) :
    caputoDeriv a (priorMgf (powerPrior c)) t = Gamma (a + c) * (-t) ^ (-(a + c)) := by
  rw [powerPrior, caputoDeriv_powerLawMeasure_Ioi one_pos le_rfl (.inr hc) ht, mul_zero,
    upperGamma_zero ha, one_mul, add_comm c a, mul_comm]

/-- The derivative of real order $a$ of the Laplace transform of the truncated log-uniform
prior with lower limit $\ell > 0$ is, at every $t < 0$, $D^a M(t) = (-t)^{-a}\, \Gamma(a, -t\ell)$.
At $a = 0$ it is $\Gamma(0, -t\ell)$, which is the exponential integral $E_1(-t\ell)$. -/
theorem caputoDeriv_logUniformPrior (hℓ : 0 < ℓ) (ht : t < 0) (a : ℝ) :
    caputoDeriv a (priorMgf (logUniformPrior ℓ)) t = (-t) ^ (-a) * upperGamma a (-t * ℓ) := by
  rw [logUniformPrior, caputoDeriv_powerLawMeasure_Ioi one_pos hℓ.le (.inl hℓ) ht, one_mul,
    zero_add]

/-! ### The uniform prior -/

variable {b q : ℝ}

/-- The uniform prior on the interval from $a$ to $b$ with $0 \le a < b$. Its density is
$1 / (b - a)$ there. -/
noncomputable def uniformPrior (a b : ℝ) : Measure ℝ := powerLawMeasure (1 / (b - a)) 1 (Ioc a b)

/-- The uniform prior is a probability distribution for $0 \le a < b$. -/
theorem isProbabilityMeasure_uniformPrior (h0 : 0 ≤ a) (h : a < b) :
    IsProbabilityMeasure (uniformPrior a b) := by
  have := sub_pos.2 h
  refine isProbabilityMeasure_powerLawMeasure (by positivity) measurableSet_Ioc
    (Ioc_subset_Ioi_zero h0) ?_
  rw [integral_Ioc_rpow h.le (.inl one_pos)]
  simp [this.ne']

/-- The moment-generating function of the uniform prior on the interval from $a$ to $b$ with
$0 \le a < b$ is finite at every real $t$. -/
theorem integrable_exp_uniformPrior (h0 : 0 ≤ a) (h : a < b) (t : ℝ) :
    Integrable (fun θ => exp (t * θ)) (uniformPrior a b) := by
  rw [uniformPrior]
  simpa using (integrable_powerLawMeasure_iff (p := 1) (one_div_pos.2 (sub_pos.2 h))
    measurableSet_Ioc (Ioc_subset_Ioi_zero h0) 0 t).2
      (integrableOn_Ioc_rpow_mul_exp (.inr (by simp)) b t)

/-- The derivative of real order $q > -1$ of the moment-generating function of the uniform prior
on the interval from $a$ to $b$ with $0 \le a < b$ is, at every $t < 0$ and with $s = -t$,
$D^q M(t) = \frac{\Gamma(q + 1, sa) - \Gamma(q + 1, sb)}{(b - a)\, s^{q+1}}$. -/
theorem caputoDeriv_uniformPrior (h0 : 0 ≤ a) (h : a < b) (ht : t < 0) (hq : -1 < q) :
    caputoDeriv q (priorMgf (uniformPrior a b)) t
      = (upperGamma (q + 1) (-t * a) - upperGamma (q + 1) (-t * b))
        / ((b - a) * (-t) ^ (q + 1)) := by
  have := sub_pos.2 h
  rw [uniformPrior, caputoDeriv_powerLawMeasure_Ioc (by positivity) h0 h.le
    (.inr ⟨one_pos, by linarith⟩) ht,
    add_comm 1 q, rpow_neg (neg_pos.2 ht).le]
  field_simp

/-- The derivative of real order $q > -1$ of the moment-generating function of the uniform prior
at every real $t$, as the series $D^q M(t) = \frac{1}{b - a} \sum_{k=0}^\infty
\frac{t^k}{k!}\, \frac{b^{q+1+k} - a^{q+1+k}}{q + 1 + k}$. -/
theorem hasSum_caputoDeriv_uniformPrior (h0 : 0 ≤ a) (h : a < b) (hq : -1 < q) (t : ℝ) :
    HasSum (fun k : ℕ => 1 / (b - a) * (t ^ k / k.factorial
        * ((b ^ (q + 1 + k) - a ^ (q + 1 + k)) / (q + 1 + k))))
      (caputoDeriv q (priorMgf (uniformPrior a b)) t) := by
  have := sub_pos.2 h
  rw [add_comm q 1]
  exact hasSum_caputoDeriv_powerLawMeasure_Ioc (by positivity) h0 h.le (.inr one_pos)
    (by linarith) t

/-- The moment of real order $q > -1$ of the uniform prior is
$D^q M(0) = E[\theta^q] = \frac{b^{q+1} - a^{q+1}}{(q + 1)(b - a)}$. -/
theorem caputoDeriv_uniformPrior_zero (h0 : 0 ≤ a) (h : a < b) (hq : -1 < q) :
    caputoDeriv q (priorMgf (uniformPrior a b)) 0
      = (b ^ (q + 1) - a ^ (q + 1)) / ((q + 1) * (b - a)) := by
  have hs := (hasSum_caputoDeriv_uniformPrior h0 h hq 0).tsum_eq
  rw [tsum_eq_single 0 fun k hk => by simp [hk]] at hs
  simp only [← hs, pow_zero, Nat.factorial_zero, Nat.cast_zero, add_zero, Nat.cast_one]
  have := (sub_pos.2 h).ne'
  field_simp

/-- The moment-generating function of the uniform prior is $M(t) = \frac{e^{tb} - e^{ta}}{t(b - a)}$
at every $t \ne 0$. -/
theorem priorMgf_uniformPrior (h0 : 0 ≤ a) (h : a < b) (ht : t ≠ 0) :
    priorMgf (uniformPrior a b) t = (exp (t * b) - exp (t * a)) / (t * (b - a)) := by
  have := (sub_pos.2 h)
  rw [priorMgf, uniformPrior, powerLawMeasure, integral_densityMeasure measurableSet_Ioc
    (by fun_prop) (powerLaw_nonneg (by positivity) (Ioc_subset_Ioi_zero h0) 1)]
  simp only [sub_self, rpow_zero, mul_one, integral_const_mul]
  rw [← intervalIntegral.integral_of_le h.le, intervalIntegral.integral_comp_mul_left _ ht,
    integral_exp, smul_eq_mul]
  field_simp

/-! ### The broken power law -/

variable {γ₁ γ₂ g₁ g₂ : ℝ}

/-- The density of the broken power-law prior at $\theta > g_1$, with the slopes
$\gamma_1, \gamma_2 > 0$, the minimum $g_1 > 0$ and the break $g_2 > g_1$. It is
$\frac{\gamma_1}{g_1} (\theta/g_1)^{-(\gamma_1+1)}$ below the break and
$(g_2/g_1)^{-\gamma_1}\, \frac{\gamma_2}{g_2}\, (\theta/g_2)^{-(\gamma_2+1)}$ from the break on. -/
noncomputable def brokenPowerLawPDF (γ₁ γ₂ g₁ g₂ θ : ℝ) : ℝ :=
  if θ < g₂ then γ₁ / g₁ * (θ / g₁) ^ (-(γ₁ + 1))
  else (g₂ / g₁) ^ (-γ₁) * (γ₂ / g₂) * (θ / g₂) ^ (-(γ₂ + 1))

/-- The broken power-law prior, with the density above for $\theta > g_1$. -/
noncomputable def brokenPowerLawPrior (γ₁ γ₂ g₁ g₂ : ℝ) : Measure ℝ :=
  densityMeasure (Ioi g₁) (brokenPowerLawPDF γ₁ γ₂ g₁ g₂)

theorem powerLaw_rescale {γ g θ : ℝ} (hg : 0 < g) (hθ : 0 < θ) :
    γ / g * (θ / g) ^ (-(γ + 1)) = γ * g ^ γ * θ ^ (-γ - 1) := by
  rw [div_rpow hθ.le hg.le, show -(γ + 1) = -γ - 1 by ring, rpow_sub_one hg.ne', rpow_neg hg.le]
  field_simp

theorem brokenPowerLawPrior_eq_add (hg : 0 < g₁) (hg' : g₁ < g₂) :
    brokenPowerLawPrior γ₁ γ₂ g₁ g₂ = powerLawMeasure (γ₁ * g₁ ^ γ₁) (-γ₁) (Ioc g₁ g₂)
      + powerLawMeasure ((g₁ / g₂) ^ γ₁ * (γ₂ * g₂ ^ γ₂)) (-γ₂) (Ioi g₂) := by
  rw [brokenPowerLawPrior, densityMeasure, ← Ioc_union_Ioi_eq_Ioi hg'.le,
    Measure.restrict_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi, withDensity_add_measure,
    powerLawMeasure, powerLawMeasure, densityMeasure, densityMeasure]
  have h2 := hg.trans hg'
  congr 1 <;> refine withDensity_congr_ae ?_
  · filter_upwards [ae_restrict_mem measurableSet_Ioc,
      ae_restrict_of_ae (Measure.ae_ne volume g₂)] with θ hθ hne
    rw [brokenPowerLawPDF, ite_eq_left (lt_of_le_of_ne hθ.2 hne),
      powerLaw_rescale hg (hg.trans hθ.1)]
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with θ (hθ : g₂ < θ)
    rw [brokenPowerLawPDF, ite_eq_right hθ.not_gt, mul_assoc, powerLaw_rescale h2 (h2.trans hθ),
      rpow_neg (by positivity), ← inv_rpow (by positivity), inv_div]
    simp only [mul_assoc]

theorem caputoDeriv_priorMgf_add {μ ν : Measure ℝ} (hμ : ∀ᵐ θ ∂μ, 0 < θ) (hν : ∀ᵐ θ ∂ν, 0 < θ)
    (hintμ : Integrable (fun θ => exp (t * θ)) μ) (hintν : Integrable (fun θ => exp (t * θ)) ν)
    (hmomμ : Integrable (fun θ => θ ^ a * exp (t * θ)) μ)
    (hmomν : Integrable (fun θ => θ ^ a * exp (t * θ)) ν) :
    caputoDeriv a (priorMgf (μ + ν)) t
      = caputoDeriv a (priorMgf μ) t + caputoDeriv a (priorMgf ν) t := by
  rw [caputoDeriv_priorMgf (ae_add_measure_iff.2 ⟨hμ, hν⟩) (hintμ.add_measure hintν),
    integral_add_measure hmomμ hmomν, caputoDeriv_priorMgf hμ hintμ,
    caputoDeriv_priorMgf hν hintν]

theorem caputoDeriv_brokenPowerLawPrior_eq_add (h1 : 0 < γ₁) (h2 : 0 < γ₂) (hg : 0 < g₁)
    (hg' : g₁ < g₂)
    (hint : IntegrableOn (fun θ => θ ^ (-γ₂ - 1) * exp (t * θ)) (Ioi g₂))
    (hmom : IntegrableOn (fun θ => θ ^ (-γ₂ + a - 1) * exp (t * θ)) (Ioi g₂)) :
    caputoDeriv a (priorMgf (brokenPowerLawPrior γ₁ γ₂ g₁ g₂)) t
      = γ₁ * g₁ ^ γ₁ * (∫ θ in Ioc g₁ g₂, θ ^ (-γ₁ + a - 1) * exp (t * θ))
        + (g₁ / g₂) ^ γ₁ * (γ₂ * g₂ ^ γ₂)
          * ∫ θ in Ioi g₂, θ ^ (-γ₂ + a - 1) * exp (t * θ) := by
  have hg₂ := hg.trans hg'
  have hC₁ : 0 < γ₁ * g₁ ^ γ₁ := by positivity
  have hC₂ : 0 < (g₁ / g₂) ^ γ₁ * (γ₂ * g₂ ^ γ₂) := by positivity
  have hS₁ : Ioc g₁ g₂ ⊆ Ioi 0 := Ioc_subset_Ioi_zero hg.le
  have hS₂ : Ioi g₂ ⊆ Ioi 0 := Ioi_subset_Ioi hg₂.le
  have hi (b : ℝ) := integrableOn_Ioc_rpow_mul_exp (p := b) (.inl hg) g₂ t
  rw [brokenPowerLawPrior_eq_add hg hg', caputoDeriv_priorMgf_add
      (powerLawMeasure_pos measurableSet_Ioc hS₁) (powerLawMeasure_pos measurableSet_Ioi hS₂)
      ?_ ?_ ((integrable_powerLawMeasure_iff hC₁ measurableSet_Ioc hS₁ a t).2 (hi _))
      ((integrable_powerLawMeasure_iff hC₂ measurableSet_Ioi hS₂ a t).2 hmom),
    caputoDeriv_powerLawMeasure hC₁ measurableSet_Ioc hS₁ (hi _),
    caputoDeriv_powerLawMeasure hC₂ measurableSet_Ioi hS₂ hint]
  · simpa using (integrable_powerLawMeasure_iff hC₁ measurableSet_Ioc hS₁ 0 t).2 (hi _)
  · simpa using
      (integrable_powerLawMeasure_iff hC₂ measurableSet_Ioi hS₂ 0 t).2 (by simpa using hint)

/-- The derivative of real order $a$ of the moment-generating function of the broken power-law prior
with slopes $\gamma_1, \gamma_2 > 0$, minimum $g_1 > 0$ and break $g_2 > g_1$ is, at every
$t < 0$ and with $c = -t$, $z_1 = c g_1$ and $z_2 = c g_2$,
$D^a M(t) = c^{-a} \big\{\gamma_1 z_1^{\gamma_1}
\big[\Gamma(a - \gamma_1, z_1) - \Gamma(a - \gamma_1, z_2)\big]
+ \gamma_2 (g_1/g_2)^{\gamma_1} z_2^{\gamma_2}\, \Gamma(a - \gamma_2, z_2)\big\}$. -/
theorem caputoDeriv_brokenPowerLawPrior (h1 : 0 < γ₁) (h2 : 0 < γ₂) (hg : 0 < g₁) (hg' : g₁ < g₂)
    (ht : t < 0) (a : ℝ) :
    caputoDeriv a (priorMgf (brokenPowerLawPrior γ₁ γ₂ g₁ g₂)) t
      = (-t) ^ (-a) * (γ₁ * (-t * g₁) ^ γ₁
          * (upperGamma (a - γ₁) (-t * g₁) - upperGamma (a - γ₁) (-t * g₂))
        + γ₂ * (g₁ / g₂) ^ γ₁ * (-t * g₂) ^ γ₂ * upperGamma (a - γ₂) (-t * g₂)) := by
  have hg₂ := hg.trans hg'
  obtain ⟨c, hc, rfl⟩ : ∃ c, 0 < c ∧ t = -c := ⟨-t, neg_pos.2 ht, (neg_neg t).symm⟩
  have hi (b : ℝ) := integrableOn_Ioi_rpow_mul_exp (p := b) hc hg₂.le (.inl hg₂)
  have e1 := integral_Ioc_rpow_mul_exp (p := -γ₁ + a) hc hg.le hg'.le (.inl hg)
  have e2 := integral_Ioi_rpow_mul_exp hc hg₂.le (-γ₂ + a)
  simp only [← neg_mul] at hi e1 e2
  rw [caputoDeriv_brokenPowerLawPrior_eq_add h1 h2 hg hg' (hi _) (hi _), e1, e2, neg_neg,
    mul_rpow hc.le hg.le, mul_rpow hc.le hg₂.le, show -(-γ₁ + a) = -a + γ₁ by ring,
    show -(-γ₂ + a) = -a + γ₂ by ring, rpow_add hc, rpow_add hc, neg_add_eq_sub, neg_add_eq_sub]
  ring

theorem caputoDeriv_brokenPowerLawPrior_zero_eq (h1 : 0 < γ₁) (h2 : 0 < γ₂) (hg : 0 < g₁)
    (hg' : g₁ < g₂) {q : ℝ} (hq' : q < γ₂) :
    caputoDeriv q (priorMgf (brokenPowerLawPrior γ₁ γ₂ g₁ g₂)) 0
      = γ₁ * g₁ ^ γ₁ * (∫ θ in Ioc g₁ g₂, θ ^ (q - γ₁ - 1))
        + γ₂ * (g₁ / g₂) ^ γ₁ * g₂ ^ q / (γ₂ - q) := by
  have hg₂ := hg.trans hg'
  have hi {r : ℝ} (hr : r < 0) : IntegrableOn (fun θ : ℝ => θ ^ (r - 1)) (Ioi g₂) :=
    integrableOn_Ioi_rpow_of_lt (by linarith) hg₂
  rw [caputoDeriv_brokenPowerLawPrior_eq_add h1 h2 hg hg'
    (by simpa using hi (by linarith)) (by simpa using hi (by linarith))]
  simp only [zero_mul, exp_zero, mul_one, neg_add_eq_sub]
  rw [integral_Ioi_rpow hg₂ (by linarith), rpow_sub hg₂, ← neg_sub γ₂ q]
  have := (sub_pos.2 hq').ne'
  field_simp

/-- At $t = 0$ the derivative of real order $q < \gamma_2$ of the moment-generating function of the
broken power-law prior is the moment of order $q$. For $q \ne \gamma_1$ it is
$E[\theta^q] = \gamma_1 g_1^{\gamma_1}\, \frac{g_2^{q-\gamma_1} - g_1^{q-\gamma_1}}{q - \gamma_1}
+ \gamma_2 (g_1/g_2)^{\gamma_1}\, \frac{g_2^q}{\gamma_2 - q}$. -/
theorem caputoDeriv_brokenPowerLawPrior_zero (h1 : 0 < γ₁) (h2 : 0 < γ₂) (hg : 0 < g₁)
    (hg' : g₁ < g₂) {q : ℝ} (hq' : q < γ₂) (hne : q ≠ γ₁) :
    caputoDeriv q (priorMgf (brokenPowerLawPrior γ₁ γ₂ g₁ g₂)) 0
      = γ₁ * g₁ ^ γ₁ * ((g₂ ^ (q - γ₁) - g₁ ^ (q - γ₁)) / (q - γ₁))
        + γ₂ * (g₁ / g₂) ^ γ₁ * g₂ ^ q / (γ₂ - q) := by
  rw [caputoDeriv_brokenPowerLawPrior_zero_eq h1 h2 hg hg' hq',
    integral_Ioc_rpow hg'.le (.inr ⟨sub_ne_zero.2 hne, hg⟩)]

/-- The moment of the broken power-law prior at an order equal to the first slope, for
$\gamma_1 < \gamma_2$: $E[\theta^{\gamma_1}] = \gamma_1 g_1^{\gamma_1} \log(g_2/g_1)
+ \frac{\gamma_2\, g_1^{\gamma_1}}{\gamma_2 - \gamma_1}$. -/
theorem caputoDeriv_brokenPowerLawPrior_zero_slope (h1 : 0 < γ₁) (hg : 0 < g₁) (hg' : g₁ < g₂)
    (h12 : γ₁ < γ₂) :
    caputoDeriv γ₁ (priorMgf (brokenPowerLawPrior γ₁ γ₂ g₁ g₂)) 0
      = γ₁ * g₁ ^ γ₁ * log (g₂ / g₁) + γ₂ * g₁ ^ γ₁ / (γ₂ - γ₁) := by
  have hg₂ := hg.trans hg'
  rw [caputoDeriv_brokenPowerLawPrior_zero_eq h1 (h1.trans h12) hg hg' h12, sub_self, zero_sub,
    ← intervalIntegral.integral_of_le hg'.le]
  simp only [rpow_neg_one]
  rw [integral_inv_of_pos hg hg₂, div_rpow hg.le hg₂.le]
  have := (rpow_pos_of_pos hg₂ γ₁).ne'
  field_simp

theorem brokenPowerLawPrior_pos (hg : 0 < g₁) : ∀ᵐ θ ∂brokenPowerLawPrior γ₁ γ₂ g₁ g₂, 0 < θ :=
  densityMeasure_pos measurableSet_Ioi (Ioi_subset_Ioi hg.le)

/-- The moment of real order $q$ of the broken power-law prior is finite exactly when
$q < \gamma_2$. -/
theorem integrable_rpow_brokenPowerLawPrior_iff (h1 : 0 < γ₁) (h2 : 0 < γ₂) (hg : 0 < g₁)
    (hg' : g₁ < g₂) (q : ℝ) :
    Integrable (fun θ => θ ^ q) (brokenPowerLawPrior γ₁ γ₂ g₁ g₂) ↔ q < γ₂ := by
  have hg₂ := hg.trans hg'
  have e1 := integrable_powerLawMeasure_iff (C := γ₁ * g₁ ^ γ₁) (p := -γ₁) (by positivity)
    measurableSet_Ioc (Ioc_subset_Ioi_zero (u := g₂) hg.le) q 0
  have e2 := integrable_powerLawMeasure_iff (C := (g₁ / g₂) ^ γ₁ * (γ₂ * g₂ ^ γ₂)) (p := -γ₂)
    (by positivity) measurableSet_Ioi (Ioi_subset_Ioi hg₂.le) q 0
  simp only [zero_mul, exp_zero, mul_one] at e1 e2
  rw [brokenPowerLawPrior_eq_add hg hg', integrable_add_measure, e1, e2,
    and_iff_right (integrableOn_Ioc_rpow (.inl hg) g₂), integrableOn_Ioi_rpow_iff hg₂]
  constructor <;> intro h <;> linarith

/-- The moment-generating function of the broken power-law prior is finite exactly for
$t \le 0$. -/
theorem integrable_exp_brokenPowerLawPrior_iff (h1 : 0 < γ₁) (h2 : 0 < γ₂) (hg : 0 < g₁)
    (hg' : g₁ < g₂) :
    Integrable (fun θ => exp (t * θ)) (brokenPowerLawPrior γ₁ γ₂ g₁ g₂) ↔ t ≤ 0 := by
  have hg₂ := hg.trans hg'
  have e1 := integrable_powerLawMeasure_iff (C := γ₁ * g₁ ^ γ₁) (p := -γ₁) (by positivity)
    measurableSet_Ioc (Ioc_subset_Ioi_zero (u := g₂) hg.le) 0 t
  simp only [rpow_zero, one_mul] at e1
  rw [brokenPowerLawPrior_eq_add hg hg', integrable_add_measure, e1,
    and_iff_right (integrableOn_Ioc_rpow_mul_exp (.inl hg) g₂ t),
    integrable_exp_powerLawMeasure_Ioi_iff (by positivity) hg₂.le (.inl hg₂), le_iff_lt_or_eq,
    and_iff_left (by linarith)]

/-- The broken power-law prior is a probability distribution for slopes $\gamma_1, \gamma_2 > 0$, a
minimum $g_1 > 0$ and a break $g_2 > g_1$. -/
theorem isProbabilityMeasure_brokenPowerLawPrior (h1 : 0 < γ₁) (h2 : 0 < γ₂) (hg : 0 < g₁)
    (hg' : g₁ < g₂) : IsProbabilityMeasure (brokenPowerLawPrior γ₁ γ₂ g₁ g₂) := by
  have hg₂ := hg.trans hg'
  have hint : Integrable (fun _ => (1 : ℝ)) (brokenPowerLawPrior γ₁ γ₂ g₁ g₂) := by
    simpa using (integrable_rpow_brokenPowerLawPrior_iff h1 h2 hg hg' 0).2 h2
  have h := caputoDeriv_brokenPowerLawPrior_zero h1 h2 hg hg' h2 h1.ne
  rw [caputoDeriv_priorMgf (brokenPowerLawPrior_pos hg) (by simpa using hint)] at h
  simp only [rpow_zero, zero_mul, exp_zero, mul_one, integral_const, smul_eq_mul, zero_sub,
    rpow_neg hg.le, rpow_neg hg₂.le, div_rpow hg.le hg₂.le, sub_zero] at h
  have h3 := (rpow_pos_of_pos hg γ₁).ne'
  have h4 := (rpow_pos_of_pos hg₂ γ₁).ne'
  refine ⟨(ENNReal.toReal_eq_one_iff _).1 (h.trans ?_)⟩
  field_simp
  ring

end Jumufraktiv
