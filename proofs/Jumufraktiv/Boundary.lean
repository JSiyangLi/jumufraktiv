import Jumufraktiv.Mgf
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

/-!
# Derivatives at the last finite point

The moment-generating function of a heavy-tailed prior is finite up to `t₀ = 0` and infinite after
it, so at `t₀` it has derivatives from the left only. They exist for the orders whose moment is
finite. The package calls the strict upper bound of these orders `max_finite_moment`.
-/

namespace Jumufraktiv

open MeasureTheory Set Real Filter
open scoped Topology

variable {μ : Measure ℝ} {t t₀ : ℝ} {n : ℕ}

theorem integrable_pow_of_le (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (hmom : Integrable (fun θ => θ ^ n * exp (t₀ * θ)) μ) {k : ℕ} (hk : k ≤ n) (ht : t ≤ t₀) :
    Integrable (fun θ => θ ^ k * exp (t * θ)) μ := by
  refine (hint.add hmom).mono' (by fun_prop) (hpos.mono fun θ hθ => ?_)
  rw [norm_of_nonneg (by positivity), Pi.add_apply, ← one_add_mul]
  have hpow : θ ^ k ≤ 1 + θ ^ n := by
    obtain h | h := le_total θ 1
    · exact (pow_le_one₀ hθ.le h).trans (le_add_of_nonneg_right (by positivity))
    · exact (pow_le_pow_right₀ h hk).trans (le_add_of_nonneg_left zero_le_one)
  gcongr

theorem abs_exp_sub_exp_le {s t θ : ℝ} (hθ : 0 < θ) (hs : s ≤ t₀) (ht : t ≤ t₀) :
    |exp (s * θ) - exp (t * θ)| ≤ |s - t| * (θ * exp (t₀ * θ)) := by
  have h := (convex_Iic t₀).norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := fun s => exp (s * θ)) (f' := fun s => exp (s * θ) * θ) (C := θ * exp (t₀ * θ))
    (fun x _ => by simpa using ((hasDerivAt_id x).mul_const θ).exp.hasDerivWithinAt)
    (fun x (hx : x ≤ t₀) => by rw [norm_of_nonneg (by positivity), mul_comm]; gcongr) ht hs
  simpa [mul_comm] using h

theorem hasDerivWithinAt_integral_pow_mul_exp (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) {k : ℕ}
    (hmom : Integrable (fun θ => θ ^ (k + 1) * exp (t₀ * θ)) μ) (ht : t ≤ t₀) :
    HasDerivWithinAt (fun s => ∫ θ, θ ^ k * exp (s * θ) ∂μ) (∫ θ, θ ^ (k + 1) * exp (t * θ) ∂μ)
      (Iic t₀) t := by
  rw [hasDerivWithinAt_iff_tendsto_slope]
  have hintk {s : ℝ} (hs : s ≤ t₀) := integrable_pow_of_le hpos hint hmom k.le_succ hs
  have hslope : ∀ᶠ s in 𝓝[Iic t₀ \ {t}] t,
      ∫ θ, θ ^ k * ((s - t)⁻¹ * (exp (s * θ) - exp (t * θ))) ∂μ
        = slope (fun s => ∫ θ, θ ^ k * exp (s * θ) ∂μ) t s := by
    filter_upwards [self_mem_nhdsWithin] with s hs
    rw [slope_def_field, ← integral_sub (hintk hs.1) (hintk ht), div_eq_inv_mul,
      ← integral_const_mul]
    exact integral_congr_ae (.of_forall fun θ => by ring)
  refine Tendsto.congr' hslope (tendsto_integral_filter_of_dominated_convergence
    (fun θ => θ ^ (k + 1) * exp (t₀ * θ)) (.of_forall fun s => by fun_prop) ?_ hmom ?_)
  · filter_upwards [self_mem_nhdsWithin] with s hs
    filter_upwards [hpos] with θ hθ
    have hne : 0 < |s - t| := abs_pos.2 (sub_ne_zero.2 hs.2)
    rw [norm_mul, norm_mul, norm_inv, norm_of_nonneg (by positivity : (0 : ℝ) ≤ θ ^ k), pow_succ,
      mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rw [norm_eq_abs, norm_eq_abs, inv_mul_le_iff₀ hne]
    exact abs_exp_sub_exp_le hθ hs.1 ht
  · refine .of_forall fun θ => ?_
    have h : HasDerivAt (fun s => exp (s * θ)) (exp (t * θ) * θ) t := by
      simpa using ((hasDerivAt_id t).mul_const θ).exp
    have h' := (hasDerivAt_iff_tendsto_slope.1 h).mono_left
      (nhdsWithin_mono t (fun s hs => hs.2 : Iic t₀ \ {t} ⊆ {t}ᶜ))
    convert! h'.const_mul (θ ^ k) using 2
    ring

/-- Let the prior have only positive values, and let $\int e^{t_0\theta}\, \mu(d\theta)$ and
$\int \theta^n e^{t_0\theta}\, \mu(d\theta)$ be finite. Then the $n$-th derivative of the
moment-generating function on $(-\infty, t_0]$, which is the derivative from the left at $t_0$,
is $\int \theta^n e^{t\theta}\, \mu(d\theta)$ for every $t \le t_0$. At $t_0 = 0$ and $t = 0$ it is
the $n$-th moment of the prior. -/
theorem iteratedDerivWithin_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (hmom : Integrable (fun θ => θ ^ n * exp (t₀ * θ)) μ) (ht : t ≤ t₀) :
    iteratedDerivWithin n (priorMgf μ) (Iic t₀) t = ∫ θ, θ ^ n * exp (t * θ) ∂μ := by
  induction n generalizing t with
  | zero => simp [priorMgf]
  | succ k ih =>
    have hk := integrable_pow_of_le hpos hint hmom k.le_succ le_rfl
    rw [iteratedDerivWithin_succ]
    exact ((hasDerivWithinAt_integral_pow_mul_exp hpos hint hmom ht).congr
      (fun s hs => ih hk hs) (ih hk ht)).derivWithin (uniqueDiffOn_Iic t₀ t ht)

end Jumufraktiv
