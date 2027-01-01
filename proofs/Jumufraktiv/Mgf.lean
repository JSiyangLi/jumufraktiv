import Jumufraktiv.Derivative
import Mathlib.Probability.Moments.MGFAnalytic

/-!
# Derivatives of the moment-generating function

A prior is a measure `μ` on the real line that gives all its mass to positive values. It need not
be finite, so an improper prior is included. Its moment-generating function `M` is finite up to some
point, which the package calls `mgf_finite_below`. At every `t` where `M` is finite, the derivative
of `M` of every real order `a ≥ 0` is the integral of `θ ^ a * exp (t * θ)` over the prior. This
includes the last such `t`, where a heavy-tailed prior has derivatives from the left only.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real Filter
open scoped Topology

variable {μ : Measure ℝ} {a t t₀ : ℝ} {n : ℕ}

/-- The moment-generating function of the prior, $M(t) = \int e^{t\theta}\, \mu(d\theta)$. Lean
gives it the value 0 where the integral is infinite. -/
noncomputable def priorMgf (μ : Measure ℝ) (t : ℝ) : ℝ := ∫ θ, exp (t * θ) ∂μ

theorem integrable_exp_of_le (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (ht : t ≤ t₀) : Integrable (fun θ => exp (t * θ)) μ := by
  refine hint.mono' (by fun_prop) (hpos.mono fun θ hθ => ?_)
  rw [norm_of_nonneg (exp_pos _).le]
  gcongr

theorem mem_interior_integrableExpSet (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) :
    t ∈ interior (integrableExpSet id μ) :=
  mem_interior.2 ⟨Iio t₀, fun _ hs => integrable_exp_of_le hpos hint (le_of_lt hs), isOpen_Iio, ht⟩

theorem integrable_pow_mul_exp (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
    Integrable (fun θ => θ ^ n * exp (t * θ)) μ :=
  integrable_pow_mul_exp_of_mem_interior_integrableExpSet
    (mem_interior_integrableExpSet hpos hint ht) n

theorem iteratedDeriv_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
    iteratedDeriv n (priorMgf μ) t = ∫ θ, θ ^ n * exp (t * θ) ∂μ :=
  iteratedDeriv_mgf (mem_interior_integrableExpSet hpos hint ht) n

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

theorem integrable_of_tendsto_left {f : ℝ → ℝ → ℝ} {g : ℝ → ℝ} {L : ℝ}
    (hf : ∀ s < t, Integrable (f s) μ) (hf0 : ∀ s < t, 0 ≤ᵐ[μ] f s)
    (hlim : ∀ᵐ θ ∂μ, Tendsto (fun s => f s θ) (𝓝[<] t) (𝓝 (g θ)))
    (hL : Tendsto (fun s => ∫ θ, f s θ ∂μ) (𝓝[<] t) (𝓝 L)) : Integrable g μ := by
  obtain ⟨s, -, hs, hst⟩ := exists_seq_strictMono_tendsto' (sub_one_lt t)
  have hs' (k : ℕ) : s k < t := (hs k).2
  have hl : Tendsto s atTop (𝓝[<] t) :=
    tendsto_nhdsWithin_iff.2 ⟨hst, .of_forall hs'⟩
  refine integrable_of_tendsto (G := fun k => f (s k)) (hlim.mono fun θ h => h.comp hl)
    (fun k => (hf _ (hs' k)).1) ?_
  have h (k : ℕ) : ∫⁻ θ, ‖f (s k) θ‖ₑ ∂μ = ENNReal.ofReal (∫ θ, f (s k) θ ∂μ) := by
    rw [ofReal_integral_eq_lintegral_ofReal (hf _ (hs' k)) (hf0 _ (hs' k))]
    exact lintegral_congr_ae ((hf0 _ (hs' k)).mono fun θ hθ => by
      simp only [Real.eNorm_of_nonneg hθ])
  have h' : Tendsto (fun k => ENNReal.ofReal (∫ θ, f (s k) θ ∂μ)) atTop (𝓝 (ENNReal.ofReal L)) :=
    ENNReal.tendsto_ofReal (hL.comp hl)
  simp only [h, h'.liminf_eq]
  exact ENNReal.ofReal_ne_top

/-- The left derivative of the integral of $\theta^n e^{s\theta}$ exists only if the next moment is
finite. -/
theorem integrable_of_hasDerivWithinAt (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t * θ)) μ) {n : ℕ} {L : ℝ}
    (h : HasDerivWithinAt (fun s => ∫ θ, θ ^ n * exp (s * θ) ∂μ) L (Iic t) t) :
    Integrable (fun θ => θ ^ (n + 1) * exp (t * θ)) μ := by
  have hlt {s : ℝ} (hs : s < t) (k : ℕ) := integrable_pow_mul_exp hpos hint hs k
  have hn : Integrable (fun θ => θ ^ n * exp (t * θ)) μ :=
    integrable_of_tendsto_left (f := fun s θ => θ ^ n * exp (s * θ)) (fun s hs => hlt hs n)
      (fun s _ => hpos.mono fun θ hθ => by simp only [Pi.zero_apply]; positivity)
      (.of_forall fun θ => ((by fun_prop : Continuous fun s => θ ^ n * exp (s * θ)).tendsto
        t).mono_left nhdsWithin_le_nhds)
      (h.continuousWithinAt.mono_left (nhdsWithin_mono t Iio_subset_Iic_self))
  refine integrable_of_tendsto_left (t := t)
    (f := fun s θ => θ ^ n * ((s - t)⁻¹ * (exp (s * θ) - exp (t * θ)))) (L := L)
    (fun s hs => ?_) (fun s hs => ?_) (.of_forall fun θ => ?_) ?_
  · refine (((hlt hs n).sub hn).const_mul (s - t)⁻¹).congr (.of_forall fun θ => ?_)
    simp only [Pi.sub_apply]
    ring
  · filter_upwards [hpos] with θ hθ
    have h1 : exp (s * θ) ≤ exp (t * θ) := by gcongr
    exact mul_nonneg (by positivity) (mul_nonneg_of_nonpos_of_nonpos
      (inv_nonpos.2 (sub_nonpos.2 hs.le)) (sub_nonpos.2 h1))
  · have h1 : HasDerivAt (fun s => exp (s * θ)) (exp (t * θ) * θ) t := by
      simpa using ((hasDerivAt_id t).mul_const θ).exp
    have h2 := (hasDerivAt_iff_tendsto_slope.1 h1).mono_left
      (nhdsWithin_mono t (fun s hs => (ne_of_lt hs : s ≠ t) : Iio t ⊆ {t}ᶜ))
    convert! h2.const_mul (θ ^ n) using 2
    ring
  · have h1 := (hasDerivWithinAt_iff_tendsto_slope.1 h).mono_left
      (nhdsWithin_mono t Iic_sdiff_right.ge)
    refine h1.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with s hs
    rw [slope_def_field, ← integral_sub (hlt hs n) hn, div_eq_inv_mul, ← integral_const_mul]
    exact integral_congr_ae (.of_forall fun θ => by ring)

theorem iteratedDerivWithin_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (n : ℕ) {t : ℝ} (ht : t ≤ t₀) :
    iteratedDerivWithin n (priorMgf μ) (Iic t₀) t = ∫ θ, θ ^ n * exp (t * θ) ∂μ := by
  induction n generalizing t with
  | zero => simp [priorMgf]
  | succ n ih =>
    have hE : EqOn (iteratedDerivWithin n (priorMgf μ) (Iic t₀))
        (fun s => ∫ θ, θ ^ n * exp (s * θ) ∂μ) (Iic t₀) := fun s hs => ih hs
    rw [iteratedDerivWithin_succ, derivWithin_congr hE (ih ht)]
    have hintt := integrable_exp_of_le hpos hint ht
    by_cases hmom : Integrable (fun θ => θ ^ (n + 1) * exp (t * θ)) μ
    · obtain rfl | ht' := ht.eq_or_lt
      · exact (hasDerivWithinAt_integral_pow_mul_exp hpos hint hmom le_rfl).derivWithin
          (uniqueDiffOn_Iic _ _ self_mem_Iic)
      · obtain ⟨s, hs, hs'⟩ := exists_between ht'
        rw [derivWithin_of_mem_nhds (Iic_mem_nhds ht')]
        exact ((hasDerivWithinAt_integral_pow_mul_exp hpos
          (integrable_exp_of_le hpos hint hs'.le) (integrable_pow_mul_exp hpos hint hs' _)
          hs.le).hasDerivAt (Iic_mem_nhds hs)).deriv
    · rw [integral_undef hmom, derivWithin_zero_of_not_differentiableWithinAt fun h => hmom
        (integrable_of_hasDerivWithinAt hpos hintt
          (h.hasDerivWithinAt.mono (Iic_subset_Iic.2 ht)))]

theorem sigmaFinite_of_integrable_exp (hint : Integrable (fun θ => exp (t₀ * θ)) μ) :
    SigmaFinite μ := by
  have h := isFiniteMeasure_withDensity_ofReal hint.2
  rw [← withDensity_inv_same (μ := μ) (f := fun θ => ENNReal.ofReal (exp (t₀ * θ)))
    (by fun_prop) (by simp [exp_pos]) (by simp)]
  exact SigmaFinite.withDensity_of_ne_top (.of_forall fun θ => by simp [exp_pos])

theorem integrable_prod_kernel_iff [SFinite μ] (hpos : ∀ᵐ θ ∂μ, 0 < θ) {n : ℕ} (hn : a < n) :
    Integrable (Function.uncurry fun u θ => u ^ (n - a - 1) * (θ ^ n * exp ((t - u) * θ)))
        ((volume.restrict (Ioi 0)).prod μ)
      ↔ Integrable (fun θ => θ ^ a * exp (t * θ)) μ := by
  have hnorm : (fun θ => ∫ u in Ioi 0, ‖u ^ (n - a - 1) * (θ ^ n * exp ((t - u) * θ))‖)
      =ᵐ[μ] fun θ => Gamma (n - a) * (θ ^ a * exp (t * θ)) := by
    filter_upwards [hpos] with θ hθ
    rw [← integral_rpow_mul_pow_mul_exp_sub hθ hn]
    refine setIntegral_congr_fun measurableSet_Ioi fun u (hu : 0 < u) => ?_
    exact norm_of_nonneg (by positivity)
  rw [integrable_prod_iff' (Measurable.aestronglyMeasurable (by fun_prop))]
  simp only [Function.uncurry_apply_pair]
  rw [integrable_congr hnorm, integrable_const_mul_iff (Gamma_pos_of_pos (sub_pos.2 hn)).ne'.isUnit]
  exact and_iff_right (hpos.mono fun θ hθ => integrableOn_rpow_mul_pow_mul_exp_sub hθ hn)

theorem iteratedDeriv_priorMgf_sub (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t ≤ t₀) (a : ℝ) (n : ℕ) {u : ℝ}
    (hu : u ∈ Ioi 0) : u ^ (n - a - 1) * iteratedDeriv n (priorMgf μ) (t - u)
      = ∫ θ, u ^ (n - a - 1) * (θ ^ n * exp ((t - u) * θ)) ∂μ := by
  have hu : t - u < t₀ := by linarith [mem_Ioi.1 hu]
  rw [integral_const_mul, iteratedDeriv_priorMgf hpos hint hu]

/-- The integral in the derivative of order $a$ of the moment-generating function. Let the prior
have only positive values, let $\int e^{t_0\theta}\, \mu(d\theta)$ be finite, and let $n > a$ be a
whole number. For $t \le t_0$ the integral $\int_0^\infty u^{n-a-1}\, M^{(n)}(t - u)\, du$ is finite
exactly when $\int \theta^a e^{t\theta}\, \mu(d\theta)$ is finite. The case $n = 0$ and $a < 0$ is
the integral of $M$ itself in the Riemann-Liouville derivative. It needs a finite integral of a
negative power of $\theta$, which depends on the mass of the prior close to 0. -/
theorem integrableOn_iteratedDeriv_priorMgf_iff (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t ≤ t₀) {n : ℕ} (hn : a < n) :
    IntegrableOn (fun u => u ^ (n - a - 1) * iteratedDeriv n (priorMgf μ) (t - u)) (Ioi 0)
      ↔ Integrable (fun θ => θ ^ a * exp (t * θ)) μ := by
  have := sigmaFinite_of_integrable_exp hint
  rw [integrableOn_congr_fun (fun u => iteratedDeriv_priorMgf_sub hpos hint ht a n)
    measurableSet_Ioi, ← integrable_prod_kernel_iff hpos hn,
    integrable_prod_iff (Measurable.aestronglyMeasurable (by fun_prop))]
  have hnorm : (fun u => ∫ θ, ‖u ^ (n - a - 1) * (θ ^ n * exp ((t - u) * θ))‖ ∂μ)
      =ᵐ[volume.restrict (Ioi 0)]
        fun u => ∫ θ, u ^ (n - a - 1) * (θ ^ n * exp ((t - u) * θ)) ∂μ := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with u (hu : 0 < u)
    exact integral_congr_ae (hpos.mono fun θ hθ => norm_of_nonneg (by positivity))
  simp only [Function.uncurry_apply_pair]
  rw [integrable_congr hnorm]
  refine (and_iff_right ?_).symm
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with u (hu : 0 < u)
  exact (integrable_pow_mul_exp hpos hint (by linarith) n).const_mul _

/-- The formula for the derivative of order $a$ with any whole $n > a$. Let the prior have only
positive values, and let the integrals of $e^{t_0\theta}$ and of $\theta^a e^{t\theta}$ over it be
finite, with $t \le t_0$. Then
$\frac{1}{\Gamma(n-a)} \int_0^\infty u^{n-a-1}\, M^{(n)}(t - u)\, du
= \int \theta^a e^{t\theta}\, \mu(d\theta)$. This covers a whole $a$ with $n = a + 1$. -/
theorem integral_iteratedDeriv_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t ≤ t₀)
    (hmom : Integrable (fun θ => θ ^ a * exp (t * θ)) μ) {n : ℕ} (hn : a < n) :
    1 / Gamma (n - a) * ∫ u in Ioi 0, u ^ (n - a - 1) * iteratedDeriv n (priorMgf μ) (t - u)
      = ∫ θ, θ ^ a * exp (t * θ) ∂μ := by
  have := sigmaFinite_of_integrable_exp hint
  rw [setIntegral_congr_fun measurableSet_Ioi fun u => iteratedDeriv_priorMgf_sub hpos hint ht a n,
    integral_integral_swap ((integrable_prod_kernel_iff hpos hn).2 hmom), ← integral_const_mul]
  refine integral_congr_ae (hpos.mono fun θ hθ => ?_)
  simp only [integral_rpow_mul_pow_mul_exp_sub hθ hn, one_div,
    inv_mul_cancel_left₀ (Gamma_pos_of_pos (sub_pos.2 hn)).ne']

/-- The derivative of every real order $a \ge 0$ of the moment-generating function is
$D^a M(t) = \int \theta^a e^{t\theta}\, \mu(d\theta)$, at every $t$ where $M$ is finite. The prior
has only positive values and may be improper. At a whole order the derivative is taken from the
left, and it is the ordinary one below the last point where $M$ is finite. The integral can be
infinite at that last point. The derivative then does not exist, and Lean gives both sides the
value 0. -/
theorem caputoDeriv_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t * θ)) μ)
    (ha : 0 ≤ a) : caputoDeriv a (priorMgf μ) t = ∫ θ, θ ^ a * exp (t * θ) ∂μ := by
  obtain ⟨n, rfl⟩ | h := exists_or_forall_not fun n : ℕ => a = n
  · simp only [caputoDeriv_natCast, iteratedDerivWithin_priorMgf hpos hint n le_rfl, rpow_natCast]
  have hn := lt_natCeil_of_not_whole h
  by_cases hmom : Integrable (fun θ => θ ^ a * exp (t * θ)) μ
  · rw [caputoDeriv_of_not_whole h]
    exact integral_iteratedDeriv_priorMgf hpos hint le_rfl hmom hn
  · rw [integral_undef hmom, caputoDeriv_of_not_whole h, integral_undef fun h' => hmom
      ((integrableOn_iteratedDeriv_priorMgf_iff hpos hint le_rfl hn).1 h'), mul_zero]

end Jumufraktiv
