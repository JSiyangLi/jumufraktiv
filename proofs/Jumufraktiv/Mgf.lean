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

variable {μ : Measure ℝ} {a t t₀ : ℝ}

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

/-- Let the prior have only positive values, and let its moment-generating function $M$ be finite at
$t_0$. Then $\int \theta^a e^{t\theta}\, \mu(d\theta)$ is finite for every $t < t_0$ and every real
$a \ge 0$. Only at the last point where $M$ is finite can this integral be infinite. -/
theorem integrable_rpow_mul_exp (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (ha : 0 ≤ a) :
    Integrable (fun θ => θ ^ a * exp (t * θ)) μ :=
  integrable_rpow_mul_exp_of_mem_interior_integrableExpSet
    (mem_interior_integrableExpSet hpos hint ht) ha

/-- If the integrals of $e^{t\theta}$ and $\theta^{a'} e^{t\theta}$ over a prior with only positive
values are finite, then so is the integral of $\theta^a e^{t\theta}$ for every real $0 \le a \le
a'$. The orders $a \ge 0$ with a finite integral at $t$ therefore form an interval that starts at 0.
At $t = 0$ these integrals are the moments of the prior. -/
theorem integrable_rpow_of_le (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t * θ)) μ)
    {a' : ℝ} (hmom : Integrable (fun θ => θ ^ a' * exp (t * θ)) μ) (ha : 0 ≤ a) (haa' : a ≤ a') :
    Integrable (fun θ => θ ^ a * exp (t * θ)) μ := by
  refine (hint.add hmom).mono' (by fun_prop) (hpos.mono fun θ hθ => ?_)
  rw [norm_of_nonneg (by positivity), Pi.add_apply, ← one_add_mul]
  have : θ ^ a ≤ 1 + θ ^ a' := by
    obtain h | h := le_total θ 1
    · exact (rpow_le_one hθ.le h ha).trans (le_add_of_nonneg_right (by positivity))
    · exact (rpow_le_rpow_of_exponent_le h haa').trans (le_add_of_nonneg_left zero_le_one)
  gcongr

theorem integrable_pow_mul_exp (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
    Integrable (fun θ => θ ^ n * exp (t * θ)) μ := by
  simpa using integrable_rpow_mul_exp hpos hint ht n.cast_nonneg

theorem iteratedDeriv_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
    iteratedDeriv n (priorMgf μ) t = ∫ θ, θ ^ n * exp (t * θ) ∂μ :=
  iteratedDeriv_mgf (mem_interior_integrableExpSet hpos hint ht) n

/-- Let the prior have only positive values. Below a point $t_0$ where $M$ is finite, the derivative
of whole order $n$ from the left is the ordinary $n$-th derivative of $M$. -/
theorem caputoDeriv_natCast_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
    caputoDeriv n (priorMgf μ) t = iteratedDeriv n (priorMgf μ) t :=
  caputoDeriv_natCast_of_contDiffAt
    (analyticAt_mgf (mem_interior_integrableExpSet hpos hint ht)).contDiffAt

theorem tendsto_integral_mul_exp (hpos : ∀ᵐ θ ∂μ, 0 < θ) {f : ℝ → ℝ}
    (hf : Integrable (fun θ => f θ * exp (t * θ)) μ) :
    Tendsto (fun s => ∫ θ, f θ * exp (s * θ) ∂μ) (𝓝[≤] t) (𝓝 (∫ θ, f θ * exp (t * θ) ∂μ)) := by
  have hm (s : ℝ) : AEStronglyMeasurable (fun θ => f θ * exp (s * θ)) μ :=
    (hf.1.mul (by fun_prop : AEStronglyMeasurable (fun θ => exp ((s - t) * θ)) μ)).congr
      (.of_forall fun θ => by simp only [Pi.mul_apply, mul_assoc, ← exp_add]; ring_nf)
  refine tendsto_integral_filter_of_dominated_convergence (fun θ => ‖f θ * exp (t * θ)‖)
    (.of_forall hm) ?_ hf.norm (.of_forall fun θ =>
      ((by fun_prop : Continuous fun s => f θ * exp (s * θ)).tendsto t).mono_left
        nhdsWithin_le_nhds)
  filter_upwards [self_mem_nhdsWithin] with s (hs : s ≤ t)
  filter_upwards [hpos] with θ hθ
  simp only [norm_mul, norm_of_nonneg (exp_pos _).le]
  gcongr

theorem hasDerivWithinAt_integral_pow_mul_exp (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t * θ)) μ) {n : ℕ}
    (hmom : Integrable (fun θ => θ ^ (n + 1) * exp (t * θ)) μ) :
    HasDerivWithinAt (fun s => ∫ θ, θ ^ n * exp (s * θ) ∂μ) (∫ θ, θ ^ (n + 1) * exp (t * θ) ∂μ)
      (Iic t) t := by
  have hd {s : ℝ} (hs : s < t) := hasDerivAt_integral_pow_mul_exp_real (X := id)
    (mem_interior_integrableExpSet hpos hint hs) n
  have hn : Integrable (fun θ => θ ^ n * exp (t * θ)) μ := by
    simpa using integrable_rpow_of_le hpos hint (a := n) (a' := (n + 1 : ℕ))
      (by simpa only [rpow_natCast]) n.cast_nonneg (by simp)
  refine hasDerivWithinAt_Iic_of_tendsto_deriv (s := Iio t)
    (fun s hs => (hd hs).differentiableAt.differentiableWithinAt)
    ((tendsto_integral_mul_exp hpos hn).mono_left (nhdsWithin_mono t Iio_subset_Iic_self))
    self_mem_nhdsWithin (((tendsto_integral_mul_exp hpos hmom).mono_left
      (nhdsWithin_mono t Iio_subset_Iic_self)).congr' ?_)
  filter_upwards [self_mem_nhdsWithin] with s hs
  exact (hd hs).deriv.symm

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
  have hlt (n : ℕ) {s : ℝ} (hs : s < t₀) :
      iteratedDerivWithin n (priorMgf μ) (Iic t₀) s = ∫ θ, θ ^ n * exp (s * θ) ∂μ := by
    rw [← iteratedDeriv_priorMgf hpos hint hs]
    exact iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_Iic t₀)
      (analyticAt_mgf (mem_interior_integrableExpSet hpos hint hs)).contDiffAt hs.le
  obtain ht | rfl := ht.lt_or_eq
  · exact hlt n ht
  induction n with
  | zero => simp [priorMgf]
  | succ n ih =>
    have hE : EqOn (iteratedDerivWithin n (priorMgf μ) (Iic t))
        (fun s => ∫ θ, θ ^ n * exp (s * θ) ∂μ) (Iic t) := fun s hs =>
      (mem_Iic.1 hs).lt_or_eq.elim (hlt n) fun h => h ▸ ih
    rw [iteratedDerivWithin_succ, derivWithin_congr hE ih]
    by_cases hmom : Integrable (fun θ => θ ^ (n + 1) * exp (t * θ)) μ
    · exact (hasDerivWithinAt_integral_pow_mul_exp hpos hint hmom).derivWithin
        (uniqueDiffOn_Iic _ _ self_mem_Iic)
    · rw [integral_undef hmom, derivWithin_zero_of_not_differentiableWithinAt fun h => hmom
        (integrable_of_hasDerivWithinAt hpos hint h.hasDerivWithinAt)]

/-- Let the prior have only positive values, and let $M$ be finite at $t$. The $n$-th derivative of
$M$ on $(-\infty, t]$ has a derivative from the left at $t$ exactly when $\int \theta^{n+1}
e^{t\theta}\, \mu(d\theta)$ is finite. At $t = 0$ the derivative of order $n + 1$ therefore exists
exactly when the prior has a finite moment of order $n + 1$. If a derivative of lower order does not
exist at $t$, Lean gives it the value 0, and the statement still holds. -/
theorem differentiableWithinAt_iteratedDerivWithin_priorMgf_iff (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t * θ)) μ) (n : ℕ) :
    DifferentiableWithinAt ℝ (iteratedDerivWithin n (priorMgf μ) (Iic t)) (Iic t) t
      ↔ Integrable (fun θ => θ ^ (n + 1) * exp (t * θ)) μ := by
  have h : EqOn (iteratedDerivWithin n (priorMgf μ) (Iic t)) (fun s => ∫ θ, θ ^ n * exp (s * θ) ∂μ)
      (Iic t) := fun s hs => iteratedDerivWithin_priorMgf hpos hint n hs
  refine ⟨fun hd => integrable_of_hasDerivWithinAt hpos hint (DifferentiableWithinAt.congr hd
    h.symm (h self_mem_Iic).symm).hasDerivWithinAt, fun hm => ?_⟩
  exact .congr (hasDerivWithinAt_integral_pow_mul_exp hpos hint hm).differentiableWithinAt
    h (h self_mem_Iic)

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

/-- The derivative of every real order $a$ of the moment-generating function is $D^a M(t) = \int
\theta^a e^{t\theta}\, \mu(d\theta)$, at every $t$ where $M$ is finite. The prior has only positive
values and may be improper. At a whole order the derivative is taken from the left, and it is the
ordinary one below the last point where $M$ is finite. For $a \ge 0$ the integral can be infinite
only at that last point. The derivative then does not exist, and Lean gives both sides the value 0.
For $a < 0$ the left side is a fractional integral of $M$, and the formula gives negative moments.
It has the value 0 in Lean where such a moment is infinite, which depends on the mass of the prior
close to 0. -/
theorem caputoDeriv_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t * θ)) μ)
    (a : ℝ) : caputoDeriv a (priorMgf μ) t = ∫ θ, θ ^ a * exp (t * θ) ∂μ := by
  obtain ⟨n, rfl⟩ | h := exists_or_forall_not fun n : ℕ => a = n
  · simp only [caputoDeriv_natCast, iteratedDerivWithin_priorMgf hpos hint n le_rfl, rpow_natCast]
  have hn := lt_natCeil_of_not_whole h
  by_cases hmom : Integrable (fun θ => θ ^ a * exp (t * θ)) μ
  · rw [caputoDeriv_of_not_whole h]
    exact integral_iteratedDeriv_priorMgf hpos hint le_rfl hmom hn
  · rw [integral_undef hmom, caputoDeriv_of_not_whole h, integral_undef fun h' => hmom
      ((integrableOn_iteratedDeriv_priorMgf_iff hpos hint le_rfl hn).1 h'), mul_zero]

/-- A prior of finite mass on positive values, such as a probability distribution, has a finite
moment-generating function at every $t \le 0$. -/
theorem integrable_exp_of_nonpos [IsFiniteMeasure μ] (hpos : ∀ᵐ θ ∂μ, 0 < θ) (ht : t ≤ 0) :
    Integrable (fun θ => exp (t * θ)) μ :=
  integrable_exp_of_le hpos (t₀ := 0) (by simp) ht

theorem measure_Ioi_ne_zero (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0) : μ (Ioi 0) ≠ 0 := by
  have h : Ioi 0 =ᵐ[μ] univ := Filter.eventuallyEqSet_univ.2 hpos
  rwa [measure_congr h, Measure.measure_univ_ne_zero]

theorem integral_pos_iff_integrable {f : ℝ → ℝ} (hnonneg : ∀ᵐ θ ∂μ, 0 ≤ θ) (hμ : μ (Ioi 0) ≠ 0)
    (hf : ∀ θ, 0 ≤ θ → 0 ≤ f θ) (hf' : ∀ θ, 0 < θ → 0 < f θ) :
    0 < ∫ θ, f θ ∂μ ↔ Integrable f μ := by
  refine ⟨fun h => .of_integral_ne_zero h.ne', fun h => ?_⟩
  rw [integral_pos_iff_support_of_nonneg_ae (hnonneg.mono hf) h]
  exact (pos_iff_ne_zero.2 hμ).trans_le (measure_mono fun θ hθ => (hf' θ hθ).ne')

/-- The derivatives of $M$ are positive. Let the prior have only positive values and not be the zero
measure, and let $M$ be finite at $t$. Then $D^a M(t) > 0$ exactly when
$\int \theta^a e^{t\theta}\, \mu(d\theta)$ is finite. By `integrable_rpow_mul_exp` this holds for
$a \ge 0$ at every $t$ below the last point where $M$ is finite. Otherwise Lean gives $D^a M(t)$ the
value 0. -/
theorem caputoDeriv_priorMgf_pos_iff (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0)
    (hint : Integrable (fun θ => exp (t * θ)) μ) (a : ℝ) :
    0 < caputoDeriv a (priorMgf μ) t ↔ Integrable (fun θ => θ ^ a * exp (t * θ)) μ := by
  rw [caputoDeriv_priorMgf hpos hint a]
  exact integral_pos_iff_integrable (hpos.mono fun _ => le_of_lt) (measure_Ioi_ne_zero hpos hμ)
    (fun θ hθ => by positivity) (fun θ hθ => by positivity)

end Jumufraktiv
