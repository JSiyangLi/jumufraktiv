import Jumufraktiv.Marginal

/-!
# The posterior

The posterior is the prior weighted by the likelihood and divided by the evidence. Its
moment-generating function and its moments are ratios of derivatives of the moment-generating
function of the prior.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

variable {μ : Measure ℝ} {t t₀ : ℝ} {L : ℝ → ℝ} {ι : Type*}

/-- The posterior of the parameter under the prior $\mu$ and the likelihood $L$. It is the measure
with the density $L(\theta) / \int L\, d\mu$ with respect to the prior. Lean divides by 0 with the
result 0, so it is the zero measure when the evidence is 0 or infinite. -/
noncomputable def posterior (μ : Measure ℝ) (L : ℝ → ℝ) : Measure ℝ :=
  μ.withDensity fun θ => ENNReal.ofReal (L θ / ∫ x, L x ∂μ)

theorem posterior_congr_ae {L' : ℝ → ℝ} (h : L =ᵐ[μ] L') : posterior μ L = posterior μ L' := by
  rw [posterior, integral_congr_ae h]
  exact withDensity_congr_ae (h.mono fun θ hθ => by simp only [hθ])

/-- When the evidence is finite and not 0, the posterior is a probability distribution. The
likelihood is nonnegative. An integral that is not 0 in Lean is finite. -/
theorem isProbabilityMeasure_posterior (hL : 0 ≤ᵐ[μ] L) (hne : ∫ θ, L θ ∂μ ≠ 0) :
    IsProbabilityMeasure (posterior μ L) := by
  refine ⟨?_⟩
  rw [posterior, withDensity_apply _ .univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal ((Integrable.of_integral_ne_zero hne).div_const _)
      (hL.mono fun θ hθ => div_nonneg hθ (integral_nonneg_of_ae hL)),
    integral_div, div_self hne, ENNReal.ofReal_one]

/-- Let the likelihood be nonnegative and measurable. The integral of $f$ over the posterior is
$\int f(\theta)\, L(\theta)\, \mu(d\theta) / \int L\, d\mu$. Lean gives both sides the value 0 when
the evidence is 0 or infinite, or when $f L$ has no finite integral. -/
theorem integral_posterior (hL : 0 ≤ᵐ[μ] L) (hm : AEMeasurable L μ) (f : ℝ → ℝ) :
    ∫ θ, f θ ∂posterior μ L = (∫ θ, f θ * L θ ∂μ) / ∫ θ, L θ ∂μ := by
  rw [posterior, integral_withDensity_eq_integral_toReal_smul₀ (by fun_prop) (by simp),
    ← integral_div]
  refine integral_congr_ae (hL.mono fun θ hθ => ?_)
  simp only [ENNReal.toReal_ofReal (div_nonneg hθ (integral_nonneg_of_ae hL)), smul_eq_mul]
  ring

theorem integrable_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (c : ℝ) (a : ℕ) {b : ℝ} (hb : -b < t₀) : Integrable (kernel c a b) μ := by
  unfold kernel
  simpa only [mul_assoc] using (integrable_pow_mul_exp hpos hint hb a).const_mul c

theorem kernel_nonneg {c : ℝ} (hc : 0 < c) (a : ℕ) (b : ℝ) {θ : ℝ} (hθ : 0 ≤ θ) :
    0 ≤ kernel c a b θ := by
  unfold kernel
  positivity

theorem exp_mul_kernel (r c : ℝ) (a : ℕ) (b θ : ℝ) :
    exp (r * θ) * kernel c a b θ = kernel c a (b - r) θ := by
  rw [kernel, kernel, mul_left_comm, ← exp_add]
  ring_nf

theorem pow_mul_kernel (q : ℕ) (c : ℝ) (a : ℕ) (b θ : ℝ) :
    θ ^ q * kernel c a b θ = kernel c (a + q) b θ := by
  unfold kernel
  ring

theorem integral_posterior_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) {c : ℝ} (hc : 0 < c) (a : ℕ) (b : ℝ)
    (f : ℝ → ℝ) :
    ∫ θ, f θ ∂posterior μ (kernel c a b)
      = (∫ θ, f θ * kernel c a b θ ∂μ) / ∫ θ, kernel c a b θ ∂μ :=
  integral_posterior (hpos.mono fun _ hθ => kernel_nonneg hc a b hθ.le)
    (by unfold kernel; fun_prop) f

theorem measure_Ioi_ne_zero (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0) : μ (Ioi 0) ≠ 0 := by
  have h : Ioi 0 =ᵐ[μ] univ := Filter.eventuallyEqSet_univ.2 hpos
  rwa [measure_congr h, Measure.measure_univ_ne_zero]

theorem integral_pos_of_pos (hnonneg : ∀ᵐ θ ∂μ, 0 ≤ θ) (hμ : μ (Ioi 0) ≠ 0)
    (hL : ∀ θ, 0 ≤ θ → 0 ≤ L θ) (hL' : ∀ θ, 0 < θ → L θ ≠ 0) (hint : Integrable L μ) :
    0 < ∫ θ, L θ ∂μ := by
  rw [integral_pos_iff_support_of_nonneg_ae (hnonneg.mono hL) hint]
  exact (pos_iff_ne_zero.2 hμ).trans_le (measure_mono hL')

/-- The evidence is positive. Let the prior have no negative values and give positive mass to the
positive numbers, let $c > 0$, and let $c\, \theta^a e^{-b\theta}$ have a finite integral. Then
$\int c\, \theta^a e^{-b\theta}\, \mu(d\theta) > 0$. The prior may have mass at 0. -/
theorem integral_kernel_pos (hnonneg : ∀ᵐ θ ∂μ, 0 ≤ θ) (hμ : μ (Ioi 0) ≠ 0) {c : ℝ} (hc : 0 < c)
    {a : ℕ} {b : ℝ} (hint : Integrable (kernel c a b) μ) : 0 < ∫ θ, kernel c a b θ ∂μ :=
  integral_pos_of_pos hnonneg hμ (fun _ => kernel_nonneg hc a b)
    (fun θ hθ => by unfold kernel; positivity) hint

/-- A prior with all of its mass at 0 gives the evidence 0 for every order $a > 0$. For these orders
a prior without negative values has a positive evidence only if it gives mass to positive numbers.
The order 0 is different, because $\theta^0 = 1$ at $\theta = 0$. -/
theorem integral_kernel_dirac_zero (c : ℝ) {a : ℕ} (ha : a ≠ 0) (b : ℝ) :
    ∫ θ, kernel c a b θ ∂Measure.dirac 0 = 0 := by
  simp [kernel, ha]

/-- The derivatives of the moment-generating function are positive. Let the prior have only positive
values and not be the zero measure, and let its moment-generating function be finite at $t_0$. Then
$M^{(n)}(t) > 0$ for every $t < t_0$ and every whole $n$. -/
theorem iteratedDeriv_priorMgf_pos (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
    0 < iteratedDeriv n (priorMgf μ) t := by
  have h := integral_kernel hpos hint 1 n (b := -t) (by simpa)
  rw [neg_neg, one_mul] at h
  exact h ▸ integral_kernel_pos (hpos.mono fun _ => le_of_lt) (measure_Ioi_ne_zero hpos hμ)
    one_pos (integrable_kernel hpos hint 1 n (by simpa))

/-- The posterior under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ is a probability
distribution. The prior has only positive values, is not the zero measure, and may be improper. Its
moment-generating function is finite at some $t_0 > -b$. -/
theorem isProbabilityMeasure_posterior_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) {c : ℝ} (hc : 0 < c) (a : ℕ) {b : ℝ}
    (hb : -b < t₀) : IsProbabilityMeasure (posterior μ (kernel c a b)) :=
  have hnonneg : ∀ᵐ θ ∂μ, 0 ≤ θ := hpos.mono fun _ => le_of_lt
  isProbabilityMeasure_posterior (hnonneg.mono fun _ => kernel_nonneg hc a b)
    (integral_kernel_pos hnonneg (measure_Ioi_ne_zero hpos hμ) hc
      (integrable_kernel hpos hint c a hb)).ne'

/-- The moment-generating function of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$ is $M^{(a)}(r - b) / M^{(a)}(-b)$ at every $r$ with $r - b < t_0$. The prior has only
positive values, and its moment-generating function $M$ is finite at $t_0 > -b$. The denominator is
positive when the prior is not the zero measure. -/
theorem priorMgf_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    {c : ℝ} (hc : 0 < c) (a : ℕ) {b r : ℝ} (hb : -b < t₀) (hr : r - b < t₀) :
    priorMgf (posterior μ (kernel c a b)) r
      = iteratedDeriv a (priorMgf μ) (r - b) / iteratedDeriv a (priorMgf μ) (-b) := by
  rw [priorMgf, integral_posterior_kernel hpos hc]
  simp only [exp_mul_kernel, integral_kernel hpos hint c a hb,
    integral_kernel hpos hint c a (b := b - r) (by linarith), neg_sub, mul_div_mul_left _ _ hc.ne']

/-- The $q$-th moment of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$
is $M^{(a + q)}(-b) / M^{(a)}(-b)$ for every whole $q$. The prior has only positive values, and its
moment-generating function $M$ is finite at some $t_0 > -b$. The denominator is positive when the
prior is not the zero measure. -/
theorem integral_pow_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) {c : ℝ} (hc : 0 < c) (a q : ℕ) {b : ℝ}
    (hb : -b < t₀) :
    ∫ θ, θ ^ q ∂posterior μ (kernel c a b)
      = iteratedDeriv (a + q) (priorMgf μ) (-b) / iteratedDeriv a (priorMgf μ) (-b) := by
  simp only [integral_posterior_kernel hpos hc, pow_mul_kernel, integral_kernel hpos hint c _ hb,
    mul_div_mul_left _ _ hc.ne']

/-- The moment-generating function of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$, up to the last finite point. Let the prior have only positive values, and let the
integrals of $e^{t_0\theta}$ and $\theta^a e^{t_0\theta}$ over it be finite. Then for $-b \le t_0$
and $r - b \le t_0$ the value at $r$ is $M^{(a)}(r - b) / M^{(a)}(-b)$, where a derivative at $t_0$
is the derivative from the left. The denominator is $\int \theta^a e^{-b\theta}\, \mu(d\theta)$. It
is positive when the prior is not the zero measure. For a heavy-tailed prior and $t_0 = 0$ this
covers $r = b$. -/
theorem priorMgf_posterior_boundary (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) {c : ℝ} (hc : 0 < c) (a : ℕ) {b r : ℝ}
    (hmom : Integrable (fun θ => θ ^ a * exp (t₀ * θ)) μ) (hb : -b ≤ t₀) (hr : r - b ≤ t₀) :
    priorMgf (posterior μ (kernel c a b)) r
      = iteratedDerivWithin a (priorMgf μ) (Iic t₀) (r - b)
        / iteratedDerivWithin a (priorMgf μ) (Iic t₀) (-b) := by
  have h {s : ℝ} (hs : -s ≤ t₀) :
      ∫ θ, kernel c a s θ ∂μ = c * iteratedDerivWithin a (priorMgf μ) (Iic t₀) (-s) := by
    simp only [kernel, mul_assoc, integral_const_mul,
      iteratedDerivWithin_priorMgf hpos hint hmom hs]
  rw [priorMgf, integral_posterior_kernel hpos hc]
  simp only [exp_mul_kernel, h hb, h (s := b - r) (by linarith), neg_sub,
    mul_div_mul_left _ _ hc.ne']

/-- Let the prior have only positive values, and let $e^{-b\theta}$ and $\theta^{a+q} e^{-b\theta}$
have finite integrals. Then the $q$-th moment of the posterior under the likelihood
$c\, \theta^a e^{-b\theta}$ with $c > 0$ is $M^{(a + q)}(-b) / M^{(a)}(-b)$ with derivatives from
the left. The denominator is $\int \theta^a e^{-b\theta}\, \mu(d\theta)$. It is positive when the
prior is not the zero measure. This covers $b = 0$ under a heavy-tailed prior. -/
theorem integral_pow_posterior_boundary (hpos : ∀ᵐ θ ∂μ, 0 < θ) {c : ℝ} (hc : 0 < c) (a q : ℕ)
    {b : ℝ} (hint : Integrable (fun θ => exp (-b * θ)) μ)
    (hmom : Integrable (fun θ => θ ^ (a + q) * exp (-b * θ)) μ) :
    ∫ θ, θ ^ q ∂posterior μ (kernel c a b)
      = iteratedDerivWithin (a + q) (priorMgf μ) (Iic (-b)) (-b)
        / iteratedDerivWithin a (priorMgf μ) (Iic (-b)) (-b) := by
  simp only [integral_posterior_kernel hpos hc, pow_mul_kernel,
    integral_kernel_boundary hpos c _ hint hmom,
    integral_kernel_boundary hpos c a hint (integrable_pow_of_le hpos hint hmom (by simp) le_rfl),
    mul_div_mul_left _ _ hc.ne']

/-- The posterior given Poisson counts $y_i$ with means $E_i\theta$ is the posterior under the
likelihood $c\, \theta^a e^{-b\theta}$ with $c = \prod_i E_i^{y_i} / y_i!$, $a = \sum_i y_i$ and
$b = \sum_i E_i$. The prior has only positive values. -/
theorem posterior_prod_poisson (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (E : ι → ℝ≥0) (y : ι → ℕ) :
    posterior μ (fun θ => ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i})
      = posterior μ (kernel (∏ i ∈ s, (E i : ℝ) ^ y i / (y i) !) (∑ i ∈ s, y i)
          (∑ i ∈ s, (E i : ℝ))) :=
  posterior_congr_ae (prod_poisson_ae_eq_kernel hpos s E y)

end Jumufraktiv
