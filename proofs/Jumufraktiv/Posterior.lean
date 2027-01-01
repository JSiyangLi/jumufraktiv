import Jumufraktiv.Evidence
import Jumufraktiv.Priors.Density

/-!
# The posterior

The posterior is the prior weighted by the likelihood and divided by the evidence. Its
moment-generating function and its moments are ratios of derivatives of the moment-generating
function of the prior, at every point where that function is finite.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

section Definition

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {L : Ω → ℝ}

/-- The posterior of the parameter under the prior $\mu$ and the likelihood $L$. It is the measure
with the density $L(\theta) / \int L\, d\mu$ with respect to the prior. The parameter can be a
number or a vector. Lean divides by 0 with the result 0, so it is the zero measure when the evidence
is 0 or infinite. -/
noncomputable def posterior (μ : Measure Ω) (L : Ω → ℝ) : Measure Ω :=
  μ.withDensity fun θ => ENNReal.ofReal (L θ / ∫ x, L x ∂μ)

theorem posterior_congr_ae {L' : Ω → ℝ} (h : L =ᵐ[μ] L') : posterior μ L = posterior μ L' := by
  rw [posterior, integral_congr_ae h]
  exact withDensity_congr_ae (h.mono fun θ hθ => by simp only [hθ])

/-- Let the likelihood be nonnegative. The posterior is a probability distribution exactly when the
evidence is finite and not 0. In Lean this condition is that the integral is not 0, because an
infinite integral has the value 0. -/
theorem isProbabilityMeasure_posterior_iff (hL : 0 ≤ᵐ[μ] L) :
    IsProbabilityMeasure (posterior μ L) ↔ ∫ θ, L θ ∂μ ≠ 0 := by
  refine ⟨fun h h0 => IsProbabilityMeasure.ne_zero (posterior μ L) (by simp [posterior, h0]),
    fun hne => ⟨?_⟩⟩
  rw [posterior, withDensity_apply _ .univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal ((Integrable.of_integral_ne_zero hne).div_const _)
      (hL.mono fun θ hθ => div_nonneg hθ (integral_nonneg_of_ae hL)),
    integral_div, div_self hne, ENNReal.ofReal_one]

/-- Let the likelihood be nonnegative and measurable. The integral of $f$ over the posterior is
$\int f(\theta)\, L(\theta)\, \mu(d\theta) / \int L\, d\mu$. Lean gives both sides the value 0 when
the evidence is 0 or infinite, or when $f L$ has no finite integral. -/
theorem integral_posterior (hL : 0 ≤ᵐ[μ] L) (hm : AEMeasurable L μ) (f : Ω → ℝ) :
    ∫ θ, f θ ∂posterior μ L = (∫ θ, f θ * L θ ∂μ) / ∫ θ, L θ ∂μ := by
  rw [posterior, integral_withDensity_ofReal (by fun_prop) (hL.mono fun θ hθ =>
    div_nonneg hθ (integral_nonneg_of_ae hL)), ← integral_div]
  exact integral_congr_ae (.of_forall fun θ => by ring)

/-- Let the likelihood be nonnegative and the evidence finite and not 0. A function $f$ has a finite
integral over the posterior exactly when $f L$ has a finite integral over the prior. -/
theorem integrable_posterior_iff (hL : 0 ≤ᵐ[μ] L) (hne : ∫ θ, L θ ∂μ ≠ 0) (f : Ω → ℝ) :
    Integrable f (posterior μ L) ↔ Integrable (fun θ => f θ * L θ) μ := by
  have hm := (Integrable.of_integral_ne_zero hne).1.aemeasurable
  rw [posterior, integrable_withDensity_ofReal_iff (by fun_prop) (hL.mono fun θ hθ =>
    div_nonneg hθ (integral_nonneg_of_ae hL)),
    ← integrable_mul_const_iff (inv_ne_zero hne).isUnit (fun θ => f θ * L θ)]
  exact integrable_congr (.of_forall fun θ => by ring)

/-- The density of the posterior. If the prior has the density $f \ge 0$ with respect to a measure
$\nu$, such as length, then the posterior has the density $f(\theta)\, L(\theta) / p$ with
respect to $\nu$, where $p = \int f L\, d\nu$ is the evidence. The functions $f$ and $L$ are
measurable. The prior may be improper, and the parameter can be a vector. If $p$ is infinite, both
sides are the zero measure in Lean. -/
theorem posterior_withDensity {ν : Measure Ω} {f : Ω → ℝ} (hf : 0 ≤ᵐ[ν] f)
    (hmf : AEMeasurable f ν) (hL : AEMeasurable L ν) :
    posterior (ν.withDensity fun θ => ENNReal.ofReal (f θ)) L
      = ν.withDensity fun θ => ENNReal.ofReal (f θ * L θ / ∫ x, f x * L x ∂ν) := by
  rw [posterior, integral_withDensity_ofReal hmf hf, ← withDensity_mul₀ (by fun_prop) (by fun_prop)]
  exact withDensity_congr_ae (hf.mono fun θ hθ => by
    rw [Pi.mul_apply, ← ENNReal.ofReal_mul hθ, ← mul_div_assoc])

end Definition

variable {μ : Measure ℝ} {a b c t₀ : ℝ} {L : ℝ → ℝ} {ι : Type*}

/-- The evidence $\int c\, \theta^a e^{-b\theta}\, \mu(d\theta)$ with a real $a \ge 0$ is finite if
the moment-generating function of the prior is finite at some $t_0 > -b$. The prior has only
positive values. -/
theorem integrable_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (c : ℝ) (ha : 0 ≤ a) (hb : -b < t₀) : Integrable (kernel c a b) μ := by
  unfold kernel
  simpa only [mul_assoc] using (integrable_rpow_mul_exp hpos hint hb ha).const_mul c

theorem measurable_kernel (c a b : ℝ) : Measurable (kernel c a b) := by
  unfold kernel
  fun_prop

theorem kernel_nonneg (hc : 0 ≤ c) (a b : ℝ) {θ : ℝ} (hθ : 0 ≤ θ) : 0 ≤ kernel c a b θ := by
  unfold kernel
  positivity

theorem kernel_nonneg_ae (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 ≤ c) : 0 ≤ᵐ[μ] kernel c a b :=
  hpos.mono fun _ hθ => kernel_nonneg hc a b hθ.le

theorem integral_posterior_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 ≤ c) (f : ℝ → ℝ) :
    ∫ θ, f θ ∂posterior μ (kernel c a b)
      = (∫ θ, f θ * kernel c a b θ ∂μ) / ∫ θ, kernel c a b θ ∂μ :=
  integral_posterior (kernel_nonneg_ae hpos hc) (measurable_kernel c a b).aemeasurable f

theorem exp_mul_kernel (r c a b θ : ℝ) : exp (r * θ) * kernel c a b θ = kernel c a (b - r) θ := by
  rw [kernel, kernel, mul_left_comm, ← exp_add]
  ring_nf

theorem rpow_mul_kernel (q c a b : ℝ) {θ : ℝ} (hθ : 0 < θ) :
    θ ^ q * kernel c a b θ = kernel c (a + q) b θ := by
  rw [kernel, kernel, rpow_add hθ]
  ring

/-- The evidence $\int c\, \theta^a e^{-b\theta}\, \mu(d\theta)$ is positive exactly when it is
finite. The prior has no negative values and gives positive mass to the positive numbers, and it may
have mass at 0. The number $c$ is positive, and $a$ and $b$ are any real numbers. If the evidence is
infinite, Lean gives the integral the value 0. For $a < 0$ Lean gives the likelihood at $\theta = 0$
the value 0, so the result has its usual meaning for a prior without mass at 0. -/
theorem integral_kernel_pos_iff (hnonneg : ∀ᵐ θ ∂μ, 0 ≤ θ) (hμ : μ (Ioi 0) ≠ 0) (hc : 0 < c) :
    0 < ∫ θ, kernel c a b θ ∂μ ↔ Integrable (kernel c a b) μ :=
  integral_pos_iff_integrable hnonneg hμ (fun _ => kernel_nonneg hc.le a b)
    fun θ hθ => by unfold kernel; positivity

/-- A prior with all of its mass at 0 gives the evidence 0 for every order $a \ne 0$. For an order
$a > 0$ a prior without negative values has a positive evidence only if it gives mass to positive
numbers. The order 0 is different, because $\theta^0 = 1$ at $\theta = 0$. For $a < 0$ the
likelihood is infinite at $\theta = 0$, where Lean gives $\theta^a$ the value 0. -/
theorem integral_kernel_dirac_zero (c : ℝ) (ha : a ≠ 0) (b : ℝ) :
    ∫ θ, kernel c a b θ ∂Measure.dirac 0 = 0 := by
  simp [kernel, zero_rpow ha]

/-- The posterior under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ is a probability
distribution exactly when the evidence $\int c\, \theta^a e^{-b\theta}\, \mu(d\theta)$ is finite.
The prior has no negative values, gives positive mass to the positive numbers, and may be improper.
The result `integrable_kernel` gives a condition for a finite evidence. If the evidence is infinite,
the posterior in Lean is the zero measure. For $a < 0$ the result has its usual meaning for a prior
without mass at 0. -/
theorem isProbabilityMeasure_posterior_kernel_iff (hnonneg : ∀ᵐ θ ∂μ, 0 ≤ θ)
    (hμ : μ (Ioi 0) ≠ 0) (hc : 0 < c) :
    IsProbabilityMeasure (posterior μ (kernel c a b)) ↔ Integrable (kernel c a b) μ := by
  have h : 0 ≤ᵐ[μ] kernel c a b := hnonneg.mono fun _ => kernel_nonneg hc.le a b
  rw [← integral_kernel_pos_iff hnonneg hμ hc, isProbabilityMeasure_posterior_iff h,
    (integral_nonneg_of_ae h).lt_iff_ne']

theorem integral_posterior_eq_div (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) {f : ℝ → ℝ} {a' b' N D : ℝ}
    (hf : ∀ θ, 0 < θ → f θ * kernel c a b θ = kernel c a' b' θ)
    (hN : ∫ θ, kernel c a' b' θ ∂μ = c * N) (hD : ∫ θ, kernel c a b θ ∂μ = c * D) :
    ∫ θ, f θ ∂posterior μ (kernel c a b) = N / D := by
  rw [integral_posterior_kernel hpos hc.le, integral_congr_ae (hpos.mono hf), hN, hD,
    mul_div_mul_left _ _ hc.ne']

/-- The moment-generating function of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$ and a real $a$ is $D^a M(r - b) / D^a M(-b)$ at $r$. The prior has only positive
values, and its moment-generating function $M$ is finite at $-b$ and at $r - b$. The denominator is
the evidence divided by $c$. It is positive when the evidence is finite and the prior is not the
zero measure. Lean gives an infinite integral the value 0, so the formula describes the posterior
only when $D^a M(-b)$ is not 0. -/
theorem priorMgf_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) (a : ℝ) {r : ℝ}
    (hb : Integrable (fun θ => exp (-b * θ)) μ) (hr : Integrable (fun θ => exp ((r - b) * θ)) μ) :
    priorMgf (posterior μ (kernel c a b)) r
      = caputoDeriv a (priorMgf μ) (r - b) / caputoDeriv a (priorMgf μ) (-b) := by
  rw [← neg_sub b r] at hr ⊢
  exact integral_posterior_eq_div hpos hc (fun θ _ => exp_mul_kernel r c a b θ)
    (integral_kernel hpos c a hr) (integral_kernel hpos c a hb)

/-- The moment of real order $q$ of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$ and a real $a$ is $\int \theta^q\, \mathrm{post}(d\theta) = D^{a+q} M(-b) / D^a M(-b)$
for every real $q$, which may be negative. The prior has only positive values, and its
moment-generating function $M$ is finite at $-b$. This includes $b = 0$ under a heavy-tailed prior,
where a moment can be infinite. Lean gives an infinite integral the value 0. The denominator is the
evidence divided by $c$. It is positive when the evidence is finite and the prior is not the zero
measure. -/
theorem integral_rpow_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) (a q : ℝ)
    (hint : Integrable (fun θ => exp (-b * θ)) μ) :
    ∫ θ, θ ^ q ∂posterior μ (kernel c a b)
      = caputoDeriv (a + q) (priorMgf μ) (-b) / caputoDeriv a (priorMgf μ) (-b) :=
  integral_posterior_eq_div hpos hc (fun _ => rpow_mul_kernel q c a b)
    (integral_kernel hpos c _ hint) (integral_kernel hpos c a hint)

/-- Let the evidence of the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ be finite, for a
prior with only positive values. The moment of real order $q$ of the posterior is finite exactly
when $\int \theta^{a+q} e^{-b\theta}\, \mu(d\theta)$ is finite. At $b = 0$ this is the moment of
order $a + q$ of the prior. -/
theorem integrable_rpow_posterior_iff (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c)
    (hev : Integrable (kernel c a b) μ) (q : ℝ) :
    Integrable (fun θ => θ ^ q) (posterior μ (kernel c a b))
      ↔ Integrable (fun θ => θ ^ (a + q) * exp (-b * θ)) μ := by
  obtain rfl | hμ := eq_or_ne μ 0
  · simp [posterior]
  have hnonneg : ∀ᵐ θ ∂μ, 0 ≤ θ := hpos.mono fun _ => le_of_lt
  rw [integrable_posterior_iff (kernel_nonneg_ae hpos hc.le)
    ((integral_kernel_pos_iff hnonneg (measure_Ioi_ne_zero hpos hμ) hc).2 hev).ne',
    integrable_congr (hpos.mono fun _ => rpow_mul_kernel q c a b)]
  unfold kernel
  simpa only [mul_assoc] using integrable_const_mul_iff hc.ne'.isUnit _

/-- The posterior given Poisson counts $y_i$ with means $E_i\theta$ is the posterior under the
likelihood $c\, \theta^a e^{-b\theta}$ with $c = \prod_i E_i^{y_i} / y_i!$, $a = \sum_i y_i$ and
$b = \sum_i E_i$. The prior has only positive values. -/
theorem posterior_prod_poisson (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (E : ι → ℝ≥0) (y : ι → ℕ) :
    posterior μ (fun θ => ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i})
      = posterior μ (kernel (∏ i ∈ s, (E i : ℝ) ^ y i / (y i) !) (∑ i ∈ s, (y i : ℝ))
          (∑ i ∈ s, (E i : ℝ))) :=
  posterior_congr_ae (prod_poisson_ae_eq_kernel hpos s E y)

/-- The posterior given observations $y_i > 0$ from gamma distributions with known shapes
$\alpha_i$ and the unknown rate $\theta$ is the posterior under the likelihood
$c\, \theta^a e^{-b\theta}$ with $c = \prod_i y_i^{\alpha_i-1} / \Gamma(\alpha_i)$,
$a = \sum_i \alpha_i$ and $b = \sum_i y_i$. The prior has only positive values. -/
theorem posterior_prod_gammaPDFReal (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (α y : ι → ℝ)
    (hy : ∀ i ∈ s, 0 < y i) :
    posterior μ (fun θ => ∏ i ∈ s, gammaPDFReal (α i) θ (y i))
      = posterior μ (kernel (∏ i ∈ s, y i ^ (α i - 1) / Gamma (α i)) (∑ i ∈ s, α i)
          (∑ i ∈ s, y i)) :=
  posterior_congr_ae (prod_gammaPDFReal_ae_eq hpos s α y hy)

end Jumufraktiv
