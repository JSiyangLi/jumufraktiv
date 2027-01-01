import Jumufraktiv.Fractional.Marginal
import Jumufraktiv.Posterior

/-!
# The posterior at a fractional order

These are the results of `Posterior.lean` for a likelihood `c θᵃ exp(-b θ)` with a real number `a`,
and for moments of the posterior of any real order.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real

variable {μ : Measure ℝ} {a b c r t t₀ : ℝ}

theorem realKernel_nonneg (hc : 0 < c) (a b : ℝ) {θ : ℝ} (hθ : 0 ≤ θ) : 0 ≤ realKernel c a b θ := by
  unfold realKernel
  positivity

theorem exp_mul_realKernel (r c a b θ : ℝ) :
    exp (r * θ) * realKernel c a b θ = realKernel c a (b - r) θ := by
  rw [realKernel, realKernel, mul_left_comm, ← exp_add]
  ring_nf

theorem rpow_mul_realKernel (q c a b : ℝ) {θ : ℝ} (hθ : 0 < θ) :
    θ ^ q * realKernel c a b θ = realKernel c (a + q) b θ := by
  rw [realKernel, realKernel, rpow_add hθ]
  ring

theorem integral_posterior_eq_div (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) {f : ℝ → ℝ} {a' b' N D : ℝ}
    (hf : ∀ θ, 0 < θ → f θ * realKernel c a b θ = realKernel c a' b' θ)
    (hN : ∫ θ, realKernel c a' b' θ ∂μ = c * N) (hD : ∫ θ, realKernel c a b θ ∂μ = c * D) :
    ∫ θ, f θ ∂posterior μ (realKernel c a b) = N / D := by
  rw [integral_posterior (hpos.mono fun _ hθ => realKernel_nonneg hc a b hθ.le)
    (by unfold realKernel; fun_prop) f, integral_congr_ae (hpos.mono hf), hN, hD,
    mul_div_mul_left _ _ hc.ne']

/-- The evidence of the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ and a real $a \ge 0$ is
positive. The prior has only positive values and is not the zero measure, and its moment-generating
function is finite at some $t_0 > -b$. -/
theorem integral_realKernel_pos (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (hc : 0 < c) (ha : 0 ≤ a) (hb : -b < t₀) :
    0 < ∫ θ, realKernel c a b θ ∂μ :=
  integral_pos_of_pos (hpos.mono fun _ => le_of_lt) (measure_Ioi_ne_zero hpos hμ)
    (fun _ => realKernel_nonneg hc a b) (fun θ hθ => by unfold realKernel; positivity)
    (integrable_realKernel hpos hint c ha hb)

/-- The derivatives of the moment-generating function of every real order $a \ge 0$ are positive.
Let the prior have only positive values and not be the zero measure, and let its moment-generating
function be finite at $t_0$. Then $D^a M(t) > 0$ for every $t < t_0$. -/
theorem caputoDeriv_priorMgf_pos (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ha : 0 ≤ a) (ht : t < t₀) :
    0 < caputoDeriv a (priorMgf μ) t := by
  have h := integral_realKernel_pos hpos hμ hint one_pos ha (b := -t) (by simpa)
  rwa [integral_realKernel hpos hint 1 ha (by simpa), neg_neg, one_mul] at h

/-- The posterior under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ and a real $a \ge 0$
is a probability distribution. The prior has only positive values, is not the zero measure, and may
be improper. Its moment-generating function is finite at some $t_0 > -b$. -/
theorem isProbabilityMeasure_posterior_realKernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hμ : μ ≠ 0)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (hc : 0 < c) (ha : 0 ≤ a) (hb : -b < t₀) :
    IsProbabilityMeasure (posterior μ (realKernel c a b)) :=
  isProbabilityMeasure_posterior (hpos.mono fun _ hθ => realKernel_nonneg hc a b hθ.le)
    (integral_realKernel_pos hpos hμ hint hc ha hb).ne'

/-- The moment-generating function of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$ and a real $a \ge 0$ is $D^a M(r - b) / D^a M(-b)$ at every $r$ with $r - b < t_0$. The
prior has only positive values, and its moment-generating function $M$ is finite at $t_0 > -b$. The
denominator is positive when the prior is not the zero measure. -/
theorem priorMgf_posterior_realKernel (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (hc : 0 < c) (ha : 0 ≤ a) (hb : -b < t₀)
    (hr : r - b < t₀) :
    priorMgf (posterior μ (realKernel c a b)) r
      = caputoDeriv a (priorMgf μ) (r - b) / caputoDeriv a (priorMgf μ) (-b) := by
  rw [← neg_sub b r] at hr ⊢
  exact integral_posterior_eq_div hpos hc (fun θ _ => exp_mul_realKernel r c a b θ)
    (integral_realKernel hpos hint c ha hr) (integral_realKernel hpos hint c ha hb)

/-- The moment of real order $q$ of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$ and a real $a \ge 0$ is
$\int \theta^q\, \mathrm{post}(d\theta) = D^{a+q} M(-b) / D^a M(-b)$ for every $q \ge -a$. The order
$q$ may be negative. The prior has only positive values, and its moment-generating function $M$ is
finite at some $t_0 > -b$. The denominator is positive when the prior is not the zero measure. -/
theorem integral_rpow_posterior (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (hc : 0 < c) (ha : 0 ≤ a) {q : ℝ}
    (hq : 0 ≤ a + q) (hb : -b < t₀) :
    ∫ θ, θ ^ q ∂posterior μ (realKernel c a b)
      = caputoDeriv (a + q) (priorMgf μ) (-b) / caputoDeriv a (priorMgf μ) (-b) :=
  integral_posterior_eq_div hpos hc (fun _ => rpow_mul_realKernel q c a b)
    (integral_realKernel hpos hint c hq hb) (integral_realKernel hpos hint c ha hb)

/-- The moment-generating function of the posterior up to the last finite point, for an $a$ that is
not whole. The likelihood is $c\, \theta^a e^{-b\theta}$ with $c > 0$. Let the prior have only
positive values, and let the integrals of $e^{t_0\theta}$ and of $\theta^a e^{t_0\theta}$ over it be
finite. Then for $-b \le t_0$ and $r - b \le t_0$ the value at $r$ is $D^a M(r - b) / D^a M(-b)$.
For a heavy-tailed prior and $t_0 = 0$ this covers $r = b$. The denominator is
$\int \theta^a e^{-b\theta}\, \mu(d\theta)$. It is positive when the prior is not the zero
measure. -/
theorem priorMgf_posterior_realKernel_boundary (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (hmom : Integrable (fun θ => θ ^ a * exp (t₀ * θ)) μ) (hc : 0 < c) (ha : ∀ n : ℕ, a ≠ n)
    (hb : -b ≤ t₀) (hr : r - b ≤ t₀) :
    priorMgf (posterior μ (realKernel c a b)) r
      = caputoDeriv a (priorMgf μ) (r - b) / caputoDeriv a (priorMgf μ) (-b) := by
  have h {s : ℝ} (hs : -s ≤ t₀) :
      ∫ θ, realKernel c a s θ ∂μ = c * caputoDeriv a (priorMgf μ) (-s) := by
    refine integral_realKernel_boundary hpos c (integrable_exp_of_le hpos hint hs) ?_ ha
    refine hmom.mono' (by fun_prop) (hpos.mono fun θ hθ => ?_)
    rw [norm_of_nonneg (by positivity)]
    gcongr
  rw [← neg_sub b r] at hr ⊢
  exact integral_posterior_eq_div hpos hc (fun θ _ => exp_mul_realKernel r c a b θ) (h hr) (h hb)

/-- The moment of real order $q$ of the posterior when $-b$ is the last finite point, for orders $a$
and $a + q$ that are not whole. Let the prior have only positive values, and let $e^{-b\theta}$,
$\theta^a e^{-b\theta}$ and $\theta^{a+q} e^{-b\theta}$ have finite integrals. Then the moment under
the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ is $D^{a+q} M(-b) / D^a M(-b)$. This covers
$b = 0$ under a heavy-tailed prior. The denominator is
$\int \theta^a e^{-b\theta}\, \mu(d\theta)$. It is positive when the prior is not the zero
measure. -/
theorem integral_rpow_posterior_boundary (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hc : 0 < c) {q : ℝ}
    (hint : Integrable (fun θ => exp (-b * θ)) μ)
    (hmom : Integrable (fun θ => θ ^ a * exp (-b * θ)) μ)
    (hmom' : Integrable (fun θ => θ ^ (a + q) * exp (-b * θ)) μ) (ha : ∀ n : ℕ, a ≠ n)
    (hq : ∀ n : ℕ, a + q ≠ n) :
    ∫ θ, θ ^ q ∂posterior μ (realKernel c a b)
      = caputoDeriv (a + q) (priorMgf μ) (-b) / caputoDeriv a (priorMgf μ) (-b) :=
  integral_posterior_eq_div hpos hc (fun _ => rpow_mul_realKernel q c a b)
    (integral_realKernel_boundary hpos c hint hmom' hq)
    (integral_realKernel_boundary hpos c hint hmom ha)

/-- The posterior given observations $y_i > 0$ from gamma distributions with known shapes
$\alpha_i$ and the unknown rate $\theta$ is the posterior under the likelihood
$c\, \theta^a e^{-b\theta}$ with $c = \prod_i y_i^{\alpha_i-1} / \Gamma(\alpha_i)$,
$a = \sum_i \alpha_i$ and $b = \sum_i y_i$. The prior has only positive values. -/
theorem posterior_prod_gammaPDFReal {ι : Type*} (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι)
    (α y : ι → ℝ) (hy : ∀ i ∈ s, 0 < y i) :
    posterior μ (fun θ => ∏ i ∈ s, gammaPDFReal (α i) θ (y i))
      = posterior μ (realKernel (∏ i ∈ s, y i ^ (α i - 1) / Gamma (α i)) (∑ i ∈ s, α i)
          (∑ i ∈ s, y i)) :=
  posterior_congr_ae (prod_gammaPDFReal_ae_eq hpos s α y hy)

end Jumufraktiv
