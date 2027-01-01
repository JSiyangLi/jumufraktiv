import Jumufraktiv.Fractional.Mgf
import Jumufraktiv.Groups
import Mathlib.Probability.Distributions.Gamma

/-!
# The evidence at a fractional order

The files `Marginal.lean` and `Groups.lean` are about a likelihood `c θᵃ exp(-b θ)` with a whole
number `a`. Here `a` is a real number. The gamma distribution with a known shape gives such a
likelihood.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real

variable {μ : Measure ℝ} {t₀ : ℝ} {ι : Type*}

/-- The likelihood $c\, \theta^a e^{-b\theta}$ of the parameter $\theta > 0$ for a real number
$a$. -/
noncomputable def realKernel (c a b θ : ℝ) : ℝ := c * θ ^ a * exp (-b * θ)

/-- At a whole order $a$ this is the likelihood `kernel`. -/
theorem realKernel_natCast (c : ℝ) (a : ℕ) (b θ : ℝ) : realKernel c a b θ = kernel c a b θ := by
  rw [realKernel, rpow_natCast, kernel]

/-- The likelihood of several observations is the product of theirs. For $\theta > 0$ it has the
same form, with the product of the $c_i$, the sum of the $a_i$ and the sum of the $b_i$. -/
theorem prod_realKernel (s : Finset ι) (c a b : ι → ℝ) {θ : ℝ} (hθ : 0 < θ) :
    ∏ i ∈ s, realKernel (c i) (a i) (b i) θ
      = realKernel (∏ i ∈ s, c i) (∑ i ∈ s, a i) (∑ i ∈ s, b i) θ := by
  simp only [realKernel, Finset.prod_mul_distrib, ← rpow_sum_of_pos hθ, ← exp_sum,
    Finset.sum_neg_distrib, Finset.sum_mul, neg_mul]

theorem integrable_realKernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (c : ℝ) {a b : ℝ} (ha : 0 ≤ a) (hb : -b < t₀) : Integrable (realKernel c a b) μ := by
  unfold realKernel
  simpa only [mul_assoc] using (integrable_rpow_mul_exp hpos hint hb ha).const_mul c

/-- Let the prior have only positive values and let its moment-generating function be finite at some
$t_0 > -b$. Then the evidence of the likelihood $c\, \theta^a e^{-b\theta}$ is
$\int c\, \theta^a e^{-b\theta}\, \mu(d\theta) = c\, D^a M(-b)$ for every real $a \ge 0$. -/
theorem integral_realKernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (c : ℝ) {a b : ℝ} (ha : 0 ≤ a) (hb : -b < t₀) :
    ∫ θ, realKernel c a b θ ∂μ = c * caputoDeriv a (priorMgf μ) (-b) := by
  simp only [realKernel, mul_assoc, integral_const_mul, caputoDeriv_priorMgf hpos hint hb ha]

/-- The evidence of the likelihood $c\, \theta^a e^{-b\theta}$ when $-b$ is the last point where the
moment-generating function is finite and $a$ is not whole. Let the prior have only positive values,
and let $e^{-b\theta}$ and $\theta^a e^{-b\theta}$ have finite integrals. Then the evidence is
$c\, D^a M(-b)$. This covers $b = 0$ under a heavy-tailed prior. -/
theorem integral_realKernel_boundary (hpos : ∀ᵐ θ ∂μ, 0 < θ) (c : ℝ) {a b : ℝ}
    (hint : Integrable (fun θ => exp (-b * θ)) μ)
    (hmom : Integrable (fun θ => θ ^ a * exp (-b * θ)) μ) (ha : ∀ n : ℕ, a ≠ n) :
    ∫ θ, realKernel c a b θ ∂μ = c * caputoDeriv a (priorMgf μ) (-b) := by
  simp only [realKernel, mul_assoc, integral_const_mul,
    caputoDeriv_priorMgf_boundary hpos hint hmom ha]

/-- The evidence of several observations that share one parameter,
$\int \prod_i c_i\, \theta^{a_i} e^{-b_i\theta}\, \mu(d\theta)
= \big(\prod_i c_i\big)\, D^A M\big(-\sum_i b_i\big)$ with the order $A = \sum_i a_i \ge 0$. The
prior has only positive values and its moment-generating function is finite at some
$t_0 > -\sum_i b_i$. -/
theorem integral_prod_realKernel (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (s : Finset ι) (c a b : ι → ℝ)
    (ha : 0 ≤ ∑ i ∈ s, a i) (hb : -∑ i ∈ s, b i < t₀) :
    ∫ θ, ∏ i ∈ s, realKernel (c i) (a i) (b i) θ ∂μ
      = (∏ i ∈ s, c i) * caputoDeriv (∑ i ∈ s, a i) (priorMgf μ) (-∑ i ∈ s, b i) := by
  rw [integral_congr_ae (hpos.mono fun _ => prod_realKernel s c a b),
    integral_realKernel hpos hint _ ha hb]

/-- The evidence of observations in groups with independent priors, for real orders $a_i$.
Observation $i$ has the likelihood $c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}$. For each group
$j$ let $c_j$ be the product of the $c_i$ over its observations, and $A_j \ge 0$ and $B_j$ the sums
of the $a_i$ and $b_i$. Then the evidence is $\prod_j c_j\, D^{A_j} M_j(-B_j)$, where $M_j$ is the
moment-generating function of the prior of group $j$. Each prior is $\sigma$-finite, has only
positive values, and may be improper. For a group of positive order $A_j$, $M_j$ is finite at some
$t_0 > -B_j$. When $M_j(-B_j)$ is infinite for a group of order 0, Lean gives both sides the value
0, and the formula says nothing about the evidence. -/
theorem integral_pi_prod_realKernel {G : Type*} [Fintype G] [DecidableEq G] {μ : G → Measure ℝ}
    [∀ j, SigmaFinite (μ j)] (hpos : ∀ j, ∀ᵐ θ ∂μ j, 0 < θ) (s : Finset ι) (g : ι → G)
    (c a b : ι → ℝ) (ha : ∀ j, 0 ≤ ∑ i ∈ s with g i = j, a i)
    (h : ∀ j, ∑ i ∈ s with g i = j, a i ≠ 0 →
      ∃ t₀, -∑ i ∈ s with g i = j, b i < t₀ ∧ Integrable (fun θ => exp (t₀ * θ)) (μ j)) :
    ∫ θ, ∏ i ∈ s, realKernel (c i) (a i) (b i) (θ (g i)) ∂Measure.pi μ
      = ∏ j, (∏ i ∈ s with g i = j, c i)
          * caputoDeriv (∑ i ∈ s with g i = j, a i) (priorMgf (μ j))
              (-∑ i ∈ s with g i = j, b i) := by
  rw [integral_pi_prod_comp s g fun i => realKernel (c i) (a i) (b i)]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [integral_congr_ae ((hpos j).mono fun _ => prod_realKernel _ c a b)]
  obtain h0 | h0 := eq_or_ne (∑ i ∈ s with g i = j, a i) 0
  · simp [h0, realKernel, caputoDeriv, priorMgf, integral_const_mul]
  · obtain ⟨t₀, hb, hint⟩ := h j h0
    exact integral_realKernel (hpos j) hint _ (ha j) hb

/-- The density of the gamma distribution with the known shape $\alpha$ and the rate $\theta$ at
$y \ge 0$ is the likelihood above with $c = y^{\alpha-1} / \Gamma(\alpha)$, $a = \alpha$ and
$b = y$. For $\alpha < 1$ the density is infinite at $y = 0$, where Lean gives it the value 0. The
package requires $y > 0$. -/
theorem gammaPDFReal_eq_realKernel (α θ : ℝ) {y : ℝ} (hy : 0 ≤ y) :
    gammaPDFReal α θ y = realKernel (y ^ (α - 1) / Gamma α) α y θ := by
  rw [gammaPDFReal, ite_eq_left hy, realKernel]
  ring_nf

theorem prod_gammaPDFReal_ae_eq (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (α y : ι → ℝ)
    (hy : ∀ i ∈ s, 0 < y i) :
    (fun θ => ∏ i ∈ s, gammaPDFReal (α i) θ (y i))
      =ᵐ[μ] realKernel (∏ i ∈ s, y i ^ (α i - 1) / Gamma (α i)) (∑ i ∈ s, α i) (∑ i ∈ s, y i) :=
  hpos.mono fun θ hθ => by
    simp only [← prod_realKernel s _ α y hθ]
    exact Finset.prod_congr rfl fun i hi => gammaPDFReal_eq_realKernel (α i) θ (hy i hi).le

/-- The evidence of independent observations $y_i > 0$ from gamma distributions with known shapes
$\alpha_i > 0$ and the unknown rate $\theta$ is
$\Big(\prod_i \frac{y_i^{\alpha_i-1}}{\Gamma(\alpha_i)}\Big)\, D^A M\big(-\sum_i y_i\big)$ with the
order $A = \sum_i \alpha_i$, which need not be whole. The prior has only positive values and its
moment-generating function is finite at some $t_0 > -\sum_i y_i$. -/
theorem integral_prod_gammaPDFReal (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (s : Finset ι) (α y : ι → ℝ)
    (hα : ∀ i ∈ s, 0 < α i) (hy : ∀ i ∈ s, 0 < y i) (hb : -∑ i ∈ s, y i < t₀) :
    ∫ θ, ∏ i ∈ s, gammaPDFReal (α i) θ (y i) ∂μ
      = (∏ i ∈ s, y i ^ (α i - 1) / Gamma (α i))
        * caputoDeriv (∑ i ∈ s, α i) (priorMgf μ) (-∑ i ∈ s, y i) := by
  rw [integral_congr_ae (prod_gammaPDFReal_ae_eq hpos s α y hy),
    integral_realKernel hpos hint _ (Finset.sum_nonneg fun i hi => (hα i hi).le) hb]

end Jumufraktiv
