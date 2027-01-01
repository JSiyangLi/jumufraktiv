import Jumufraktiv.Priors.Gamma

/-!
# Mixtures of priors

Integrals are linear in the prior. The moment-generating function of a weighted sum of priors, its
derivatives and the evidence are therefore the same weighted sums of those of the components. The
posterior is a mixture of the posteriors of the components, with new weights.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal ENNReal

variable {ι : Type*} {s : Finset ι} {w : ι → ℝ≥0} {μ : ι → Measure ℝ} {L : ℝ → ℝ} {a b c t t₀ : ℝ}

/-- The mixture $\sum_k w_k\, \mu_k$ of finitely many priors $\mu_k$ with weights $w_k \ge 0$. The
weights need not sum to 1, and the priors may be improper. -/
noncomputable def mixture (s : Finset ι) (w : ι → ℝ≥0) (μ : ι → Measure ℝ) : Measure ℝ :=
  ∑ k ∈ s, w k • μ k

/-- A mixture of probability distributions is a probability distribution when the weights sum
to 1. -/
theorem isProbabilityMeasure_mixture (hw : ∑ k ∈ s, w k = 1)
    (hμ : ∀ k ∈ s, IsProbabilityMeasure (μ k)) : IsProbabilityMeasure (mixture s w μ) := by
  refine ⟨?_⟩
  rw [mixture, sum_apply, ← ENNReal.coe_one, ← hw, ENNReal.ofNNReal_finsetSum]
  refine Finset.sum_congr rfl fun k hk => ?_
  have := hμ k hk
  simp

theorem ae_mixture_iff {p : ℝ → Prop} :
    (∀ᵐ θ ∂mixture s w μ, p θ) ↔ ∀ k ∈ s, w k ≠ 0 → ∀ᵐ θ ∂μ k, p θ := by
  rw [mixture, ae_finsetSum_measure_iff]
  refine forall₂_congr fun k _ => ?_
  obtain h | h := eq_or_ne (w k) 0
  · simp [h]
  · simp [h]

/-- A function has a finite integral over a mixture exactly when it has one over every component
with a positive weight. With $f(\theta) = e^{t\theta}$, the moment-generating function of the
mixture is finite where those of all these components are finite. -/
theorem integrable_mixture_iff {f : ℝ → ℝ} :
    Integrable f (mixture s w μ) ↔ ∀ k ∈ s, w k ≠ 0 → Integrable f (μ k) := by
  rw [mixture, integrable_finsetSum_measure]
  refine forall₂_congr fun k _ => ?_
  obtain h | h := eq_or_ne (w k) 0
  · simp [h]
  · simpa [h] using integrable_smul_measure (μ := μ k) (c := (w k : ℝ≥0∞)) (by simpa) (by simp)

/-- The integral over a mixture is the weighted sum of the integrals over the components,
$\int f\, d\big(\sum_k w_k \mu_k\big) = \sum_k w_k \int f\, d\mu_k$, when the integral over every
component with a positive weight is finite. -/
theorem integral_mixture {f : ℝ → ℝ} (hf : ∀ k ∈ s, w k ≠ 0 → Integrable f (μ k)) :
    ∫ θ, f θ ∂mixture s w μ = ∑ k ∈ s, w k * ∫ θ, f θ ∂μ k := by
  rw [mixture, integral_finsetSum_measure fun k hk => ?_]
  · exact Finset.sum_congr rfl fun k _ => by rw [integral_smul_nnreal_measure]; rfl
  · obtain h | h := eq_or_ne (w k) 0
    · simp [h]
    · exact (hf k hk h).smul_measure_nnreal

/-- The derivative of real order $a$ of the moment-generating function of a mixture is
$D^a M(t) = \sum_k w_k\, D^a M_k(t)$. Every component with a positive weight has only positive
values, and its integrals of $e^{t\theta}$ and of $\theta^a e^{t\theta}$ are finite. -/
theorem caputoDeriv_mixture (hpos : ∀ k ∈ s, w k ≠ 0 → ∀ᵐ θ ∂μ k, 0 < θ)
    (hint : ∀ k ∈ s, w k ≠ 0 → Integrable (fun θ => exp (t * θ)) (μ k))
    (hmom : ∀ k ∈ s, w k ≠ 0 → Integrable (fun θ => θ ^ a * exp (t * θ)) (μ k)) :
    caputoDeriv a (priorMgf (mixture s w μ)) t
      = ∑ k ∈ s, w k * caputoDeriv a (priorMgf (μ k)) t := by
  rw [caputoDeriv_priorMgf (ae_mixture_iff.2 hpos) (integrable_mixture_iff.2 hint),
    integral_mixture hmom]
  refine Finset.sum_congr rfl fun k hk => ?_
  obtain h | h := eq_or_ne (w k) 0
  · simp [h]
  · rw [caputoDeriv_priorMgf (hpos k hk h) (hint k hk h)]

/-- The same formula for $a \ge 0$ at every $t < t_0$, where $t_0$ is a point at which the
moment-generating function of every component with a positive weight is finite. Every such component
has only positive values. No other condition is needed. -/
theorem caputoDeriv_mixture_of_lt (hpos : ∀ k ∈ s, w k ≠ 0 → ∀ᵐ θ ∂μ k, 0 < θ)
    (hint : ∀ k ∈ s, w k ≠ 0 → Integrable (fun θ => exp (t₀ * θ)) (μ k)) (ht : t < t₀)
    (ha : 0 ≤ a) : caputoDeriv a (priorMgf (mixture s w μ)) t
      = ∑ k ∈ s, w k * caputoDeriv a (priorMgf (μ k)) t :=
  caputoDeriv_mixture hpos
    (fun k hk h => integrable_exp_of_le (hpos k hk h) (hint k hk h) ht.le)
    fun k hk h => integrable_rpow_mul_exp (hpos k hk h) (hint k hk h) ht ha

/-- The derivative of real order $a$ of the moment-generating function of a gamma mixture with
weights $w_k \ge 0$, shapes $\alpha_k > 0$ and rates $\beta_k > 0$, where $a > -\alpha_k$ for every
$k$, is, at every $t$ below the rates of all components with a positive weight,
$D^a M(t) = \sum_k w_k\, \frac{\Gamma(\alpha_k + a)}{\Gamma(\alpha_k)}\,
\frac{\beta_k^{\alpha_k}}{(\beta_k - t)^{\alpha_k + a}}$. -/
theorem caputoDeriv_gammaMixture {α β : ι → ℝ} (hα : ∀ k ∈ s, 0 < α k) (hβ : ∀ k ∈ s, 0 < β k)
    (ht : ∀ k ∈ s, w k ≠ 0 → t < β k) (ha : ∀ k ∈ s, 0 < α k + a) :
    caputoDeriv a (priorMgf (mixture s w fun k => gammaMeasure (α k) (β k))) t
      = ∑ k ∈ s, w k * (Gamma (α k + a) / Gamma (α k)
        * (β k ^ α k / (β k - t) ^ (α k + a))) := by
  rw [caputoDeriv_mixture (fun _ _ _ => gammaMeasure_pos)
    (fun k hk h => integrable_exp_gammaMeasure (hα k hk) (hβ k hk) (ht k hk h)) fun k hk h =>
      integrable_rpow_mul_exp_gammaMeasure (hα k hk) (hβ k hk) (ha k hk) (ht k hk h)]
  refine Finset.sum_congr rfl fun k hk => ?_
  obtain h | h := eq_or_ne (w k) 0
  · simp [h]
  · rw [caputoDeriv_gammaMeasure (hα k hk) (hβ k hk) (ha k hk) (ht k hk h)]

theorem withDensity_mixture (f : ℝ → ℝ≥0∞) :
    (mixture s w μ).withDensity f = ∑ k ∈ s, w k • (μ k).withDensity f := by
  classical
  rw [mixture]
  induction s using Finset.induction_on with
  | empty => simp
  | insert k s hk ih =>
    rw [Finset.sum_insert hk, Finset.sum_insert hk, withDensity_add_measure, ih]
    congr 1
    exact withDensity_smul_measure _ _

/-- The posterior of a mixture is the mixture of the posteriors of the components. With the
evidence $Z_k = \int L\, d\mu_k$ of each component, the new weights are
$w_k Z_k / \sum_j w_j Z_j$. The likelihood $L$ is nonnegative, and $Z_k$ is finite for every
component with a positive weight. If every such $Z_k$ is 0, both sides are the zero measure. -/
theorem posterior_mixture (hL : ∀ k ∈ s, w k ≠ 0 → 0 ≤ᵐ[μ k] L)
    (hint : ∀ k ∈ s, w k ≠ 0 → Integrable L (μ k)) :
    posterior (mixture s w μ) L
      = mixture s (fun k => (w k * (∫ θ, L θ ∂μ k) / ∑ j ∈ s, w j * ∫ θ, L θ ∂μ j).toNNReal)
        fun k => posterior (μ k) L := by
  rw [posterior, withDensity_mixture, integral_mixture hint, mixture]
  obtain ⟨Z, hZ⟩ : ∃ Z, Z = ∑ j ∈ s, w j * ∫ θ, L θ ∂μ j := ⟨_, rfl⟩
  have hZ0 : 0 ≤ Z := hZ ▸ Finset.sum_nonneg fun k hk => by
    obtain h | h := eq_or_ne (w k) 0
    · simp [h]
    · exact mul_nonneg (w k).coe_nonneg (integral_nonneg_of_ae (hL k hk h))
  rw [← hZ]
  refine Finset.sum_congr rfl fun k hk => ?_
  obtain h | h := eq_or_ne (w k) 0
  · simp [h]
  have hk0 := integral_nonneg_of_ae (hL k hk h)
  obtain h0 | h0 := hk0.eq_or_lt
  · have hLk := (integral_eq_zero_iff_of_nonneg_ae (hL k hk h) (hint k hk h)).1 h0.symm
    rw [← h0, withDensity_congr_ae (g := 0) (hLk.mono fun θ hθ => by simp [hθ])]
    simp
  · change (w k : ℝ≥0∞) • (_ : Measure ℝ) = ENNReal.ofReal _ • (_ : Measure ℝ)
    rw [posterior, ← withDensity_smul' (w k : ℝ≥0∞) _ (by simp),
      ← withDensity_smul' (ENNReal.ofReal _) _ (by simp)]
    refine withDensity_congr_ae ((hL k hk h).mono fun θ hθ => ?_)
    simp only [Pi.smul_apply, smul_eq_mul]
    rw [← ENNReal.ofReal_coe_nnreal, ← ENNReal.ofReal_mul (w k).coe_nonneg, ← ENNReal.ofReal_mul (by
      have := (w k).coe_nonneg
      positivity)]
    congr 1
    field_simp

/-- The posterior of a mixture under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ and a
real $a$. The new weights are $w_k\, D^a M_k(-b) / \sum_j w_j\, D^a M_j(-b)$, where $M_k$ is
the moment-generating function of the component $k$. Every component with a positive weight has only
positive values, and its integrals of $e^{-b\theta}$ and of $\theta^a e^{-b\theta}$ are finite. -/
theorem posterior_mixture_kernel (hpos : ∀ k ∈ s, w k ≠ 0 → ∀ᵐ θ ∂μ k, 0 < θ)
    (hint : ∀ k ∈ s, w k ≠ 0 → Integrable (fun θ => exp (-b * θ)) (μ k)) (hc : 0 < c)
    (hmom : ∀ k ∈ s, w k ≠ 0 → Integrable (fun θ => θ ^ a * exp (-b * θ)) (μ k)) :
    posterior (mixture s w μ) (kernel c a b)
      = mixture s (fun k => (w k * caputoDeriv a (priorMgf (μ k)) (-b)
          / ∑ j ∈ s, w j * caputoDeriv a (priorMgf (μ j)) (-b)).toNNReal)
        fun k => posterior (μ k) (kernel c a b) := by
  have hZ (k : ι) (hk : k ∈ s) : w k * ∫ θ, kernel c a b θ ∂μ k
      = c * (w k * caputoDeriv a (priorMgf (μ k)) (-b)) := by
    obtain h | h := eq_or_ne (w k) 0
    · simp [h]
    · rw [integral_kernel (hpos k hk h) c a (hint k hk h), mul_left_comm]
  rw [posterior_mixture (fun k hk h => kernel_nonneg_ae (hpos k hk h) hc.le)
    fun k hk h => (integrable_kernel_iff hc.ne').2 (hmom k hk h), mixture, mixture]
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [Finset.sum_congr rfl hZ, hZ k hk, ← Finset.mul_sum, mul_div_mul_left _ _ hc.ne']

/-- The posterior of a gamma mixture is a gamma mixture. The prior has the weights $w_k \ge 0$, the
shapes $\alpha_k > 0$ and the rates $\beta_k > 0$, and the likelihood is $c\, \theta^a e^{-b\theta}$
with $c > 0$ and real $a$ and $b$. Here $a > -\alpha_k$ for every $k$, and $b > -\beta_k$ for every
component with a positive weight. The components of the posterior have the shapes $\alpha_k + a$ and
the rates $\beta_k + b$. Their weights are $v_k / \sum_j v_j$ with
$v_k = w_k\, \frac{\Gamma(\alpha_k + a)}{\Gamma(\alpha_k)}\,
\frac{\beta_k^{\alpha_k}}{(\beta_k + b)^{\alpha_k + a}}$. -/
theorem posterior_gammaMixture {α β : ι → ℝ} (hα : ∀ k ∈ s, 0 < α k) (hβ : ∀ k ∈ s, 0 < β k)
    (hc : 0 < c) (ha : ∀ k ∈ s, 0 < α k + a) (hb : ∀ k ∈ s, w k ≠ 0 → 0 < β k + b)
    {v : ι → ℝ} (hv : ∀ k, v k = w k * (Gamma (α k + a) / Gamma (α k)
      * (β k ^ α k / (β k + b) ^ (α k + a)))) :
    posterior (mixture s w fun k => gammaMeasure (α k) (β k)) (kernel c a b)
      = mixture s (fun k => (v k / ∑ j ∈ s, v j).toNNReal)
        fun k => gammaMeasure (α k + a) (β k + b) := by
  have hb' (k : ι) (hk : k ∈ s) (h : w k ≠ 0) : -b < β k := by linarith [hb k hk h]
  have hD (k : ι) (hk : k ∈ s) :
      w k * caputoDeriv a (priorMgf (gammaMeasure (α k) (β k))) (-b) = v k := by
    obtain h | h := eq_or_ne (w k) 0
    · simp [h, hv]
    · rw [caputoDeriv_gammaMeasure (hα k hk) (hβ k hk) (ha k hk) (hb' k hk h), sub_neg_eq_add,
        hv]
  rw [posterior_mixture_kernel (fun _ _ _ => gammaMeasure_pos)
    (fun k hk h => integrable_exp_gammaMeasure (hα k hk) (hβ k hk) (hb' k hk h)) hc
    fun k hk h => integrable_rpow_mul_exp_gammaMeasure (hα k hk) (hβ k hk)
      (ha k hk) (hb' k hk h), mixture, mixture]
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [Finset.sum_congr rfl hD, hD k hk]
  obtain h | h := eq_or_ne (w k) 0
  · simp [h, hv]
  · rw [posterior_gammaMeasure (hα k hk) (hβ k hk) hc (ha k hk) (hb k hk h)]

end Jumufraktiv
