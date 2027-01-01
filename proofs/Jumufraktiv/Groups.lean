import Jumufraktiv.Marginal
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.MeasureTheory.Integral.Pi

/-!
# Groups with their own latent parameters

Each group `j` has a latent parameter `θ j` with its own prior `μ j`, and the priors are
independent. Observation `i` belongs to the group `g i`. The evidence is then a product with one
factor for each group. The product measure `Measure.pi μ` is the joint prior.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal Nat

variable {ν : Measure ℝ} {ι G κ : Type*} [Fintype G] [DecidableEq G] [Fintype κ]
  {μ : G → Measure ℝ}

/-- Let the likelihood of observation $i$ be a function $f_i$ of the parameter $\theta_{g(i)}$ of
its group. Under independent priors, the evidence of all observations is the product over the groups
of the evidence of the observations of the group, $\int \prod_i f_i(\theta_{g(i)})\, \mu(d\theta) =
\prod_j \int \prod_{i:\, g(i) = j} f_i(x)\, \mu_j(dx)$. The functions $f_i$ need not have the form
$c\, \theta^a e^{-b\theta}$. Each prior is $\sigma$-finite, which holds for every prior with a
density. Lean gives an integral that is not finite the value 0. -/
theorem integral_pi_prod_comp [∀ j, SigmaFinite (μ j)] (s : Finset ι) (g : ι → G)
    (f : ι → ℝ → ℝ) :
    ∫ θ, ∏ i ∈ s, f i (θ (g i)) ∂Measure.pi μ
      = ∏ j, ∫ x, ∏ i ∈ s with g i = j, f i x ∂μ j := by
  simp only [← Finset.prod_fiberwise s g, ← integral_fintype_prod_eq_prod]
  refine integral_congr_ae (.of_forall fun θ => Finset.prod_congr rfl fun j _ =>
    Finset.prod_congr rfl fun i hi => ?_)
  rw [(Finset.mem_filter.1 hi).2]

theorem integral_kernel_of_order (hpos : ∀ᵐ θ ∂ν, 0 < θ) (c : ℝ) (a : ℕ) (b : ℝ)
    (h : a ≠ 0 → ∃ t₀, -b < t₀ ∧ Integrable (fun θ => exp (t₀ * θ)) ν) :
    ∫ θ, kernel c a b θ ∂ν = c * iteratedDeriv a (priorMgf ν) (-b) := by
  obtain rfl | ha := eq_or_ne a 0
  · simp [kernel, priorMgf, integral_const_mul]
  · obtain ⟨t₀, hb, hint⟩ := h ha
    exact integral_kernel hpos hint c a hb

/-- The evidence of observations in groups with independent priors. Observation $i$ has the
likelihood $c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}$. For each group $j$ let $c_j$ be the
product of the $c_i$ over its observations, and $A_j$ and $B_j$ the sums of the $a_i$ and $b_i$.
Then $\int \prod_i c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}\, \mu(d\theta) =
\prod_j c_j\, M_j^{(A_j)}(-B_j)$, where $M_j$ is the moment-generating function of the prior of
group $j$. Each prior is $\sigma$-finite, has only positive values, and may be improper. For a group
of positive order $A_j$, $M_j$ is finite at some $t_0 > -B_j$. A group of order 0 needs no such
$t_0$. When $M_j(-B_j)$ is infinite for a group of order 0, Lean gives both sides the value 0, and
the formula says nothing about the evidence. -/
theorem integral_pi_prod_kernel [∀ j, SigmaFinite (μ j)] (hpos : ∀ j, ∀ᵐ θ ∂μ j, 0 < θ)
    (s : Finset ι) (g : ι → G) (c : ι → ℝ) (a : ι → ℕ) (b : ι → ℝ)
    (h : ∀ j, ∑ i ∈ s with g i = j, a i ≠ 0 →
      ∃ t₀, -∑ i ∈ s with g i = j, b i < t₀ ∧ Integrable (fun θ => exp (t₀ * θ)) (μ j)) :
    ∫ θ, ∏ i ∈ s, kernel (c i) (a i) (b i) (θ (g i)) ∂Measure.pi μ
      = ∏ j, (∏ i ∈ s with g i = j, c i)
          * iteratedDeriv (∑ i ∈ s with g i = j, a i) (priorMgf (μ j))
              (-∑ i ∈ s with g i = j, b i) := by
  rw [integral_pi_prod_comp s g fun i => kernel (c i) (a i) (b i)]
  simp only [prod_kernel, integral_kernel_of_order (hpos _) _ _ _ (h _)]

omit [Fintype G] in
/-- A group without observations has the factor 1 when its prior is a probability distribution. Its
order is 0, and its factor is $M(0) = 1$. -/
theorem group_factor_eq_one [IsProbabilityMeasure ν] (s : Finset ι) (g : ι → G) (c : ι → ℝ)
    (a : ι → ℕ) (b : ι → ℝ) {j : G} (hj : ∀ i ∈ s, g i ≠ j) :
    (∏ i ∈ s with g i = j, c i)
      * iteratedDeriv (∑ i ∈ s with g i = j, a i) (priorMgf ν) (-∑ i ∈ s with g i = j, b i)
      = 1 := by
  simp [Finset.filter_eq_empty_iff.2 hj, priorMgf]

/-- For a prior of finite mass on positive values, the evidence of independent Poisson counts $y_i$
with means $E_i\theta$ is
$\big(\prod_i E_i^{y_i} / y_i!\big)\, M^{(\sum_i y_i)}\big(-\sum_i E_i\big)$ without a condition on
the exposures $E_i \ge 0$. If all of them are 0, both sides are the mass of the prior when all
counts are 0, and 0 otherwise. -/
theorem integral_prod_poisson_of_finite [IsFiniteMeasure ν] (hpos : ∀ᵐ θ ∂ν, 0 < θ) (s : Finset ι)
    (E : ι → ℝ≥0) (y : ι → ℕ) :
    ∫ θ, ∏ i ∈ s, (poissonMeasure (E i * θ.toNNReal)).real {y i} ∂ν
      = (∏ i ∈ s, (E i : ℝ) ^ y i / (y i) !)
        * iteratedDeriv (∑ i ∈ s, y i) (priorMgf ν) (-∑ i ∈ s, (E i : ℝ)) := by
  rw [integral_congr_ae (prod_poisson_ae_eq_kernel hpos s E y)]
  by_cases hc : ∀ i ∈ s, E i = 0 → y i = 0
  · refine integral_kernel_of_order hpos _ _ _ fun hy => ⟨0, ?_, by simp⟩
    obtain ⟨i, hi, hyi⟩ := Finset.exists_ne_zero_of_sum_ne_zero hy
    have hE : 0 < (E i : ℝ) := NNReal.coe_pos.2 (pos_iff_ne_zero.2 fun h => hyi (hc i hi h))
    exact neg_lt_zero.2 (Finset.sum_pos' (fun _ _ => NNReal.coe_nonneg _) ⟨i, hi, hE⟩)
  · push Not at hc
    obtain ⟨i, hi, hE, hy⟩ := hc
    rw [Finset.prod_eq_zero hi (by simp [hE, hy])]
    simp [kernel]

/-- The evidence of a Poisson regression with groups. The counts $y_i$ are independent with means
$E_i\, e^{x_i \cdot \beta}\, \theta_{g(i)}$, where $E_i \ge 0$ is an exposure, $x_i$ are covariates
and $\beta$ are known coefficients. The parameters $\theta_j$ of the groups have independent priors
$\mu_j$ of finite mass on positive values. For group $j$ let $A_j$ be the total count and
$B_j = \sum_{i:\, g(i) = j} E_i\, e^{x_i \cdot \beta}$ the total exposure adjusted by the
regression. Then the evidence is
$\prod_j \Big(\prod_{i:\, g(i) = j} (E_i\, e^{x_i \cdot \beta})^{y_i} / y_i!\Big)\,
M_j^{(A_j)}(-B_j)$. There is no condition on the exposures, so a group may have no observations. A
group may also have the total exposure 0 and a positive total count, and $M_j$ may then be infinite
at every $t > 0$. Every probability is at most 1, so the integral is finite. -/
theorem integral_pi_poisson_regression [∀ j, IsFiniteMeasure (μ j)]
    (hpos : ∀ j, ∀ᵐ θ ∂μ j, 0 < θ) (s : Finset ι) (g : ι → G) (E : ι → ℝ≥0) (x : ι → κ → ℝ)
    (β : κ → ℝ) (y : ι → ℕ) :
    ∫ θ, ∏ i ∈ s, (poissonMeasure
        (E i * (exp (x i ⬝ᵥ β)).toNNReal * (θ (g i)).toNNReal)).real {y i} ∂Measure.pi μ
      = ∏ j, (∏ i ∈ s with g i = j, (E i * exp (x i ⬝ᵥ β)) ^ y i / (y i) !)
          * iteratedDeriv (∑ i ∈ s with g i = j, y i) (priorMgf (μ j))
              (-∑ i ∈ s with g i = j, E i * exp (x i ⬝ᵥ β)) := by
  rw [integral_pi_prod_comp s g fun i θ =>
    (poissonMeasure (E i * (exp (x i ⬝ᵥ β)).toNNReal * θ.toNNReal)).real {y i}]
  simp only [integral_prod_poisson_of_finite (hpos _), NNReal.coe_mul,
    coe_toNNReal _ (exp_pos _).le]

/-- The evidence of the Poisson regression in `integral_pi_poisson_regression`, under priors $\mu_j$
that may be improper. Each prior is $\sigma$-finite and has only positive values. For a group with a
positive total count $A_j$, $M_j$ is finite at some $t_0 > -B_j$. Then the evidence is $\prod_j
\Big(\prod_{i:\, g(i) = j} (E_i\, e^{x_i \cdot \beta})^{y_i} / y_i!\Big)\, M_j^{(A_j)}(-B_j)$. If
$B_j = 0$ and $A_j > 0$, the condition asks that $M_j$ is finite at some $t_0 > 0$. The result for
priors of finite mass does not need this. A group with the total count 0 needs no $t_0$. When
$M_j(-B_j)$ is infinite for such a group, Lean gives both sides the value 0, and the formula says
nothing about the evidence. An improper prior of a group without observations is such a case. -/
theorem integral_pi_poisson_regression_of_sigmaFinite [∀ j, SigmaFinite (μ j)]
    (hpos : ∀ j, ∀ᵐ θ ∂μ j, 0 < θ) (s : Finset ι) (g : ι → G) (E : ι → ℝ≥0) (x : ι → κ → ℝ)
    (β : κ → ℝ) (y : ι → ℕ)
    (h : ∀ j, ∑ i ∈ s with g i = j, y i ≠ 0 →
      ∃ t₀, -∑ i ∈ s with g i = j, E i * exp (x i ⬝ᵥ β) < t₀
        ∧ Integrable (fun θ => exp (t₀ * θ)) (μ j)) :
    ∫ θ, ∏ i ∈ s, (poissonMeasure
        (E i * (exp (x i ⬝ᵥ β)).toNNReal * (θ (g i)).toNNReal)).real {y i} ∂Measure.pi μ
      = ∏ j, (∏ i ∈ s with g i = j, (E i * exp (x i ⬝ᵥ β)) ^ y i / (y i) !)
          * iteratedDeriv (∑ i ∈ s with g i = j, y i) (priorMgf (μ j))
              (-∑ i ∈ s with g i = j, E i * exp (x i ⬝ᵥ β)) := by
  rw [integral_pi_prod_comp s g fun i θ =>
    (poissonMeasure (E i * (exp (x i ⬝ᵥ β)).toNNReal * θ.toNNReal)).real {y i}]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [integral_congr_ae (prod_poisson_ae_eq_kernel (hpos j) _ _ y)]
  simp only [NNReal.coe_mul, coe_toNNReal _ (exp_pos _).le,
    integral_kernel_of_order (hpos j) _ _ _ (h j)]

end Jumufraktiv
