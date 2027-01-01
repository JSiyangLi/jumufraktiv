import Jumufraktiv.Evidence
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

theorem integral_kernel_of_order (hpos : ∀ᵐ θ ∂ν, 0 < θ) (c : ℝ) {a b : ℝ} (ha : 0 ≤ a)
    (h : a ≠ 0 → Integrable (fun θ => exp (-b * θ)) ν) :
    ∫ θ, kernel c a b θ ∂ν = c * caputoDeriv a (priorMgf ν) (-b) := by
  obtain rfl | h0 := eq_or_ne a 0
  · simp [kernel, caputoDeriv_zero, priorMgf, integral_const_mul]
  · exact integral_kernel hpos c ha (h h0)

/-- The evidence of observations in groups with independent priors. Observation $i$ has the
likelihood $c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}$ with real $a_i$ and $b_i$. For each
group $j$ let $c_j$ be the product of the $c_i$ over its observations, and $A_j \ge 0$ and $B_j$ the
sums of the $a_i$ and $b_i$. Then $\int \prod_i c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}\,
\mu(d\theta) = \prod_j c_j\, D^{A_j} M_j(-B_j)$, where $M_j$ is the moment-generating function of
the prior of group $j$. Each prior is $\sigma$-finite, has only positive values, and may be
improper. For a group with $A_j > 0$, $M_j$ is finite at $-B_j$. A group of order 0 has no such
condition. If an integral of a group is infinite, Lean gives it and the left side the value 0, and
the formula says nothing about the evidence. -/
theorem integral_pi_prod_kernel [∀ j, SigmaFinite (μ j)] (hpos : ∀ j, ∀ᵐ θ ∂μ j, 0 < θ)
    (s : Finset ι) (g : ι → G) (c a b : ι → ℝ) (ha : ∀ j, 0 ≤ ∑ i ∈ s with g i = j, a i)
    (h : ∀ j, ∑ i ∈ s with g i = j, a i ≠ 0 →
      Integrable (fun θ => exp (-(∑ i ∈ s with g i = j, b i) * θ)) (μ j)) :
    ∫ θ, ∏ i ∈ s, kernel (c i) (a i) (b i) (θ (g i)) ∂Measure.pi μ
      = ∏ j, (∏ i ∈ s with g i = j, c i)
          * caputoDeriv (∑ i ∈ s with g i = j, a i) (priorMgf (μ j))
              (-∑ i ∈ s with g i = j, b i) := by
  rw [integral_pi_prod_comp s g fun i => kernel (c i) (a i) (b i)]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [integral_congr_ae ((hpos j).mono fun _ => prod_kernel _ c a b),
    integral_kernel_of_order (hpos j) _ (ha j) (h j)]

omit [Fintype G] in
/-- A group without observations has the factor 1 when its prior is a probability distribution. Its
order is 0, and its factor is $M(0) = 1$. -/
theorem group_factor_eq_one [IsProbabilityMeasure ν] (s : Finset ι) (g : ι → G) (c a b : ι → ℝ)
    {j : G} (hj : ∀ i ∈ s, g i ≠ j) :
    (∏ i ∈ s with g i = j, c i)
      * caputoDeriv (∑ i ∈ s with g i = j, a i) (priorMgf ν) (-∑ i ∈ s with g i = j, b i)
      = 1 := by
  simp [Finset.filter_eq_empty_iff.2 hj, caputoDeriv_zero, priorMgf]

/-- The evidence of a Poisson regression with groups. The counts $y_i$ are independent with means
$E_i\, e^{x_i \cdot \beta}\, \theta_{g(i)}$, where $E_i \ge 0$ is an exposure, $x_i$ are covariates
and $\beta$ are known coefficients. The parameters $\theta_j$ of the groups have independent priors
$\mu_j$ on positive values. For group $j$ let $A_j$ be the total count and $B_j = \sum_{i:\, g(i) =
j} E_i\, e^{x_i \cdot \beta}$ the total exposure adjusted by the regression. Then the evidence is
$\prod_j \Big(\prod_{i:\, g(i) = j} (E_i\, e^{x_i \cdot \beta})^{y_i} / y_i!\Big)\,
M_j^{(A_j)}(-B_j)$. Each prior is $\sigma$-finite, and for a group with $A_j > 0$ its
moment-generating function $M_j$ is finite at $-B_j$. By `integrable_exp_of_nonpos` a prior of
finite mass always meets this condition, because $-B_j \le 0$. An improper prior of a group with
$A_j = 0$ can have $M_j(-B_j) = \infty$. Lean then gives both sides the value 0, and the formula
says nothing about the evidence. An improper prior of a group without observations is such a case.
-/
theorem integral_pi_poisson_regression [∀ j, SigmaFinite (μ j)]
    (hpos : ∀ j, ∀ᵐ θ ∂μ j, 0 < θ) (s : Finset ι) (g : ι → G) (E : ι → ℝ≥0) (x : ι → κ → ℝ)
    (β : κ → ℝ) (y : ι → ℕ)
    (h : ∀ j, ∑ i ∈ s with g i = j, y i ≠ 0 →
      Integrable (fun θ => exp (-(∑ i ∈ s with g i = j, E i * exp (x i ⬝ᵥ β)) * θ)) (μ j)) :
    ∫ θ, ∏ i ∈ s, (poissonMeasure
        (E i * (exp (x i ⬝ᵥ β)).toNNReal * (θ (g i)).toNNReal)).real {y i} ∂Measure.pi μ
      = ∏ j, (∏ i ∈ s with g i = j, (E i * exp (x i ⬝ᵥ β)) ^ y i / (y i) !)
          * caputoDeriv (∑ i ∈ s with g i = j, (y i : ℝ)) (priorMgf (μ j))
              (-∑ i ∈ s with g i = j, E i * exp (x i ⬝ᵥ β)) := by
  rw [integral_pi_prod_comp s g fun i θ =>
    (poissonMeasure (E i * (exp (x i ⬝ᵥ β)).toNNReal * θ.toNNReal)).real {y i}]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [integral_congr_ae (prod_poisson_ae_eq_kernel (hpos j) _ _ y)]
  simp only [NNReal.coe_mul, coe_toNNReal _ (exp_pos _).le]
  exact integral_kernel_of_order (hpos j) _ (by positivity) fun h0 => h j (by exact_mod_cast h0)

end Jumufraktiv
