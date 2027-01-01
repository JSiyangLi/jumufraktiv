import Jumufraktiv.Fractional.Derivative
import Jumufraktiv.Mgf
import Mathlib.MeasureTheory.Integral.Prod

/-!
# Fractional derivatives of the moment-generating function

The derivative of `t ↦ exp (t θ)` of order `a` is `θ ^ a * exp (t θ)`. This file shows that the
derivative may be taken under the integral over the prior. The integrand is nonnegative, so the
integrals over `u` and over `θ` can be taken in either order.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real

variable {μ : Measure ℝ} {a t t₀ : ℝ}

theorem sigmaFinite_of_integrable_exp (hint : Integrable (fun θ => exp (t₀ * θ)) μ) :
    SigmaFinite μ := by
  have h := isFiniteMeasure_withDensity_ofReal hint.2
  rw [← withDensity_inv_same (μ := μ) (f := fun θ => ENNReal.ofReal (exp (t₀ * θ)))
    (by fun_prop) (by simp [exp_pos]) (by simp)]
  exact SigmaFinite.withDensity_of_ne_top (.of_forall fun θ => by simp [exp_pos])

/-- Let the prior have only positive values and let $\int e^{t_0\theta}\, \mu(d\theta)$ be finite.
Then $\theta^a e^{t\theta}$ has a finite integral for every $t < t_0$ and every real $a \ge 0$. -/
theorem integrable_rpow_mul_exp (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (ha : 0 ≤ a) :
    Integrable (fun θ => θ ^ a * exp (t * θ)) μ :=
  integrable_rpow_mul_exp_of_mem_interior_integrableExpSet
    (mem_interior_integrableExpSet hpos hint ht) ha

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

/-- Let the prior have only positive values and let $\int e^{t_0\theta}\, \mu(d\theta)$ be finite.
Then for every $t < t_0$ and every real $a \ge 0$, the derivative of order $a$ of the
moment-generating function is $D^a M(t) = \int \theta^a e^{t\theta}\, \mu(d\theta)$. -/
theorem caputoDeriv_priorMgf (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ) (ht : t < t₀) (ha : 0 ≤ a) :
    caputoDeriv a (priorMgf μ) t = ∫ θ, θ ^ a * exp (t * θ) ∂μ := by
  obtain ⟨n, rfl⟩ | h := exists_or_forall_not fun n : ℕ => a = n
  · simp only [caputoDeriv_natCast, iteratedDeriv_priorMgf hpos hint ht, rpow_natCast]
  rw [caputoDeriv_of_not_whole h]
  exact integral_iteratedDeriv_priorMgf hpos hint ht.le (integrable_rpow_mul_exp hpos hint ht ha)
    (lt_natCeil_of_not_whole h)

/-- The formula $D^a M(t_0) = \int \theta^a e^{t_0\theta}\, \mu(d\theta)$ at the last point $t_0$,
for an $a$ that is not whole. The prior has only positive values, and the integrals of
$e^{t_0\theta}$ and of $\theta^a e^{t_0\theta}$ over it are finite. The derivative uses $M$ on
$(-\infty, t_0)$ only, so $M$ may be infinite at every $t > t_0$. At a whole order the corresponding
result is `iteratedDerivWithin_priorMgf`. -/
theorem caputoDeriv_priorMgf_boundary (hpos : ∀ᵐ θ ∂μ, 0 < θ)
    (hint : Integrable (fun θ => exp (t₀ * θ)) μ)
    (hmom : Integrable (fun θ => θ ^ a * exp (t₀ * θ)) μ) (ha : ∀ n : ℕ, a ≠ n) :
    caputoDeriv a (priorMgf μ) t₀ = ∫ θ, θ ^ a * exp (t₀ * θ) ∂μ := by
  rw [caputoDeriv_of_not_whole ha]
  exact integral_iteratedDeriv_priorMgf hpos hint le_rfl hmom (lt_natCeil_of_not_whole ha)

/-- For a prior of finite mass on positive values, such as a probability distribution, the formula
$D^a M(t) = \int \theta^a e^{t\theta}\, \mu(d\theta)$ holds at every $t < 0$ and for every real
$a \ge 0$ without a further condition. -/
theorem caputoDeriv_priorMgf_of_neg [IsFiniteMeasure μ] (hpos : ∀ᵐ θ ∂μ, 0 < θ) (ht : t < 0)
    (ha : 0 ≤ a) : caputoDeriv a (priorMgf μ) t = ∫ θ, θ ^ a * exp (t * θ) ∂μ :=
  caputoDeriv_priorMgf hpos (t₀ := 0) (by simp) ht ha

end Jumufraktiv
