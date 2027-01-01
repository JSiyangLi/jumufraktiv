import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic

/-!
# The fractional derivative

The package uses the Liouville-Caputo derivative with lower limit `-∞`. It takes an ordinary
derivative of whole order `n ≥ a` first. Then it integrates with the weight `u ^ (n - a - 1)`.

The Riemann-Liouville derivative uses the same two steps in the opposite order, and it is a
different operator. It integrates `f` itself, and this integral can be infinite where the integral
of the Liouville-Caputo derivative is finite. Two cases are a constant function, in
`not_integrableOn_const`, and the gamma prior with a small shape, in
`integrableOn_priorMgf_gammaMeasure_iff`. The project defines the Liouville-Caputo derivative only.
-/

namespace Jumufraktiv

open MeasureTheory Set Real

variable {a t θ : ℝ}

/-- The derivative $D^a f(t)$ of order $a$, as the package computes it for $a \ge 0$. For a whole
number $a$ it is the ordinary $a$-th derivative, taken from the left. For any other $a$ it is the
Liouville-Caputo derivative with lower limit $-\infty$, $D^a f(t) = \frac{1}{\Gamma(n - a)}
\int_0^\infty u^{n-a-1}\, f^{(n)}(t - u)\, du$, where $n$ is the smallest whole number above $a$.
Both use $f$ on $(-\infty, t]$ only. Lean gives the value 0 to a first derivative that does not
exist, and a higher derivative is built from that value. Lean also gives 0 to an integral that does
not converge absolutely. For $a < 0$ the formula has $n = 0$ and is an integral of $f$, called the
fractional integral of order $-a$. -/
noncomputable def caputoDeriv (a : ℝ) (f : ℝ → ℝ) (t : ℝ) : ℝ :=
  if a = ⌈a⌉₊ then iteratedDerivWithin ⌈a⌉₊ f (Iic t) t
  else 1 / Gamma (⌈a⌉₊ - a) * ∫ u in Ioi 0, u ^ (⌈a⌉₊ - a - 1) * iteratedDeriv ⌈a⌉₊ f (t - u)

theorem caputoDeriv_natCast (n : ℕ) (f : ℝ → ℝ) (t : ℝ) :
    caputoDeriv n f t = iteratedDerivWithin n f (Iic t) t := by
  simp [caputoDeriv]

theorem caputoDeriv_zero (f : ℝ → ℝ) (t : ℝ) : caputoDeriv 0 f t = f t := by
  simp [caputoDeriv]

/-- At a whole order $n$ the derivative is the ordinary $n$-th derivative of every function that has
$n$ continuous derivatives around $t$. -/
theorem caputoDeriv_natCast_of_contDiffAt {n : ℕ} {f : ℝ → ℝ} (hf : ContDiffAt ℝ n f t) :
    caputoDeriv n f t = iteratedDeriv n f t := by
  rw [caputoDeriv_natCast]
  exact iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_Iic t) hf (mem_Iic.2 le_rfl)

theorem caputoDeriv_of_not_whole (ha : ∀ n : ℕ, a ≠ n) (f : ℝ → ℝ) (t : ℝ) :
    caputoDeriv a f t = 1 / Gamma (⌈a⌉₊ - a)
      * ∫ u in Ioi 0, u ^ (⌈a⌉₊ - a - 1) * iteratedDeriv ⌈a⌉₊ f (t - u) :=
  ite_eq_right (ha _)

theorem lt_natCeil_of_not_whole (ha : ∀ n : ℕ, a ≠ n) : a < ⌈a⌉₊ :=
  lt_of_le_of_ne (Nat.le_ceil a) (ha _)

/-- The derivative of a constant function $c$ is 0 at every order $a > 0$. -/
theorem caputoDeriv_const (ha : 0 < a) (c : ℝ) : caputoDeriv a (fun _ => c) t = 0 := by
  have hn := (Nat.ceil_pos.2 ha).ne'
  simp [caputoDeriv, iteratedDeriv_const, iteratedDerivWithin_const, hn]

/-- The integral in the Riemann-Liouville derivative of a constant function $c \ne 0$,
$\int_0^\infty u^{\gamma-1}\, c\, du$, is infinite for every $\gamma$. The constant function
therefore has no Riemann-Liouville derivative with lower limit $-\infty$ at an order that is not
whole. Its Liouville-Caputo derivative is 0 at every order $a > 0$. -/
theorem not_integrableOn_const {c : ℝ} (hc : c ≠ 0) (γ : ℝ) :
    ¬ IntegrableOn (fun u => u ^ (γ - 1) * c) (Ioi 0) := by
  rw [IntegrableOn, integrable_mul_const_iff hc.isUnit]
  exact not_integrableOn_Ioi_rpow (γ - 1)

theorem integral_rpow_mul_pow_mul_exp_sub (hθ : 0 < θ) {n : ℕ} (hn : a < n) :
    ∫ u in Ioi 0, u ^ (n - a - 1) * (θ ^ n * exp ((t - u) * θ))
      = Gamma (n - a) * (θ ^ a * exp (t * θ)) := by
  have h (u : ℝ) : u ^ (n - a - 1) * (θ ^ n * exp ((t - u) * θ))
      = θ ^ n * exp (t * θ) * (u ^ (n - a - 1) * exp (-(θ * u))) := by
    rw [show (t - u) * θ = t * θ + -(θ * u) by ring, exp_add]
    ring
  simp only [h, integral_const_mul, integral_rpow_mul_exp_neg_mul_Ioi (sub_pos.2 hn) hθ, one_div,
    inv_rpow hθ.le, rpow_sub hθ, rpow_natCast]
  field_simp

theorem integrableOn_rpow_mul_pow_mul_exp_sub (hθ : 0 < θ) {n : ℕ} (hn : a < n) :
    IntegrableOn (fun u => u ^ (n - a - 1) * (θ ^ n * exp ((t - u) * θ))) (Ioi 0) := by
  refine .of_integral_ne_zero ?_
  rw [integral_rpow_mul_pow_mul_exp_sub hθ hn]
  have := Gamma_pos_of_pos (sub_pos.2 hn)
  positivity

theorem iteratedDeriv_exp_mul_const (n : ℕ) (θ t : ℝ) :
    iteratedDeriv n (fun s => exp (s * θ)) t = θ ^ n * exp (t * θ) := by
  simp only [mul_comm _ θ, iteratedDeriv_exp_const_mul]

/-- The integral in the derivative of $t \mapsto e^{t\theta}$ is finite for $\theta \ge 0$ and every
whole $n > a \ge 0$. -/
theorem integrableOn_iteratedDeriv_exp (ha : 0 ≤ a) (hθ : 0 ≤ θ) {n : ℕ} (hn : a < n) :
    IntegrableOn (fun u => u ^ (n - a - 1) * iteratedDeriv n (fun s => exp (s * θ)) (t - u))
      (Ioi 0) := by
  simp only [iteratedDeriv_exp_mul_const]
  obtain rfl | hθ := hθ.eq_or_lt
  · simp [Nat.cast_ne_zero.1 (ha.trans_lt hn).ne']
  · exact integrableOn_rpow_mul_pow_mul_exp_sub hθ hn

/-- The function $t \mapsto e^{t\theta}$ with $\theta \ge 0$ is an eigenfunction of the derivative:
$D^a e^{t\theta} = \theta^a e^{t\theta}$ for every real $a \ge 0$. At $\theta = 0$ the function is
the constant 1, and both sides are 0 for $a > 0$ and 1 for $a = 0$. -/
theorem caputoDeriv_exp (ha : 0 ≤ a) (hθ : 0 ≤ θ) :
    caputoDeriv a (fun s => exp (s * θ)) t = θ ^ a * exp (t * θ) := by
  obtain ⟨n, rfl⟩ | h := exists_or_forall_not fun n : ℕ => a = n
  · rw [caputoDeriv_natCast_of_contDiffAt (by fun_prop), iteratedDeriv_exp_mul_const, rpow_natCast]
  obtain rfl | hθ := hθ.eq_or_lt
  · have ha : 0 < a := ha.lt_of_ne fun h0 => h 0 (by simp [← h0])
    simp [caputoDeriv_const ha, zero_rpow ha.ne']
  have hn := lt_natCeil_of_not_whole h
  simp only [caputoDeriv_of_not_whole h, iteratedDeriv_exp_mul_const,
    integral_rpow_mul_pow_mul_exp_sub hθ hn]
  rw [one_div, inv_mul_cancel_left₀ (Gamma_pos_of_pos (sub_pos.2 hn)).ne']

end Jumufraktiv
