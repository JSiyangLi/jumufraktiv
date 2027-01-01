import Jumufraktiv.Evidence
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Distributions.Pareto

/-!
# The likelihoods of the package

Each density below, as a function of its unknown parameter, has the form `c θᵃ exp(-b θ)`. The
numbers `c`, `a` and `b` are those that the package computes from one observation. The Poisson and
the gamma likelihood are in `Jumufraktiv.Evidence`.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Real
open scoped NNReal

variable {μ : Measure ℝ} {ι : Type*} {y θ : ℝ}

/-- The evidence of independent observations from any of these likelihoods. Let the likelihood of
observation $i$ be $f_i(\theta) = c_i\, \theta^{a_i} e^{-b_i\theta}$ for every $\theta > 0$. Then
$\int \prod_i f_i\, d\mu = \big(\prod_i c_i\big)\, D^A M(-B)$ with $A = \sum_i a_i$ and
$B = \sum_i b_i$. The families of the observations may differ. The prior has only positive values
and may be improper, and $M$ is finite at $-B$. -/
theorem integral_prod_of_eq_kernel (hpos : ∀ᵐ θ ∂μ, 0 < θ) (s : Finset ι) (c a b : ι → ℝ)
    {f : ι → ℝ → ℝ} (hf : ∀ i ∈ s, ∀ θ, 0 < θ → f i θ = kernel (c i) (a i) (b i) θ)
    (hint : Integrable (fun θ => exp (-(∑ i ∈ s, b i) * θ)) μ) :
    ∫ θ, ∏ i ∈ s, f i θ ∂μ
      = (∏ i ∈ s, c i) * caputoDeriv (∑ i ∈ s, a i) (priorMgf μ) (-∑ i ∈ s, b i) := by
  rw [← integral_prod_kernel hpos s c a b hint]
  exact integral_congr_ae (hpos.mono fun θ hθ => Finset.prod_congr rfl fun i hi => hf i hi θ hθ)

/-! ## Scale and precision parameters -/

/-- The normal density with the known mean $m$ and the unknown precision $\theta = 1/\sigma^2$ has
$c = (2\pi)^{-1/2}$, $a = 1/2$ and $b = (y - m)^2 / 2$, at every $y$. -/
theorem gaussianPDFReal_eq_kernel (m y : ℝ) (θ : ℝ≥0) :
    gaussianPDFReal m θ⁻¹ y = kernel ((2 * π) ^ (-1 / 2 : ℝ)) (1 / 2) ((y - m) ^ 2 / 2) θ := by
  rw [gaussianPDFReal, kernel, NNReal.coe_inv, ← div_eq_mul_inv, sqrt_div (by positivity),
    sqrt_eq_rpow, sqrt_eq_rpow, neg_div 2 (1 : ℝ), rpow_neg (by positivity), inv_div,
    div_eq_inv_mul]
  congr 2
  field_simp

/-- The half-normal density $\sqrt{2 / (\pi\sigma^2)}\, e^{-y^2 / (2\sigma^2)}$ with the unknown
precision $\theta = 1/\sigma^2$ has $c = \sqrt{2/\pi}$, $a = 1/2$ and $b = y^2 / 2$. The scale is
$\sigma \ne 0$. The package requires $y \ge 0$. -/
theorem halfNormal_eq_kernel (y : ℝ) {σ : ℝ} (hσ : σ ≠ 0) :
    √(2 / (π * σ ^ 2)) * exp (-y ^ 2 / (2 * σ ^ 2))
      = kernel √(2 / π) (1 / 2) (y ^ 2 / 2) (1 / σ ^ 2) := by
  rw [kernel, ← sqrt_eq_rpow, ← sqrt_mul (by positivity)]
  congr 2 <;> field_simp

/-- The Rayleigh density $\frac{y}{\sigma^2}\, e^{-y^2 / (2\sigma^2)}$ with the unknown rate
$\theta = 1/\sigma^2$ has $c = y$, $a = 1$ and $b = y^2 / 2$. The scale is $\sigma \ne 0$. The
package requires $y > 0$. -/
theorem rayleigh_eq_kernel (y : ℝ) {σ : ℝ} (hσ : σ ≠ 0) :
    y / σ ^ 2 * exp (-y ^ 2 / (2 * σ ^ 2)) = kernel y 1 (y ^ 2 / 2) (1 / σ ^ 2) := by
  rw [kernel, rpow_one, mul_one_div]
  congr 2
  field_simp

/-- The Maxwell-Boltzmann density $\sqrt{2/\pi}\, \frac{y^2}{s^3}\, e^{-y^2 / (2s^2)}$ with the
unknown rate $\theta = 1/(2s^2)$ has $c = 4y^2 / \sqrt{\pi}$, $a = 3/2$ and $b = y^2$. The scale is
$s > 0$. The package requires $y > 0$. -/
theorem maxwellBoltzmann_eq_kernel (y : ℝ) {s : ℝ} (hs : 0 < s) :
    √(2 / π) * (y ^ 2 / s ^ 3) * exp (-y ^ 2 / (2 * s ^ 2))
      = kernel (4 / √π * y ^ 2) (3 / 2) (y ^ 2) (1 / (2 * s ^ 2)) := by
  have h : (1 / (2 * s ^ 2)) ^ (3 / 2 : ℝ) = √2 / 4 / s ^ 3 := by
    rw [show (3 / 2 : ℝ) = 1 + 1 / 2 by norm_num, rpow_add (by positivity), rpow_one,
      ← sqrt_eq_rpow, sqrt_div zero_le_one, sqrt_mul zero_le_two, sqrt_sq hs.le, sqrt_one]
    field_simp
    norm_num
  rw [kernel, h, sqrt_div zero_le_two]
  have : √π ≠ 0 := by positivity
  congr 1
  · field_simp
  · congr 1
    field_simp

/-- The Laplace density $\frac{1}{2s}\, e^{-|y - m| / s}$ with the known mean $m$ and the unknown
rate $\theta = 1/s$ has $c = 1/2$, $a = 1$ and $b = |y - m|$, at every $y$. -/
theorem laplace_eq_kernel (m y s : ℝ) :
    1 / (2 * s) * exp (-|y - m| / s) = kernel (1 / 2) 1 |y - m| (1 / s) := by
  rw [kernel, rpow_one]
  ring_nf

/-- The Lévy density $\sqrt{\frac{\theta}{2\pi}}\, (y - m)^{-3/2}\, e^{-\theta / (2(y - m))}$ with
the known location $m$ and the unknown scale $\theta \ge 0$ has
$c = (2\pi)^{-1/2} (y - m)^{-3/2}$, $a = 1/2$ and $b = 1 / (2(y - m))$. The package requires
$y > m$. -/
theorem levy_eq_kernel (m y : ℝ) (hθ : 0 ≤ θ) :
    √(θ / (2 * π)) * (y - m) ^ (-3 / 2 : ℝ) * exp (-θ / (2 * (y - m)))
      = kernel ((2 * π) ^ (-1 / 2 : ℝ) * (y - m) ^ (-3 / 2 : ℝ)) (1 / 2) (1 / (2 * (y - m))) θ := by
  rw [kernel, sqrt_div hθ, sqrt_eq_rpow, sqrt_eq_rpow, neg_div 2 (1 : ℝ),
    rpow_neg (by positivity : (0 : ℝ) ≤ 2 * π)]
  ring_nf

/-- The inverse-gamma density $\frac{\theta^\alpha}{\Gamma(\alpha)}\, y^{-\alpha-1} e^{-\theta/y}$
with the known shape $\alpha$ and the unknown scale $\theta$ has
$c = y^{-\alpha-1} / \Gamma(\alpha)$, $a = \alpha$ and $b = 1/y$. The package requires $y > 0$ and
$\alpha > 0$. -/
theorem inverseGamma_eq_kernel (α y θ : ℝ) :
    θ ^ α / Gamma α * y ^ (-α - 1) * exp (-θ / y)
      = kernel (y ^ (-α - 1) / Gamma α) α (1 / y) θ := by
  rw [kernel]
  ring_nf

/-! ## Shape and rate parameters -/

/-- The Weibull density $\frac{\rho}{s} \big(\frac{y}{s}\big)^{\rho-1} e^{-(y/s)^\rho}$ with the
known shape $\rho$ and the scale $s > 0$, at $y \ge 0$. The unknown parameter is the rate
$\theta = s^{-\rho}$, and $c = \rho\, y^{\rho-1}$, $a = 1$ and $b = y^\rho$. For $0 < \rho < 1$ the
density is infinite at $y = 0$, where Lean gives it the value 0. The package requires $y > 0$. -/
theorem weibull_eq_kernel (ρ : ℝ) {s : ℝ} (hs : 0 < s) (hy : 0 ≤ y) :
    ρ / s * (y / s) ^ (ρ - 1) * exp (-(y / s) ^ ρ)
      = kernel (ρ * y ^ (ρ - 1)) 1 (y ^ ρ) (s ^ (-ρ)) := by
  have h : s ^ ρ ≠ 0 := (rpow_pos_of_pos hs ρ).ne'
  rw [kernel, rpow_one, div_rpow hy hs.le, div_rpow hy hs.le, rpow_neg hs.le, rpow_sub_one hs.ne']
  congr 1 <;> field_simp

/-- The Pareto density $\theta\, \sigma^\theta / y^{\theta+1}$ with the known scale $\sigma > 0$ and
the unknown shape $\theta$ has $c = 1/y$, $a = 1$ and $b = \log(y/\sigma)$, at
$y \ge \sigma$. -/
theorem paretoPDFReal_eq_kernel {σ : ℝ} (hσ : 0 < σ) (hy : σ ≤ y) (θ : ℝ) :
    paretoPDFReal σ θ y = kernel (1 / y) 1 (log (y / σ)) θ := by
  have hy' : 0 < y := hσ.trans_le hy
  rw [paretoPDFReal, ite_eq_left hy, kernel, rpow_one, log_div hy'.ne' hσ.ne', rpow_def_of_pos hσ,
    rpow_def_of_pos hy', show -(log y - log σ) * θ = log σ * θ + log y * -(θ + 1) + log y by ring,
    exp_add, exp_add, exp_log hy']
  field_simp

/-- The Burr XII density $c k\, y^{c-1} / (1 + y^c)^{k+1}$ with the known shape $c$ and the unknown
shape $k$ has the constant $c\, y^{c-1} / (1 + y^c)$, the order $a = 1$ and the rate
$b = \log(1 + y^c)$, at $y \ge 0$. For $0 < c < 1$ the density is infinite at $y = 0$, where Lean
gives it the value 0. The package requires $y > 0$. -/
theorem burrXII_eq_kernel (c k : ℝ) (hy : 0 ≤ y) :
    c * k * y ^ (c - 1) / (1 + y ^ c) ^ (k + 1)
      = kernel (c * y ^ (c - 1) / (1 + y ^ c)) 1 (log (1 + y ^ c)) k := by
  have h : 0 < 1 + y ^ c := by positivity
  rw [kernel, rpow_one, rpow_add_one h.ne', rpow_def_of_pos h, neg_mul, exp_neg]
  field_simp

/-- The Dagum density $\frac{r q}{y}\, \frac{(y/s)^{rq}}{((y/s)^r + 1)^{q+1}}$ with the known shape
$r$ and scale $s > 0$ and the unknown shape $q$ has $c = \frac{r/y}{1 + (y/s)^r}$, $a = 1$ and
$b = \log(1 + (s/y)^r)$, at $y > 0$. This $b$ is $\log(1 + (y/s)^r) - r\log(y/s)$. -/
theorem dagum_eq_kernel (r q : ℝ) {s : ℝ} (hs : 0 < s) (hy : 0 < y) :
    r * q / y * ((y / s) ^ (r * q) / ((y / s) ^ r + 1) ^ (q + 1))
      = kernel (r / y / (1 + (y / s) ^ r)) 1 (log (1 + (s / y) ^ r)) q := by
  have hx : 0 < (y / s) ^ r := by positivity
  have h : 1 + (s / y) ^ r = ((y / s) ^ r + 1) / (y / s) ^ r := by
    rw [← inv_div y s, inv_rpow (by positivity)]
    field_simp
  rw [kernel, rpow_one, h, rpow_mul (by positivity), rpow_add_one (by positivity), neg_mul, exp_neg,
    ← rpow_def_of_pos (by positivity), div_rpow (by positivity) hx.le, add_comm 1]
  have := (rpow_pos_of_pos hx q).ne'
  field_simp

/-- The Gompertz density $\beta\theta\, e^{\theta + \beta y - \theta e^{\beta y}}$ with the known
rate $\beta$ and the unknown shape $\theta$ has $c = \beta e^{\beta y}$, $a = 1$ and
$b = e^{\beta y} - 1$. The package requires $y > 0$ and $\beta > 0$. -/
theorem gompertz_eq_kernel (β y θ : ℝ) :
    β * θ * exp (θ + β * y - θ * exp (β * y))
      = kernel (β * exp (β * y)) 1 (exp (β * y) - 1) θ := by
  rw [kernel, rpow_one, show θ + β * y - θ * exp (β * y) = β * y + -(exp (β * y) - 1) * θ by ring,
    exp_add]
  ring

end Jumufraktiv
