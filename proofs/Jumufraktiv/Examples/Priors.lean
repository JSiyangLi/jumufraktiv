import Jumufraktiv.Priors.GeneralizedInverseGaussian
import Jumufraktiv.Priors.Mixture
import Jumufraktiv.Priors.PowerLaw
import Jumufraktiv.Priors.TruncatedNormal

/-!
# Examples with numbers for the priors

Each example applies a formula for a prior to numbers, so the conditions of the formula can hold
together.
-/

namespace Jumufraktiv.Example

open MeasureTheory ProbabilityTheory Set Real
open scoped NNReal

/-- The Pareto prior with shape 3 and minimum 2 has the fourth derivative
$M^{(4)}(-1) = 24\, e^{-2}$, although its fourth moment is infinite. -/
theorem pareto_order_four : caputoDeriv 4 (priorMgf (paretoPrior 3 2)) (-1) = 24 * exp (-2) := by
  rw [caputoDeriv_paretoPrior (by norm_num) (by norm_num) (by norm_num),
    show (4 : ℝ) - 3 = 1 by norm_num, upperGamma_one]
  norm_num

/-- The Pareto prior with shape 3 and minimum 2 has the mean 3. -/
theorem pareto_mean : caputoDeriv 1 (priorMgf (paretoPrior 3 2)) 0 = 3 := by
  rw [caputoDeriv_paretoPrior_zero (by norm_num) (by norm_num) (by norm_num)]
  norm_num

/-- The heaviside prior with threshold 1 has the Laplace transform $M(-2) = e^{-2} / 2$. -/
theorem heaviside_transform : priorMgf (heavisidePrior 1) (-2) = exp (-2) / 2 := by
  rw [priorMgf_heavisidePrior (by norm_num) (by norm_num)]
  norm_num

/-- The power prior with exponent $1/2$ has the derivative of order $1/2$
$D^{1/2} M(-4) = 1/4$. -/
theorem power_half_order : caputoDeriv (1 / 2) (priorMgf (powerPrior (1 / 2))) (-4) = 1 / 4 := by
  rw [caputoDeriv_powerPrior (by norm_num) (by norm_num) (by norm_num)]
  norm_num [rpow_neg_one]

/-- The truncated log-uniform prior with lower limit $1/2$ has the first derivative
$M'(-2) = e^{-1} / 2$. -/
theorem logUniform_order_one :
    caputoDeriv 1 (priorMgf (logUniformPrior (1 / 2))) (-2) = exp (-1) / 2 := by
  rw [caputoDeriv_logUniformPrior (by norm_num) (by norm_num), upperGamma_one]
  norm_num [rpow_neg_one]
  ring

/-- The uniform prior between 0 and 2 has the second moment $4/3$. -/
theorem uniform_second_moment : caputoDeriv 2 (priorMgf (uniformPrior 0 2)) 0 = 4 / 3 := by
  rw [caputoDeriv_uniformPrior_zero le_rfl (by norm_num) (by norm_num)]
  norm_num [show (2 : ℝ) + 1 = (3 : ℕ) by norm_num, rpow_natCast]

/-- The uniform prior between 0 and 2 has $M(-1) = (1 - e^{-2}) / 2$, here from the formula with the
incomplete gamma function at the order 0. -/
theorem uniform_mgf : caputoDeriv 0 (priorMgf (uniformPrior 0 2)) (-1) = (1 - exp (-2)) / 2 := by
  rw [caputoDeriv_uniformPrior le_rfl (by norm_num) (by norm_num) (by norm_num), zero_add,
    upperGamma_one, upperGamma_one]
  norm_num

/-- The series for the uniform prior between 0 and 2 at the order 0 and $t = 1$ has the sum
$M(1) = (e^2 - 1) / 2$. -/
theorem uniform_series :
    HasSum (fun k : ℕ => 2 ^ k / ((k.factorial : ℝ) * (k + 1))) ((exp 2 - 1) / 2) := by
  have h := hasSum_caputoDeriv_uniformPrior le_rfl (two_pos (α := ℝ)) neg_one_lt_zero 1
  rw [caputoDeriv_zero, priorMgf_uniformPrior le_rfl two_pos one_ne_zero] at h
  convert! h using 1
  · funext k
    have hk : (0 : ℝ) + 1 + k = ((k + 1 : ℕ) : ℝ) := by push_cast; ring
    rw [hk, rpow_natCast, rpow_natCast, zero_pow k.succ_ne_zero, pow_succ]
    push_cast
    field_simp
    simp
  · norm_num

/-- The broken power-law prior with slopes 1 and 3, minimum 1 and break 2 has the second moment 7.
The order 2 lies between the slopes. A Pareto prior with the first slope has an infinite second
moment. -/
theorem brokenPowerLaw_second_moment :
    caputoDeriv 2 (priorMgf (brokenPowerLawPrior 1 3 1 2)) 0 = 7 := by
  rw [caputoDeriv_brokenPowerLawPrior_zero (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)]
  norm_num [show (2 : ℝ) - 1 = 1 by norm_num]

/-- The mean of the same prior, at the order equal to the first slope, is $\log 2 + 3/2$. -/
theorem brokenPowerLaw_mean :
    caputoDeriv 1 (priorMgf (brokenPowerLawPrior 1 3 1 2)) 0 = log 2 + 3 / 2 := by
  rw [caputoDeriv_brokenPowerLawPrior_zero_slope (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)]
  norm_num

/-- The broken power-law prior with both slopes 1, minimum 1 and break 2 has the second derivative
$M''(-1) = e^{-1}$. It is the Pareto prior with shape 1 and minimum 1. -/
theorem brokenPowerLaw_order_two :
    caputoDeriv 2 (priorMgf (brokenPowerLawPrior 1 1 1 2)) (-1) = exp (-1) := by
  rw [caputoDeriv_brokenPowerLawPrior (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num), show (2 : ℝ) - 1 = 1 by norm_num, upperGamma_one, upperGamma_one]
  norm_num

/-- The generalized inverse Gaussian prior with $p = 1/2$, $\chi = 1$ and $\psi = 4$ has
$M(3/2) = 2e$. Its moment-generating function is finite for $t < 2$. -/
theorem gig_mgf : priorMgf (gigPrior (1 / 2) 1 4) (3 / 2) = 2 * exp 1 := by
  rw [← caputoDeriv_zero (priorMgf _), caputoDeriv_gigPrior (by norm_num) (by norm_num)
    (by norm_num), add_zero, show √(1 * 4) = 2 by
      rw [show (1 : ℝ) * 4 = 2 ^ 2 by norm_num, sqrt_sq zero_le_two],
    show √(1 * (4 - 2 * (3 / 2))) = 1 by norm_num, besselK_one_half one_pos,
    besselK_one_half two_pos, show π / (2 * 1) = 2 * (π / (2 * 2)) by ring,
    sqrt_mul zero_le_two, show (4 : ℝ) / (4 - 2 * (3 / 2)) = 2 ^ (2 : ℝ) by norm_num,
    ← rpow_mul zero_le_two, show (2 : ℝ) * (1 / 2 / 2) = 1 / 2 by norm_num, ← sqrt_eq_rpow,
    zero_div, rpow_zero, show exp (-1) = exp (-2) * exp 1 by rw [← exp_add]; norm_num]
  have h := mul_self_sqrt (zero_le_two (α := ℝ))
  field_simp
  linarith

/-- The posterior of the same prior under the likelihood $\theta e^{-\theta}$ has the parameters
$p = 3/2$, $\chi = 1$ and $\psi = 6$. -/
theorem gig_posterior :
    posterior (gigPrior (1 / 2) 1 4) (kernel 1 1 1) = gigPrior (3 / 2) 1 6 := by
  rw [posterior_gigPrior one_pos (by norm_num) one_pos 1 (by norm_num)]
  norm_num

/-- The moment-generating function of the inverse Gaussian prior with mean 1 and shape 2 has the
value $e^2$ at its last point $t = 1$. -/
theorem inverseGaussian_edge : priorMgf (inverseGaussianPrior 1 2) 1 = exp 2 := by
  rw [priorMgf_inverseGaussianPrior one_pos two_pos (by norm_num)]
  norm_num

/-- The inverse Gaussian prior with mean 1 and shape 2 has $M(3/4) = e$ and $M'(3/4) = 2e$. -/
theorem inverseGaussian_order_one :
    priorMgf (inverseGaussianPrior 1 2) (3 / 4) = exp 1
      ∧ caputoDeriv 1 (priorMgf (inverseGaussianPrior 1 2)) (3 / 4) = 2 * exp 1 := by
  have hr : √(1 - 2 * 1 ^ 2 * (3 / 4) / 2) = 1 / 2 := by
    rw [show (1 : ℝ) - 2 * 1 ^ 2 * (3 / 4) / 2 = (1 / 2) ^ 2 by norm_num, sqrt_sq (by norm_num)]
  have h : priorMgf (inverseGaussianPrior 1 2) (3 / 4) = exp 1 := by
    rw [priorMgf_inverseGaussianPrior one_pos two_pos (by norm_num), hr]
    norm_num
  refine ⟨h, ?_⟩
  have hK := (besselK_pos one_pos (1 / 2)).ne'
  rw [caputoDeriv_inverseGaussianPrior one_pos two_pos (by norm_num) 1 rfl, h, hr,
    show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num, show (2 : ℝ) / (1 / (1 / 2)) = 1 by norm_num,
    div_self hK, rpow_one]
  ring

/-- The equal mixture of the gamma distributions with shapes 1 and 2 and rates 1 and 2 has
$M'(-1) = 59/216$. -/
theorem gammaMixture_order_one :
    caputoDeriv 1 (priorMgf (mixture Finset.univ (fun _ : Fin 2 => 1 / 2)
      fun k => gammaMeasure (![1, 2] k) (![1, 2] k))) (-1) = 59 / 216 := by
  have h3 : Gamma 3 = 2 := by simp
  rw [caputoDeriv_gammaMixture (by simp [Fin.forall_fin_two]) (by simp [Fin.forall_fin_two])
    (by norm_num [Fin.forall_fin_two]) (by norm_num [Fin.forall_fin_two]), Fin.sum_univ_two]
  norm_num [h3, show (3 : ℝ) = (3 : ℕ) by norm_num, rpow_natCast]

/-- The posterior of the same mixture under the likelihood $\theta e^{-\theta}$ is the mixture of
the gamma distributions with shapes 2 and 3 and rates 2 and 3, with the weights $27/59$ and
$32/59$. -/
theorem gammaMixture_posterior :
    posterior (mixture Finset.univ (fun _ : Fin 2 => 1 / 2)
        fun k => gammaMeasure (![1, 2] k) (![1, 2] k)) (kernel 1 1 1)
      = mixture Finset.univ ![27 / 59, 32 / 59] fun k => gammaMeasure (![2, 3] k) (![2, 3] k) := by
  have h3 : Gamma 3 = 2 := by simp
  rw [posterior_gammaMixture (by simp [Fin.forall_fin_two]) (by simp [Fin.forall_fin_two]) one_pos
    (by norm_num [Fin.forall_fin_two]) (by norm_num [Fin.forall_fin_two]) fun _ => rfl]
  simp only [mixture, Fin.sum_univ_two]
  norm_num [h3, show (3 : ℝ) = (3 : ℕ) by norm_num, rpow_natCast, toNNReal_div]

/-- The truncated normal prior with $\mu = 0$, $\sigma = 1$ and $\ell = 0$, which is the half-normal
distribution, has $M(1) = 2 \sqrt{e}\, S(-1)$. -/
theorem halfNormal_mgf :
    priorMgf (truncatedNormalPrior 0 1 0) 1 = 2 * exp (1 / 2) * normalTail (-1) := by
  rw [priorMgf_truncatedNormalPrior one_pos, show ((0 : ℝ) - 0) / 1 = 0 by norm_num,
    normalTail_zero]
  norm_num
  ring

/-- The mean of the same prior is $\sqrt{2/\pi}$. -/
theorem halfNormal_mean : ∫ θ, θ ∂truncatedNormalPrior 0 1 0 = √(2 / π) := by
  rw [integral_id_truncatedNormalPrior one_pos, show ((0 : ℝ) - 0) / 1 = 0 by norm_num,
    normalTail_zero, show 2 / π = 2 ^ 2 / (2 * π) by field_simp, sqrt_div (by norm_num),
    sqrt_sq zero_le_two]
  norm_num
  ring

end Jumufraktiv.Example
