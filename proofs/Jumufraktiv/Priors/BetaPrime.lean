import Jumufraktiv.Mgf
import Mathlib.Probability.Distributions.Beta

/-!
# The beta-prime prior

The derivatives of its moment-generating function are values of Tricomi's confluent hypergeometric
function. Mathlib does not have this function, so it is defined here by its integral. The proofs do
not show that a program or a table which names a function `U` computes the same integral.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real

variable {a b s t z : ℝ}

/-- Tricomi's confluent hypergeometric function for $a > 0$ and $z > 0$, defined by the integral
$U(a, b, z) = \frac{1}{\Gamma(a)} \int_0^\infty e^{-zx}\, x^{a-1}\, (1 + x)^{b-a-1}\, dx$. This
integral is in the Digital Library of Mathematical Functions (DLMF, chapter 13). The proofs do not
cover the link to other definitions of $U$, such as the one in SciPy. -/
noncomputable def tricomiU (a b z : ℝ) : ℝ :=
  1 / Gamma a * ∫ x in Ioi 0, exp (-z * x) * x ^ (a - 1) * (1 + x) ^ (b - a - 1)

theorem integrableOn_rpow_mul_exp (ha : 0 < a) (hz : 0 < z) :
    IntegrableOn (fun x => x ^ (a - 1) * exp (-(z * x))) (Ioi 0) := by
  refine .of_integral_ne_zero ?_
  rw [integral_rpow_mul_exp_neg_mul_Ioi ha hz]
  positivity

/-- The integral that defines $U(a, b, z)$ is finite for $a > 0$, $z > 0$ and every real $b$. -/
theorem integrableOn_tricomiU (ha : 0 < a) (hz : 0 < z) (b : ℝ) :
    IntegrableOn (fun x => exp (-z * x) * x ^ (a - 1) * (1 + x) ^ (b - a - 1)) (Ioi 0) := by
  obtain ⟨m, hm⟩ := exists_nat_ge (b - a - 1)
  have h : IntegrableOn (fun x => ∑ k ∈ Finset.range (m + 1),
      (m.choose k : ℝ) * (x ^ (a + k - 1) * exp (-(z * x)))) (Ioi 0) :=
    integrable_finsetSum _ fun k _ =>
      (integrableOn_rpow_mul_exp (a := a + k) (by positivity) hz).const_mul _
  refine h.mono' (Measurable.aestronglyMeasurable (by fun_prop))
    ((ae_restrict_mem measurableSet_Ioi).mono fun x (hx : 0 < x) => ?_)
  have hle : (1 + x) ^ (b - a - 1) ≤ (1 + x) ^ m := by
    rw [← rpow_natCast]
    exact rpow_le_rpow_of_exponent_le (by linarith) hm
  rw [norm_of_nonneg (by positivity)]
  calc exp (-z * x) * x ^ (a - 1) * (1 + x) ^ (b - a - 1)
      ≤ exp (-z * x) * x ^ (a - 1) * (1 + x) ^ m := by gcongr
    _ = _ := by
      rw [add_comm 1 x, add_pow, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [show a + k - 1 = a - 1 + k by ring, rpow_add_natCast hx.ne', one_pow, neg_mul]
      ring

/-- $U(a, a + 1, z) = z^{-a}$ for $a > 0$ and $z > 0$ (DLMF, chapter 13). -/
theorem tricomiU_add_one (ha : 0 < a) (hz : 0 < z) : tricomiU a (a + 1) z = z ^ (-a) := by
  have h := integral_rpow_mul_exp_neg_mul_Ioi ha hz
  have := (Gamma_pos_of_pos ha).ne'
  simp [tricomiU, mul_comm (exp _), h, inv_rpow hz.le, rpow_neg hz.le, field]

/-- The density of the beta-prime prior with shapes $a$ and $b$ and scale $s$ at $\theta > 0$,
$\frac{1}{B(a, b)\, s} (\theta/s)^{a-1} (1 + \theta/s)^{-a-b}$, where
$B(a, b) = \Gamma(a)\, \Gamma(b) / \Gamma(a + b)$. -/
noncomputable def betaPrimePDF (a b s θ : ℝ) : ℝ :=
  1 / (beta a b * s) * (θ / s) ^ (a - 1) * (1 + θ / s) ^ (-a - b)

/-- The beta-prime prior with shapes $a, b > 0$ and scale $s > 0$, the distribution on the positive
numbers with the density above. -/
noncomputable def betaPrimeMeasure (a b s : ℝ) : Measure ℝ :=
  (volume.restrict (Ioi 0)).withDensity fun θ => ENNReal.ofReal (betaPrimePDF a b s θ)

theorem betaPrimeMeasure_pos : ∀ᵐ θ ∂betaPrimeMeasure a b s, 0 < θ :=
  (withDensity_absolutelyContinuous _ _).ae_le (ae_restrict_mem measurableSet_Ioi)

theorem image_odds (hs : 0 < s) : (fun u => s * (u / (1 - u))) '' Ioo 0 1 = Ioi 0 := by
  ext θ
  constructor
  · rintro ⟨u, ⟨h0, h1⟩, rfl⟩
    exact mul_pos hs (div_pos h0 (sub_pos.2 h1))
  · intro (hθ : 0 < θ)
    refine ⟨θ / (s + θ), ⟨by positivity, (div_lt_one (by positivity)).2 (by linarith)⟩, ?_⟩
    have : s + θ ≠ 0 := by positivity
    beta_reduce
    rw [one_sub_div this, add_sub_cancel_right]
    field_simp

theorem hasDerivAt_odds {u : ℝ} (hu : 1 - u ≠ 0) :
    HasDerivAt (fun u => s * (u / (1 - u))) (s * (1 / (1 - u) ^ 2)) u := by
  convert! ((hasDerivAt_id u).div ((hasDerivAt_id u).const_sub 1) hu).const_mul s using 2
  simp

theorem betaPrimePDF_odds (hs : 0 < s) {u : ℝ} (hu : u ∈ Ioo 0 1) :
    |s * (1 / (1 - u) ^ 2)| * betaPrimePDF a b s (s * (u / (1 - u)))
      = 1 / beta a b * u ^ (a - 1) * (1 - u) ^ (b - 1) := by
  obtain ⟨w, hw⟩ : ∃ w, w = 1 - u := ⟨_, rfl⟩
  have hw0 : 0 < w := by rw [hw]; exact sub_pos.2 hu.2
  have h1 : 1 + u / w = w⁻¹ := by field_simp; rw [hw]; ring
  rw [← hw, abs_of_pos (by positivity), betaPrimePDF, mul_div_cancel_left₀ _ hs.ne', h1,
    div_rpow hu.1.le hw0.le, inv_rpow hw0.le, ← rpow_neg hw0.le,
    show -(-a - b) = (a - 1) + (b - 1) + (2 : ℕ) by push_cast; ring, rpow_add_natCast hw0.ne',
    rpow_add hw0]
  field_simp

/-- The beta-prime prior is a probability distribution for shapes $a, b > 0$ and a scale $s > 0$.
The substitution $\theta = s\, u / (1 - u)$ turns its density into that of the beta distribution. -/
theorem isProbabilityMeasure_betaPrimeMeasure (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) :
    IsProbabilityMeasure (betaPrimeMeasure a b s) := by
  refine ⟨?_⟩
  rw [betaPrimeMeasure, withDensity_apply _ .univ, Measure.restrict_univ, ← image_odds hs,
    lintegral_image_eq_lintegral_abs_deriv_mul measurableSet_Ioo
      (fun u hu => (hasDerivAt_odds (sub_pos.2 hu.2).ne').hasDerivWithinAt) ?_,
    ← lintegral_betaPDF_eq_one ha hb, lintegral_betaPDF]
  · refine setLIntegral_congr_fun measurableSet_Ioo fun u hu => ?_
    simp only [← ENNReal.ofReal_mul (abs_nonneg _), betaPrimePDF_odds hs hu]
  · intro u hu v hv h
    have hu' := (sub_pos.2 hu.2).ne'
    have hv' := (sub_pos.2 hv.2).ne'
    have := (div_eq_div_iff hu' hv').1 (mul_left_cancel₀ hs.ne' h)
    linarith

theorem integral_betaPrimeMeasure (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) (f : ℝ → ℝ) :
    ∫ θ, f θ ∂betaPrimeMeasure a b s = ∫ θ in Ioi 0, betaPrimePDF a b s θ * f θ := by
  rw [betaPrimeMeasure, integral_withDensity_eq_integral_toReal_smul
    (by unfold betaPrimePDF; fun_prop) (by simp)]
  refine setIntegral_congr_fun measurableSet_Ioi fun θ (hθ : 0 < θ) => ?_
  have := beta_pos ha hb
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal (by unfold betaPrimePDF; positivity)]

/-- The derivative of real order $q > -a$ of the moment-generating function of the beta-prime prior
with shapes $a, b > 0$ and scale $s > 0$ is, at every $t < 0$, $D^q M(t)
= s^q\, \frac{\Gamma(a + b)\, \Gamma(a + q)}{\Gamma(a)\, \Gamma(b)}\, U(a + q,\, 1 + q - b,\, -st)$.
-/
theorem caputoDeriv_betaPrimeMeasure (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) (ht : t < 0) {q : ℝ}
    (hq : 0 < a + q) :
    caputoDeriv q (priorMgf (betaPrimeMeasure a b s)) t
      = s ^ q * (Gamma (a + b) * Gamma (a + q) / (Gamma a * Gamma b))
        * tricomiU (a + q) (1 + q - b) (-s * t) := by
  have := isProbabilityMeasure_betaPrimeMeasure ha hb hs
  have hsub : ∫ θ in Ioi 0, betaPrimePDF a b s θ * (θ ^ q * exp (t * θ))
      = s * ∫ x in Ioi 0, betaPrimePDF a b s (s * x) * ((s * x) ^ q * exp (t * (s * x))) := by
    simpa using (integral_comp_mul_left_Ioi'
      (fun θ => betaPrimePDF a b s θ * (θ ^ q * exp (t * θ))) 0 hs).symm
  have hint : ∫ x in Ioi 0, betaPrimePDF a b s (s * x) * ((s * x) ^ q * exp (t * (s * x)))
      = ∫ x in Ioi 0, s ^ q / (beta a b * s) * (exp (-(-s * t) * x) * x ^ (a + q - 1)
          * (1 + x) ^ (1 + q - b - (a + q) - 1)) := by
    refine setIntegral_congr_fun measurableSet_Ioi fun x (hx : 0 < x) => ?_
    simp only [betaPrimePDF, mul_div_cancel_left₀ _ hs.ne', mul_rpow hs.le hx.le,
      show a + q - 1 = a - 1 + q by ring, rpow_add hx,
      show 1 + q - b - (a + q) - 1 = -a - b by ring, show t * (s * x) = -(-s * t) * x by ring]
    ring
  have h1 := (Gamma_pos_of_pos ha).ne'
  have h2 := (Gamma_pos_of_pos hb).ne'
  have h3 := (Gamma_pos_of_pos (add_pos ha hb)).ne'
  have h4 := (Gamma_pos_of_pos hq).ne'
  rw [caputoDeriv_priorMgf betaPrimeMeasure_pos
    (integrable_exp_of_nonpos betaPrimeMeasure_pos ht.le), integral_betaPrimeMeasure ha hb hs,
    hsub, hint, integral_const_mul, tricomiU, beta]
  field_simp

theorem betaPrimePDF_mul_rpow (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) {q θ : ℝ} (hq : 0 < a + q)
    (hqb : q < b) (hθ : 0 < θ) :
    betaPrimePDF a b s θ * θ ^ q
      = s ^ q * (beta (a + q) (b - q) / beta a b) * betaPrimePDF (a + q) (b - q) s θ := by
  have h1 := (beta_pos ha hb).ne'
  have h2 := (beta_pos hq (sub_pos.2 hqb)).ne'
  have h3 : θ ^ q = s ^ q * (θ / s) ^ q := by
    rw [← mul_rpow hs.le (by positivity), mul_div_cancel₀ _ hs.ne']
  rw [betaPrimePDF, betaPrimePDF, h3, show a + q - 1 = a - 1 + q by ring,
    rpow_add (by positivity), show -(a + q) - (b - q) = -a - b by ring]
  field_simp

/-- The moment of real order $q$ of the beta-prime prior with shapes $a, b > 0$ and scale $s > 0$ is
$\int \theta^q\, \mu(d\theta) = s^q\, \frac{\Gamma(a + q)\, \Gamma(b - q)}{\Gamma(a)\, \Gamma(b)}$
for $-a < q < b$. -/
theorem integral_rpow_betaPrimeMeasure (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) {q : ℝ}
    (hq : 0 < a + q) (hqb : q < b) :
    ∫ θ, θ ^ q ∂betaPrimeMeasure a b s
      = s ^ q * (Gamma (a + q) * Gamma (b - q) / (Gamma a * Gamma b)) := by
  have := isProbabilityMeasure_betaPrimeMeasure hq (sub_pos.2 hqb) hs
  have h := integral_betaPrimeMeasure hq (sub_pos.2 hqb) hs fun _ => 1
  have h3 := (Gamma_pos_of_pos (add_pos ha hb)).ne'
  simp only [integral_const, probReal_univ, one_smul, mul_one] at h
  rw [integral_betaPrimeMeasure ha hb hs, setIntegral_congr_fun measurableSet_Ioi fun θ hθ =>
    betaPrimePDF_mul_rpow ha hb hs hq hqb hθ, integral_const_mul, ← h, beta, beta,
    show a + q + (b - q) = a + b by ring]
  field_simp

/-- The moment of order $q > -a$ of the beta-prime prior with shapes $a, b > 0$ and scale $s > 0$ is
finite exactly when $q < b$. -/
theorem integrable_rpow_betaPrimeMeasure_iff (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) {q : ℝ}
    (hq : 0 < a + q) : Integrable (fun θ => θ ^ q) (betaPrimeMeasure a b s) ↔ q < b := by
  refine ⟨fun h => ?_, fun h => .of_integral_ne_zero ?_⟩
  · have hB := beta_pos ha hb
    rw [betaPrimeMeasure, integrable_withDensity_iff_integrable_smul'
      (by unfold betaPrimePDF; fun_prop) (by simp)] at h
    have h' : IntegrableOn (fun θ => θ ^ (q - b - 1)) (Ioi s) := by
      refine (IntegrableOn.mono_set h (Ioi_subset_Ioi hs.le)).const_mul
        (beta a b * s * 2 ^ (a + b) / s ^ (b + 1)) |>.mono' (by fun_prop) ?_
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with θ (hθs : s < θ)
      have hθ := hs.trans hθs
      have h1 : (2 * (θ / s)) ^ (-a - b) ≤ (1 + θ / s) ^ (-a - b) :=
        rpow_le_rpow_of_nonpos (by positivity) (by linarith [(one_lt_div hs).2 hθs])
          (by linarith)
      rw [norm_of_nonneg (by positivity), smul_eq_mul,
        ENNReal.toReal_ofReal (by unfold betaPrimePDF; positivity), betaPrimePDF]
      calc θ ^ (q - b - 1) = beta a b * s * 2 ^ (a + b) / s ^ (b + 1)
            * (1 / (beta a b * s) * (θ / s) ^ (a - 1) * (2 * (θ / s)) ^ (-a - b) * θ ^ q) := by
            rw [show -a - b = -(a + b) by ring, rpow_neg (by positivity),
              mul_rpow zero_le_two (by positivity), div_rpow hθ.le hs.le, div_rpow hθ.le hs.le]
            simp only [rpow_sub hθ, rpow_sub hs, rpow_add hθ, rpow_add hs, rpow_one]
            field_simp
        _ ≤ _ := by gcongr
    linarith [(integrableOn_Ioi_rpow_iff hs).1 h']
  · rw [integral_rpow_betaPrimeMeasure ha hb hs hq h]
    have := sub_pos.2 h
    positivity

/-- The moment-generating function of the beta-prime prior with shapes $a, b > 0$ and scale $s > 0$
is finite at $t$ exactly when $t \le 0$. If it were finite at some $t > 0$, then every moment of
order $q \ge 0$ would be finite. The moments of order $q \ge b$ are infinite. -/
theorem integrable_exp_betaPrimeMeasure_iff (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) :
    Integrable (fun θ => exp (t * θ)) (betaPrimeMeasure a b s) ↔ t ≤ 0 := by
  have := isProbabilityMeasure_betaPrimeMeasure ha hb hs
  refine ⟨fun h => ?_, integrable_exp_of_nonpos betaPrimeMeasure_pos⟩
  by_contra! ht
  have hmom := integrable_rpow_mul_exp betaPrimeMeasure_pos h ht hb.le
  simp only [zero_mul, exp_zero, mul_one] at hmom
  exact lt_irrefl b ((integrable_rpow_betaPrimeMeasure_iff ha hb hs (add_pos ha hb)).1 hmom)

/-- The derivative of real order $-a < q < b$ of the moment-generating function of the beta-prime
prior with shapes $a, b > 0$ and scale $s > 0$ at 0, the last point where it is finite, is the
moment $D^q M(0) = s^q\, \frac{\Gamma(a + q)\, \Gamma(b - q)}{\Gamma(a)\, \Gamma(b)}$. -/
theorem caputoDeriv_betaPrimeMeasure_zero (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) {q : ℝ}
    (hq : 0 < a + q) (hqb : q < b) :
    caputoDeriv q (priorMgf (betaPrimeMeasure a b s)) 0
      = s ^ q * (Gamma (a + q) * Gamma (b - q) / (Gamma a * Gamma b)) := by
  have := isProbabilityMeasure_betaPrimeMeasure ha hb hs
  rw [caputoDeriv_priorMgf betaPrimeMeasure_pos (by simp),
    ← integral_rpow_betaPrimeMeasure ha hb hs hq hqb]
  simp

end Jumufraktiv
