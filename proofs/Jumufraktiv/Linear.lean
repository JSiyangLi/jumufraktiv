import Jumufraktiv.Evidence
import Mathlib.Algebra.MvPolynomial.Funext
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.MeasureTheory.Measure.Prod

/-!
# Several latent parameters

Observation `i` has the parameter `β i = d i + ∑ j, R i j * θ j`, with an offset `d i ≥ 0` and a
design matrix `R` without negative entries. The latent parameters `θ j` are positive and have
independent priors `μ j`, which may be improper. The likelihood of observation `i` is
`c i * β i ^ a i * exp (-b i * β i)`. The file expands the product of these likelihoods in powers of
the latent parameters. The evidence and the joint posterior are then finite sums of products of
derivatives of the moment-generating functions of the priors.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real Finset
open scoped NNReal ENNReal Nat

variable {ι G K : Type*}

/-- The data of a model with several latent parameters. Observation $i$ has the parameter
$\beta_i = d_i + \sum_j R_{ij}\, \theta_j$ and the likelihood
$c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$. The set `expanded` holds the observations whose power
$\beta_i^{a_i}$ is multiplied out. Each other observation has one term in $\beta_i$, which `term`
names: `none` is the offset $d_i$, and `some j` is $R_{ij}\, \theta_j$. -/
structure LinearModel (ι G : Type*) where
  c : ι → ℝ
  a : ι → ℝ
  b : ι → ℝ
  d : ι → ℝ
  R : ι → G → ℝ
  expanded : Finset ι
  term : ι → Option G

namespace LinearModel

/-- The factor of one term of $\beta_i$. It is $d_i$ for the offset and $R_{ij}$ for the latent
parameter $j$. -/
def slope (m : LinearModel ι G) (i : ι) (o : Option G) : ℝ := o.elim (m.d i) (m.R i)

/-- The conditions on the data of a model. The offsets and the entries of the design matrix are not
negative. The order of each observation in `expanded` is a whole number, 0 included. Each other
observation has exactly one term that is not 0, and its order can be any real number. -/
structure Valid (m : LinearModel ι G) : Prop where
  slope_nonneg : ∀ i o, 0 ≤ m.slope i o
  whole : ∀ i ∈ m.expanded, ∃ n : ℕ, m.a i = n
  term_ne_zero : ∀ i ∉ m.expanded, m.slope i (m.term i) ≠ 0
  eq_term : ∀ i ∉ m.expanded, ∀ o, m.slope i o ≠ 0 → o = m.term i

variable [Fintype ι] [DecidableEq ι] [Fintype G] [DecidableEq G] (m : LinearModel ι G)

/-- The parameter of one observation, $\beta_i = d_i + \sum_j R_{ij}\, \theta_j$. -/
def param (i : ι) (θ : G → ℝ) : ℝ := m.d i + ∑ j, m.R i j * θ j

/-- The likelihood of all observations, $\prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$. -/
noncomputable def likelihood (θ : G → ℝ) : ℝ :=
  ∏ i, kernel (m.c i) (m.a i) (m.b i) (m.param i θ)

/-- The order $A_j$ that the latent parameter $j$ gets from the observations of one term. It is the
sum of their orders $a_i$. -/
noncomputable def order (j : G) : ℝ := ∑ i with i ∉ m.expanded ∧ m.term i = some j, m.a i

/-- The rate $B_j = \sum_i b_i R_{ij}$ of the latent parameter $j$, over all observations. -/
def rate (j : G) : ℝ := ∑ i, m.b i * m.R i j

/-- The factor of the likelihood that does not depend on the latent parameters. It is
$\prod_i c_i e^{-b_i d_i}$ times $r_i^{a_i}$ for each observation with one term, where $r_i$ is the
factor of this term. -/
noncomputable def const : ℝ :=
  (∏ i, m.c i * exp (-m.b i * m.d i)) * ∏ i with i ∉ m.expanded, m.slope i (m.term i) ^ m.a i

/-- The ways to multiply out the powers. For an observation in `expanded`, $k_i$ says how many of
the $a_i$ factors $\beta_i$ contribute each of its terms, so that these numbers have the sum $a_i$.
For each other observation $k_i = 0$. -/
noncomputable def splits : Finset (ι → Option G → ℕ) :=
  Fintype.piFinset fun i => univ.piAntidiag (if i ∈ m.expanded then ⌊m.a i⌋₊ else 0)

/-- The coefficient $w(k)$ of one way to multiply out the powers. For each observation it is the
multinomial coefficient of $k_i$ times the factors $d_i$ and $R_{ij}$, each to its power in
$k_i$. -/
noncomputable def coeff (k : ι → Option G → ℕ) : ℝ :=
  ∏ i, Nat.multinomial univ (k i) * ∏ o, m.slope i o ^ k i o

/-- The power of the latent parameter $j$ in one way to multiply out, $|k|_j = \sum_i k_{ij}$. -/
def power (k : ι → Option G → ℕ) (j : G) : ℕ := ∑ i, k i (some j)

/-- The sum $S(q, t) = \sum_k w(k) \prod_j D^{q_j + |k|_j} M_j(t_j)$ over the ways $k$ to multiply
out the powers. Here $M_j$ is the moment-generating function of the prior of the latent parameter
$j$. The sum has finitely many terms. -/
noncomputable def expansion (μ : G → Measure ℝ) (q t : G → ℝ) : ℝ :=
  ∑ k ∈ m.splits, m.coeff k * ∏ j, caputoDeriv (q j + power k j) (priorMgf (μ j)) (t j)

/-- The largest power of the latent parameter $j$ when the powers are multiplied out. It is the sum
of the orders $a_i$ of the observations in `expanded` with $R_{ij} \ne 0$. -/
noncomputable def reach (j : G) : ℝ := ∑ i ∈ m.expanded with m.R i j ≠ 0, m.a i

variable {m} {μ : G → Measure ℝ} {θ : G → ℝ} {k : ι → Option G → ℕ} {q r : G → ℝ}

omit [Fintype ι] [DecidableEq ι] [DecidableEq G] in
theorem param_eq (i : ι) (θ : G → ℝ) :
    m.param i θ = ∑ o, m.slope i o * o.elim 1 θ := by
  simp [param, slope, Fintype.sum_option]

omit [Fintype ι] [DecidableEq ι] in
theorem param_pow (i : ι) (θ : G → ℝ) (n : ℕ) :
    m.param i θ ^ n = ∑ l ∈ univ.piAntidiag n,
      Nat.multinomial univ l * (∏ o, m.slope i o ^ l o) * ∏ j, θ j ^ l (some j) := by
  rw [param_eq, sum_pow_eq_sum_piAntidiag]
  refine sum_congr rfl fun l _ => ?_
  simp [mul_pow, prod_mul_distrib, Fintype.prod_option, mul_assoc]

omit [Fintype ι] in
theorem param_rpow (hm : m.Valid) (hθ : ∀ j, 0 < θ j) (i : ι) :
    m.param i θ ^ m.a i =
      (if i ∈ m.expanded then 1 else m.slope i (m.term i) ^ m.a i * (m.term i).elim 1 θ ^ m.a i)
      * ∑ l ∈ univ.piAntidiag (if i ∈ m.expanded then ⌊m.a i⌋₊ else 0),
          Nat.multinomial univ l * (∏ o, m.slope i o ^ l o) * ∏ j, θ j ^ l (some j) := by
  split_ifs with hi
  · obtain ⟨n, hn⟩ := hm.whole i hi
    rw [hn, rpow_natCast, param_pow, Nat.floor_natCast, one_mul]
  · have h1 : m.param i θ = m.slope i (m.term i) * (m.term i).elim 1 θ := by
      rw [param_eq]
      refine Fintype.sum_eq_single _ fun o ho => ?_
      rw [not_not.1 fun h => ho (hm.eq_term i hi o h), zero_mul]
    have h2 : 0 ≤ (m.term i).elim 1 θ := by cases m.term i <;> simp [(hθ _).le]
    simp [h1, mul_rpow (hm.slope_nonneg _ _) h2, piAntidiag_zero, Nat.multinomial]

theorem prod_term_rpow (hθ : ∀ j, 0 < θ j) :
    ∏ i with i ∉ m.expanded, (m.term i).elim 1 θ ^ m.a i = ∏ j, θ j ^ m.order j := by
  have h (i : ι) : (m.term i).elim 1 θ ^ m.a i
      = ∏ j, if m.term i = some j then θ j ^ m.a i else 1 := by
    cases m.term i <;> simp
  simp only [h, order, rpow_sum_of_pos (hθ _), ← filter_filter]
  rw [prod_comm]
  simp only [← prod_filter]

/-- The likelihood multiplied out. For $\theta_j > 0$,
$\prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}
= C \sum_k w(k) \prod_j \theta_j^{A_j + |k|_j} e^{-B_j \theta_j}$.
The sum is over the ways $k$ to multiply out the powers of the observations in `expanded`, and
$w(k)$ is the product of a multinomial coefficient and powers of $d_i$ and $R_{ij}$. The constant
$C$, the orders $A_j$ and the rates $B_j = \sum_i b_i R_{ij}$ do not depend on $k$. If every
observation is in `expanded`, then $C = \prod_i c_i e^{-b_i d_i}$ and $A_j = 0$. -/
theorem likelihood_eq (hm : m.Valid) (hθ : ∀ j, 0 < θ j) :
    m.likelihood θ = m.const * ∑ k ∈ m.splits, m.coeff k
      * ∏ j, θ j ^ (m.order j + power k j) * exp (-m.rate j * θ j) := by
  have hexp : ∏ i, exp (-m.b i * m.param i θ)
      = (∏ i, exp (-m.b i * m.d i)) * ∏ j, exp (-m.rate j * θ j) := by
    simp only [← exp_sum, ← exp_add, param, rate, mul_add, sum_add_distrib, mul_sum,
      ← sum_neg_distrib, sum_mul, neg_mul]
    rw [sum_comm (s := univ (α := G))]
    simp only [mul_assoc]
  have hpow : ∏ i, m.param i θ ^ m.a i
      = (∏ i with i ∉ m.expanded, m.slope i (m.term i) ^ m.a i) * (∏ j, θ j ^ m.order j)
        * ∑ k ∈ m.splits, m.coeff k * ∏ j, θ j ^ power k j := by
    simp only [param_rpow hm hθ, prod_mul_distrib, prod_univ_sum, ← prod_term_rpow hθ]
    congr 1
    · rw [← prod_mul_distrib, prod_filter]
      exact prod_congr rfl fun i _ => by split_ifs <;> simp_all
    · refine sum_congr rfl fun k _ => ?_
      simp only [coeff, prod_mul_distrib, power, ← prod_pow_eq_pow_sum]
      rw [prod_comm (t := univ (α := G))]
  simp only [likelihood, kernel, prod_mul_distrib, hexp, hpow, const, rpow_add (hθ _),
    rpow_natCast, mul_sum, sum_mul]
  exact sum_congr rfl fun k _ => by ring

omit [DecidableEq G] in
theorem prod_tilt (θ q r A B : G → ℝ) (n : G → ℕ) (hθ : ∀ j, 0 < θ j) :
    (∏ j, θ j ^ q j * exp (r j * θ j)) * ∏ j, θ j ^ (A j + n j) * exp (-B j * θ j)
      = ∏ j, θ j ^ (q j + A j + n j) * exp ((r j - B j) * θ j) := by
  rw [← prod_mul_distrib]
  refine prod_congr rfl fun j _ => ?_
  rw [mul_mul_mul_comm, ← rpow_add (hθ j), ← exp_add]
  ring_nf

theorem tilt_likelihood_eq (hm : m.Valid) (q r : G → ℝ) (hθ : ∀ j, 0 < θ j) :
    (∏ j, θ j ^ q j * exp (r j * θ j)) * m.likelihood θ = m.const * ∑ k ∈ m.splits, m.coeff k
      * ∏ j, θ j ^ (q j + m.order j + power k j) * exp ((r j - m.rate j) * θ j) := by
  simp only [likelihood_eq hm hθ, ← prod_tilt θ q r m.order m.rate _ hθ, mul_sum]
  exact sum_congr rfl fun k _ => by ring

omit [Fintype ι] [DecidableEq ι] [DecidableEq G] in
theorem ae_pos [∀ j, SigmaFinite (μ j)] (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x) :
    ∀ᵐ θ ∂Measure.pi μ, ∀ j, 0 < θ j :=
  ae_all_iff.2 fun j => (Measure.quasiMeasurePreserving_eval μ j).ae (hpos j)

omit [DecidableEq ι] [DecidableEq G] in
theorem coeff_nonneg (hm : m.Valid) (k : ι → Option G → ℕ) : 0 ≤ m.coeff k :=
  prod_nonneg fun i _ => mul_nonneg (Nat.cast_nonneg _)
    (prod_nonneg fun o _ => pow_nonneg (hm.slope_nonneg i o) _)

/-- The product of the likelihood with $\prod_j \theta_j^{q_j} e^{r_j \theta_j}$, integrated over
the independent priors, is
$C \sum_k w(k) \prod_j \int \theta^{q_j + A_j + |k|_j} e^{(r_j - B_j)\theta}\, \mu_j(d\theta)$. The
numbers $q_j$ and $r_j$ are any real numbers. Each prior is $\sigma$-finite and has only positive
values. The integral on the left is finite, and then so is each integral on the right whose
coefficient $w(k)$ is not 0. The moment-generating function of a prior can be infinite at
$r_j - B_j$. An example is the improper density $1/\theta$, for which the integral is finite at
positive powers of $\theta$. -/
theorem integral_tilt_eq_sum [∀ j, SigmaFinite (μ j)] (hm : m.Valid)
    (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x)
    (hint : Integrable (fun θ => (∏ j, θ j ^ q j * exp (r j * θ j)) * m.likelihood θ)
      (Measure.pi μ)) :
    ∫ θ, (∏ j, θ j ^ q j * exp (r j * θ j)) * m.likelihood θ ∂Measure.pi μ
      = m.const * ∑ k ∈ m.splits, m.coeff k
        * ∏ j, ∫ x, x ^ (q j + m.order j + power k j) * exp ((r j - m.rate j) * x) ∂μ j := by
  have hae := (ae_pos hpos).mono fun θ hθ => tilt_likelihood_eq hm q r hθ
  obtain hC | hC := eq_or_ne m.const 0
  · simp only [hC, zero_mul] at hae ⊢
    rw [integral_congr_ae hae, integral_zero]
  have hterm (k) (hk : k ∈ m.splits) : Integrable (fun θ : G → ℝ => m.coeff k
      * ∏ j, θ j ^ (q j + m.order j + power k j) * exp ((r j - m.rate j) * θ j))
      (Measure.pi μ) := by
    refine ((hint.congr hae).const_mul m.const⁻¹).mono' (by fun_prop) ?_
    filter_upwards [ae_pos hpos] with θ hθ
    have h0 (k) : 0 ≤ m.coeff k
        * ∏ j, θ j ^ (q j + m.order j + power k j) * exp ((r j - m.rate j) * θ j) :=
      mul_nonneg (coeff_nonneg hm k) (prod_nonneg fun j _ => by have := hθ j; positivity)
    rw [inv_mul_cancel_left₀ hC, norm_of_nonneg (h0 k)]
    exact single_le_sum (fun k _ => h0 k) hk
  rw [integral_congr_ae hae, integral_const_mul, integral_finsetSum _ hterm]
  congr 1
  refine sum_congr rfl fun k _ => ?_
  rw [integral_const_mul, integral_fintype_prod_eq_prod
    (fun j x => x ^ (q j + m.order j + power k j) * exp ((r j - m.rate j) * x))]

/-- The sum in `integral_tilt_eq_sum` in terms of derivatives. The integral of
$\prod_j \theta_j^{q_j} e^{r_j \theta_j}$ times the likelihood is
$C\, S(q + A, r - B) = C \sum_k w(k) \prod_j D^{q_j + A_j + |k|_j} M_j(r_j - B_j)$.
The numbers $q_j$ and $r_j$ are any real numbers. Each prior has only positive values and may be
improper, and its moment-generating function $M_j$ is finite at $r_j - B_j$. The integral on the
left is finite. This last condition is needed, because Lean gives the value 0 to an infinite
integral and to an infinite term of the sum, which would leave the other terms on the right. The
theorem `integrable_tilt_iff` gives it as a condition on each prior. -/
theorem integral_tilt (hm : m.Valid) (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x)
    (hM : ∀ j, Integrable (fun x => exp ((r j - m.rate j) * x)) (μ j))
    (hint : Integrable (fun θ => (∏ j, θ j ^ q j * exp (r j * θ j)) * m.likelihood θ)
      (Measure.pi μ)) :
    ∫ θ, (∏ j, θ j ^ q j * exp (r j * θ j)) * m.likelihood θ ∂Measure.pi μ
      = m.const * m.expansion μ (fun j => q j + m.order j) (fun j => r j - m.rate j) := by
  have := fun j => sigmaFinite_of_integrable_exp (hM j)
  simp only [integral_tilt_eq_sum hm hpos hint, expansion, caputoDeriv_priorMgf (hpos _) (hM _)]

/-- The evidence of a model with several latent parameters,
$\int \prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}\, \mu(d\theta)
= C \sum_k w(k) \prod_j D^{A_j + |k|_j} M_j(-B_j)$. Each prior has only positive values and may be
improper, and its moment-generating function $M_j$ is finite at $-B_j$, where
$B_j = \sum_i b_i R_{ij}$. The evidence is finite. The sum has no negative terms. An
observation with one term enters $A_j$ with its real order, and only the orders of the observations
in `expanded` have to be whole numbers. -/
theorem integral_likelihood (hm : m.Valid) (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x)
    (hM : ∀ j, Integrable (fun x => exp (-m.rate j * x)) (μ j))
    (hint : Integrable m.likelihood (Measure.pi μ)) :
    ∫ θ, m.likelihood θ ∂Measure.pi μ
      = m.const * m.expansion μ m.order (fun j => -m.rate j) := by
  have h := integral_tilt (q := 0) (r := 0) hm hpos (by simpa using hM)
    (by simpa using hint)
  simpa using h

end LinearModel

/-! ### When the integrals are finite -/

section

variable [Fintype G] [DecidableEq G] {μ : G → Measure ℝ}

theorem prod_funSplitAt_symm {M : Type*} [CommMonoid M] (j : G) (f : G → ℝ → M)
    (p : ℝ × ({l // l ≠ j} → ℝ)) :
    ∏ l, f l ((Equiv.funSplitAt j ℝ).symm p l) = f j p.1 * ∏ l : {l // l ≠ j}, f l (p.2 l) := by
  rw [Fintype.prod_eq_mul_prod_subtype_ne _ j]
  simp only [Equiv.funSplitAt_symm_apply, dite_true]
  congr 1
  exact Fintype.prod_congr _ _ fun l => by simp [l.property]

theorem measurePreserving_funSplitAt_symm [∀ j, SigmaFinite (μ j)] (j : G) :
    MeasurePreserving (Equiv.funSplitAt j ℝ).symm
      ((μ j).prod (Measure.pi fun l : {l // l ≠ j} => μ l))
      (Measure.pi μ) := by
  have hm : Measurable (Equiv.funSplitAt j ℝ).symm := measurable_pi_iff.2 fun l => by
    simp only [Equiv.funSplitAt_symm_apply]
    split_ifs <;> fun_prop
  refine ⟨hm, (Measure.pi_eq fun s hs => ?_).symm⟩
  have : (Equiv.funSplitAt j ℝ).symm ⁻¹' univ.pi s
      = s j ×ˢ univ.pi fun l : {l // l ≠ j} => s l := by
    ext p
    simp only [Set.mem_preimage, Set.mem_univ_pi, Set.mem_prod]
    refine ⟨fun h => ⟨by simpa [Equiv.funSplitAt_symm_apply] using h j, fun l => by
      simpa [Equiv.funSplitAt_symm_apply, l.property] using h l⟩, fun h l => ?_⟩
    by_cases hl : l = j
    · subst hl; simpa [Equiv.funSplitAt_symm_apply] using h.1
    · simpa [Equiv.funSplitAt_symm_apply, hl] using h.2 ⟨l, hl⟩
  rw [Measure.map_apply hm (.univ_pi hs), this, Measure.prod_prod, Measure.pi_pi,
    Fintype.prod_eq_mul_prod_subtype_ne _ j]

omit [DecidableEq G] in
theorem integrable_of_integrable_prod [∀ j, SigmaFinite (μ j)] {f : G → ℝ → ℝ}
    (hμ : ∀ j, μ j ≠ 0) (hf : ∀ j, ∀ᵐ x ∂μ j, f j x ≠ 0)
    (hint : Integrable (fun θ => ∏ j, f j (θ j)) (Measure.pi μ)) (j : G) :
    Integrable (f j) (μ j) := by
  classical
  have h := ((measurePreserving_funSplitAt_symm j).integrable_comp hint.1).2 hint
  simp only [Function.comp_def, prod_funSplitAt_symm] at h
  have hne : ∀ᵐ y ∂Measure.pi fun l : {l // l ≠ j} => μ l,
      ∏ l : {l // l ≠ j}, f l (y l) ≠ 0 := by
    have : ∀ᵐ y ∂Measure.pi fun l : {l // l ≠ j} => μ l,
        ∀ l : {l // l ≠ j}, f l (y l) ≠ 0 :=
      ae_all_iff.2 fun l => (Measure.quasiMeasurePreserving_eval
        (fun l : {l // l ≠ j} => μ l) l).ae (hf l)
    exact this.mono fun y hy => prod_ne_zero_iff.2 fun l _ => hy l
  have : NeZero (Measure.pi fun l : {l // l ≠ j} => μ l) := ⟨fun h0 => by
    have h1 := Measure.pi_univ fun l : {l // l ≠ j} => μ l
    rw [h0, FunLike.coe_zero, Pi.zero_apply, eq_comm, prod_eq_zero_iff] at h1
    obtain ⟨l, -, hl⟩ := h1
    exact hμ l (Measure.measure_univ_eq_zero.1 hl)⟩
  obtain ⟨y, hy, hy'⟩ := (h.prod_left_ae.and hne).exists
  exact (integrable_mul_const_iff (isUnit_iff_ne_zero.2 hy') _).1 hy

end

namespace LinearModel

variable [Fintype ι] [DecidableEq ι] [Fintype G] [DecidableEq G] {m : LinearModel ι G}
  {μ : G → Measure ℝ} {k : ι → Option G → ℕ} {q r : G → ℝ}

theorem mem_splits : k ∈ m.splits ↔
    ∀ i, ∑ o, k i o = if i ∈ m.expanded then ⌊m.a i⌋₊ else 0 := by
  simp [splits]

omit [Fintype ι] [DecidableEq ι] [Fintype G] [DecidableEq G] in
theorem natCast_floor (hm : m.Valid) {i : ι} (hi : i ∈ m.expanded) : (⌊m.a i⌋₊ : ℝ) = m.a i := by
  obtain ⟨n, hn⟩ := hm.whole i hi
  simp [hn]

theorem power_le_reach (hm : m.Valid) (hk : k ∈ m.splits) (hk0 : m.coeff k ≠ 0) (j : G) :
    (power k j : ℝ) ≤ m.reach j := by
  have h0 (i : ι) (hi : k i (some j) ≠ 0) : m.R i j ≠ 0 := fun hR =>
    hk0 (prod_eq_zero (Finset.mem_univ i) (mul_eq_zero_of_right _
      (prod_eq_zero (Finset.mem_univ (some j)) (by simp [slope, hR, hi]))))
  have h1 (i : ι) := (single_le_sum (f := k i) (fun _ _ => Nat.zero_le _)
    (Finset.mem_univ (some j))).trans_eq (mem_splits.1 hk i)
  rw [power, reach, Nat.cast_sum, sum_filter,
    ← sum_subset (subset_univ m.expanded) fun i _ hi => by simpa [hi] using h1 i]
  refine sum_le_sum fun i hi => ?_
  by_cases hR : m.R i j = 0
  · simpa [hR] using fun h => h0 i h hR
  · rw [ite_eq_left hR, ← natCast_floor hm hi]
    exact_mod_cast (h1 i).trans_eq (ite_eq_left hi)

theorem integrable_tilt (hm : m.Valid) (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x)
    (hM : ∀ j, Integrable (fun x => exp ((r j - m.rate j) * x)) (μ j))
    (hq : ∀ j, 0 ≤ q j + m.order j)
    (hmom : ∀ j, Integrable
      (fun x => x ^ (q j + m.order j + m.reach j) * exp ((r j - m.rate j) * x)) (μ j)) :
    Integrable (fun θ => (∏ j, θ j ^ q j * exp (r j * θ j)) * m.likelihood θ)
      (Measure.pi μ) := by
  have := fun j => sigmaFinite_of_integrable_exp (hM j)
  have hterm (k) (hk : k ∈ m.splits) : Integrable (fun θ : G → ℝ => m.coeff k
      * ∏ j, θ j ^ (q j + m.order j + power k j) * exp ((r j - m.rate j) * θ j))
      (Measure.pi μ) := by
    obtain h0 | h0 := eq_or_ne (m.coeff k) 0
    · simp only [h0, zero_mul]
      exact integrable_zero _ _ _
    refine (Integrable.fintype_prod (f := fun j x => x ^ (q j + m.order j + power k j)
      * exp ((r j - m.rate j) * x)) fun j => ?_).const_mul _
    exact integrable_rpow_of_le (hpos j) (hM j) (hmom j) (add_nonneg (hq j) (Nat.cast_nonneg _))
      (by gcongr; exact power_le_reach hm hk h0 j)
  have hsum := (integrable_finsetSum _ hterm).const_mul m.const
  exact hsum.congr ((ae_pos hpos).mono fun θ hθ => (tilt_likelihood_eq hm q r hθ).symm)

omit [Fintype G] [DecidableEq G] in
theorem const_pos (hm : m.Valid) (hc : ∀ i, 0 < m.c i) : 0 < m.const :=
  mul_pos (prod_pos fun i _ => mul_pos (hc i) (exp_pos _)) (prod_pos fun i hi =>
    rpow_pos_of_pos ((hm.slope_nonneg _ _).lt_of_ne' (hm.term_ne_zero i (mem_filter.1 hi).2)) _)

theorem exists_split (hm : m.Valid) (hterm : ∀ i ∈ m.expanded, ∃ o, m.slope i o ≠ 0) (j : G) :
    ∃ k ∈ m.splits, 0 < m.coeff k ∧ (power k j : ℝ) = m.reach j := by
  have h (i) : ∃ o, (i ∈ m.expanded → m.slope i o ≠ 0) ∧
      (i ∈ m.expanded → (o = some j ↔ m.R i j ≠ 0)) := by
    by_cases hi : i ∈ m.expanded
    · by_cases hR : m.R i j = 0
      · obtain ⟨o, ho⟩ := hterm i hi
        exact ⟨o, fun _ => ho, fun _ => by simpa [hR] using fun h => ho (by simp [h, slope, hR])⟩
      · exact ⟨some j, fun _ => hR, fun _ => by simp [hR]⟩
    · exact ⟨none, by simp [hi], by simp [hi]⟩
  choose o ho ho' using h
  refine ⟨fun i => Pi.single (o i) (if i ∈ m.expanded then ⌊m.a i⌋₊ else 0),
    mem_splits.2 fun i => by simp, prod_pos fun i _ => mul_pos ?_ (prod_pos fun l _ => ?_), ?_⟩
  · exact_mod_cast Nat.multinomial_pos _ _
  · by_cases hl : l = o i
    · subst hl
      by_cases hi : i ∈ m.expanded
      · exact pow_pos ((hm.slope_nonneg _ _).lt_of_ne' (ho i hi)) _
      · simp [hi]
    · simp [Pi.single_eq_of_ne hl]
  · simp only [power, reach, Nat.cast_sum, sum_filter]
    rw [← sum_subset (subset_univ m.expanded) fun i _ hi => by simp [hi]]
    refine sum_congr rfl fun i hi => ?_
    simp only [Pi.single_apply, hi, ite_true]
    split_ifs with h1 h2 h2
    · exact natCast_floor hm hi
    · exact absurd ((ho' i hi).1 h1.symm) h2
    · exact absurd ((ho' i hi).2 h2).symm h1
    · simp

/-- When the integral in `integral_tilt` is finite. Let $E_j$ be the sum of the orders $a_i$ of the
observations in `expanded` with $R_{ij} \ne 0$. Then
$\int \prod_j \theta_j^{q_j} e^{r_j \theta_j} \prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}\,
\mu(d\theta)$ is finite exactly when
$\int \theta^{q_j + A_j + E_j} e^{(r_j - B_j)\theta}\, \mu_j(d\theta)$ is finite for every $j$.
The evidence is the case $q = r = 0$. Each $c_i$ is positive, no $\beta_i$ is identically 0, and no
prior is the zero measure. Each prior has only positive values, its moment-generating function is
finite at $r_j - B_j$, and $q_j + A_j \ge 0$. The condition on a prior always holds if its
moment-generating function is finite at some point above $r_j - B_j$. -/
theorem integrable_tilt_iff (hm : m.Valid) (hc : ∀ i, 0 < m.c i)
    (hterm : ∀ i ∈ m.expanded, ∃ o, m.slope i o ≠ 0) (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x)
    (hμ : ∀ j, μ j ≠ 0) (hM : ∀ j, Integrable (fun x => exp ((r j - m.rate j) * x)) (μ j))
    (hq : ∀ j, 0 ≤ q j + m.order j) :
    Integrable (fun θ => (∏ j, θ j ^ q j * exp (r j * θ j)) * m.likelihood θ) (Measure.pi μ)
      ↔ ∀ j, Integrable
        (fun x => x ^ (q j + m.order j + m.reach j) * exp ((r j - m.rate j) * x)) (μ j) := by
  refine ⟨fun hint j => ?_, integrable_tilt hm hpos hM hq⟩
  have := fun j => sigmaFinite_of_integrable_exp (hM j)
  obtain ⟨k, hk, hk0, hkj⟩ := exists_split hm hterm j
  rw [← hkj]
  refine integrable_of_integrable_prod (f := fun j x => x ^ (q j + m.order j + power k j)
    * exp ((r j - m.rate j) * x)) hμ (fun l => (hpos l).mono fun x hx => by positivity) ?_ j
  have hC := const_pos hm hc
  refine (hint.const_mul (m.const * m.coeff k)⁻¹).mono' (by fun_prop) ?_
  filter_upwards [ae_pos hpos] with θ hθ
  have h0 (k : ι → Option G → ℕ) :
      0 ≤ ∏ j, θ j ^ (q j + m.order j + power k j) * exp ((r j - m.rate j) * θ j) :=
    prod_nonneg fun j _ => by have := hθ j; positivity
  rw [norm_of_nonneg (h0 k), le_inv_mul_iff₀ (by positivity), tilt_likelihood_eq hm q r hθ,
    mul_assoc]
  gcongr
  exact single_le_sum (f := fun k => m.coeff k
    * ∏ j, θ j ^ (q j + m.order j + power k j) * exp ((r j - m.rate j) * θ j))
    (fun k _ => mul_nonneg (coeff_nonneg hm k) (h0 k)) hk

/-! ### Equal powers collected -/

/-- The product $\prod_i \big(d_i + \sum_j R_{ij}\, X_j\big)^{a_i}$ over the observations in
`expanded`, as a polynomial in one variable $X_j$ for each latent parameter. -/
noncomputable def poly (m : LinearModel ι G) : MvPolynomial G ℝ :=
  ∏ i ∈ m.expanded, (.C (m.d i) + ∑ j, .C (m.R i j) * .X j) ^ ⌊m.a i⌋₊

theorem poly_eq : m.poly = ∑ k ∈ m.splits,
    .monomial (Finsupp.equivFunOnFinite.symm (power k)) (m.coeff k) := by
  refine MvPolynomial.funext fun θ => ?_
  have h : MvPolynomial.eval θ m.poly
      = ∏ i, m.param i θ ^ (if i ∈ m.expanded then ⌊m.a i⌋₊ else 0) := by
    rw [← prod_subset (subset_univ m.expanded) fun i _ hi => by simp [hi], poly, map_prod]
    exact prod_congr rfl fun i hi => by simp [hi, param]
  rw [h, map_sum]
  simp only [param_pow, prod_univ_sum, MvPolynomial.eval_monomial]
  refine sum_congr rfl fun k _ => ?_
  simp only [coeff, prod_mul_distrib, Finsupp.prod_fintype _ _ fun _ => pow_zero _,
    Finsupp.equivFunOnFinite_symm_apply_apply, power, ← prod_pow_eq_pow_sum]
  rw [prod_comm (t := univ (α := G))]

/-- The coefficient of $\prod_j X_j^{p_j}$ in the product
$\prod_i \big(d_i + \sum_j R_{ij}\, X_j\big)^{a_i}$ over the observations in `expanded`. It is the
sum of the $w(k)$ over the ways $k$ to multiply out the powers with $|k| = p$. -/
theorem coeff_poly (p : G →₀ ℕ) :
    m.poly.coeff p = ∑ k ∈ m.splits with power k = p, m.coeff k := by
  have h (k : ι → Option G → ℕ) :
      p = Finsupp.equivFunOnFinite.symm (power k) ↔ power k = p :=
    (Equiv.eq_symm_apply _).trans eq_comm
  simp only [poly_eq, MvPolynomial.coeff_sum, MvPolynomial.coeff_monomial, sum_filter, h]

/-- The sum $S(q, t)$ with equal powers collected. It is
$\sum_p w_p \prod_j D^{q_j + p_j} M_j(t_j)$, where $w_p$ is the coefficient of $\prod_j X_j^{p_j}$
in the product $\prod_i \big(d_i + \sum_j R_{ij}\, X_j\big)^{a_i}$ over the observations in
`expanded`. The coefficients that are 0 are left out. -/
theorem expansion_eq_sum_coeff (hm : m.Valid) (μ : G → Measure ℝ) (q t : G → ℝ) :
    m.expansion μ q t = ∑ p ∈ m.poly.support,
      m.poly.coeff p * ∏ j, caputoDeriv (q j + p j) (priorMgf (μ j)) (t j) := by
  simp only [coeff_poly, sum_filter, sum_mul, ite_mul, zero_mul]
  rw [sum_comm, expansion]
  refine sum_congr rfl fun k hk => ?_
  rw [sum_eq_single (Finsupp.equivFunOnFinite.symm (power k))]
  · simp
  · exact fun p _ hp => ite_eq_right fun h => hp (by ext j; simp [h])
  · intro h
    rw [MvPolynomial.notMem_support_iff, coeff_poly,
      sum_eq_zero_iff_of_nonneg fun k _ => coeff_nonneg hm k] at h
    simp [h k (mem_filter.2 ⟨hk, by simp⟩)]

set_option linter.unusedFintypeInType false in
set_option linter.unusedDecidableInType false in
/-- No power of $\theta_j$ in the collected sum is above the sum of the orders $a_i$ of the
observations in `expanded` with $R_{ij} \ne 0$. All coefficients fit in an array whose length along
each latent parameter is one plus this number. -/
theorem le_reach_of_mem_support (hm : m.Valid) {p : G →₀ ℕ} (hp : p ∈ m.poly.support) (j : G) :
    (p j : ℝ) ≤ m.reach j := by
  rw [MvPolynomial.mem_support_iff, coeff_poly] at hp
  obtain ⟨k, hk, hk0⟩ := exists_ne_zero_of_sum_ne_zero hp
  rw [mem_filter] at hk
  exact hk.2 ▸ power_le_reach hm hk.1 hk0 j

omit [Fintype ι] [DecidableEq ι] [DecidableEq G] in
/-- One step of the computation of the coefficients. The coefficient of $\prod_j X_j^{p_j}$ in
$\big(d + \sum_j r_j X_j\big)\, Q$ is $d\, Q_p + \sum_{j:\, p_j > 0} r_j\, Q_{p - e_j}$, where
$Q_p$ is the coefficient in $Q$ and $p - e_j$ has the power of $X_j$ lowered by 1. -/
theorem coeff_linear_mul (d : ℝ) (r : G → ℝ) (Q : MvPolynomial G ℝ) (p : G →₀ ℕ) :
    ((.C d + ∑ j, .C (r j) * .X j) * Q).coeff p
      = d * Q.coeff p + ∑ j, if p j = 0 then 0 else r j * Q.coeff (p - Finsupp.single j 1) := by
  classical
  simp only [add_mul, sum_mul, mul_assoc, AddMonoidAlgebra.coeff_add, add_apply,
    MvPolynomial.coeff_sum, MvPolynomial.coeff_C_mul, MvPolynomial.coeff_X_mul',
    Finsupp.mem_support_iff, mul_ite, mul_zero, ite_not]

/-! ### Poisson counts -/

/-- The model of independent Poisson counts $y_i$ with means $E_i \beta_i$, where $E_i$ is an
exposure and $\beta_i = d_i + \sum_j R_{ij}\, \theta_j$. It has $c_i = E_i^{y_i} / y_i!$,
$a_i = y_i$ and $b_i = E_i$, and the power of every observation is multiplied out. -/
noncomputable def poisson (E d : ι → ℝ≥0) (R : ι → G → ℝ≥0) (y : ι → ℕ) : LinearModel ι G where
  c i := E i ^ y i / ((y i) ! : ℝ)
  a i := y i
  b i := E i
  d i := d i
  R i j := R i j
  expanded := univ
  term _ := none

omit [DecidableEq ι] [Fintype G] [DecidableEq G] in
theorem valid_poisson (E d : ι → ℝ≥0) (R : ι → G → ℝ≥0) (y : ι → ℕ) :
    (poisson E d R y).Valid where
  slope_nonneg i o := by cases o <;> simp [slope, poisson]
  whole i _ := ⟨y i, rfl⟩
  term_ne_zero i hi := absurd (Finset.mem_univ i) hi
  eq_term i hi := absurd (Finset.mem_univ i) hi

omit [DecidableEq ι] [DecidableEq G] in
theorem likelihood_poisson (E d : ι → ℝ≥0) (R : ι → G → ℝ≥0) (y : ι → ℕ) {θ : G → ℝ}
    (hθ : ∀ j, 0 < θ j) : (poisson E d R y).likelihood θ
      = ∏ i, (poissonMeasure (E i * (d i + ∑ j, R i j * (θ j).toNNReal))).real {y i} := by
  refine prod_congr rfl fun i _ => ?_
  rw [poisson_eq_kernel]
  simp [poisson, param, coe_toNNReal _ (hθ _).le]

/-- The evidence of independent Poisson counts $y_i$ with means
$E_i \big(d_i + \sum_j R_{ij}\, \theta_j\big)$. It is
$\prod_i \frac{E_i^{y_i}}{y_i!} e^{-E_i d_i} \sum_k w(k) \prod_j M_j^{(|k|_j)}(-B_j)$ with
$B_j = \sum_i E_i R_{ij}$. For count $i$, $k_i$ says how many of its $y_i$ events come from the
offset and from each latent parameter, and the sum is over all ways to divide the events. The
exposures, the offsets and the entries of the design matrix are not negative. Each prior has only
positive values and may be improper, its moment-generating function $M_j$ is finite at $-B_j$, and
the evidence is finite. -/
theorem integral_poisson (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x) (E d : ι → ℝ≥0) (R : ι → G → ℝ≥0)
    (y : ι → ℕ) (hM : ∀ j, Integrable (fun x => exp (-(∑ i, (E i * R i j : ℝ)) * x)) (μ j))
    (hint : Integrable (fun θ : G → ℝ => ∏ i,
      (poissonMeasure (E i * (d i + ∑ j, R i j * (θ j).toNNReal))).real {y i}) (Measure.pi μ)) :
    ∫ θ, ∏ i, (poissonMeasure (E i * (d i + ∑ j, R i j * (θ j).toNNReal))).real {y i}
        ∂Measure.pi μ
      = (∏ i, (E i : ℝ) ^ y i / (y i) ! * exp (-E i * d i))
        * (poisson E d R y).expansion μ 0 (fun j => -∑ i, (E i * R i j : ℝ)) := by
  have := fun j => sigmaFinite_of_integrable_exp (hM j)
  have hae := (ae_pos hpos).mono fun θ hθ => likelihood_poisson E d R y hθ
  rw [← integral_congr_ae hae, integral_likelihood (valid_poisson E d R y) hpos hM
    ((integrable_congr hae).2 hint)]
  congr 1
  · simp [const, poisson]
  · congr 1
    ext j
    simp [order, poisson]

/-- The same formula for priors of finite mass on positive values, such as probability
distributions. No other condition is needed, since $-B_j \le 0$ and every probability is at
most 1. -/
theorem integral_poisson_of_isFiniteMeasure [∀ j, IsFiniteMeasure (μ j)]
    (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x) (E d : ι → ℝ≥0) (R : ι → G → ℝ≥0) (y : ι → ℕ) :
    ∫ θ, ∏ i, (poissonMeasure (E i * (d i + ∑ j, R i j * (θ j).toNNReal))).real {y i}
        ∂Measure.pi μ
      = (∏ i, (E i : ℝ) ^ y i / (y i) ! * exp (-E i * d i))
        * (poisson E d R y).expansion μ 0 (fun j => -∑ i, (E i * R i j : ℝ)) := by
  refine integral_poisson hpos E d R y (fun j => integrable_exp_of_nonpos (hpos j)
    (neg_nonpos.2 (sum_nonneg fun i _ => by positivity)))
    ((integrable_const (1 : ℝ)).mono' ?_ (.of_forall fun θ => ?_))
  · have h : Measurable (poisson E d R y).likelihood := by
      unfold likelihood kernel param
      fun_prop
    exact h.aestronglyMeasurable.congr
      ((ae_pos hpos).mono fun θ hθ => likelihood_poisson E d R y hθ)
  · rw [norm_of_nonneg (prod_nonneg fun i _ => measureReal_nonneg)]
    exact prod_le_one₀ (fun i _ => measureReal_nonneg) fun i _ => measureReal_le_one

end LinearModel

end Jumufraktiv
