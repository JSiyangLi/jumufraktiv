import Jumufraktiv.Linear

/-!
# Clusters and the joint posterior

The evidence of a model with several latent parameters is a product over clusters of parameters that
no observation connects. The moments and the moment-generating function of the joint posterior are
ratios of two sums of the kind in `LinearModel.expansion`. The posterior of one parameter is a
posterior with one parameter when no power couples it to an offset or to another parameter.
-/

namespace Jumufraktiv

open MeasureTheory ProbabilityTheory Set Real Finset
open scoped NNReal ENNReal Nat

variable {ι G K Ω : Type*}

/-! ### Clusters -/

section Clusters

variable [Fintype ι] [Fintype G] [Fintype K] [DecidableEq K] {μ : G → Measure ℝ}

omit [Fintype ι] in
theorem measurePreserving_blocks [∀ j, SigmaFinite (μ j)] (p : G → K) :
    MeasurePreserving (fun (x : ∀ κ, {j // p j = κ} → ℝ) j => x (p j) ⟨j, rfl⟩)
      (Measure.pi fun κ => Measure.pi fun j : {j // p j = κ} => μ j) (Measure.pi μ) := by
  have hm : Measurable fun (x : ∀ κ, {j // p j = κ} → ℝ) j => x (p j) ⟨j, rfl⟩ := by fun_prop
  refine ⟨hm, (Measure.pi_eq fun s hs => ?_).symm⟩
  have : (fun (x : ∀ κ, {j // p j = κ} → ℝ) j => x (p j) ⟨j, rfl⟩) ⁻¹' univ.pi s
      = univ.pi fun κ => univ.pi fun j : {j // p j = κ} => s j := by
    ext x
    simp only [Set.mem_preimage, Set.mem_univ_pi]
    exact ⟨fun h κ ⟨j, hj⟩ => by subst hj; exact h j, fun h j => h (p j) ⟨j, rfl⟩⟩
  rw [Measure.map_apply hm (.univ_pi hs), this, Measure.pi_pi]
  simp only [Measure.pi_pi]
  exact Fintype.prod_fiberwise p fun j => μ j (s j)

/-- The evidence is a product over clusters, for any likelihood functions. The latent parameters are
divided into clusters, where $p(j)$ is the cluster of $\theta_j$. The likelihood of observation $i$
is a constant $C_i$ times one factor $f_{i\kappa}$ for each cluster $\kappa$, which depends on the
parameters of this cluster. An observation that involves one cluster has the factor 1 for each
other cluster, and an observation without a latent parameter is a constant. Then
$\int \prod_i C_i \prod_\kappa f_{i\kappa}(\theta_\kappa)\, \mu(d\theta)
= \prod_i C_i \prod_\kappa \int \prod_i f_{i\kappa}(\theta_\kappa)\, \mu_\kappa(d\theta_\kappa)$.
The priors of the latent parameters are independent and $\sigma$-finite, and may be improper. Lean
gives an integral that is not finite the value 0. -/
theorem integral_clusters [∀ j, SigmaFinite (μ j)] (p : G → K) (C : ι → ℝ)
    (f : ι → (κ : K) → ({j // p j = κ} → ℝ) → ℝ) :
    ∫ θ, ∏ i, (C i * ∏ κ, f i κ fun j => θ j) ∂Measure.pi μ
      = (∏ i, C i) * ∏ κ, ∫ x, ∏ i, f i κ x ∂Measure.pi fun j : {j // p j = κ} => μ j := by
  let e : (∀ κ, {j // p j = κ} → ℝ) ≃ᵐ (G → ℝ) :=
    { toFun := fun x j => x (p j) ⟨j, rfl⟩
      invFun := fun θ κ j => θ j
      left_inv := fun x => by ext κ ⟨j, rfl⟩; rfl
      right_inv := fun θ => rfl
      measurable_toFun := (measurePreserving_blocks (μ := μ) p).measurable
      measurable_invFun := by
        change Measurable fun (θ : G → ℝ) κ (j : {j // p j = κ}) => θ j
        fun_prop }
  have he : MeasurePreserving e _ _ := measurePreserving_blocks (μ := μ) p
  have hx (x : ∀ κ, {j // p j = κ} → ℝ) (κ : K) : (fun j : {j // p j = κ} => e x j) = x κ := by
    ext ⟨j, rfl⟩; rfl
  rw [← he.integral_comp']
  simp only [hx, prod_mul_distrib, integral_const_mul]
  congr 1
  rw [← integral_fintype_prod_eq_prod fun κ (x : {j // p j = κ} → ℝ) => ∏ i, f i κ x]
  exact integral_congr_ae (.of_forall fun x => prod_comm)

/-- The clusters of a model with the parameters $\beta_i = d_i + \sum_j R_{ij}\, \theta_j$ and the
likelihoods $c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$ of any real orders. The label $q(i) = \kappa$
says that every latent parameter with $R_{ij} \ne 0$ is in the cluster $\kappa$. An observation
without a label has the order 0 or no latent parameter. The evidence is then a product with the
factor $c_i\, d_i^{a_i} e^{-b_i d_i}$ for each observation without a label and one factor for each
cluster. The factor of a cluster is the evidence of the observations with its label. It also holds
$e^{-b_i \sum_j R_{ij} \theta_j}$, with the sum over the cluster, for each observation $i$ without a
label. Such an observation can involve several clusters, since its power $\beta_i^0$ is 1. -/
theorem integral_linear_clusters [∀ j, SigmaFinite (μ j)] (c a b d : ι → ℝ) (R : ι → G → ℝ)
    (p : G → K) (q : ι → Option K) (hq : ∀ i κ, q i = some κ → ∀ j, R i j ≠ 0 → p j = κ)
    (hq0 : ∀ i, q i = none → a i = 0 ∨ ∀ j, R i j = 0) :
    ∫ θ, ∏ i, kernel (c i) (a i) (b i) (d i + ∑ j, R i j * θ j) ∂Measure.pi μ
      = (∏ i with q i = none, kernel (c i) (a i) (b i) (d i))
        * ∏ κ, ∫ x, (∏ i with q i = some κ,
              kernel (c i) (a i) (b i) (d i + ∑ j : {j // p j = κ}, R i j * x j))
            * ∏ i with q i = none, exp (-b i * ∑ j : {j // p j = κ}, R i j * x j)
          ∂Measure.pi fun j : {j // p j = κ} => μ j := by
  have h := integral_clusters (μ := μ) p
    (fun i => if q i = none then kernel (c i) (a i) (b i) (d i) else 1)
    (fun i κ x => if q i = none then exp (-b i * ∑ j : {j // p j = κ}, R i j * x j)
      else if q i = some κ then
        kernel (c i) (a i) (b i) (d i + ∑ j : {j // p j = κ}, R i j * x j) else 1)
  rw [← prod_filter] at h
  have hsum (i : ι) (θ : G → ℝ) :
      ∑ j, R i j * θ j = ∑ κ, ∑ j : {j // p j = κ}, R i j * θ j :=
    (Fintype.sum_fiberwise p fun j => R i j * θ j).symm
  convert h using 1
  · refine integral_congr_ae (.of_forall fun θ => prod_congr rfl fun i _ => ?_)
    obtain hi | ⟨κ, hi⟩ := Option.eq_none_or_eq_some (q i)
    · simp only [hi, ite_true, ← exp_sum, ← mul_sum, ← hsum]
      obtain h0 | h0 := hq0 i hi
      · simp [kernel, h0, mul_add, exp_add, mul_assoc]
      · simp [h0]
    · simp only [hi, reduceCtorEq, ite_false, one_mul, Option.some_inj]
      rw [Fintype.prod_ite_eq, hsum, Fintype.sum_eq_single κ]
      refine fun κ' hκ => sum_eq_zero fun j _ => ?_
      by_contra hj
      exact hκ (j.property.symm.trans (hq i κ hi j (left_ne_zero_of_mul hj)))
  · congr 1
    refine prod_congr rfl fun κ _ => integral_congr_ae (.of_forall fun x => ?_)
    simp only [prod_filter, ← prod_mul_distrib]
    refine prod_congr rfl fun i _ => ?_
    cases hi : q i <;> simp

end Clusters

/-! ### The joint posterior -/

section Posterior

variable [MeasurableSpace Ω] {ν : Measure Ω} {L : Ω → ℝ}

-- TEMP from Posterior: `posterior` with any measurable space in place of the real line.
/-- The posterior of one or several parameters under the prior $\nu$ and the likelihood $L$. It is
the measure with the density $L(\theta) / \int L\, d\nu$ with respect to the prior. Lean divides by
0 with the result 0, so it is the zero measure when the evidence is 0 or infinite. -/
noncomputable def jointPosterior (ν : Measure Ω) (L : Ω → ℝ) : Measure Ω :=
  ν.withDensity fun θ => ENNReal.ofReal (L θ / ∫ x, L x ∂ν)

-- TEMP from Posterior
theorem jointPosterior_congr_ae {L' : Ω → ℝ} (h : L =ᵐ[ν] L') :
    jointPosterior ν L = jointPosterior ν L' := by
  rw [jointPosterior, integral_congr_ae h]
  exact withDensity_congr_ae (h.mono fun θ hθ => by simp only [hθ])

-- TEMP from Posterior
theorem isProbabilityMeasure_jointPosterior (hL : 0 ≤ᵐ[ν] L) (hne : ∫ θ, L θ ∂ν ≠ 0) :
    IsProbabilityMeasure (jointPosterior ν L) := by
  refine ⟨?_⟩
  rw [jointPosterior, withDensity_apply _ .univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal ((Integrable.of_integral_ne_zero hne).div_const _)
      (hL.mono fun θ hθ => div_nonneg hθ (integral_nonneg_of_ae hL)),
    integral_div, div_self hne, ENNReal.ofReal_one]

-- TEMP from Posterior
theorem integral_jointPosterior (hL : 0 ≤ᵐ[ν] L) (hm : AEMeasurable L ν) (f : Ω → ℝ) :
    ∫ θ, f θ ∂jointPosterior ν L = (∫ θ, f θ * L θ ∂ν) / ∫ θ, L θ ∂ν := by
  rw [jointPosterior, integral_withDensity_eq_integral_toReal_smul₀ (by fun_prop) (by simp),
    ← integral_div]
  refine integral_congr_ae (hL.mono fun θ hθ => ?_)
  simp only [ENNReal.toReal_ofReal (div_nonneg hθ (integral_nonneg_of_ae hL)), smul_eq_mul]
  ring

end Posterior

namespace LinearModel

variable [Fintype ι] [DecidableEq ι] [Fintype G] [DecidableEq G] {m : LinearModel ι G}
  {μ : G → Measure ℝ} {q r : G → ℝ} {θ : G → ℝ}

omit [DecidableEq ι] [DecidableEq G] in
theorem measurable_likelihood : Measurable m.likelihood := by
  unfold likelihood kernel param
  fun_prop

omit [DecidableEq ι] [DecidableEq G] in
theorem likelihood_pos (hm : m.Valid) (hc : ∀ i, 0 < m.c i)
    (hterm : ∀ i ∈ m.expanded, ∃ o, m.slope i o ≠ 0) (hθ : ∀ j, 0 < θ j) :
    0 < m.likelihood θ := by
  refine prod_pos fun i _ => mul_pos (mul_pos (hc i) (rpow_pos_of_pos ?_ _)) (exp_pos _)
  have h (o : Option G) : 0 < o.elim 1 θ := by cases o <;> simp [hθ]
  obtain ⟨o, ho⟩ : ∃ o, m.slope i o ≠ 0 := by
    classical
    by_cases hi : i ∈ m.expanded
    exacts [hterm i hi, ⟨_, hm.term_ne_zero i hi⟩]
  rw [param_eq]
  exact sum_pos' (fun o _ => mul_nonneg (hm.slope_nonneg i o) (h o).le)
    ⟨o, Finset.mem_univ o, mul_pos ((hm.slope_nonneg i o).lt_of_ne' ho) (h o)⟩

/-- A posterior expectation as a ratio of two sums,
$\mathbb{E}\big[\prod_j \theta_j^{q_j} e^{r_j \theta_j} \mid y\big]
= \frac{S(q + A, r - B)}{S(A, -B)}$ with
$S(q, t) = \sum_k w(k) \prod_j D^{q_j + |k|_j} M_j(t_j)$. The case $r = 0$ gives the joint moments
of any real orders $q_j \ge -A_j$, and $q = 0$ gives the joint moment-generating function. Each
$c_i$ is positive. Each prior has only positive values and may be improper, and its
moment-generating function $M_j$ is finite at $-B_j$ and at $r_j - B_j$. The evidence is finite, and
so is the integral of $\prod_j \theta_j^{q_j} e^{r_j \theta_j}$ times the likelihood. The theorem
`integrable_tilt_iff` states these two conditions for each prior. -/
theorem integral_tilt_posterior (hm : m.Valid) (hc : ∀ i, 0 < m.c i)
    (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x) (hM : ∀ j, Integrable (fun x => exp (-m.rate j * x)) (μ j))
    (hMr : ∀ j, Integrable (fun x => exp ((r j - m.rate j) * x)) (μ j))
    (hq : ∀ j, 0 ≤ q j + m.order j) (hint : Integrable m.likelihood (Measure.pi μ))
    (hintq : Integrable (fun θ => (∏ j, θ j ^ q j * exp (r j * θ j)) * m.likelihood θ)
      (Measure.pi μ)) :
    ∫ θ, ∏ j, θ j ^ q j * exp (r j * θ j) ∂jointPosterior (Measure.pi μ) m.likelihood
      = m.expansion μ (fun j => q j + m.order j) (fun j => r j - m.rate j)
        / m.expansion μ m.order (fun j => -m.rate j) := by
  have := fun j => sigmaFinite_of_integrable_exp (hM j)
  have hL : 0 ≤ᵐ[Measure.pi μ] m.likelihood := (ae_pos hpos).mono fun θ hθ => by
    rw [Pi.zero_apply, likelihood_eq hm hθ]
    exact mul_nonneg (const_pos hm hc).le (sum_nonneg fun k _ => mul_nonneg (coeff_nonneg hm k)
      (prod_nonneg fun j _ => by have := hθ j; positivity))
  rw [integral_jointPosterior hL measurable_likelihood.aemeasurable,
    integral_tilt hm hpos hMr hq hintq, integral_likelihood hm hpos hM hint,
    mul_div_mul_left _ _ (const_pos hm hc).ne']

/-- The joint posterior moment of the real orders $q_j \ge -A_j$,
$\mathbb{E}\big[\prod_j \theta_j^{q_j} \mid y\big] = S(q + A, -B) / S(A, -B)$. The conditions are
those of `integral_tilt_posterior` with $r = 0$. Negative orders give ratios of latent
parameters. -/
theorem integral_rpow_posterior (hm : m.Valid) (hc : ∀ i, 0 < m.c i)
    (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x) (hM : ∀ j, Integrable (fun x => exp (-m.rate j * x)) (μ j))
    (hq : ∀ j, 0 ≤ q j + m.order j) (hint : Integrable m.likelihood (Measure.pi μ))
    (hintq : Integrable (fun θ => (∏ j, θ j ^ q j) * m.likelihood θ) (Measure.pi μ)) :
    ∫ θ, ∏ j, θ j ^ q j ∂jointPosterior (Measure.pi μ) m.likelihood
      = m.expansion μ (fun j => q j + m.order j) (fun j => -m.rate j)
        / m.expansion μ m.order (fun j => -m.rate j) := by
  simpa using integral_tilt_posterior (r := 0) hm hc hpos hM (by simpa using hM) hq hint
    (by simpa using hintq)

/-- The joint moment-generating function of the posterior,
$\mathbb{E}\big[e^{\sum_j r_j \theta_j} \mid y\big] = S(A, r - B) / S(A, -B)$. The conditions are
those of `integral_tilt_posterior` with $q = 0$. -/
theorem integral_exp_posterior (hm : m.Valid) (hc : ∀ i, 0 < m.c i)
    (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x) (hM : ∀ j, Integrable (fun x => exp (-m.rate j * x)) (μ j))
    (hMr : ∀ j, Integrable (fun x => exp ((r j - m.rate j) * x)) (μ j))
    (hint : Integrable m.likelihood (Measure.pi μ))
    (hintr : Integrable (fun θ => exp (∑ j, r j * θ j) * m.likelihood θ) (Measure.pi μ)) :
    ∫ θ, exp (∑ j, r j * θ j) ∂jointPosterior (Measure.pi μ) m.likelihood
      = m.expansion μ m.order (fun j => r j - m.rate j)
        / m.expansion μ m.order (fun j => -m.rate j) := by
  have h := integral_tilt_posterior (q := 0) (r := r) hm hc hpos hM hMr
    (by simpa using order_nonneg hm) hint (by simpa [exp_sum] using hintr)
  simpa [exp_sum] using h

omit [DecidableEq ι] [DecidableEq G] in
/-- The joint posterior is a probability distribution. Each $c_i$ is positive, no $\beta_i$ is
identically 0, and the evidence is finite. Each prior is $\sigma$-finite, has only positive values,
and is not the zero measure. It may be improper. -/
theorem isProbabilityMeasure_posterior [∀ j, SigmaFinite (μ j)] (hm : m.Valid)
    (hc : ∀ i, 0 < m.c i) (hterm : ∀ i ∈ m.expanded, ∃ o, m.slope i o ≠ 0)
    (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x) (hμ : ∀ j, μ j ≠ 0)
    (hint : Integrable m.likelihood (Measure.pi μ)) :
    IsProbabilityMeasure (jointPosterior (Measure.pi μ) m.likelihood) := by
  have h := (ae_pos hpos).mono fun θ hθ => likelihood_pos hm hc hterm hθ
  refine isProbabilityMeasure_jointPosterior (h.mono fun θ hθ => hθ.le) ?_
  rw [Ne, integral_eq_zero_iff_of_nonneg_ae (h.mono fun θ hθ => hθ.le) hint]
  intro h0
  have h1 : ∀ᵐ θ ∂Measure.pi μ, False := (h.and h0).mono fun θ hθ => hθ.1.ne' hθ.2
  rw [Filter.eventually_false_iff_eq_bot, ae_eq_bot] at h1
  have h2 := Measure.pi_univ μ
  rw [h1, FunLike.coe_zero, Pi.zero_apply, eq_comm, prod_eq_zero_iff] at h2
  obtain ⟨j, -, hj⟩ := h2
  exact hμ j (Measure.measure_univ_eq_zero.1 hj)

end LinearModel

/-! ### The posterior of one parameter -/

section Marginal

variable [Fintype G] [DecidableEq G] {μ : G → Measure ℝ}

theorem map_jointPosterior {Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {ν : Measure Ω}
    {ν' : Measure Ω'} {e : Ω → Ω'} {L : Ω' → ℝ} (he : MeasurePreserving e ν ν')
    (hL : Measurable L) : (jointPosterior ν (L ∘ e)).map e = jointPosterior ν' L := by
  ext s hs
  have h : ∫ x, L (e x) ∂ν = ∫ x, L x ∂ν' := by
    rw [← he.map_eq, integral_map he.aemeasurable hL.aestronglyMeasurable]
  rw [Measure.map_apply he.measurable hs, jointPosterior, jointPosterior,
    withDensity_apply _ (he.measurable hs), withDensity_apply _ hs,
    ← he.setLIntegral_comp_preimage hs (by fun_prop)]
  simp only [Function.comp_apply, h]

theorem jointPosterior_prod {Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω']
    {ν : Measure Ω} {ν' : Measure Ω'} [SFinite ν] [SFinite ν'] {F : Ω → ℝ} {H : Ω' → ℝ}
    (hF : Measurable F) (hH : Measurable H) (hF0 : 0 ≤ᵐ[ν] F) :
    jointPosterior (ν.prod ν') (fun p => F p.1 * H p.2)
      = (jointPosterior ν F).prod (jointPosterior ν' H) := by
  rw [jointPosterior, jointPosterior, jointPosterior, prod_withDensity (by fun_prop) (by fun_prop),
    integral_prod_mul]
  have h := (Measure.quasiMeasurePreserving_fst (μ := ν) (ν := ν')).ae hF0
  refine withDensity_congr_ae (h.mono fun p hp => ?_)
  simp only
  rw [← ENNReal.ofReal_mul (div_nonneg hp (integral_nonneg_of_ae hF0)), div_mul_div_comm]

/-- The posterior of one latent parameter when the likelihood splits. Let the likelihood be
$F(\theta_j)$ times a function $H$ of the other latent parameters, for almost every $\theta$ under
the prior. Both are nonnegative and measurable. The priors are independent and $\sigma$-finite, and
the evidence is finite and not 0. Then the distribution of $\theta_j$ under the joint posterior is
the posterior under its own prior and the likelihood $F$. -/
theorem map_eval_jointPosterior [∀ j, SigmaFinite (μ j)] (j : G) {L : (G → ℝ) → ℝ} {F : ℝ → ℝ}
    {H : ({l // l ≠ j} → ℝ) → ℝ} (hL : Measurable L) (hF : Measurable F) (hH : Measurable H)
    (hF0 : 0 ≤ᵐ[μ j] F) (hH0 : 0 ≤ᵐ[Measure.pi fun l : {l // l ≠ j} => μ l] H)
    (hLFH : ∀ᵐ θ ∂Measure.pi μ, L θ = F (θ j) * H fun l => θ l)
    (hne : ∫ θ, L θ ∂Measure.pi μ ≠ 0) :
    (jointPosterior (Measure.pi μ) L).map (fun θ => θ j) = jointPosterior (μ j) F := by
  have he := measurePreserving_insertAt (μ := μ) j
  have h1 (p) : insertAt j p j = p.1 := by simp [insertAt]
  have h2 (p : ℝ × ({l // l ≠ j} → ℝ)) :
      (fun l : {l // l ≠ j} => insertAt j p l) = p.2 := by
    ext l; simp [insertAt, l.property]
  have h3 : L ∘ insertAt j
      =ᵐ[(μ j).prod (Measure.pi fun l : {l // l ≠ j} => μ l)] fun p => F p.1 * H p.2 :=
    (he.quasiMeasurePreserving.ae hLFH).mono fun p hp => by
      simpa only [h1, h2, Function.comp_apply] using hp
  have h4 : (∫ x, F x ∂μ j) * (∫ y, H y ∂Measure.pi fun l : {l // l ≠ j} => μ l)
      = ∫ θ, L θ ∂Measure.pi μ := by
    rw [← integral_prod_mul, ← integral_congr_ae h3, ← he.map_eq,
      integral_map he.aemeasurable hL.aestronglyMeasurable]
    rfl
  have := isProbabilityMeasure_jointPosterior hH0 (right_ne_zero_of_mul (h4 ▸ hne))
  rw [← map_jointPosterior he hL, jointPosterior_congr_ae h3, jointPosterior_prod hF hH hF0,
    Measure.map_map (by fun_prop) he.measurable]
  simp only [Function.comp_def, h1]
  exact (Measure.map_fst_prod ..).trans (by simp)

/-- The posterior of one latent parameter in the model with the likelihoods
$c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$. Let $R_{ij} = 0$ for every observation in `expanded` of
positive order. So each observation of positive order that involves $\theta_j$ has no offset and no
other latent parameter. Then the posterior of $\theta_j$ is the posterior under its own prior and
the likelihood $\theta^{A_j} e^{-B_j \theta}$ of one parameter. Here $A_j$ is the sum of the orders
of the observations with the one term $R_{ij}\, \theta_j$, and $B_j = \sum_i b_i R_{ij}$. Each $c_i$
is positive, and the evidence is finite and not 0. Each prior is $\sigma$-finite and has only
positive values, and may be improper. -/
theorem LinearModel.map_eval_posterior [Fintype ι] [DecidableEq ι] {m : LinearModel ι G}
    [∀ j, SigmaFinite (μ j)] (hm : m.Valid) (hc : ∀ i, 0 < m.c i) (hpos : ∀ j, ∀ᵐ x ∂μ j, 0 < x)
    (hne : ∫ θ, m.likelihood θ ∂Measure.pi μ ≠ 0) (j : G)
    (hj : ∀ i ∈ m.expanded, m.a i ≠ 0 → m.R i j = 0) :
    (jointPosterior (Measure.pi μ) m.likelihood).map (fun θ => θ j)
      = jointPosterior (μ j) (kernel 1 (m.order j) (m.rate j)) := by
  have hpow (k) (hk : k ∈ m.splits) (h0 : m.coeff k ≠ 0) : (power k j : ℝ) = 0 := by
    refine ((power_le_reach hm hk h0 j).trans_eq ?_).antisymm (Nat.cast_nonneg _)
    exact sum_eq_zero fun i hi => by
      rw [mem_filter] at hi
      exact not_not.1 fun h => hi.2 (hj i hi.1 h)
  refine map_eval_jointPosterior j (H := fun y => m.const * ∑ k ∈ m.splits, m.coeff k
      * ∏ l : {l // l ≠ j}, y l ^ (m.order l + power k l) * exp (-m.rate l * y l))
    measurable_likelihood (by unfold kernel; fun_prop) (by fun_prop)
    ((hpos j).mono fun x hx => by simp only [kernel, Pi.zero_apply]; positivity)
    ((ae_pos fun l : {l // l ≠ j} => hpos l).mono fun y hy => ?_)
    ((ae_pos hpos).mono fun θ hθ => ?_) hne
  · exact mul_nonneg (const_pos hm hc).le (sum_nonneg fun k _ => mul_nonneg (coeff_nonneg hm k)
      (prod_nonneg fun l _ => by have := hy l; positivity))
  · rw [likelihood_eq hm hθ, mul_left_comm]
    congr 1
    rw [mul_sum]
    refine sum_congr rfl fun k hk => ?_
    obtain h0 | h0 := eq_or_ne (m.coeff k) 0
    · simp [h0]
    rw [Fintype.prod_eq_mul_prod_subtype_ne _ j, hpow k hk h0, kernel]
    ring_nf

end Marginal

end Jumufraktiv
