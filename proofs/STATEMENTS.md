# Statements

Written by `Statements.lean`. Edit the docstrings in the Lean files.

## Jumufraktiv.Mgf

### `Jumufraktiv.priorMgf`
<!-- Jumufraktiv.priorMgf | 5987752053065579724 | 4699130174556246217 -->

The moment-generating function of the prior, $M(t) = \int e^{t\theta}\, \mu(d\theta)$. Lean
gives it the value 0 where the integral is infinite.

```lean
Jumufraktiv.priorMgf (μ : MeasureTheory.Measure ℝ) (t : ℝ) : ℝ :=
  ∫ (θ : ℝ), Real.exp (t * θ) ∂μ
```

### `Jumufraktiv.integrable_pow_mul_exp`
<!-- Jumufraktiv.integrable_pow_mul_exp | 3859514180 | 18260612906985411424 -->

Let the prior have only positive values and let $\int e^{t_0\theta}\, \mu(d\theta)$ be finite.
Then $\theta^n e^{t\theta}$ has a finite integral for every $t < t_0$ and every whole $n$.

```lean
Jumufraktiv.integrable_pow_mul_exp {μ : MeasureTheory.Measure ℝ} {t t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
  MeasureTheory.Integrable (fun θ => θ ^ n * Real.exp (t * θ)) μ
```

### `Jumufraktiv.iteratedDeriv_priorMgf`
<!-- Jumufraktiv.iteratedDeriv_priorMgf | 2346267874323301523 | 4033512749284606630 -->

Let the prior have only positive values and let $\int e^{t_0\theta}\, \mu(d\theta)$ be finite.
Then for every $t < t_0$ and every whole $n$, the $n$-th derivative of the moment-generating
function is $M^{(n)}(t) = \int \theta^n e^{t\theta}\, \mu(d\theta)$.

```lean
Jumufraktiv.iteratedDeriv_priorMgf {μ : MeasureTheory.Measure ℝ} {t t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
  iteratedDeriv n (Jumufraktiv.priorMgf μ) t = ∫ (θ : ℝ), θ ^ n * Real.exp (t * θ) ∂μ
```

Rests on: `Jumufraktiv.priorMgf`

### `Jumufraktiv.iteratedDeriv_priorMgf_of_neg`
<!-- Jumufraktiv.iteratedDeriv_priorMgf_of_neg | 6508090817214506783 | 5223471146775298102 -->

For a prior of finite mass on positive values, such as a probability distribution, the formula
$M^{(n)}(t) = \int \theta^n e^{t\theta}\, \mu(d\theta)$ holds at every $t < 0$ without a further
condition.

```lean
Jumufraktiv.iteratedDeriv_priorMgf_of_neg {μ : MeasureTheory.Measure ℝ} {t : ℝ} [MeasureTheory.IsFiniteMeasure μ]
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (ht : t < (0 : ℝ)) (n : ℕ) :
  iteratedDeriv n (Jumufraktiv.priorMgf μ) t = ∫ (θ : ℝ), θ ^ n * Real.exp (t * θ) ∂μ
```

Rests on: `Jumufraktiv.priorMgf`

## Jumufraktiv.Boundary

### `Jumufraktiv.iteratedDerivWithin_priorMgf`
<!-- Jumufraktiv.iteratedDerivWithin_priorMgf | 12298248193925279884 | 5936857994597775377 -->

Let the prior have only positive values, and let $\int e^{t_0\theta}\, \mu(d\theta)$ and
$\int \theta^n e^{t_0\theta}\, \mu(d\theta)$ be finite. Then the $n$-th derivative of the
moment-generating function on $(-\infty, t_0]$, which is the derivative from the left at $t_0$,
is $\int \theta^n e^{t\theta}\, \mu(d\theta)$ for every $t \le t_0$. At $t_0 = 0$ and $t = 0$ it is
the $n$-th moment of the prior.

```lean
Jumufraktiv.iteratedDerivWithin_priorMgf {μ : MeasureTheory.Measure ℝ} {t t₀ : ℝ} {n : ℕ}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ)
  (hmom : MeasureTheory.Integrable (fun θ => θ ^ n * Real.exp (t₀ * θ)) μ) (ht : t ≤ t₀) :
  iteratedDerivWithin n (Jumufraktiv.priorMgf μ) (Set.Iic t₀) t = ∫ (θ : ℝ), θ ^ n * Real.exp (t * θ) ∂μ
```

Rests on: `Jumufraktiv.priorMgf`

## Jumufraktiv.Marginal

### `Jumufraktiv.kernel`
<!-- Jumufraktiv.kernel | 1638434846508480863 | 11732396415940153615 -->

The likelihood of the parameter $\theta$ for one observation, $c\, \theta^a e^{-b\theta}$. The
numbers $c$, $a$ and $b$ depend on the observation, and $a$ is a whole number.

```lean
Jumufraktiv.kernel (c : ℝ) (a : ℕ) (b θ : ℝ) : ℝ :=
  c * θ ^ a * Real.exp (-b * θ)
```

### `Jumufraktiv.prod_kernel`
<!-- Jumufraktiv.prod_kernel | 2102285173145933906 | 6035163001975473751 -->

The likelihood of several observations is the product of theirs. It has the same form, with the
product of the $c_i$, the sum of the $a_i$ and the sum of the $b_i$.

```lean
Jumufraktiv.prod_kernel.{u_1} {ι : Type u_1} (s : Finset ι) (c : ι → ℝ) (a : ι → ℕ) (b : ι → ℝ) (θ : ℝ) :
  ∏ i ∈ s, Jumufraktiv.kernel (c i) (a i) (b i) θ = Jumufraktiv.kernel (∏ i ∈ s, c i) (∑ i ∈ s, a i) (∑ i ∈ s, b i) θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_kernel`
<!-- Jumufraktiv.integral_kernel | 9449670229013665694 | 3999003956923963345 -->

Let the prior have only positive values and let its moment-generating function be finite at some
$t_0 > -b$. Then the evidence of the likelihood $c\, \theta^a e^{-b\theta}$ is
$\int c\, \theta^a e^{-b\theta}\, \mu(d\theta) = c\, M^{(a)}(-b)$.

```lean
Jumufraktiv.integral_kernel {μ : MeasureTheory.Measure ℝ} {t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (c : ℝ) (a : ℕ) {b : ℝ} (hb : -b < t₀) :
  ∫ (θ : ℝ), Jumufraktiv.kernel c a b θ ∂μ = c * iteratedDeriv a (Jumufraktiv.priorMgf μ) (-b)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.priorMgf`

### `Jumufraktiv.integral_kernel_boundary`
<!-- Jumufraktiv.integral_kernel_boundary | 16795781199202530214 | 9457593381269004209 -->

Let the prior have only positive values, and let $e^{-b\theta}$ and $\theta^a e^{-b\theta}$ have
finite integrals. Then the evidence of the likelihood $c\, \theta^a e^{-b\theta}$ is $c$ times the
$a$-th derivative from the left of the moment-generating function at $-b$. This covers $b = 0$ under
a heavy-tailed prior.

```lean
Jumufraktiv.integral_kernel_boundary {μ : MeasureTheory.Measure ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (c : ℝ) (a : ℕ)
  {b : ℝ} (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)
  (hmom : MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (-b * θ)) μ) :
  ∫ (θ : ℝ), Jumufraktiv.kernel c a b θ ∂μ = c * iteratedDerivWithin a (Jumufraktiv.priorMgf μ) (Set.Iic (-b)) (-b)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.priorMgf`

### `Jumufraktiv.integral_prod_kernel`
<!-- Jumufraktiv.integral_prod_kernel | 13853952185156520351 | 9303760881605070286 -->

The evidence of several observations that share one parameter,
$\int \prod_i c_i\, \theta^{a_i} e^{-b_i\theta}\, \mu(d\theta)
= \big(\prod_i c_i\big)\, M^{(\sum_i a_i)}\big(-\sum_i b_i\big)$. The prior has only positive values
and its moment-generating function is finite at some $t_0 > -\sum_i b_i$.

```lean
Jumufraktiv.integral_prod_kernel.{u_1} {μ : MeasureTheory.Measure ℝ} {t₀ : ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (s : Finset ι)
  (c : ι → ℝ) (a : ι → ℕ) (b : ι → ℝ) (hb : -∑ i ∈ s, b i < t₀) :
  ∫ (θ : ℝ), ∏ i ∈ s, Jumufraktiv.kernel (c i) (a i) (b i) θ ∂μ =
    (∏ i ∈ s, c i) * iteratedDeriv (∑ i ∈ s, a i) (Jumufraktiv.priorMgf μ) (-∑ i ∈ s, b i)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.priorMgf`

### `Jumufraktiv.poisson_eq_kernel`
<!-- Jumufraktiv.poisson_eq_kernel | 669016839720298706 | 17693725047858082455 -->

The probability of the count $y$ under a Poisson distribution with mean $E\theta$, where $E$ is
the exposure, is the likelihood above with $c = E^y / y!$, $a = y$ and $b = E$.

```lean
Jumufraktiv.poisson_eq_kernel (E : NNReal) (y : ℕ) (θ : NNReal) :
  (ProbabilityTheory.poissonMeasure (E * θ)).real {y} = Jumufraktiv.kernel (↑E ^ y / ↑y.factorial) y ↑E ↑θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_prod_poisson`
<!-- Jumufraktiv.integral_prod_poisson | 17439598991625228504 | 18326324244362071245 -->

The evidence of independent Poisson counts $y_i$ with means $E_i\theta$ is
$\big(\prod_i E_i^{y_i} / y_i!\big)\, M^{(\sum_i y_i)}\big(-\sum_i E_i\big)$. The prior has only
positive values and its moment-generating function is finite at some $t_0 > -\sum_i E_i$. A prior of
finite mass meets the second condition with $t_0 = 0$ when an exposure is positive.

```lean
Jumufraktiv.integral_prod_poisson.{u_1} {μ : MeasureTheory.Measure ℝ} {t₀ : ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (s : Finset ι)
  (E : ι → NNReal) (y : ι → ℕ) (hE : -∑ i ∈ s, ↑(E i) < t₀) :
  ∫ (θ : ℝ), ∏ i ∈ s, (ProbabilityTheory.poissonMeasure (E i * θ.toNNReal)).real {y i} ∂μ =
    (∏ i ∈ s, ↑(E i) ^ y i / ↑(y i).factorial) *
      iteratedDeriv (∑ i ∈ s, y i) (Jumufraktiv.priorMgf μ) (-∑ i ∈ s, ↑(E i))
```

Rests on: `Jumufraktiv.priorMgf`

## Jumufraktiv.Groups

### `Jumufraktiv.integral_pi_prod_comp`
<!-- Jumufraktiv.integral_pi_prod_comp | 3594207679 | 7324033384900433072 -->

Let the likelihood of observation $i$ be a function $f_i$ of the parameter $\theta_{g(i)}$ of
its group. Under independent priors, the evidence of all observations is the product over the groups
of the evidence of the observations of the group, $\int \prod_i f_i(\theta_{g(i)})\, \mu(d\theta) =
\prod_j \int \prod_{i:\, g(i) = j} f_i(x)\, \mu_j(dx)$. The functions $f_i$ need not have the form
$c\, \theta^a e^{-b\theta}$. Each prior is $\sigma$-finite, which holds for every prior with a
density. Lean gives an integral that is not finite the value 0.

```lean
Jumufraktiv.integral_pi_prod_comp.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype G] [DecidableEq G]
  {μ : G → MeasureTheory.Measure ℝ} [∀ (j : G), MeasureTheory.SigmaFinite (μ j)] (s : Finset ι) (g : ι → G)
  (f : ι → ℝ → ℝ) :
  ∫ (θ : G → ℝ), ∏ i ∈ s, f i (θ (g i)) ∂MeasureTheory.Measure.pi μ = ∏ j, ∫ (x : ℝ), ∏ i ∈ s with g i = j, f i x ∂μ j
```

### `Jumufraktiv.integral_pi_prod_kernel`
<!-- Jumufraktiv.integral_pi_prod_kernel | 4784317011287054602 | 677218875310378357 -->

The evidence of observations in groups with independent priors. Observation $i$ has the
likelihood $c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}$. For each group $j$ let $c_j$ be the
product of the $c_i$ over its observations, and $A_j$ and $B_j$ the sums of the $a_i$ and $b_i$.
Then $\int \prod_i c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}\, \mu(d\theta) =
\prod_j c_j\, M_j^{(A_j)}(-B_j)$, where $M_j$ is the moment-generating function of the prior of
group $j$. Each prior is $\sigma$-finite, has only positive values, and may be improper. For a group
of positive order $A_j$, $M_j$ is finite at some $t_0 > -B_j$. A group of order 0 needs no such
$t_0$. When $M_j(-B_j)$ is infinite for a group of order 0, Lean gives both sides the value 0, and
the formula says nothing about the evidence.

```lean
Jumufraktiv.integral_pi_prod_kernel.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype G] [DecidableEq G]
  {μ : G → MeasureTheory.Measure ℝ} [∀ (j : G), MeasureTheory.SigmaFinite (μ j)]
  (hpos : ∀ (j : G), ∀ᵐ (θ : ℝ) ∂μ j, (0 : ℝ) < θ) (s : Finset ι) (g : ι → G) (c : ι → ℝ) (a : ι → ℕ) (b : ι → ℝ)
  (h :
    ∀ (j : G),
      ∑ i ∈ s with g i = j, a i ≠ (0 : ℕ) →
        ∃ t₀, -∑ i ∈ s with g i = j, b i < t₀ ∧ MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) (μ j)) :
  ∫ (θ : G → ℝ), ∏ i ∈ s, Jumufraktiv.kernel (c i) (a i) (b i) (θ (g i)) ∂MeasureTheory.Measure.pi μ =
    ∏ j,
      (∏ i ∈ s with g i = j, c i) *
        iteratedDeriv (∑ i ∈ s with g i = j, a i) (Jumufraktiv.priorMgf (μ j)) (-∑ i ∈ s with g i = j, b i)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.priorMgf`

### `Jumufraktiv.group_factor_eq_one`
<!-- Jumufraktiv.group_factor_eq_one | 10265563747306682418 | 10956994427786075983 -->

A group without observations has the factor 1 when its prior is a probability distribution. Its
order is 0, and its factor is $M(0) = 1$.

```lean
Jumufraktiv.group_factor_eq_one.{u_1, u_2} {ν : MeasureTheory.Measure ℝ} {ι : Type u_1} {G : Type u_2} [DecidableEq G]
  [MeasureTheory.IsProbabilityMeasure ν] (s : Finset ι) (g : ι → G) (c : ι → ℝ) (a : ι → ℕ) (b : ι → ℝ) {j : G}
  (hj : ∀ i ∈ s, g i ≠ j) :
  (∏ i ∈ s with g i = j, c i) *
      iteratedDeriv (∑ i ∈ s with g i = j, a i) (Jumufraktiv.priorMgf ν) (-∑ i ∈ s with g i = j, b i) =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.priorMgf`

### `Jumufraktiv.integral_prod_poisson_of_finite`
<!-- Jumufraktiv.integral_prod_poisson_of_finite | 6445022204512831372 | 12390279600232410457 -->

For a prior of finite mass on positive values, the evidence of independent Poisson counts $y_i$
with means $E_i\theta$ is
$\big(\prod_i E_i^{y_i} / y_i!\big)\, M^{(\sum_i y_i)}\big(-\sum_i E_i\big)$ without a condition on
the exposures $E_i \ge 0$. If all of them are 0, both sides are the mass of the prior when all
counts are 0, and 0 otherwise.

```lean
Jumufraktiv.integral_prod_poisson_of_finite.{u_1} {ν : MeasureTheory.Measure ℝ} {ι : Type u_1}
  [MeasureTheory.IsFiniteMeasure ν] (hpos : ∀ᵐ (θ : ℝ) ∂ν, (0 : ℝ) < θ) (s : Finset ι) (E : ι → NNReal) (y : ι → ℕ) :
  ∫ (θ : ℝ), ∏ i ∈ s, (ProbabilityTheory.poissonMeasure (E i * θ.toNNReal)).real {y i} ∂ν =
    (∏ i ∈ s, ↑(E i) ^ y i / ↑(y i).factorial) *
      iteratedDeriv (∑ i ∈ s, y i) (Jumufraktiv.priorMgf ν) (-∑ i ∈ s, ↑(E i))
```

Rests on: `Jumufraktiv.priorMgf`

### `Jumufraktiv.integral_pi_poisson_regression`
<!-- Jumufraktiv.integral_pi_poisson_regression | 5552906994694440721 | 13167569179646332247 -->

The evidence of a Poisson regression with groups. The counts $y_i$ are independent with means
$E_i\, e^{x_i \cdot \beta}\, \theta_{g(i)}$, where $E_i \ge 0$ is an exposure, $x_i$ are covariates
and $\beta$ are known coefficients. The parameters $\theta_j$ of the groups have independent priors
$\mu_j$ of finite mass on positive values. For group $j$ let $A_j$ be the total count and
$B_j = \sum_{i:\, g(i) = j} E_i\, e^{x_i \cdot \beta}$ the total exposure adjusted by the
regression. Then the evidence is
$\prod_j \Big(\prod_{i:\, g(i) = j} (E_i\, e^{x_i \cdot \beta})^{y_i} / y_i!\Big)\,
M_j^{(A_j)}(-B_j)$. There is no condition on the exposures, so a group may have no observations. A
group may also have the total exposure 0 and a positive total count, and $M_j$ may then be infinite
at every $t > 0$. Every probability is at most 1, so the integral is finite.

```lean
Jumufraktiv.integral_pi_poisson_regression.{u_1, u_2, u_3} {ι : Type u_1} {G : Type u_2} {κ : Type u_3} [Fintype G]
  [DecidableEq G] [Fintype κ] {μ : G → MeasureTheory.Measure ℝ} [∀ (j : G), MeasureTheory.IsFiniteMeasure (μ j)]
  (hpos : ∀ (j : G), ∀ᵐ (θ : ℝ) ∂μ j, (0 : ℝ) < θ) (s : Finset ι) (g : ι → G) (E : ι → NNReal) (x : ι → κ → ℝ)
  (β : κ → ℝ) (y : ι → ℕ) :
  ∫ (θ : G → ℝ),
      ∏ i ∈ s,
        (ProbabilityTheory.poissonMeasure (E i * (Real.exp (x i ⬝ᵥ β)).toNNReal * (θ (g i)).toNNReal)).real
          {y i} ∂MeasureTheory.Measure.pi μ =
    ∏ j,
      (∏ i ∈ s with g i = j, (↑(E i) * Real.exp (x i ⬝ᵥ β)) ^ y i / ↑(y i).factorial) *
        iteratedDeriv (∑ i ∈ s with g i = j, y i) (Jumufraktiv.priorMgf (μ j))
          (-∑ i ∈ s with g i = j, ↑(E i) * Real.exp (x i ⬝ᵥ β))
```

Rests on: `Jumufraktiv.priorMgf`

### `Jumufraktiv.integral_pi_poisson_regression_of_sigmaFinite`
<!-- Jumufraktiv.integral_pi_poisson_regression_of_sigmaFinite | 2320770102351628914 | 3234529573966475136 -->

The evidence of the Poisson regression in `integral_pi_poisson_regression`, under priors $\mu_j$
that may be improper. Each prior is $\sigma$-finite and has only positive values. For a group with a
positive total count $A_j$, $M_j$ is finite at some $t_0 > -B_j$. Then the evidence is $\prod_j
\Big(\prod_{i:\, g(i) = j} (E_i\, e^{x_i \cdot \beta})^{y_i} / y_i!\Big)\, M_j^{(A_j)}(-B_j)$. If
$B_j = 0$ and $A_j > 0$, the condition asks that $M_j$ is finite at some $t_0 > 0$. The result for
priors of finite mass does not need this. A group with the total count 0 needs no $t_0$. When
$M_j(-B_j)$ is infinite for such a group, Lean gives both sides the value 0, and the formula says
nothing about the evidence. An improper prior of a group without observations is such a case.

```lean
Jumufraktiv.integral_pi_poisson_regression_of_sigmaFinite.{u_1, u_2, u_3} {ι : Type u_1} {G : Type u_2} {κ : Type u_3}
  [Fintype G] [DecidableEq G] [Fintype κ] {μ : G → MeasureTheory.Measure ℝ} [∀ (j : G), MeasureTheory.SigmaFinite (μ j)]
  (hpos : ∀ (j : G), ∀ᵐ (θ : ℝ) ∂μ j, (0 : ℝ) < θ) (s : Finset ι) (g : ι → G) (E : ι → NNReal) (x : ι → κ → ℝ)
  (β : κ → ℝ) (y : ι → ℕ)
  (h :
    ∀ (j : G),
      ∑ i ∈ s with g i = j, y i ≠ (0 : ℕ) →
        ∃ t₀,
          -∑ i ∈ s with g i = j, ↑(E i) * Real.exp (x i ⬝ᵥ β) < t₀ ∧
            MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) (μ j)) :
  ∫ (θ : G → ℝ),
      ∏ i ∈ s,
        (ProbabilityTheory.poissonMeasure (E i * (Real.exp (x i ⬝ᵥ β)).toNNReal * (θ (g i)).toNNReal)).real
          {y i} ∂MeasureTheory.Measure.pi μ =
    ∏ j,
      (∏ i ∈ s with g i = j, (↑(E i) * Real.exp (x i ⬝ᵥ β)) ^ y i / ↑(y i).factorial) *
        iteratedDeriv (∑ i ∈ s with g i = j, y i) (Jumufraktiv.priorMgf (μ j))
          (-∑ i ∈ s with g i = j, ↑(E i) * Real.exp (x i ⬝ᵥ β))
```

Rests on: `Jumufraktiv.priorMgf`

## Jumufraktiv.Posterior

### `Jumufraktiv.posterior`
<!-- Jumufraktiv.posterior | 18233336059464154244 | 12881422192704842225 -->

The posterior of the parameter under the prior $\mu$ and the likelihood $L$. It is the measure
with the density $L(\theta) / \int L\, d\mu$ with respect to the prior. Lean divides by 0 with the
result 0, so it is the zero measure when the evidence is 0 or infinite.

```lean
Jumufraktiv.posterior (μ : MeasureTheory.Measure ℝ) (L : ℝ → ℝ) : MeasureTheory.Measure ℝ :=
  μ.withDensity fun θ => ENNReal.ofReal (L θ / ∫ (x : ℝ), L x ∂μ)
```

### `Jumufraktiv.isProbabilityMeasure_posterior`
<!-- Jumufraktiv.isProbabilityMeasure_posterior | 8760344730795196644 | 4218558347545309667 -->

When the evidence is finite and not 0, the posterior is a probability distribution. The
likelihood is nonnegative. An integral that is not 0 in Lean is finite.

```lean
Jumufraktiv.isProbabilityMeasure_posterior {μ : MeasureTheory.Measure ℝ} {L : ℝ → ℝ} (hL : (0 : ℝ → ℝ) ≤ᵐ[μ] L)
  (hne : ∫ (θ : ℝ), L θ ∂μ ≠ (0 : ℝ)) : MeasureTheory.IsProbabilityMeasure (Jumufraktiv.posterior μ L)
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.integral_posterior`
<!-- Jumufraktiv.integral_posterior | 12488737573843132229 | 17988132764268000214 -->

Let the likelihood be nonnegative and measurable. The integral of $f$ over the posterior is
$\int f(\theta)\, L(\theta)\, \mu(d\theta) / \int L\, d\mu$. Lean gives both sides the value 0 when
the evidence is 0 or infinite, or when $f L$ has no finite integral.

```lean
Jumufraktiv.integral_posterior {μ : MeasureTheory.Measure ℝ} {L : ℝ → ℝ} (hL : (0 : ℝ → ℝ) ≤ᵐ[μ] L)
  (hm : AEMeasurable L μ) (f : ℝ → ℝ) :
  ∫ (θ : ℝ), f θ ∂Jumufraktiv.posterior μ L = (∫ (θ : ℝ), f θ * L θ ∂μ) / ∫ (θ : ℝ), L θ ∂μ
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.integral_kernel_pos`
<!-- Jumufraktiv.integral_kernel_pos | 5066320704840756552 | 150001196820452898 -->

The evidence is positive. Let the prior have no negative values and give positive mass to the
positive numbers, let $c > 0$, and let $c\, \theta^a e^{-b\theta}$ have a finite integral. Then
$\int c\, \theta^a e^{-b\theta}\, \mu(d\theta) > 0$. The prior may have mass at 0.

```lean
Jumufraktiv.integral_kernel_pos {μ : MeasureTheory.Measure ℝ} (hnonneg : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) ≤ θ)
  (hμ : μ (Set.Ioi (0 : ℝ)) ≠ (0 : ENNReal)) {c : ℝ} (hc : (0 : ℝ) < c) {a : ℕ} {b : ℝ}
  (hint : MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ) : (0 : ℝ) < ∫ (θ : ℝ), Jumufraktiv.kernel c a b θ ∂μ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_kernel_dirac_zero`
<!-- Jumufraktiv.integral_kernel_dirac_zero | 17973434732667084912 | 10342940656974537421 -->

A prior with all of its mass at 0 gives the evidence 0 for every order $a > 0$. For these orders
a prior without negative values has a positive evidence only if it gives mass to positive numbers.
The order 0 is different, because $\theta^0 = 1$ at $\theta = 0$.

```lean
Jumufraktiv.integral_kernel_dirac_zero (c : ℝ) {a : ℕ} (ha : a ≠ (0 : ℕ)) (b : ℝ) :
  ∫ (θ : ℝ), Jumufraktiv.kernel c a b θ ∂MeasureTheory.Measure.dirac (0 : ℝ) = (0 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.iteratedDeriv_priorMgf_pos`
<!-- Jumufraktiv.iteratedDeriv_priorMgf_pos | 1141392542196386096 | 2711639643671587224 -->

The derivatives of the moment-generating function are positive. Let the prior have only positive
values and not be the zero measure, and let its moment-generating function be finite at $t_0$. Then
$M^{(n)}(t) > 0$ for every $t < t_0$ and every whole $n$.

```lean
Jumufraktiv.iteratedDeriv_priorMgf_pos {μ : MeasureTheory.Measure ℝ} {t t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hμ : μ ≠ (0 : MeasureTheory.Measure ℝ)) (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ)
  (ht : t < t₀) (n : ℕ) : (0 : ℝ) < iteratedDeriv n (Jumufraktiv.priorMgf μ) t
```

Rests on: `Jumufraktiv.priorMgf`

### `Jumufraktiv.isProbabilityMeasure_posterior_kernel`
<!-- Jumufraktiv.isProbabilityMeasure_posterior_kernel | 7797294760486581468 | 13684090582807337700 -->

The posterior under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ is a probability
distribution. The prior has only positive values, is not the zero measure, and may be improper. Its
moment-generating function is finite at some $t_0 > -b$.

```lean
Jumufraktiv.isProbabilityMeasure_posterior_kernel {μ : MeasureTheory.Measure ℝ} {t₀ : ℝ}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hμ : μ ≠ (0 : MeasureTheory.Measure ℝ))
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) {c : ℝ} (hc : (0 : ℝ) < c) (a : ℕ) {b : ℝ}
  (hb : -b < t₀) : MeasureTheory.IsProbabilityMeasure (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

### `Jumufraktiv.priorMgf_posterior`
<!-- Jumufraktiv.priorMgf_posterior | 7885611853841994517 | 3050328924140349472 -->

The moment-generating function of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$ is $M^{(a)}(r - b) / M^{(a)}(-b)$ at every $r$ with $r - b < t_0$. The prior has only
positive values, and its moment-generating function $M$ is finite at $t_0 > -b$. The denominator is
positive when the prior is not the zero measure.

```lean
Jumufraktiv.priorMgf_posterior {μ : MeasureTheory.Measure ℝ} {t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) {c : ℝ} (hc : (0 : ℝ) < c) (a : ℕ) {b r : ℝ}
  (hb : -b < t₀) (hr : r - b < t₀) :
  Jumufraktiv.priorMgf (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b)) r =
    iteratedDeriv a (Jumufraktiv.priorMgf μ) (r - b) / iteratedDeriv a (Jumufraktiv.priorMgf μ) (-b)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

### `Jumufraktiv.integral_pow_posterior`
<!-- Jumufraktiv.integral_pow_posterior | 3990599835372112994 | 3813536942356421365 -->

The $q$-th moment of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$
is $M^{(a + q)}(-b) / M^{(a)}(-b)$ for every whole $q$. The prior has only positive values, and its
moment-generating function $M$ is finite at some $t_0 > -b$. The denominator is positive when the
prior is not the zero measure.

```lean
Jumufraktiv.integral_pow_posterior {μ : MeasureTheory.Measure ℝ} {t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) {c : ℝ} (hc : (0 : ℝ) < c) (a q : ℕ) {b : ℝ}
  (hb : -b < t₀) :
  ∫ (θ : ℝ), θ ^ q ∂Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b) =
    iteratedDeriv (a + q) (Jumufraktiv.priorMgf μ) (-b) / iteratedDeriv a (Jumufraktiv.priorMgf μ) (-b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.priorMgf`

### `Jumufraktiv.priorMgf_posterior_boundary`
<!-- Jumufraktiv.priorMgf_posterior_boundary | 11325056756592226224 | 14289326674835526812 -->

The moment-generating function of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$, up to the last finite point. Let the prior have only positive values, and let the
integrals of $e^{t_0\theta}$ and $\theta^a e^{t_0\theta}$ over it be finite. Then for $-b \le t_0$
and $r - b \le t_0$ the value at $r$ is $M^{(a)}(r - b) / M^{(a)}(-b)$, where a derivative at $t_0$
is the derivative from the left. The denominator is $\int \theta^a e^{-b\theta}\, \mu(d\theta)$. It
is positive when the prior is not the zero measure. For a heavy-tailed prior and $t_0 = 0$ this
covers $r = b$.

```lean
Jumufraktiv.priorMgf_posterior_boundary {μ : MeasureTheory.Measure ℝ} {t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) {c : ℝ} (hc : (0 : ℝ) < c) (a : ℕ) {b r : ℝ}
  (hmom : MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (t₀ * θ)) μ) (hb : -b ≤ t₀) (hr : r - b ≤ t₀) :
  Jumufraktiv.priorMgf (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b)) r =
    iteratedDerivWithin a (Jumufraktiv.priorMgf μ) (Set.Iic t₀) (r - b) /
      iteratedDerivWithin a (Jumufraktiv.priorMgf μ) (Set.Iic t₀) (-b)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

### `Jumufraktiv.integral_pow_posterior_boundary`
<!-- Jumufraktiv.integral_pow_posterior_boundary | 3412774363659763950 | 2751798855503938314 -->

Let the prior have only positive values, and let $e^{-b\theta}$ and $\theta^{a+q} e^{-b\theta}$
have finite integrals. Then the $q$-th moment of the posterior under the likelihood
$c\, \theta^a e^{-b\theta}$ with $c > 0$ is $M^{(a + q)}(-b) / M^{(a)}(-b)$ with derivatives from
the left. The denominator is $\int \theta^a e^{-b\theta}\, \mu(d\theta)$. It is positive when the
prior is not the zero measure. This covers $b = 0$ under a heavy-tailed prior.

```lean
Jumufraktiv.integral_pow_posterior_boundary {μ : MeasureTheory.Measure ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) {c : ℝ}
  (hc : (0 : ℝ) < c) (a q : ℕ) {b : ℝ} (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)
  (hmom : MeasureTheory.Integrable (fun θ => θ ^ (a + q) * Real.exp (-b * θ)) μ) :
  ∫ (θ : ℝ), θ ^ q ∂Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b) =
    iteratedDerivWithin (a + q) (Jumufraktiv.priorMgf μ) (Set.Iic (-b)) (-b) /
      iteratedDerivWithin a (Jumufraktiv.priorMgf μ) (Set.Iic (-b)) (-b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.priorMgf`

### `Jumufraktiv.posterior_prod_poisson`
<!-- Jumufraktiv.posterior_prod_poisson | 8456089092790906279 | 15046234889622516061 -->

The posterior given Poisson counts $y_i$ with means $E_i\theta$ is the posterior under the
likelihood $c\, \theta^a e^{-b\theta}$ with $c = \prod_i E_i^{y_i} / y_i!$, $a = \sum_i y_i$ and
$b = \sum_i E_i$. The prior has only positive values.

```lean
Jumufraktiv.posterior_prod_poisson.{u_1} {μ : MeasureTheory.Measure ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (s : Finset ι) (E : ι → NNReal) (y : ι → ℕ) :
  (Jumufraktiv.posterior μ fun θ => ∏ i ∈ s, (ProbabilityTheory.poissonMeasure (E i * θ.toNNReal)).real {y i}) =
    Jumufraktiv.posterior μ
      (Jumufraktiv.kernel (∏ i ∈ s, ↑(E i) ^ y i / ↑(y i).factorial) (∑ i ∈ s, y i) (∑ i ∈ s, ↑(E i)))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

## Jumufraktiv.Priors.Gamma

### `Jumufraktiv.iteratedDeriv_gammaMeasure`
<!-- Jumufraktiv.iteratedDeriv_gammaMeasure | 9645018671414321576 | 6747196341728287332 -->

The $n$-th derivative of the moment-generating function of the gamma prior with shape
$\alpha > 0$ and rate $\beta > 0$ is, at every $t < \beta$,
$M^{(n)}(t)
= \frac{\Gamma(\alpha + n)}{\Gamma(\alpha)}\, \frac{\beta^\alpha}{(\beta - t)^{\alpha + n}}$.

```lean
Jumufraktiv.iteratedDeriv_gammaMeasure {α β t : ℝ} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β) (ht : t < β) (n : ℕ) :
  iteratedDeriv n (Jumufraktiv.priorMgf (ProbabilityTheory.gammaMeasure α β)) t =
    Real.Gamma (α + ↑n) / Real.Gamma α * (β ^ α / (β - t) ^ (α + ↑n))
```

Rests on: `Jumufraktiv.priorMgf`

### `Jumufraktiv.priorMgf_gammaMeasure`
<!-- Jumufraktiv.priorMgf_gammaMeasure | 495485314954738184 | 12262433173911896688 -->

The moment-generating function of the gamma prior with shape $\alpha > 0$ and rate $\beta > 0$
is $M(t) = \big(\beta / (\beta - t)\big)^\alpha$ at every $t < \beta$.

```lean
Jumufraktiv.priorMgf_gammaMeasure {α β t : ℝ} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β) (ht : t < β) :
  Jumufraktiv.priorMgf (ProbabilityTheory.gammaMeasure α β) t = (β / (β - t)) ^ α
```

Rests on: `Jumufraktiv.priorMgf`

### `Jumufraktiv.integral_prod_poisson_gammaMeasure`
<!-- Jumufraktiv.integral_prod_poisson_gammaMeasure | 2674451350 | 14408928156788163810 -->

Under the gamma prior with shape $\alpha > 0$ and rate $\beta > 0$, independent Poisson counts
$y_i$ with means $E_i\theta$ have the evidence
$\Big(\prod_i \frac{E_i^{y_i}}{y_i!}\Big)\, \frac{\Gamma(\alpha + A)}{\Gamma(\alpha)}\,
\frac{\beta^\alpha}{(\beta + B)^{\alpha + A}}$ with $A = \sum_i y_i$ and $B = \sum_i E_i$.

```lean
Jumufraktiv.integral_prod_poisson_gammaMeasure.{u_1} {α β : ℝ} {ι : Type u_1} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β)
  (s : Finset ι) (E : ι → NNReal) (y : ι → ℕ) :
  ∫ (θ : ℝ),
      ∏ i ∈ s, (ProbabilityTheory.poissonMeasure (E i * θ.toNNReal)).real {y i} ∂ProbabilityTheory.gammaMeasure α β =
    (∏ i ∈ s, ↑(E i) ^ y i / ↑(y i).factorial) *
      (Real.Gamma (α + ↑(∑ i ∈ s, y i)) / Real.Gamma α * (β ^ α / (β + ∑ i ∈ s, ↑(E i)) ^ (α + ↑(∑ i ∈ s, y i))))
```

### `Jumufraktiv.posterior_gammaMeasure`
<!-- Jumufraktiv.posterior_gammaMeasure | 5091180889175448436 | 3752937576754057658 -->

The posterior of a gamma prior is a gamma distribution. With shape $\alpha > 0$, rate
$\beta > 0$ and the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ and $b > -\beta$, the
posterior has the shape $\alpha + a$ and the rate $\beta + b$.

```lean
Jumufraktiv.posterior_gammaMeasure {α β : ℝ} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β) {c : ℝ} (hc : (0 : ℝ) < c) (a : ℕ)
  {b : ℝ} (hb : -b < β) :
  Jumufraktiv.posterior (ProbabilityTheory.gammaMeasure α β) (Jumufraktiv.kernel c a b) =
    ProbabilityTheory.gammaMeasure (α + ↑a) (β + b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

### `Jumufraktiv.posterior_prod_poisson_gammaMeasure`
<!-- Jumufraktiv.posterior_prod_poisson_gammaMeasure | 10170459931562379698 | 8212151724851048749 -->

Under the gamma prior with shape $\alpha > 0$ and rate $\beta > 0$, the posterior given
independent Poisson counts $y_i$ with means $E_i\theta$ is the gamma distribution with shape
$\alpha + \sum_i y_i$ and rate $\beta + \sum_i E_i$. Each observation with a
positive count has a positive exposure. Otherwise the counts have probability 0 and there is no
posterior.

```lean
Jumufraktiv.posterior_prod_poisson_gammaMeasure.{u_1} {α β : ℝ} {ι : Type u_1} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β)
  (s : Finset ι) (E : ι → NNReal) (y : ι → ℕ) (hE : ∀ i ∈ s, y i ≠ (0 : ℕ) → E i ≠ (0 : NNReal)) :
  (Jumufraktiv.posterior (ProbabilityTheory.gammaMeasure α β) fun θ =>
      ∏ i ∈ s, (ProbabilityTheory.poissonMeasure (E i * θ.toNNReal)).real {y i}) =
    ProbabilityTheory.gammaMeasure (α + ↑(∑ i ∈ s, y i)) (β + ∑ i ∈ s, ↑(E i))
```

Rests on: `Jumufraktiv.posterior`

## Jumufraktiv.Priors.BetaPrime

### `Jumufraktiv.tricomiU`
<!-- Jumufraktiv.tricomiU | 15773724888637693150 | 14703635674839215127 -->

Tricomi's confluent hypergeometric function for $a > 0$ and $z > 0$, defined by the integral
$U(a, b, z) = \frac{1}{\Gamma(a)} \int_0^\infty e^{-zx}\, x^{a-1}\, (1 + x)^{b-a-1}\, dx$. This
integral is in the Digital Library of Mathematical Functions (DLMF, chapter 13). The proofs do not
cover the link to other definitions of $U$, such as the one in SciPy.

```lean
Jumufraktiv.tricomiU (a b z : ℝ) : ℝ :=
  (1 : ℝ) / Real.Gamma a *
  ∫ (x : ℝ) in Set.Ioi (0 : ℝ), Real.exp (-z * x) * x ^ (a - (1 : ℝ)) * ((1 : ℝ) + x) ^ (b - a - (1 : ℝ))
```

### `Jumufraktiv.integrableOn_tricomiU`
<!-- Jumufraktiv.integrableOn_tricomiU | 572732695 | 4206993341867982534 -->

The integral that defines $U(a, b, z)$ is finite for $a > 0$, $z > 0$ and every real $b$.

```lean
Jumufraktiv.integrableOn_tricomiU {a z : ℝ} (ha : (0 : ℝ) < a) (hz : (0 : ℝ) < z) (b : ℝ) :
  MeasureTheory.IntegrableOn (fun x => Real.exp (-z * x) * x ^ (a - (1 : ℝ)) * ((1 : ℝ) + x) ^ (b - a - (1 : ℝ)))
    (Set.Ioi (0 : ℝ)) MeasureTheory.volume
```

### `Jumufraktiv.tricomiU_add_one`
<!-- Jumufraktiv.tricomiU_add_one | 14703678013054758938 | 12958286179371401943 -->

$U(a, a + 1, z) = z^{-a}$ for $a > 0$ and $z > 0$ (DLMF, chapter 13).

```lean
Jumufraktiv.tricomiU_add_one {a z : ℝ} (ha : (0 : ℝ) < a) (hz : (0 : ℝ) < z) :
  Jumufraktiv.tricomiU a (a + (1 : ℝ)) z = z ^ (-a)
```

Rests on: `Jumufraktiv.tricomiU`

### `Jumufraktiv.betaPrimePDF`
<!-- Jumufraktiv.betaPrimePDF | 9449558743286960668 | 6520275690900146155 -->

The density of the beta-prime prior with shapes $a$ and $b$ and scale $s$ at $\theta > 0$,
$\frac{1}{B(a, b)\, s} (\theta/s)^{a-1} (1 + \theta/s)^{-a-b}$, where
$B(a, b) = \Gamma(a)\, \Gamma(b) / \Gamma(a + b)$.

```lean
Jumufraktiv.betaPrimePDF (a b s θ : ℝ) : ℝ :=
  (1 : ℝ) / (ProbabilityTheory.beta a b * s) * (θ / s) ^ (a - (1 : ℝ)) * ((1 : ℝ) + θ / s) ^ (-a - b)
```

### `Jumufraktiv.betaPrimeMeasure`
<!-- Jumufraktiv.betaPrimeMeasure | 2080977380070883854 | 5476300352924916648 -->

The beta-prime prior with shapes $a, b > 0$ and scale $s > 0$, the distribution on the positive
numbers with the density above.

```lean
Jumufraktiv.betaPrimeMeasure (a b s : ℝ) : MeasureTheory.Measure ℝ :=
  (MeasureTheory.volume.restrict (Set.Ioi (0 : ℝ))).withDensity fun θ => ENNReal.ofReal (Jumufraktiv.betaPrimePDF a b s θ)
```

Rests on: `Jumufraktiv.betaPrimePDF`

### `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`
<!-- Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure | 616599689350901006 | 8927544812892552178 -->

The beta-prime prior is a probability distribution for shapes $a, b > 0$ and a scale $s > 0$.
The substitution $\theta = s\, u / (1 - u)$ turns its density into that of the beta distribution.

```lean
Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure {a b s : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.betaPrimeMeasure a b s)
```

Rests on: `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`

### `Jumufraktiv.iteratedDeriv_betaPrimeMeasure`
<!-- Jumufraktiv.iteratedDeriv_betaPrimeMeasure | 18116232375215986313 | 12802458276020936568 -->

The $n$-th derivative of the moment-generating function of the beta-prime prior with shapes
$a, b > 0$ and scale $s > 0$ is, at every $t < 0$ and for every whole $n$, $M^{(n)}(t)
= s^n\, \frac{\Gamma(a + b)\, \Gamma(a + n)}{\Gamma(a)\, \Gamma(b)}\, U(a + n,\, 1 + n - b,\, -st)$.

```lean
Jumufraktiv.iteratedDeriv_betaPrimeMeasure {a b s t : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s)
  (ht : t < (0 : ℝ)) (n : ℕ) :
  iteratedDeriv n (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure a b s)) t =
    s ^ n * (Real.Gamma (a + b) * Real.Gamma (a + ↑n) / (Real.Gamma a * Real.Gamma b)) *
      Jumufraktiv.tricomiU (a + ↑n) ((1 : ℝ) + ↑n - b) (-s * t)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`, `Jumufraktiv.tricomiU`

## Jumufraktiv.Example

### `Jumufraktiv.Example.flat`
<!-- Jumufraktiv.Example.flat | 817215485291844746 | 11143973502373474265 -->

The flat prior on the positive numbers, $\mu(d\theta) = d\theta$ for $\theta > 0$.

```lean
Jumufraktiv.Example.flat : MeasureTheory.Measure ℝ :=
  MeasureTheory.volume.restrict (Set.Ioi (0 : ℝ))
```

### `Jumufraktiv.Example.iteratedDeriv_flat`
<!-- Jumufraktiv.Example.iteratedDeriv_flat | 3542995752938473605 | 8008808123070413578 -->

Under the flat prior, $M^{(n)}(-b) = n! / b^{n+1}$ for every $b > 0$.

```lean
Jumufraktiv.Example.iteratedDeriv_flat (n : ℕ) {b : ℝ} (hb : (0 : ℝ) < b) :
  iteratedDeriv n (Jumufraktiv.priorMgf Jumufraktiv.Example.flat) (-b) = ↑n.factorial / b ^ (n + (1 : ℕ))
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.Example.flat`

### `Jumufraktiv.Example.evidence_flat`
<!-- Jumufraktiv.Example.evidence_flat | 8609441761841570541 | 5176109834708368304 -->

The counts 2 and 3 with exposures 1 and 2 have the evidence 80/729 under the flat prior.

```lean
Jumufraktiv.Example.evidence_flat :
  ∫ (θ : ℝ),
      ∏ i,
        (ProbabilityTheory.poissonMeasure (![(1 : NNReal), (2 : NNReal)] i * θ.toNNReal)).real
          {![(2 : ℕ), (3 : ℕ)] i} ∂Jumufraktiv.Example.flat =
    (80 / 729 : ℝ)
```

Rests on: `Jumufraktiv.Example.flat`

## Jumufraktiv.ModelExample

### `Jumufraktiv.Example.evidence_groups`
<!-- Jumufraktiv.Example.evidence_groups | 1465254182 | 6428051440600408087 -->

A Poisson regression with three groups, one covariate and the coefficient $\log 2$. The counts 1
and 2 belong to the first group, with exposures 1 and 1 and covariates 1 and 0. The count 0 belongs
to the second group, with exposure 3 and covariate 1. The third group has no observations. The gamma
priors have shapes 2, 1 and 1/2 and rates 3, 2 and 1. The evidence is 1/144. The factors of the
groups are 1/36, 1/4 and 1.

```lean
Jumufraktiv.Example.evidence_groups :
  ∫ (θ : Fin (Nat.succ (2 : ℕ)) → ℝ),
      ∏ i,
        (ProbabilityTheory.poissonMeasure
              (![(1 : NNReal), (1 : NNReal), (3 : NNReal)] i *
                  (Real.exp (![![(1 : ℝ)], ![(0 : ℝ)], ![(1 : ℝ)]] i ⬝ᵥ ![Real.log (2 : ℝ)])).toNNReal *
                (θ (![(0 : Fin (3 : ℕ)), (0 : Fin (3 : ℕ)), (1 : Fin (3 : ℕ))] i)).toNNReal)).real
          {![(1 : ℕ), (2 : ℕ), (0 : ℕ)]
              i} ∂MeasureTheory.Measure.pi
        ![ProbabilityTheory.gammaMeasure (2 : ℝ) (3 : ℝ), ProbabilityTheory.gammaMeasure (1 : ℝ) (2 : ℝ),
          ProbabilityTheory.gammaMeasure (1 / 2 : ℝ) (1 : ℝ)] =
    (1 / 144 : ℝ)
```

### `Jumufraktiv.Example.evidence_groups_flat`
<!-- Jumufraktiv.Example.evidence_groups_flat | 989012350171178458 | 12390723840460224242 -->

The counts, exposures, covariates and coefficient of `evidence_groups` in two groups with flat
priors, which are improper. The evidence is 1/81. The factors of the groups are 2/27 and 1/6.

```lean
Jumufraktiv.Example.evidence_groups_flat :
  (∫ (θ : Fin (2 : ℕ) → ℝ),
      ∏ i,
        (ProbabilityTheory.poissonMeasure
              (![(1 : NNReal), (1 : NNReal), (3 : NNReal)] i *
                  (Real.exp (![![(1 : ℝ)], ![(0 : ℝ)], ![(1 : ℝ)]] i ⬝ᵥ ![Real.log (2 : ℝ)])).toNNReal *
                (θ (![(0 : Fin (2 : ℕ)), (0 : Fin (2 : ℕ)), (1 : Fin (2 : ℕ))] i)).toNNReal)).real
          {![(1 : ℕ), (2 : ℕ), (0 : ℕ)] i} ∂MeasureTheory.Measure.pi fun x => Jumufraktiv.Example.flat) =
    (1 / 81 : ℝ)
```

Rests on: `Jumufraktiv.Example.flat`

### `Jumufraktiv.Example.posterior_mean_flat`
<!-- Jumufraktiv.Example.posterior_mean_flat | 17878633238673536800 | 10278422239574071112 -->

The counts 2 and 3 with exposures 1 and 2 give the posterior mean 2 under the flat prior, which
is improper.

```lean
Jumufraktiv.Example.posterior_mean_flat :
  (∫ (θ : ℝ),
      θ ∂Jumufraktiv.posterior Jumufraktiv.Example.flat fun θ =>
        ∏ i,
          (ProbabilityTheory.poissonMeasure (![(1 : NNReal), (2 : NNReal)] i * θ.toNNReal)).real
            {![(2 : ℕ), (3 : ℕ)] i}) =
    (2 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`

### `Jumufraktiv.Example.posterior_mgf_flat`
<!-- Jumufraktiv.Example.posterior_mgf_flat | 14079709695900991021 | 8470382931340554895 -->

The moment-generating function of the same posterior is $(3/2)^6 = 729/64$ at $r = 1$.

```lean
Jumufraktiv.Example.posterior_mgf_flat :
  Jumufraktiv.priorMgf
      (Jumufraktiv.posterior Jumufraktiv.Example.flat fun θ =>
        ∏ i,
          (ProbabilityTheory.poissonMeasure (![(1 : NNReal), (2 : NNReal)] i * θ.toNNReal)).real
            {![(2 : ℕ), (3 : ℕ)] i})
      (1 : ℝ) =
    (729 / 64 : ℝ)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`

### `Jumufraktiv.Example.posterior_gamma`
<!-- Jumufraktiv.Example.posterior_gamma | 2845988537746854233 | 16850671853297039237 -->

The same counts and exposures under the gamma prior with shape 2 and rate 3 give the gamma
distribution with shape 7 and rate 6 as the posterior.

```lean
Jumufraktiv.Example.posterior_gamma :
  (Jumufraktiv.posterior (ProbabilityTheory.gammaMeasure (2 : ℝ) (3 : ℝ)) fun θ =>
      ∏ i,
        (ProbabilityTheory.poissonMeasure (![(1 : NNReal), (2 : NNReal)] i * θ.toNNReal)).real
          {![(2 : ℕ), (3 : ℕ)] i}) =
    ProbabilityTheory.gammaMeasure (7 : ℝ) (6 : ℝ)
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.Example.heavyTail`
<!-- Jumufraktiv.Example.heavyTail | 14784734418081606515 | 8653753151533652879 -->

A heavy-tailed prior with the density $\theta^{-9/2}$ at $\theta > 1$ and no mass elsewhere.

```lean
Jumufraktiv.Example.heavyTail : MeasureTheory.Measure ℝ :=
  (MeasureTheory.volume.restrict (Set.Ioi (1 : ℝ))).withDensity fun θ => ENNReal.ofReal (θ ^ (-(9 / 2 : ℝ)))
```

### `Jumufraktiv.Example.posterior_second_moment_heavyTail`
<!-- Jumufraktiv.Example.posterior_second_moment_heavyTail | 449001300326342248 | 12339238104752341667 -->

Under the prior with the density $\theta^{-9/2}$ at $\theta > 1$ and the likelihood $\theta$,
which has $c = 1$, $a = 1$ and $b = 0$, the second moment of the posterior is 5. The
moment-generating function of the prior is infinite at every $t > 0$, so its derivatives at 0 are
derivatives from the left.

```lean
Jumufraktiv.Example.posterior_second_moment_heavyTail :
  ∫ (θ : ℝ),
      θ ^ (2 : ℕ) ∂Jumufraktiv.posterior Jumufraktiv.Example.heavyTail (Jumufraktiv.kernel (1 : ℝ) (1 : ℕ) (0 : ℝ)) =
    (5 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.heavyTail`, `Jumufraktiv.kernel`

### `Jumufraktiv.Example.iteratedDeriv_betaPrime`
<!-- Jumufraktiv.Example.iteratedDeriv_betaPrime | 11376994251269789088 | 15203311146597705773 -->

For the beta-prime prior with shapes 1/2 and 3/2 and scale 2,
$M''(-1) = \frac{6}{\sqrt{\pi}}\, U(5/2, 3/2, 2)$.

```lean
Jumufraktiv.Example.iteratedDeriv_betaPrime :
  iteratedDeriv (2 : ℕ) (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure (1 / 2 : ℝ) (3 / 2 : ℝ) (2 : ℝ))) (-1 : ℝ) =
    (6 : ℝ) / √Real.pi * Jumufraktiv.tricomiU (5 / 2 : ℝ) (3 / 2 : ℝ) (2 : ℝ)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`, `Jumufraktiv.tricomiU`
