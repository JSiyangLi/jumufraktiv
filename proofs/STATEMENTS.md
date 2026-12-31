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
