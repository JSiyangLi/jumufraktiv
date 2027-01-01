# Statements

Written by `Statements.lean`. Edit the docstrings in the Lean files.

## Jumufraktiv.Derivative

### `Jumufraktiv.caputoDeriv`
<!-- Jumufraktiv.caputoDeriv | 9718819511823597795 | 3087578915425473793 -->

The derivative $D^a f(t)$ of order $a$, as the package computes it for $a \ge 0$. For a whole
number $a$ it is the ordinary $a$-th derivative, taken from the left. For any other $a$ it is the
Liouville-Caputo derivative with lower limit $-\infty$, $D^a f(t) = \frac{1}{\Gamma(n - a)}
\int_0^\infty u^{n-a-1}\, f^{(n)}(t - u)\, du$, where $n$ is the smallest whole number above $a$.
Both use $f$ on $(-\infty, t]$ only. Lean gives the value 0 to a derivative that does not exist and
to an integral that does not converge absolutely. For $a < 0$ the formula has $n = 0$ and is an
integral of $f$, called the fractional integral of order $-a$.

```lean
Jumufraktiv.caputoDeriv (a : ℝ) (f : ℝ → ℝ) (t : ℝ) : ℝ :=
  if a = ↑⌈a⌉₊ then iteratedDerivWithin ⌈a⌉₊ f (Set.Iic t) t
else
  (1 : ℝ) / Real.Gamma (↑⌈a⌉₊ - a) *
    ∫ (u : ℝ) in Set.Ioi (0 : ℝ), u ^ (↑⌈a⌉₊ - a - (1 : ℝ)) * iteratedDeriv ⌈a⌉₊ f (t - u)
```

### `Jumufraktiv.caputoDeriv_natCast_of_contDiffAt`
<!-- Jumufraktiv.caputoDeriv_natCast_of_contDiffAt | 6929461282407755977 | 12158136648350779918 -->

At a whole order $n$ the derivative is the ordinary $n$-th derivative of every function that has
$n$ continuous derivatives around $t$.

```lean
Jumufraktiv.caputoDeriv_natCast_of_contDiffAt {t : ℝ} {n : ℕ} {f : ℝ → ℝ} (hf : ContDiffAt ℝ (↑n) f t) :
  Jumufraktiv.caputoDeriv (↑n) f t = iteratedDeriv n f t
```

Rests on: `Jumufraktiv.caputoDeriv`

### `Jumufraktiv.caputoDeriv_const`
<!-- Jumufraktiv.caputoDeriv_const | 1299465193005047218 | 14323116612613888248 -->

The derivative of a constant function $c$ is 0 at every order $a > 0$.

```lean
Jumufraktiv.caputoDeriv_const {a t : ℝ} (ha : (0 : ℝ) < a) (c : ℝ) : Jumufraktiv.caputoDeriv a (fun x => c) t = (0 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`

### `Jumufraktiv.not_integrableOn_const`
<!-- Jumufraktiv.not_integrableOn_const | 3548763482 | 9110928788809591485 -->

The integral in the Riemann-Liouville derivative of a constant function $c \ne 0$,
$\int_0^\infty u^{\gamma-1}\, c\, du$, is infinite for every $\gamma$. The constant function
therefore has no Riemann-Liouville derivative with lower limit $-\infty$ at an order that is not
whole. Its Liouville-Caputo derivative is 0 at every order $a > 0$.

```lean
Jumufraktiv.not_integrableOn_const {c : ℝ} (hc : c ≠ (0 : ℝ)) (γ : ℝ) :
  ¬MeasureTheory.IntegrableOn (fun u => u ^ (γ - (1 : ℝ)) * c) (Set.Ioi (0 : ℝ)) MeasureTheory.volume
```

### `Jumufraktiv.integrableOn_iteratedDeriv_exp`
<!-- Jumufraktiv.integrableOn_iteratedDeriv_exp | 394714262 | 8920780026986710932 -->

The integral in the derivative of $t \mapsto e^{t\theta}$ is finite for $\theta \ge 0$ and every
whole $n > a \ge 0$.

```lean
Jumufraktiv.integrableOn_iteratedDeriv_exp {a t θ : ℝ} (ha : (0 : ℝ) ≤ a) (hθ : (0 : ℝ) ≤ θ) {n : ℕ} (hn : a < ↑n) :
  MeasureTheory.IntegrableOn (fun u => u ^ (↑n - a - (1 : ℝ)) * iteratedDeriv n (fun s => Real.exp (s * θ)) (t - u))
    (Set.Ioi (0 : ℝ)) MeasureTheory.volume
```

### `Jumufraktiv.caputoDeriv_exp`
<!-- Jumufraktiv.caputoDeriv_exp | 18191574711502857460 | 10062389763683528326 -->

The function $t \mapsto e^{t\theta}$ with $\theta \ge 0$ is an eigenfunction of the derivative:
$D^a e^{t\theta} = \theta^a e^{t\theta}$ for every real $a \ge 0$. At $\theta = 0$ the function is
the constant 1, and both sides are 0 for $a > 0$ and 1 for $a = 0$.

```lean
Jumufraktiv.caputoDeriv_exp {a t θ : ℝ} (ha : (0 : ℝ) ≤ a) (hθ : (0 : ℝ) ≤ θ) :
  Jumufraktiv.caputoDeriv a (fun s => Real.exp (s * θ)) t = θ ^ a * Real.exp (t * θ)
```

Rests on: `Jumufraktiv.caputoDeriv`

Proof uses: `Jumufraktiv.caputoDeriv_const`, `Jumufraktiv.caputoDeriv_natCast_of_contDiffAt`

## Jumufraktiv.Mgf

### `Jumufraktiv.priorMgf`
<!-- Jumufraktiv.priorMgf | 5987752053065579724 | 4699130174556246217 -->

The moment-generating function of the prior, $M(t) = \int e^{t\theta}\, \mu(d\theta)$. Lean
gives it the value 0 where the integral is infinite.

```lean
Jumufraktiv.priorMgf (μ : MeasureTheory.Measure ℝ) (t : ℝ) : ℝ :=
  ∫ (θ : ℝ), Real.exp (t * θ) ∂μ
```

### `Jumufraktiv.integrable_rpow_mul_exp`
<!-- Jumufraktiv.integrable_rpow_mul_exp | 2694638728 | 11100173707961504370 -->

Let the prior have only positive values, and let its moment-generating function $M$ be finite at
$t_0$. Then $\int \theta^a e^{t\theta}\, \mu(d\theta)$ is finite for every $t < t_0$ and every real
$a \ge 0$. Only at the last point where $M$ is finite can this integral be infinite.

```lean
Jumufraktiv.integrable_rpow_mul_exp {μ : MeasureTheory.Measure ℝ} {a t t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (ht : t < t₀) (ha : (0 : ℝ) ≤ a) :
  MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (t * θ)) μ
```

### `Jumufraktiv.integrable_rpow_of_le`
<!-- Jumufraktiv.integrable_rpow_of_le | 164589449 | 5680923818983167912 -->

If the integrals of $e^{t\theta}$ and $\theta^{a'} e^{t\theta}$ over a prior with only positive
values are finite, then so is the integral of $\theta^a e^{t\theta}$ for every real $0 \le a \le
a'$. The orders $a \ge 0$ with a finite integral at $t$ therefore form an interval that starts at 0.
At $t = 0$ these integrals are the moments of the prior.

```lean
Jumufraktiv.integrable_rpow_of_le {μ : MeasureTheory.Measure ℝ} {a t : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) μ) {a' : ℝ}
  (hmom : MeasureTheory.Integrable (fun θ => θ ^ a' * Real.exp (t * θ)) μ) (ha : (0 : ℝ) ≤ a) (haa' : a ≤ a') :
  MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (t * θ)) μ
```

### `Jumufraktiv.caputoDeriv_natCast_priorMgf`
<!-- Jumufraktiv.caputoDeriv_natCast_priorMgf | 6584754149648218762 | 4750305378190834925 -->

Let the prior have only positive values. Below a point $t_0$ where $M$ is finite, the derivative
of whole order $n$ from the left is the ordinary $n$-th derivative of $M$.

```lean
Jumufraktiv.caputoDeriv_natCast_priorMgf {μ : MeasureTheory.Measure ℝ} {t t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (ht : t < t₀) (n : ℕ) :
  Jumufraktiv.caputoDeriv (↑n) (Jumufraktiv.priorMgf μ) t = iteratedDeriv n (Jumufraktiv.priorMgf μ) t
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.caputoDeriv_natCast_of_contDiffAt`

### `Jumufraktiv.differentiableWithinAt_iteratedDerivWithin_priorMgf_iff`
<!-- Jumufraktiv.differentiableWithinAt_iteratedDerivWithin_priorMgf_iff | 13816844848854224256 | 1681758956247608331 -->

Let the prior have only positive values, and let $M$ be finite at $t$. The $n$-th derivative of
$M$ on $(-\infty, t]$ has a derivative from the left at $t$ exactly when $\int \theta^{n+1}
e^{t\theta}\, \mu(d\theta)$ is finite. At $t = 0$ the derivative of order $n + 1$ therefore exists
exactly when the prior has a finite moment of order $n + 1$. If a derivative of lower order does not
exist at $t$, Lean gives it the value 0, and the statement still holds.

```lean
Jumufraktiv.differentiableWithinAt_iteratedDerivWithin_priorMgf_iff {μ : MeasureTheory.Measure ℝ} {t : ℝ}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hint : MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) μ) (n : ℕ) :
  DifferentiableWithinAt ℝ (iteratedDerivWithin n (Jumufraktiv.priorMgf μ) (Set.Iic t)) (Set.Iic t) t ↔
    MeasureTheory.Integrable (fun θ => θ ^ (n + (1 : ℕ)) * Real.exp (t * θ)) μ
```

Rests on: `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integrable_rpow_mul_exp`, `Jumufraktiv.integrable_rpow_of_le`

### `Jumufraktiv.integrableOn_iteratedDeriv_priorMgf_iff`
<!-- Jumufraktiv.integrableOn_iteratedDeriv_priorMgf_iff | 6084836526683698830 | 15322842151922873533 -->

The integral in the derivative of order $a$ of the moment-generating function. Let the prior
have only positive values, let $\int e^{t_0\theta}\, \mu(d\theta)$ be finite, and let $n > a$ be a
whole number. For $t \le t_0$ the integral $\int_0^\infty u^{n-a-1}\, M^{(n)}(t - u)\, du$ is finite
exactly when $\int \theta^a e^{t\theta}\, \mu(d\theta)$ is finite. The case $n = 0$ and $a < 0$ is
the integral of $M$ itself in the Riemann-Liouville derivative. It needs a finite integral of a
negative power of $\theta$, which depends on the mass of the prior close to 0.

```lean
Jumufraktiv.integrableOn_iteratedDeriv_priorMgf_iff {μ : MeasureTheory.Measure ℝ} {a t t₀ : ℝ}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (ht : t ≤ t₀)
  {n : ℕ} (hn : a < ↑n) :
  MeasureTheory.IntegrableOn (fun u => u ^ (↑n - a - (1 : ℝ)) * iteratedDeriv n (Jumufraktiv.priorMgf μ) (t - u))
      (Set.Ioi (0 : ℝ)) MeasureTheory.volume ↔
    MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (t * θ)) μ
```

Rests on: `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integrable_rpow_mul_exp`

### `Jumufraktiv.integral_iteratedDeriv_priorMgf`
<!-- Jumufraktiv.integral_iteratedDeriv_priorMgf | 14481625640454778514 | 12142826646649070017 -->

The formula for the derivative of order $a$ with any whole $n > a$. Let the prior have only
positive values, and let the integrals of $e^{t_0\theta}$ and of $\theta^a e^{t\theta}$ over it be
finite, with $t \le t_0$. Then
$\frac{1}{\Gamma(n-a)} \int_0^\infty u^{n-a-1}\, M^{(n)}(t - u)\, du
= \int \theta^a e^{t\theta}\, \mu(d\theta)$. This covers a whole $a$ with $n = a + 1$.

```lean
Jumufraktiv.integral_iteratedDeriv_priorMgf {μ : MeasureTheory.Measure ℝ} {a t t₀ : ℝ}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (ht : t ≤ t₀)
  (hmom : MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (t * θ)) μ) {n : ℕ} (hn : a < ↑n) :
  (1 : ℝ) / Real.Gamma (↑n - a) *
      ∫ (u : ℝ) in Set.Ioi (0 : ℝ), u ^ (↑n - a - (1 : ℝ)) * iteratedDeriv n (Jumufraktiv.priorMgf μ) (t - u) =
    ∫ (θ : ℝ), θ ^ a * Real.exp (t * θ) ∂μ
```

Rests on: `Jumufraktiv.priorMgf`

### `Jumufraktiv.caputoDeriv_priorMgf`
<!-- Jumufraktiv.caputoDeriv_priorMgf | 4810353821273043577 | 739353855499226146 -->

The derivative of every real order $a$ of the moment-generating function is $D^a M(t) = \int
\theta^a e^{t\theta}\, \mu(d\theta)$, at every $t$ where $M$ is finite. The prior has only positive
values and may be improper. At a whole order the derivative is taken from the left, and it is the
ordinary one below the last point where $M$ is finite. For $a \ge 0$ the integral can be infinite
only at that last point. The derivative then does not exist, and Lean gives both sides the value 0.
For $a < 0$ the left side is a fractional integral of $M$, and the formula gives negative moments.
It has the value 0 in Lean where such a moment is infinite, which depends on the mass of the prior
close to 0.

```lean
Jumufraktiv.caputoDeriv_priorMgf {μ : MeasureTheory.Measure ℝ} {t : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) μ) (a : ℝ) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) t = ∫ (θ : ℝ), θ ^ a * Real.exp (t * θ) ∂μ
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integrableOn_iteratedDeriv_priorMgf_iff`, `Jumufraktiv.integrable_rpow_mul_exp`, `Jumufraktiv.integrable_rpow_of_le`, `Jumufraktiv.integral_iteratedDeriv_priorMgf`

### `Jumufraktiv.integrable_exp_of_nonpos`
<!-- Jumufraktiv.integrable_exp_of_nonpos | 2529703355 | 5494173125273120822 -->

A prior of finite mass on positive values, such as a probability distribution, has a finite
moment-generating function at every $t \le 0$.

```lean
Jumufraktiv.integrable_exp_of_nonpos {μ : MeasureTheory.Measure ℝ} {t : ℝ} [MeasureTheory.IsFiniteMeasure μ]
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (ht : t ≤ (0 : ℝ)) : MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) μ
```

### `Jumufraktiv.caputoDeriv_priorMgf_pos_iff`
<!-- Jumufraktiv.caputoDeriv_priorMgf_pos_iff | 993368656864419763 | 8642647751387310822 -->

The derivatives of $M$ are positive. Let the prior have only positive values and not be the zero
measure, and let $M$ be finite at $t$. Then $D^a M(t) > 0$ exactly when
$\int \theta^a e^{t\theta}\, \mu(d\theta)$ is finite. By `integrable_rpow_mul_exp` this holds for
$a \ge 0$ at every $t$ below the last point where $M$ is finite. Otherwise Lean gives $D^a M(t)$ the
value 0.

```lean
Jumufraktiv.caputoDeriv_priorMgf_pos_iff {μ : MeasureTheory.Measure ℝ} {t : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hμ : μ ≠ (0 : MeasureTheory.Measure ℝ)) (hint : MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) μ) (a : ℝ) :
  (0 : ℝ) < Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) t ↔
    MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (t * θ)) μ
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`

## Jumufraktiv.Evidence

### `Jumufraktiv.kernel`
<!-- Jumufraktiv.kernel | 16291662809834261767 | 7862446121031064403 -->

The likelihood of the parameter $\theta > 0$ for one observation, $c\, \theta^a e^{-b\theta}$.
The numbers $c$, $a$ and $b$ depend on the observation.

```lean
Jumufraktiv.kernel (c a b θ : ℝ) : ℝ :=
  c * θ ^ a * Real.exp (-b * θ)
```

### `Jumufraktiv.prod_kernel`
<!-- Jumufraktiv.prod_kernel | 8345251746814210432 | 10652800441933250667 -->

The likelihood of several observations is the product of theirs. For $\theta > 0$ it has the
same form, with the product of the $c_i$, the sum of the $a_i$ and the sum of the $b_i$.

```lean
Jumufraktiv.prod_kernel.{u_1} {ι : Type u_1} (s : Finset ι) (c a b : ι → ℝ) {θ : ℝ} (hθ : (0 : ℝ) < θ) :
  ∏ i ∈ s, Jumufraktiv.kernel (c i) (a i) (b i) θ = Jumufraktiv.kernel (∏ i ∈ s, c i) (∑ i ∈ s, a i) (∑ i ∈ s, b i) θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_kernel`
<!-- Jumufraktiv.integral_kernel | 8971357953793369887 | 8074041699708514918 -->

The evidence of the likelihood $c\, \theta^a e^{-b\theta}$ is $\int c\, \theta^a e^{-b\theta}\,
\mu(d\theta) = c\, D^a M(-b)$ for every real $a$. The prior has only positive values and may be
improper, and its moment-generating function $M$ is finite at $-b$. If the evidence is infinite,
Lean gives both sides the value 0.

```lean
Jumufraktiv.integral_kernel {μ : MeasureTheory.Measure ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (c a : ℝ) {b : ℝ}
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ) :
  ∫ (θ : ℝ), Jumufraktiv.kernel c a b θ ∂μ = c * Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.integral_prod_kernel`
<!-- Jumufraktiv.integral_prod_kernel | 2867649011599078361 | 3717588275957230095 -->

The evidence of several observations that share one parameter,
$\int \prod_i c_i\, \theta^{a_i} e^{-b_i\theta}\, \mu(d\theta)
= \big(\prod_i c_i\big)\, D^A M\big(-\sum_i b_i\big)$ with the order $A = \sum_i a_i$. The
prior has only positive values, and its moment-generating function is finite at $-\sum_i b_i$.

```lean
Jumufraktiv.integral_prod_kernel.{u_1} {μ : MeasureTheory.Measure ℝ} {ι : Type u_1} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (s : Finset ι) (c a b : ι → ℝ) (hint : MeasureTheory.Integrable (fun θ => Real.exp ((-∑ i ∈ s, b i) * θ)) μ) :
  ∫ (θ : ℝ), ∏ i ∈ s, Jumufraktiv.kernel (c i) (a i) (b i) θ ∂μ =
    (∏ i ∈ s, c i) * Jumufraktiv.caputoDeriv (∑ i ∈ s, a i) (Jumufraktiv.priorMgf μ) (-∑ i ∈ s, b i)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.prod_kernel`

### `Jumufraktiv.poisson_eq_kernel`
<!-- Jumufraktiv.poisson_eq_kernel | 2393760020517205470 | 17693725047858082455 -->

The probability of the count $y$ under a Poisson distribution with mean $E\theta$, where $E$ is
the exposure, is the likelihood above with $c = E^y / y!$, $a = y$ and $b = E$.

```lean
Jumufraktiv.poisson_eq_kernel (E : NNReal) (y : ℕ) (θ : NNReal) :
  (ProbabilityTheory.poissonMeasure (E * θ)).real {y} = Jumufraktiv.kernel (↑E ^ y / ↑y.factorial) ↑y ↑E ↑θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_prod_poisson`
<!-- Jumufraktiv.integral_prod_poisson | 16950698686228351791 | 12858732523847310938 -->

The evidence of independent Poisson counts $y_i$ with means $E_i\theta$ is
$\big(\prod_i E_i^{y_i} / y_i!\big)\, M^{(A)}\big(-\sum_i E_i\big)$ with the whole order
$A = \sum_i y_i$. The prior has only positive values, and its moment-generating function is finite
at $-\sum_i E_i$. A prior of finite mass always meets the second condition.

```lean
Jumufraktiv.integral_prod_poisson.{u_1} {μ : MeasureTheory.Measure ℝ} {ι : Type u_1} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (s : Finset ι) (E : ι → NNReal) (y : ι → ℕ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp ((-∑ i ∈ s, ↑(E i)) * θ)) μ) :
  ∫ (θ : ℝ), ∏ i ∈ s, (ProbabilityTheory.poissonMeasure (E i * θ.toNNReal)).real {y i} ∂μ =
    (∏ i ∈ s, ↑(E i) ^ y i / ↑(y i).factorial) *
      Jumufraktiv.caputoDeriv (∑ i ∈ s, ↑(y i)) (Jumufraktiv.priorMgf μ) (-∑ i ∈ s, ↑(E i))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.poisson_eq_kernel`, `Jumufraktiv.prod_kernel`

### `Jumufraktiv.gammaPDFReal_eq_kernel`
<!-- Jumufraktiv.gammaPDFReal_eq_kernel | 12297512009397749551 | 7124761602150500487 -->

The density of the gamma distribution with the known shape $\alpha$ and the rate $\theta$ at
$y \ge 0$ is the likelihood above with $c = y^{\alpha-1} / \Gamma(\alpha)$, $a = \alpha$ and
$b = y$. For $\alpha < 1$ the density is infinite at $y = 0$, where Lean gives it the value 0. The
package requires $y > 0$.

```lean
Jumufraktiv.gammaPDFReal_eq_kernel (α θ : ℝ) {y : ℝ} (hy : (0 : ℝ) ≤ y) :
  ProbabilityTheory.gammaPDFReal α θ y = Jumufraktiv.kernel (y ^ (α - (1 : ℝ)) / Real.Gamma α) α y θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_prod_gammaPDFReal`
<!-- Jumufraktiv.integral_prod_gammaPDFReal | 6948336724203820078 | 2931863046681696798 -->

The evidence of independent observations $y_i > 0$ from gamma distributions with known shapes
$\alpha_i$ and the unknown rate $\theta$ is
$\Big(\prod_i \frac{y_i^{\alpha_i-1}}{\Gamma(\alpha_i)}\Big)\, D^A M\big(-\sum_i y_i\big)$ with the
order $A = \sum_i \alpha_i$, which need not be whole. The prior has only positive values, and its
moment-generating function is finite at $-\sum_i y_i$.

```lean
Jumufraktiv.integral_prod_gammaPDFReal.{u_1} {μ : MeasureTheory.Measure ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (s : Finset ι) (α y : ι → ℝ) (hy : ∀ i ∈ s, (0 : ℝ) < y i)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp ((-∑ i ∈ s, y i) * θ)) μ) :
  ∫ (θ : ℝ), ∏ i ∈ s, ProbabilityTheory.gammaPDFReal (α i) θ (y i) ∂μ =
    (∏ i ∈ s, y i ^ (α i - (1 : ℝ)) / Real.Gamma (α i)) *
      Jumufraktiv.caputoDeriv (∑ i ∈ s, α i) (Jumufraktiv.priorMgf μ) (-∑ i ∈ s, y i)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.gammaPDFReal_eq_kernel`, `Jumufraktiv.integral_kernel`, `Jumufraktiv.prod_kernel`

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

### `Jumufraktiv.integrable_posterior_iff`
<!-- Jumufraktiv.integrable_posterior_iff | 18248209680253074704 | 3368594012496507737 -->

Let the likelihood be nonnegative and the evidence finite and not 0. A function $f$ has a finite
integral over the posterior exactly when $f L$ has a finite integral over the prior.

```lean
Jumufraktiv.integrable_posterior_iff {μ : MeasureTheory.Measure ℝ} {L : ℝ → ℝ} (hL : (0 : ℝ → ℝ) ≤ᵐ[μ] L)
  (hne : ∫ (θ : ℝ), L θ ∂μ ≠ (0 : ℝ)) (f : ℝ → ℝ) :
  MeasureTheory.Integrable f (Jumufraktiv.posterior μ L) ↔ MeasureTheory.Integrable (fun θ => f θ * L θ) μ
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.integrable_kernel`
<!-- Jumufraktiv.integrable_kernel | 8887694268508929433 | 15649737714653086652 -->

The evidence $\int c\, \theta^a e^{-b\theta}\, \mu(d\theta)$ with a real $a \ge 0$ is finite if
the moment-generating function of the prior is finite at some $t_0 > -b$. The prior has only
positive values.

```lean
Jumufraktiv.integrable_kernel {μ : MeasureTheory.Measure ℝ} {a b t₀ : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) μ) (c : ℝ) (ha : (0 : ℝ) ≤ a) (hb : -b < t₀) :
  MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integrable_rpow_mul_exp`

### `Jumufraktiv.integral_kernel_pos_iff`
<!-- Jumufraktiv.integral_kernel_pos_iff | 2135481006256931808 | 8504315592130486241 -->

The evidence $\int c\, \theta^a e^{-b\theta}\, \mu(d\theta)$ is positive exactly when it is
finite. The prior has no negative values and gives positive mass to the positive numbers, and it may
have mass at 0. The number $c$ is positive, and $a$ and $b$ are any real numbers. If the evidence is
infinite, Lean gives the integral the value 0. For $a < 0$ Lean gives the likelihood at $\theta = 0$
the value 0, so the result has its usual meaning for a prior without mass at 0.

```lean
Jumufraktiv.integral_kernel_pos_iff {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} (hnonneg : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) ≤ θ)
  (hμ : μ (Set.Ioi (0 : ℝ)) ≠ (0 : ENNReal)) (hc : (0 : ℝ) < c) :
  (0 : ℝ) < ∫ (θ : ℝ), Jumufraktiv.kernel c a b θ ∂μ ↔ MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_kernel_dirac_zero`
<!-- Jumufraktiv.integral_kernel_dirac_zero | 523237345300780255 | 5191422014572655498 -->

A prior with all of its mass at 0 gives the evidence 0 for every order $a \ne 0$. For an order
$a > 0$ a prior without negative values has a positive evidence only if it gives mass to positive
numbers. The order 0 is different, because $\theta^0 = 1$ at $\theta = 0$. For $a < 0$ the
likelihood is infinite at $\theta = 0$, where Lean gives $\theta^a$ the value 0.

```lean
Jumufraktiv.integral_kernel_dirac_zero {a : ℝ} (c : ℝ) (ha : a ≠ (0 : ℝ)) (b : ℝ) :
  ∫ (θ : ℝ), Jumufraktiv.kernel c a b θ ∂MeasureTheory.Measure.dirac (0 : ℝ) = (0 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.isProbabilityMeasure_posterior_kernel_iff`
<!-- Jumufraktiv.isProbabilityMeasure_posterior_kernel_iff | 2177065558431023502 | 8789313800040274786 -->

The posterior under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ is a probability
distribution exactly when the evidence $\int c\, \theta^a e^{-b\theta}\, \mu(d\theta)$ is finite.
The prior has no negative values, gives positive mass to the positive numbers, and may be improper.
The result `integrable_kernel` gives a condition for a finite evidence. If the evidence is infinite,
the posterior in Lean is the zero measure. For $a < 0$ the result has its usual meaning for a prior
without mass at 0.

```lean
Jumufraktiv.isProbabilityMeasure_posterior_kernel_iff {μ : MeasureTheory.Measure ℝ} {a b c : ℝ}
  (hnonneg : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) ≤ θ) (hμ : μ (Set.Ioi (0 : ℝ)) ≠ (0 : ENNReal)) (hc : (0 : ℝ) < c) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b)) ↔
    MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_pos_iff`, `Jumufraktiv.isProbabilityMeasure_posterior`

### `Jumufraktiv.priorMgf_posterior`
<!-- Jumufraktiv.priorMgf_posterior | 8618183236949375673 | 8268543783626486541 -->

The moment-generating function of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$ and a real $a$ is $D^a M(r - b) / D^a M(-b)$ at $r$. The prior has only positive
values, and its moment-generating function $M$ is finite at $-b$ and at $r - b$. The denominator is
the evidence divided by $c$. It is positive when the evidence is finite and the prior is not the
zero measure. Lean gives an infinite integral the value 0, so the formula describes the posterior
only when $D^a M(-b)$ is not 0.

```lean
Jumufraktiv.priorMgf_posterior {μ : MeasureTheory.Measure ℝ} {b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hc : (0 : ℝ) < c) (a : ℝ) {r : ℝ} (hb : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)
  (hr : MeasureTheory.Integrable (fun θ => Real.exp ((r - b) * θ)) μ) :
  Jumufraktiv.priorMgf (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b)) r =
    Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (r - b) / Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.integral_posterior`

### `Jumufraktiv.integral_rpow_posterior`
<!-- Jumufraktiv.integral_rpow_posterior | 17543659868796257201 | 9335761166748203452 -->

The moment of real order $q$ of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$
with $c > 0$ and a real $a$ is $\int \theta^q\, \mathrm{post}(d\theta) = D^{a+q} M(-b) / D^a M(-b)$
for every real $q$, which may be negative. The prior has only positive values, and its
moment-generating function $M$ is finite at $-b$. This includes $b = 0$ under a heavy-tailed prior,
where a moment can be infinite. Lean gives an infinite integral the value 0. The denominator is the
evidence divided by $c$. It is positive when the evidence is finite and the prior is not the zero
measure.

```lean
Jumufraktiv.integral_rpow_posterior {μ : MeasureTheory.Measure ℝ} {b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hc : (0 : ℝ) < c) (a q : ℝ) (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ) :
  ∫ (θ : ℝ), θ ^ q ∂Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b) =
    Jumufraktiv.caputoDeriv (a + q) (Jumufraktiv.priorMgf μ) (-b) /
      Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.integral_posterior`

### `Jumufraktiv.integrable_rpow_posterior_iff`
<!-- Jumufraktiv.integrable_rpow_posterior_iff | 17163672200200688893 | 423658702525352183 -->

Let the evidence of the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ be finite, for a
prior with only positive values. The moment of real order $q$ of the posterior is finite exactly
when $\int \theta^{a+q} e^{-b\theta}\, \mu(d\theta)$ is finite. At $b = 0$ this is the moment of
order $a + q$ of the prior.

```lean
Jumufraktiv.integrable_rpow_posterior_iff {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hc : (0 : ℝ) < c) (hev : MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ) (q : ℝ) :
  MeasureTheory.Integrable (fun θ => θ ^ q) (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b)) ↔
    MeasureTheory.Integrable (fun θ => θ ^ (a + q) * Real.exp (-b * θ)) μ
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.integrable_posterior_iff`, `Jumufraktiv.integral_kernel_pos_iff`

### `Jumufraktiv.posterior_prod_poisson`
<!-- Jumufraktiv.posterior_prod_poisson | 2750766879151754696 | 15046234889622516061 -->

The posterior given Poisson counts $y_i$ with means $E_i\theta$ is the posterior under the
likelihood $c\, \theta^a e^{-b\theta}$ with $c = \prod_i E_i^{y_i} / y_i!$, $a = \sum_i y_i$ and
$b = \sum_i E_i$. The prior has only positive values.

```lean
Jumufraktiv.posterior_prod_poisson.{u_1} {μ : MeasureTheory.Measure ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (s : Finset ι) (E : ι → NNReal) (y : ι → ℕ) :
  (Jumufraktiv.posterior μ fun θ => ∏ i ∈ s, (ProbabilityTheory.poissonMeasure (E i * θ.toNNReal)).real {y i}) =
    Jumufraktiv.posterior μ
      (Jumufraktiv.kernel (∏ i ∈ s, ↑(E i) ^ y i / ↑(y i).factorial) (∑ i ∈ s, ↑(y i)) (∑ i ∈ s, ↑(E i)))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.poisson_eq_kernel`, `Jumufraktiv.prod_kernel`

### `Jumufraktiv.posterior_prod_gammaPDFReal`
<!-- Jumufraktiv.posterior_prod_gammaPDFReal | 12728414883539624202 | 4895112921698058669 -->

The posterior given observations $y_i > 0$ from gamma distributions with known shapes
$\alpha_i$ and the unknown rate $\theta$ is the posterior under the likelihood
$c\, \theta^a e^{-b\theta}$ with $c = \prod_i y_i^{\alpha_i-1} / \Gamma(\alpha_i)$,
$a = \sum_i \alpha_i$ and $b = \sum_i y_i$. The prior has only positive values.

```lean
Jumufraktiv.posterior_prod_gammaPDFReal.{u_1} {μ : MeasureTheory.Measure ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (s : Finset ι) (α y : ι → ℝ) (hy : ∀ i ∈ s, (0 : ℝ) < y i) :
  (Jumufraktiv.posterior μ fun θ => ∏ i ∈ s, ProbabilityTheory.gammaPDFReal (α i) θ (y i)) =
    Jumufraktiv.posterior μ
      (Jumufraktiv.kernel (∏ i ∈ s, y i ^ (α i - (1 : ℝ)) / Real.Gamma (α i)) (∑ i ∈ s, α i) (∑ i ∈ s, y i))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.gammaPDFReal_eq_kernel`, `Jumufraktiv.prod_kernel`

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
<!-- Jumufraktiv.integral_pi_prod_kernel | 8731295166734186257 | 18203451552575543967 -->

The evidence of observations in groups with independent priors. Observation $i$ has the
likelihood $c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}$ with real $a_i$ and $b_i$. For each
group $j$ let $c_j$ be the product of the $c_i$ over its observations, and $A_j$ and $B_j$ the
sums of the $a_i$ and $b_i$. Then $\int \prod_i c_i\, \theta_{g(i)}^{a_i} e^{-b_i\theta_{g(i)}}\,
\mu(d\theta) = \prod_j c_j\, D^{A_j} M_j(-B_j)$, where $M_j$ is the moment-generating function of
the prior of group $j$. Each prior is $\sigma$-finite, has only positive values, and may be
improper. For a group with $A_j \ne 0$, $M_j$ is finite at $-B_j$. A group of order 0 has no such
condition. If an integral of a group is infinite, Lean gives it and the left side the value 0, and
the formula says nothing about the evidence.

```lean
Jumufraktiv.integral_pi_prod_kernel.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype G] [DecidableEq G]
  {μ : G → MeasureTheory.Measure ℝ} [∀ (j : G), MeasureTheory.SigmaFinite (μ j)]
  (hpos : ∀ (j : G), ∀ᵐ (θ : ℝ) ∂μ j, (0 : ℝ) < θ) (s : Finset ι) (g : ι → G) (c a b : ι → ℝ)
  (h :
    ∀ (j : G),
      ∑ i ∈ s with g i = j, a i ≠ (0 : ℝ) →
        MeasureTheory.Integrable (fun θ => Real.exp ((-∑ i ∈ s with g i = j, b i) * θ)) (μ j)) :
  ∫ (θ : G → ℝ), ∏ i ∈ s, Jumufraktiv.kernel (c i) (a i) (b i) (θ (g i)) ∂MeasureTheory.Measure.pi μ =
    ∏ j,
      (∏ i ∈ s with g i = j, c i) *
        Jumufraktiv.caputoDeriv (∑ i ∈ s with g i = j, a i) (Jumufraktiv.priorMgf (μ j)) (-∑ i ∈ s with g i = j, b i)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.integral_pi_prod_comp`, `Jumufraktiv.prod_kernel`

### `Jumufraktiv.group_factor_eq_one`
<!-- Jumufraktiv.group_factor_eq_one | 3733948926522117411 | 10956994427786075983 -->

A group without observations has the factor 1 when its prior is a probability distribution. Its
order is 0, and its factor is $M(0) = 1$.

```lean
Jumufraktiv.group_factor_eq_one.{u_1, u_2} {ν : MeasureTheory.Measure ℝ} {ι : Type u_1} {G : Type u_2} [DecidableEq G]
  [MeasureTheory.IsProbabilityMeasure ν] (s : Finset ι) (g : ι → G) (c a b : ι → ℝ) {j : G} (hj : ∀ i ∈ s, g i ≠ j) :
  (∏ i ∈ s with g i = j, c i) *
      Jumufraktiv.caputoDeriv (∑ i ∈ s with g i = j, a i) (Jumufraktiv.priorMgf ν) (-∑ i ∈ s with g i = j, b i) =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

### `Jumufraktiv.integral_pi_poisson_regression`
<!-- Jumufraktiv.integral_pi_poisson_regression | 11611089983898651589 | 13530781093016286297 -->

The evidence of a Poisson regression with groups. The counts $y_i$ are independent with means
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

```lean
Jumufraktiv.integral_pi_poisson_regression.{u_1, u_2, u_3} {ι : Type u_1} {G : Type u_2} {κ : Type u_3} [Fintype G]
  [DecidableEq G] [Fintype κ] {μ : G → MeasureTheory.Measure ℝ} [∀ (j : G), MeasureTheory.SigmaFinite (μ j)]
  (hpos : ∀ (j : G), ∀ᵐ (θ : ℝ) ∂μ j, (0 : ℝ) < θ) (s : Finset ι) (g : ι → G) (E : ι → NNReal) (x : ι → κ → ℝ)
  (β : κ → ℝ) (y : ι → ℕ)
  (h :
    ∀ (j : G),
      ∑ i ∈ s with g i = j, y i ≠ (0 : ℕ) →
        MeasureTheory.Integrable (fun θ => Real.exp ((-∑ i ∈ s with g i = j, ↑(E i) * Real.exp (x i ⬝ᵥ β)) * θ))
          (μ j)) :
  ∫ (θ : G → ℝ),
      ∏ i ∈ s,
        (ProbabilityTheory.poissonMeasure (E i * (Real.exp (x i ⬝ᵥ β)).toNNReal * (θ (g i)).toNNReal)).real
          {y i} ∂MeasureTheory.Measure.pi μ =
    ∏ j,
      (∏ i ∈ s with g i = j, (↑(E i) * Real.exp (x i ⬝ᵥ β)) ^ y i / ↑(y i).factorial) *
        Jumufraktiv.caputoDeriv (∑ i ∈ s with g i = j, ↑(y i)) (Jumufraktiv.priorMgf (μ j))
          (-∑ i ∈ s with g i = j, ↑(E i) * Real.exp (x i ⬝ᵥ β))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.integral_pi_prod_comp`, `Jumufraktiv.poisson_eq_kernel`, `Jumufraktiv.prod_kernel`

## Jumufraktiv.Priors.Gamma

### `Jumufraktiv.caputoDeriv_gammaMeasure`
<!-- Jumufraktiv.caputoDeriv_gammaMeasure | 12960014266424400094 | 5303274602755221292 -->

The derivative of real order $a > -\alpha$ of the moment-generating function of the gamma prior
with shape $\alpha > 0$ and rate $\beta > 0$ is, at every $t < \beta$, $D^a M(t) =
\frac{\Gamma(\alpha + a)}{\Gamma(\alpha)}\, \frac{\beta^\alpha}{(\beta - t)^{\alpha + a}}$.

```lean
Jumufraktiv.caputoDeriv_gammaMeasure {α β t : ℝ} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β) {a : ℝ} (ha : (0 : ℝ) < α + a)
  (ht : t < β) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (ProbabilityTheory.gammaMeasure α β)) t =
    Real.Gamma (α + a) / Real.Gamma α * (β ^ α / (β - t) ^ (α + a))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.priorMgf_gammaMeasure`
<!-- Jumufraktiv.priorMgf_gammaMeasure | 495485314954738184 | 12262433173911896688 -->

The moment-generating function of the gamma prior with shape $\alpha > 0$ and rate $\beta > 0$
is $M(t) = \big(\beta / (\beta - t)\big)^\alpha$ at every $t < \beta$.

```lean
Jumufraktiv.priorMgf_gammaMeasure {α β t : ℝ} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β) (ht : t < β) :
  Jumufraktiv.priorMgf (ProbabilityTheory.gammaMeasure α β) t = (β / (β - t)) ^ α
```

Rests on: `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.caputoDeriv_gammaMeasure`

### `Jumufraktiv.integrableOn_priorMgf_gammaMeasure_iff`
<!-- Jumufraktiv.integrableOn_priorMgf_gammaMeasure_iff | 13338117888886650456 | 7299627557758703651 -->

The integral in the Riemann-Liouville derivative with the weight $u^{\gamma-1}$, $\gamma > 0$,
is infinite for a gamma prior with a small shape. For shape $\alpha > 0$, rate $\beta > 0$ and
$t < \beta$, the integral $\int_0^\infty u^{\gamma-1}\, M(t - u)\, du$ is finite exactly when
$\gamma < \alpha$. The Liouville-Caputo derivative has no such condition on the shape.

```lean
Jumufraktiv.integrableOn_priorMgf_gammaMeasure_iff {α β t : ℝ} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β) (ht : t < β)
  {γ : ℝ} (hγ : (0 : ℝ) < γ) :
  MeasureTheory.IntegrableOn
      (fun u => u ^ (γ - (1 : ℝ)) * Jumufraktiv.priorMgf (ProbabilityTheory.gammaMeasure α β) (t - u)) (Set.Ioi (0 : ℝ))
      MeasureTheory.volume ↔
    γ < α
```

Rests on: `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integrableOn_iteratedDeriv_priorMgf_iff`, `Jumufraktiv.priorMgf_gammaMeasure`

### `Jumufraktiv.integral_prod_poisson_gammaMeasure`
<!-- Jumufraktiv.integral_prod_poisson_gammaMeasure | 1142902030 | 14408928156788163810 -->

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
      (Real.Gamma (α + ∑ i ∈ s, ↑(y i)) / Real.Gamma α * (β ^ α / (β + ∑ i ∈ s, ↑(E i)) ^ (α + ∑ i ∈ s, ↑(y i))))
```

Proof uses: `Jumufraktiv.caputoDeriv_gammaMeasure`, `Jumufraktiv.integral_prod_poisson`

### `Jumufraktiv.posterior_gammaMeasure`
<!-- Jumufraktiv.posterior_gammaMeasure | 13683472785354362032 | 412291039366856041 -->

The posterior of a gamma prior is a gamma distribution. With shape $\alpha > 0$, rate
$\beta > 0$ and the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ and real $a > -\alpha$ and
$b > -\beta$, the posterior has the shape $\alpha + a$ and the rate $\beta + b$.

```lean
Jumufraktiv.posterior_gammaMeasure {α β : ℝ} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β) {a b c : ℝ} (hc : (0 : ℝ) < c)
  (ha : (0 : ℝ) < α + a) (hb : (0 : ℝ) < β + b) :
  Jumufraktiv.posterior (ProbabilityTheory.gammaMeasure α β) (Jumufraktiv.kernel c a b) =
    ProbabilityTheory.gammaMeasure (α + a) (β + b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`

### `Jumufraktiv.posterior_prod_poisson_gammaMeasure`
<!-- Jumufraktiv.posterior_prod_poisson_gammaMeasure | 10376493676616323690 | 8965855241227234252 -->

Under the gamma prior with shape $\alpha > 0$ and rate $\beta > 0$, the posterior given
independent Poisson counts $y_i$ with means $E_i\theta$ is the gamma distribution with shape
$\alpha + \sum_i y_i$ and rate $\beta + \sum_i E_i$. Each observation with a positive count has a
positive exposure. Otherwise the counts have probability 0 and there is no posterior.

```lean
Jumufraktiv.posterior_prod_poisson_gammaMeasure.{u_1} {α β : ℝ} {ι : Type u_1} (hα : (0 : ℝ) < α) (hβ : (0 : ℝ) < β)
  (s : Finset ι) (E : ι → NNReal) (y : ι → ℕ) (hE : ∀ i ∈ s, y i ≠ (0 : ℕ) → E i ≠ (0 : NNReal)) :
  (Jumufraktiv.posterior (ProbabilityTheory.gammaMeasure α β) fun θ =>
      ∏ i ∈ s, (ProbabilityTheory.poissonMeasure (E i * θ.toNNReal)).real {y i}) =
    ProbabilityTheory.gammaMeasure (α + ∑ i ∈ s, ↑(y i)) (β + ∑ i ∈ s, ↑(E i))
```

Rests on: `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.posterior_gammaMeasure`, `Jumufraktiv.posterior_prod_poisson`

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

### `Jumufraktiv.caputoDeriv_betaPrimeMeasure`
<!-- Jumufraktiv.caputoDeriv_betaPrimeMeasure | 17788175610648916711 | 15790841895277565730 -->

The derivative of real order $q > -a$ of the moment-generating function of the beta-prime prior
with shapes $a, b > 0$ and scale $s > 0$ is, at every $t < 0$, $D^q M(t)
= s^q\, \frac{\Gamma(a + b)\, \Gamma(a + q)}{\Gamma(a)\, \Gamma(b)}\, U(a + q,\, 1 + q - b,\, -st)$.

```lean
Jumufraktiv.caputoDeriv_betaPrimeMeasure {a b s t : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s)
  (ht : t < (0 : ℝ)) {q : ℝ} (hq : (0 : ℝ) < a + q) :
  Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure a b s)) t =
    s ^ q * (Real.Gamma (a + b) * Real.Gamma (a + q) / (Real.Gamma a * Real.Gamma b)) *
      Jumufraktiv.tricomiU (a + q) ((1 : ℝ) + q - b) (-s * t)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`, `Jumufraktiv.tricomiU`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integrable_exp_of_nonpos`, `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`

### `Jumufraktiv.integral_rpow_betaPrimeMeasure`
<!-- Jumufraktiv.integral_rpow_betaPrimeMeasure | 16992054203752441757 | 13799254912028535527 -->

The moment of real order $q$ of the beta-prime prior with shapes $a, b > 0$ and scale $s > 0$ is
$\int \theta^q\, \mu(d\theta) = s^q\, \frac{\Gamma(a + q)\, \Gamma(b - q)}{\Gamma(a)\, \Gamma(b)}$
for $-a < q < b$.

```lean
Jumufraktiv.integral_rpow_betaPrimeMeasure {a b s : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s) {q : ℝ}
  (hq : (0 : ℝ) < a + q) (hqb : q < b) :
  ∫ (θ : ℝ), θ ^ q ∂Jumufraktiv.betaPrimeMeasure a b s =
    s ^ q * (Real.Gamma (a + q) * Real.Gamma (b - q) / (Real.Gamma a * Real.Gamma b))
```

Rests on: `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`

### `Jumufraktiv.integrable_rpow_betaPrimeMeasure_iff`
<!-- Jumufraktiv.integrable_rpow_betaPrimeMeasure_iff | 16955413199855484457 | 7041886583600170449 -->

The moment of order $q > -a$ of the beta-prime prior with shapes $a, b > 0$ and scale $s > 0$ is
finite exactly when $q < b$.

```lean
Jumufraktiv.integrable_rpow_betaPrimeMeasure_iff {a b s : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s)
  {q : ℝ} (hq : (0 : ℝ) < a + q) :
  MeasureTheory.Integrable (fun θ => θ ^ q) (Jumufraktiv.betaPrimeMeasure a b s) ↔ q < b
```

Rests on: `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.integral_rpow_betaPrimeMeasure`

### `Jumufraktiv.caputoDeriv_betaPrimeMeasure_zero`
<!-- Jumufraktiv.caputoDeriv_betaPrimeMeasure_zero | 13347070104431753629 | 10909596267967895399 -->

The derivative of real order $-a < q < b$ of the moment-generating function of the beta-prime
prior with shapes $a, b > 0$ and scale $s > 0$ at the last point where it is finite is the moment
$D^q M(0) = s^q\, \frac{\Gamma(a + q)\, \Gamma(b - q)}{\Gamma(a)\, \Gamma(b)}$.

```lean
Jumufraktiv.caputoDeriv_betaPrimeMeasure_zero {a b s : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s)
  {q : ℝ} (hq : (0 : ℝ) < a + q) (hqb : q < b) :
  Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure a b s)) (0 : ℝ) =
    s ^ q * (Real.Gamma (a + q) * Real.Gamma (b - q) / (Real.Gamma a * Real.Gamma b))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integral_rpow_betaPrimeMeasure`, `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`

## Jumufraktiv.Examples.Core

### `Jumufraktiv.Example.flat`
<!-- Jumufraktiv.Example.flat | 817215485291844746 | 11143973502373474265 -->

The flat prior on the positive numbers, $\mu(d\theta) = d\theta$ for $\theta > 0$.

```lean
Jumufraktiv.Example.flat : MeasureTheory.Measure ℝ :=
  MeasureTheory.volume.restrict (Set.Ioi (0 : ℝ))
```

### `Jumufraktiv.Example.caputoDeriv_flat`
<!-- Jumufraktiv.Example.caputoDeriv_flat | 4930354812196887032 | 17650565732043564626 -->

Under the flat prior, $D^a M(-b) = \Gamma(a + 1) / b^{a+1}$ for every $b > 0$ and every real
$a > -1$.

```lean
Jumufraktiv.Example.caputoDeriv_flat {a b : ℝ} (ha : (0 : ℝ) < a + (1 : ℝ)) (hb : (0 : ℝ) < b) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf Jumufraktiv.Example.flat) (-b) =
    Real.Gamma (a + (1 : ℝ)) / b ^ (a + (1 : ℝ))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.Example.flat`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`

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

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_prod_poisson`

### `Jumufraktiv.Example.posterior_mgf_flat`
<!-- Jumufraktiv.Example.posterior_mgf_flat | 14079709695900991021 | 14349082535638844903 -->

The moment-generating function of the posterior of this example is $(3/2)^6 = 729/64$ at
$r = 1$.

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

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.posterior_prod_poisson`, `Jumufraktiv.priorMgf_posterior`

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

Proof uses: `Jumufraktiv.posterior_prod_poisson_gammaMeasure`

### `Jumufraktiv.Example.evidence_gammaLikelihood`
<!-- Jumufraktiv.Example.evidence_gammaLikelihood | 2148723265 | 12097432154283858177 -->

Under the gamma prior with shape 1/2 and rate 1, the observations 1/2 and 1/2 from gamma
distributions with the shapes 1/2 and 1 have the evidence $\sqrt{2} / (4\pi)$. The order of the
derivative is 3/2.

```lean
Jumufraktiv.Example.evidence_gammaLikelihood :
  ∫ (θ : ℝ),
      ∏ i,
        ProbabilityTheory.gammaPDFReal (![(1 / 2 : ℝ), (1 : ℝ)] i) θ
          (![(1 / 2 : ℝ), (1 / 2 : ℝ)] i) ∂ProbabilityTheory.gammaMeasure (1 / 2 : ℝ) (1 : ℝ) =
    √(2 : ℝ) / ((4 : ℝ) * Real.pi)
```

Proof uses: `Jumufraktiv.caputoDeriv_gammaMeasure`, `Jumufraktiv.integral_prod_gammaPDFReal`

### `Jumufraktiv.Example.posterior_half_moment`
<!-- Jumufraktiv.Example.posterior_half_moment | 5607290848622207385 | 13929194112115097745 -->

The posterior of this example has the moment of order 1/2 equal to $3\sqrt{2\pi} / 8$.

```lean
Jumufraktiv.Example.posterior_half_moment :
  (∫ (θ : ℝ),
      θ ^
        (1 / 2 :
          ℝ) ∂Jumufraktiv.posterior (ProbabilityTheory.gammaMeasure (1 / 2 : ℝ) (1 : ℝ)) fun θ =>
        ∏ i, ProbabilityTheory.gammaPDFReal (![(1 / 2 : ℝ), (1 : ℝ)] i) θ (![(1 / 2 : ℝ), (1 / 2 : ℝ)] i)) =
    (3 : ℝ) * √((2 : ℝ) * Real.pi) / (8 : ℝ)
```

Rests on: `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.caputoDeriv_gammaMeasure`, `Jumufraktiv.integral_rpow_posterior`, `Jumufraktiv.posterior_prod_gammaPDFReal`

### `Jumufraktiv.Example.evidence_groups`
<!-- Jumufraktiv.Example.evidence_groups | 15266787318851037590 | 3363047498286928499 -->

Two groups with one observation each. The first has the likelihood
$\theta_1^{3/2} e^{-\theta_1}$ and the gamma prior with shape 1/2 and rate 1. The second has the
likelihood $\theta_2^{1/2} e^{-4\theta_2}$ and the flat prior, which is improper. The evidence is
1/64. The factors of the groups are $1 / (4\sqrt{\pi})$ and $\sqrt{\pi} / 16$.

```lean
Jumufraktiv.Example.evidence_groups :
  ∫ (θ : Fin (Nat.succ (1 : ℕ)) → ℝ),
      ∏ i,
        Jumufraktiv.kernel (1 : ℝ) (![(3 / 2 : ℝ), (1 / 2 : ℝ)] i) (![(1 : ℝ), (4 : ℝ)] i)
          (θ
            i) ∂MeasureTheory.Measure.pi
        ![ProbabilityTheory.gammaMeasure (1 / 2 : ℝ) (1 : ℝ), Jumufraktiv.Example.flat] =
    (1 / 64 : ℝ)
```

Rests on: `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.caputoDeriv_gammaMeasure`, `Jumufraktiv.integral_pi_prod_kernel`

### `Jumufraktiv.Example.evidence_regression`
<!-- Jumufraktiv.Example.evidence_regression | 1465254182 | 6428051440600408087 -->

A Poisson regression with three groups, one covariate and the coefficient $\log 2$. The counts 1
and 2 belong to the first group, with exposures 1 and 1 and covariates 1 and 0. The count 0 belongs
to the second group, with exposure 3 and covariate 1. The third group has no observations. The gamma
priors have shapes 2, 1 and 1/2 and rates 3, 2 and 1. The evidence is 1/144. The factors of the
groups are 1/36, 1/4 and 1.

```lean
Jumufraktiv.Example.evidence_regression :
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

Proof uses: `Jumufraktiv.caputoDeriv_gammaMeasure`, `Jumufraktiv.integrable_exp_of_nonpos`, `Jumufraktiv.integral_pi_poisson_regression`

### `Jumufraktiv.Example.heavyTail`
<!-- Jumufraktiv.Example.heavyTail | 14784734418081606515 | 18380065439969785769 -->

A heavy-tailed prior with the density $\theta^{-9/2}$ at $\theta > 1$ and no mass elsewhere. Its
moment-generating function is finite for $t \le 0$ only.

```lean
Jumufraktiv.Example.heavyTail : MeasureTheory.Measure ℝ :=
  (MeasureTheory.volume.restrict (Set.Ioi (1 : ℝ))).withDensity fun θ => ENNReal.ofReal (θ ^ (-(9 / 2 : ℝ)))
```

### `Jumufraktiv.Example.differentiableWithinAt_heavyTail_iff`
<!-- Jumufraktiv.Example.differentiableWithinAt_heavyTail_iff | 18148627498867021732 | 9011278705984660565 -->

The moment-generating function of this heavy-tailed prior has three derivatives from the left at
0 and no fourth one.

```lean
Jumufraktiv.Example.differentiableWithinAt_heavyTail_iff (n : ℕ) :
  DifferentiableWithinAt ℝ
      (iteratedDerivWithin n (Jumufraktiv.priorMgf Jumufraktiv.Example.heavyTail) (Set.Iic (0 : ℝ))) (Set.Iic (0 : ℝ))
      (0 : ℝ) ↔
    n + (1 : ℕ) ≤ (3 : ℕ)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.Example.heavyTail`

Proof uses: `Jumufraktiv.differentiableWithinAt_iteratedDerivWithin_priorMgf_iff`

### `Jumufraktiv.Example.isProbabilityMeasure_heavyTail_iff`
<!-- Jumufraktiv.Example.isProbabilityMeasure_heavyTail_iff | 10542964474106940450 | 1262325768886648986 -->

Under this heavy-tailed prior and the likelihood $\theta^a$, which has $c = 1$ and $b = 0$, the
posterior is a probability distribution exactly when $a < 7/2$.

```lean
Jumufraktiv.Example.isProbabilityMeasure_heavyTail_iff (a : ℝ) :
  MeasureTheory.IsProbabilityMeasure
      (Jumufraktiv.posterior Jumufraktiv.Example.heavyTail (Jumufraktiv.kernel (1 : ℝ) a (0 : ℝ))) ↔
    a < (7 / 2 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.heavyTail`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.isProbabilityMeasure_posterior_kernel_iff`

### `Jumufraktiv.Example.posterior_moment_heavyTail`
<!-- Jumufraktiv.Example.posterior_moment_heavyTail | 17580400423222292634 | 9451442457005502396 -->

Under this heavy-tailed prior and the likelihood $\theta$, which has $c = 1$, $a = 1$ and
$b = 0$, the posterior has the moment of order 3/2 equal to 5/2. It is the ratio of
$D^{5/2} M(0) = 1$ and $M'(0) = 2/5$, where $M'(0)$ is a derivative from the left.

```lean
Jumufraktiv.Example.posterior_moment_heavyTail :
  ∫ (θ : ℝ),
      θ ^
        (3 / 2 : ℝ) ∂Jumufraktiv.posterior Jumufraktiv.Example.heavyTail (Jumufraktiv.kernel (1 : ℝ) (1 : ℝ) (0 : ℝ)) =
    (5 / 2 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.heavyTail`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integral_rpow_posterior`

### `Jumufraktiv.Example.integrable_posterior_heavyTail_iff`
<!-- Jumufraktiv.Example.integrable_posterior_heavyTail_iff | 14027565697033105584 | 5509515632437939639 -->

The moment of order $q$ of this posterior is finite exactly when $q < 5/2$.

```lean
Jumufraktiv.Example.integrable_posterior_heavyTail_iff (q : ℝ) :
  MeasureTheory.Integrable (fun θ => θ ^ q)
      (Jumufraktiv.posterior Jumufraktiv.Example.heavyTail (Jumufraktiv.kernel (1 : ℝ) (1 : ℝ) (0 : ℝ))) ↔
    q < (5 / 2 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.heavyTail`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integrable_rpow_posterior_iff`

### `Jumufraktiv.Example.caputoDeriv_betaPrime`
<!-- Jumufraktiv.Example.caputoDeriv_betaPrime | 8969129456592103980 | 15203311146597705773 -->

For the beta-prime prior with shapes 1/2 and 3/2 and scale 2,
$M''(-1) = \frac{6}{\sqrt{\pi}}\, U(5/2, 3/2, 2)$.

```lean
Jumufraktiv.Example.caputoDeriv_betaPrime :
  Jumufraktiv.caputoDeriv (2 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure (1 / 2 : ℝ) (3 / 2 : ℝ) (2 : ℝ)))
      (-1 : ℝ) =
    (6 : ℝ) / √Real.pi * Jumufraktiv.tricomiU (5 / 2 : ℝ) (3 / 2 : ℝ) (2 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`, `Jumufraktiv.tricomiU`

Proof uses: `Jumufraktiv.caputoDeriv_betaPrimeMeasure`

### `Jumufraktiv.Example.caputoDeriv_betaPrime_zero`
<!-- Jumufraktiv.Example.caputoDeriv_betaPrime_zero | 9662542635462539780 | 18345453286712853944 -->

This beta-prime prior has the mean $M'(0) = 2$.

```lean
Jumufraktiv.Example.caputoDeriv_betaPrime_zero :
  Jumufraktiv.caputoDeriv (1 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure (1 / 2 : ℝ) (3 / 2 : ℝ) (2 : ℝ)))
      (0 : ℝ) =
    (2 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.caputoDeriv_betaPrimeMeasure_zero`
