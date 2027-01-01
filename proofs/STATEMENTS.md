# Statements

Written by `Statements.lean`. Edit the docstrings in the Lean files.

## Jumufraktiv.Derivative

### `Jumufraktiv.caputoDeriv`
<!-- Jumufraktiv.caputoDeriv | 9718819511823597795 | 11144004839423215830 -->

The derivative $D^a f(t)$ of order $a$, as the package computes it for $a \ge 0$. For a whole
number $a$ it is the ordinary $a$-th derivative, taken from the left. For any other $a$ it is the
Liouville-Caputo derivative with lower limit $-\infty$, $D^a f(t) = \frac{1}{\Gamma(n - a)}
\int_0^\infty u^{n-a-1}\, f^{(n)}(t - u)\, du$, where $n$ is the smallest whole number above $a$.
Both use $f$ on $(-\infty, t]$ only. Lean gives the value 0 to a first derivative that does not
exist, and a higher derivative is built from that value. Lean also gives 0 to an integral that does
not converge absolutely. For $a < 0$ the formula has $n = 0$ and is an integral of $f$, called the
fractional integral of order $-a$.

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
<!-- Jumufraktiv.integral_prod_kernel | 2867649011599078361 | 6551755716553774500 -->

The evidence of several observations that share one parameter,
$\int \prod_i c_i\, \theta^{a_i} e^{-b_i\theta}\, \mu(d\theta)
= \big(\prod_i c_i\big)\, D^A M\big(-\sum_i b_i\big)$ with the order $A = \sum_i a_i$. The
prior has only positive values, and its moment-generating function is finite at $-\sum_i b_i$. If
the evidence is infinite, Lean gives both sides the value 0.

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
<!-- Jumufraktiv.integral_prod_poisson | 16950698686228351791 | 1971973666373325052 -->

The evidence of independent Poisson counts $y_i$ with means $E_i\theta$ is
$\big(\prod_i E_i^{y_i} / y_i!\big)\, M^{(A)}\big(-\sum_i E_i\big)$ with the whole order
$A = \sum_i y_i$. The prior has only positive values, and its moment-generating function is finite
at $-\sum_i E_i$. A prior of finite mass always meets the second condition. If the evidence is
infinite, Lean gives both sides the value 0.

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
<!-- Jumufraktiv.integral_prod_gammaPDFReal | 6948336724203820078 | 4306829849480327391 -->

The evidence of independent observations $y_i > 0$ from gamma distributions with known shapes
$\alpha_i$ and the unknown rate $\theta$ is
$\Big(\prod_i \frac{y_i^{\alpha_i-1}}{\Gamma(\alpha_i)}\Big)\, D^A M\big(-\sum_i y_i\big)$ with the
order $A = \sum_i \alpha_i$, which need not be whole. The prior has only positive values, and its
moment-generating function is finite at $-\sum_i y_i$. If the evidence is infinite, Lean gives both
sides the value 0.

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

## Jumufraktiv.Likelihoods

### `Jumufraktiv.integral_prod_of_eq_kernel`
<!-- Jumufraktiv.integral_prod_of_eq_kernel | 17330616360991568245 | 1221643170896522494 -->

The evidence of independent observations from any of these likelihoods. Let the likelihood of
observation $i$ be $f_i(\theta) = c_i\, \theta^{a_i} e^{-b_i\theta}$ for every $\theta > 0$. Then
$\int \prod_i f_i\, d\mu = \big(\prod_i c_i\big)\, D^A M(-B)$ with $A = \sum_i a_i$ and
$B = \sum_i b_i$. The families of the observations may differ. The prior has only positive values
and may be improper, and $M$ is finite at $-B$.

```lean
Jumufraktiv.integral_prod_of_eq_kernel.{u_1} {μ : MeasureTheory.Measure ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (s : Finset ι) (c a b : ι → ℝ) {f : ι → ℝ → ℝ}
  (hf : ∀ i ∈ s, ∀ (θ : ℝ), (0 : ℝ) < θ → f i θ = Jumufraktiv.kernel (c i) (a i) (b i) θ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp ((-∑ i ∈ s, b i) * θ)) μ) :
  ∫ (θ : ℝ), ∏ i ∈ s, f i θ ∂μ =
    (∏ i ∈ s, c i) * Jumufraktiv.caputoDeriv (∑ i ∈ s, a i) (Jumufraktiv.priorMgf μ) (-∑ i ∈ s, b i)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_prod_kernel`

### `Jumufraktiv.gaussianPDFReal_eq_kernel`
<!-- Jumufraktiv.gaussianPDFReal_eq_kernel | 16612640151096386030 | 10494788620970264179 -->

The normal density with the known mean $m$ and the unknown precision $\theta = 1/\sigma^2$ has
$c = (2\pi)^{-1/2}$, $a = 1/2$ and $b = (y - m)^2 / 2$, at every $y$.

```lean
Jumufraktiv.gaussianPDFReal_eq_kernel (m y : ℝ) (θ : NNReal) :
  ProbabilityTheory.gaussianPDFReal m θ⁻¹ y =
    Jumufraktiv.kernel (((2 : ℝ) * Real.pi) ^ (-1 / 2 : ℝ)) (1 / 2 : ℝ) ((y - m) ^ (2 : ℕ) / (2 : ℝ)) ↑θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.halfNormal_eq_kernel`
<!-- Jumufraktiv.halfNormal_eq_kernel | 16396313497296146411 | 13612352617551398460 -->

The half-normal density $\sqrt{2 / (\pi\sigma^2)}\, e^{-y^2 / (2\sigma^2)}$ with the unknown
precision $\theta = 1/\sigma^2$ has $c = \sqrt{2/\pi}$, $a = 1/2$ and $b = y^2 / 2$. The scale is
$\sigma \ne 0$. The package requires $y \ge 0$.

```lean
Jumufraktiv.halfNormal_eq_kernel (y : ℝ) {σ : ℝ} (hσ : σ ≠ (0 : ℝ)) :
  √((2 : ℝ) / (Real.pi * σ ^ (2 : ℕ))) * Real.exp (-y ^ (2 : ℕ) / ((2 : ℝ) * σ ^ (2 : ℕ))) =
    Jumufraktiv.kernel √((2 : ℝ) / Real.pi) (1 / 2 : ℝ) (y ^ (2 : ℕ) / (2 : ℝ)) ((1 : ℝ) / σ ^ (2 : ℕ))
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.rayleigh_eq_kernel`
<!-- Jumufraktiv.rayleigh_eq_kernel | 12893576236721144496 | 6990656904720011464 -->

The Rayleigh density $\frac{y}{\sigma^2}\, e^{-y^2 / (2\sigma^2)}$ with the unknown rate
$\theta = 1/\sigma^2$ has $c = y$, $a = 1$ and $b = y^2 / 2$. The scale is $\sigma \ne 0$. The
package requires $y > 0$.

```lean
Jumufraktiv.rayleigh_eq_kernel (y : ℝ) {σ : ℝ} (hσ : σ ≠ (0 : ℝ)) :
  y / σ ^ (2 : ℕ) * Real.exp (-y ^ (2 : ℕ) / ((2 : ℝ) * σ ^ (2 : ℕ))) =
    Jumufraktiv.kernel y (1 : ℝ) (y ^ (2 : ℕ) / (2 : ℝ)) ((1 : ℝ) / σ ^ (2 : ℕ))
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.maxwellBoltzmann_eq_kernel`
<!-- Jumufraktiv.maxwellBoltzmann_eq_kernel | 676512965728774683 | 5586834408278987848 -->

The Maxwell-Boltzmann density $\sqrt{2/\pi}\, \frac{y^2}{s^3}\, e^{-y^2 / (2s^2)}$ with the
unknown rate $\theta = 1/(2s^2)$ has $c = 4y^2 / \sqrt{\pi}$, $a = 3/2$ and $b = y^2$. The scale is
$s > 0$. The package requires $y > 0$.

```lean
Jumufraktiv.maxwellBoltzmann_eq_kernel (y : ℝ) {s : ℝ} (hs : (0 : ℝ) < s) :
  √((2 : ℝ) / Real.pi) * (y ^ (2 : ℕ) / s ^ (3 : ℕ)) * Real.exp (-y ^ (2 : ℕ) / ((2 : ℝ) * s ^ (2 : ℕ))) =
    Jumufraktiv.kernel ((4 : ℝ) / √Real.pi * y ^ (2 : ℕ)) (3 / 2 : ℝ) (y ^ (2 : ℕ)) ((1 : ℝ) / ((2 : ℝ) * s ^ (2 : ℕ)))
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.laplace_eq_kernel`
<!-- Jumufraktiv.laplace_eq_kernel | 17606187207745198718 | 6604395001949179860 -->

The Laplace density $\frac{1}{2s}\, e^{-|y - m| / s}$ with the known mean $m$ and the unknown
rate $\theta = 1/s$ has $c = 1/2$, $a = 1$ and $b = |y - m|$, at every $y$.

```lean
Jumufraktiv.laplace_eq_kernel (m y s : ℝ) :
  (1 : ℝ) / ((2 : ℝ) * s) * Real.exp (-|y - m| / s) = Jumufraktiv.kernel (1 / 2 : ℝ) (1 : ℝ) |y - m| ((1 : ℝ) / s)
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.levy_eq_kernel`
<!-- Jumufraktiv.levy_eq_kernel | 9720888585195654658 | 12630168553445769044 -->

The Lévy density $\sqrt{\frac{\theta}{2\pi}}\, (y - m)^{-3/2}\, e^{-\theta / (2(y - m))}$ with
the known location $m$ and the unknown scale $\theta \ge 0$ has
$c = (2\pi)^{-1/2} (y - m)^{-3/2}$, $a = 1/2$ and $b = 1 / (2(y - m))$. The package requires
$y > m$.

```lean
Jumufraktiv.levy_eq_kernel {θ : ℝ} (m y : ℝ) (hθ : (0 : ℝ) ≤ θ) :
  √(θ / ((2 : ℝ) * Real.pi)) * (y - m) ^ (-3 / 2 : ℝ) * Real.exp (-θ / ((2 : ℝ) * (y - m))) =
    Jumufraktiv.kernel (((2 : ℝ) * Real.pi) ^ (-1 / 2 : ℝ) * (y - m) ^ (-3 / 2 : ℝ)) (1 / 2 : ℝ)
      ((1 : ℝ) / ((2 : ℝ) * (y - m))) θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.inverseGamma_eq_kernel`
<!-- Jumufraktiv.inverseGamma_eq_kernel | 7839810075613562391 | 3445356153627963427 -->

The inverse-gamma density $\frac{\theta^\alpha}{\Gamma(\alpha)}\, y^{-\alpha-1} e^{-\theta/y}$
with the known shape $\alpha$ and the unknown scale $\theta$ has
$c = y^{-\alpha-1} / \Gamma(\alpha)$, $a = \alpha$ and $b = 1/y$. The package requires $y > 0$ and
$\alpha > 0$.

```lean
Jumufraktiv.inverseGamma_eq_kernel (α y θ : ℝ) :
  θ ^ α / Real.Gamma α * y ^ (-α - (1 : ℝ)) * Real.exp (-θ / y) =
    Jumufraktiv.kernel (y ^ (-α - (1 : ℝ)) / Real.Gamma α) α ((1 : ℝ) / y) θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.weibull_eq_kernel`
<!-- Jumufraktiv.weibull_eq_kernel | 1683297327962940104 | 16808617567660797311 -->

The Weibull density $\frac{\rho}{s} \big(\frac{y}{s}\big)^{\rho-1} e^{-(y/s)^\rho}$ with the
known shape $\rho$ and the scale $s > 0$, at $y \ge 0$. The unknown parameter is the rate
$\theta = s^{-\rho}$, and $c = \rho\, y^{\rho-1}$, $a = 1$ and $b = y^\rho$. For $0 < \rho < 1$ the
density is infinite at $y = 0$, where Lean gives it the value 0. The package requires $y > 0$.

```lean
Jumufraktiv.weibull_eq_kernel {y : ℝ} (ρ : ℝ) {s : ℝ} (hs : (0 : ℝ) < s) (hy : (0 : ℝ) ≤ y) :
  ρ / s * (y / s) ^ (ρ - (1 : ℝ)) * Real.exp (-(y / s) ^ ρ) =
    Jumufraktiv.kernel (ρ * y ^ (ρ - (1 : ℝ))) (1 : ℝ) (y ^ ρ) (s ^ (-ρ))
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.paretoPDFReal_eq_kernel`
<!-- Jumufraktiv.paretoPDFReal_eq_kernel | 8590400204450948377 | 3610375899045265047 -->

The Pareto density $\theta\, \sigma^\theta / y^{\theta+1}$ with the known scale $\sigma > 0$ and
the unknown shape $\theta$ has $c = 1/y$, $a = 1$ and $b = \log(y/\sigma)$, at
$y \ge \sigma$.

```lean
Jumufraktiv.paretoPDFReal_eq_kernel {y σ : ℝ} (hσ : (0 : ℝ) < σ) (hy : σ ≤ y) (θ : ℝ) :
  ProbabilityTheory.paretoPDFReal σ θ y = Jumufraktiv.kernel ((1 : ℝ) / y) (1 : ℝ) (Real.log (y / σ)) θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.burrXII_eq_kernel`
<!-- Jumufraktiv.burrXII_eq_kernel | 16393820959168677590 | 5712021045862291352 -->

The Burr XII density $c k\, y^{c-1} / (1 + y^c)^{k+1}$ with the known shape $c$ and the unknown
shape $k$ has the constant $c\, y^{c-1} / (1 + y^c)$, the order $a = 1$ and the rate
$b = \log(1 + y^c)$, at $y \ge 0$. For $0 < c < 1$ the density is infinite at $y = 0$, where Lean
gives it the value 0. The package requires $y > 0$.

```lean
Jumufraktiv.burrXII_eq_kernel {y : ℝ} (c k : ℝ) (hy : (0 : ℝ) ≤ y) :
  c * k * y ^ (c - (1 : ℝ)) / ((1 : ℝ) + y ^ c) ^ (k + (1 : ℝ)) =
    Jumufraktiv.kernel (c * y ^ (c - (1 : ℝ)) / ((1 : ℝ) + y ^ c)) (1 : ℝ) (Real.log ((1 : ℝ) + y ^ c)) k
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.dagum_eq_kernel`
<!-- Jumufraktiv.dagum_eq_kernel | 7978417661457774873 | 17193227618322489148 -->

The Dagum density $\frac{r q}{y}\, \frac{(y/s)^{rq}}{((y/s)^r + 1)^{q+1}}$ with the known shape
$r$ and scale $s > 0$ and the unknown shape $q$ has $c = \frac{r/y}{1 + (y/s)^r}$, $a = 1$ and
$b = \log(1 + (s/y)^r)$, at $y > 0$. This $b$ is $\log(1 + (y/s)^r) - r\log(y/s)$.

```lean
Jumufraktiv.dagum_eq_kernel {y : ℝ} (r q : ℝ) {s : ℝ} (hs : (0 : ℝ) < s) (hy : (0 : ℝ) < y) :
  r * q / y * ((y / s) ^ (r * q) / ((y / s) ^ r + (1 : ℝ)) ^ (q + (1 : ℝ))) =
    Jumufraktiv.kernel (r / y / ((1 : ℝ) + (y / s) ^ r)) (1 : ℝ) (Real.log ((1 : ℝ) + (s / y) ^ r)) q
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.gompertz_eq_kernel`
<!-- Jumufraktiv.gompertz_eq_kernel | 5780617457522276099 | 15888969686891578634 -->

The Gompertz density $\beta\theta\, e^{\theta + \beta y - \theta e^{\beta y}}$ with the known
rate $\beta$ and the unknown shape $\theta$ has $c = \beta e^{\beta y}$, $a = 1$ and
$b = e^{\beta y} - 1$. The package requires $y > 0$ and $\beta > 0$.

```lean
Jumufraktiv.gompertz_eq_kernel (β y θ : ℝ) :
  β * θ * Real.exp (θ + β * y - θ * Real.exp (β * y)) =
    Jumufraktiv.kernel (β * Real.exp (β * y)) (1 : ℝ) (Real.exp (β * y) - (1 : ℝ)) θ
```

Rests on: `Jumufraktiv.kernel`

## Jumufraktiv.Densities

### `Jumufraktiv.integral_kernel_rpow`
<!-- Jumufraktiv.integral_kernel_rpow | 1470044331289846043 | 14744800155376288639 -->

Let $p \ne 0$, $k > 0$ and $\alpha > 0$. The function
$\frac{|p|\, k^\alpha}{\Gamma(\alpha)}\, y^{p\alpha-1}\, \theta^\alpha\, e^{-k y^p \theta}$ has
the integral 1 over $y > 0$, for every $\theta > 0$. The gamma, inverse-gamma, Weibull, Rayleigh,
half-normal, Maxwell-Boltzmann and Lévy densities have this form.

```lean
Jumufraktiv.integral_kernel_rpow {θ p k α : ℝ} (hp : p ≠ (0 : ℝ)) (hk : (0 : ℝ) < k) (hα : (0 : ℝ) < α)
  (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ),
      Jumufraktiv.kernel (|p| * k ^ α * y ^ (p * α - (1 : ℝ)) / Real.Gamma α) α (k * y ^ p) θ =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_kernel_deriv`
<!-- Jumufraktiv.integral_kernel_deriv | 13427223560117571793 | 1117404703944334476 -->

Let $b$ be continuous at $l$ with $b(l) = 0$, and let it increase to infinity on $y > l$, with
the derivative $b' \ge 0$. Then $b'(y)\, \theta\, e^{-b(y)\theta}$ has the integral 1 over
$y > l$, for every $\theta > 0$. The Pareto, Burr XII and Gompertz densities have this form.

```lean
Jumufraktiv.integral_kernel_deriv {θ : ℝ} {b b' : ℝ → ℝ} {l : ℝ} (hcont : ContinuousWithinAt b (Set.Ici l) l)
  (hderiv : ∀ y ∈ Set.Ioi l, HasDerivAt b (b' y) y) (hnonneg : ∀ y ∈ Set.Ioi l, (0 : ℝ) ≤ b' y) (h₀ : b l = (0 : ℝ))
  (htop : Filter.Tendsto b Filter.atTop Filter.atTop) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi l, Jumufraktiv.kernel (b' y) (1 : ℝ) (b y) θ = (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_gamma_eq_one`
<!-- Jumufraktiv.integral_gamma_eq_one | 13671801469467183701 | 16961821820733724404 -->

The gamma density with the shape $\alpha > 0$ and the rate $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_gamma_eq_one {θ α : ℝ} (hα : (0 : ℝ) < α) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ), Jumufraktiv.kernel (y ^ (α - (1 : ℝ)) / Real.Gamma α) α y θ = (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_rpow`

### `Jumufraktiv.integral_inverseGamma_eq_one`
<!-- Jumufraktiv.integral_inverseGamma_eq_one | 2681097959509907248 | 10333437752551742365 -->

The inverse-gamma density with the shape $\alpha > 0$ and the scale $\theta > 0$ has the
integral 1.

```lean
Jumufraktiv.integral_inverseGamma_eq_one {θ α : ℝ} (hα : (0 : ℝ) < α) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ), Jumufraktiv.kernel (y ^ (-α - (1 : ℝ)) / Real.Gamma α) α ((1 : ℝ) / y) θ = (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_rpow`

### `Jumufraktiv.integral_weibull_eq_one`
<!-- Jumufraktiv.integral_weibull_eq_one | 8526157035780299338 | 6795640531229853794 -->

The Weibull density with the shape $\rho > 0$ and the rate $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_weibull_eq_one {θ ρ : ℝ} (hρ : (0 : ℝ) < ρ) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ), Jumufraktiv.kernel (ρ * y ^ (ρ - (1 : ℝ))) (1 : ℝ) (y ^ ρ) θ = (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_rpow`

### `Jumufraktiv.integral_rayleigh_eq_one`
<!-- Jumufraktiv.integral_rayleigh_eq_one | 13273593320884685417 | 1662095605868626269 -->

The Rayleigh density with the rate $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_rayleigh_eq_one {θ : ℝ} (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ), Jumufraktiv.kernel y (1 : ℝ) (y ^ (2 : ℕ) / (2 : ℝ)) θ = (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_rpow`

### `Jumufraktiv.integral_halfNormal_eq_one`
<!-- Jumufraktiv.integral_halfNormal_eq_one | 17828965167259653482 | 18327993400919650115 -->

The half-normal density with the precision $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_halfNormal_eq_one {θ : ℝ} (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ), Jumufraktiv.kernel √((2 : ℝ) / Real.pi) (1 / 2 : ℝ) (y ^ (2 : ℕ) / (2 : ℝ)) θ = (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_rpow`

### `Jumufraktiv.integral_maxwellBoltzmann_eq_one`
<!-- Jumufraktiv.integral_maxwellBoltzmann_eq_one | 1126349577374791634 | 6615848119896288918 -->

The Maxwell-Boltzmann density with the rate $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_maxwellBoltzmann_eq_one {θ : ℝ} (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ), Jumufraktiv.kernel ((4 : ℝ) / √Real.pi * y ^ (2 : ℕ)) (3 / 2 : ℝ) (y ^ (2 : ℕ)) θ =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_rpow`

### `Jumufraktiv.integral_levy_eq_one`
<!-- Jumufraktiv.integral_levy_eq_one | 15687465507729465868 | 15014633131594255081 -->

The Lévy density with the location $m$ and the scale $\theta > 0$ has the integral 1 over
$y > m$.

```lean
Jumufraktiv.integral_levy_eq_one {θ : ℝ} (m : ℝ) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi m,
      Jumufraktiv.kernel (((2 : ℝ) * Real.pi) ^ (-1 / 2 : ℝ) * (y - m) ^ (-3 / 2 : ℝ)) (1 / 2 : ℝ)
        ((1 : ℝ) / ((2 : ℝ) * (y - m))) θ =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_rpow`

### `Jumufraktiv.integral_normal_eq_one`
<!-- Jumufraktiv.integral_normal_eq_one | 3518821799639501344 | 15835099753843402367 -->

The normal density with the mean $m$ and the precision $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_normal_eq_one {θ : ℝ} (m : ℝ) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ), Jumufraktiv.kernel (((2 : ℝ) * Real.pi) ^ (-1 / 2 : ℝ)) (1 / 2 : ℝ) ((y - m) ^ (2 : ℕ) / (2 : ℝ)) θ =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.gaussianPDFReal_eq_kernel`

### `Jumufraktiv.integral_laplace_eq_one`
<!-- Jumufraktiv.integral_laplace_eq_one | 9369574976218627263 | 15486038123912890583 -->

The Laplace density with the mean $m$ and the rate $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_laplace_eq_one {θ : ℝ} (m : ℝ) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ), Jumufraktiv.kernel (1 / 2 : ℝ) (1 : ℝ) |y - m| θ = (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_gamma_eq_one`

### `Jumufraktiv.integral_pareto_eq_one`
<!-- Jumufraktiv.integral_pareto_eq_one | 18371367724316488934 | 811712008547990767 -->

The Pareto density with the scale $\sigma > 0$ and the shape $\theta > 0$ has the integral 1
over $y > \sigma$.

```lean
Jumufraktiv.integral_pareto_eq_one {θ σ : ℝ} (hσ : (0 : ℝ) < σ) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi σ, Jumufraktiv.kernel ((1 : ℝ) / y) (1 : ℝ) (Real.log (y / σ)) θ = (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_deriv`

### `Jumufraktiv.integral_burrXII_eq_one`
<!-- Jumufraktiv.integral_burrXII_eq_one | 17228184301998583697 | 7787904862636822712 -->

The Burr XII density with the shapes $c > 0$ and $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_burrXII_eq_one {θ c : ℝ} (hc : (0 : ℝ) < c) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ),
      Jumufraktiv.kernel (c * y ^ (c - (1 : ℝ)) / ((1 : ℝ) + y ^ c)) (1 : ℝ) (Real.log ((1 : ℝ) + y ^ c)) θ =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_deriv`

### `Jumufraktiv.integral_gompertz_eq_one`
<!-- Jumufraktiv.integral_gompertz_eq_one | 12711683114025269178 | 9967716592141369249 -->

The Gompertz density with the rate $\beta > 0$ and the shape $\theta > 0$ has the integral 1.

```lean
Jumufraktiv.integral_gompertz_eq_one {θ β : ℝ} (hβ : (0 : ℝ) < β) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ), Jumufraktiv.kernel (β * Real.exp (β * y)) (1 : ℝ) (Real.exp (β * y) - (1 : ℝ)) θ =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_kernel_deriv`

### `Jumufraktiv.integral_dagum_eq_one`
<!-- Jumufraktiv.integral_dagum_eq_one | 5061134493281762980 | 6102251359234433313 -->

The Dagum density with the shapes $r > 0$ and $\theta > 0$ and the scale $s > 0$ has the
integral 1.

```lean
Jumufraktiv.integral_dagum_eq_one {θ r s : ℝ} (hr : (0 : ℝ) < r) (hs : (0 : ℝ) < s) (hθ : (0 : ℝ) < θ) :
  ∫ (y : ℝ) in Set.Ioi (0 : ℝ),
      Jumufraktiv.kernel (r / y / ((1 : ℝ) + (y / s) ^ r)) (1 : ℝ) (Real.log ((1 : ℝ) + (s / y) ^ r)) θ =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`

## Jumufraktiv.Priors.Density

### `Jumufraktiv.densityMeasure`
<!-- Jumufraktiv.densityMeasure | 7092331637399113014 | 5237238549238434713 -->

The prior with the density $p(\theta)$ for $\theta$ in the set $S$ and the density 0 outside
it. Lean replaces a negative value of $p$ by 0.

```lean
Jumufraktiv.densityMeasure (S : Set ℝ) (p : ℝ → ℝ) : MeasureTheory.Measure ℝ :=
  (MeasureTheory.volume.restrict S).withDensity fun θ => ENNReal.ofReal (p θ)
```

### `Jumufraktiv.not_integrable_exp_of_univ_eq_top`
<!-- Jumufraktiv.not_integrable_exp_of_univ_eq_top | 2324590168 | 6729238721382042120 -->

The moment-generating function of an improper prior is infinite at every $t \ge 0$. The prior
has only positive values, and its total mass is infinite.

```lean
Jumufraktiv.not_integrable_exp_of_univ_eq_top {μ : MeasureTheory.Measure ℝ} {t : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hμ : μ Set.univ = ⊤) (ht : (0 : ℝ) ≤ t) : ¬MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) μ
```

## Jumufraktiv.Posterior

### `Jumufraktiv.posterior`
<!-- Jumufraktiv.posterior | 16658759864964345798 | 1979708596568139058 -->

The posterior of the parameter under the prior $\mu$ and the likelihood $L$. It is the measure
with the density $L(\theta) / \int L\, d\mu$ with respect to the prior. The parameter can be a
number or a vector. Lean divides by 0 with the result 0, so it is the zero measure when the evidence
is 0 or infinite.

```lean
Jumufraktiv.posterior.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω) (L : Ω → ℝ) :
  MeasureTheory.Measure Ω :=
  μ.withDensity fun θ => ENNReal.ofReal (L θ / ∫ (x : Ω), L x ∂μ)
```

### `Jumufraktiv.isProbabilityMeasure_posterior_iff`
<!-- Jumufraktiv.isProbabilityMeasure_posterior_iff | 13470927457487936061 | 3955285371776614789 -->

Let the likelihood be nonnegative. The posterior is a probability distribution exactly when the
evidence is finite and not 0. In Lean this condition is that the integral is not 0, because an
infinite integral has the value 0.

```lean
Jumufraktiv.isProbabilityMeasure_posterior_iff.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {L : Ω → ℝ} (hL : (0 : Ω → ℝ) ≤ᵐ[μ] L) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.posterior μ L) ↔ ∫ (θ : Ω), L θ ∂μ ≠ (0 : ℝ)
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.integral_posterior`
<!-- Jumufraktiv.integral_posterior | 4214925929421662672 | 17988132764268000214 -->

Let the likelihood be nonnegative and measurable. The integral of $f$ over the posterior is
$\int f(\theta)\, L(\theta)\, \mu(d\theta) / \int L\, d\mu$. Lean gives both sides the value 0 when
the evidence is 0 or infinite, or when $f L$ has no finite integral.

```lean
Jumufraktiv.integral_posterior.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {L : Ω → ℝ}
  (hL : (0 : Ω → ℝ) ≤ᵐ[μ] L) (hm : AEMeasurable L μ) (f : Ω → ℝ) :
  ∫ (θ : Ω), f θ ∂Jumufraktiv.posterior μ L = (∫ (θ : Ω), f θ * L θ ∂μ) / ∫ (θ : Ω), L θ ∂μ
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.integrable_posterior_iff`
<!-- Jumufraktiv.integrable_posterior_iff | 8886665315240705783 | 3368594012496507737 -->

Let the likelihood be nonnegative and the evidence finite and not 0. A function $f$ has a finite
integral over the posterior exactly when $f L$ has a finite integral over the prior.

```lean
Jumufraktiv.integrable_posterior_iff.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {L : Ω → ℝ}
  (hL : (0 : Ω → ℝ) ≤ᵐ[μ] L) (hne : ∫ (θ : Ω), L θ ∂μ ≠ (0 : ℝ)) (f : Ω → ℝ) :
  MeasureTheory.Integrable f (Jumufraktiv.posterior μ L) ↔ MeasureTheory.Integrable (fun θ => f θ * L θ) μ
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.posterior_withDensity`
<!-- Jumufraktiv.posterior_withDensity | 9894588560967911600 | 4556166946267207906 -->

The density of the posterior. If the prior has the density $f \ge 0$ with respect to a measure
$\nu$, such as length, then the posterior has the density $f(\theta)\, L(\theta) / p$ with
respect to $\nu$, where $p = \int f L\, d\nu$ is the evidence. The functions $f$ and $L$ are
measurable. The prior may be improper, and the parameter can be a vector. If $p$ is infinite, both
sides are the zero measure in Lean.

```lean
Jumufraktiv.posterior_withDensity.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {L : Ω → ℝ} {ν : MeasureTheory.Measure Ω}
  {f : Ω → ℝ} (hf : (0 : Ω → ℝ) ≤ᵐ[ν] f) (hmf : AEMeasurable f ν) (hL : AEMeasurable L ν) :
  Jumufraktiv.posterior (ν.withDensity fun θ => ENNReal.ofReal (f θ)) L =
    ν.withDensity fun θ => ENNReal.ofReal (f θ * L θ / ∫ (x : Ω), f x * L x ∂ν)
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
<!-- Jumufraktiv.isProbabilityMeasure_posterior_kernel_iff | 3995552631547484983 | 8789313800040274786 -->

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

Proof uses: `Jumufraktiv.integral_kernel_pos_iff`, `Jumufraktiv.isProbabilityMeasure_posterior_iff`

### `Jumufraktiv.priorMgf_posterior`
<!-- Jumufraktiv.priorMgf_posterior | 15432408649639682242 | 8268543783626486541 -->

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
<!-- Jumufraktiv.integral_rpow_posterior | 16938992671622133382 | 9335761166748203452 -->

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
<!-- Jumufraktiv.integrable_rpow_posterior_iff | 970214327428251241 | 423658702525352183 -->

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
<!-- Jumufraktiv.posterior_prod_poisson | 11419646387970103361 | 15046234889622516061 -->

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
<!-- Jumufraktiv.posterior_prod_gammaPDFReal | 2275764041265223391 | 4895112921698058669 -->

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

## Jumufraktiv.Inference

### `Jumufraktiv.posterior_posterior`
<!-- Jumufraktiv.posterior_posterior | 5659732143094331177 | 5728719749050363412 -->

Updating in two steps. Let $L_1 \ge 0$ and $L_2$ be the likelihoods of two sets of observations,
and let the first evidence $\int L_1\, d\mu$ be finite. The posterior under $L_2$, with the
posterior under $L_1$ as its prior, is the posterior under the product $L_1 L_2$ with the prior
$\mu$. The first prior may be improper, and the parameter can be a vector. If
$\int L_1 L_2\, d\mu$ is infinite, both sides are the zero measure in Lean.

```lean
Jumufraktiv.posterior_posterior.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {L₁ L₂ : Ω → ℝ}
  (hL₁ : (0 : Ω → ℝ) ≤ᵐ[μ] L₁) (hint : MeasureTheory.Integrable L₁ μ) (hm : AEMeasurable L₂ μ) :
  Jumufraktiv.posterior (Jumufraktiv.posterior μ L₁) L₂ = Jumufraktiv.posterior μ fun θ => L₁ θ * L₂ θ
```

Rests on: `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.integral_posterior`

### `Jumufraktiv.integral_mul_eq_mul_integral_posterior`
<!-- Jumufraktiv.integral_mul_eq_mul_integral_posterior | 6147722959113823447 | 12152633833610550188 -->

The evidence of two sets of observations is the product of the evidence at each step,
$\int L_1 L_2\, d\mu = \int L_1\, d\mu \cdot \int L_2\, d\pi_1$, where $\pi_1$ is the posterior
under $L_1$. This is $p(y_1, y_2) = p(y_1)\, p(y_2 \mid y_1)$. The likelihood $L_1$ is nonnegative
and its evidence is finite. The prior may be improper, and the parameter can be a vector. If the
evidence of both sets is infinite, Lean gives both sides the value 0.

```lean
Jumufraktiv.integral_mul_eq_mul_integral_posterior.{u_1} {Ω : Type u_1} [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {L₁ : Ω → ℝ} (hL₁ : (0 : Ω → ℝ) ≤ᵐ[μ] L₁) (hint : MeasureTheory.Integrable L₁ μ)
  (L₂ : Ω → ℝ) : ∫ (θ : Ω), L₁ θ * L₂ θ ∂μ = (∫ (θ : Ω), L₁ θ ∂μ) * ∫ (θ : Ω), L₂ θ ∂Jumufraktiv.posterior μ L₁
```

Rests on: `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.integral_posterior`

### `Jumufraktiv.posterior_posterior_kernel`
<!-- Jumufraktiv.posterior_posterior_kernel | 10040423060288083181 | 12839384651368247053 -->

Updating in two steps with the likelihoods $c\, \theta^a e^{-b\theta}$ and
$c'\, \theta^{a'} e^{-b'\theta}$ adds the orders and the rates. The result is the posterior under
$c c'\, \theta^{a+a'} e^{-(b+b')\theta}$. The prior has only positive values and may be improper,
$c \ge 0$, and the first evidence is finite.

```lean
Jumufraktiv.posterior_posterior_kernel {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hc : (0 : ℝ) ≤ c) (hint : MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ) (c' a' b' : ℝ) :
  Jumufraktiv.posterior (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b)) (Jumufraktiv.kernel c' a' b') =
    Jumufraktiv.posterior μ (Jumufraktiv.kernel (c * c') (a + a') (b + b'))
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.posterior_posterior`

### `Jumufraktiv.integral_kernel_posterior`
<!-- Jumufraktiv.integral_kernel_posterior | 18087655288146563193 | 9611492459883382956 -->

The predictive density. After observations with the likelihood $c\, \theta^a e^{-b\theta}$, a
new observation with the likelihood $c'\, \theta^{a'} e^{-b'\theta}$ has the density
$c'\, D^{a+a'} M(-b-b') / D^a M(-b)$, which is the average of its likelihood over the posterior. It
is also the evidence of the new observation when the posterior is used as its prior. The prior has
only positive values and may be improper, $c > 0$, and $M$ is finite at $-b$ and at $-b - b'$. The
orders $a$ and $a'$ are any real numbers. If the evidence of the first observations or that of all
observations is infinite, Lean gives both sides the value 0.

```lean
Jumufraktiv.integral_kernel_posterior {μ : MeasureTheory.Measure ℝ} {a a' b b' c : ℝ}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hc : (0 : ℝ) < c)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)
  (hint' : MeasureTheory.Integrable (fun θ => Real.exp ((-b - b') * θ)) μ) (c' : ℝ) :
  ∫ (θ : ℝ), Jumufraktiv.kernel c' a' b' θ ∂Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b) =
    c' *
      (Jumufraktiv.caputoDeriv (a + a') (Jumufraktiv.priorMgf μ) (-b - b') /
        Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.integral_posterior`

### `Jumufraktiv.integral_prod_kernel_posterior`
<!-- Jumufraktiv.integral_prod_kernel_posterior | 9567560740963644184 | 2951526301166091894 -->

The joint predictive density of several new observations, which share the parameter. With the
likelihoods $c_i\, \theta^{a_i} e^{-b_i\theta}$ it is
$\big(\prod_i c_i\big)\, D^{a+A} M(-b-B) / D^a M(-b)$, where $A = \sum_i a_i$ and $B = \sum_i b_i$.
The conditions are those for one observation with the order $A$ and the rate $B$.

```lean
Jumufraktiv.integral_prod_kernel_posterior.{u_1} {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hc : (0 : ℝ) < c) (s : Finset ι) (c' a' b' : ι → ℝ)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)
  (hint' : MeasureTheory.Integrable (fun θ => Real.exp ((-b - ∑ i ∈ s, b' i) * θ)) μ) :
  ∫ (θ : ℝ), ∏ i ∈ s, Jumufraktiv.kernel (c' i) (a' i) (b' i) θ ∂Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b) =
    (∏ i ∈ s, c' i) *
      (Jumufraktiv.caputoDeriv (a + ∑ i ∈ s, a' i) (Jumufraktiv.priorMgf μ) (-b - ∑ i ∈ s, b' i) /
        Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel_posterior`, `Jumufraktiv.prod_kernel`

### `Jumufraktiv.caputoDeriv_priorMgf_posterior`
<!-- Jumufraktiv.caputoDeriv_priorMgf_posterior | 7026845187192207469 | 9360125070455102889 -->

The posterior as a prior. The derivative of real order $q$ of its moment-generating function at
$t$ is $D^{a+q} M(t - b) / D^a M(-b)$, where $M$ belongs to the first prior. The first prior has
only positive values and may be improper, $c > 0$, and $a$ is a real number. The function $M$ is
finite at $-b$ and at $t - b$, and the moment-generating function of the posterior is finite at $t$.
Where a derivative on the right belongs to an infinite integral, Lean gives both sides the value 0.

```lean
Jumufraktiv.caputoDeriv_priorMgf_posterior {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hc : (0 : ℝ) < c) (q : ℝ) {t : ℝ} (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)
  (hint' : MeasureTheory.Integrable (fun θ => Real.exp ((t - b) * θ)) μ)
  (hpost : MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b))) :
  Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b))) t =
    Jumufraktiv.caputoDeriv (a + q) (Jumufraktiv.priorMgf μ) (t - b) /
      Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integral_kernel_posterior`

### `Jumufraktiv.integral_integral_density`
<!-- Jumufraktiv.integral_integral_density | 1119285860 | 7978390462848698680 -->

A predictive density has the total 1. Let $f(y \mid \theta) \ge 0$ be a density in $y$ with
respect to a measure $\nu$, for almost every $\theta$ under a probability distribution $P$. Then
$\int\!\int f(y \mid \theta)\, P(d\theta)\, \nu(dy) = 1$. The function $f$ is measurable in $y$ and
$\theta$ together, and $\nu$ is s-finite, which means that it is a countable sum of finite measures.
For counts $\nu$ counts points and the integral over $y$ is a sum. The parameter can be a
vector.

```lean
Jumufraktiv.integral_integral_density.{u_2, u_3} {Ω : Type u_2} {Y : Type u_3} [MeasurableSpace Ω] [MeasurableSpace Y]
  {ν : MeasureTheory.Measure Y} [MeasureTheory.SFinite ν] {P : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure P] {f : Y → Ω → ℝ} (hf : Measurable (Function.uncurry f))
  (hf₀ : ∀ᵐ (θ : Ω) ∂P, ∀ᵐ (y : Y) ∂ν, (0 : ℝ) ≤ f y θ) (hf₁ : ∀ᵐ (θ : Ω) ∂P, ∫ (y : Y), f y θ ∂ν = (1 : ℝ)) :
  ∫ (y : Y), ∫ (θ : Ω), f y θ ∂P ∂ν = (1 : ℝ)
```

### `Jumufraktiv.integral_predictive_kernel`
<!-- Jumufraktiv.integral_predictive_kernel | 12091399407408580861 | 5131163671935178916 -->

The formula for the predictive density has the total 1. Let a new observation $y$ have the
likelihood $c(y)\, \theta^{a(y)} e^{-b(y)\theta}$, which for every $\theta > 0$ is a density in $y$
with respect to $\nu$, with $c(y) \ge 0$ and $b(y) \ge 0$. Then
$\int c(y)\, D^{a+a(y)} M(-b-b(y)) / D^a M(-b)\, \nu(dy) = 1$. The prior has only positive values,
is not the zero measure, and may be improper. The orders $a$ and $a(y)$ are any real numbers, the
first observations have the constant $c > 0$, $M$ is finite at $-b$, and the first evidence is
finite. The functions $c(y)$, $a(y)$ and $b(y)$ are measurable, and $\nu$ is s-finite, which means
that it is a countable sum of finite measures.

```lean
Jumufraktiv.integral_predictive_kernel.{u_2} {μ : MeasureTheory.Measure ℝ} {a b c : ℝ}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (hμ : μ ≠ (0 : MeasureTheory.Measure ℝ)) (hc : (0 : ℝ) < c)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)
  (hevid : MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ) {Y : Type u_2} [MeasurableSpace Y]
  {ν : MeasureTheory.Measure Y} [MeasureTheory.SFinite ν] {c' a' b' : Y → ℝ} (hmc : Measurable c') (hma : Measurable a')
  (hmb : Measurable b') (hc' : ∀ᵐ (y : Y) ∂ν, (0 : ℝ) ≤ c' y) (hb' : ∀ᵐ (y : Y) ∂ν, (0 : ℝ) ≤ b' y)
  (hdens : ∀ (θ : ℝ), (0 : ℝ) < θ → ∫ (y : Y), Jumufraktiv.kernel (c' y) (a' y) (b' y) θ ∂ν = (1 : ℝ)) :
  ∫ (y : Y),
      c' y *
        (Jumufraktiv.caputoDeriv (a + a' y) (Jumufraktiv.priorMgf μ) (-b - b' y) /
          Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)) ∂ν =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_integral_density`, `Jumufraktiv.integral_kernel_posterior`, `Jumufraktiv.isProbabilityMeasure_posterior_kernel_iff`

### `Jumufraktiv.hasSum_predictive_poisson`
<!-- Jumufraktiv.hasSum_predictive_poisson | 10922610515557569564 | 1657125564136526502 -->

The predictive probabilities of a new Poisson count with the mean $E\theta$ sum to 1,
$\sum_y \frac{E^y}{y!}\, D^{a+y} M(-b-E) / D^a M(-b) = 1$. The prior has only positive values, is
not the zero measure, and may be improper. The order $a$ is any real number, $c > 0$, $M$ is
finite at $-b$, and the evidence of the first observations is finite.

```lean
Jumufraktiv.hasSum_predictive_poisson {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hμ : μ ≠ (0 : MeasureTheory.Measure ℝ)) (hc : (0 : ℝ) < c)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)
  (hevid : MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ) (E : NNReal) :
  HasSum
    (fun y =>
      ↑E ^ y / ↑y.factorial *
        (Jumufraktiv.caputoDeriv (a + ↑y) (Jumufraktiv.priorMgf μ) (-b - ↑E) /
          Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)))
    (1 : ℝ)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_predictive_kernel`, `Jumufraktiv.poisson_eq_kernel`

### `Jumufraktiv.kernel_mul`
<!-- Jumufraktiv.kernel_mul | 13120178217942585789 | 5445212808117627767 -->

An observation that depends on the multiple $s\theta$ of the parameter, with a known $s \ge 0$.
Its likelihood $c\, (s\theta)^a e^{-b s\theta}$ has the same form in $\theta \ge 0$, with the
constant $c s^a$, the order $a$ and the rate $b s$. For $s = 0$ and $a < 0$ the likelihood is
infinite, and Lean gives it the value 0.

```lean
Jumufraktiv.kernel_mul (c a b : ℝ) {s θ : ℝ} (hs : (0 : ℝ) ≤ s) (hθ : (0 : ℝ) ≤ θ) :
  Jumufraktiv.kernel c a b (s * θ) = Jumufraktiv.kernel (c * s ^ a) a (b * s) θ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.integral_prod_kernel_mul`
<!-- Jumufraktiv.integral_prod_kernel_mul | 13655048744188160992 | 2291540957609218158 -->

The evidence of several observations that depend on known multiples $s_i\theta$ of one
parameter, with $s_i \ge 0$, is
$\big(\prod_i c_i s_i^{a_i}\big)\, D^A M\big(-\sum_i b_i s_i\big)$ with $A = \sum_i a_i$. The
prior has only positive values, and $M$ is finite at $-\sum_i b_i s_i$.

```lean
Jumufraktiv.integral_prod_kernel_mul.{u_1} {μ : MeasureTheory.Measure ℝ} {ι : Type u_1}
  (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) (S : Finset ι) (c a b s : ι → ℝ) (hs : ∀ i ∈ S, (0 : ℝ) ≤ s i)
  (hint : MeasureTheory.Integrable (fun θ => Real.exp ((-∑ i ∈ S, b i * s i) * θ)) μ) :
  ∫ (θ : ℝ), ∏ i ∈ S, Jumufraktiv.kernel (c i) (a i) (b i) (s i * θ) ∂μ =
    (∏ i ∈ S, c i * s i ^ a i) * Jumufraktiv.caputoDeriv (∑ i ∈ S, a i) (Jumufraktiv.priorMgf μ) (-∑ i ∈ S, b i * s i)
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_prod_kernel`, `Jumufraktiv.kernel_mul`

### `Jumufraktiv.posterior_const_mul`
<!-- Jumufraktiv.posterior_const_mul | 15555371817424459756 | 15046822919575923890 -->

A constant factor $k \ne 0$ of the likelihood does not change the posterior.

```lean
Jumufraktiv.posterior_const_mul.{u_2} {Ω : Type u_2} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {k : ℝ}
  (hk : k ≠ (0 : ℝ)) (L : Ω → ℝ) : (Jumufraktiv.posterior μ fun θ => k * L θ) = Jumufraktiv.posterior μ L
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.posterior_smul`
<!-- Jumufraktiv.posterior_smul | 13469824708071125354 | 1672486631903814053 -->

A prior multiplied by a constant $0 < K < \infty$ gives the same posterior, for every
likelihood. An improper prior is known only up to such a constant.

```lean
Jumufraktiv.posterior_smul.{u_2} {Ω : Type u_2} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {K : ENNReal}
  (hK : K ≠ (0 : ENNReal)) (hK' : K ≠ ⊤) (L : Ω → ℝ) : Jumufraktiv.posterior (K • μ) L = Jumufraktiv.posterior μ L
```

Rests on: `Jumufraktiv.posterior`

### `Jumufraktiv.exists_smul_evidence_eq`
<!-- Jumufraktiv.exists_smul_evidence_eq | 14192204741654925660 | 11721312734986240237 -->

The evidence under an improper prior is arbitrary, and the posterior is not. Let the evidence
$\int L\, d\mu$ be positive. For every $e > 0$ there is a constant $0 < K < \infty$ such that the
prior $K\mu$ has the evidence $e$ and the same posterior as $\mu$.

```lean
Jumufraktiv.exists_smul_evidence_eq.{u_2} {Ω : Type u_2} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {L : Ω → ℝ}
  (hL : (0 : ℝ) < ∫ (θ : Ω), L θ ∂μ) {e : ℝ} (he : (0 : ℝ) < e) :
  ∃ K,
    K ≠ (0 : ENNReal) ∧ K ≠ ⊤ ∧ ∫ (θ : Ω), L θ ∂K • μ = e ∧ Jumufraktiv.posterior (K • μ) L = Jumufraktiv.posterior μ L
```

Rests on: `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.posterior_smul`

## Jumufraktiv.Distribution

### `Jumufraktiv.incompleteMgf`
<!-- Jumufraktiv.incompleteMgf | 2028394329884813675 | 11851213429244710851 -->

The incomplete moment-generating function of the prior,
$M(t; u) = \int_{\theta \le u} e^{t\theta}\, \mu(d\theta)$.

```lean
Jumufraktiv.incompleteMgf (μ : MeasureTheory.Measure ℝ) (u t : ℝ) : ℝ :=
  ∫ (θ : ℝ) in Set.Iic u, Real.exp (t * θ) ∂μ
```

### `Jumufraktiv.measure_Iic_ne_top`
<!-- Jumufraktiv.measure_Iic_ne_top | 2338241661 | 1797430523473068713 -->

A prior with only positive values has finite mass on $\theta \le u$, for every $u$, if its
moment-generating function is finite at some $t$.

```lean
Jumufraktiv.measure_Iic_ne_top {μ : MeasureTheory.Measure ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ) {t : ℝ}
  (hint : MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) μ) (u : ℝ) : μ (Set.Iic u) ≠ ⊤
```

### `Jumufraktiv.integrableOn_kernel_Iic`
<!-- Jumufraktiv.integrableOn_kernel_Iic | 13956418757113553755 | 1750031614900440089 -->

The integral of $c\, \theta^a e^{-b\theta}$ over $\theta \le u$ is finite for every real
$a \ge 0$ and every $b$, positive or not. The prior has only positive values, and its mass on
$\theta \le u$ is finite.

```lean
Jumufraktiv.integrableOn_kernel_Iic {μ : MeasureTheory.Measure ℝ} {a u : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hu : μ (Set.Iic u) ≠ ⊤) (ha : (0 : ℝ) ≤ a) (c b : ℝ) :
  MeasureTheory.IntegrableOn (Jumufraktiv.kernel c a b) (Set.Iic u) μ
```

Rests on: `Jumufraktiv.kernel`

### `Jumufraktiv.caputoDeriv_incompleteMgf`
<!-- Jumufraktiv.caputoDeriv_incompleteMgf | 13152660539729768363 | 5207882528406852797 -->

The derivatives of the incomplete moment-generating function are
$D^a M(t; u) = \int_{\theta \le u} \theta^a e^{t\theta}\, \mu(d\theta)$ for every real $a$ and at
every $t$, positive or not. The prior has only positive values, and its mass on $\theta \le u$ is
finite. By `measure_Iic_ne_top` this is so whenever its moment-generating function is finite at some
point. The integral is finite for $a \ge 0$. For $a < 0$ it can be infinite close to $\theta = 0$,
and Lean then gives both sides the value 0.

```lean
Jumufraktiv.caputoDeriv_incompleteMgf {μ : MeasureTheory.Measure ℝ} {u : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hu : μ (Set.Iic u) ≠ ⊤) (a t : ℝ) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.incompleteMgf μ u) t = ∫ (θ : ℝ) in Set.Iic u, θ ^ a * Real.exp (t * θ) ∂μ
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.incompleteMgf`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integrableOn_kernel_Iic`

### `Jumufraktiv.posterior_real_Iic`
<!-- Jumufraktiv.posterior_real_Iic | 10263452657345616626 | 7115152175451724131 -->

The distribution function of the posterior. Under the likelihood $c\, \theta^a e^{-b\theta}$ the
posterior probability of $\theta \le u$ is $D^a M(-b; u) / D^a M(-b)$, where the numerator is the
derivative in $t$ of the incomplete moment-generating function at $t = -b$. The prior has only
positive values and may be improper, $c > 0$, $a$ is any real number, and $M$ is finite at $-b$. If
the evidence is infinite, Lean gives both sides the value 0.

```lean
Jumufraktiv.posterior_real_Iic {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hc : (0 : ℝ) < c) (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ) (u : ℝ) :
  (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b)).real (Set.Iic u) =
    Jumufraktiv.caputoDeriv a (Jumufraktiv.incompleteMgf μ u) (-b) /
      Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.incompleteMgf`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.integral_posterior`

### `Jumufraktiv.real_Ioc_of_quantiles`
<!-- Jumufraktiv.real_Ioc_of_quantiles | 615022152 | 1395726572390313426 -->

The equal-tailed interval. Let $l$ and $u$ be the quantiles of a distribution at the
probabilities $(1 - \alpha)/2$ and $(1 + \alpha)/2$, with $\alpha \ge 0$. Then the distribution
gives the probability $\alpha$ to $l < \theta \le u$ and the probability $(1 - \alpha)/2$ to each
side.

```lean
Jumufraktiv.real_Ioc_of_quantiles {P : MeasureTheory.Measure ℝ} {u : ℝ} [MeasureTheory.IsProbabilityMeasure P] {α l : ℝ}
  (hα : (0 : ℝ) ≤ α) (hl : P.real (Set.Iic l) = ((1 : ℝ) - α) / (2 : ℝ))
  (hu : P.real (Set.Iic u) = ((1 : ℝ) + α) / (2 : ℝ)) :
  P.real (Set.Ioc l u) = α ∧ P.real (Set.Ioi u) = ((1 : ℝ) - α) / (2 : ℝ)
```

### `Jumufraktiv.existsUnique_quantile`
<!-- Jumufraktiv.existsUnique_quantile | 5416958513489918050 | 17816165147829999015 -->

The posterior has exactly one quantile at every probability $0 < p < 1$. The prior has only
positive values, is not the zero measure, and may be improper. It gives no mass to a single point,
and no interval without mass lies between two parts of it. The likelihood is
$c\, \theta^a e^{-b\theta}$ with $c > 0$, and its evidence is finite.

```lean
Jumufraktiv.existsUnique_quantile {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hμ : μ ≠ (0 : MeasureTheory.Measure ℝ)) (hpoint : ∀ (x : ℝ), μ {x} = (0 : ENNReal))
  (hgap :
    ∀ (u v : ℝ),
      u < v → μ (Set.Iic u) ≠ (0 : ENNReal) → μ (Set.Ioi v) ≠ (0 : ENNReal) → μ (Set.Ioc u v) ≠ (0 : ENNReal))
  (hc : (0 : ℝ) < c) (hevid : MeasureTheory.Integrable (Jumufraktiv.kernel c a b) μ) {p : ℝ} (hp : (0 : ℝ) < p)
  (hp' : p < (1 : ℝ)) : ∃! u, (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b)).real (Set.Iic u) = p
```

Rests on: `Jumufraktiv.kernel`, `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.integral_kernel_pos_iff`, `Jumufraktiv.isProbabilityMeasure_posterior_iff`

### `Jumufraktiv.posterior_kernel_withDensity`
<!-- Jumufraktiv.posterior_kernel_withDensity | 16306678392796403195 | 12874069118253332413 -->

The density of the posterior under the likelihood $c\, \theta^a e^{-b\theta}$ is
$f(\theta)\, \theta^a e^{-b\theta} / D^a M(-b)$, where $f \ge 0$ is the density of the prior. The
constant $c > 0$ cancels. The prior has only positive values and may be improper, $a$ is any real
number, and $M$ is finite at $-b$. If the evidence is infinite, both sides are the zero
measure in Lean.

```lean
Jumufraktiv.posterior_kernel_withDensity {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} {f : ℝ → ℝ}
  (hf : ∀ (θ : ℝ), (0 : ℝ) ≤ f θ) (hmf : Measurable f)
  (hμ : μ = MeasureTheory.volume.withDensity fun θ => ENNReal.ofReal (f θ)) (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hc : (0 : ℝ) < c) (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ) :
  Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b) =
    MeasureTheory.volume.withDensity fun θ =>
      ENNReal.ofReal (f θ * (θ ^ a * Real.exp (-b * θ)) / Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.posterior_const_mul`, `Jumufraktiv.posterior_withDensity`

### `Jumufraktiv.integral_sub_pow_posterior`
<!-- Jumufraktiv.integral_sub_pow_posterior | 9886556991241207400 | 16035303750526641256 -->

The moments about a point $m$ from the moments about 0. Under the likelihood
$c\, \theta^a e^{-b\theta}$ and for a whole number $n$, the mean of $(\theta - m)^n$ over the
posterior is
$\sum_{j=0}^n \binom{n}{j} \frac{D^{a+j} M(-b)}{D^a M(-b)}\, (-m)^{n-j}$. With the mean
$m = D^{a+1} M(-b) / D^a M(-b)$ it is the central moment of order $n$. The prior has only positive
values and may be improper, $c > 0$, $a$ is any real number, $M$ is finite at $-b$, and the
posterior has a finite moment of order $n$.

```lean
Jumufraktiv.integral_sub_pow_posterior {μ : MeasureTheory.Measure ℝ} {a b c : ℝ} (hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)
  (hc : (0 : ℝ) < c) (hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ) (m : ℝ) {n : ℕ}
  (hmom : MeasureTheory.Integrable (fun θ => θ ^ n) (Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b))) :
  ∫ (θ : ℝ), (θ - m) ^ n ∂Jumufraktiv.posterior μ (Jumufraktiv.kernel c a b) =
    ∑ j ∈ Finset.range (n + (1 : ℕ)),
      ↑(n.choose j) *
          (Jumufraktiv.caputoDeriv (a + ↑j) (Jumufraktiv.priorMgf μ) (-b) /
            Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)) *
        (-m) ^ (n - j)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integrable_rpow_of_le`, `Jumufraktiv.integral_rpow_posterior`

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
<!-- Jumufraktiv.integral_pi_poisson_regression | 11611089983898651589 | 4605953236957125017 -->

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
The same happens if $M_j^{(A_j)}(-B_j)$ is infinite for a group with $A_j > 0$.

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

## Jumufraktiv.Linear

### `Jumufraktiv.LinearModel`
<!-- Jumufraktiv.LinearModel | 15422873958756472358 | 8591244701789258131 -->

The data of a model with several latent parameters. Observation $i$ has the parameter
$\beta_i = d_i + \sum_j R_{ij}\, \theta_j$ and the likelihood
$c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$. The set `expanded` holds the observations whose power
$\beta_i^{a_i}$ is multiplied out. Each other observation has one term in $\beta_i$, which `term`
names: `none` is the offset $d_i$, and `some j` is $R_{ij}\, \theta_j$. The results below assume the
conditions in `LinearModel.Valid`, except where they state weaker ones.

```lean
Jumufraktiv.LinearModel.{u_4, u_5} (ι : Type u_4) (G : Type u_5) : Type (max u_4 u_5)
Jumufraktiv.LinearModel.mk.{u_4, u_5} {ι : Type u_4} {G : Type u_5} (c a b d : ι → ℝ) (R : ι → G → ℝ)
  (expanded : Finset ι) (term : ι → Option G) : Jumufraktiv.LinearModel ι G
```

### `Jumufraktiv.LinearModel.slope`
<!-- Jumufraktiv.LinearModel.slope | 7838563569073613596 | 15780809154794463017 -->

The factor of one term of $\beta_i$. It is $d_i$ for the offset and $R_{ij}$ for the latent
parameter $j$.

```lean
Jumufraktiv.LinearModel.slope.{u_1, u_2} {ι : Type u_1} {G : Type u_2} (m : Jumufraktiv.LinearModel ι G) (i : ι)
  (o : Option G) : ℝ :=
  o.elim (m.d i) (m.R i)
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.LinearModel.Valid`
<!-- Jumufraktiv.LinearModel.Valid | 10100179946932950381 | 15100585974414982349 -->

The conditions on the data of a model. The offsets and the entries of the design matrix are not
negative. The order of each observation in `expanded` is a whole number, 0 included. Each other
observation has exactly one term that is not 0, and its order can be any real number.

```lean
Jumufraktiv.LinearModel.Valid.{u_1, u_2} {ι : Type u_1} {G : Type u_2} (m : Jumufraktiv.LinearModel ι G) : Prop
Jumufraktiv.LinearModel.Valid.mk.{u_1, u_2} {ι : Type u_1} {G : Type u_2} {m : Jumufraktiv.LinearModel ι G}
  (slope_nonneg : ∀ (i : ι) (o : Option G), (0 : ℝ) ≤ m.slope i o) (whole : ∀ i ∈ m.expanded, ∃ n, m.a i = ↑n)
  (term_ne_zero : ∀ i ∉ m.expanded, m.slope i (m.term i) ≠ (0 : ℝ))
  (eq_term : ∀ i ∉ m.expanded, ∀ (o : Option G), m.slope i o ≠ (0 : ℝ) → o = m.term i) : m.Valid
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.slope`

### `Jumufraktiv.LinearModel.param`
<!-- Jumufraktiv.LinearModel.param | 11787430865344682970 | 407102504893306583 -->

The parameter of one observation, $\beta_i = d_i + \sum_j R_{ij}\, \theta_j$.

```lean
Jumufraktiv.LinearModel.param.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype G] (m : Jumufraktiv.LinearModel ι G)
  (i : ι) (θ : G → ℝ) : ℝ :=
  m.d i + ∑ j, m.R i j * θ j
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.LinearModel.likelihood`
<!-- Jumufraktiv.LinearModel.likelihood | 8264462972043829987 | 8879682613024901955 -->

The likelihood of all observations, $\prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$.

```lean
Jumufraktiv.LinearModel.likelihood.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [Fintype G]
  (m : Jumufraktiv.LinearModel ι G) (θ : G → ℝ) : ℝ :=
  ∏ i, Jumufraktiv.kernel (m.c i) (m.a i) (m.b i) (m.param i θ)
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`

### `Jumufraktiv.LinearModel.order`
<!-- Jumufraktiv.LinearModel.order | 13915009523213825151 | 514243052678939419 -->

The order $A_j$ that the latent parameter $j$ gets from the observations of one term. It is the
sum of their orders $a_i$.

```lean
Jumufraktiv.LinearModel.order.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι] [DecidableEq G]
  (m : Jumufraktiv.LinearModel ι G) (j : G) : ℝ :=
  ∑ i with i ∉ m.expanded ∧ m.term i = some j, m.a i
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.LinearModel.rate`
<!-- Jumufraktiv.LinearModel.rate | 14125020644267730491 | 7413690047087605704 -->

The rate $B_j = \sum_i b_i R_{ij}$ of the latent parameter $j$, over all observations.

```lean
Jumufraktiv.LinearModel.rate.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] (m : Jumufraktiv.LinearModel ι G)
  (j : G) : ℝ :=
  ∑ i, m.b i * m.R i j
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.LinearModel.const`
<!-- Jumufraktiv.LinearModel.const | 83052443732070422 | 9296914827147006006 -->

The factor of the likelihood that does not depend on the latent parameters. It is
$\prod_i c_i e^{-b_i d_i}$ times $r_i^{a_i}$ for each observation with one term, where $r_i$ is the
factor of this term.

```lean
Jumufraktiv.LinearModel.const.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  (m : Jumufraktiv.LinearModel ι G) : ℝ :=
  (∏ i, m.c i * Real.exp (-m.b i * m.d i)) * ∏ i with i ∉ m.expanded, m.slope i (m.term i) ^ m.a i
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.slope`

### `Jumufraktiv.LinearModel.splits`
<!-- Jumufraktiv.LinearModel.splits | 9071623290795550578 | 17322875814965519490 -->

The ways to multiply out the powers. For an observation in `expanded`, $k_i$ says how many of
the $a_i$ factors $\beta_i$ contribute each of its terms, so that these numbers have the sum $a_i$.
For each other observation $k_i = 0$.

```lean
Jumufraktiv.LinearModel.splits.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι] [Fintype G]
  [DecidableEq G] (m : Jumufraktiv.LinearModel ι G) : Finset (ι → Option G → ℕ) :=
  Fintype.piFinset fun i => Finset.univ.piAntidiag (if i ∈ m.expanded then ⌊m.a i⌋₊ else (0 : ℕ))
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.LinearModel.coeff`
<!-- Jumufraktiv.LinearModel.coeff | 2530470275581785318 | 9892573127718750802 -->

The coefficient $w(k)$ of one way to multiply out the powers. For each observation it is the
multinomial coefficient of $k_i$ times the factors $d_i$ and $R_{ij}$, each to its power in
$k_i$.

```lean
Jumufraktiv.LinearModel.coeff.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [Fintype G]
  (m : Jumufraktiv.LinearModel ι G) (k : ι → Option G → ℕ) : ℝ :=
  ∏ i, ↑(Nat.multinomial Finset.univ (k i)) * ∏ o, m.slope i o ^ k i o
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.slope`

### `Jumufraktiv.LinearModel.power`
<!-- Jumufraktiv.LinearModel.power | 8311906804046434877 | 7061138043144115769 -->

The power of the latent parameter $j$ in one way to multiply out, $|k|_j = \sum_i k_{ij}$.

```lean
Jumufraktiv.LinearModel.power.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] (k : ι → Option G → ℕ) (j : G) : ℕ :=
  ∑ i, k i (some j)
```

### `Jumufraktiv.LinearModel.expansion`
<!-- Jumufraktiv.LinearModel.expansion | 16977481144290915585 | 10340534577418340506 -->

The sum $S(q, t) = \sum_k w(k) \prod_j D^{q_j + |k|_j} M_j(t_j)$ over the ways $k$ to multiply
out the powers. Here $M_j$ is the moment-generating function of the prior of the latent parameter
$j$. The sum has finitely many terms.

```lean
Jumufraktiv.LinearModel.expansion.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι] [Fintype G]
  [DecidableEq G] (m : Jumufraktiv.LinearModel ι G) (μ : G → MeasureTheory.Measure ℝ) (q t : G → ℝ) : ℝ :=
  ∑ k ∈ m.splits,
  m.coeff k *
    ∏ j, Jumufraktiv.caputoDeriv (q j + ↑(Jumufraktiv.LinearModel.power k j)) (Jumufraktiv.priorMgf (μ j)) (t j)
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`

### `Jumufraktiv.LinearModel.reach`
<!-- Jumufraktiv.LinearModel.reach | 3579313308853138851 | 9936766252390796816 -->

The largest power of the latent parameter $j$ when the powers are multiplied out. It is the sum
of the orders $a_i$ of the observations in `expanded` with $R_{ij} \ne 0$.

```lean
Jumufraktiv.LinearModel.reach.{u_1, u_2} {ι : Type u_1} {G : Type u_2} (m : Jumufraktiv.LinearModel ι G) (j : G) : ℝ :=
  ∑ i ∈ m.expanded with m.R i j ≠ (0 : ℝ), m.a i
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.LinearModel.likelihood_eq`
<!-- Jumufraktiv.LinearModel.likelihood_eq | 15991834048145115678 | 2106733506275800291 -->

The likelihood multiplied out. For $\theta_j > 0$,
$\prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}
= C \sum_k w(k) \prod_j \theta_j^{A_j + |k|_j} e^{-B_j \theta_j}$.
The sum is over the ways $k$ to multiply out the powers of the observations in `expanded`, and
$w(k)$ is the product of a multinomial coefficient and powers of $d_i$ and $R_{ij}$. The constant
$C$, the orders $A_j$ and the rates $B_j = \sum_i b_i R_{ij}$ do not depend on $k$. If every
observation is in `expanded`, then $C = \prod_i c_i e^{-b_i d_i}$ and $A_j = 0$.

```lean
Jumufraktiv.LinearModel.likelihood_eq.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι] [Fintype G]
  [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} {θ : G → ℝ} (hm : m.Valid) (hθ : ∀ (j : G), (0 : ℝ) < θ j) :
  m.likelihood θ =
    m.const *
      ∑ k ∈ m.splits,
        m.coeff k * ∏ j, θ j ^ (m.order j + ↑(Jumufraktiv.LinearModel.power k j)) * Real.exp (-m.rate j * θ j)
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.LinearModel.const`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.LinearModel.order`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.LinearModel.rate`

### `Jumufraktiv.LinearModel.integral_tilt_eq_sum`
<!-- Jumufraktiv.LinearModel.integral_tilt_eq_sum | 2674635908592860896 | 18363851818952660114 -->

The product of the likelihood with $\prod_j \theta_j^{q_j} e^{r_j \theta_j}$, integrated over
the independent priors, is
$C \sum_k w(k) \prod_j \int \theta^{q_j + A_j + |k|_j} e^{(r_j - B_j)\theta}\, \mu_j(d\theta)$. The
numbers $q_j$ and $r_j$ are any real numbers. Each prior is $\sigma$-finite and has only positive
values. The integral on the left is finite. If no $c_i$ is 0 and no prior is the zero measure, each
integral on the right whose coefficient $w(k)$ is not 0 is then finite too. The moment-generating
function of a prior can be infinite at $r_j - B_j$. An example is the improper density $1/\theta$,
for which the integral is finite at positive powers of $\theta$.

```lean
Jumufraktiv.LinearModel.integral_tilt_eq_sum.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} {μ : G → MeasureTheory.Measure ℝ} {q r : G → ℝ}
  [∀ (j : G), MeasureTheory.SigmaFinite (μ j)] (hm : m.Valid) (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (hint :
    MeasureTheory.Integrable (fun θ => (∏ j, θ j ^ q j * Real.exp (r j * θ j)) * m.likelihood θ)
      (MeasureTheory.Measure.pi μ)) :
  ∫ (θ : G → ℝ), (∏ j, θ j ^ q j * Real.exp (r j * θ j)) * m.likelihood θ ∂MeasureTheory.Measure.pi μ =
    m.const *
      ∑ k ∈ m.splits,
        m.coeff k *
          ∏ j,
            ∫ (x : ℝ),
              x ^ (q j + m.order j + ↑(Jumufraktiv.LinearModel.power k j)) * Real.exp ((r j - m.rate j) * x) ∂μ j
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.LinearModel.const`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.LinearModel.order`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.LinearModel.rate`

Proof uses: `Jumufraktiv.LinearModel.likelihood_eq`

### `Jumufraktiv.LinearModel.integral_tilt`
<!-- Jumufraktiv.LinearModel.integral_tilt | 16034888870368104363 | 4715719971699202030 -->

The sum in `integral_tilt_eq_sum` in terms of derivatives. The integral of
$\prod_j \theta_j^{q_j} e^{r_j \theta_j}$ times the likelihood is
$C\, S(q + A, r - B) = C \sum_k w(k) \prod_j D^{q_j + A_j + |k|_j} M_j(r_j - B_j)$.
The numbers $q_j$ and $r_j$ are any real numbers. Each prior has only positive values and may be
improper, and its moment-generating function $M_j$ is finite at $r_j - B_j$. The integral on the
left is finite. This last condition is needed, because Lean gives the value 0 to an infinite
integral and to an infinite term of the sum, which would leave the other terms on the right. The
theorem `integrable_tilt_iff` gives it as a condition on each prior.

```lean
Jumufraktiv.LinearModel.integral_tilt.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι] [Fintype G]
  [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} {μ : G → MeasureTheory.Measure ℝ} {q r : G → ℝ} (hm : m.Valid)
  (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (hM : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp ((r j - m.rate j) * x)) (μ j))
  (hint :
    MeasureTheory.Integrable (fun θ => (∏ j, θ j ^ q j * Real.exp (r j * θ j)) * m.likelihood θ)
      (MeasureTheory.Measure.pi μ)) :
  ∫ (θ : G → ℝ), (∏ j, θ j ^ q j * Real.exp (r j * θ j)) * m.likelihood θ ∂MeasureTheory.Measure.pi μ =
    m.const * m.expansion μ (fun j => q j + m.order j) fun j => r j - m.rate j
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.rate`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.LinearModel.const`, `Jumufraktiv.LinearModel.expansion`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`, `Jumufraktiv.LinearModel.order`

Proof uses: `Jumufraktiv.LinearModel.integral_tilt_eq_sum`, `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.LinearModel.integral_likelihood`
<!-- Jumufraktiv.LinearModel.integral_likelihood | 1492829917260983749 | 467834556813108344 -->

The evidence of a model with several latent parameters,
$\int \prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}\, \mu(d\theta)
= C \sum_k w(k) \prod_j D^{A_j + |k|_j} M_j(-B_j)$. Each prior has only positive values and may be
improper, and its moment-generating function $M_j$ is finite at $-B_j$, where
$B_j = \sum_i b_i R_{ij}$. The evidence is finite. The sum has no negative terms. An
observation with one term enters $A_j$ with its real order, and only the orders of the observations
in `expanded` have to be whole numbers.

```lean
Jumufraktiv.LinearModel.integral_likelihood.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} {μ : G → MeasureTheory.Measure ℝ} (hm : m.Valid)
  (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (hM : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp (-m.rate j * x)) (μ j))
  (hint : MeasureTheory.Integrable m.likelihood (MeasureTheory.Measure.pi μ)) :
  ∫ (θ : G → ℝ), m.likelihood θ ∂MeasureTheory.Measure.pi μ = m.const * m.expansion μ m.order fun j => -m.rate j
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.rate`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.LinearModel.const`, `Jumufraktiv.LinearModel.expansion`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`, `Jumufraktiv.LinearModel.order`

Proof uses: `Jumufraktiv.LinearModel.integral_tilt`

### `Jumufraktiv.LinearModel.integrable_tilt_iff`
<!-- Jumufraktiv.LinearModel.integrable_tilt_iff | 10833879331768862625 | 7775542566555333559 -->

When the integral in `integral_tilt` is finite. Let $E_j$ be the sum of the orders $a_i$ of the
observations in `expanded` with $R_{ij} \ne 0$. Then
$\int \prod_j \theta_j^{q_j} e^{r_j \theta_j} \prod_i c_i\, \beta_i^{a_i} e^{-b_i \beta_i}\,
\mu(d\theta)$ is finite exactly when
$\int \theta^{q_j + A_j + E_j} e^{(r_j - B_j)\theta}\, \mu_j(d\theta)$ is finite for every $j$.
The evidence is the case $q = r = 0$. The orders of the observations in `expanded` are any real
numbers $a_i \ge 0$, so the result also covers orders that are not whole, for which
`integral_tilt` has no formula. Each other observation has at most one term that is not 0. The
offsets and the entries of the design matrix are not negative, and no $\beta_i$ is identically 0.
Each $c_i$ is positive. Each prior has only positive values and is not the zero measure, its
moment-generating function is finite at $r_j - B_j$, and $q_j + A_j \ge 0$. The integral for $j$
is always finite if this moment-generating function is finite at some point above $r_j - B_j$.

```lean
Jumufraktiv.LinearModel.integrable_tilt_iff.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} {μ : G → MeasureTheory.Measure ℝ} {q r : G → ℝ}
  (hc : ∀ (i : ι), (0 : ℝ) < m.c i) (h0 : ∀ (i : ι) (o : Option G), (0 : ℝ) ≤ m.slope i o)
  (ha : ∀ i ∈ m.expanded, (0 : ℝ) ≤ m.a i)
  (hone : ∀ i ∉ m.expanded, ∀ (o : Option G), m.slope i o ≠ (0 : ℝ) → o = m.term i)
  (hterm : ∀ (i : ι), ∃ o, m.slope i o ≠ (0 : ℝ)) (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (hμ : ∀ (j : G), μ j ≠ (0 : MeasureTheory.Measure ℝ))
  (hM : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp ((r j - m.rate j) * x)) (μ j))
  (hq : ∀ (j : G), (0 : ℝ) ≤ q j + m.order j) :
  MeasureTheory.Integrable (fun θ => (∏ j, θ j ^ q j * Real.exp (r j * θ j)) * m.likelihood θ)
      (MeasureTheory.Measure.pi μ) ↔
    ∀ (j : G),
      MeasureTheory.Integrable (fun x => x ^ (q j + m.order j + m.reach j) * Real.exp ((r j - m.rate j) * x)) (μ j)
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.rate`, `Jumufraktiv.LinearModel.order`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.LinearModel.reach`

Proof uses: `Jumufraktiv.integrable_rpow_of_le`

### `Jumufraktiv.LinearModel.poly`
<!-- Jumufraktiv.LinearModel.poly | 7967548996922466797 | 13521077833101920108 -->

The product $\prod_i \big(d_i + \sum_j R_{ij}\, X_j\big)^{a_i}$ over the observations in
`expanded`, as a polynomial in one variable $X_j$ for each latent parameter.

```lean
Jumufraktiv.LinearModel.poly.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype G] (m : Jumufraktiv.LinearModel ι G) :
  MvPolynomial G ℝ :=
  ∏ i ∈ m.expanded, (MvPolynomial.C (m.d i) + ∑ j, MvPolynomial.C (m.R i j) * MvPolynomial.X j) ^ ⌊m.a i⌋₊
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.LinearModel.coeff_poly`
<!-- Jumufraktiv.LinearModel.coeff_poly | 12005292819580849493 | 4527381941047933321 -->

The coefficient of $\prod_j X_j^{p_j}$ in the product
$\prod_i \big(d_i + \sum_j R_{ij}\, X_j\big)^{a_i}$ over the observations in `expanded`. It is the
sum of the $w(k)$ over the ways $k$ to multiply out the powers with $|k| = p$.

```lean
Jumufraktiv.LinearModel.coeff_poly.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι] [Fintype G]
  [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} (p : G →₀ ℕ) :
  m.poly.coeff p = ∑ k ∈ m.splits with Jumufraktiv.LinearModel.power k = ⇑p, m.coeff k
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.poly`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.LinearModel.slope`

### `Jumufraktiv.LinearModel.expansion_eq_sum_coeff`
<!-- Jumufraktiv.LinearModel.expansion_eq_sum_coeff | 4366059111598701158 | 1487993312568934579 -->

The sum $S(q, t)$ with equal powers collected. It is
$\sum_p w_p \prod_j D^{q_j + p_j} M_j(t_j)$, where $w_p$ is the coefficient of $\prod_j X_j^{p_j}$
in the product $\prod_i \big(d_i + \sum_j R_{ij}\, X_j\big)^{a_i}$ over the observations in
`expanded`. The coefficients that are 0 are left out.

```lean
Jumufraktiv.LinearModel.expansion_eq_sum_coeff.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} (hm : m.Valid) (μ : G → MeasureTheory.Measure ℝ)
  (q t : G → ℝ) :
  m.expansion μ q t =
    ∑ p ∈ m.poly.support,
      m.poly.coeff p * ∏ j, Jumufraktiv.caputoDeriv (q j + ↑(p j)) (Jumufraktiv.priorMgf (μ j)) (t j)
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.expansion`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`, `Jumufraktiv.LinearModel.poly`

Proof uses: `Jumufraktiv.LinearModel.coeff_poly`

### `Jumufraktiv.LinearModel.le_reach_of_mem_support`
<!-- Jumufraktiv.LinearModel.le_reach_of_mem_support | 16498861018412405540 | 5348187750398388935 -->

No power of $\theta_j$ in the collected sum is above the sum of the orders $a_i$ of the
observations in `expanded` with $R_{ij} \ne 0$. All coefficients fit in an array whose length along
each latent parameter is one plus this number.

```lean
Jumufraktiv.LinearModel.le_reach_of_mem_support.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} (hm : m.Valid) {p : G →₀ ℕ} (hp : p ∈ m.poly.support)
  (j : G) : ↑(p j) ≤ m.reach j
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.poly`, `Jumufraktiv.LinearModel.reach`

Proof uses: `Jumufraktiv.LinearModel.coeff_poly`

### `Jumufraktiv.LinearModel.coeff_linear_mul`
<!-- Jumufraktiv.LinearModel.coeff_linear_mul | 394796244 | 15560626089429518903 -->

One step of the computation of the coefficients. The coefficient of $\prod_j X_j^{p_j}$ in
$\big(d + \sum_j r_j X_j\big)\, Q$ is $d\, Q_p + \sum_{j:\, p_j > 0} r_j\, Q_{p - e_j}$, where
$Q_p$ is the coefficient in $Q$ and $p - e_j$ has the power of $X_j$ lowered by 1.

```lean
Jumufraktiv.LinearModel.coeff_linear_mul.{u_2} {G : Type u_2} [Fintype G] (d : ℝ) (r : G → ℝ) (Q : MvPolynomial G ℝ)
  (p : G →₀ ℕ) :
  ((MvPolynomial.C d + ∑ j, MvPolynomial.C (r j) * MvPolynomial.X j) * Q).coeff p =
    d * Q.coeff p + ∑ j, if p j = (0 : ℕ) then (0 : ℝ) else r j * Q.coeff (p - Finsupp.single j (1 : ℕ))
```

### `Jumufraktiv.LinearModel.poisson`
<!-- Jumufraktiv.LinearModel.poisson | 6190539975669774241 | 620357600173848899 -->

The model of independent Poisson counts $y_i$ with means $E_i \beta_i$, where $E_i$ is an
exposure and $\beta_i = d_i + \sum_j R_{ij}\, \theta_j$. It has $c_i = E_i^{y_i} / y_i!$,
$a_i = y_i$ and $b_i = E_i$, and the power of every observation is multiplied out.

```lean
Jumufraktiv.LinearModel.poisson.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] (E d : ι → NNReal)
  (R : ι → G → NNReal) (y : ι → ℕ) : Jumufraktiv.LinearModel ι G :=
  { c := fun i => ↑(E i) ^ y i / ↑(y i).factorial, a := fun i => ↑(y i), b := fun i => ↑(E i), d := fun i => ↑(d i),
  R := fun i j => ↑(R i j), expanded := Finset.univ, term := fun x => none }
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.LinearModel.integral_poisson`
<!-- Jumufraktiv.LinearModel.integral_poisson | 18255858631033362721 | 4479335916649755063 -->

The evidence of independent Poisson counts $y_i$ with means
$E_i \big(d_i + \sum_j R_{ij}\, \theta_j\big)$. It is
$\prod_i \frac{E_i^{y_i}}{y_i!} e^{-E_i d_i} \sum_k w(k) \prod_j M_j^{(|k|_j)}(-B_j)$ with
$B_j = \sum_i E_i R_{ij}$. For count $i$, $k_i$ says how many of its $y_i$ events come from the
offset and from each latent parameter, and the sum is over all ways to divide the events. The
exposures, the offsets and the entries of the design matrix are not negative. Each prior has only
positive values and may be improper, its moment-generating function $M_j$ is finite at $-B_j$, and
the evidence is finite.

```lean
Jumufraktiv.LinearModel.integral_poisson.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {μ : G → MeasureTheory.Measure ℝ} (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (E d : ι → NNReal) (R : ι → G → NNReal) (y : ι → ℕ)
  (hM : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp ((-∑ i, ↑(E i) * ↑(R i j)) * x)) (μ j))
  (hint :
    MeasureTheory.Integrable
      (fun θ => ∏ i, (ProbabilityTheory.poissonMeasure (E i * (d i + ∑ j, R i j * (θ j).toNNReal))).real {y i})
      (MeasureTheory.Measure.pi μ)) :
  ∫ (θ : G → ℝ),
      ∏ i,
        (ProbabilityTheory.poissonMeasure (E i * (d i + ∑ j, R i j * (θ j).toNNReal))).real
          {y i} ∂MeasureTheory.Measure.pi μ =
    (∏ i, ↑(E i) ^ y i / ↑(y i).factorial * Real.exp (-↑(E i) * ↑(d i))) *
      (Jumufraktiv.LinearModel.poisson E d R y).expansion μ (0 : G → ℝ) fun j => -∑ i, ↑(E i) * ↑(R i j)
```

Rests on: `Jumufraktiv.LinearModel.expansion`, `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`, `Jumufraktiv.LinearModel.poisson`

Proof uses: `Jumufraktiv.LinearModel.integral_likelihood`, `Jumufraktiv.poisson_eq_kernel`

### `Jumufraktiv.LinearModel.integral_poisson_of_isFiniteMeasure`
<!-- Jumufraktiv.LinearModel.integral_poisson_of_isFiniteMeasure | 4372158310862652591 | 11780295475151369899 -->

The same formula for priors of finite mass on positive values, such as probability
distributions. No other condition is needed, since $-B_j \le 0$ and every probability is at
most 1.

```lean
Jumufraktiv.LinearModel.integral_poisson_of_isFiniteMeasure.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι]
  [DecidableEq ι] [Fintype G] [DecidableEq G] {μ : G → MeasureTheory.Measure ℝ}
  [∀ (j : G), MeasureTheory.IsFiniteMeasure (μ j)] (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x) (E d : ι → NNReal)
  (R : ι → G → NNReal) (y : ι → ℕ) :
  ∫ (θ : G → ℝ),
      ∏ i,
        (ProbabilityTheory.poissonMeasure (E i * (d i + ∑ j, R i j * (θ j).toNNReal))).real
          {y i} ∂MeasureTheory.Measure.pi μ =
    (∏ i, ↑(E i) ^ y i / ↑(y i).factorial * Real.exp (-↑(E i) * ↑(d i))) *
      (Jumufraktiv.LinearModel.poisson E d R y).expansion μ (0 : G → ℝ) fun j => -∑ i, ↑(E i) * ↑(R i j)
```

Rests on: `Jumufraktiv.LinearModel.expansion`, `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`, `Jumufraktiv.LinearModel.poisson`

Proof uses: `Jumufraktiv.LinearModel.integral_poisson`, `Jumufraktiv.integrable_exp_of_nonpos`, `Jumufraktiv.poisson_eq_kernel`

## Jumufraktiv.LinearPosterior

### `Jumufraktiv.integral_clusters`
<!-- Jumufraktiv.integral_clusters | 434670707 | 230094002281147608 -->

The evidence is a product over clusters, for any likelihood functions. The latent parameters are
divided into clusters, where $p(j)$ is the cluster of $\theta_j$. The likelihood of observation $i$
is a constant $C_i$ times one factor $f_{i\kappa}$ for each cluster $\kappa$, which depends on the
parameters of this cluster. An observation that involves one cluster has the factor 1 for each
other cluster, and an observation without a latent parameter is a constant. Then
$\int \prod_i C_i \prod_\kappa f_{i\kappa}(\theta_\kappa)\, \mu(d\theta)
= \prod_i C_i \prod_\kappa \int \prod_i f_{i\kappa}(\theta_\kappa)\, \mu_\kappa(d\theta_\kappa)$.
The priors of the latent parameters are independent and $\sigma$-finite, and may be improper. Lean
gives an integral that is not finite the value 0.

```lean
Jumufraktiv.integral_clusters.{u_1, u_2, u_3} {ι : Type u_1} {G : Type u_2} {K : Type u_3} [Fintype ι] [Fintype G]
  [Fintype K] [DecidableEq K] {μ : G → MeasureTheory.Measure ℝ} [∀ (j : G), MeasureTheory.SigmaFinite (μ j)] (p : G → K)
  (C : ι → ℝ) (f : ι → (κ : K) → ({ j // p j = κ } → ℝ) → ℝ) :
  ∫ (θ : G → ℝ), ∏ i, C i * ∏ κ, f i κ fun j => θ ↑j ∂MeasureTheory.Measure.pi μ =
    (∏ i, C i) * ∏ κ, ∫ (x : { j // p j = κ } → ℝ), ∏ i, f i κ x ∂MeasureTheory.Measure.pi fun j => μ ↑j
```

### `Jumufraktiv.integral_linear_clusters`
<!-- Jumufraktiv.integral_linear_clusters | 644196374093615530 | 11297457420597610734 -->

The clusters of a model with the parameters $\beta_i = d_i + \sum_j R_{ij}\, \theta_j$ and the
likelihoods $c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$ of any real orders. The label $q(i) = \kappa$
says that every latent parameter with $R_{ij} \ne 0$ is in the cluster $\kappa$. An observation
without a label has the order 0 or no latent parameter. The evidence is then a product with the
factor $c_i\, d_i^{a_i} e^{-b_i d_i}$ for each observation without a label and one factor for each
cluster. The factor of a cluster is the evidence of the observations with its label. It also holds
$e^{-b_i \sum_j R_{ij} \theta_j}$, with the sum over the cluster, for each observation $i$ without a
label. Such an observation can involve several clusters, since its power $\beta_i^0$ is 1.

```lean
Jumufraktiv.integral_linear_clusters.{u_1, u_2, u_3} {ι : Type u_1} {G : Type u_2} {K : Type u_3} [Fintype ι]
  [Fintype G] [Fintype K] [DecidableEq K] {μ : G → MeasureTheory.Measure ℝ} [∀ (j : G), MeasureTheory.SigmaFinite (μ j)]
  (c a b d : ι → ℝ) (R : ι → G → ℝ) (p : G → K) (q : ι → Option K)
  (hq : ∀ (i : ι) (κ : K), q i = some κ → ∀ (j : G), R i j ≠ (0 : ℝ) → p j = κ)
  (hq0 : ∀ (i : ι), q i = none → a i = (0 : ℝ) ∨ ∀ (j : G), R i j = (0 : ℝ)) :
  ∫ (θ : G → ℝ), ∏ i, Jumufraktiv.kernel (c i) (a i) (b i) (d i + ∑ j, R i j * θ j) ∂MeasureTheory.Measure.pi μ =
    (∏ i with q i = none, Jumufraktiv.kernel (c i) (a i) (b i) (d i)) *
      ∏ κ,
        ∫ (x : { j // p j = κ } → ℝ),
          (∏ i with q i = some κ, Jumufraktiv.kernel (c i) (a i) (b i) (d i + ∑ j, R i ↑j * x j)) *
            ∏ i with q i = none, Real.exp (-b i * ∑ j, R i ↑j * x j) ∂MeasureTheory.Measure.pi fun j => μ ↑j
```

Rests on: `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.integral_clusters`

### `Jumufraktiv.LinearModel.integral_tilt_posterior`
<!-- Jumufraktiv.LinearModel.integral_tilt_posterior | 15502858720372503692 | 2365661024497219050 -->

A posterior expectation as a ratio of two sums,
$\mathbb{E}\big[\prod_j \theta_j^{q_j} e^{r_j \theta_j} \mid y\big]
= \frac{S(q + A, r - B)}{S(A, -B)}$ with
$S(q, t) = \sum_k w(k) \prod_j D^{q_j + |k|_j} M_j(t_j)$. The case $r = 0$ gives the joint moments
of any real orders $q_j$, and $q = 0$ gives the joint moment-generating function. Each
$c_i$ is positive. Each prior has only positive values and may be improper, and its
moment-generating function $M_j$ is finite at $-B_j$ and at $r_j - B_j$. The evidence is finite, and
so is the integral of $\prod_j \theta_j^{q_j} e^{r_j \theta_j}$ times the likelihood. The theorem
`integrable_tilt_iff` states these two conditions for each prior.

```lean
Jumufraktiv.LinearModel.integral_tilt_posterior.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} {μ : G → MeasureTheory.Measure ℝ} {q r : G → ℝ}
  (hm : m.Valid) (hc : ∀ (i : ι), (0 : ℝ) < m.c i) (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (hM : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp (-m.rate j * x)) (μ j))
  (hMr : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp ((r j - m.rate j) * x)) (μ j))
  (hint : MeasureTheory.Integrable m.likelihood (MeasureTheory.Measure.pi μ))
  (hintq :
    MeasureTheory.Integrable (fun θ => (∏ j, θ j ^ q j * Real.exp (r j * θ j)) * m.likelihood θ)
      (MeasureTheory.Measure.pi μ)) :
  ∫ (θ : G → ℝ),
      ∏ j, θ j ^ q j * Real.exp (r j * θ j) ∂Jumufraktiv.posterior (MeasureTheory.Measure.pi μ) m.likelihood =
    (m.expansion μ (fun j => q j + m.order j) fun j => r j - m.rate j) / m.expansion μ m.order fun j => -m.rate j
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.rate`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.posterior`, `Jumufraktiv.LinearModel.expansion`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`, `Jumufraktiv.LinearModel.order`

Proof uses: `Jumufraktiv.LinearModel.integral_likelihood`, `Jumufraktiv.LinearModel.integral_tilt`, `Jumufraktiv.LinearModel.likelihood_eq`, `Jumufraktiv.integral_posterior`

### `Jumufraktiv.LinearModel.integral_rpow_posterior`
<!-- Jumufraktiv.LinearModel.integral_rpow_posterior | 4815655215479640284 | 3253504222740095074 -->

The joint posterior moment of the real orders $q_j$,
$\mathbb{E}\big[\prod_j \theta_j^{q_j} \mid y\big] = S(q + A, -B) / S(A, -B)$. The conditions are
those of `integral_tilt_posterior` with $r = 0$. Negative orders give ratios of latent
parameters.

```lean
Jumufraktiv.LinearModel.integral_rpow_posterior.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} {μ : G → MeasureTheory.Measure ℝ} {q : G → ℝ}
  (hm : m.Valid) (hc : ∀ (i : ι), (0 : ℝ) < m.c i) (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (hM : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp (-m.rate j * x)) (μ j))
  (hint : MeasureTheory.Integrable m.likelihood (MeasureTheory.Measure.pi μ))
  (hintq : MeasureTheory.Integrable (fun θ => (∏ j, θ j ^ q j) * m.likelihood θ) (MeasureTheory.Measure.pi μ)) :
  ∫ (θ : G → ℝ), ∏ j, θ j ^ q j ∂Jumufraktiv.posterior (MeasureTheory.Measure.pi μ) m.likelihood =
    (m.expansion μ (fun j => q j + m.order j) fun j => -m.rate j) / m.expansion μ m.order fun j => -m.rate j
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.rate`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.posterior`, `Jumufraktiv.LinearModel.expansion`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`, `Jumufraktiv.LinearModel.order`

Proof uses: `Jumufraktiv.LinearModel.integral_tilt_posterior`

### `Jumufraktiv.LinearModel.integral_exp_posterior`
<!-- Jumufraktiv.LinearModel.integral_exp_posterior | 10232457050582058543 | 15848781443066896626 -->

The joint moment-generating function of the posterior,
$\mathbb{E}\big[e^{\sum_j r_j \theta_j} \mid y\big] = S(A, r - B) / S(A, -B)$. The conditions are
those of `integral_tilt_posterior` with $q = 0$.

```lean
Jumufraktiv.LinearModel.integral_exp_posterior.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι] [DecidableEq ι]
  [Fintype G] [DecidableEq G] {m : Jumufraktiv.LinearModel ι G} {μ : G → MeasureTheory.Measure ℝ} {r : G → ℝ}
  (hm : m.Valid) (hc : ∀ (i : ι), (0 : ℝ) < m.c i) (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (hM : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp (-m.rate j * x)) (μ j))
  (hMr : ∀ (j : G), MeasureTheory.Integrable (fun x => Real.exp ((r j - m.rate j) * x)) (μ j))
  (hint : MeasureTheory.Integrable m.likelihood (MeasureTheory.Measure.pi μ))
  (hintr :
    MeasureTheory.Integrable (fun θ => Real.exp (∑ j, r j * θ j) * m.likelihood θ) (MeasureTheory.Measure.pi μ)) :
  ∫ (θ : G → ℝ), Real.exp (∑ j, r j * θ j) ∂Jumufraktiv.posterior (MeasureTheory.Measure.pi μ) m.likelihood =
    (m.expansion μ m.order fun j => r j - m.rate j) / m.expansion μ m.order fun j => -m.rate j
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.rate`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.posterior`, `Jumufraktiv.LinearModel.expansion`, `Jumufraktiv.LinearModel.splits`, `Jumufraktiv.LinearModel.coeff`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.LinearModel.power`, `Jumufraktiv.priorMgf`, `Jumufraktiv.LinearModel.order`

Proof uses: `Jumufraktiv.LinearModel.integral_tilt_posterior`

### `Jumufraktiv.LinearModel.isProbabilityMeasure_posterior_iff`
<!-- Jumufraktiv.LinearModel.isProbabilityMeasure_posterior_iff | 4795739636226523058 | 3906217600142923826 -->

The joint posterior is a probability distribution exactly when the evidence is finite. The
orders $a_i$ are any real numbers, whole or not. The offsets and the entries of the design matrix
are not negative, and no $\beta_i$ is identically 0. Each $c_i$ is positive. Each prior is
$\sigma$-finite, has only positive values, and is not the zero measure. It may be improper.

```lean
Jumufraktiv.LinearModel.isProbabilityMeasure_posterior_iff.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype ι]
  [Fintype G] {m : Jumufraktiv.LinearModel ι G} {μ : G → MeasureTheory.Measure ℝ}
  [∀ (j : G), MeasureTheory.SigmaFinite (μ j)] (hc : ∀ (i : ι), (0 : ℝ) < m.c i)
  (h0 : ∀ (i : ι) (o : Option G), (0 : ℝ) ≤ m.slope i o) (hterm : ∀ (i : ι), ∃ o, m.slope i o ≠ (0 : ℝ))
  (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x) (hμ : ∀ (j : G), μ j ≠ (0 : MeasureTheory.Measure ℝ)) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.posterior (MeasureTheory.Measure.pi μ) m.likelihood) ↔
    MeasureTheory.Integrable m.likelihood (MeasureTheory.Measure.pi μ)
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.posterior`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`

Proof uses: `Jumufraktiv.isProbabilityMeasure_posterior_iff`

### `Jumufraktiv.map_eval_posterior`
<!-- Jumufraktiv.map_eval_posterior | 14428772701026936794 | 5776390007904004140 -->

The posterior of one latent parameter when the likelihood splits. Let the likelihood be
$F(\theta_j)$ times a function $H$ of the other latent parameters, for almost every $\theta$ under
the prior. $F$ and $H$ are nonnegative, and $F$, $H$ and the likelihood are measurable. The priors
are independent and $\sigma$-finite, and the evidence is finite and not 0. Then the distribution of
$\theta_j$ under the joint posterior is the posterior under its own prior and the likelihood
$F$.

```lean
Jumufraktiv.map_eval_posterior.{u_2} {G : Type u_2} [Fintype G] [DecidableEq G] {μ : G → MeasureTheory.Measure ℝ}
  [∀ (j : G), MeasureTheory.SigmaFinite (μ j)] (j : G) {L : (G → ℝ) → ℝ} {F : ℝ → ℝ} {H : ({ l // l ≠ j } → ℝ) → ℝ}
  (hL : Measurable L) (hF : Measurable F) (hH : Measurable H) (hF0 : (0 : ℝ → ℝ) ≤ᵐ[μ j] F)
  (hH0 : (0 : ({ l // l ≠ j } → ℝ) → ℝ) ≤ᵐ[MeasureTheory.Measure.pi fun l => μ ↑l] H)
  (hLFH : ∀ᵐ (θ : G → ℝ) ∂MeasureTheory.Measure.pi μ, L θ = F (θ j) * H fun l => θ ↑l)
  (hne : ∫ (θ : G → ℝ), L θ ∂MeasureTheory.Measure.pi μ ≠ (0 : ℝ)) :
  MeasureTheory.Measure.map (fun θ => θ j) (Jumufraktiv.posterior (MeasureTheory.Measure.pi μ) L) =
    Jumufraktiv.posterior (μ j) F
```

Rests on: `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.isProbabilityMeasure_posterior_iff`

### `Jumufraktiv.LinearModel.map_eval_posterior`
<!-- Jumufraktiv.LinearModel.map_eval_posterior | 14234516441760420205 | 1665310347818014623 -->

The posterior of one latent parameter in the model with the likelihoods
$c_i\, \beta_i^{a_i} e^{-b_i \beta_i}$. Let $R_{ij} = 0$ for every observation in `expanded` of
positive order. So each observation of an order other than 0 that involves $\theta_j$ has no offset
and no other latent parameter. Then the posterior of $\theta_j$ is the posterior under its own prior
and the likelihood $\theta^{A_j} e^{-B_j \theta}$ of one parameter. Here $A_j$ is the sum of the
orders of the observations with the one term $R_{ij}\, \theta_j$, and $B_j = \sum_i b_i R_{ij}$.
Each $c_i$ is positive, and the evidence is finite and not 0. Each prior is $\sigma$-finite and has
only positive values, and may be improper.

```lean
Jumufraktiv.LinearModel.map_eval_posterior.{u_1, u_2} {ι : Type u_1} {G : Type u_2} [Fintype G] [DecidableEq G]
  {μ : G → MeasureTheory.Measure ℝ} [Fintype ι] [DecidableEq ι] {m : Jumufraktiv.LinearModel ι G}
  [∀ (j : G), MeasureTheory.SigmaFinite (μ j)] (hm : m.Valid) (hc : ∀ (i : ι), (0 : ℝ) < m.c i)
  (hpos : ∀ (j : G), ∀ᵐ (x : ℝ) ∂μ j, (0 : ℝ) < x)
  (hne : ∫ (θ : G → ℝ), m.likelihood θ ∂MeasureTheory.Measure.pi μ ≠ (0 : ℝ)) (j : G)
  (hj : ∀ i ∈ m.expanded, m.a i ≠ (0 : ℝ) → m.R i j = (0 : ℝ)) :
  MeasureTheory.Measure.map (fun θ => θ j) (Jumufraktiv.posterior (MeasureTheory.Measure.pi μ) m.likelihood) =
    Jumufraktiv.posterior (μ j) (Jumufraktiv.kernel (1 : ℝ) (m.order j) (m.rate j))
```

Rests on: `Jumufraktiv.LinearModel`, `Jumufraktiv.LinearModel.Valid`, `Jumufraktiv.LinearModel.slope`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.posterior`, `Jumufraktiv.LinearModel.order`, `Jumufraktiv.LinearModel.rate`

Proof uses: `Jumufraktiv.LinearModel.likelihood_eq`, `Jumufraktiv.map_eval_posterior`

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
<!-- Jumufraktiv.posterior_gammaMeasure | 329623020407221171 | 412291039366856041 -->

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
<!-- Jumufraktiv.posterior_prod_poisson_gammaMeasure | 905807000305399660 | 8965855241227234252 -->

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
<!-- Jumufraktiv.betaPrimeMeasure | 11357307425530977443 | 5476300352924916648 -->

The beta-prime prior with shapes $a, b > 0$ and scale $s > 0$, the distribution on the positive
numbers with the density above.

```lean
Jumufraktiv.betaPrimeMeasure (a b s : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.densityMeasure (Set.Ioi (0 : ℝ)) (Jumufraktiv.betaPrimePDF a b s)
```

Rests on: `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`

### `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`
<!-- Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure | 12693650803963573879 | 8927544812892552178 -->

The beta-prime prior is a probability distribution for shapes $a, b > 0$ and a scale $s > 0$.
The substitution $\theta = s\, u / (1 - u)$ turns its density into that of the beta distribution.

```lean
Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure {a b s : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.betaPrimeMeasure a b s)
```

Rests on: `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`

### `Jumufraktiv.caputoDeriv_betaPrimeMeasure`
<!-- Jumufraktiv.caputoDeriv_betaPrimeMeasure | 16151240177599603814 | 15790841895277565730 -->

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

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`, `Jumufraktiv.tricomiU`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integrable_exp_of_nonpos`, `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`

### `Jumufraktiv.integral_rpow_betaPrimeMeasure`
<!-- Jumufraktiv.integral_rpow_betaPrimeMeasure | 16825629547988813448 | 13799254912028535527 -->

The moment of real order $q$ of the beta-prime prior with shapes $a, b > 0$ and scale $s > 0$ is
$\int \theta^q\, \mu(d\theta) = s^q\, \frac{\Gamma(a + q)\, \Gamma(b - q)}{\Gamma(a)\, \Gamma(b)}$
for $-a < q < b$.

```lean
Jumufraktiv.integral_rpow_betaPrimeMeasure {a b s : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s) {q : ℝ}
  (hq : (0 : ℝ) < a + q) (hqb : q < b) :
  ∫ (θ : ℝ), θ ^ q ∂Jumufraktiv.betaPrimeMeasure a b s =
    s ^ q * (Real.Gamma (a + q) * Real.Gamma (b - q) / (Real.Gamma a * Real.Gamma b))
```

Rests on: `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`

### `Jumufraktiv.integrable_rpow_betaPrimeMeasure_iff`
<!-- Jumufraktiv.integrable_rpow_betaPrimeMeasure_iff | 1331088327106481324 | 7041886583600170449 -->

The moment of order $q > -a$ of the beta-prime prior with shapes $a, b > 0$ and scale $s > 0$ is
finite exactly when $q < b$.

```lean
Jumufraktiv.integrable_rpow_betaPrimeMeasure_iff {a b s : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s)
  {q : ℝ} (hq : (0 : ℝ) < a + q) :
  MeasureTheory.Integrable (fun θ => θ ^ q) (Jumufraktiv.betaPrimeMeasure a b s) ↔ q < b
```

Rests on: `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.integral_rpow_betaPrimeMeasure`

### `Jumufraktiv.integrable_exp_betaPrimeMeasure_iff`
<!-- Jumufraktiv.integrable_exp_betaPrimeMeasure_iff | 11851817524338609198 | 14915325147980938286 -->

The moment-generating function of the beta-prime prior with shapes $a, b > 0$ and scale $s > 0$
is finite at $t$ exactly when $t \le 0$. If it were finite at some $t > 0$, then every moment of
order $q \ge 0$ would be finite. The moments of order $q \ge b$ are infinite.

```lean
Jumufraktiv.integrable_exp_betaPrimeMeasure_iff {a b s t : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s) :
  MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.betaPrimeMeasure a b s) ↔ t ≤ (0 : ℝ)
```

Rests on: `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.integrable_exp_of_nonpos`, `Jumufraktiv.integrable_rpow_betaPrimeMeasure_iff`, `Jumufraktiv.integrable_rpow_mul_exp`, `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`

### `Jumufraktiv.caputoDeriv_betaPrimeMeasure_zero`
<!-- Jumufraktiv.caputoDeriv_betaPrimeMeasure_zero | 9368962744148617352 | 14117653628094340233 -->

The derivative of real order $-a < q < b$ of the moment-generating function of the beta-prime
prior with shapes $a, b > 0$ and scale $s > 0$ at 0, the last point where it is finite, is the
moment $D^q M(0) = s^q\, \frac{\Gamma(a + q)\, \Gamma(b - q)}{\Gamma(a)\, \Gamma(b)}$.

```lean
Jumufraktiv.caputoDeriv_betaPrimeMeasure_zero {a b s : ℝ} (ha : (0 : ℝ) < a) (hb : (0 : ℝ) < b) (hs : (0 : ℝ) < s)
  {q : ℝ} (hq : (0 : ℝ) < a + q) (hqb : q < b) :
  Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure a b s)) (0 : ℝ) =
    s ^ q * (Real.Gamma (a + q) * Real.Gamma (b - q) / (Real.Gamma a * Real.Gamma b))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integral_rpow_betaPrimeMeasure`, `Jumufraktiv.isProbabilityMeasure_betaPrimeMeasure`

## Jumufraktiv.Priors.PowerLaw

### `Jumufraktiv.upperGamma`
<!-- Jumufraktiv.upperGamma | 16039870643178560624 | 3916568560046423908 -->

The upper incomplete gamma function $\Gamma(a, z) = \int_z^\infty x^{a-1}\, e^{-x}\, dx$ for
$z > 0$ and every real $a$, and for $z = 0$ and $a > 0$. The exponential integral is
$E_n(z) = z^{n-1}\, \Gamma(1 - n, z)$. The proofs do not cover the link to the
functions of SciPy.

```lean
Jumufraktiv.upperGamma (a z : ℝ) : ℝ :=
  ∫ (x : ℝ) in Set.Ioi z, x ^ (a - (1 : ℝ)) * Real.exp (-x)
```

### `Jumufraktiv.upperGamma_zero`
<!-- Jumufraktiv.upperGamma_zero | 11312962700005236648 | 10269919416554312755 -->

$\Gamma(a, 0) = \Gamma(a)$ for $a > 0$.

```lean
Jumufraktiv.upperGamma_zero {a : ℝ} (ha : (0 : ℝ) < a) : Jumufraktiv.upperGamma a (0 : ℝ) = Real.Gamma a
```

Rests on: `Jumufraktiv.upperGamma`

### `Jumufraktiv.upperGamma_one`
<!-- Jumufraktiv.upperGamma_one | 7240622070518441428 | 14409836083863189330 -->

$\Gamma(1, z) = e^{-z}$.

```lean
Jumufraktiv.upperGamma_one (z : ℝ) : Jumufraktiv.upperGamma (1 : ℝ) z = Real.exp (-z)
```

Rests on: `Jumufraktiv.upperGamma`

### `Jumufraktiv.integrableOn_upperGamma`
<!-- Jumufraktiv.integrableOn_upperGamma | 3904006402 | 11711253292873267841 -->

The integral that defines $\Gamma(a, z)$ is finite for $z > 0$ and every real $a$.

```lean
Jumufraktiv.integrableOn_upperGamma {z : ℝ} (hz : (0 : ℝ) < z) (a : ℝ) :
  MeasureTheory.IntegrableOn (fun x => x ^ (a - (1 : ℝ)) * Real.exp (-x)) (Set.Ioi z) MeasureTheory.volume
```

### `Jumufraktiv.integral_Ioi_rpow_mul_exp`
<!-- Jumufraktiv.integral_Ioi_rpow_mul_exp | 12931267186251791855 | 13460627503324795848 -->

The integral of a power law times an exponential above a limit $\ell \ge 0$ is
$\int_\ell^\infty \theta^{p-1} e^{-s\theta}\, d\theta = s^{-p}\, \Gamma(p, s\ell)$ for $s > 0$.

```lean
Jumufraktiv.integral_Ioi_rpow_mul_exp {ℓ s : ℝ} (hs : (0 : ℝ) < s) (hℓ : (0 : ℝ) ≤ ℓ) (p : ℝ) :
  ∫ (θ : ℝ) in Set.Ioi ℓ, θ ^ (p - (1 : ℝ)) * Real.exp (-(s * θ)) = s ^ (-p) * Jumufraktiv.upperGamma p (s * ℓ)
```

Rests on: `Jumufraktiv.upperGamma`

### `Jumufraktiv.powerLawMeasure`
<!-- Jumufraktiv.powerLawMeasure | 4276892703505683304 | 14773132733384570485 -->

The power-law prior with the density $C\, \theta^{p-1}$ for $\theta$ in the set $S$, which is an
interval of positive numbers in every use.

```lean
Jumufraktiv.powerLawMeasure (C p : ℝ) (S : Set ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.densityMeasure S fun θ => C * θ ^ (p - (1 : ℝ))
```

Rests on: `Jumufraktiv.densityMeasure`

### `Jumufraktiv.powerLawMeasure_Ioi_univ_eq_top_iff`
<!-- Jumufraktiv.powerLawMeasure_Ioi_univ_eq_top_iff | 15764959560278836495 | 13494908622863291347 -->

When a power-law prior without an upper limit is improper. Let the density be
$C\, \theta^{p-1}$ on $\theta > \ell$ with $C > 0$ and $\ell \ge 0$. The total mass is infinite
exactly when $\ell = 0$ or $p \ge 0$.

```lean
Jumufraktiv.powerLawMeasure_Ioi_univ_eq_top_iff {C p ℓ : ℝ} (hC : (0 : ℝ) < C) (hℓ : (0 : ℝ) ≤ ℓ) :
  (Jumufraktiv.powerLawMeasure C p (Set.Ioi ℓ)) Set.univ = ⊤ ↔ ℓ = (0 : ℝ) ∨ (0 : ℝ) ≤ p
```

Rests on: `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.integrable_exp_powerLawMeasure_Ioi_iff`
<!-- Jumufraktiv.integrable_exp_powerLawMeasure_Ioi_iff | 12330653680558669311 | 9663735038291397834 -->

Where the moment-generating function of a power-law prior without an upper limit is finite. Let
the density be $C\, \theta^{p-1}$ on $\theta > \ell$ with $C > 0$, where either $\ell > 0$ and
$p$ is any real number, or $\ell = 0$ and $p > 0$. Then $M(t)$ is finite for $t < 0$, and at $t = 0$
exactly when $p < 0$. It is infinite for $t > 0$.

```lean
Jumufraktiv.integrable_exp_powerLawMeasure_Ioi_iff {C p ℓ t : ℝ} (hC : (0 : ℝ) < C) (hℓ : (0 : ℝ) ≤ ℓ)
  (h : (0 : ℝ) < ℓ ∨ (0 : ℝ) < p) :
  MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.powerLawMeasure C p (Set.Ioi ℓ)) ↔
    t < (0 : ℝ) ∨ t = (0 : ℝ) ∧ p < (0 : ℝ)
```

Rests on: `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.caputoDeriv_powerLawMeasure_Ioi`
<!-- Jumufraktiv.caputoDeriv_powerLawMeasure_Ioi | 12293912445064149205 | 957409615177657681 -->

The derivatives of a power-law prior without an upper limit. Let the density be
$C\, \theta^{p-1}$ on $\theta > \ell$ with $C > 0$, where either $\ell > 0$ and $p$ is any real
number, or $\ell = 0$ and $p > 0$. Then, for every $t < 0$ and every real $a$,
$D^a M(t) = C\, (-t)^{-(p+a)}\, \Gamma(p + a, -t\ell)$. The prior may be improper. For $\ell = 0$
and $a \le -p$ the integrals on both sides are infinite, and Lean gives both sides the value 0.

```lean
Jumufraktiv.caputoDeriv_powerLawMeasure_Ioi {C p ℓ t : ℝ} (hC : (0 : ℝ) < C) (hℓ : (0 : ℝ) ≤ ℓ)
  (h : (0 : ℝ) < ℓ ∨ (0 : ℝ) < p) (ht : t < (0 : ℝ)) (a : ℝ) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.powerLawMeasure C p (Set.Ioi ℓ))) t =
    C * ((-t) ^ (-(p + a)) * Jumufraktiv.upperGamma (p + a) (-t * ℓ))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.upperGamma`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integral_Ioi_rpow_mul_exp`

### `Jumufraktiv.caputoDeriv_powerLawMeasure_Ioc`
<!-- Jumufraktiv.caputoDeriv_powerLawMeasure_Ioc | 11961137598417558527 | 16674527505488621935 -->

The derivatives of a power-law prior with an upper limit. Let the density be $C\, \theta^{p-1}$
on $\ell < \theta \le u$ with $C > 0$, where either $\ell > 0$ and $p$ and $a$ are any real numbers,
or $\ell = 0$, $p > 0$ and $a > -p$. Then, for every $t < 0$, $D^a M(t)
= C\, (-t)^{-(p+a)}\, \big(\Gamma(p + a, -t\ell) - \Gamma(p + a, -tu)\big)$.

```lean
Jumufraktiv.caputoDeriv_powerLawMeasure_Ioc {C p ℓ u t a : ℝ} (hC : (0 : ℝ) < C) (hℓ : (0 : ℝ) ≤ ℓ) (hu : ℓ ≤ u)
  (h : (0 : ℝ) < ℓ ∨ (0 : ℝ) < p ∧ (0 : ℝ) < p + a) (ht : t < (0 : ℝ)) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.powerLawMeasure C p (Set.Ioc ℓ u))) t =
    C * ((-t) ^ (-(p + a)) * (Jumufraktiv.upperGamma (p + a) (-t * ℓ) - Jumufraktiv.upperGamma (p + a) (-t * u)))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.upperGamma`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integral_Ioi_rpow_mul_exp`

### `Jumufraktiv.hasSum_caputoDeriv_powerLawMeasure_Ioc`
<!-- Jumufraktiv.hasSum_caputoDeriv_powerLawMeasure_Ioc | 8345286664087317445 | 5213046922318418541 -->

The derivatives of a power-law prior with an upper limit as a power series, at every real $t$.
Let either $\ell > 0$, or $\ell = 0$ and $p > 0$. For every real $a > -p$,
$D^a M(t) = C \sum_{k=0}^\infty \frac{t^k}{k!}\, \frac{u^{p+a+k} - \ell^{p+a+k}}{p + a + k}$. Every
term is nonnegative for $t > 0$, where the incomplete gamma functions would have a negative
argument. At $t = 0$ only the term $k = 0$ is left, and it is the moment of order $a$.

```lean
Jumufraktiv.hasSum_caputoDeriv_powerLawMeasure_Ioc {C p ℓ u a : ℝ} (hC : (0 : ℝ) < C) (hℓ : (0 : ℝ) ≤ ℓ) (hu : ℓ ≤ u)
  (h : (0 : ℝ) < ℓ ∨ (0 : ℝ) < p) (hpa : (0 : ℝ) < p + a) (t : ℝ) :
  HasSum (fun k => C * (t ^ k / ↑k.factorial * ((u ^ (p + a + ↑k) - ℓ ^ (p + a + ↑k)) / (p + a + ↑k))))
    (Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.powerLawMeasure C p (Set.Ioc ℓ u))) t)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.paretoPrior`
<!-- Jumufraktiv.paretoPrior | 1554161118217341648 | 14825072490821003838 -->

The Pareto prior with shape $\alpha > 0$ and minimum $\xi > 0$. Its density is
$\alpha\, \xi^\alpha\, \theta^{-\alpha-1}$ for $\theta > \xi$.

```lean
Jumufraktiv.paretoPrior (α ξ : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.powerLawMeasure (α * ξ ^ α) (-α) (Set.Ioi ξ)
```

Rests on: `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.isProbabilityMeasure_paretoPrior`
<!-- Jumufraktiv.isProbabilityMeasure_paretoPrior | 3386219711965316863 | 17935775121608768290 -->

The Pareto prior is a probability distribution for $\alpha > 0$ and $\xi > 0$.

```lean
Jumufraktiv.isProbabilityMeasure_paretoPrior {α ξ : ℝ} (hα : (0 : ℝ) < α) (hξ : (0 : ℝ) < ξ) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.paretoPrior α ξ)
```

Rests on: `Jumufraktiv.paretoPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.caputoDeriv_paretoPrior`
<!-- Jumufraktiv.caputoDeriv_paretoPrior | 12921391667830468563 | 3467355581894212856 -->

The derivative of real order $a$ of the moment-generating function of the Pareto prior with
shape $\alpha > 0$ and minimum $\xi > 0$ is, at every $t < 0$,
$D^a M(t) = \alpha\, \xi^\alpha\, (-t)^{\alpha-a}\, \Gamma(a - \alpha, -t\xi)$.

```lean
Jumufraktiv.caputoDeriv_paretoPrior {t α ξ : ℝ} (hα : (0 : ℝ) < α) (hξ : (0 : ℝ) < ξ) (ht : t < (0 : ℝ)) (a : ℝ) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.paretoPrior α ξ)) t =
    α * ξ ^ α * (-t) ^ (α - a) * Jumufraktiv.upperGamma (a - α) (-t * ξ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.paretoPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.upperGamma`

Proof uses: `Jumufraktiv.caputoDeriv_powerLawMeasure_Ioi`

### `Jumufraktiv.integrable_exp_paretoPrior_iff`
<!-- Jumufraktiv.integrable_exp_paretoPrior_iff | 2661151350622447436 | 13366738474066120669 -->

The moment-generating function of the Pareto prior is finite exactly for $t \le 0$.

```lean
Jumufraktiv.integrable_exp_paretoPrior_iff {t α ξ : ℝ} (hα : (0 : ℝ) < α) (hξ : (0 : ℝ) < ξ) :
  MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.paretoPrior α ξ) ↔ t ≤ (0 : ℝ)
```

Rests on: `Jumufraktiv.paretoPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.integrable_exp_powerLawMeasure_Ioi_iff`

### `Jumufraktiv.integrable_rpow_paretoPrior_iff`
<!-- Jumufraktiv.integrable_rpow_paretoPrior_iff | 4584023154406436817 | 3580372336682130824 -->

The moment of real order $q$ of the Pareto prior is finite exactly when $q < \alpha$.

```lean
Jumufraktiv.integrable_rpow_paretoPrior_iff {α ξ : ℝ} (hα : (0 : ℝ) < α) (hξ : (0 : ℝ) < ξ) (q : ℝ) :
  MeasureTheory.Integrable (fun θ => θ ^ q) (Jumufraktiv.paretoPrior α ξ) ↔ q < α
```

Rests on: `Jumufraktiv.paretoPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.caputoDeriv_paretoPrior_zero`
<!-- Jumufraktiv.caputoDeriv_paretoPrior_zero | 1204872356403640417 | 4173317415338455733 -->

At $t = 0$ the derivative of real order $q < \alpha$ of the moment-generating function of the
Pareto prior with shape $\alpha > 0$ and minimum $\xi > 0$ is the moment
$E[\theta^q] = \alpha\, \xi^q / (\alpha - q)$.

```lean
Jumufraktiv.caputoDeriv_paretoPrior_zero {α ξ : ℝ} (hα : (0 : ℝ) < α) (hξ : (0 : ℝ) < ξ) {q : ℝ} (hqα : q < α) :
  Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.paretoPrior α ξ)) (0 : ℝ) = α * ξ ^ q / (α - q)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.paretoPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.heavisidePrior`
<!-- Jumufraktiv.heavisidePrior | 7863843594829068680 | 14619844686319048611 -->

The heaviside prior with threshold $k \ge 0$. Its density is 1 for $\theta > k$.

```lean
Jumufraktiv.heavisidePrior (k : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.powerLawMeasure (1 : ℝ) (1 : ℝ) (Set.Ioi k)
```

Rests on: `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.powerPrior`
<!-- Jumufraktiv.powerPrior | 10013313401325065142 | 10622971911614718583 -->

The power prior with the parameter $c > 0$. Its density is $\theta^{c-1}$ for $\theta > 0$.

```lean
Jumufraktiv.powerPrior (c : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.powerLawMeasure (1 : ℝ) c (Set.Ioi (0 : ℝ))
```

Rests on: `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.logUniformPrior`
<!-- Jumufraktiv.logUniformPrior | 17596110535814001541 | 17876007311536602577 -->

The truncated log-uniform prior with lower limit $\ell > 0$. Its density is $1/\theta$ for
$\theta > \ell$.

```lean
Jumufraktiv.logUniformPrior (ℓ : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.powerLawMeasure (1 : ℝ) (0 : ℝ) (Set.Ioi ℓ)
```

Rests on: `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.heavisidePrior_univ`
<!-- Jumufraktiv.heavisidePrior_univ | 13183896815195325725 | 7923708022382392668 -->

The heaviside prior is improper: its total mass is infinite.

```lean
Jumufraktiv.heavisidePrior_univ {k : ℝ} (hk : (0 : ℝ) ≤ k) : (Jumufraktiv.heavisidePrior k) Set.univ = ⊤
```

Rests on: `Jumufraktiv.heavisidePrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.powerLawMeasure_Ioi_univ_eq_top_iff`

### `Jumufraktiv.powerPrior_univ`
<!-- Jumufraktiv.powerPrior_univ | 7375906742516585469 | 8932482063851469648 -->

The power prior is improper: its total mass is infinite. This holds for every real $c$.

```lean
Jumufraktiv.powerPrior_univ (c : ℝ) : (Jumufraktiv.powerPrior c) Set.univ = ⊤
```

Rests on: `Jumufraktiv.powerPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.powerLawMeasure_Ioi_univ_eq_top_iff`

### `Jumufraktiv.logUniformPrior_univ`
<!-- Jumufraktiv.logUniformPrior_univ | 8409181176906003460 | 4766774461226764990 -->

The truncated log-uniform prior is improper: its total mass is infinite.

```lean
Jumufraktiv.logUniformPrior_univ {ℓ : ℝ} (hℓ : (0 : ℝ) < ℓ) : (Jumufraktiv.logUniformPrior ℓ) Set.univ = ⊤
```

Rests on: `Jumufraktiv.logUniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.powerLawMeasure_Ioi_univ_eq_top_iff`

### `Jumufraktiv.caputoDeriv_heavisidePrior`
<!-- Jumufraktiv.caputoDeriv_heavisidePrior | 2813072513528507800 | 8613777252346673434 -->

The derivative of real order $a$ of the Laplace transform of the heaviside prior with threshold
$k \ge 0$ is, at every $t < 0$, $D^a M(t) = (-t)^{-(a+1)}\, \Gamma(a + 1, -tk)$. For $k = 0$ and
$a \le -1$ the integrals on both sides are infinite, and Lean gives both sides the value 0.

```lean
Jumufraktiv.caputoDeriv_heavisidePrior {t k : ℝ} (hk : (0 : ℝ) ≤ k) (ht : t < (0 : ℝ)) (a : ℝ) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.heavisidePrior k)) t =
    (-t) ^ (-(a + (1 : ℝ))) * Jumufraktiv.upperGamma (a + (1 : ℝ)) (-t * k)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.heavisidePrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.upperGamma`

Proof uses: `Jumufraktiv.caputoDeriv_powerLawMeasure_Ioi`

### `Jumufraktiv.priorMgf_heavisidePrior`
<!-- Jumufraktiv.priorMgf_heavisidePrior | 6544906134412601430 | 14744476065951204036 -->

The Laplace transform of the heaviside prior is $M(t) = -e^{kt} / t$ at every $t < 0$.

```lean
Jumufraktiv.priorMgf_heavisidePrior {t k : ℝ} (hk : (0 : ℝ) ≤ k) (ht : t < (0 : ℝ)) :
  Jumufraktiv.priorMgf (Jumufraktiv.heavisidePrior k) t = -Real.exp (k * t) / t
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.heavisidePrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_heavisidePrior`, `Jumufraktiv.upperGamma_one`

### `Jumufraktiv.caputoDeriv_powerPrior`
<!-- Jumufraktiv.caputoDeriv_powerPrior | 6516139277167933024 | 14082900784683266777 -->

The derivative of real order $a > -c$ of the Laplace transform of the power prior with the
parameter $c > 0$ is, at every $t < 0$, $D^a M(t) = \Gamma(a + c)\, (-t)^{-(a+c)}$.

```lean
Jumufraktiv.caputoDeriv_powerPrior {t a c : ℝ} (hc : (0 : ℝ) < c) (ht : t < (0 : ℝ)) (ha : (0 : ℝ) < c + a) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.powerPrior c)) t = Real.Gamma (a + c) * (-t) ^ (-(a + c))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.powerPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_powerLawMeasure_Ioi`, `Jumufraktiv.upperGamma_zero`

### `Jumufraktiv.caputoDeriv_logUniformPrior`
<!-- Jumufraktiv.caputoDeriv_logUniformPrior | 11100006645112854270 | 13476122335773435445 -->

The derivative of real order $a$ of the Laplace transform of the truncated log-uniform
prior with lower limit $\ell > 0$ is, at every $t < 0$, $D^a M(t) = (-t)^{-a}\, \Gamma(a, -t\ell)$.
At $a = 0$ it is $\Gamma(0, -t\ell)$, which is the exponential integral $E_1(-t\ell)$.

```lean
Jumufraktiv.caputoDeriv_logUniformPrior {ℓ t : ℝ} (hℓ : (0 : ℝ) < ℓ) (ht : t < (0 : ℝ)) (a : ℝ) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.logUniformPrior ℓ)) t =
    (-t) ^ (-a) * Jumufraktiv.upperGamma a (-t * ℓ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.logUniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.upperGamma`

Proof uses: `Jumufraktiv.caputoDeriv_powerLawMeasure_Ioi`

### `Jumufraktiv.uniformPrior`
<!-- Jumufraktiv.uniformPrior | 12113522436221373258 | 1447293294081607529 -->

The uniform prior on the interval from $a$ to $b$ with $0 \le a < b$. Its density is
$1 / (b - a)$ there.

```lean
Jumufraktiv.uniformPrior (a b : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.powerLawMeasure ((1 : ℝ) / (b - a)) (1 : ℝ) (Set.Ioc a b)
```

Rests on: `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.isProbabilityMeasure_uniformPrior`
<!-- Jumufraktiv.isProbabilityMeasure_uniformPrior | 12072678474987446239 | 13036599090084721874 -->

The uniform prior is a probability distribution for $0 \le a < b$.

```lean
Jumufraktiv.isProbabilityMeasure_uniformPrior {a b : ℝ} (h0 : (0 : ℝ) ≤ a) (h : a < b) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.uniformPrior a b)
```

Rests on: `Jumufraktiv.uniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.integrable_exp_uniformPrior`
<!-- Jumufraktiv.integrable_exp_uniformPrior | 8652993898382275122 | 4365398812147435754 -->

The moment-generating function of the uniform prior on the interval from $a$ to $b$ with
$0 \le a < b$ is finite at every real $t$.

```lean
Jumufraktiv.integrable_exp_uniformPrior {a b : ℝ} (h0 : (0 : ℝ) ≤ a) (h : a < b) (t : ℝ) :
  MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.uniformPrior a b)
```

Rests on: `Jumufraktiv.uniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.caputoDeriv_uniformPrior`
<!-- Jumufraktiv.caputoDeriv_uniformPrior | 17577491810423696965 | 11876618637781656691 -->

The derivative of real order $q > -1$ of the moment-generating function of the uniform prior
on the interval from $a$ to $b$ with $0 \le a < b$ is, at every $t < 0$ and with $s = -t$,
$D^q M(t) = \frac{\Gamma(q + 1, sa) - \Gamma(q + 1, sb)}{(b - a)\, s^{q+1}}$.

```lean
Jumufraktiv.caputoDeriv_uniformPrior {t a b q : ℝ} (h0 : (0 : ℝ) ≤ a) (h : a < b) (ht : t < (0 : ℝ))
  (hq : (-1 : ℝ) < q) :
  Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.uniformPrior a b)) t =
    (Jumufraktiv.upperGamma (q + (1 : ℝ)) (-t * a) - Jumufraktiv.upperGamma (q + (1 : ℝ)) (-t * b)) /
      ((b - a) * (-t) ^ (q + (1 : ℝ)))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.uniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.upperGamma`

Proof uses: `Jumufraktiv.caputoDeriv_powerLawMeasure_Ioc`

### `Jumufraktiv.hasSum_caputoDeriv_uniformPrior`
<!-- Jumufraktiv.hasSum_caputoDeriv_uniformPrior | 2845463838009050298 | 16445003490097306807 -->

The derivative of real order $q > -1$ of the moment-generating function of the uniform prior
at every real $t$, as the series $D^q M(t) = \frac{1}{b - a} \sum_{k=0}^\infty
\frac{t^k}{k!}\, \frac{b^{q+1+k} - a^{q+1+k}}{q + 1 + k}$.

```lean
Jumufraktiv.hasSum_caputoDeriv_uniformPrior {a b q : ℝ} (h0 : (0 : ℝ) ≤ a) (h : a < b) (hq : (-1 : ℝ) < q) (t : ℝ) :
  HasSum
    (fun k =>
      (1 : ℝ) / (b - a) *
        (t ^ k / ↑k.factorial * ((b ^ (q + (1 : ℝ) + ↑k) - a ^ (q + (1 : ℝ) + ↑k)) / (q + (1 : ℝ) + ↑k))))
    (Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.uniformPrior a b)) t)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.uniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.hasSum_caputoDeriv_powerLawMeasure_Ioc`

### `Jumufraktiv.caputoDeriv_uniformPrior_zero`
<!-- Jumufraktiv.caputoDeriv_uniformPrior_zero | 17069453825533572058 | 12613753954202819789 -->

The moment of real order $q > -1$ of the uniform prior is
$D^q M(0) = E[\theta^q] = \frac{b^{q+1} - a^{q+1}}{(q + 1)(b - a)}$.

```lean
Jumufraktiv.caputoDeriv_uniformPrior_zero {a b q : ℝ} (h0 : (0 : ℝ) ≤ a) (h : a < b) (hq : (-1 : ℝ) < q) :
  Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.uniformPrior a b)) (0 : ℝ) =
    (b ^ (q + (1 : ℝ)) - a ^ (q + (1 : ℝ))) / ((q + (1 : ℝ)) * (b - a))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.uniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.hasSum_caputoDeriv_uniformPrior`

### `Jumufraktiv.priorMgf_uniformPrior`
<!-- Jumufraktiv.priorMgf_uniformPrior | 4224826649841575837 | 2726547439089514224 -->

The moment-generating function of the uniform prior is $M(t) = \frac{e^{tb} - e^{ta}}{t(b - a)}$
at every $t \ne 0$.

```lean
Jumufraktiv.priorMgf_uniformPrior {t a b : ℝ} (h0 : (0 : ℝ) ≤ a) (h : a < b) (ht : t ≠ (0 : ℝ)) :
  Jumufraktiv.priorMgf (Jumufraktiv.uniformPrior a b) t = (Real.exp (t * b) - Real.exp (t * a)) / (t * (b - a))
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.uniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

### `Jumufraktiv.brokenPowerLawPDF`
<!-- Jumufraktiv.brokenPowerLawPDF | 5063264563338829704 | 12700725134774802176 -->

The density of the broken power-law prior at $\theta > g_1$, with the slopes
$\gamma_1, \gamma_2 > 0$, the minimum $g_1 > 0$ and the break $g_2 > g_1$. It is
$\frac{\gamma_1}{g_1} (\theta/g_1)^{-(\gamma_1+1)}$ below the break and
$(g_2/g_1)^{-\gamma_1}\, \frac{\gamma_2}{g_2}\, (\theta/g_2)^{-(\gamma_2+1)}$ from the break on.

```lean
Jumufraktiv.brokenPowerLawPDF (γ₁ γ₂ g₁ g₂ θ : ℝ) : ℝ :=
  if θ < g₂ then γ₁ / g₁ * (θ / g₁) ^ (-(γ₁ + (1 : ℝ))) else (g₂ / g₁) ^ (-γ₁) * (γ₂ / g₂) * (θ / g₂) ^ (-(γ₂ + (1 : ℝ)))
```

### `Jumufraktiv.brokenPowerLawPrior`
<!-- Jumufraktiv.brokenPowerLawPrior | 8353405820977489112 | 7819063259876867580 -->

The broken power-law prior, with the density above for $\theta > g_1$.

```lean
Jumufraktiv.brokenPowerLawPrior (γ₁ γ₂ g₁ g₂ : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.densityMeasure (Set.Ioi g₁) (Jumufraktiv.brokenPowerLawPDF γ₁ γ₂ g₁ g₂)
```

Rests on: `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

### `Jumufraktiv.caputoDeriv_brokenPowerLawPrior`
<!-- Jumufraktiv.caputoDeriv_brokenPowerLawPrior | 4187369565032669696 | 5353991795312618811 -->

The derivative of real order $a$ of the moment-generating function of the broken power-law prior
with slopes $\gamma_1, \gamma_2 > 0$, minimum $g_1 > 0$ and break $g_2 > g_1$ is, at every
$t < 0$ and with $c = -t$, $z_1 = c g_1$ and $z_2 = c g_2$,
$D^a M(t) = c^{-a} \big\{\gamma_1 z_1^{\gamma_1}
\big[\Gamma(a - \gamma_1, z_1) - \Gamma(a - \gamma_1, z_2)\big]
+ \gamma_2 (g_1/g_2)^{\gamma_1} z_2^{\gamma_2}\, \Gamma(a - \gamma_2, z_2)\big\}$.

```lean
Jumufraktiv.caputoDeriv_brokenPowerLawPrior {t γ₁ γ₂ g₁ g₂ : ℝ} (h1 : (0 : ℝ) < γ₁) (h2 : (0 : ℝ) < γ₂)
  (hg : (0 : ℝ) < g₁) (hg' : g₁ < g₂) (ht : t < (0 : ℝ)) (a : ℝ) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.brokenPowerLawPrior γ₁ γ₂ g₁ g₂)) t =
    (-t) ^ (-a) *
      (γ₁ * (-t * g₁) ^ γ₁ * (Jumufraktiv.upperGamma (a - γ₁) (-t * g₁) - Jumufraktiv.upperGamma (a - γ₁) (-t * g₂)) +
        γ₂ * (g₁ / g₂) ^ γ₁ * (-t * g₂) ^ γ₂ * Jumufraktiv.upperGamma (a - γ₂) (-t * g₂))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`, `Jumufraktiv.upperGamma`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integral_Ioi_rpow_mul_exp`

### `Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero`
<!-- Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero | 12031093848046197144 | 6629843468254486940 -->

At $t = 0$ the derivative of real order $q < \gamma_2$ of the moment-generating function of the
broken power-law prior is the moment of order $q$. For $q \ne \gamma_1$ it is
$E[\theta^q] = \gamma_1 g_1^{\gamma_1}\, \frac{g_2^{q-\gamma_1} - g_1^{q-\gamma_1}}{q - \gamma_1}
+ \gamma_2 (g_1/g_2)^{\gamma_1}\, \frac{g_2^q}{\gamma_2 - q}$.

```lean
Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero {γ₁ γ₂ g₁ g₂ : ℝ} (h1 : (0 : ℝ) < γ₁) (h2 : (0 : ℝ) < γ₂)
  (hg : (0 : ℝ) < g₁) (hg' : g₁ < g₂) {q : ℝ} (hq' : q < γ₂) (hne : q ≠ γ₁) :
  Jumufraktiv.caputoDeriv q (Jumufraktiv.priorMgf (Jumufraktiv.brokenPowerLawPrior γ₁ γ₂ g₁ g₂)) (0 : ℝ) =
    γ₁ * g₁ ^ γ₁ * ((g₂ ^ (q - γ₁) - g₁ ^ (q - γ₁)) / (q - γ₁)) + γ₂ * (g₁ / g₂) ^ γ₁ * g₂ ^ q / (γ₂ - q)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero_slope`
<!-- Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero_slope | 9039415315054090506 | 17087344018055833679 -->

The moment of the broken power-law prior at an order equal to the first slope, for
$\gamma_1 < \gamma_2$: $E[\theta^{\gamma_1}] = \gamma_1 g_1^{\gamma_1} \log(g_2/g_1)
+ \frac{\gamma_2\, g_1^{\gamma_1}}{\gamma_2 - \gamma_1}$.

```lean
Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero_slope {γ₁ γ₂ g₁ g₂ : ℝ} (h1 : (0 : ℝ) < γ₁) (hg : (0 : ℝ) < g₁)
  (hg' : g₁ < g₂) (h12 : γ₁ < γ₂) :
  Jumufraktiv.caputoDeriv γ₁ (Jumufraktiv.priorMgf (Jumufraktiv.brokenPowerLawPrior γ₁ γ₂ g₁ g₂)) (0 : ℝ) =
    γ₁ * g₁ ^ γ₁ * Real.log (g₂ / g₁) + γ₂ * g₁ ^ γ₁ / (γ₂ - γ₁)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.integrable_rpow_brokenPowerLawPrior_iff`
<!-- Jumufraktiv.integrable_rpow_brokenPowerLawPrior_iff | 15968036514683833369 | 14297530065441365480 -->

The moment of real order $q$ of the broken power-law prior is finite exactly when
$q < \gamma_2$.

```lean
Jumufraktiv.integrable_rpow_brokenPowerLawPrior_iff {γ₁ γ₂ g₁ g₂ : ℝ} (h1 : (0 : ℝ) < γ₁) (h2 : (0 : ℝ) < γ₂)
  (hg : (0 : ℝ) < g₁) (hg' : g₁ < g₂) (q : ℝ) :
  MeasureTheory.Integrable (fun θ => θ ^ q) (Jumufraktiv.brokenPowerLawPrior γ₁ γ₂ g₁ g₂) ↔ q < γ₂
```

Rests on: `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

### `Jumufraktiv.integrable_exp_brokenPowerLawPrior_iff`
<!-- Jumufraktiv.integrable_exp_brokenPowerLawPrior_iff | 8582738166094153843 | 17758085385732356396 -->

The moment-generating function of the broken power-law prior is finite exactly for
$t \le 0$.

```lean
Jumufraktiv.integrable_exp_brokenPowerLawPrior_iff {t γ₁ γ₂ g₁ g₂ : ℝ} (h1 : (0 : ℝ) < γ₁) (h2 : (0 : ℝ) < γ₂)
  (hg : (0 : ℝ) < g₁) (hg' : g₁ < g₂) :
  MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.brokenPowerLawPrior γ₁ γ₂ g₁ g₂) ↔ t ≤ (0 : ℝ)
```

Rests on: `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

Proof uses: `Jumufraktiv.integrable_exp_powerLawMeasure_Ioi_iff`

### `Jumufraktiv.isProbabilityMeasure_brokenPowerLawPrior`
<!-- Jumufraktiv.isProbabilityMeasure_brokenPowerLawPrior | 3976643731287793207 | 4084287537351334431 -->

The broken power-law prior is a probability distribution for slopes $\gamma_1, \gamma_2 > 0$, a
minimum $g_1 > 0$ and a break $g_2 > g_1$.

```lean
Jumufraktiv.isProbabilityMeasure_brokenPowerLawPrior {γ₁ γ₂ g₁ g₂ : ℝ} (h1 : (0 : ℝ) < γ₁) (h2 : (0 : ℝ) < γ₂)
  (hg : (0 : ℝ) < g₁) (hg' : g₁ < g₂) : MeasureTheory.IsProbabilityMeasure (Jumufraktiv.brokenPowerLawPrior γ₁ γ₂ g₁ g₂)
```

Rests on: `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

Proof uses: `Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero`, `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integrable_rpow_brokenPowerLawPrior_iff`

## Jumufraktiv.Priors.GeneralizedInverseGaussian

### `Jumufraktiv.besselK`
<!-- Jumufraktiv.besselK | 2655666406366276716 | 10391504357152696322 -->

The modified Bessel function of the second kind for $z > 0$ and every real order $\nu$, defined
by the integral $K_\nu(z) = \frac{1}{2} \int_0^\infty x^{\nu-1}\,
\exp\!\big(-\frac{z}{2}\, (x + \frac{1}{x})\big)\, dx$. With $x = e^y$ this is the integral
$\int_0^\infty e^{-z\cosh y} \cosh(\nu y)\, dy$ in the Digital Library of Mathematical Functions
(DLMF, section 10.32). The proofs do not cover this step or the link to other definitions of $K$,
such as the function `kv` of SciPy.

```lean
Jumufraktiv.besselK (ν z : ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∫ (x : ℝ) in Set.Ioi (0 : ℝ), x ^ (ν - (1 : ℝ)) * Real.exp (-(z / (2 : ℝ) * (x + (1 : ℝ) / x)))
```

### `Jumufraktiv.integrableOn_gig`
<!-- Jumufraktiv.integrableOn_gig | 1605971498 | 5732835125048546728 -->

The integral of the generalized inverse Gaussian density without its constant,
$\int_0^\infty \theta^{\nu-1} e^{-(\chi/\theta + s\theta)/2}\, d\theta$, is finite for
$\chi, s > 0$ and every real $\nu$.

```lean
Jumufraktiv.integrableOn_gig {χ s : ℝ} (hχ : (0 : ℝ) < χ) (hs : (0 : ℝ) < s) (ν : ℝ) :
  MeasureTheory.IntegrableOn (fun θ => θ ^ (ν - (1 : ℝ)) * Real.exp (-((χ / θ + s * θ) / (2 : ℝ)))) (Set.Ioi (0 : ℝ))
    MeasureTheory.volume
```

### `Jumufraktiv.integrableOn_besselK`
<!-- Jumufraktiv.integrableOn_besselK | 3353389182 | 5241735016814505196 -->

The integral that defines $K_\nu(z)$ is finite for $z > 0$ and every real $\nu$.

```lean
Jumufraktiv.integrableOn_besselK {z : ℝ} (hz : (0 : ℝ) < z) (ν : ℝ) :
  MeasureTheory.IntegrableOn (fun x => x ^ (ν - (1 : ℝ)) * Real.exp (-(z / (2 : ℝ) * (x + (1 : ℝ) / x))))
    (Set.Ioi (0 : ℝ)) MeasureTheory.volume
```

Proof uses: `Jumufraktiv.integrableOn_gig`

### `Jumufraktiv.besselK_pos`
<!-- Jumufraktiv.besselK_pos | 6301496625164939282 | 6446747699887372696 -->

$K_\nu(z) > 0$ for $z > 0$ and every real $\nu$.

```lean
Jumufraktiv.besselK_pos {z : ℝ} (hz : (0 : ℝ) < z) (ν : ℝ) : (0 : ℝ) < Jumufraktiv.besselK ν z
```

Rests on: `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.integrableOn_besselK`

### `Jumufraktiv.besselK_neg`
<!-- Jumufraktiv.besselK_neg | 17308568654241046795 | 4204187291212587630 -->

$K_{-\nu}(z) = K_\nu(z)$. The substitution is $x \to 1/x$.

```lean
Jumufraktiv.besselK_neg (ν z : ℝ) : Jumufraktiv.besselK (-ν) z = Jumufraktiv.besselK ν z
```

Rests on: `Jumufraktiv.besselK`

### `Jumufraktiv.besselK_one_half`
<!-- Jumufraktiv.besselK_one_half | 6580591993015057323 | 14000555245997982524 -->

$K_{1/2}(z) = \sqrt{\pi / (2z)}\, e^{-z}$ for $z > 0$. The mean of the integrals for the orders
$1/2$ and $-1/2$ becomes a Gaussian integral in $u = \sqrt{x} - 1/\sqrt{x}$.

```lean
Jumufraktiv.besselK_one_half {z : ℝ} (hz : (0 : ℝ) < z) :
  Jumufraktiv.besselK (1 / 2 : ℝ) z = √(Real.pi / ((2 : ℝ) * z)) * Real.exp (-z)
```

Rests on: `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_neg`, `Jumufraktiv.integrableOn_besselK`

### `Jumufraktiv.integral_gig`
<!-- Jumufraktiv.integral_gig | 17175980270028009469 | 4618655332087981733 -->

The integral of the generalized inverse Gaussian density without its constant is
$\int_0^\infty \theta^{\nu-1} e^{-(\chi/\theta + s\theta)/2}\, d\theta
= 2\, (\chi/s)^{\nu/2}\, K_\nu(\sqrt{\chi s})$ for $\chi, s > 0$ and every real $\nu$.

```lean
Jumufraktiv.integral_gig {χ s : ℝ} (hχ : (0 : ℝ) < χ) (hs : (0 : ℝ) < s) (ν : ℝ) :
  ∫ (θ : ℝ) in Set.Ioi (0 : ℝ), θ ^ (ν - (1 : ℝ)) * Real.exp (-((χ / θ + s * θ) / (2 : ℝ))) =
    (2 : ℝ) * (χ / s) ^ (ν / (2 : ℝ)) * Jumufraktiv.besselK ν √(χ * s)
```

Rests on: `Jumufraktiv.besselK`

### `Jumufraktiv.gigPDF`
<!-- Jumufraktiv.gigPDF | 16188152447713678417 | 1987440686833446361 -->

The density of the generalized inverse Gaussian prior at $\theta > 0$ for a real $p$ and
$\chi, \psi > 0$, $\frac{(\psi/\chi)^{p/2}}{2 K_p(\sqrt{\chi\psi})}\, \theta^{p-1}\,
\exp\!\big(-\frac{1}{2} (\chi/\theta + \psi\theta)\big)$.

```lean
Jumufraktiv.gigPDF (p χ ψ θ : ℝ) : ℝ :=
  (ψ / χ) ^ (p / (2 : ℝ)) / ((2 : ℝ) * Jumufraktiv.besselK p √(χ * ψ)) *
  (θ ^ (p - (1 : ℝ)) * Real.exp (-((χ / θ + ψ * θ) / (2 : ℝ))))
```

Rests on: `Jumufraktiv.besselK`

### `Jumufraktiv.gigPrior`
<!-- Jumufraktiv.gigPrior | 9770009539116097739 | 12093767455578849364 -->

The generalized inverse Gaussian prior, the distribution on the positive numbers with the
density above.

```lean
Jumufraktiv.gigPrior (p χ ψ : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.densityMeasure (Set.Ioi (0 : ℝ)) (Jumufraktiv.gigPDF p χ ψ)
```

Rests on: `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`

### `Jumufraktiv.isProbabilityMeasure_gigPrior`
<!-- Jumufraktiv.isProbabilityMeasure_gigPrior | 5095825500385969732 | 8379157150073511070 -->

The generalized inverse Gaussian prior is a probability distribution for every real $p$ and
$\chi, \psi > 0$.

```lean
Jumufraktiv.isProbabilityMeasure_gigPrior {χ ψ : ℝ} (hχ : (0 : ℝ) < χ) (hψ : (0 : ℝ) < ψ) (p : ℝ) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.gigPrior p χ ψ)
```

Rests on: `Jumufraktiv.gigPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_pos`, `Jumufraktiv.integral_gig`

### `Jumufraktiv.caputoDeriv_gigPrior`
<!-- Jumufraktiv.caputoDeriv_gigPrior | 7888963682597988642 | 1935739681481113208 -->

The derivative of real order $a$ of the moment-generating function of the generalized inverse
Gaussian prior with a real $p$ and $\chi, \psi > 0$ is, at every $t < \psi/2$,
$D^a M(t) = \Big(\frac{\psi}{\psi - 2t}\Big)^{(p+a)/2} \Big(\frac{\chi}{\psi}\Big)^{a/2}\,
\frac{K_{p+a}\big(\sqrt{\chi(\psi - 2t)}\big)}{K_p(\sqrt{\chi\psi})}$.

```lean
Jumufraktiv.caputoDeriv_gigPrior {χ ψ p t : ℝ} (hχ : (0 : ℝ) < χ) (hψ : (0 : ℝ) < ψ) (ht : t < ψ / (2 : ℝ)) (a : ℝ) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.gigPrior p χ ψ)) t =
    (ψ / (ψ - (2 : ℝ) * t)) ^ ((p + a) / (2 : ℝ)) * (χ / ψ) ^ (a / (2 : ℝ)) *
      (Jumufraktiv.besselK (p + a) √(χ * (ψ - (2 : ℝ) * t)) / Jumufraktiv.besselK p √(χ * ψ))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.gigPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_pos`, `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integrableOn_gig`, `Jumufraktiv.integral_gig`

### `Jumufraktiv.integrable_gigPrior_edge_iff`
<!-- Jumufraktiv.integrable_gigPrior_edge_iff | 16192027215552316696 | 1829706402369779079 -->

The integral of $\theta^a e^{t\theta}$ over the generalized inverse Gaussian prior at the last
point $t = \psi/2$ is finite exactly when $p + a < 0$.

```lean
Jumufraktiv.integrable_gigPrior_edge_iff {χ ψ : ℝ} (hχ : (0 : ℝ) < χ) (hψ : (0 : ℝ) < ψ) (p a : ℝ) :
  MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (ψ / (2 : ℝ) * θ)) (Jumufraktiv.gigPrior p χ ψ) ↔ p + a < (0 : ℝ)
```

Rests on: `Jumufraktiv.gigPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_pos`

### `Jumufraktiv.caputoDeriv_gigPrior_edge`
<!-- Jumufraktiv.caputoDeriv_gigPrior_edge | 16935453568666121113 | 16667701767202173111 -->

The derivative of real order $a$ of the moment-generating function of the generalized inverse
Gaussian prior at the last point $t = \psi/2$, for $p < 0$ and $p + a < 0$:
$D^a M(\psi/2) = \frac{(\psi/\chi)^{p/2}}{2 K_p(\sqrt{\chi\psi})}\,
\Big(\frac{\chi}{2}\Big)^{p+a}\, \Gamma(-p - a)$.

```lean
Jumufraktiv.caputoDeriv_gigPrior_edge {χ ψ p a : ℝ} (hχ : (0 : ℝ) < χ) (hψ : (0 : ℝ) < ψ) (hp : p < (0 : ℝ))
  (hpa : p + a < (0 : ℝ)) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.gigPrior p χ ψ)) (ψ / (2 : ℝ)) =
    (ψ / χ) ^ (p / (2 : ℝ)) / ((2 : ℝ) * Jumufraktiv.besselK p √(χ * ψ)) *
      ((χ / (2 : ℝ)) ^ (p + a) * Real.Gamma (-p - a))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.gigPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_pos`, `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integrable_gigPrior_edge_iff`

### `Jumufraktiv.integrable_exp_gigPrior_iff`
<!-- Jumufraktiv.integrable_exp_gigPrior_iff | 17696686146837399281 | 9165035248107675667 -->

The moment-generating function of the generalized inverse Gaussian prior is finite exactly for
$t < \psi/2$, and also at $t = \psi/2$ when $p < 0$.

```lean
Jumufraktiv.integrable_exp_gigPrior_iff {χ ψ p t : ℝ} (hχ : (0 : ℝ) < χ) (hψ : (0 : ℝ) < ψ) :
  MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.gigPrior p χ ψ) ↔
    t < ψ / (2 : ℝ) ∨ t = ψ / (2 : ℝ) ∧ p < (0 : ℝ)
```

Rests on: `Jumufraktiv.gigPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_pos`, `Jumufraktiv.integrableOn_gig`, `Jumufraktiv.integrable_gigPrior_edge_iff`

### `Jumufraktiv.posterior_gigPrior`
<!-- Jumufraktiv.posterior_gigPrior | 11037064045995499176 | 9840068983529575799 -->

The posterior of a generalized inverse Gaussian prior is a generalized inverse Gaussian
distribution. Under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$, a real $a$ and
$\psi + 2b > 0$, the parameters $(p, \chi, \psi)$ become $(p + a, \chi, \psi + 2b)$.

```lean
Jumufraktiv.posterior_gigPrior {χ ψ p : ℝ} (hχ : (0 : ℝ) < χ) (hψ : (0 : ℝ) < ψ) {b c : ℝ} (hc : (0 : ℝ) < c) (a : ℝ)
  (hb : (0 : ℝ) < ψ + (2 : ℝ) * b) :
  Jumufraktiv.posterior (Jumufraktiv.gigPrior p χ ψ) (Jumufraktiv.kernel c a b) =
    Jumufraktiv.gigPrior (p + a) χ (ψ + (2 : ℝ) * b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.gigPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.besselK_pos`, `Jumufraktiv.integral_gig`, `Jumufraktiv.posterior_withDensity`

### `Jumufraktiv.inverseGaussianPDF`
<!-- Jumufraktiv.inverseGaussianPDF | 152233878386300119 | 1491835029737227821 -->

The density of the inverse Gaussian prior with mean $\mu > 0$ and shape $\lambda > 0$ at
$\theta > 0$, $\sqrt{\frac{\lambda}{2\pi\theta^3}}\,
\exp\!\Big(-\frac{\lambda (\theta - \mu)^2}{2\mu^2\theta}\Big)$.

```lean
Jumufraktiv.inverseGaussianPDF (μ lam θ : ℝ) : ℝ :=
  √(lam / ((2 : ℝ) * Real.pi * θ ^ (3 : ℕ))) * Real.exp (-(lam * (θ - μ) ^ (2 : ℕ) / ((2 : ℝ) * μ ^ (2 : ℕ) * θ)))
```

### `Jumufraktiv.inverseGaussianPrior`
<!-- Jumufraktiv.inverseGaussianPrior | 4476422079146478793 | 13741477568374527625 -->

The inverse Gaussian prior, the distribution on the positive numbers with the density above.

```lean
Jumufraktiv.inverseGaussianPrior (μ lam : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.densityMeasure (Set.Ioi (0 : ℝ)) (Jumufraktiv.inverseGaussianPDF μ lam)
```

Rests on: `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`

### `Jumufraktiv.inverseGaussianPrior_eq_gigPrior`
<!-- Jumufraktiv.inverseGaussianPrior_eq_gigPrior | 14135091467697473419 | 1912484939004531896 -->

The inverse Gaussian prior with mean $\mu > 0$ and shape $\lambda > 0$ is the generalized
inverse Gaussian prior with $p = -1/2$, $\chi = \lambda$ and $\psi = \lambda / \mu^2$.

```lean
Jumufraktiv.inverseGaussianPrior_eq_gigPrior {μ lam : ℝ} (hμ : (0 : ℝ) < μ) (hl : (0 : ℝ) < lam) :
  Jumufraktiv.inverseGaussianPrior μ lam = Jumufraktiv.gigPrior (-(1 / 2 : ℝ)) lam (lam / μ ^ (2 : ℕ))
```

Rests on: `Jumufraktiv.inverseGaussianPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`, `Jumufraktiv.gigPrior`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_neg`, `Jumufraktiv.besselK_one_half`

### `Jumufraktiv.isProbabilityMeasure_inverseGaussianPrior`
<!-- Jumufraktiv.isProbabilityMeasure_inverseGaussianPrior | 16207062009892013457 | 9072427378822779128 -->

The inverse Gaussian prior is a probability distribution for $\mu, \lambda > 0$.

```lean
Jumufraktiv.isProbabilityMeasure_inverseGaussianPrior {μ lam : ℝ} (hμ : (0 : ℝ) < μ) (hl : (0 : ℝ) < lam) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.inverseGaussianPrior μ lam)
```

Rests on: `Jumufraktiv.inverseGaussianPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`

Proof uses: `Jumufraktiv.inverseGaussianPrior_eq_gigPrior`, `Jumufraktiv.isProbabilityMeasure_gigPrior`

### `Jumufraktiv.priorMgf_inverseGaussianPrior`
<!-- Jumufraktiv.priorMgf_inverseGaussianPrior | 3717291754191251674 | 15233019837317732697 -->

The moment-generating function of the inverse Gaussian prior with mean $\mu > 0$ and shape
$\lambda > 0$ is
$M(t) = \exp\!\Big(\frac{\lambda}{\mu} \big(1 - \sqrt{1 - 2\mu^2 t/\lambda}\big)\Big)$ at every
$t \le \lambda / (2\mu^2)$. This includes the last point where $M$ is finite.

```lean
Jumufraktiv.priorMgf_inverseGaussianPrior {t μ lam : ℝ} (hμ : (0 : ℝ) < μ) (hl : (0 : ℝ) < lam)
  (ht : t ≤ lam / ((2 : ℝ) * μ ^ (2 : ℕ))) :
  Jumufraktiv.priorMgf (Jumufraktiv.inverseGaussianPrior μ lam) t =
    Real.exp (lam / μ * ((1 : ℝ) - √((1 : ℝ) - (2 : ℝ) * μ ^ (2 : ℕ) * t / lam)))
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.inverseGaussianPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`

Proof uses: `Jumufraktiv.besselK_neg`, `Jumufraktiv.besselK_one_half`, `Jumufraktiv.besselK_pos`, `Jumufraktiv.caputoDeriv_gigPrior`, `Jumufraktiv.caputoDeriv_gigPrior_edge`, `Jumufraktiv.inverseGaussianPrior_eq_gigPrior`

### `Jumufraktiv.caputoDeriv_inverseGaussianPrior`
<!-- Jumufraktiv.caputoDeriv_inverseGaussianPrior | 6372774796391026449 | 13270144065045127307 -->

The derivative of real order $a$ of the moment-generating function of the inverse Gaussian prior
with mean $\mu > 0$ and shape $\lambda > 0$, at every $t < \lambda / (2\mu^2)$. With
$m = \mu / \sqrt{1 - 2\mu^2 t/\lambda}$ and $z = \lambda / m$ it is
$D^a M(t) = M(t)\, m^a\, K_{a-1/2}(z) / K_{1/2}(z)$.

```lean
Jumufraktiv.caputoDeriv_inverseGaussianPrior {t μ lam : ℝ} (hμ : (0 : ℝ) < μ) (hl : (0 : ℝ) < lam)
  (ht : t < lam / ((2 : ℝ) * μ ^ (2 : ℕ))) (a : ℝ) {m : ℝ} (hm : m = μ / √((1 : ℝ) - (2 : ℝ) * μ ^ (2 : ℕ) * t / lam)) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.inverseGaussianPrior μ lam)) t =
    Jumufraktiv.priorMgf (Jumufraktiv.inverseGaussianPrior μ lam) t * m ^ a *
      (Jumufraktiv.besselK (a - (1 / 2 : ℝ)) (lam / m) / Jumufraktiv.besselK (1 / 2 : ℝ) (lam / m))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.inverseGaussianPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`, `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_neg`, `Jumufraktiv.besselK_one_half`, `Jumufraktiv.besselK_pos`, `Jumufraktiv.caputoDeriv_gigPrior`, `Jumufraktiv.inverseGaussianPrior_eq_gigPrior`, `Jumufraktiv.priorMgf_inverseGaussianPrior`

### `Jumufraktiv.integrable_inverseGaussianPrior_edge_iff`
<!-- Jumufraktiv.integrable_inverseGaussianPrior_edge_iff | 11942064685783022793 | 2775861970815521931 -->

The integral of $\theta^a e^{t\theta}$ over the inverse Gaussian prior at the last point
$t = \lambda / (2\mu^2)$ is finite exactly when $a < 1/2$.

```lean
Jumufraktiv.integrable_inverseGaussianPrior_edge_iff {μ lam : ℝ} (hμ : (0 : ℝ) < μ) (hl : (0 : ℝ) < lam) (a : ℝ) :
  MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (lam / ((2 : ℝ) * μ ^ (2 : ℕ)) * θ))
      (Jumufraktiv.inverseGaussianPrior μ lam) ↔
    a < (1 / 2 : ℝ)
```

Rests on: `Jumufraktiv.inverseGaussianPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`

Proof uses: `Jumufraktiv.integrable_gigPrior_edge_iff`, `Jumufraktiv.inverseGaussianPrior_eq_gigPrior`

### `Jumufraktiv.integrable_exp_inverseGaussianPrior_iff`
<!-- Jumufraktiv.integrable_exp_inverseGaussianPrior_iff | 16489184772512086231 | 4060920539104581258 -->

The moment-generating function of the inverse Gaussian prior is finite exactly for
$t \le \lambda / (2\mu^2)$.

```lean
Jumufraktiv.integrable_exp_inverseGaussianPrior_iff {t μ lam : ℝ} (hμ : (0 : ℝ) < μ) (hl : (0 : ℝ) < lam) :
  MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.inverseGaussianPrior μ lam) ↔
    t ≤ lam / ((2 : ℝ) * μ ^ (2 : ℕ))
```

Rests on: `Jumufraktiv.inverseGaussianPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`

Proof uses: `Jumufraktiv.integrable_exp_gigPrior_iff`, `Jumufraktiv.inverseGaussianPrior_eq_gigPrior`

## Jumufraktiv.Priors.Mixture

### `Jumufraktiv.mixture`
<!-- Jumufraktiv.mixture | 7984714627251463487 | 2520235813252881362 -->

The mixture $\sum_k w_k\, \mu_k$ of finitely many priors $\mu_k$ with weights $w_k \ge 0$. The
weights need not sum to 1, and the priors may be improper.

```lean
Jumufraktiv.mixture.{u_1} {ι : Type u_1} (s : Finset ι) (w : ι → NNReal) (μ : ι → MeasureTheory.Measure ℝ) :
  MeasureTheory.Measure ℝ :=
  ∑ k ∈ s, w k • μ k
```

### `Jumufraktiv.isProbabilityMeasure_mixture`
<!-- Jumufraktiv.isProbabilityMeasure_mixture | 14830517975256374221 | 8157806432140830749 -->

A mixture of probability distributions is a probability distribution when the weights sum
to 1.

```lean
Jumufraktiv.isProbabilityMeasure_mixture.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal}
  {μ : ι → MeasureTheory.Measure ℝ} (hw : ∑ k ∈ s, w k = (1 : NNReal))
  (hμ : ∀ k ∈ s, MeasureTheory.IsProbabilityMeasure (μ k)) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.mixture s w μ)
```

Rests on: `Jumufraktiv.mixture`

### `Jumufraktiv.integrable_mixture_iff`
<!-- Jumufraktiv.integrable_mixture_iff | 387920562147606464 | 6931923320724730207 -->

A function has a finite integral over a mixture exactly when it has one over every component
with a positive weight. With $f(\theta) = e^{t\theta}$, the moment-generating function of the
mixture is finite where those of all these components are finite.

```lean
Jumufraktiv.integrable_mixture_iff.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal}
  {μ : ι → MeasureTheory.Measure ℝ} {f : ℝ → ℝ} :
  MeasureTheory.Integrable f (Jumufraktiv.mixture s w μ) ↔
    ∀ k ∈ s, w k ≠ (0 : NNReal) → MeasureTheory.Integrable f (μ k)
```

Rests on: `Jumufraktiv.mixture`

### `Jumufraktiv.integral_mixture`
<!-- Jumufraktiv.integral_mixture | 5347984835503156754 | 6732895593344827601 -->

The integral over a mixture is the weighted sum of the integrals over the components,
$\int f\, d\big(\sum_k w_k \mu_k\big) = \sum_k w_k \int f\, d\mu_k$, when the integral over every
component with a positive weight is finite.

```lean
Jumufraktiv.integral_mixture.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal} {μ : ι → MeasureTheory.Measure ℝ}
  {f : ℝ → ℝ} (hf : ∀ k ∈ s, w k ≠ (0 : NNReal) → MeasureTheory.Integrable f (μ k)) :
  ∫ (θ : ℝ), f θ ∂Jumufraktiv.mixture s w μ = ∑ k ∈ s, ↑(w k) * ∫ (θ : ℝ), f θ ∂μ k
```

Rests on: `Jumufraktiv.mixture`

### `Jumufraktiv.caputoDeriv_mixture`
<!-- Jumufraktiv.caputoDeriv_mixture | 9844272853351771339 | 17102471366448659396 -->

The derivative of real order $a$ of the moment-generating function of a mixture is
$D^a M(t) = \sum_k w_k\, D^a M_k(t)$. Every component with a positive weight has only positive
values, and its integrals of $e^{t\theta}$ and of $\theta^a e^{t\theta}$ are finite.

```lean
Jumufraktiv.caputoDeriv_mixture.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal} {μ : ι → MeasureTheory.Measure ℝ}
  {a t : ℝ} (hpos : ∀ k ∈ s, w k ≠ (0 : NNReal) → ∀ᵐ (θ : ℝ) ∂μ k, (0 : ℝ) < θ)
  (hint : ∀ k ∈ s, w k ≠ (0 : NNReal) → MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (μ k))
  (hmom : ∀ k ∈ s, w k ≠ (0 : NNReal) → MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (t * θ)) (μ k)) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.mixture s w μ)) t =
    ∑ k ∈ s, ↑(w k) * Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (μ k)) t
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.mixture`

Proof uses: `Jumufraktiv.caputoDeriv_priorMgf`, `Jumufraktiv.integrable_mixture_iff`, `Jumufraktiv.integral_mixture`

### `Jumufraktiv.caputoDeriv_mixture_of_lt`
<!-- Jumufraktiv.caputoDeriv_mixture_of_lt | 7123885112515984977 | 18134808914947930360 -->

The same formula for $a \ge 0$ at every $t < t_0$, where $t_0$ is a point at which the
moment-generating function of every component with a positive weight is finite. Every such component
has only positive values. No other condition is needed.

```lean
Jumufraktiv.caputoDeriv_mixture_of_lt.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal}
  {μ : ι → MeasureTheory.Measure ℝ} {a t t₀ : ℝ} (hpos : ∀ k ∈ s, w k ≠ (0 : NNReal) → ∀ᵐ (θ : ℝ) ∂μ k, (0 : ℝ) < θ)
  (hint : ∀ k ∈ s, w k ≠ (0 : NNReal) → MeasureTheory.Integrable (fun θ => Real.exp (t₀ * θ)) (μ k)) (ht : t < t₀)
  (ha : (0 : ℝ) ≤ a) :
  Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (Jumufraktiv.mixture s w μ)) t =
    ∑ k ∈ s, ↑(w k) * Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (μ k)) t
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.mixture`

Proof uses: `Jumufraktiv.caputoDeriv_mixture`, `Jumufraktiv.integrable_rpow_mul_exp`

### `Jumufraktiv.caputoDeriv_gammaMixture`
<!-- Jumufraktiv.caputoDeriv_gammaMixture | 17228738263876582014 | 15436685539846252671 -->

The derivative of real order $a$ of the moment-generating function of a gamma mixture with
weights $w_k \ge 0$, shapes $\alpha_k > 0$ and rates $\beta_k > 0$, where $a > -\alpha_k$ for every
$k$, is, at every $t$ below the rates of all components with a positive weight,
$D^a M(t) = \sum_k w_k\, \frac{\Gamma(\alpha_k + a)}{\Gamma(\alpha_k)}\,
\frac{\beta_k^{\alpha_k}}{(\beta_k - t)^{\alpha_k + a}}$.

```lean
Jumufraktiv.caputoDeriv_gammaMixture.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal} {a t : ℝ} {α β : ι → ℝ}
  (hα : ∀ k ∈ s, (0 : ℝ) < α k) (hβ : ∀ k ∈ s, (0 : ℝ) < β k) (ht : ∀ k ∈ s, w k ≠ (0 : NNReal) → t < β k)
  (ha : ∀ k ∈ s, (0 : ℝ) < α k + a) :
  Jumufraktiv.caputoDeriv a
      (Jumufraktiv.priorMgf (Jumufraktiv.mixture s w fun k => ProbabilityTheory.gammaMeasure (α k) (β k))) t =
    ∑ k ∈ s, ↑(w k) * (Real.Gamma (α k + a) / Real.Gamma (α k) * (β k ^ α k / (β k - t) ^ (α k + a)))
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.mixture`

Proof uses: `Jumufraktiv.caputoDeriv_gammaMeasure`, `Jumufraktiv.caputoDeriv_mixture`

### `Jumufraktiv.posterior_mixture`
<!-- Jumufraktiv.posterior_mixture | 443029441327477407 | 15124389209092968217 -->

The posterior of a mixture is the mixture of the posteriors of the components. With the
evidence $Z_k = \int L\, d\mu_k$ of each component, the new weights are
$w_k Z_k / \sum_j w_j Z_j$. The likelihood $L$ is nonnegative, and $Z_k$ is finite for every
component with a positive weight. If every such $Z_k$ is 0, both sides are the zero measure.

```lean
Jumufraktiv.posterior_mixture.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal} {μ : ι → MeasureTheory.Measure ℝ}
  {L : ℝ → ℝ} (hL : ∀ k ∈ s, w k ≠ (0 : NNReal) → (0 : ℝ → ℝ) ≤ᵐ[μ k] L)
  (hint : ∀ k ∈ s, w k ≠ (0 : NNReal) → MeasureTheory.Integrable L (μ k)) :
  Jumufraktiv.posterior (Jumufraktiv.mixture s w μ) L =
    Jumufraktiv.mixture s (fun k => ((↑(w k) * ∫ (θ : ℝ), L θ ∂μ k) / ∑ j ∈ s, ↑(w j) * ∫ (θ : ℝ), L θ ∂μ j).toNNReal)
      fun k => Jumufraktiv.posterior (μ k) L
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.mixture`

Proof uses: `Jumufraktiv.integral_mixture`

### `Jumufraktiv.posterior_mixture_kernel`
<!-- Jumufraktiv.posterior_mixture_kernel | 9287018865569387631 | 8871887475577250045 -->

The posterior of a mixture under the likelihood $c\, \theta^a e^{-b\theta}$ with $c > 0$ and a
real $a$. The new weights are $w_k\, D^a M_k(-b) / \sum_j w_j\, D^a M_j(-b)$, where $M_k$ is
the moment-generating function of the component $k$. Every component with a positive weight has only
positive values, and its integrals of $e^{-b\theta}$ and of $\theta^a e^{-b\theta}$ are finite.

```lean
Jumufraktiv.posterior_mixture_kernel.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal}
  {μ : ι → MeasureTheory.Measure ℝ} {a b c : ℝ} (hpos : ∀ k ∈ s, w k ≠ (0 : NNReal) → ∀ᵐ (θ : ℝ) ∂μ k, (0 : ℝ) < θ)
  (hint : ∀ k ∈ s, w k ≠ (0 : NNReal) → MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) (μ k)) (hc : (0 : ℝ) < c)
  (hmom : ∀ k ∈ s, w k ≠ (0 : NNReal) → MeasureTheory.Integrable (fun θ => θ ^ a * Real.exp (-b * θ)) (μ k)) :
  Jumufraktiv.posterior (Jumufraktiv.mixture s w μ) (Jumufraktiv.kernel c a b) =
    Jumufraktiv.mixture s
      (fun k =>
        (↑(w k) * Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (μ k)) (-b) /
            ∑ j ∈ s, ↑(w j) * Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf (μ j)) (-b)).toNNReal)
      fun k => Jumufraktiv.posterior (μ k) (Jumufraktiv.kernel c a b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.mixture`, `Jumufraktiv.kernel`, `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`

Proof uses: `Jumufraktiv.integral_kernel`, `Jumufraktiv.posterior_mixture`

### `Jumufraktiv.posterior_gammaMixture`
<!-- Jumufraktiv.posterior_gammaMixture | 15978796730565169095 | 12873847454616426780 -->

The posterior of a gamma mixture is a gamma mixture. The prior has the weights $w_k \ge 0$, the
shapes $\alpha_k > 0$ and the rates $\beta_k > 0$, and the likelihood is $c\, \theta^a e^{-b\theta}$
with $c > 0$ and real $a$ and $b$. Here $a > -\alpha_k$ for every $k$, and $b > -\beta_k$ for every
component with a positive weight. The components of the posterior have the shapes $\alpha_k + a$ and
the rates $\beta_k + b$. Their weights are $v_k / \sum_j v_j$ with
$v_k = w_k\, \frac{\Gamma(\alpha_k + a)}{\Gamma(\alpha_k)}\,
\frac{\beta_k^{\alpha_k}}{(\beta_k + b)^{\alpha_k + a}}$.

```lean
Jumufraktiv.posterior_gammaMixture.{u_1} {ι : Type u_1} {s : Finset ι} {w : ι → NNReal} {a b c : ℝ} {α β : ι → ℝ}
  (hα : ∀ k ∈ s, (0 : ℝ) < α k) (hβ : ∀ k ∈ s, (0 : ℝ) < β k) (hc : (0 : ℝ) < c) (ha : ∀ k ∈ s, (0 : ℝ) < α k + a)
  (hb : ∀ k ∈ s, w k ≠ (0 : NNReal) → (0 : ℝ) < β k + b) {v : ι → ℝ}
  (hv : ∀ (k : ι), v k = ↑(w k) * (Real.Gamma (α k + a) / Real.Gamma (α k) * (β k ^ α k / (β k + b) ^ (α k + a)))) :
  Jumufraktiv.posterior (Jumufraktiv.mixture s w fun k => ProbabilityTheory.gammaMeasure (α k) (β k))
      (Jumufraktiv.kernel c a b) =
    Jumufraktiv.mixture s (fun k => (v k / ∑ j ∈ s, v j).toNNReal) fun k =>
      ProbabilityTheory.gammaMeasure (α k + a) (β k + b)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.mixture`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.caputoDeriv_gammaMeasure`, `Jumufraktiv.posterior_gammaMeasure`, `Jumufraktiv.posterior_mixture_kernel`

## Jumufraktiv.Priors.TruncatedNormal

### `Jumufraktiv.normalTail`
<!-- Jumufraktiv.normalTail | 10226729070421976415 | 12478825175948423541 -->

The tail probability $S(x)$ of the standard normal distribution, which is the probability that a
standard normal variable exceeds $x$.

```lean
Jumufraktiv.normalTail (x : ℝ) : ℝ :=
  (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real (Set.Ioi x)
```

### `Jumufraktiv.normalTail_eq_integral`
<!-- Jumufraktiv.normalTail_eq_integral | 7592683713586553693 | 11084510102327178216 -->

$S(x) = \frac{1}{\sqrt{2\pi}} \int_x^\infty e^{-y^2/2}\, dy$.

```lean
Jumufraktiv.normalTail_eq_integral (x : ℝ) :
  Jumufraktiv.normalTail x = (√((2 : ℝ) * Real.pi))⁻¹ * ∫ (y : ℝ) in Set.Ioi x, Real.exp (-(y ^ (2 : ℕ) / (2 : ℝ)))
```

Rests on: `Jumufraktiv.normalTail`

### `Jumufraktiv.truncatedNormalPDF`
<!-- Jumufraktiv.truncatedNormalPDF | 12292592307736382216 | 12523792889082674701 -->

The density of the truncated normal prior with location $\mu$, scale $\sigma > 0$ and lower
limit $\ell$ at $\theta > \ell$, $\frac{1}{\sigma \sqrt{2\pi}\, S(\alpha)}\,
\exp\!\Big(-\frac{(\theta - \mu)^2}{2\sigma^2}\Big)$ with $\alpha = (\ell - \mu) / \sigma$.

```lean
Jumufraktiv.truncatedNormalPDF (μ σ ℓ θ : ℝ) : ℝ :=
  (1 : ℝ) / (σ * √((2 : ℝ) * Real.pi) * Jumufraktiv.normalTail ((ℓ - μ) / σ)) *
  Real.exp (-((θ - μ) ^ (2 : ℕ) / ((2 : ℝ) * σ ^ (2 : ℕ))))
```

Rests on: `Jumufraktiv.normalTail`

### `Jumufraktiv.truncatedNormalPrior`
<!-- Jumufraktiv.truncatedNormalPrior | 9278197909967808463 | 2960455122225423813 -->

The truncated normal prior, the distribution on $\theta > \ell$ with the density above.

```lean
Jumufraktiv.truncatedNormalPrior (μ σ ℓ : ℝ) : MeasureTheory.Measure ℝ :=
  Jumufraktiv.densityMeasure (Set.Ioi ℓ) (Jumufraktiv.truncatedNormalPDF μ σ ℓ)
```

Rests on: `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

### `Jumufraktiv.truncatedNormalPrior_pos`
<!-- Jumufraktiv.truncatedNormalPrior_pos | 8853233527542684705 | 9218730460254904014 -->

The truncated normal prior with a lower limit $\ell \ge 0$ has only positive values, so the
general results for priors apply to it.

```lean
Jumufraktiv.truncatedNormalPrior_pos {μ σ ℓ : ℝ} (hℓ : (0 : ℝ) ≤ ℓ) :
  ∀ᵐ (θ : ℝ) ∂Jumufraktiv.truncatedNormalPrior μ σ ℓ, (0 : ℝ) < θ
```

Rests on: `Jumufraktiv.truncatedNormalPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

### `Jumufraktiv.isProbabilityMeasure_truncatedNormalPrior`
<!-- Jumufraktiv.isProbabilityMeasure_truncatedNormalPrior | 13959120790086099038 | 4382007334935547436 -->

The truncated normal prior is a probability distribution for every real $\mu$ and $\ell$ and
every $\sigma > 0$.

```lean
Jumufraktiv.isProbabilityMeasure_truncatedNormalPrior {σ : ℝ} (hσ : (0 : ℝ) < σ) (μ ℓ : ℝ) :
  MeasureTheory.IsProbabilityMeasure (Jumufraktiv.truncatedNormalPrior μ σ ℓ)
```

Rests on: `Jumufraktiv.truncatedNormalPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

Proof uses: `Jumufraktiv.normalTail_eq_integral`

### `Jumufraktiv.truncatedNormalPrior_eq_cond`
<!-- Jumufraktiv.truncatedNormalPrior_eq_cond | 287894881517470104 | 7551633480554375624 -->

The truncated normal prior with location $\mu$, scale $\sigma > 0$ and lower limit $\ell$ is the
normal distribution with mean $\mu$ and variance $\sigma^2$, conditioned on $\theta > \ell$.

```lean
Jumufraktiv.truncatedNormalPrior_eq_cond {σ : ℝ} (hσ : (0 : ℝ) < σ) (μ ℓ : ℝ) :
  Jumufraktiv.truncatedNormalPrior μ σ ℓ = (ProbabilityTheory.gaussianReal μ (σ ^ (2 : ℕ)).toNNReal)[|Set.Ioi ℓ]
```

Rests on: `Jumufraktiv.truncatedNormalPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

Proof uses: `Jumufraktiv.normalTail_eq_integral`

### `Jumufraktiv.integrable_exp_truncatedNormalPrior`
<!-- Jumufraktiv.integrable_exp_truncatedNormalPrior | 9219406301818675220 | 13872767839407697196 -->

The moment-generating function of the truncated normal prior is finite at every real $t$.

```lean
Jumufraktiv.integrable_exp_truncatedNormalPrior {σ : ℝ} (hσ : (0 : ℝ) < σ) (μ ℓ t : ℝ) :
  MeasureTheory.Integrable (fun θ => Real.exp (t * θ)) (Jumufraktiv.truncatedNormalPrior μ σ ℓ)
```

Rests on: `Jumufraktiv.truncatedNormalPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

Proof uses: `Jumufraktiv.normalTail_eq_integral`

### `Jumufraktiv.priorMgf_truncatedNormalPrior`
<!-- Jumufraktiv.priorMgf_truncatedNormalPrior | 834313656961787228 | 4648633545873060525 -->

The moment-generating function of the truncated normal prior with location $\mu$, scale
$\sigma > 0$ and lower limit $\ell$ is, at every real $t$ and with $\alpha = (\ell - \mu)/\sigma$,
$M(t) = \exp\!\big(\mu t + \frac{1}{2} \sigma^2 t^2\big)\,
\frac{S(\alpha - \sigma t)}{S(\alpha)}$.

```lean
Jumufraktiv.priorMgf_truncatedNormalPrior {σ : ℝ} (hσ : (0 : ℝ) < σ) (μ ℓ t : ℝ) :
  Jumufraktiv.priorMgf (Jumufraktiv.truncatedNormalPrior μ σ ℓ) t =
    Real.exp (μ * t + σ ^ (2 : ℕ) * t ^ (2 : ℕ) / (2 : ℝ)) *
      (Jumufraktiv.normalTail ((ℓ - μ) / σ - σ * t) / Jumufraktiv.normalTail ((ℓ - μ) / σ))
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.truncatedNormalPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

Proof uses: `Jumufraktiv.normalTail_eq_integral`

### `Jumufraktiv.integral_id_truncatedNormalPrior`
<!-- Jumufraktiv.integral_id_truncatedNormalPrior | 4420983742427940746 | 7814342034358852005 -->

The mean of the truncated normal prior with location $\mu$, scale $\sigma > 0$ and lower limit
$\ell$ is $\mu + \sigma\, \frac{e^{-\alpha^2/2}}{\sqrt{2\pi}\, S(\alpha)}$ with
$\alpha = (\ell - \mu)/\sigma$.

```lean
Jumufraktiv.integral_id_truncatedNormalPrior {σ : ℝ} (hσ : (0 : ℝ) < σ) (μ ℓ : ℝ) :
  ∫ (θ : ℝ), θ ∂Jumufraktiv.truncatedNormalPrior μ σ ℓ =
    μ +
      σ *
        (Real.exp (-(((ℓ - μ) / σ) ^ (2 : ℕ) / (2 : ℝ))) /
          (√((2 : ℝ) * Real.pi) * Jumufraktiv.normalTail ((ℓ - μ) / σ)))
```

Rests on: `Jumufraktiv.truncatedNormalPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

Proof uses: `Jumufraktiv.normalTail_eq_integral`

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
<!-- Jumufraktiv.Example.posterior_mgf_flat | 1417493245577732476 | 14349082535638844903 -->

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
<!-- Jumufraktiv.Example.posterior_gamma | 17434898750028850050 | 16850671853297039237 -->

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
<!-- Jumufraktiv.Example.posterior_half_moment | 14790388209764461936 | 13929194112115097745 -->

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
<!-- Jumufraktiv.Example.isProbabilityMeasure_heavyTail_iff | 7264974297474106901 | 1262325768886648986 -->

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
<!-- Jumufraktiv.Example.posterior_moment_heavyTail | 3418699413192624736 | 9451442457005502396 -->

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
<!-- Jumufraktiv.Example.integrable_posterior_heavyTail_iff | 15888859679198303180 | 5509515632437939639 -->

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
<!-- Jumufraktiv.Example.caputoDeriv_betaPrime | 12302903738626734697 | 15203311146597705773 -->

For the beta-prime prior with shapes 1/2 and 3/2 and scale 2,
$M''(-1) = \frac{6}{\sqrt{\pi}}\, U(5/2, 3/2, 2)$.

```lean
Jumufraktiv.Example.caputoDeriv_betaPrime :
  Jumufraktiv.caputoDeriv (2 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure (1 / 2 : ℝ) (3 / 2 : ℝ) (2 : ℝ)))
      (-1 : ℝ) =
    (6 : ℝ) / √Real.pi * Jumufraktiv.tricomiU (5 / 2 : ℝ) (3 / 2 : ℝ) (2 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`, `Jumufraktiv.tricomiU`

Proof uses: `Jumufraktiv.caputoDeriv_betaPrimeMeasure`

### `Jumufraktiv.Example.caputoDeriv_betaPrime_zero`
<!-- Jumufraktiv.Example.caputoDeriv_betaPrime_zero | 1833066344971663957 | 18345453286712853944 -->

This beta-prime prior has the mean $M'(0) = 2$.

```lean
Jumufraktiv.Example.caputoDeriv_betaPrime_zero :
  Jumufraktiv.caputoDeriv (1 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.betaPrimeMeasure (1 / 2 : ℝ) (3 / 2 : ℝ) (2 : ℝ)))
      (0 : ℝ) =
    (2 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.betaPrimeMeasure`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.betaPrimePDF`

Proof uses: `Jumufraktiv.caputoDeriv_betaPrimeMeasure_zero`

## Jumufraktiv.Examples.Inference

### `Jumufraktiv.Example.posterior_in_steps`
<!-- Jumufraktiv.Example.posterior_in_steps | 7657944137943176284 | 4579724767966402439 -->

The counts 2 and 1 with exposure 1 have the likelihoods $\theta^2 e^{-\theta} / 2$ and
$\theta e^{-\theta}$. Updating with the first count and then the second gives the posterior under
$\theta^3 e^{-2\theta} / 2$.

```lean
Jumufraktiv.Example.posterior_in_steps :
  Jumufraktiv.posterior
      (Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ)))
      (Jumufraktiv.kernel (1 : ℝ) (1 : ℝ) (1 : ℝ)) =
    Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 / 2 : ℝ) (3 : ℝ) (2 : ℝ))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_kernel`, `Jumufraktiv.posterior_posterior_kernel`

### `Jumufraktiv.Example.predictive_flat`
<!-- Jumufraktiv.Example.predictive_flat | 8148546500793560911 | 17921722777074334205 -->

After the count 2, the next count is 1 with the predictive probability 3/16.

```lean
Jumufraktiv.Example.predictive_flat :
  ∫ (θ : ℝ),
      Jumufraktiv.kernel (1 : ℝ) (1 : ℝ) (1 : ℝ)
        θ ∂Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ)) =
    (3 / 16 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_kernel_posterior`

### `Jumufraktiv.Example.joint_predictive_flat`
<!-- Jumufraktiv.Example.joint_predictive_flat | 218099605144546668 | 7893237938073778558 -->

After the count 2, the next two counts are 1 and 0 with the joint predictive probability 1/27.
The two counts share $\theta$, so this is not the product of their separate probabilities.

```lean
Jumufraktiv.Example.joint_predictive_flat :
  ∫ (θ : ℝ),
      ∏ i,
        Jumufraktiv.kernel (1 : ℝ) (![(1 : ℝ), (0 : ℝ)] i) (1 : ℝ)
          θ ∂Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ)) =
    (1 / 27 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_prod_kernel_posterior`

### `Jumufraktiv.Example.evidence_in_steps`
<!-- Jumufraktiv.Example.evidence_in_steps | 894759879458554522 | 12522519790344399103 -->

The evidence of both counts is $1 \cdot 3/16$, the evidence of the first times the predictive
probability of the second.

```lean
Jumufraktiv.Example.evidence_in_steps :
  ∫ (θ : ℝ),
      Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ) θ *
        Jumufraktiv.kernel (1 : ℝ) (1 : ℝ) (1 : ℝ) θ ∂Jumufraktiv.Example.flat =
    (3 / 16 : ℝ)
```

Rests on: `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.Example.predictive_flat`, `Jumufraktiv.integral_kernel`, `Jumufraktiv.integral_mul_eq_mul_integral_posterior`

### `Jumufraktiv.Example.hasSum_predictive_flat`
<!-- Jumufraktiv.Example.hasSum_predictive_flat | 14780270037335643518 | 4778224493819571172 -->

The predictive probabilities of the next count, after the count 2 with exposure 1, sum to 1.

```lean
Jumufraktiv.Example.hasSum_predictive_flat :
  HasSum
    (fun y =>
      ↑(1 : NNReal) ^ y / ↑y.factorial *
        (Jumufraktiv.caputoDeriv ((2 : ℝ) + ↑y) (Jumufraktiv.priorMgf Jumufraktiv.Example.flat)
            ((-1 : ℝ) - ↑(1 : NNReal)) /
          Jumufraktiv.caputoDeriv (2 : ℝ) (Jumufraktiv.priorMgf Jumufraktiv.Example.flat) (-1 : ℝ)))
    (1 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.Example.flat`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.hasSum_predictive_poisson`, `Jumufraktiv.integral_kernel`

### `Jumufraktiv.Example.integral_predictive_pareto`
<!-- Jumufraktiv.Example.integral_predictive_pareto | 5953567558844435808 | 13322002214436099780 -->

After one observation $e$ from a Pareto distribution with the scale 1, the predictive density of
the next one has the integral 1 over $y > 1$.

```lean
Jumufraktiv.Example.integral_predictive_pareto :
  ∫ (y : ℝ) in Set.Ioi (1 : ℝ),
      (1 : ℝ) / y *
        (Jumufraktiv.caputoDeriv ((1 : ℝ) + (1 : ℝ)) (Jumufraktiv.priorMgf Jumufraktiv.Example.flat)
            ((-1 : ℝ) - Real.log (y / (1 : ℝ))) /
          Jumufraktiv.caputoDeriv (1 : ℝ) (Jumufraktiv.priorMgf Jumufraktiv.Example.flat) (-1 : ℝ)) =
    (1 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.Example.flat`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_kernel`, `Jumufraktiv.integral_pareto_eq_one`, `Jumufraktiv.integral_predictive_kernel`

### `Jumufraktiv.Example.caputoDeriv_posterior_flat`
<!-- Jumufraktiv.Example.caputoDeriv_posterior_flat | 16319294717171529779 | 14531117696951473194 -->

The posterior after the count 2 is the gamma distribution with shape 3 and rate 1. The first
derivative of its moment-generating function at $-1$ is 3/16.

```lean
Jumufraktiv.Example.caputoDeriv_posterior_flat :
  Jumufraktiv.caputoDeriv (1 : ℝ)
      (Jumufraktiv.priorMgf
        (Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ))))
      (-1 : ℝ) =
    (3 / 16 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.caputoDeriv_priorMgf_posterior`

### `Jumufraktiv.Example.evidence_multiples`
<!-- Jumufraktiv.Example.evidence_multiples | 888833854590964145 | 4899897536997817819 -->

Two counts of 1, whose means are $\theta/2$ and $3\theta/2$, have the evidence 3/16.

```lean
Jumufraktiv.Example.evidence_multiples :
  ∫ (θ : ℝ),
      ∏ i, Jumufraktiv.kernel (1 : ℝ) (1 : ℝ) (1 : ℝ) (![(1 / 2 : ℝ), (3 / 2 : ℝ)] i * θ) ∂Jumufraktiv.Example.flat =
    (3 / 16 : ℝ)
```

Rests on: `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_prod_kernel_mul`

### `Jumufraktiv.Example.evidence_of_multiple`
<!-- Jumufraktiv.Example.evidence_of_multiple | 11112493088289191659 | 1116545104220069394 -->

The flat prior with the density 7 in place of 1 gives the count 2 the evidence 7 in place of 1,
and the same posterior.

```lean
Jumufraktiv.Example.evidence_of_multiple :
  ∫ (θ : ℝ), Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ) θ ∂(7 : ENNReal) • Jumufraktiv.Example.flat = (7 : ℝ) ∧
    Jumufraktiv.posterior ((7 : ENNReal) • Jumufraktiv.Example.flat) (Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ)) =
      Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ))
```

Rests on: `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`, `Jumufraktiv.posterior`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_kernel`, `Jumufraktiv.posterior_smul`

### `Jumufraktiv.Example.caputoDeriv_incompleteMgf_flat`
<!-- Jumufraktiv.Example.caputoDeriv_incompleteMgf_flat | 3460804016660946976 | 12695133784507429522 -->

The first derivative of the incomplete moment-generating function of the flat prior with $u = 1$
is $\int_0^1 \theta e^\theta\, d\theta = 1$ at $t = 1$. The complete one is infinite there.

```lean
Jumufraktiv.Example.caputoDeriv_incompleteMgf_flat :
  Jumufraktiv.caputoDeriv (1 : ℝ) (Jumufraktiv.incompleteMgf Jumufraktiv.Example.flat (1 : ℝ)) (1 : ℝ) = (1 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.incompleteMgf`, `Jumufraktiv.Example.flat`

Proof uses: `Jumufraktiv.caputoDeriv_incompleteMgf`

### `Jumufraktiv.Example.posterior_median`
<!-- Jumufraktiv.Example.posterior_median | 17752370137279754815 | 5337766626664672535 -->

After the count 0 with exposure 1, the posterior under the flat prior is the exponential
distribution with rate 1, and its median is $\log 2$.

```lean
Jumufraktiv.Example.posterior_median :
  (Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 : ℝ) (0 : ℝ) (1 : ℝ))).real
      (Set.Iic (Real.log (2 : ℝ))) =
    (1 / 2 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.posterior_real_Iic`

### `Jumufraktiv.Example.existsUnique_median`
<!-- Jumufraktiv.Example.existsUnique_median | 11928115661776942102 | 4496769890748294679 -->

The median is the only point with this probability.

```lean
Jumufraktiv.Example.existsUnique_median :
  ∃! u,
    (Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 : ℝ) (0 : ℝ) (1 : ℝ))).real (Set.Iic u) =
      (1 / 2 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.existsUnique_quantile`, `Jumufraktiv.integral_kernel`

### `Jumufraktiv.Example.posterior_interval`
<!-- Jumufraktiv.Example.posterior_interval | 10991061661182302567 | 3349625751010437050 -->

The equal-tailed interval with the probability 1/2 is $\log(4/3) < \theta \le \log 4$.

```lean
Jumufraktiv.Example.posterior_interval :
  (Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 : ℝ) (0 : ℝ) (1 : ℝ))).real
        (Set.Ioc (Real.log (4 / 3 : ℝ)) (Real.log (4 : ℝ))) =
      (1 / 2 : ℝ) ∧
    (Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 : ℝ) (0 : ℝ) (1 : ℝ))).real
        (Set.Ioi (Real.log (4 : ℝ))) =
      ((1 : ℝ) - (1 / 2 : ℝ)) / (2 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_kernel`, `Jumufraktiv.isProbabilityMeasure_posterior_iff`, `Jumufraktiv.posterior_real_Iic`, `Jumufraktiv.real_Ioc_of_quantiles`

### `Jumufraktiv.Example.posterior_density_flat`
<!-- Jumufraktiv.Example.posterior_density_flat | 16125669121753950222 | 17079316477614279339 -->

After the count 2 with exposure 1, the posterior has the density $\theta^2 e^{-\theta} / 2$ at
$\theta > 0$.

```lean
Jumufraktiv.Example.posterior_density_flat :
  Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ)) =
    MeasureTheory.volume.withDensity fun θ =>
      ENNReal.ofReal ((Set.Ioi (0 : ℝ)).indicator (1 : ℝ → ℝ) θ * (θ ^ (2 : ℝ) * Real.exp ((-1 : ℝ) * θ)) / (2 : ℝ))
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.posterior_kernel_withDensity`

### `Jumufraktiv.Example.posterior_variance_flat`
<!-- Jumufraktiv.Example.posterior_variance_flat | 664051822294182530 | 5142455486483858895 -->

The mean of $(\theta - 3)^2$ over this posterior is 3. The posterior is the gamma distribution
with shape 3 and rate 1, whose mean is 3, so this is its variance.

```lean
Jumufraktiv.Example.posterior_variance_flat :
  ∫ (θ : ℝ),
      (θ - (3 : ℝ)) ^
        (2 : ℕ) ∂Jumufraktiv.posterior Jumufraktiv.Example.flat (Jumufraktiv.kernel (1 / 2 : ℝ) (2 : ℝ) (1 : ℝ)) =
    (3 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.flat`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_rpow_posterior`, `Jumufraktiv.integral_sub_pow_posterior`

### `Jumufraktiv.Example.evidence_pareto`
<!-- Jumufraktiv.Example.evidence_pareto | 1940889896394779732 | 14468463148471010625 -->

Two observations $e$ from a Pareto distribution with the scale 1 have the evidence $e^{-2} / 4$
under the flat prior for the shape.

```lean
Jumufraktiv.Example.evidence_pareto :
  ∫ (θ : ℝ), ∏ _i, ProbabilityTheory.paretoPDFReal (1 : ℝ) θ (Real.exp (1 : ℝ)) ∂Jumufraktiv.Example.flat =
    Real.exp (-2 : ℝ) / (4 : ℝ)
```

Rests on: `Jumufraktiv.Example.flat`

Proof uses: `Jumufraktiv.Example.caputoDeriv_flat`, `Jumufraktiv.integral_prod_of_eq_kernel`, `Jumufraktiv.paretoPDFReal_eq_kernel`

## Jumufraktiv.Examples.Linear

### `Jumufraktiv.Example.expPrior`
<!-- Jumufraktiv.Example.expPrior | 15874762925006026321 | 18275961979036143001 -->

The exponential prior of rate 1, which is the gamma distribution with shape 1 and rate 1.

```lean
Jumufraktiv.Example.expPrior : MeasureTheory.Measure ℝ :=
  ProbabilityTheory.gammaMeasure (1 : ℝ) (1 : ℝ)
```

### `Jumufraktiv.Example.coupled`
<!-- Jumufraktiv.Example.coupled | 12414776639846146090 | 13234826748750753 -->

Two Poisson counts, 1 with the mean $\theta_0$ and 2 with the mean $1 + \theta_0 + \theta_1$.
The power of the second is multiplied out, and the first has one term.

```lean
Jumufraktiv.Example.coupled : Jumufraktiv.LinearModel (Fin (2 : ℕ)) (Fin (2 : ℕ)) :=
  { c := ![(1 : ℝ), (1 / 2 : ℝ)], a := ![(1 : ℝ), (2 : ℝ)], b := ![(1 : ℝ), (1 : ℝ)], d := ![(0 : ℝ), (1 : ℝ)],
  R := ![![(1 : ℝ), (0 : ℝ)], ![(1 : ℝ), (1 : ℝ)]], expanded := {(1 : Fin (2 : ℕ))},
  term := ![some (0 : Fin (2 : ℕ)), none] }
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.Example.evidence_coupled`
<!-- Jumufraktiv.Example.evidence_coupled | 71113958257614418 | 13830125016681401605 -->

The evidence of the counts 1 and 2 is $\frac{31}{216}\, e^{-1}$.

```lean
Jumufraktiv.Example.evidence_coupled :
  (∫ (θ : Fin (2 : ℕ) → ℝ),
      Jumufraktiv.Example.coupled.likelihood θ ∂MeasureTheory.Measure.pi fun x => Jumufraktiv.Example.expPrior) =
    (31 / 216 : ℝ) * Real.exp (-1 : ℝ)
```

Rests on: `Jumufraktiv.Example.expPrior`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.LinearModel`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.Example.coupled`

Proof uses: `Jumufraktiv.LinearModel.integrable_tilt_iff`, `Jumufraktiv.LinearModel.integral_likelihood`, `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.Example.mean_coupled`
<!-- Jumufraktiv.Example.mean_coupled | 11720864440092497575 | 15979023150958251743 -->

The posterior mean of $\theta_0$ given the counts 1 and 2 is 82/93.

```lean
Jumufraktiv.Example.mean_coupled :
  ∫ (θ : Fin (2 : ℕ) → ℝ),
      ∏ j,
        θ j ^
          ![(1 : ℝ), (0 : ℝ)]
            j ∂Jumufraktiv.posterior (MeasureTheory.Measure.pi fun x => Jumufraktiv.Example.expPrior)
        Jumufraktiv.Example.coupled.likelihood =
    (82 / 93 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.expPrior`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.LinearModel`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.Example.coupled`

Proof uses: `Jumufraktiv.LinearModel.integrable_tilt_iff`, `Jumufraktiv.LinearModel.integral_rpow_posterior`, `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.Example.mgf_coupled`
<!-- Jumufraktiv.Example.mgf_coupled | 1065601043649217271 | 5339610329695528557 -->

The joint moment-generating function of the posterior given the counts 1 and 2 has the value
567/62 at $r = (1, 1)$.

```lean
Jumufraktiv.Example.mgf_coupled :
  ∫ (θ : Fin (2 : ℕ) → ℝ),
      Real.exp
        (∑ j,
          ![(1 : ℝ), (1 : ℝ)] j *
            θ
              j) ∂Jumufraktiv.posterior (MeasureTheory.Measure.pi fun x => Jumufraktiv.Example.expPrior)
        Jumufraktiv.Example.coupled.likelihood =
    (567 / 62 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.expPrior`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.LinearModel`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.Example.coupled`

Proof uses: `Jumufraktiv.LinearModel.integrable_tilt_iff`, `Jumufraktiv.LinearModel.integral_exp_posterior`, `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.Example.evidence_offset`
<!-- Jumufraktiv.Example.evidence_offset | 1961263786408201903 | 16637981935023928315 -->

The evidence of one Poisson count 1 with the mean $1 + \theta$ is $\frac{3}{4}\, e^{-1}$. It is
$e^{-1} \big(M(-1) + M'(-1)\big)$.

```lean
Jumufraktiv.Example.evidence_offset :
  (∫ (θ : Fin (1 : ℕ) → ℝ),
      ∏ _i,
        (ProbabilityTheory.poissonMeasure ((1 : NNReal) * ((1 : NNReal) + ∑ j, (1 : NNReal) * (θ j).toNNReal))).real
          {(1 : ℕ)} ∂MeasureTheory.Measure.pi fun x => Jumufraktiv.Example.expPrior) =
    (3 / 4 : ℝ) * Real.exp (-1 : ℝ)
```

Rests on: `Jumufraktiv.Example.expPrior`

Proof uses: `Jumufraktiv.LinearModel.integral_poisson_of_isFiniteMeasure`, `Jumufraktiv.caputoDeriv_priorMgf`

### `Jumufraktiv.Example.separate`
<!-- Jumufraktiv.Example.separate | 3825363759336473414 | 6399983067458252835 -->

Three Poisson counts. The first is 1 with the mean $\theta_0$, the second is 1 with the mean
$1 + \theta_1$, and the third is 0 with the mean $\theta_0 + \theta_1$.

```lean
Jumufraktiv.Example.separate : Jumufraktiv.LinearModel (Fin (3 : ℕ)) (Fin (2 : ℕ)) :=
  { c := (1 : Fin (3 : ℕ) → ℝ), a := ![(1 : ℝ), (1 : ℝ), (0 : ℝ)], b := (1 : Fin (3 : ℕ) → ℝ),
  d := ![(0 : ℝ), (1 : ℝ), (0 : ℝ)], R := ![![(1 : ℝ), (0 : ℝ)], ![(0 : ℝ), (1 : ℝ)], ![(1 : ℝ), (1 : ℝ)]],
  expanded := {(1 : Fin (3 : ℕ)), (2 : Fin (3 : ℕ))}, term := ![some (0 : Fin (2 : ℕ)), none, none] }
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.Example.evidence_separate`
<!-- Jumufraktiv.Example.evidence_separate | 15949328583677291124 | 280615918603025764 -->

The third count is 0, so it does not couple the two latent parameters, and each is a cluster.
The evidence is $\frac{1}{9} \cdot \frac{4}{9}\, e^{-1}$.

```lean
Jumufraktiv.Example.evidence_separate :
  (∫ (θ : Fin (2 : ℕ) → ℝ),
      Jumufraktiv.Example.separate.likelihood θ ∂MeasureTheory.Measure.pi fun x => Jumufraktiv.Example.expPrior) =
    (4 / 81 : ℝ) * Real.exp (-1 : ℝ)
```

Rests on: `Jumufraktiv.Example.expPrior`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.LinearModel`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.Example.separate`

Proof uses: `Jumufraktiv.integral_linear_clusters`

### `Jumufraktiv.Example.mean_separate`
<!-- Jumufraktiv.Example.mean_separate | 2925501307177256182 | 13380956185438253574 -->

The posterior of $\theta_0$ given these counts is the posterior under the likelihood
$\theta\, e^{-2\theta}$ of one parameter, and its mean is 2/3.

```lean
Jumufraktiv.Example.mean_separate :
  ∫ (x : ℝ),
      x ∂MeasureTheory.Measure.map (fun θ => θ (0 : Fin (2 : ℕ)))
        (Jumufraktiv.posterior (MeasureTheory.Measure.pi fun x => Jumufraktiv.Example.expPrior)
          Jumufraktiv.Example.separate.likelihood) =
    (2 / 3 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.Example.expPrior`, `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.LinearModel`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.Example.separate`

Proof uses: `Jumufraktiv.Example.evidence_separate`, `Jumufraktiv.LinearModel.map_eval_posterior`, `Jumufraktiv.integral_posterior`

### `Jumufraktiv.Example.halfOrder`
<!-- Jumufraktiv.Example.halfOrder | 2804664282061069472 | 9967234630251846241 -->

One observation with the likelihood $\beta^{1/2} e^{-\beta}$ and $\beta = \theta_0 + \theta_1$.
It involves both latent parameters, and its order is not whole.

```lean
Jumufraktiv.Example.halfOrder : Jumufraktiv.LinearModel (Fin (1 : ℕ)) (Fin (2 : ℕ)) :=
  { c := (1 : Fin (1 : ℕ) → ℝ), a := fun x => (1 / 2 : ℝ), b := (1 : Fin (1 : ℕ) → ℝ), d := (0 : Fin (1 : ℕ) → ℝ),
  R := (1 : Fin (1 : ℕ) → Fin (2 : ℕ) → ℝ), expanded := Finset.univ, term := fun x => none }
```

Rests on: `Jumufraktiv.LinearModel`

### `Jumufraktiv.Example.integrable_halfOrder`
<!-- Jumufraktiv.Example.integrable_halfOrder | 6045664500393840748 | 10740897617368913619 -->

The evidence of this observation under the exponential priors is finite.

```lean
Jumufraktiv.Example.integrable_halfOrder :
  MeasureTheory.Integrable Jumufraktiv.Example.halfOrder.likelihood
    (MeasureTheory.Measure.pi fun x => Jumufraktiv.Example.expPrior)
```

Rests on: `Jumufraktiv.LinearModel.likelihood`, `Jumufraktiv.LinearModel`, `Jumufraktiv.kernel`, `Jumufraktiv.LinearModel.param`, `Jumufraktiv.Example.halfOrder`, `Jumufraktiv.Example.expPrior`

Proof uses: `Jumufraktiv.LinearModel.integrable_tilt_iff`

## Jumufraktiv.Examples.Priors

### `Jumufraktiv.Example.pareto_order_four`
<!-- Jumufraktiv.Example.pareto_order_four | 10320189139023155505 | 11366018106551909096 -->

The Pareto prior with shape 3 and minimum 2 has the fourth derivative
$M^{(4)}(-1) = 24\, e^{-2}$, although its fourth moment is infinite.

```lean
Jumufraktiv.Example.pareto_order_four :
  Jumufraktiv.caputoDeriv (4 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.paretoPrior (3 : ℝ) (2 : ℝ))) (-1 : ℝ) =
    (24 : ℝ) * Real.exp (-2 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.paretoPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_paretoPrior`, `Jumufraktiv.upperGamma_one`

### `Jumufraktiv.Example.pareto_mean`
<!-- Jumufraktiv.Example.pareto_mean | 10195687988217165067 | 1656196557768793513 -->

The Pareto prior with shape 3 and minimum 2 has the mean 3.

```lean
Jumufraktiv.Example.pareto_mean :
  Jumufraktiv.caputoDeriv (1 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.paretoPrior (3 : ℝ) (2 : ℝ))) (0 : ℝ) = (3 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.paretoPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_paretoPrior_zero`

### `Jumufraktiv.Example.heaviside_transform`
<!-- Jumufraktiv.Example.heaviside_transform | 7175738458128116453 | 13060897423367387292 -->

The heaviside prior with threshold 1 has the Laplace transform $M(-2) = e^{-2} / 2$.

```lean
Jumufraktiv.Example.heaviside_transform :
  Jumufraktiv.priorMgf (Jumufraktiv.heavisidePrior (1 : ℝ)) (-2 : ℝ) = Real.exp (-2 : ℝ) / (2 : ℝ)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.heavisidePrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.priorMgf_heavisidePrior`

### `Jumufraktiv.Example.power_half_order`
<!-- Jumufraktiv.Example.power_half_order | 5912060611653821051 | 16191179907037780444 -->

The power prior with exponent $1/2$ has the derivative of order $1/2$
$D^{1/2} M(-4) = 1/4$.

```lean
Jumufraktiv.Example.power_half_order :
  Jumufraktiv.caputoDeriv (1 / 2 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.powerPrior (1 / 2 : ℝ))) (-4 : ℝ) = (1 / 4 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.powerPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_powerPrior`

### `Jumufraktiv.Example.logUniform_order_one`
<!-- Jumufraktiv.Example.logUniform_order_one | 13604208462790202844 | 6595572906672410400 -->

The truncated log-uniform prior with lower limit $1/2$ has the first derivative
$M'(-2) = e^{-1} / 2$.

```lean
Jumufraktiv.Example.logUniform_order_one :
  Jumufraktiv.caputoDeriv (1 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.logUniformPrior (1 / 2 : ℝ))) (-2 : ℝ) =
    Real.exp (-1 : ℝ) / (2 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.logUniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_logUniformPrior`, `Jumufraktiv.upperGamma_one`

### `Jumufraktiv.Example.uniform_second_moment`
<!-- Jumufraktiv.Example.uniform_second_moment | 13215240566279184793 | 6992455336572146815 -->

The uniform prior between 0 and 2 has the second moment $4/3$.

```lean
Jumufraktiv.Example.uniform_second_moment :
  Jumufraktiv.caputoDeriv (2 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.uniformPrior (0 : ℝ) (2 : ℝ))) (0 : ℝ) =
    (4 / 3 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.uniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_uniformPrior_zero`

### `Jumufraktiv.Example.uniform_mgf`
<!-- Jumufraktiv.Example.uniform_mgf | 4791019645604058414 | 1380768663973256672 -->

The uniform prior between 0 and 2 has $M(-1) = (1 - e^{-2}) / 2$, here from the formula with the
incomplete gamma function at the order 0.

```lean
Jumufraktiv.Example.uniform_mgf :
  Jumufraktiv.caputoDeriv (0 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.uniformPrior (0 : ℝ) (2 : ℝ))) (-1 : ℝ) =
    ((1 : ℝ) - Real.exp (-2 : ℝ)) / (2 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.uniformPrior`, `Jumufraktiv.powerLawMeasure`, `Jumufraktiv.densityMeasure`

Proof uses: `Jumufraktiv.caputoDeriv_uniformPrior`, `Jumufraktiv.upperGamma_one`

### `Jumufraktiv.Example.uniform_series`
<!-- Jumufraktiv.Example.uniform_series | 4167419599 | 1047211061578603232 -->

The series for the uniform prior between 0 and 2 at the order 0 and $t = 1$ has the sum
$M(1) = (e^2 - 1) / 2$.

```lean
Jumufraktiv.Example.uniform_series :
  HasSum (fun k => (2 : ℝ) ^ k / (↑k.factorial * (↑k + (1 : ℝ)))) ((Real.exp (2 : ℝ) - (1 : ℝ)) / (2 : ℝ))
```

Proof uses: `Jumufraktiv.hasSum_caputoDeriv_uniformPrior`, `Jumufraktiv.priorMgf_uniformPrior`

### `Jumufraktiv.Example.brokenPowerLaw_second_moment`
<!-- Jumufraktiv.Example.brokenPowerLaw_second_moment | 15191084961039336005 | 13681978284985002027 -->

The broken power-law prior with slopes 1 and 3, minimum 1 and break 2 has the second moment 7.
The order 2 lies between the slopes. A Pareto prior with the first slope has an infinite second
moment.

```lean
Jumufraktiv.Example.brokenPowerLaw_second_moment :
  Jumufraktiv.caputoDeriv (2 : ℝ)
      (Jumufraktiv.priorMgf (Jumufraktiv.brokenPowerLawPrior (1 : ℝ) (3 : ℝ) (1 : ℝ) (2 : ℝ))) (0 : ℝ) =
    (7 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

Proof uses: `Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero`

### `Jumufraktiv.Example.brokenPowerLaw_mean`
<!-- Jumufraktiv.Example.brokenPowerLaw_mean | 1605591422704722534 | 146324781817085945 -->

The mean of the same prior, at the order equal to the first slope, is $\log 2 + 3/2$.

```lean
Jumufraktiv.Example.brokenPowerLaw_mean :
  Jumufraktiv.caputoDeriv (1 : ℝ)
      (Jumufraktiv.priorMgf (Jumufraktiv.brokenPowerLawPrior (1 : ℝ) (3 : ℝ) (1 : ℝ) (2 : ℝ))) (0 : ℝ) =
    Real.log (2 : ℝ) + (3 / 2 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

Proof uses: `Jumufraktiv.caputoDeriv_brokenPowerLawPrior_zero_slope`

### `Jumufraktiv.Example.brokenPowerLaw_order_two`
<!-- Jumufraktiv.Example.brokenPowerLaw_order_two | 14721125436001050916 | 4128469577902218559 -->

The broken power-law prior with both slopes 1, minimum 1 and break 2 has the second derivative
$M''(-1) = e^{-1}$. It is the Pareto prior with shape 1 and minimum 1.

```lean
Jumufraktiv.Example.brokenPowerLaw_order_two :
  Jumufraktiv.caputoDeriv (2 : ℝ)
      (Jumufraktiv.priorMgf (Jumufraktiv.brokenPowerLawPrior (1 : ℝ) (1 : ℝ) (1 : ℝ) (2 : ℝ))) (-1 : ℝ) =
    Real.exp (-1 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.brokenPowerLawPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.brokenPowerLawPDF`

Proof uses: `Jumufraktiv.caputoDeriv_brokenPowerLawPrior`, `Jumufraktiv.upperGamma_one`

### `Jumufraktiv.Example.gig_mgf`
<!-- Jumufraktiv.Example.gig_mgf | 4174761217080613673 | 4779894402070821607 -->

The generalized inverse Gaussian prior with $p = 1/2$, $\chi = 1$ and $\psi = 4$ has
$M(3/2) = 2e$. Its moment-generating function is finite for $t < 2$.

```lean
Jumufraktiv.Example.gig_mgf :
  Jumufraktiv.priorMgf (Jumufraktiv.gigPrior (1 / 2 : ℝ) (1 : ℝ) (4 : ℝ)) (3 / 2 : ℝ) = (2 : ℝ) * Real.exp (1 : ℝ)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.gigPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`

Proof uses: `Jumufraktiv.besselK_one_half`, `Jumufraktiv.caputoDeriv_gigPrior`

### `Jumufraktiv.Example.gig_posterior`
<!-- Jumufraktiv.Example.gig_posterior | 13441105675112115942 | 2704978995352076426 -->

The posterior of the same prior under the likelihood $\theta e^{-\theta}$ has the parameters
$p = 3/2$, $\chi = 1$ and $\psi = 6$.

```lean
Jumufraktiv.Example.gig_posterior :
  Jumufraktiv.posterior (Jumufraktiv.gigPrior (1 / 2 : ℝ) (1 : ℝ) (4 : ℝ))
      (Jumufraktiv.kernel (1 : ℝ) (1 : ℝ) (1 : ℝ)) =
    Jumufraktiv.gigPrior (3 / 2 : ℝ) (1 : ℝ) (6 : ℝ)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.gigPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.gigPDF`, `Jumufraktiv.besselK`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.posterior_gigPrior`

### `Jumufraktiv.Example.inverseGaussian_edge`
<!-- Jumufraktiv.Example.inverseGaussian_edge | 5914511970766131942 | 8293793224429732167 -->

The moment-generating function of the inverse Gaussian prior with mean 1 and shape 2 has the
value $e^2$ at its last point $t = 1$.

```lean
Jumufraktiv.Example.inverseGaussian_edge :
  Jumufraktiv.priorMgf (Jumufraktiv.inverseGaussianPrior (1 : ℝ) (2 : ℝ)) (1 : ℝ) = Real.exp (2 : ℝ)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.inverseGaussianPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`

Proof uses: `Jumufraktiv.priorMgf_inverseGaussianPrior`

### `Jumufraktiv.Example.inverseGaussian_order_one`
<!-- Jumufraktiv.Example.inverseGaussian_order_one | 10745607368125048837 | 14258364658689699449 -->

The inverse Gaussian prior with mean 1 and shape 2 has $M(3/4) = e$ and $M'(3/4) = 2e$.

```lean
Jumufraktiv.Example.inverseGaussian_order_one :
  Jumufraktiv.priorMgf (Jumufraktiv.inverseGaussianPrior (1 : ℝ) (2 : ℝ)) (3 / 4 : ℝ) = Real.exp (1 : ℝ) ∧
    Jumufraktiv.caputoDeriv (1 : ℝ) (Jumufraktiv.priorMgf (Jumufraktiv.inverseGaussianPrior (1 : ℝ) (2 : ℝ)))
        (3 / 4 : ℝ) =
      (2 : ℝ) * Real.exp (1 : ℝ)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.inverseGaussianPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.inverseGaussianPDF`, `Jumufraktiv.caputoDeriv`

Proof uses: `Jumufraktiv.besselK_pos`, `Jumufraktiv.caputoDeriv_inverseGaussianPrior`, `Jumufraktiv.priorMgf_inverseGaussianPrior`

### `Jumufraktiv.Example.gammaMixture_order_one`
<!-- Jumufraktiv.Example.gammaMixture_order_one | 15187250076524700633 | 5722572552302382101 -->

The equal mixture of the gamma distributions with shapes 1 and 2 and rates 1 and 2 has
$M'(-1) = 59/216$.

```lean
Jumufraktiv.Example.gammaMixture_order_one :
  Jumufraktiv.caputoDeriv (1 : ℝ)
      (Jumufraktiv.priorMgf
        (Jumufraktiv.mixture Finset.univ (fun x => (1 / 2 : NNReal)) fun k =>
          ProbabilityTheory.gammaMeasure (![(1 : ℝ), (2 : ℝ)] k) (![(1 : ℝ), (2 : ℝ)] k)))
      (-1 : ℝ) =
    (59 / 216 : ℝ)
```

Rests on: `Jumufraktiv.caputoDeriv`, `Jumufraktiv.priorMgf`, `Jumufraktiv.mixture`

Proof uses: `Jumufraktiv.caputoDeriv_gammaMixture`

### `Jumufraktiv.Example.gammaMixture_posterior`
<!-- Jumufraktiv.Example.gammaMixture_posterior | 18216688337658611612 | 7773957993554298046 -->

The posterior of the same mixture under the likelihood $\theta e^{-\theta}$ is the mixture of
the gamma distributions with shapes 2 and 3 and rates 2 and 3, with the weights $27/59$ and
$32/59$.

```lean
Jumufraktiv.Example.gammaMixture_posterior :
  Jumufraktiv.posterior
      (Jumufraktiv.mixture Finset.univ (fun x => (1 / 2 : NNReal)) fun k =>
        ProbabilityTheory.gammaMeasure (![(1 : ℝ), (2 : ℝ)] k) (![(1 : ℝ), (2 : ℝ)] k))
      (Jumufraktiv.kernel (1 : ℝ) (1 : ℝ) (1 : ℝ)) =
    Jumufraktiv.mixture Finset.univ ![(27 / 59 : NNReal), (32 / 59 : NNReal)] fun k =>
      ProbabilityTheory.gammaMeasure (![(2 : ℝ), (3 : ℝ)] k) (![(2 : ℝ), (3 : ℝ)] k)
```

Rests on: `Jumufraktiv.posterior`, `Jumufraktiv.mixture`, `Jumufraktiv.kernel`

Proof uses: `Jumufraktiv.posterior_gammaMixture`

### `Jumufraktiv.Example.halfNormal_mgf`
<!-- Jumufraktiv.Example.halfNormal_mgf | 7216811556878921462 | 15506419918043197461 -->

The truncated normal prior with $\mu = 0$, $\sigma = 1$ and $\ell = 0$, which is the half-normal
distribution, has $M(1) = 2 \sqrt{e}\, S(-1)$.

```lean
Jumufraktiv.Example.halfNormal_mgf :
  Jumufraktiv.priorMgf (Jumufraktiv.truncatedNormalPrior (0 : ℝ) (1 : ℝ) (0 : ℝ)) (1 : ℝ) =
    (2 : ℝ) * Real.exp (1 / 2 : ℝ) * Jumufraktiv.normalTail (-1 : ℝ)
```

Rests on: `Jumufraktiv.priorMgf`, `Jumufraktiv.truncatedNormalPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

Proof uses: `Jumufraktiv.normalTail_eq_integral`, `Jumufraktiv.priorMgf_truncatedNormalPrior`

### `Jumufraktiv.Example.halfNormal_mean`
<!-- Jumufraktiv.Example.halfNormal_mean | 11939953251514759512 | 14003080549075312253 -->

The mean of the same prior is $\sqrt{2/\pi}$.

```lean
Jumufraktiv.Example.halfNormal_mean :
  ∫ (θ : ℝ), θ ∂Jumufraktiv.truncatedNormalPrior (0 : ℝ) (1 : ℝ) (0 : ℝ) = √((2 : ℝ) / Real.pi)
```

Rests on: `Jumufraktiv.truncatedNormalPrior`, `Jumufraktiv.densityMeasure`, `Jumufraktiv.truncatedNormalPDF`, `Jumufraktiv.normalTail`

Proof uses: `Jumufraktiv.integral_id_truncatedNormalPrior`, `Jumufraktiv.normalTail_eq_integral`
