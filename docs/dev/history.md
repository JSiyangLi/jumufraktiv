# Design history and measurements

The reasons behind the present design, and the measurements that decided it. `CLAUDE.md`
states the rules that hold now. Nothing here has to be read before using or changing the
package, and nothing here is updated when the code changes.

The numbers were recorded in July and August 2026, when each change was made, on the code of
that time. They have not been run again. The last section is from December 2026.
`git show 603f084:CLAUDE.md` has the longer text that this page condenses, and
`CHANGELOG.md` lists the changes.

## Why the default integrates the density

There are two ways to compute `Dᵃ M(t)`: differentiate the MGF, or integrate
`θᵃ e^{tθ} p(θ)`. The two were compared on 240 cases (four priors, ten orders from 0.5 to
30, six evaluation points from −0.5 to −50) against mpmath at 60 digits, with each density
written out independently.

| | differentiating | integrating the density |
|---|---|---|
| relative error above 1e-8 | 5 of 240 | 0 of 240 |
| wrong sign | 2 | 0 |
| worst relative error | 2.46 | 1.17e-11 |
| median relative error | 6.3e-17 | 1.0e-16 |

All five failures were the uniform prior at orders 12 to 30 with `t` near zero, where the
derivative cancels through 25 to 26 digits. The integrand of the second route is positive,
so it cannot cancel. That property decided the default. The route also needs no MGF, which
is what allows a numeric posterior to be updated.

At that time the route was 3.5 to 24 times slower than `method="scipy"`. That is no longer
so: see "The quadrature in log(theta)".

`MGFDerivative(method="auto")` first held the symbolic derivative and substituted into it,
although `mgfDerivative(method="auto")` integrated the density. With Uniform(0.5, 2) and
counts summing to 27 the two differed by 5.4e-07, and at a sum of 60 the class could not be
built, because the substituted value was negative. Every test of the class used a Gamma
prior, which cannot cancel. A numeric evaluation point now always goes through the
dispatcher.

## When a differentiated MGF cannot be trusted

For Uniform(0.5, 2) at `t = −1`, the ratio `Σ|term| / |Σ term|` predicts how many digits
survive, to about half a digit:

| order | ratio | digits predicted to survive | error of `symbolic` |
|---|---|---|---|
| 6 | 4.4e+02 | 13.4 | 3.9e-14 |
| 12 | 9.6e+06 | 9.0 | 2.2e-10 |
| 16 | 3.6e+10 | 5.4 | 2.0e-06 |
| 20 | 3.3e+14 | 1.5 | 1.8e-02 |
| 30 | 2.6e+16 | −0.4 | 3.60e+16 returned for 6.67e+06 |

Gamma's ratio is exactly 1 at every order. The limit of 8 digits falls between orders whose
errors differ by several powers of ten. A sum that cancels to exactly zero counts as the
worst case, because the true value is positive.

Refusing was chosen over warning, because a warning is easily filtered while the number goes
on into a posterior. Silently switching to another method was rejected, because a caller who
names a method expects that method.

## The fractional kernel at the origin

`scipy` and `mpmath` integrate `M^{(n+1)}`, so at `t = 0` they need `E[Θ^{n+1}]`. Two
failures are possible.

- The moment is infinite for a heavy-tailed prior once `⌊a⌋+1` reaches its bound. Against
  Pareto(α = 3) the grid was right to 1.6e-14 at order 1.95 and wrong by 1.8e-06 at order
  2.011. The change is a step, so the condition in the code is exact and has no tolerance.
- The expression reads 0/0 for a uniform prior. At order 1.5 both routes returned numbers
  wrong by factors of 6e+05 and 5e+149, without an error.

## The fixed grid

The fractional integral was first computed with adaptive quadrature over a range that was
doubled until two results agreed. The rule failed near an integer order. From
below, the left tail decays like `e^{γu}`, so the range needed grows like `1/γ`: about 55 at
order 1.5 and 2763 at order 1.99, while `math.exp` overflows above 709. It also stopped too early: comparing two
successive results underestimates the remaining tail when convergence is slow, so tightening
`tol` helped at order 4.5, `t = −14` (2.9e-06 to 1.0e-15) and stopped at 2.1e-10 at
`t = −30`.

The grid that replaced it computes its left end from the decay rate and subtracts the
singularity exactly. At order 1.999 the relative error went from 0.96 to 2e-16. A trapezoid
rule reached 2e-15 in 321 evaluations where the adaptive scheme needed 1092. Interpolation
in the order, which had been the remedy for near-integer orders, cost four times the work,
had no error control and took its sign from an end point. It was deleted.

## Evaluating many points at once

Array arguments returned arrays of the right shape while a Python loop ran one quadrature
per point, so the default route cost 255 ms per point for one point and for twenty. Every
test checked values, so none failed. That is why the suite now counts calls to the
prior's density.

The causes were, by size: three priors built a frozen SciPy distribution on every call (79% of
the time), the `scipy` route substituted into a SymPy expression node by node (97.6% of its
time), and the quadrature ran point by point. At a batch of eight:

| route | before, per point | after, per point |
|---|---|---|
| `scipy` | 2054.5 ms | 2.0 ms |
| `symbolic` | 1.1 ms | 0.02 ms |
| `jax` | 657.7 ms | 66.6 ms |
| `bell` | 8.5 ms | 1.7 ms |

A mask that excluded converged points had made the batch path of the old kernel wrong, and
had prevented convergence. Removing it made the batch tests faster, 475 s to 178 s.

## The derivative cache

One quick pass of the suite made 97,308 calls to `sp.diff` for 40 distinct derivatives. A
memo reduced the pass from 310 s to 162 s. The key is the expression object, 0.36 µs per
lookup against 68.1 µs for its `srepr`.

## Where the posterior MGF exists

The MGF of a Gamma(8, 6) posterior is `(6/(6−r))⁸`, finite for `r < 6`. The even power keeps
the formula positive beyond that, so `post_mgf` returned 25.63 at `r = 10` where the answer
is infinite. Where an MGF converges is a property of the prior, so priors declare
`mgf_finite_below`.

## Interface decisions

- **A pair from one method only.** Methods first returned `(log_abs, sign)` throughout. Only
  a central moment of odd order can be negative, so the others return the log and raise on a
  negative value. `numpy.linalg.slogdet` and `scipy.special.logsumexp(return_sign=True)` set
  the precedent for the pair.
- **No symbolic observation.** `post_predictive` with a symbol as the new observation would
  need a derivative of symbolic order.
- **English identifiers.** The prior container and the per-observation statistics had German
  names. They were renamed without aliases, because nothing had been released. The package
  kept its name, since a distribution name is expensive to change.
- **No `mgf2post` alias.** The package once registered itself in `sys.modules` under that
  name, which would have hidden any other distribution called `mgf2post` in the same
  process.
- **`jax` and `pandas` are required.** `jaxlib` is 349 MB and `jax` 31 MB, and importing
  `jax` took 470 ms of the 2035 ms import. The authors judged the functions worth it.

## Defects that the tests did not see

These cases are the origin of the testing rules in `CLAUDE.md` and `CONTRIBUTING.md`.

- `post_predictive` ignored the known parameters given at construction. Thirteen likelihoods
  raised. Poisson has a default `scale` of 1.0, and every predictive test used Poisson with
  `scale=1.0`, where the wrong and the right answer coincide. At `scale=5.0` the error was
  1.3 nats.
- NumPy's overflow warning is an error under pytest. One path aborted there and fell back to
  a correct route, so the suite passed while users got a wrong number.
- A record of a known defect stayed in a list for three changes after its repair, because
  the list was not executable. Strict `xfail` tests replaced it.
- Two `xfail` tests failed on a `NameError` from a missing import and not on the defect they
  described.
- Two of the package's own routes agreed with each other and were both wrong.
- `RUF001` to `RUF003` were switched off as cosmetic. Of 520 flagged characters, 336 were
  non-breaking hyphens in place of `-`, 41 of them inside error messages, where a text
  search cannot find them.
- The README's quick start raised `TypeError` for a while, because nothing ran it. Ten of
  twelve worked examples in the docstrings printed values that the code did not return.

## The quadrature in log(theta)

The default route bracketed the integrand on a fixed scan of `θ`, shared one error norm
among all points of a batch, and took the tail of a heavy-tailed prior from
`max_finite_moment`. It now integrates in `log θ` on the prior's declared support, with a
convergence test for each point. Measured on one machine, CPU time, before (603f084) and
after. The 34 s is one run, the others are medians:

| Request | before | after |
|---|---|---|
| order 1.5 at one point, gamma | 41 ms | 1.7 ms |
| order 1.5 at one point, uniform | 10 ms | 0.6 ms |
| order 1.5 at one point, Pareto | 22 ms | 0.7 ms |
| order 1.5 at 1000 points, gamma | 4.5 s | 0.05 s |
| `evidence()` with a Gamma prior, constructor included | 18 ms | 1.6 ms |
| one quantile, constructor included | 0.96 s | 7 ms |
| 100 posterior draws, constructor included | 34 s | 0.01 s |

`scipy` is now quicker than the default by about a third for a gamma prior at one point, and
slower for the uniform and Pareto priors.

One item long recorded as an open question, that the evidence under a Pareto prior did not
factorise on the default route, was not a matter of quadrature tolerance. The symbolic
density had no support condition, so mass below the minimum was counted after an update.
