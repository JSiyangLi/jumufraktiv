What is proved
==============

The main formulas of jumufraktiv are proved in `Lean <https://lean-lang.org>`__, a language in which a
computer checks each step of a proof. A proof covers every prior and every data set that meets its
conditions. It is about the formula in exact real numbers. The Python code computes with rounded numbers,
and the :ref:`tests named with each result <proof-results>` compare its output with known values.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: All results
      :link: results
      :link-type: doc

      Search every result by topic, by function or by test, with its conditions and its Lean statement.

   .. grid-item-card:: What rests on what
      :link: map
      :link-type: doc

      Select a result and see which other results its proof uses, and which ones need it.

From the prior to the posterior
-------------------------------

The package computes one quantity, the derivative :math:`D^a M(-b)` of the moment-generating function
(MGF) of the prior. The other formulas follow from it. An arrow means that the lower box uses the upper
one, and each title leads to its results.

.. proof-chain::

   1 | Prior | Priors
   $$ M(t) = \int e^{t\theta}\, \mu(d\theta) $$
   A distribution $\mu$ of a positive parameter $\theta$, through its MGF.

   1 | Likelihood | Observations multiply to one likelihood
   $$ L(\theta) = c\, \theta^a e^{-b\theta} $$
   The data enter through $a$, $b$ and $c$.

   2 | Derivative of the MGF | Derivatives of the moment-generating function are integrals
   $$ D^a M(t) = \int \theta^a e^{t\theta}\, \mu(d\theta) $$
   The derivative of any real order $a \ge 0$ is an integral over the prior.

   3 | Evidence | The evidence is a derivative
   $$ p(y) = c\; D^a M(-b) $$
   The derivative at $t = -b$ integrates the likelihood over the prior.

   4 | Posterior | The posterior
   $$ \mathbb{E}[\theta^q \mid y] = \frac{D^{a+q} M(-b)}{D^a M(-b)} $$
   Moments and predictions are ratios of two derivatives.

   4 | Several parameters | The evidence of independent groups
   $$ p(y) = \prod_j c_j\; D^{A_j} M_j(-B_j) $$
   Groups with independent priors have one factor each.

How to read a result
--------------------

This section reads one theorem. It is about the evidence, which is the probability of the data averaged
over the prior.

**In words.** Suppose that the likelihood has the form :math:`c\,\theta^a e^{-b\theta}`. Then its integral
over the prior is :math:`c` times the derivative of order :math:`a` of the MGF, taken at :math:`-b`.

.. math::

   \int c\,\theta^a e^{-b\theta}\, \mu(d\theta) = c\; D^a M(-b)

**In Lean.** The statement starts with its name. The brackets hold the variables and the conditions, and
the equation follows them.

.. proof-statement:: integral_kernel

   `(hpos : ∀ᵐ (θ : ℝ) ∂μ, (0 : ℝ) < θ)`: The prior $\mu$ has only positive values. The sign ∀ᵐ
   allows exceptions in a set to which the prior gives no mass. No condition says that the mass of the
   prior is 1 or finite, so the prior may be improper.
   `(c a : ℝ)`: The constant $c$ and the order $a$ are real numbers. The order need not be whole.
   `(hint : MeasureTheory.Integrable (fun θ => Real.exp (-b * θ)) μ)`: The MGF is finite at $-b$. Every
   probability distribution meets this condition when $b \ge 0$.
   `∫ (θ : ℝ), Jumufraktiv.kernel c a b θ ∂μ`: The left side of the formula. `kernel` is the likelihood
   $c\,\theta^a e^{-b\theta}$.
   `c * Jumufraktiv.caputoDeriv a (Jumufraktiv.priorMgf μ) (-b)`: The right side. `caputoDeriv` is the
   derivative $D^a$, and `priorMgf μ` is $M$.

If the evidence is infinite, Lean gives both sides the value 0. The package raises an error in that case.

**In Python.** The counts 2 and 3 with exposures 1 and 2 have a Poisson likelihood with :math:`a = 5`,
:math:`b = 3` and :math:`c = 1^2 \cdot 2^3 / (2!\,3!) = 2/3`. Under a gamma prior with shape 2 and rate 3,
the package computes the right side, and a numerical integral over the prior gives the left side.

.. code-block:: python

   import math

   from scipy import integrate, stats

   from jumufraktiv import MGFDerivative, MGFPrior

   prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 3.0})
   post = MGFDerivative(prior, data=[2, 3], likelihood="poisson", scale=[1.0, 2.0])

   def likelihood_times_prior(theta):
       counts = stats.poisson.pmf([2, 3], [1 * theta, 2 * theta])
       return counts.prod() * stats.gamma.pdf(theta, 2, scale=1 / 3)

   math.exp(post.evidence())                            # right side: 0.0154321
   integrate.quad(likelihood_times_prior, 0, 40)[0]     # left side:  0.0154321

What is not proved
------------------

The proofs do not cover the Python code, its numerical integration, its tolerances and its rounding. The
approximation for large clusters has :doc:`measured errors </approximate_clusters>` and no proof. These
formulas have no proof yet:

.. proof-limits::

Check the proofs yourself
-------------------------

**Run Lean.** Install `elan <https://github.com/leanprover/elan>`__, which manages versions of
Lean, and run these commands in a clone of the repository. The first one downloads Lean's library of
mathematics, which takes several gigabytes.

.. code-block:: bash

   cd proofs
   lake exe cache get
   lake build
   lake lean Audit.lean

The last command fails if a proof has a gap or rests on an assumption beyond the three standard axioms of
Lean. The repository runs the same commands on each change to the proofs.

**Compare the words with the theorem.** Lean checks the proof of a theorem. Whether the theorem says the
same as the words is for a reader to judge. Every card on the :doc:`results page <results>` has both, and
`STATEMENTS.md <https://github.com/JSiyangLi/jumufraktiv/blob/main/proofs/STATEMENTS.md>`__ has all of them in
one file. Please `open an issue <https://github.com/JSiyangLi/jumufraktiv/issues>`__ where the two differ.

.. toctree::
   :hidden:

   results
   map
