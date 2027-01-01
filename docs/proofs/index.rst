What is proved
==============

jumufraktiv computes the evidence and the posterior from derivatives of the moment-generating function (MGF)
of the prior. The main formulas behind it are proved in `Lean <https://lean-lang.org>`__, a language in which a
computer checks each step of a proof.

Each result states its conditions. If your prior, your likelihood and your data meet them, the formula is
exact. The package evaluates the formula numerically in Python. No proof covers this code. The tests named
with :doc:`each result <results>` compare its output with known values.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: All results
      :link: results
      :link-type: doc

      Search every result by topic, by function or by test, with its conditions and its Lean statement.

   .. grid-item-card:: Which result uses which
      :link: map
      :link-type: doc

      Select a result and see which other results its proof uses, and which ones need it.

From the prior to the posterior
-------------------------------

The likelihood is the probability or the density of the data for a given parameter :math:`\theta`. In the
package it has the form :math:`c\, \theta^a e^{-b\theta}`. The data enter through the order :math:`a`, the rate
:math:`b` and the constant :math:`c`. For Poisson counts, :math:`a` is the total count and :math:`b` is the total
exposure.

The main quantity in the formulas is :math:`D^a M(-b)`. It is the derivative of order :math:`a` of the MGF
:math:`M` of the prior, at the point :math:`-b`. The arrows give the order of the calculation. Each box is a
link to its results.

.. grid:: 1 1 2 2
   :gutter: 3
   :margin: 0

   .. grid-item-card:: Prior
      :link: proof-priors
      :link-type: ref
      :text-align: center

      .. math:: M(t) = \int e^{t\theta}\, \mu(d\theta)

      A distribution :math:`\mu` of a positive parameter :math:`\theta`, through its MGF.

   .. grid-item-card:: Likelihood
      :link: proof-likelihoods
      :link-type: ref
      :text-align: center

      .. math:: L(\theta) = c\, \theta^a e^{-b\theta}

      The likelihood of all observations together has this form.

.. rst-class:: proof-arrow

↓

.. grid:: 1
   :margin: 0

   .. grid-item-card:: Derivative of the MGF
      :link: proof-derivatives-of-the-moment-generating-function-are-integrals
      :link-type: ref
      :text-align: center

      .. math:: D^a M(t) = \int \theta^a e^{t\theta}\, \mu(d\theta)

      The derivative of any real order :math:`a \ge 0` is an integral over the prior.

.. rst-class:: proof-arrow

↓

.. grid:: 1
   :margin: 0

   .. grid-item-card:: Evidence
      :link: proof-the-evidence-is-a-derivative
      :link-type: ref
      :text-align: center

      .. math:: p(y) = c\; D^a M(-b)

      The derivative at :math:`t = -b` integrates the likelihood over the prior.

.. rst-class:: proof-arrow

↓

.. grid:: 1 1 2 2
   :gutter: 3
   :margin: 0

   .. grid-item-card:: Posterior
      :link: proof-the-posterior
      :link-type: ref
      :text-align: center

      .. math:: \mathbb{E}[\theta^q \mid y] = \frac{D^{a+q} M(-b)}{D^a M(-b)}

      Moments and predictions are ratios of two derivatives.

   .. grid-item-card:: Several parameters
      :link: proof-several-latent-parameters
      :link-type: ref
      :text-align: center

      .. math:: p(y) = C \sum_k w_k \prod_j D^{A_j + k_j} M_j(-B_j)

      An observation can depend on several parameters, each with its own prior. If its order is a whole
      number, its likelihood multiplies out to a finite sum over :math:`k`. Independent groups have one
      term.

How to read a result
--------------------

The evidence is the integral of the likelihood over the prior. Its theorem is the example here.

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
   probability distribution on positive values meets this condition when $b \ge 0$.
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

The proofs do not cover the Python code, its numerical integration, its tolerances or its rounding. The
following parts have no proof either:

.. proof-limits::

The page :doc:`/approximate_clusters` gives the measured errors of the corrected Laplace approximation.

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
