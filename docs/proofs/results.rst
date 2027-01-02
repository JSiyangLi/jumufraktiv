:tocdepth: 2

All results
===========

Each card states a result in words and as a formula, with its conditions, the code that uses it and the
tests that check the code. Open the last line of a card to read the result in Lean. The page :doc:`index`
explains one of these statements part by part.

.. dropdown:: Symbols and terms

   These symbols and terms have the same meaning on every card, unless the card says otherwise:

   **Prior** :math:`\mu`
      The distribution of the unknown parameter :math:`\theta > 0` before the data. A proper prior has the total
      mass 1. An improper prior has an infinite total mass.

   **Moment-generating function (MGF)**
      :math:`M(t) = \int e^{t\theta}\, \mu(d\theta)`. If :math:`M` is finite at :math:`t`, it is finite at every
      smaller point. The last point where :math:`M` is finite is the largest such :math:`t`, if there is one.

   **Heavy-tailed prior**
      A proper prior whose MGF is infinite at every :math:`t > 0`.

   **Derivative** :math:`D^a M`
      The derivative of the order :math:`a`. A whole order is 0, 1, 2 and so on, and :math:`M^{(n)}` is the
      ordinary derivative of the whole order :math:`n`. At other orders it is the
      :ref:`Liouville-Caputo derivative <proof-the-derivative-of-real-order>`.

   **Moment of order** :math:`q`
      The integral of :math:`\theta^q` over a distribution.

   **Likelihood**
      The probability or the density of the data for a given :math:`\theta`. In the package it has the form
      :math:`c\,\theta^a e^{-b\theta}` with a constant :math:`c`, an order :math:`a` and a rate :math:`b`.

   **Evidence**
      The integral of the likelihood over the prior.

   **Posterior**
      The distribution of :math:`\theta` given the data :math:`y`. It is the prior times the likelihood, divided by
      the evidence.

   :math:`\sigma`\ **-finite prior**
      A prior whose range can be divided into a sequence of sets with finite mass. Every prior with a density is
      :math:`\sigma`-finite.

.. proof-explorer::
