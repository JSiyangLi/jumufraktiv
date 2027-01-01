===========
jumufraktiv
===========

.. rst-class:: hero-tagline

**jumufraktiv** is a Python package for Bayesian inference using MGF marginalisation.
It provides :class:`~jumufraktiv.MGFDerivative` for single-parameter posteriors
(evidence, density, CDF, quantiles, moments, MGF, predictive, and sequential updating)
and :class:`~jumufraktiv.MGFLinearModel` for linear combinations of independent
positive latent parameters.

.. container:: hero-buttons

   .. button-ref:: installation
      :ref-type: doc
      :color: primary

      Install

   .. button-ref:: tutorial
      :ref-type: doc
      :color: primary
      :outline:

      Core concepts

   .. button-ref:: examples
      :ref-type: doc
      :color: primary
      :outline:

      Examples

   .. button-ref:: api
      :ref-type: doc
      :color: primary
      :outline:

      API reference

.. include:: ../README.rst
   :start-after: .. readme-body-start
   :end-before: .. readme-body-end

.. toctree::
   :hidden:
   :caption: Getting started

   installation
   tutorial
   tutorials/choosing_prior
   tutorials/derivative_routes
   approximate_clusters

.. toctree::
   :hidden:
   :caption: Tutorials and examples

   examples

.. toctree::
   :hidden:
   :caption: Reference

   api
   proofs/index
   citing
   Contributing <https://github.com/JSiyangLi/jumufraktiv/blob/main/CONTRIBUTING.md>
   Changelog <https://github.com/JSiyangLi/jumufraktiv/blob/main/CHANGELOG.md>

Where to go next
================

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Installation
      :link: installation
      :link-type: doc

      Install the package and optional extras (``examples``, ``docs``, ``dev``).

   .. grid-item-card:: Core concepts
      :link: tutorial
      :link-type: doc

      Understand MGF marginalisation, custom priors, ``parameter_scale``, and backends.

   .. grid-item-card:: Choosing a prior
      :link: tutorials/choosing_prior
      :link-type: doc

      Find a built-in prior by its tail, its limits and its moments.

   .. grid-item-card:: Derivatives by formula and by integral
      :link: tutorials/derivative_routes
      :link-type: doc

      See how a derivative was computed, and compare the two ways.

   .. grid-item-card:: Examples
      :link: examples
      :link-type: doc

      Work through five end-to-end tutorials, two notebooks, and an astronomy script.

   .. grid-item-card:: API reference
      :link: api
      :link-type: doc

      Browse classes, likelihoods, built-in priors, and differentiation backends.

   .. grid-item-card:: What is proved
      :link: proofs/index
      :link-type: doc

      Read which formulas have a proof, under which conditions, and what is not proved.

   .. grid-item-card:: Citing
      :link: citing
      :link-type: doc

      Get BibTeX entries for the papers and software citation metadata.
