API Reference
=============

This section contains the complete API documentation for ``jumufraktiv``, grouped
into four pages.

.. currentmodule:: jumufraktiv

The main classes, with a tutorial that uses each:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Task
     - Class
     - Example
   * - choose a prior by name, or supply one
     - :class:`MGFPrior`
     - :doc:`tutorials/pump_failure`
   * - evidence and posterior of one positive parameter
     - :class:`MGFDerivative`
     - :doc:`tutorials/pump_failure`
   * - several parameters, as in group effects, regressions and backgrounds
     - :class:`MGFLinearModel`
     - :doc:`tutorials/cake_baking`

:doc:`tutorial` explains the calculation behind them.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Core API
      :link: api/core
      :link-type: doc

      :class:`MGFDerivative`, :class:`MGFLinearModel`, :class:`MGFPrior`,
      derivative dispatch, registry, and canonical SymPy symbols.

   .. grid-item-card:: Likelihoods
      :link: api/likelihoods
      :link-type: doc

      Sufficient statistics (``ready*``, ``each*``, ``c*``) for all fourteen
      built-in likelihoods.

   .. grid-item-card:: Built-in priors
      :link: api/priors
      :link-type: doc

      The six registered prior modules in ``jumufraktiv.MGFdictionary`` and
      links for custom priors.

   .. grid-item-card:: Backends and utilities
      :link: api/backends
      :link-type: doc

      Symbolic and numeric differentiation backends, posterior tabulation, root
      finding, special functions, log-space arithmetic, and caching.

.. toctree::
   :hidden:

   api/core
   api/likelihoods
   api/priors
   api/backends
