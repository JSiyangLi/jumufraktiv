API Reference
=============

This section contains the complete API documentation for ``jumufraktiv``.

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

Main Classes
------------

.. autoclass:: MGFDerivative
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: MGFLinearModel
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: MGFPrior
   :members:
   :undoc-members:
   :show-inheritance:

Core Derivative Dispatch
------------------------

.. automodule:: jumufraktiv.derivativeDispatch
   :members:
   :undoc-members:

Root Finding
------------

.. automodule:: jumufraktiv.root_finding
   :members:
   :undoc-members:

Registry and Symbols
--------------------

.. automodule:: jumufraktiv.registry
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.symbols
   :members:
   :undoc-members:

Symbolic Backends
-----------------

.. automodule:: jumufraktiv.symbolic_integerDeriv
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.symbolic_fractionalDeriv
   :members:
   :undoc-members:

Numeric Backends
----------------

.. automodule:: jumufraktiv.numeric_integerDeriv_Bell
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.numeric_integerDeriv_JAX
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.numeric_fractionalDeriv_grid
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.numeric_fractionalDeriv_mpmath
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.numeric_expectation
   :members:
   :undoc-members:

Likelihood Statistics (``like_stats``)
--------------------------------------

Each distribution module provides:

- ``ready<Distribution>``: aggregated sufficient statistics.
- ``each<Distribution>``: per-element statistics for vectorised predictive evaluation.
- ``c<Distribution>``: symbolic normalising constant.

.. automodule:: jumufraktiv.like_stats.Poisson
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Gamma
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Laplace
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Normal
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Rayleigh
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.MaxwellBoltzmann
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.InverseGamma
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Levy
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Weibull
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.BurrXII
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Pareto
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Dagum
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.Gompertz
   :members:
   :undoc-members:

.. automodule:: jumufraktiv.like_stats.HalfNormal
   :members:
   :undoc-members:

Prior Dictionary (``MGFdictionary``)
------------------------------------

This subpackage imports all prior modules and registers them. To build one of these
priors, call :meth:`MGFPrior.from_registry`. The front page lists their names and
hyperparameters.

.. automodule:: jumufraktiv.MGFdictionary
   :members:

Special Functions
-----------------

.. automodule:: jumufraktiv.special
   :members:

.. automodule:: jumufraktiv.logsum
   :members:

.. automodule:: jumufraktiv.symbolic_cache
   :members:
