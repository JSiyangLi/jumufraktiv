Installation
============

``jumufraktiv`` requires Python 3.10 or newer.

From GitHub
-----------

.. code-block:: bash

   pip install git+https://github.com/JSiyangLi/jumufraktiv.git

The package is not on PyPI yet.

From a checkout
---------------

.. code-block:: bash

   git clone https://github.com/JSiyangLi/jumufraktiv.git
   cd jumufraktiv
   pip install -e .

Optional extras
---------------

Three extras are declared. The package imports and computes without any of them.

``examples``
   ``matplotlib``, ``jupyter`` and ``dynesty``, for the :doc:`tutorials <examples>`, the
   two notebooks under ``notebooks/`` and the script under ``examples/``.

``docs``
   ``sphinx``, ``furo``, ``sphinx-design``, ``sphinx-copybutton``, ``myst-nb`` and
   ``jupytext``, for building this documentation, and ``matplotlib`` and ``dynesty``,
   which the tutorials need.

``dev``
   ``pytest``, ``pytest-cov``, ``hypothesis``, ``ruff``, ``docutils``, ``build``,
   ``cffconvert`` and ``matplotlib``, for the test suite and the linter.

.. code-block:: bash

   pip install -e ".[dev]"

Verifying the install
---------------------

.. code-block:: bash

   python -c "import jumufraktiv; print(jumufraktiv.__version__)"

Then run the quick start in the
`README <https://github.com/JSiyangLi/jumufraktiv#quick-start>`__. CI runs it on
every pull request.

Next steps
----------

:doc:`tutorial` explains the calculation and the main methods. The
:doc:`pump failure example <tutorials/pump_failure>` is the first complete analysis.
:doc:`tutorials/choosing_prior` describes the built-in priors by group.
