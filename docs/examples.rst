Examples
========

Tutorials
---------

Worked examples with their code, output and figures. Read them in order, because each one
uses what the earlier ones introduce.

.. toctree::
   :hidden:

   tutorials/pump_failure
   tutorials/cake_baking
   tutorials/ship_damage
   tutorials/xray_sources

.. list-table::
   :header-rows: 1
   :widths: 22 46 32

   * - Tutorial
     - What it teaches
     - Download
   * - :doc:`Pump failure <tutorials/pump_failure>`
     - one Poisson rate: evidence, posterior, changing the prior, predictive check
     - `notebook <tutorials/pump_failure.ipynb>`__
   * - :doc:`Cake baking <tutorials/cake_baking>`
     - a gamma likelihood with fractional derivatives, group effects, estimating the
       hyperparameters, improving a model after a check
     - `notebook <tutorials/cake_baking.ipynb>`__
   * - :doc:`Ship damage <tutorials/ship_damage>`
     - rate regression with exposures and covariates, uncertain parameters, comparing
       rates, predictive check
     - `notebook <tutorials/ship_damage.ipynb>`__
   * - :doc:`X-ray sources <tutorials/xray_sources>`
     - background, blended sources, a broken power-law population, nested sampling
     - `notebook <tutorials/xray_sources.ipynb>`__

The pages are generated from the Python scripts in
`docs/tutorials <https://github.com/JSiyangLi/jumufraktiv/tree/main/docs/tutorials>`_.
Each script runs on its own. With `Jupytext <https://jupytext.readthedocs.io>`_ installed
it also opens as a notebook in Jupyter.

Notebooks and scripts in the repository
---------------------------------------

The repository has two notebooks, under ``notebooks/``, and a script, under
``examples/``. Install what they need with:

.. code-block:: bash

   pip install -e ".[examples]"

The README's quick start is a shorter starting point.

``examples.ipynb``
~~~~~~~~~~~~~~~~~~

Compares backends against each other and against closed forms, for the
conjugate Gamma/Poisson problem and for a Gamma likelihood with an Exponential
prior. Read this one first. It runs in about a minute.

``ParetoPumpFailureExample.ipynb``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The pump-failure data of Gaver and O'Muircheartaigh (1987) with a diffuse
Pareto prior, following the paper. It covers the evidence against the paper's
analytic formula, the posterior density, CDF, credible intervals and sampling,
the posterior predictive, the posterior MGF and moments, and sequential
updating on a split of the data.

Two of its cells demonstrate a *refusal* on purpose, for a symbolic moment
order and for a negative moment order below the posterior's bound. They catch
and print it, so the notebook runs to the end. The two cells that differentiate
the MGF up to order 1100 take several minutes each, and the others take seconds.

.. code-block:: bash

   jupyter lab notebooks/

``ngc2516_xray_bpl.py``
~~~~~~~~~~~~~~~~~~~~~~~

Fits the population of X-ray source intensities in the open cluster NGC 2516 to
photon counts from the Chandra X-ray Observatory. The intensities have a broken
power-law prior, and each count is the sum of a source and a background Poisson
count. The likelihood of the four population parameters uses the derivatives of
the prior's MGF, and `dynesty <https://dynesty.readthedocs.io>`_ samples it. The
script then builds a broken power-law prior from the posterior medians of the four
parameters and applies it to the brightest isolated source, with all its counts
taken as source counts.

.. code-block:: bash

   python examples/ngc2516_xray_bpl.py --save-figures figures/

Without ``--save-figures`` the figures are shown on the screen. The data are in
``jumufraktiv/data/ngc2516``, with a README that describes each file and lists
what is still to be confirmed about them.
