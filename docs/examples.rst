Examples
========

Tutorials
---------

Worked examples with their code, output and figures. Read them in order, because each one
uses what the earlier ones introduce. The page :doc:`tutorial` explains the calculation
behind them.

.. toctree::
   :hidden:

   tutorials/pump_failure
   tutorials/cake_baking
   tutorials/ship_damage
   tutorials/coal_mining
   tutorials/xray_sources

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: 1. Pump failure
      :link: tutorials/pump_failure
      :link-type: doc

      How often does a pump fail, and do ten pumps share one rate?

      One Poisson rate: evidence, posterior, changing the prior, predictive check.

   .. grid-item-card:: 2. Cake baking
      :link: tutorials/cake_baking
      :link-type: doc

      Do the recipe and the oven temperature change how far a cake bends?

      A gamma likelihood with fractional derivatives, group effects, estimating the
      hyperparameters, improving a model after a check.

   .. grid-item-card:: 3. Ship damage
      :link: tutorials/ship_damage
      :link-type: doc

      Which types of cargo ship are damaged by waves more often?

      Rate regression with exposures and covariates, uncertain parameters, comparing
      rates, predictive check.

   .. grid-item-card:: 4. Coal-mining disasters
      :link: tutorials/coal_mining
      :link-type: doc

      When did disasters in coal mines become less frequent?

      Averaging over 111 models, the year of a change, Bayes factors, sensitivity to
      three priors.

   .. grid-item-card:: 5. X-ray sources
      :link: tutorials/xray_sources
      :link-type: doc

      How are the brightnesses of the stars in a cluster distributed?

      Background, blended sources, a broken power-law population, nested sampling.

Each page is the output of a Python script, which runs while this site is built. The
script and a notebook version need the ``examples`` extra, described under
:doc:`installation`.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Tutorial
     - Script
     - Notebook
   * - :doc:`Pump failure <tutorials/pump_failure>`
     - `pump_failure.py <https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/pump_failure.py>`__
     - `pump_failure.ipynb <tutorials/pump_failure.ipynb>`__
   * - :doc:`Cake baking <tutorials/cake_baking>`
     - `cake_baking.py <https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/cake_baking.py>`__
     - `cake_baking.ipynb <tutorials/cake_baking.ipynb>`__
   * - :doc:`Ship damage <tutorials/ship_damage>`
     - `ship_damage.py <https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/ship_damage.py>`__
     - `ship_damage.ipynb <tutorials/ship_damage.ipynb>`__
   * - :doc:`Coal-mining disasters <tutorials/coal_mining>`
     - `coal_mining.py <https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/coal_mining.py>`__
     - `coal_mining.ipynb <tutorials/coal_mining.ipynb>`__
   * - :doc:`X-ray sources <tutorials/xray_sources>`
     - `xray_sources.py <https://github.com/JSiyangLi/jumufraktiv/blob/main/docs/tutorials/xray_sources.py>`__
     - `xray_sources.ipynb <tutorials/xray_sources.ipynb>`__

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
prior. Read this one before the other notebook. It runs in about a minute.
`View on GitHub <https://github.com/JSiyangLi/jumufraktiv/blob/main/notebooks/examples.ipynb>`__

``ParetoPumpFailureExample.ipynb``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The pump-failure data of Gaver and O'Muircheartaigh (1987) with a diffuse
Pareto prior, following the paper. It covers the evidence against the paper's
analytic formula, the posterior density, CDF, credible intervals and sampling,
the posterior predictive, the posterior MGF and moments, and sequential
updating on a split of the data.
`View on GitHub <https://github.com/JSiyangLi/jumufraktiv/blob/main/notebooks/ParetoPumpFailureExample.ipynb>`__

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
the prior's MGF, and `dynesty <https://dynesty.readthedocs.io>`__ samples it. The
script then builds a broken power-law prior from the posterior medians of the four
parameters and applies it to the brightest isolated source, with all its counts
taken as source counts.
`View on GitHub <https://github.com/JSiyangLi/jumufraktiv/blob/main/examples/ngc2516_xray_bpl.py>`__

.. code-block:: bash

   python examples/ngc2516_xray_bpl.py --save-figures figures/

Without ``--save-figures`` the figures are shown on the screen. The data are in
``jumufraktiv/data/ngc2516``, with a
`README <https://github.com/JSiyangLi/jumufraktiv/blob/main/jumufraktiv/data/ngc2516/README.md>`__
that describes each file and lists what is still to be confirmed about them.
