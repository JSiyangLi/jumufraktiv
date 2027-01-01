Approximate clusters
====================

:class:`~jumufraktiv.MGFLinearModel` computes its evidence exactly, up to rounding and the
tolerance of a quadrature. For some models the exact calculation is too large, or none is
implemented. ``approximation="laplace"`` then gives an approximate evidence, by a corrected Laplace
approximation. This page derives it, states its error for several models, and lists the cases that
it refuses.

The option is unrelated to ``likelihood="laplace"``, which is the Laplace distribution for the data.

Why the exact calculation can be too large
------------------------------------------

Observation :math:`j` has the parameter :math:`\beta_j = d_j + \sum_i R_{ji} \Theta_i`. A *cluster*
is a group of latent parameters :math:`\Theta_i` that share observations. Each observation enters
through its order :math:`a_j`, its rate :math:`b_j` and a factor :math:`c_j`, and the contribution of
the cluster to the evidence is one integral over all its parameters:

.. math::

   Z = \int \prod_j c_j\, \beta_j^{a_j} e^{-b_j \beta_j} \prod_i p_i(\theta_i) \, d\theta .

For whole orders :math:`a_j` the product :math:`\prod_j \beta_j^{a_j}` is a polynomial in
:math:`\theta`. Each of its terms factors into one derivative of the MGF for each parameter, and the
exact method adds the terms. The array that holds the coefficients has

.. math::

   \prod_{i=1}^{k} (1 + Y_i)

entries, where :math:`Y_i` is the sum of the orders of the observations that involve parameter
:math:`i`. For two parameters with :math:`Y_i = 100` these are 10 201 entries. For twelve such
parameters there are about :math:`10^{24}`. A fractional order on a shared observation gives no
finite polynomial.

The package works with logarithms, so the coefficients do not overflow. Logarithms make the sum
*stable*, and it keeps the same number of terms. An approximation replaces the integral by a simpler
one. Its result has an error that does not go away with more digits.

The approximation
-----------------

The package computes a Laplace approximation with two corrections, and checks the result.

**The Laplace approximation.** Write the integrand in the coordinates :math:`z_i = \log \theta_i`,
which have no lower limit at 0, and call its logarithm :math:`\ell(z)`. It includes the prior and
the Jacobian :math:`\sum_i z_i`. With enough data :math:`e^{\ell}` is close to the shape of a
normal density around its maximum :math:`\hat z`. Let :math:`H` be the matrix of second derivatives
of :math:`-\ell` at :math:`\hat z`. Replacing :math:`\ell` by its second-order Taylor expansion
gives the integral of a normal density:

.. math::

   \log Z \approx \ell(\hat z) + \tfrac{k}{2} \log 2\pi - \tfrac12 \log |H| .

This formula holds at every real order :math:`a_j`, because :math:`\ell` contains
:math:`a_j \log \beta_j` and no polynomial. When there is much data on each parameter, the relative
error of :math:`Z` is inversely proportional to its amount [TK86]_. The error grows with the number
of parameters, and with few counts it is substantial. The tables below show both.

**One parameter at a time.** The first correction uses one-dimensional integrals, which are cheap.
Hold every parameter but one at its value in :math:`\hat z`, and integrate over the remaining one by
quadrature:

.. math::

   I_i = \int e^{\ell(\hat z_1, \ldots, z_i, \ldots, \hat z_k) - \ell(\hat z)} \, dz_i .

If the parameters were independent, :math:`\log Z = \ell(\hat z) + \sum_i \log I_i` would be exact.
This correction removes most of the error where each parameter has observations of its own. Where
many parameters share one observation and have few of their own, it can leave an error of several
units in :math:`\log Z`.

**The coupling.** The second correction combines the one-dimensional results. The off-diagonal
entries of :math:`H` measure how the parameters depend on each other. Let :math:`u = z - \hat z`. The
expansion contains the term :math:`-\sum_{i<j} H_{ij} u_i u_j`, which the one-dimensional integrals
leave out. The package takes the expectation of its exponential over independent normal :math:`u_i`
with means :math:`m_i` and variances :math:`v_i`:

.. math::

   \log Z \approx \ell(\hat z) + \sum_i \log I_i
       - \tfrac12 \log |C| - \tfrac12 \, m^\top B \, (1 + V B)^{-1} m ,
   \qquad C = 1 + V^{1/2} B V^{1/2} .

Here :math:`V` is the diagonal matrix of the :math:`v_i`, and :math:`B` is :math:`H` without its
diagonal. If each :math:`I_i` had its normal value :math:`\sqrt{2\pi / H_{ii}}`, with
:math:`m_i = 0` and :math:`v_i = 1 / H_{ii}`, this would be the Laplace approximation again. The
package uses the mean and the variance of the density that :math:`I_i` integrates, as long as
:math:`v_i \le 1 / H_{ii}` and :math:`m_i^2 \le 1 / H_{ii} - v_i`, and the limits otherwise. Only
a skewed density exceeds them, and the second-order expansion does not describe how skewness and
coupling combine.

**Priors that stop or jump.** The densities of the ``"pareto"``, ``"broken power law"``,
``"uniform"`` and ``"truncated normal"`` priors stop at an end of their support. The most probable
value of a parameter often lies on that end, where the slope of :math:`\ell` is not zero. The
density of the broken power law also jumps at its break. The Laplace formula does not apply there.
The corrected formula does, because :math:`I_i` covers only the support and includes the jump, and
because the variance of a parameter whose maximum is on an end is small. The search for the maximum
removes the jumps first.

**The check.** The error depends on the cluster, and the size of the corrections does not predict it.
The package therefore estimates :math:`\log Z` a second time, by importance sampling. It draws points
from a mixture of two distributions and averages the ratio of the integrand to the density of that
mixture. 10 000 points come from a distribution close to the integrand around :math:`\hat z`. Another
2000 come from the distribution that the parameters would have without the observations they share. It
has every mode of the priors, and a draw can lie in any combination of them. The package then fits the
first distribution to the weighted draws and repeats, until two rounds in which no few draws dominate
the average agree within 0.1, and at most 20 times. The draws are the same in every run. Draws seldom
or never reach a combination of modes with a small weight, or one among many. The next paragraph gives
the rule for that case.

- The result is refused if the two estimates of :math:`\log Z` differ by more than 0.5. An error of
  0.5 multiplies a Bayes factor by 1.6, and the usual scales for Bayes factors count a difference of
  1 in :math:`\log Z` as weak evidence. The limit is a convention, and a stricter one can be applied
  to ``estimated_error``. It holds for each cluster. The errors of several approximate clusters add up
  in the evidence of the model.
- It is also refused if no two rounds agree, because too few draws fall where the integrand has its
  mass.

The package returns the approximation because it has no random error and varies smoothly with the data
and the hyperparameters, as the fit of a hyperparameter needs. The field ``estimated_error`` is the
approximation minus the sampling estimate, whose standard error is about 0.03 or less. So
``log_contribution - laplace.estimated_error`` of a cluster is the sampling estimate.

**Separate modes.** A mixture prior, for instance of sources that are off or on, can have several modes.
If :math:`k` parameters have two each, the integrand can have up to :math:`2^k` maxima. The search and
the draws can then both miss the one that holds the integral, and agree on a wrong result. So the
package looks at the parameters without the observations that they share. The *own curve* of a parameter
is its prior density in :math:`\log \theta` times the factors of the observations that involve this
parameter alone. Two maxima of it are separate modes if the logarithm of the curve falls by at least 0.1
between them and the lower one.

The product of the own curves is the integrand without the shared observations. Let
:math:`Z_\text{own}` be its integral, :math:`w_i` the share of the own curve of parameter :math:`i` that
lies outside the mode of :math:`\hat z_i`, and :math:`S` the largest value of the product of the other
factors, :math:`\beta_j^{a_j} e^{-b_j \beta_j}` of the shared observations. The part of :math:`Z` in
which parameter :math:`i` is in another mode is then at most

.. math::

   w_i \, Z_\text{own} \, S .

The modes of parameter :math:`i` are *settled* if this is at most :math:`0.05 / k` of the
approximation. The cluster is refused if they are not settled for two or more parameters. The weight of
a mode alone does not decide this, because a large shared count can outweigh a prior weight of
:math:`10^{-4}` or less. One parameter with unsettled modes is accepted, because the search visits each
of its modes and the draws for one parameter cover all of them. Every prior with one mode in
:math:`\log \theta` is settled if no other observation involves its parameter alone. These are all
priors of the package except the mixtures. The jump of the broken power law makes no second mode.

When the approximation is used
------------------------------

===================================== ======================================================
``approximation``                     a cluster without an exact result
===================================== ======================================================
``"error"`` (default)                 raises an error that states the size and the limits
``"laplace"``                         is approximated
``"saddlepoint"``                     raises ``NotImplementedError``, whatever the cluster
===================================== ======================================================

- A cluster has no exact result when its array has more than :math:`10^7` entries, when the array
  takes more than :math:`10^9` updates, or when several of its parameters share an observation of
  fractional order.
- Every other cluster stays exact, in the same model. A single parameter is never approximated.
- ``force_approximation=True`` approximates every cluster of two or more parameters. Comparing the
  result with the exact one shows the error for data like yours.

A model with an approximate cluster emits a ``UserWarning`` with the number of such clusters and the
sum of their estimated errors. Its ``repr`` gives the number too, and
:attr:`~jumufraktiv.MGFLinearModel.clusters` says which they are.

The approximation covers the evidence alone. ``post_raw_moment``, ``post_mgf``, ``posterior`` and
``post_ratio_cdf`` raise ``NotImplementedError`` for the parameters of an approximate cluster, and
work as usual for the others. With an improper prior the evidence is refused too, so an approximate
cluster then has no result.

A small cluster
---------------

Three counts depend on two rates with a Gamma(2, 1) prior, and the exact evidence is available:

.. code-block:: pycon

   >>> from jumufraktiv import MGFLinearModel, MGFPrior
   >>> prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 1.0})
   >>> counts = [7, 12, 9]
   >>> design = [[5.0, 1.0], [1.0, 5.0], [2.0, 2.0]]
   >>> exact = MGFLinearModel(prior, counts, design)
   >>> print(f"{exact.evidence():.4f}")
   -8.3070

   >>> model = MGFLinearModel(
   ...     prior, counts, design, approximation="laplace", force_approximation=True
   ... )
   >>> print(f"{model.evidence():.4f}")
   -8.3075

   >>> model
   <MGFLinearModel: likelihood='poisson', 3 observation(s), 2 latent parameter(s), 1 cluster(s), 1 of them approximate>

The second model also emits the warning. The ``laplace`` field of a cluster is a
:class:`~jumufraktiv.laplace_approximation.LaplaceFit`, which describes the maximum:

.. code-block:: pycon

   >>> (cluster,) = model.clusters
   >>> cluster.method
   'laplace'
   >>> fit = cluster.laplace
   >>> [round(value, 3) for value in fit.mode]     # the maximum, as values of Theta
   [1.308, 2.248]
   >>> fit.at_edge                                 # neither is at an end or a jump
   (False, False)
   >>> abs(fit.estimated_error) < 0.03
   True
   >>> print(f"{fit.log_correction:.3f}")
   0.056

The Laplace approximation without the corrections is ``cluster.log_contribution -
fit.log_correction``. It is defined where no entry of ``at_edge`` is True. Here it is :math:`-8.363`.

A cluster that the exact method refuses
---------------------------------------

Twelve sources lie on a line. Each segment of the line records counts from its own source, from its
neighbours and from a known background of 3. The prior of the source intensities is a broken
power law.

.. code-block:: pycon

   >>> import numpy as np
   >>> prior = MGFPrior.from_registry(
   ...     "broken power law", params={"gamma1": 0.7, "gamma2": 2.2, "g1": 0.4, "g2": 1.5}
   ... )
   >>> counts = [19, 31, 18, 52, 30, 16, 25, 77, 33, 19, 41, 18]
   >>> neighbours = np.eye(12, k=1) + np.eye(12, k=-1)
   >>> design = 21.0 * np.eye(12) + 4.5 * neighbours
   >>> MGFLinearModel(prior, counts, design, offset=3.0)
   Traceback (most recent call last):
       ...
   ValueError: expanding the 12 observation(s) that couple the 12 latent parameters 0, 1, 2, 3, 4, ... is too large a calculation. It needs an array of 2.422e+23 coefficients and up to 3.583e+26 updates, and the limits are 1.000e+7 and 1.000e+9. The size of the array is the product, over those parameters, of one plus the total derivative order involving each. approximation='laplace' approximates the evidence of such latent parameters.

   >>> model = MGFLinearModel(prior, counts, design, offset=3.0, approximation="laplace")
   >>> print(f"{model.evidence():.2f}")
   -50.08

On a line each count involves at most three neighbouring parameters, so this integral can also be
computed by quadrature, one parameter after another. The result is :math:`-49.98`, and the error of
the approximation is 0.1, which ``estimated_error`` shows too. Five maxima lie on the lower end of
the prior, :math:`g_1 = 0.4`, and one on its break, :math:`g_2 = 1.5`:

.. code-block:: pycon

   >>> [round(value, 2) for value in model.clusters[0].laplace.mode]
   [0.5, 1.04, 0.4, 1.85, 0.76, 0.4, 0.4, 3.18, 0.56, 0.4, 1.5, 0.4]
   >>> abs(model.clusters[0].laplace.estimated_error + 0.1) < 0.05
   True

Measured errors
---------------

The first two tables give the largest absolute error of the log evidence over ten synthetic data
sets on a line like that of the last example. Each segment has 0.7 of its own source, 0.15 of each
neighbour and a background of 0.1, all times the exposure. The intensities are drawn from the prior.
An error of 0.1 changes the evidence by 10 per cent.

In parentheses is the error of the Laplace approximation without the corrections. ``none`` means that
it does not apply to at least one data set, because a maximum is at an end or a jump. Refused data
sets are counted where there are any, and have no part in the errors.

Two sources:

====================== ============ ============ ============
prior                  exposure 3   exposure 30  exposure 300
====================== ============ ============ ============
``"gamma"``            0.011 (0.09) 0.004 (0.07) 0.008 (0.04)
``"inverse gaussian"`` 0.010 (0.08) 0.005 (0.03) 0.002 (0.01)
``"lognormal"``        0.011 (0.08) 0.009 (0.05) 0.004 (0.05)
``"truncated normal"`` 0.015 (0.89) 0.023 (0.48) 0.003 (0.11)
``"uniform"``          0.108 (none) 0.044 (0.53) 0.015 (0.16)
``"pareto"``           0.364 (none) 0.053 (none) 0.016 (none)
``"broken power law"`` 0.062 (none) 0.029 (none) 0.036 (none)
====================== ============ ============ ============

Twelve sources:

====================== ====================== =========== ============
prior                  exposure 3             exposure 30 exposure 300
====================== ====================== =========== ============
``"gamma"``            0.07 (0.54)            0.04 (0.36) 0.02 (0.12)
``"inverse gaussian"`` 0.05 (0.36)            0.05 (0.14) 0.01 (0.07)
``"lognormal"``        0.10 (0.37)            0.06 (0.30) 0.02 (0.14)
``"truncated normal"`` 0.10 (1.92)            0.15 (none) 0.06 (none)
``"uniform"``          0.43 (1.47), 9 refused 0.18 (none) 0.05 (none)
``"pareto"``           0.26 (none), 3 refused 0.25 (none) 0.14 (none)
``"broken power law"`` 0.33 (none), 4 refused 0.19 (none) 0.15 (none)
====================== ====================== =========== ============

**Many parameters that share one count.** The third table is for a single Poisson count :math:`n`
with the mean :math:`n \sum_i \Theta_i / k`, where each of the :math:`k` parameters has a
Gamma(:math:`\alpha`, :math:`\alpha`) prior. The sum of the parameters has a gamma distribution, so
the exact evidence is a negative binomial probability. The error has its sign here. ``differs``
means that the approximation is refused because the sampling estimate differs by more than 0.5, and
``unchecked`` that it is refused because the sampling could not check it.

========= ============== ============= ============== =============== ================
:math:`k` :math:`\alpha` :math:`n = 1` :math:`n = 10` :math:`n = 100` :math:`n = 1000`
========= ============== ============= ============== =============== ================
2         0.5            +0.18 (-0.27) +0.21 (-0.23)  -0.18 (-0.23)   -0.22 (-0.23)
2         1.0            +0.06 (-0.15) +0.13 (-0.13)  -0.08 (-0.12)   -0.12 (-0.12)
2         2.0            +0.02 (-0.08) +0.07 (-0.07)  -0.03 (-0.06)   -0.06 (-0.06)
5         0.5            +0.07 (-0.76) differs        +0.45 (-0.73)   differs
5         1.0            +0.02 (-0.40) +0.19 (-0.39)  +0.34 (-0.39)   -0.29 (-0.39)
5         2.0            +0.01 (-0.21) +0.06 (-0.20)  +0.20 (-0.20)   -0.11 (-0.20)
12        0.5            +0.02 (-1.84) +0.21 (-1.83)  differs         unchecked
12        1.0            0.00 (-0.97)  +0.06 (-0.97)  differs         +0.45 (-0.97)
12        2.0            0.00 (-0.50)  +0.01 (-0.50)  +0.20 (-0.49)   +0.42 (-0.49)
25        0.5            0.00 (-3.84)  +0.06 (-3.83)  differs         unchecked
25        1.0            0.00 (-2.03)  +0.01 (-2.03)  +0.27 (-2.02)   differs
25        2.0            0.00 (-1.03)  0.00 (-1.03)   +0.06 (-1.03)   differs
========= ============== ============= ============== =============== ================

The approximation fails where one count ties many parameters together and the prior of each is broad
or concentrated near 0. Without the check it would return an error of 2.3 for :math:`k = 25`,
:math:`\alpha = 1`, :math:`n = 1000`, and of 7.7 for :math:`k = 12`, :math:`\alpha = 0.1`,
:math:`n = 100`. The one-dimensional integrals hold the other parameters fixed, so they leave out
that one parameter can fall while others rise. Counts for each parameter alone reduce the error.
Broad priors with an end or a jump have errors of this kind for two parameters already.

In the three tables ``estimated_error`` differs from the error by at most 0.02. It cannot show the
part of an integral that both the search and the draws miss. The rule for separate modes is there to
refuse the clusters in which that was found. ``tests/benchmarks/laplace_errors.py`` prints every
table on this page, and ``tests/laplace_reference.py`` holds the hyperparameters of the first two.

For a comparison of models that turns on a difference of 1 in the log evidence, read
``estimated_error`` of every approximate cluster, or check the approximation with another method.

**Size and time.** A cluster of 12 parameters takes a few tenths of a second, one of 50 takes one to
two seconds, and one of 100 four to six. A cluster that could not be checked takes longer, because
the sampling repeats. The sampling can check few clusters of more than 100 parameters. Some of 130
parameters with 300 counts each were accepted in about 10 seconds, and all of 200 that were tried
were refused after about 45 seconds. Most of the time goes into linear algebra on small matrices. A
linear-algebra library that starts more threads than there are free cores can make a cluster of 50
parameters take ten times as long or more. Setting the environment variable
``OPENBLAS_NUM_THREADS=1``, or the one of your library, before Python starts avoids that.

Clusters that are refused
-------------------------

The approximation raises a ``ValueError`` that names the cluster in these cases:

- **The approximation is unreliable.** It differs by more than 0.5 from the estimate by importance
  sampling. The error message gives both numbers, without a constant that they share.
- **Several parameters have separate modes that are not settled.** The error message names them. More
  observations that involve one of these parameters alone separate its modes.
- **The approximation could not be checked.** The sampling fails where a large count fixes the sum of
  several parameters to a small fraction of itself and little else tells them apart. The parameters
  then lie on a thin curved surface, which few draws hit. It can also fail for more than about 100
  parameters.
- **The integrand has more than one maximum.** The approximation describes the highest one. It is
  refused if the integral around the others, by the Laplace approximation without corrections, is more
  than 0.05 of that around the highest. The search starts from the highest points of the own curves, and
  from those of the curves that each parameter has if it explains every observation that involves it. It
  then moves one parameter at a time to another local maximum of these two curves, on a grid with steps
  of 0.05 in :math:`\log \theta`, until no move leads higher.
- **A search fails.** It does not converge, or meets a density that is zero or undefined. A prior
  built by hand needs its ``support`` and its ``breakpoints``, and its density must be positive
  between them.
- **The matrix of second derivatives is unusable.** It is not finite, or it or the matrix :math:`C` is
  not positive definite.
- **The integral over one parameter cannot be resolved in float64.** This happens at counts above
  about :math:`10^{11}`, and where the prior leaves a parameter free over the whole range of a float64.
- **A shared count is very large.** Above about :math:`10^7`, a search can stop before it reaches the
  maximum if no other observation separates the parameters that share the count. The error then
  reports a failed search or several maxima.

Another method, such as nested sampling, can give the evidence of a cluster that is refused.
Observations that involve one parameter alone can also make the approximation usable.

**How often.** The table counts the refused data sets among 60 for each prior. Each data set has twelve
sources at random places in a square field. The region of each source records part of the counts of its
neighbours, 0.75 of its own, and a known background. The median source has 20, 60 or 200 counts.

====================== ======================================= ======= ============== ========== =========
prior                  hyperparameters                         refused several maxima unreliable unchecked
====================== ======================================= ======= ============== ========== =========
``"gamma"``            alpha=2, beta=1                         0       0              0          0
``"gamma"``            alpha=0.5, beta=0.5                     4       0              4          0
``"gamma"``            alpha=0.2, beta=0.1                     26      0              19         7
``"lognormal"``        mu=0, sigma=1                           2       1              1          0
``"lognormal"``        mu=0, sigma=2                           3       2              1          0
``"beta prime"``       a=3, b=2, scale=1                       3       1              2          0
``"beta prime"``       a=1, b=1, scale=1                       3       3              0          0
``"pareto"``           alpha=1, xi=0.2                         39      17             22         0
``"broken power law"`` gamma1=0.5, gamma2=1.5, g1=0.1, g2=2    40      21             19         0
``"broken power law"`` gamma1=0.8, gamma2=2, g1=0.3, g2=5      40      18             22         0
====================== ======================================= ======= ============== ========== =========

The last three priors are refused in most of these data sets, because the integrand then has several
comparable maxima or a strongly skewed one. The likelihood is log-concave in :math:`\theta`. In
:math:`\ell` a gamma prior adds :math:`\alpha \log\theta - \beta\theta`, which is concave too, so there
is a single maximum. A power law adds :math:`-\gamma \log\theta`, which is convex. If its neighbours can
explain the counts of a source, its intensity has one maximum at the lower end of the prior and another
further up. The break of the broken power law plays no part, and the Pareto prior is refused as often.

A cluster whose integral diverges is refused as well, as in the exact method.

The saddlepoint option
----------------------

``approximation="saddlepoint"`` is reserved and raises ``NotImplementedError``. A saddlepoint
approximation starts from a cumulant-generating function and approximates a density or a tail
probability that belongs to it. Applied directly to the integral :math:`Z` it would repeat the
Laplace approximation. Which function and which quantity it should use for a cluster, and under
which conditions, is not defined yet.

.. [TK86] Tierney, L., & Kadane, J. B. (1986). Accurate approximations for posterior moments and
   marginal densities. *Journal of the American Statistical Association*, 81(393), 82--86.
   `doi:10.1080/01621459.1986.10478240 <https://doi.org/10.1080/01621459.1986.10478240>`__
