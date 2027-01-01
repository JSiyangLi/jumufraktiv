Core concepts
=============

This page walks through the one calculation the package is built around, and
then through the quantities derived from it. The :doc:`examples` apply both to real
data. The :doc:`api` lists the methods of :class:`~jumufraktiv.MGFDerivative`,
:class:`~jumufraktiv.MGFLinearModel` and :class:`~jumufraktiv.MGFPrior`.

The object everything comes from
--------------------------------

For a likelihood in the MGF-marginalisable family the joint density factorises
as

.. math::

   L(\theta; y) = c(y)\, \theta^{a(y)} \exp\!\big(-b(y)\,\theta\big),

where :math:`\big(a(y), b(y)\big)` is **jointly** minimal-sufficient for
:math:`\theta`. The two components play different roles: :math:`a(y)` is the order
of differentiation and :math:`b(y)` fixes the point of evaluation. In general both
are needed. For each built-in likelihood, one of them is fixed by the sample size
and the known parameters: :math:`b` for the Poisson, and :math:`a` for the others.

The marginal likelihood is then a derivative of the prior's moment-generating
function :math:`M`:

.. math::

   p(y) = c(y)\, \frac{\mathrm{d}^{a(y)}}{\mathrm{d}t^{a(y)}} M(t)
          \Big|_{t = -b(y)}.

Because :math:`a(y)` need not be a whole number, that derivative is in general
*fractional*.

A first posterior
-----------------

.. code-block:: python

   from jumufraktiv import MGFDerivative, MGFPrior

   prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 3.0})
   post = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson", scale=1.0)

   log_evidence = post.evidence()   # -6.096596

A Gamma prior against a Poisson likelihood is conjugate, so this particular
posterior is exactly ``Gamma(8, 6)`` and every answer below can be checked by
hand.

What you can ask of it
----------------------

Every method below returns a logarithm unless you pass ``log=False``, except the
quantile, the interval and the samples.

.. code-block:: python

   post.post_density(0.5, log=False)         # posterior density: 0.129624
   post.post_cdf(1.0, log=False)             # posterior CDF: 0.256020
   post.post_quantile(0.95)                  # posterior quantile: 2.191352
   post.post_interval(level=0.95)            # equal-tailed interval: 0.575639, 2.403779
   post.post_sample(n=5, rng=0)              # five draws, by inverse transform
   post.post_raw_moment(2, log=False)        # E[theta^2]: 2.000000
   post.post_central_moment(2, log=False)    # the variance: 0.222222
   post.post_mgf(0.2, log=False)             # posterior MGF: 1.311554
   post.post_predictive(2, log=False)        # predictive mass of a new count 2: 0.214058

A central moment of odd order can be negative, so on the log scale
``post_central_moment`` returns the pair ``(log_abs, sign)``.

These quantities follow from the same fractional derivative, which is why they
share a backend and a set of options.

Conditioning on more data
-------------------------

``update`` (:meth:`~jumufraktiv.MGFDerivative.update`) treats the current
posterior as the prior for a new batch, so the evidence factorises:

.. code-block:: python

   later = post.update(new_data=[5, 7], likelihood="poisson", scale=1.0)

   post.evidence() + later.evidence()   # -15.849282, the evidence of all five counts

Known parameters of the likelihood, such as ``scale``, keep the values of the first
posterior unless you give new ones. A parameter with one value per observation must
be given again.

Supplying a prior of your own
-----------------------------

A prior that is not built in needs its MGF and its density. Write them in the
package's symbols :data:`~jumufraktiv.symbols.t` and
:data:`~jumufraktiv.symbols.theta`. This example is an exponential prior
shifted to start at 0.5:

.. code-block:: python

   import sympy as sp
   from jumufraktiv.symbols import param, t, theta

   rate, start = param("rate"), param("start")
   shifted = MGFPrior(
       name="shifted exponential",
       mgf_sym=rate * sp.exp(start * t) / (rate - t),
       pdf_sym=sp.Piecewise(
           (rate * sp.exp(-rate * (theta - start)), theta >= start), (0, True)
       ),
       params={"rate": 2.0, "start": 0.5},
       support=(0.5, float("inf")),
       mgf_finite_below=2.0,
   ).as_MGFPrior()

   custom = MGFDerivative(shifted, data=[1, 2, 3], likelihood="poisson", scale=1.0)
   custom.evidence()   # -5.492863

The density must be zero outside its support, which the ``Piecewise`` takes care of.
The default method integrates the density over the declared ``support``, or over all
:math:`\theta > 0` if none is declared, and ``post_density`` returns it as written.

These fields describe the prior and are optional:

``support``
   The smallest interval outside which the density is zero.

``breakpoints``
   Points inside the support where the density jumps or has a kink, or that
   separate its modes. A mode or a gap narrower than about a quarter of its own
   position can be missed without a breakpoint. The default method compares the
   density with the MGF you supply and raises an error when a part is missing at
   the points in use, but a part that matters only at a high order can still go
   unseen. The evidence and the posterior are then wrong. Put a breakpoint on such a
   mode, or one on either side of it, and one at each end of such a gap.

``mgf_finite_below``
   The supremum of the :math:`t` at which the MGF is finite.

``max_finite_moment``
   The supremum of the orders :math:`a` for which :math:`E[\theta^a]` is finite.
   It matters for a heavy-tailed prior when :math:`b(y) = 0`. Give a tiny positive
   number such as ``5e-324`` for a proper prior with no finite moment of positive order.

``is_proper``
   ``False`` for an improper prior, whose density has an infinite integral. The
   two fields above are then limited to 0. A proper prior needs a positive
   ``max_finite_moment`` and an ``mgf_finite_below`` that is not negative.

``log_mgf_derivative``
   A function ``f(order, t)`` that returns the logarithm of the derivative of the
   MGF from a formula, for any order. The default method then uses the formula in
   place of an integral. ``log_mgf_integer_derivative`` is the same for a formula
   that holds at whole orders only.

Every posterior method works with such a prior under the default method. The methods
that differentiate, and ``post_cdf`` with a symbolic argument, need a formula for the
MGF truncated at a point, which a prior supplied in this way does not have. With them
``post_cdf``, ``post_quantile``, ``post_interval`` and ``post_sample`` raise an error.

Improper priors
---------------

The density of an improper prior has an infinite integral, so its constant factor is
arbitrary. The built-in ``"heaviside"`` prior is 1 for :math:`\theta \ge k`. The
``"power"`` prior is :math:`\theta^{c-1}`, where the hyperparameter ``power`` is
:math:`c > 0`. The ``"truncated log uniform"`` prior is :math:`1/\theta` above
``lower``. In place of an MGF such a prior has the unnormalised Laplace transform
:math:`\int e^{t\theta} p(\theta)\, d\theta`, which is finite for :math:`t < 0`:

.. code-block:: python

   flat = MGFPrior.from_registry("heaviside", params={"k": 0.0})
   flat.is_proper                               # False
   flat.unnormalized_laplace_transform(-4.0)    # 0.25

   first = MGFDerivative(flat, data=[1, 2, 3], likelihood="poisson")
   first.post_raw_moment(1, log=False)          # 2.333333, the mean of Gamma(7, 3)

The constant cancels in every posterior quantity. The evidence would contain it, so
``first.evidence()`` raises an error, and so do ``evidence()``, ``clusters`` and
``log_constant`` of an :class:`~jumufraktiv.MGFLinearModel` in which any prior is
improper. A Bayes factor against a model with another prior would contain the constant
too, so these priors cannot be used to compare models by their evidence. A posterior is
proper, so the evidence of later data given the first is
available:

.. code-block:: python

   first.update(new_data=[5, 7]).evidence()     # -6.385493, log p(new data | first data)

The posterior is proper where the derivative at :math:`t = -b(y)` is finite. Where it
is not, as for :math:`b(y) = 0` with this prior, the constructor raises an error.

Observations with different rates
---------------------------------

Observations often share :math:`\theta` only up to a known factor. In a Poisson
regression with exposures :math:`E_i` and covariates :math:`x_i`, observation
:math:`i` has rate :math:`s_i\theta` with
:math:`s_i = E_i \exp(x_i^\top \beta)`. Substituting :math:`s_i\theta` for the
parameter gives

.. math::

   c_i\,(s_i\theta)^{a_i} e^{-b_i s_i \theta}
     = \big(c_i s_i^{a_i}\big)\, \theta^{a_i} e^{-(s_i b_i)\theta},

so the likelihood stays in the family. The order of differentiation does not
change, the evaluation point becomes :math:`t = -\sum_i s_i b_i`, and the
constant gains :math:`\prod_i s_i^{a_i}`. Pass the factors as
``parameter_scale``:

.. code-block:: python

   scaled = MGFDerivative(prior, data=[1, 2, 3], likelihood="poisson",
                          parameter_scale=[0.5, 1.0, 2.0])   # Gamma(8, 6.5)

   scaled.post_predictive(4, parameter_scale=1.5)

A new observation has a covariate profile of its own, so its scale has to be
given too. A single number is the exception: it applies to new observations and
to later updates. A different number given to ``update`` replaces it, and one
given to ``post_predictive`` is used for that call. For the Poisson likelihood
the known parameter ``scale`` gives the same evidence and posterior. For the
other likelihoods the known parameters mean something else, and
``parameter_scale`` always multiplies :math:`\theta`.

Several latent parameters
-------------------------

:class:`~jumufraktiv.MGFLinearModel` covers models in which the parameters of the observations are
a linear transformation of independent positive latent parameters,

.. math::

   \beta = d + R\,\Theta, \qquad \beta_j = d_j + \sum_i R_{ji}\,\Theta_i .

The design matrix :math:`R` and the offset :math:`d` are known and non-negative.
Each latent parameter has its own prior, or they share one. In the simplest case
every observation depends on one latent parameter, and each column of the design
is a group:

.. code-block:: python

   from jumufraktiv import MGFLinearModel

   design = [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 0.5]]
   model = MGFLinearModel(prior, data=[1, 3, 0, 2], design=design)

   model.evidence()                    # log p(y)
   model.posterior(0)                  # MGFDerivative for the first group
   model.post_raw_moment([1, -1])      # log E[Theta_0 / Theta_1 | y]
   model.post_ratio_cdf(0, 1, 1.0)     # P(Theta_0 / Theta_1 <= 1 | y)

An observation may also depend on several latent parameters, with or without an
offset, when its derivative order :math:`a_j` is a whole number:

.. code-block:: python

   shared = MGFLinearModel(prior, data=[1, 3, 0, 2],
                           design=[[1, 0], [1, 1], [0, 1], [2, 1]],
                           offset=[0.0, 0.5, 0.0, 0.0])
   shared.evidence()

Latent parameters that share an observation of non-zero order are integrated together. Such a
group is a *cluster*, and the log evidence is a constant plus one contribution from each cluster.
The contribution is the log marginal likelihood of the observations in the cluster. ``clusters``
holds the contributions, with the method that gave each one and the size of the calculation, and
pandas shows them as a table:

.. code-block:: python

   import pandas as pd

   pd.DataFrame(shared.clusters)       # one row: both parameters, by expansion
   pd.DataFrame(model.clusters)        # two rows: one derivative for each group
   model.log_constant                  # 0.0, as every observation is in exactly one cluster

An observation with a fractional order may have an offset when no other
observation ties its latent parameter to a second one. A fractional order on an
observation that depends on two or more latent parameters is refused. A set of
shared observations is refused as well when its orders are too large, because the
size of the calculation grows as the product, over the parameters they share, of
the total order that involves each. The error states that size and the limits.
``approximation="laplace"`` approximates the evidence in both cases, and
:doc:`approximate_clusters` states the method and its errors.

Choosing a differentiation backend
----------------------------------

``method="auto"`` is the default. Some priors have a formula for the derivative of
their MGF at every order. Every built-in prior has one except ``"burr xii"``,
``"lognormal"``, ``"truncated normal"`` and ``"weibull"``, and at a numeric
evaluation point ``auto`` uses it. At a very large order or rate, posterior
quantities integrate the density instead, which keeps their digits. The formula of
the ``"beta prime"`` prior contains Tricomi's function, which is computed by a
trapezoidal rule with a fixed number of nodes. That of the ``"tempered stable"`` prior
is a contour integral, computed in a similar way. For a prior without a formula it
computes

.. math::

   \frac{\mathrm{d}^{a}}{\mathrm{d}t^{a}} M(t) = E[\theta^{a} e^{t\theta}]

by quadrature on the prior density, for whole and fractional orders alike. The
integrand is positive, so no digits are lost to cancellation. The posterior CDF,
quantiles, intervals and samples need an integral over part of the range, which
``auto`` computes in this way for every prior.

A posterior says which of the two gave its evidence. ``"analytic"`` requires the
formula, and ``"numeric"`` integrates whether or not there is one, which gives an
independent check of the formula:

.. code-block:: python

   prior = MGFPrior.from_registry("gamma", params={"alpha": 2.0, "beta": 3.0})
   post = MGFDerivative(prior, data=[1, 2, 3])
   post.derivative_route                     # 'analytic'
   post.fractional_derivative_shortcut       # the formula, or None without one
   post.evidence()                           # -6.096596

   check = MGFDerivative(prior, data=[1, 2, 3], method="numeric")
   check.derivative_route                    # 'expectation'
   check.evidence()                          # -6.096596

You can name a method:

================= ===================== ==============================================
``method=``       orders                how it computes the derivative
================= ===================== ==============================================
``"analytic"``    any that the prior's  the prior's formula, and an error where it
                  formula covers        has none
``"numeric"``     any                   the integral above; ``"expectation"`` is
                                        another name for it
``"symbolic"``    whole; fractional     SymPy; for a fractional order, only where it
                  for some priors       finds a closed form, as for the gamma prior
``"bell"``        whole                 Bell polynomials of the cumulants
``"jax"``         whole                 JAX; not for the Pareto, broken power-law and
                                        truncated log-uniform priors
``"scipy"``       fractional            trapezoid rule for the fractional integral
``"mpmath"``      fractional            the same integral at higher precision, in
                                        seconds per point
================= ===================== ==============================================

``"scipy"`` and ``"mpmath"`` integrate a derivative of whole order, which they
compute by the method given as ``integer_method``: ``"symbolic"`` (the default),
``"bell"`` or ``"jax"``.

Six built-in priors supply no MGF that these methods can differentiate:
``"beta prime"``, ``"burr xii"``, ``"generalized inverse gaussian"``,
``"lognormal"``, ``"truncated normal"`` and ``"weibull"``. For them, ``"auto"`` and
``"numeric"`` always work, and ``"analytic"`` works for the two that have a formula
for the derivative, ``"beta prime"`` and ``"generalized inverse gaussian"``.

A method that you name is never replaced by another. Differentiating an MGF can
cancel most of the digits, as it does for a uniform prior at high order. Where a
method can tell that its result is wrong, it raises an error that names
``method="auto"``.
