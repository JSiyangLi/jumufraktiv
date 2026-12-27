Citing ``jumufraktiv``
========================

If you use ``jumufraktiv`` in published research, please cite the relevant paper
below along with the software metadata in ``CITATION.cff``.

Model evidence
--------------

Li, S.-Y., van Dyk, D. A., & Autenrieth, M. (2026). *Using fractional derivatives
to derive marginal densities.* Biometrika, 113(4), asag069.
`doi:10.1093/biomet/asag069 <https://doi.org/10.1093/biomet/asag069>`__,
`arXiv:2409.11167 <https://arxiv.org/abs/2409.11167>`__.

.. code-block:: bibtex

   @article{Li2026MGF,
     author  = {Li, Si-Yang and van Dyk, David A. and Autenrieth, Maximilian},
     title   = {Using fractional derivatives to derive marginal densities},
     journal = {Biometrika},
     year    = {2026},
     volume  = {113},
     number  = {4},
     pages   = {asag069},
     doi     = {10.1093/biomet/asag069},
     url     = {https://academic.oup.com/biomet/article/113/4/asag069/9002860},
     eprint  = {2409.11167},
     archivePrefix = {arXiv}
   }

Posterior quantities
--------------------

Li, S.-Y., van Dyk, D. A., & Autenrieth, M. (2026a). *Beyond conjugacy:
reconceiving analytic posterior quantities using moment-generating function.*
Manuscript available on request.

.. code-block:: bibtex

   @unpublished{Li2026BeyondConjugacy,
     author = {Li, Si-Yang and van Dyk, David A. and Autenrieth, Maximilian},
     title  = {Beyond conjugacy: reconceiving analytic posterior quantities using moment-generating function},
     year   = {2026},
     note   = {Manuscript available on request}
   }

Software citation
-----------------

Machine-readable metadata for citing the package itself is provided in
`CITATION.cff <https://github.com/JSiyangLi/jumufraktiv/blob/main/CITATION.cff>`__.
GitHub renders this directly through the **Cite this repository** button on the
repository page.

Mathematical convention
-----------------------

The fractional derivative implemented across ``jumufraktiv`` is the
Liouville--Caputo operator with lower terminal at :math:`-\infty`. This choice
ensures :math:`D^a e^{t\theta} = \theta^a e^{t\theta}` and requires the MGF
only on :math:`(-\infty, t]`, accommodating priors whose MGF exists only on a
non-positive half-line.
