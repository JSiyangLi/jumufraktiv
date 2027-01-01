# Contributing to jumufraktiv

Thank you for your interest. This document covers the workflow: setting up, running the
checks, writing tests, adding a likelihood or a prior, and opening a pull request.
`CLAUDE.md` covers the design: the operator, the layers, the backends and the numerical
rules. Read it before changing any of the mathematics.

## Getting set up

```bash
git clone https://github.com/JSiyangLi/jumufraktiv.git
cd jumufraktiv
pip install -e ".[dev]"
```

## The commands

```bash
pytest -m "not slow" -x -q       # the quick pass, while working
pytest                           # the full suite, before committing
ruff check --no-cache .          # lint
ruff format --check .            # formatting, whole tree

# The docstring examples, from the repository root.
pytest --doctest-modules jumufraktiv

# The documentation. CI runs the same command.
pip install -e ".[docs]"
python -m sphinx -W -E -b html docs docs/_build/html
```

- A test earns the `slow` marker by costing more than about three seconds. The marker
  schedules a test and says nothing about its importance. CI runs the full suite on one
  Python version and the quick pass on the others.
- Run long suites in the background, and one at a time. The quadrature is single-threaded,
  and two suites on a small machine slow each other down.
- Ruff's cache is keyed on file contents. Adding a file can change how an import is
  classified in a file whose text did not change, so use `--no-cache` after adding or moving
  one.
- `-W` makes a Sphinx warning an error, and `-E` reads every page again. Sphinx skips
  unchanged pages otherwise, and with them their warnings.
- The documentation build runs the tutorials in `docs/tutorials/`, which takes a few
  minutes. Their results are cached in `docs/_build/.jupyter_cache`, and a later build
  runs only the tutorials whose own code changed. Delete that directory after changing
  the package, a data file or `docs/tutorials/matplotlibrc`. The cake, ship and
  coal-mining tutorials download their data, so the build needs a network connection.
  Set `JUMUFRAKTIV_DOCS_EXECUTE=off` to build the pages without output.

**A tutorial is a script in Jupytext's percent format.** Its output is never stored, and
its text quotes numbers that the code prints. `tests/test_tutorials.py` checks most of
those numbers against closed forms and quadrature written in the test. It does not run the
nested sampling of the X-ray tutorial. Without a network connection the tests of the
three tutorials that download their data are skipped, except under CI, where they fail.
After changing a tutorial, build the page and read the text beside the output.

**The proofs in `proofs/` have their own CI job.** They need Lean, and work on the Python
package does not. `proofs/README.md` says how to build them and how to add a result. After
changing code that `proofs/THEOREM_MAP.md` names, check that the theorem still describes
it. `tests/test_proofs_page.py` fails when a function or a test in the map is renamed, and
the documentation does not build until the map has the new name.

**The notebooks and the example script are run by hand.** The suite checks that every
notebook cell parses, that no output is stored and that no retired name is used. Run both
notebooks after changing anything they exercise, with `pip install -e ".[examples]"`:

```bash
python -c "
import nbformat, pathlib
from nbclient import NotebookClient
for path in sorted(pathlib.Path('notebooks').glob('*.ipynb')):
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=1800, allow_errors=True,
                   resources={'metadata': {'path': 'notebooks/'}}).execute()
    bad = [(i, o['ename']) for i, c in enumerate(nb.cells)
           for o in c.get('outputs', []) if o.get('output_type') == 'error']
    print(path.name, bad)
"
```

`allow_errors=True` lets the run continue past a failing cell, so all failures are listed.
The cells that demonstrate a refusal catch it, so a clean run lists none. Commit notebooks
without output.

## Writing tests

**Assert mathematics.** A test that repeats the number printed today cannot tell a
refactoring from a regression. A Gamma prior has a closed-form MGF and all of
its derivatives, and with a Poisson likelihood it is conjugate, so the whole posterior is a
known Gamma. `tests/conftest.py` holds those references. `tests/likelihood_reference.py`
holds independent densities for the fourteen likelihoods.

**Never validate one of the package's paths against another.** An acceptable reference is a
closed form you write out yourself, or `mpmath` at high precision with the density written
out in the test. Two paths of the package can agree and both be wrong.

**Confirm that a new test fails without the fix**, and read why it fails. A missing import
also makes a test fail.

**Use values that are not defaults.** A parameter tested only at its default value does not
show that the parameter is passed on. Use a Poisson `scale` other than 1.0, for instance.

**Never loosen a tolerance, change a seed or weaken an assertion to get a pass.**

A known defect that cannot be repaired yet goes into `tests/test_known_broken.py`. The test
asserts the correct behaviour and is marked `xfail(strict=True)`. The change that repairs
the defect makes the test pass, which fails the build, so remove the marker in the same
change. Add the defect to "Open items" in `CLAUDE.md` when you record it.

## Adding a likelihood

1. Check that the likelihood belongs to the family in the parameter you treat as `θ`. It
   does if and only if it admits a gamma conjugate prior (Theorem 4.1 of the reference).
   Rayleigh is in the family in the rate `1/σ²` and not in the scale `σ`.
2. Write `like_stats/X.py` with `readyX`, `eachX` and `cX`. The "Likelihoods" section of
   `CLAUDE.md` gives their contracts and the shared input handling in `_common.py`. State
   the parameterisation in the module docstring.
3. Register it in `LIKELIHOOD_REGISTRY` and add a row to the README's table, which a test
   compares with the registry.
4. Add its density and known parameters to `tests/likelihood_reference.py`.

## Adding a prior

1. Write a module in `MGFdictionary/` whose filename contains `MGF`, with a factory
   decorated by `@register_prior("name")`. It reads its hyperparameters with
   `read_hyperparameters` and returns `make_prior_spec(...)`. Name in `sequences=` the
   hyperparameters that are lists of numbers.
2. Supply `logpdf_func`, the numeric log density, which takes arrays. This is the one
   function a prior must have. `pdf_func` may stand in for it.
3. Declare `max_finite_moment`, `mgf_finite_below`, `support` and, where the density jumps
   or has several modes, `breakpoints`. The "Priors" section of `CLAUDE.md` defines them.
   Declare `is_proper=False` for an improper prior, and `proper=False` in its reference data.
4. Supply the forms the prior has. The same section lists them, and says what each one makes
   available. Leave out a form that does not exist. Make a symbolic density zero outside the
   support.
5. Add a row to the README's table, the module to `docs/api/priors.rst`, and a module with
   the prior's reference data to `tests/prior_references/`. The tests that run over the whole
   registry assemble their cases from that directory, and `_reference.py` there describes
   each entry.
6. In `docs/tutorials/choosing_prior.py`, add a sentence to one of the groups and a row to
   both tables. `tests/test_tutorials.py` checks the rows against the reference data.

If `D^a M(t)` has a closed form at every real order, declare it as
`log_mgf_derivative`, a function `f(order, t)` of arrays that broadcast, and set
`log_mgf_derivative=True` in the reference module.
`tests/test_closed_form_derivatives.py` then checks it against mpmath. If it holds
at whole orders only, declare it as `log_mgf_integer_derivative`. `method="auto"`
uses either in place of quadrature, so it has to be as accurate and must not become
slow at a high order. Return `nan` at a point where the formula cannot be evaluated
accurately. `auto` integrates the density there, and `method="analytic"` refuses the
point.

## Style

The conventions for docstrings, comments, diagnostics and errors are in `CLAUDE.md`, under
"Conventions". Docstrings are NumPyDoc and describe the code as it is. The history of a
change belongs in the commit message and in `CHANGELOG.md`.

## Pull requests

Add a line to `CHANGELOG.md` for anything a user can see, and give values before and after
when a result changes.

Write the description for the reviewer. The reviewers are experts in the statistics and the
numerical analysis, and are not necessarily fluent in the Python internals.

- Open with what changed for someone using the package.
- Introduce every internal term on first use.
- Say what a number means before showing it: state the reference and what counts as
  agreement.
- Name the mechanism as well as the symptom.
- Say what you did not fix, and why.
- Write in full sentences, and keep mathematical statements as precise as the paper's. The
  pair `(a(y), b(y))` is jointly sufficient, and the operator is the Liouville–Caputo
  derivative with lower terminal −∞.

The same applies to commit messages, at proportionate length.

## Reporting a discrepancy in a likelihood

The package's author has checked all fourteen `like_stats` modules, so a discrepancy with an
external reference is most often a difference in parameterisation. Before reporting one:

1. Derive the factorisation by hand.
2. Confirm which parameter the module treats as `θ`.
3. Confirm that your reference is expressed in that parameter.

Report what remains, and say which parameterisation you used on both sides.

## Licence

MIT. By contributing you agree that your contributions are licensed under it.
