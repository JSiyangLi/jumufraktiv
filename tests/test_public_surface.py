"""The package must deliver what its interface advertises.

Two unrelated mechanisms share one theme here. The posterior predictive
ignored the known parameters its posterior was built with, and an installation
extra advertised a capability that no code path provided.
"""

import pathlib

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from canonical import PRIOR_PARAMS, gamma_expressions
from likelihood_reference import KNOWN, PRIORS, log_marginal
from scipy.stats import gamma
from sympy.functions.special.error_functions import expint

from jumufraktiv.derivativeDispatch import mgfDerivative
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.symbols import t, theta, u


def _data(name):
    return [1, 2, 3] if name == "poisson" else [1.0, 2.0, 3.0]


def _new(name):
    return [2, 4] if name == "poisson" else [1.2, 2.4]


def _posterior(gamma_prior, name, **extra):
    return MGFDerivative(
        gamma_prior, data=_data(name), likelihood=name, **KNOWN[name], **extra
    )


# ==========================================================================
# The posterior predictive must work for every likelihood
# ==========================================================================
@pytest.mark.parametrize("prior_name", sorted(PRIOR_PARAMS))
@pytest.mark.parametrize("name", sorted(KNOWN))
def test_posterior_predictive_works_for_every_likelihood(prior_name, name):
    """A parameter supplied at construction must not have to be supplied again.

    `post_predictive` forwarded only the caller's keyword arguments to the
    likelihood's statistics functions, which take the known parameters as
    *required* arguments. So ten of the fourteen raised

        TypeError: eachNormal() missing 1 required positional argument: 'mean'

    for a parameter already stored on the object. The four that worked --
    halfnormal, maxwell-boltzmann, poisson, rayleigh -- are exactly the four
    with no *required* known parameter, which is why this was never seen:
    every predictive test in the suite uses Poisson or the Gamma-conjugate
    reference. Poisson did not raise, but it did not work either; see
    `test_poisson_predictive_uses_the_scale_it_was_constructed_with`.

    The reference is the ratio of two marginal likelihoods, each integrated
    from the likelihood's own density.
    """
    prior = MGFPrior.from_registry(prior_name, params=PRIORS[prior_name]["params"])
    post = _posterior(prior, name)
    log_evidence = log_marginal(prior_name, name, _data(name))
    expected = [
        log_marginal(prior_name, name, [*_data(name), y]) - log_evidence
        for y in _new(name)
    ]

    assert float(post.evidence()) == pytest.approx(log_evidence, abs=1e-10)
    assert post.post_predictive(_new(name)) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("prior_name", sorted(PRIOR_PARAMS))
@pytest.mark.parametrize("name", sorted(KNOWN))
def test_the_joint_predictive_works_for_every_likelihood(prior_name, name):
    """The `individual=False` route goes through a different function.

    `individual=True`, the default, aggregates per observation and calls
    `each_func`; `individual=False` treats the new observations as one block
    and calls `ready_func`. Both take the known parameters as required
    arguments, and both were reached with only the caller's keywords, so both
    had to be fixed -- and the two are separate functions whose signatures
    could in principle disagree about what they accept.
    """
    prior = MGFPrior.from_registry(prior_name, params=PRIORS[prior_name]["params"])
    post = _posterior(prior, name)
    expected = log_marginal(prior_name, name, _data(name) + _new(name)) - log_marginal(
        prior_name, name, _data(name)
    )

    result = post.post_predictive(_new(name), individual=False)

    assert float(result) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("name", sorted(KNOWN))
def test_predictive_needs_no_repetition_of_the_known_parameters(gamma_prior, name):
    """Passing them again must be permitted, and must change nothing.

    The workaround before the fix was to repeat the parameters at the call
    site. That still has to work, or the fix would break existing code.
    """
    post = _posterior(gamma_prior, name)

    without = np.asarray(post.post_predictive(_new(name)), dtype=float)
    repeated = np.asarray(post.post_predictive(_new(name), **KNOWN[name]), dtype=float)

    assert without == pytest.approx(repeated)


def test_poisson_predictive_uses_the_scale_it_was_constructed_with(gamma_prior):
    """The one likelihood where the defect was silent rather than loud.

    Poisson is the only one of the fourteen whose known parameter carries a
    default (`scale=1.0`). So where the other thirteen raised `TypeError`,
    Poisson quietly fell back to that default and returned a number computed
    against a scale the user never asked for.

    Poisson is also the likelihood every posterior-predictive test in the
    suite used, and `conftest.POISSON_SCALE` is 1.0 -- precisely the default,
    where the wrong answer and the right answer coincide. The suite was
    therefore testing the single likelihood that fails silently, at the single
    value where the failure is invisible.

    Measured at `scale=5.0`, data `[1, 2, 3]`, new observation `2`, against
    this fixture's Gamma(2, 3) prior: the log predictive density is
    -1.4295733328 correctly and was -2.7378967900 before the fix. That is an
    error of 1.308 nats, so the predictive density came out too small by a
    factor of about 3.7.
    """

    def poisson_at(scale):
        return MGFDerivative(
            gamma_prior, data=[1, 2, 3], likelihood="poisson", scale=scale
        )

    at_one, at_five = poisson_at(1.0), poisson_at(5.0)

    honoured = float(np.ravel(at_five.post_predictive([2]))[0])
    # What the old code produced: the caller passed nothing, so the statistics
    # functions fell through to their own default of 1.0.
    defaulted = float(np.ravel(at_five.post_predictive([2], scale=1.0))[0])

    assert honoured != pytest.approx(defaulted, rel=1e-6)

    # And the fix must not have simply pinned everything to some other
    # constant: at scale=1.0 the stored value *is* the default, so the two
    # routes have to agree exactly.
    assert float(np.ravel(at_one.post_predictive([2]))[0]) == pytest.approx(
        float(np.ravel(at_one.post_predictive([2], scale=1.0))[0])
    )


def test_a_caller_can_override_a_known_parameter(gamma_prior):
    """Overrides are honoured rather than silently ignored.

    Merging the stored parameters in could have been done the other way round,
    with the stored values winning. That would quietly discard a caller's
    argument -- the same class of defect as the one being fixed. A new
    observation from a different Weibull shape is a legitimate request.
    """
    post = _posterior(gamma_prior, "weibull")

    stored = float(np.ravel(post.post_predictive([1.0]))[0])
    overridden = float(np.ravel(post.post_predictive([1.0], rho=3.0))[0])

    assert stored != overridden


@pytest.mark.parametrize("name", ["normal", "weibull", "dagum"])
def test_the_predictive_is_a_density_over_the_new_observation(gamma_prior, name):
    """Sanity check that the values mean something, not merely that they exist.

    Reachability was the defect, so a test asserting only "it returns" would
    pass against a version that returned nonsense. The predictive is a log
    density here, so it must decrease as the new observation moves into the
    tail.
    """
    post = _posterior(gamma_prior, name)

    near = float(np.ravel(post.post_predictive([1.0]))[0])
    far = float(np.ravel(post.post_predictive([50.0]))[0])

    assert far < near


# ==========================================================================
# No advertised extra may be inert
# ==========================================================================
def test_no_module_imports_torch():
    """The `[torch]` extra promised a Pareto backend that nothing reached.

    `pareto_mgf_torch` was defined, documented, and referenced by no code
    path: not by `pareto_factory`, not by any other module, not by any test or
    notebook. Installing `jumufraktiv[torch]` bought a heavyweight dependency
    and nothing else.

    The differentiable surface is JAX throughout -- fourteen modules import
    it, `MGFPrior` has dedicated `mgf_jax` / `cgf_jax` / `imgf_jax` /
    `logimgf_jax` slots, and Pareto already fills all four. So the capability
    the extra advertised was present already, in the framework the rest of the
    package uses.
    """
    import re
    from pathlib import Path

    # Matches a real import, not the word: `MGFdictionary/__init__.py` still
    # records the eager-import incident as history, and that note should
    # survive.
    imports_torch = re.compile(r"^\s*(import torch|from torch[. ])", re.MULTILINE)

    root = Path(__file__).resolve().parent.parent / "jumufraktiv"
    offenders = [
        str(path.relative_to(root.parent))
        for path in root.rglob("*.py")
        if imports_torch.search(path.read_text())
    ]

    assert offenders == [], f"torch is still imported by {offenders}"


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("poisson", {"method": "jax"}),
        ("halfnormal", {"method": "scipy", "integer_method": "jax"}),
    ],
    ids=["integer order", "fractional order"],
)
def test_the_jax_backend_differentiates_the_jax_mgf(
    gamma_prior, monkeypatch, name, options
):
    """Removing the torch surface must not disturb the JAX one.

    `mgf_jax` is the slot the differentiable path reads, so the test counts the
    calls to it as well as checking the evidence.
    """
    calls = []
    mgf_jax = gamma_prior.mgf_jax

    def counted(t):
        calls.append(t)
        return mgf_jax(t)

    monkeypatch.setattr(gamma_prior, "mgf_jax", counted)

    post = _posterior(gamma_prior, name, **options)

    assert calls
    assert float(post.evidence()) == pytest.approx(
        log_marginal("gamma", name, _data(name)), abs=1e-10
    )


# ==========================================================================
# What the package exports
# ==========================================================================
def test_every_exported_name_exists_and_is_reachable():
    """`__all__` must not promise a name the package does not bind."""
    import jumufraktiv

    for name in jumufraktiv.__all__:
        assert hasattr(jumufraktiv, name), f"__all__ names '{name}', which is absent"


def test_the_documented_workflows_reach_the_top_level():
    """Each name here is one a documented workflow needs.

    Registering a prior and discovering what is registered are described in
    `CLAUDE.md` as the way to extend the package, so both must work without
    a deep import into `jumufraktiv.registry`.
    """
    import jumufraktiv

    expected = {
        "MGFDerivative",  # build a posterior
        "MGFPrior",  # build a prior
        "mgfDerivative",  # one derivative, no posterior
        "mgfDerivative_integer",
        "mgfDerivative_fractional",
        "register_prior",  # add a prior
        "make_prior_spec",
        "list_priors",  # discover priors
        "failed_prior_modules",  # find out why one is missing
        "__version__",
    }

    assert expected <= set(jumufraktiv.__all__)


def test_the_canonical_symbols_are_importable_from_their_own_module():
    """They are deliberately not re-exported at package level.

    `t` as a bare top-level name would collide with the `t` a caller is
    overwhelmingly likely to have bound already. The module path is the point:
    the symbols must be imported from here rather than redefined, since two
    symbols that print alike but were constructed separately do not substitute
    for each other.
    """
    from jumufraktiv.symbols import param, q, r, t, theta, u

    assert {s.name for s in (t, theta, r, u, q)} == {"t", "theta", "r", "u", "q"}
    assert param("alpha").is_positive


def test_the_former_package_name_no_longer_hijacks_sys_modules():
    """`sys.modules["mgf2post"] = ...` claimed a name this package does not own.

    Importing `jumufraktiv` installed that alias process-wide, so `import
    mgf2post` returned this package even where a genuinely different
    distribution of that name was installed. Nothing in the package or the
    suite used it.
    """
    import sys

    import jumufraktiv  # noqa: F401  -- the import is what used to set the alias

    assert "mgf2post" not in sys.modules

    with pytest.raises(ImportError):
        import mgf2post  # noqa: F401


#: Directories a filesystem walk must not descend into: caches, build output
#: and the git database itself. None hold source, and the git database holds
#: every past revision, so scanning it would report the old names forever.
_NOT_SOURCE = {
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "_build",
    "build",
    "dist",
}


def _source_files(repo):
    """Every source file under `repo`, as posix paths relative to it.

    Uses ``git ls-files`` where it works, because it honours ``.gitignore`` and
    so never reports a scratch file a developer happens to have lying about.
    Falls back to walking the tree, because the suite is expected to run
    somewhere that is not a checkout: the sdist ships ``tests/`` precisely so a
    packager can run it, and an unpacked sdist has no ``.git``. Shelling out
    with ``check=True`` there raises ``CalledProcessError`` and fails the test
    for a reason that has nothing to do with what it asserts.
    """
    import subprocess

    try:
        listed = subprocess.run(
            ["git", "ls-files"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo,
        ).stdout.split()
        if listed:
            return listed
    except (OSError, subprocess.SubprocessError):
        pass  # no git binary, or not a checkout; walk instead

    found = []
    for path in repo.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(repo)
        if _NOT_SOURCE.intersection(relative.parts):
            continue
        if relative.suffix == ".egg-info" or relative.parts[0].endswith(".egg-info"):
            continue
        found.append(relative.as_posix())
    return found


#: Files that name the pre-rename identifiers on purpose, and why. Recording
#: the rename requires writing the old name down; a reference to it does not.
#: That is the distinction this exemption draws, so an entry added here must be
#: a document *about* the change rather than one that uses the names.
_MAY_NAME_THE_OLD_IDENTIFIERS = {
    "CHANGELOG.md": "records the rename",
    "tests/test_documentation_runs.py": "lists them as retired APIs",
    "tests/test_public_surface.py": "is this test",
}


def test_no_german_identifier_survives_the_rename():
    """The old names have no aliases, so no live reference may keep using them.

    A mechanical rename is easy to leave half-done, and the leftovers are
    exactly the places nothing executes: a name inside an error message, a
    docstring cross-reference, a notebook cell. None of those fail on import,
    so this reads every tracked text file instead.

    Files that document the rename are exempt by name rather than by pattern,
    because the difference that matters is *mentioning* the old name versus
    *using* it, and no regular expression can tell those apart.

    `jumufraktiv` itself is not in scope and stays: a distribution name is an
    identity, expensive to change once published, which an identifier a caller
    types is not.
    """
    import re

    repo = pathlib.Path(__file__).resolve().parent.parent
    stale = re.compile(r"mitMGF|bereit", re.IGNORECASE)
    offenders = []
    for name in _source_files(repo):
        if name in _MAY_NAME_THE_OLD_IDENTIFIERS:
            continue
        path = repo / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # a binary asset has no identifiers to check
        for number, line in enumerate(text.splitlines(), start=1):
            if stale.search(line):
                offenders.append(f"{name}:{number}: {line.strip()[:90]}")

    assert not offenders, (
        "the pre-rename names survive in "
        f"{len(offenders)} place(s); they have no aliases, so each is either "
        "dead prose or a broken reference:\n" + "\n".join(offenders[:20])
    )


def test_a_module_docstring_names_its_own_file():
    """A header naming a file that does not exist sends a reader to nothing.

    Twenty-six of the package's twenty-seven module docstrings open with their
    own filename, so the convention is real and worth holding. The twenty-
    seventh named `mitMGFprior.py` while living in `mitMGFprior_class.py`, and
    a tree-wide rename carried that error forward intact rather than exposing
    it -- substituting the identifier left the header just as wrong and no
    less plausible.

    Only modules that open with something ending in `.py` are checked, so a
    docstring that begins with prose instead is free to.
    """
    import ast

    package = pathlib.Path(__file__).resolve().parent.parent / "jumufraktiv"

    offenders = []
    for path in sorted(package.rglob("*.py")):
        docstring = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
        if not docstring:
            continue
        first = next((ln.strip() for ln in docstring.splitlines() if ln.strip()), "")
        if first.endswith(".py") and first != path.name:
            offenders.append(f"{path.name}: docstring header says '{first}'")

    assert not offenders, (
        "a module docstring opens by naming a file that is not its own:\n"
        + "\n".join(offenders)
    )


# --------------------------------------------------------------------------
# Priors built by hand
# --------------------------------------------------------------------------
def test_params_reach_every_compiled_form():
    params = {"alpha": 2.5, "beta": 1.4}
    prior = MGFPrior(**gamma_expressions(), params=params).as_MGFPrior()

    assert prior.mgf_sym.free_symbols == {t}
    assert prior.pdf_sym.free_symbols == {theta}
    assert prior.mgf(-0.6) == pytest.approx((1.4 / 2.0) ** 2.5)
    assert prior.cgf(-0.6) == pytest.approx(2.5 * np.log(1.4 / 2.0))
    assert float(prior.mgf_jax(-0.6)) == pytest.approx((1.4 / 2.0) ** 2.5)
    points = np.array([0.2, 3.0])
    assert prior.pdf_func(points) == pytest.approx(
        gamma.pdf(points, 2.5, scale=1 / 1.4)
    )

    posterior = MGFDerivative(prior, [1, 2], "poisson", scale=0.7)
    assert not posterior.is_symbolic
    assert posterior.post_density(points) == pytest.approx(
        gamma.logpdf(points, 5.5, scale=1 / 2.8)
    )


def test_editing_the_callers_params_does_not_change_a_prior():
    params = {"alpha": sp.Integer(3), "beta": 1.4}
    registered = MGFPrior.from_registry("gamma", params)
    by_hand = MGFPrior(**gamma_expressions(), params=params).as_MGFPrior()
    rate = {"rate": 1.4}
    backend = MGFPrior(
        mgf_backend=lambda x, xp, rate: rate / (rate - x),
        pdf_backend=lambda x, xp, rate: rate * xp.exp(-rate * x),
        params=rate,
    ).as_MGFPrior()

    params["alpha"] = 9.0
    rate["rate"] = 5.0

    assert registered.params == {"alpha": 3.0, "beta": 1.4}
    assert type(registered.params["alpha"]) is float
    assert by_hand.params["alpha"] == 3
    assert backend.mgf(-0.6) == pytest.approx(0.7)
    assert backend.pdf_func(0.5) == pytest.approx(1.4 * np.exp(-0.7))


@pytest.mark.parametrize("shape", [2, 3.5, 400])
def test_a_symbolic_density_is_evaluated_in_log_space(shape):
    prior = MGFPrior(
        **gamma_expressions(), params={"alpha": shape, "beta": 1.4}
    ).as_MGFPrior()
    points = np.array([1e-200, 0.3, 40.0, 1e4])

    assert prior.logpdf_func(points) == pytest.approx(
        gamma.logpdf(points, shape, scale=1 / 1.4), rel=1e-12
    )
    # D^a M(t) for a Gamma prior, at an order where theta**a overflows.
    log_abs, _ = mgfDerivative(5000, prior, t=-1.0)
    with mp.workdps(30):
        expected = mp.loggamma(shape + 5000) - mp.loggamma(shape)
        expected += shape * mp.log(1.4) - (shape + 5000) * mp.log(2.4)
    assert log_abs == pytest.approx(float(expected), rel=1e-12)


def test_the_log_density_of_a_piecewise_prior():
    """Both factors of the first branch are negative on part of the line."""
    pdf = sp.Piecewise(
        (6 * (theta - 2) * (1 - theta), (theta > 1) & (theta < 2)), (0, True)
    )
    prior = MGFPrior(mgf_sym=sp.exp(1.5 * t), pdf_sym=pdf).as_MGFPrior()

    assert prior.logpdf_func(np.array([1.2, 1.7])) == pytest.approx(
        np.log([6 * 0.8 * 0.2, 6 * 0.3 * 0.7])
    )
    assert np.all(np.isneginf(prior.logpdf_func(np.array([0.5, 2.5]))))


def test_a_mgf_written_with_expint_can_be_called():
    """NumPy has no exponential integral, and SciPy's takes whole orders only."""
    prior = MGFPrior(
        mgf_sym=1.7 * expint(2.7, -0.6 * t),
        pdf_sym=sp.Piecewise((1.7 * 0.6**1.7 / theta**2.7, theta >= 0.6), (0, True)),
    ).as_MGFPrior()

    expected = float(1.7 * mp.expint(2.7, 0.9))
    assert prior.mgf(-1.5) == pytest.approx(expected, rel=1e-12)
    assert prior.cgf(-1.5) == pytest.approx(np.log(expected), rel=1e-12)


def test_a_backend_prior_serves_a_whole_order_on_the_default_route():
    """It has no expression to differentiate, and the default needs none."""
    prior = MGFPrior(
        mgf_backend=lambda x, xp, **params: 1.4 / (1.4 - x),
        pdf_backend=lambda x, xp, **params: 1.4 * xp.exp(-1.4 * x),
    ).as_MGFPrior()

    posterior = MGFDerivative(prior, [1, 2], "poisson", scale=0.7)

    # 1.4 * Gamma(4) / 2.8**4 * 0.7**3 / 2!
    assert posterior.evidence() == pytest.approx(np.log(1.4 * 6 / 2.8**4 * 0.7**3 / 2))
    with pytest.raises(ValueError, match="symbolic MGF"):
        MGFDerivative(prior, [1, 2], "poisson", scale=0.7, method="symbolic")


# --------------------------------------------------------------------------
# The symbolic and numeric forms of a registry prior
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "params", "edges"),
    [
        ("beta prime", {"a": 0.6, "b": 1.5, "scale": 1.3}, []),
        ("gamma", {"alpha": 1.7, "beta": 0.6}, []),
        ("uniform", {"a": 0.4, "b": 3.1}, [0.4, 3.1]),
        ("heaviside", {"k": 0.7}, [0.7]),
        ("pareto", {"alpha": 2.5, "xi": 0.8}, [0.8]),
        (
            "broken power law",
            {"gamma1": 0.9, "gamma2": 2.4, "g1": 0.3, "g2": 1.6},
            [0.3, 1.6],
        ),
        ("lognormal", {"mu": -1.2, "sigma": 0.7}, []),
        ("weibull", {"shape": 0.6, "scale": 1.7}, []),
        ("generalized inverse gaussian", {"p": -0.7, "chi": 1.2, "psi": 0.4}, []),
        ("truncated normal", {"mu": -0.4, "sigma": 1.3, "lower": 0.6}, [0.6]),
        ("burr xii", {"c": 0.6, "k": 2.4, "scale": 1.7}, []),
    ],
)
def test_the_symbolic_density_has_the_support_of_the_numeric_one(name, params, edges):
    prior = MGFPrior.from_registry(name, params)
    points = [0.05, 1.0, 7.0] + [e * f for e in edges for f in (0.999, 1.001)]

    symbolic = [float(prior.pdf_sym.subs(theta, x)) for x in points]

    assert symbolic == pytest.approx(prior.pdf_func(np.array(points)), rel=1e-10)


def test_the_pareto_log_density_far_into_the_tail():
    prior = MGFPrior.from_registry("pareto", {"alpha": 50.0, "xi": 1.3})
    points = np.array([1.2, 1.3, 1e7, 1e300, np.inf])

    with mp.workdps(30):
        expected = [
            float(mp.log(50) + 50 * mp.log(1.3) - 51 * mp.log(x)) for x in points[1:4]
        ]

    assert prior.logpdf_func(points) == pytest.approx([-np.inf, *expected, -np.inf])
    assert prior.logpdf_func(2.0) == pytest.approx(
        np.log(50) + 50 * np.log(1.3) - 51 * np.log(2)
    )
    assert np.isnan(prior.logpdf_func(np.nan))


def test_the_symbolic_pareto_incomplete_mgf_starts_at_xi():
    prior = MGFPrior.from_registry("pareto", {"alpha": 2.5, "xi": 0.8})

    assert prior.imgf_sym.subs({t: -1.1, u: 0.5}) == 0
    assert prior.imgf_sym.subs({t: -1.1, u: 0.8}) == 0
    expected = mp.quad(
        lambda x: 2.5 * mp.mpf("0.8") ** 2.5 / x**3.5 * mp.exp(-1.1 * x), [0.8, 1.9]
    )
    assert float(prior.imgf_sym.subs({t: -1.1, u: 1.9})) == pytest.approx(
        float(expected), rel=1e-10
    )


@pytest.mark.parametrize("method", ["auto", "symbolic"])
def test_the_pareto_median_does_not_depend_on_the_backend(method):
    """The search for it steps below the support."""
    prior = MGFPrior.from_registry("pareto", {"alpha": 2.5, "xi": 0.8})
    posterior = MGFDerivative(prior, [1, 0], "poisson", scale=0.7, method=method)

    median = posterior.post_quantile(0.5)

    def mass(upper):
        return mp.quad(lambda x: x**-2.5 * mp.exp(-1.4 * x), [0.8, 1, upper])

    assert float(mass(median) / mass(mp.inf)) == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("individual", [True, False])
@pytest.mark.parametrize("free", [False, True])
def test_a_masked_new_observation_is_refused(individual, free):
    """`numpy.asarray` drops the mask and would use the hidden value."""
    if free:
        prior = MGFPrior(**gamma_expressions())
    else:
        prior = MGFPrior.from_registry("gamma", params={"alpha": 2.5, "beta": 1.5})
    deriv = MGFDerivative(prior, data=[1, 3], likelihood="poisson", scale=2.0)
    new = np.ma.masked_array([1.0, 999.0], mask=[False, True])

    with pytest.raises((ValueError, RuntimeError), match="mask"):
        deriv.post_predictive(new, individual=individual)


@pytest.mark.filterwarnings("ignore:the matrix subclass")
def test_a_matrix_of_new_observations_is_read_as_a_list():
    """SciPy's sparse arrays return `numpy.matrix` from their sums."""
    prior = MGFPrior.from_registry("gamma", params={"alpha": 2.5, "beta": 1.5})
    deriv = MGFDerivative(prior, data=[1, 3], likelihood="poisson", scale=2.0)

    np.testing.assert_array_equal(
        deriv.post_predictive(np.asmatrix([1.0, 2.0, 3.0])),
        deriv.post_predictive([1.0, 2.0, 3.0]),
    )
