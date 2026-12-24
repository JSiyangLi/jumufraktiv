"""The symbolic path must produce the same mathematics as the numeric one.

An expression can look plausible and be numerically useless, so these tests
substitute the hyperparameters and compare the number with a reference.

This takes a prior whose hyperparameters are still symbols. The registry refuses
to build one, so the priors here are built by hand.
"""

import warnings

import numpy as np
import pytest
import sympy as sp
from canonical import gamma_expressions

from conftest import (
    ALPHA,
    BETA,
    POISSON_DATA,
    POISSON_SCALE,
    POST_RATE,
    POST_SHAPE,
    poisson_log_evidence,
)
from jumufraktiv.derivativeDispatch import mgfDerivative
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFPrior_class import MGFPrior
from jumufraktiv.symbols import param, t, theta, u

alpha = param("alpha")
beta = param("beta")


@pytest.fixture
def symbolic_prior():
    """A Gamma prior whose hyperparameters are left as free symbols."""
    return MGFPrior(
        name="gamma_symbolic",
        **gamma_expressions(),
        params={},
    ).as_MGFPrior()


@pytest.fixture
def substituted_prior():
    """Symbolic MGF and PDF, but `params` supplies the values.

    This is the configuration that exposed the discarded substitution: the
    expressions carry `alpha` and `beta`, and `params` says what they are, so
    a correct implementation resolves them and an incorrect one does not.
    """
    return MGFPrior(
        name="gamma_substituted",
        **gamma_expressions(),
        params={"alpha": ALPHA, "beta": BETA},
    ).as_MGFPrior()


def _with_imgf(prior):
    """Attach the incomplete MGF, which `post_cdf` requires.

    The four numeric slots are never called on the symbolic path; they exist
    because `has_iMGF()` checks that all six are present.
    """
    imgf = (
        (beta / (beta - t)) ** alpha
        * sp.lowergamma(alpha, (beta - t) * u)
        / sp.gamma(alpha)
    )
    prior.imgf_sym = imgf
    prior.logimgf_sym = sp.log(imgf)

    def _unused(*args, **kwargs):  # pragma: no cover - asserts it is not called
        raise AssertionError("the symbolic path must not call a numeric iMGF")

    prior.imgf = prior.logimgf = prior.imgf_jax = prior.logimgf_jax = _unused
    return prior


def _posterior(prior):
    return MGFDerivative(
        prior,
        data=POISSON_DATA,
        likelihood="poisson",
        scale=POISSON_SCALE,
        method="symbolic",
    )


def _numbers(expr):
    """Substitute the hyperparameters and return a float."""
    return float(sp.N(expr.subs({alpha: ALPHA, beta: BETA})))


# ==========================================================================
# post_cdf
# ==========================================================================
def test_post_cdf_symbolic_returns_an_expression(symbolic_prior):
    """It used to raise, because it named two symbols that do not exist.

    The body referenced `t_sym` and `u_sym`; this module imports `t` and `u`.
    Every call raised `NameError`, which a blanket `except Exception` re-raised
    as `RuntimeError: Symbolic posterior CDF computation failed: name 't_sym'
    is not defined` -- reporting a typo as a failed computation.
    """
    post = _posterior(_with_imgf(symbolic_prior))

    expr = post.post_cdf(u, log=True)

    assert isinstance(expr, sp.Expr)
    assert {s.name for s in expr.free_symbols} == {"alpha", "beta", "u"}


def test_post_cdf_symbolic_matches_the_conjugate_closed_form(symbolic_prior):
    """Structure is not enough: the expression must evaluate to the right number.

    The posterior for this problem is Gamma(ALPHA + sum(y), BETA + n*scale), so
    its CDF is known exactly.
    """
    pytest.importorskip("scipy")
    from scipy.stats import gamma as gamma_dist

    post = _posterior(_with_imgf(symbolic_prior))
    expr = post.post_cdf(u, log=True)

    for point in (0.5, 1.0, 2.0, 3.0):
        got = _numbers(expr.subs(u, point))
        expected = float(
            np.log(gamma_dist.cdf(point, a=POST_SHAPE, scale=1.0 / POST_RATE))
        )
        assert got == pytest.approx(expected, rel=1e-10)


def test_post_cdf_says_which_symbols_are_unresolved(symbolic_prior):
    """A numeric threshold against an unresolved prior must explain itself.

    The hyperparameters are still free, so no number exists. The old code
    reported this as a generic failed computation; it now names the symbols
    and says how to supply them.
    """
    post = _posterior(_with_imgf(symbolic_prior))

    with pytest.raises(ValueError, match="alpha"):
        post.post_cdf(0.5)


# ==========================================================================
# post_density
# ==========================================================================
def test_post_density_substitutes_the_known_hyperparameters(substituted_prior):
    """`params` must actually reach the returned expression.

    Two things prevented it. The substitution was applied to `pdf_sym` *after*
    `log_prior` had been formed from it, so the result was computed and thrown
    away; and even in the right order it would have covered only the prior's
    density, never the normalising constant, which carries the same
    hyperparameters. The density came back free in `alpha` and `beta` despite
    `params` giving both.
    """
    post = _posterior(substituted_prior)

    expr = post.post_density(theta, log=True)

    assert {s.name for s in expr.free_symbols} == {"theta"}


def test_post_density_matches_the_conjugate_closed_form(substituted_prior):
    """And the substituted expression must be the right density."""
    pytest.importorskip("scipy")
    from scipy.stats import gamma as gamma_dist

    post = _posterior(substituted_prior)
    expr = post.post_density(theta, log=True)

    for point in (0.5, 1.0, 2.0):
        got = float(sp.N(expr.subs(theta, point)))
        expected = float(gamma_dist.logpdf(point, a=POST_SHAPE, scale=1.0 / POST_RATE))
        assert got == pytest.approx(expected, rel=1e-10)


# ==========================================================================
# evidence
# ==========================================================================
def test_symbolic_evidence_has_no_unresolvable_symbols(symbolic_prior):
    """It used to return an expression the caller could never evaluate.

    The branch multiplied by `c_func()`, the likelihood's normalising constant
    as a *general formula*: for Poisson that is
    `Product(s[i]**y[i]/factorial(y[i]), (i, 1, n))`, over indexed symbols
    never bound to this object's data. So the evidence came back carrying free
    `n`, `s` and `y` and an unevaluated `Product`, and no substitution
    available to the caller could resolve them.

    The constant is already known numerically -- the likelihood's `ready`
    function computed it from the data as `log_c` -- so the only symbols that
    should survive are the prior's own hyperparameters.
    """
    post = _posterior(symbolic_prior)

    evidence = post.evidence()

    assert {s.name for s in evidence.free_symbols} == {"alpha", "beta"}
    assert not evidence.has(sp.Product)


def test_symbolic_evidence_matches_the_closed_form(symbolic_prior):
    """The number it evaluates to must be the conjugate evidence."""
    post = _posterior(symbolic_prior)

    got = _numbers(post.evidence())
    expected = float(
        np.exp(
            poisson_log_evidence(
                POISSON_DATA, scale=POISSON_SCALE, alpha=ALPHA, beta=BETA
            )
        )
    )

    assert got == pytest.approx(expected, rel=1e-10)


# ==========================================================================
# The order of differentiation
# ==========================================================================


def test_an_integer_valued_sympy_order_is_accepted(gamma_prior):
    """`sp.Integer(2)` must behave exactly like `2`.

    SymPy arithmetic produces `sympy.Integer` routinely, and it is not a Python
    `int`.
    """
    from_python_int = mgfDerivative(2, gamma_prior, method="symbolic", t=None)
    from_sympy_int = mgfDerivative(
        sp.Integer(2), gamma_prior, method="symbolic", t=None
    )

    assert sp.simplify(from_python_int - from_sympy_int) == 0


def test_a_genuinely_symbolic_order_is_refused_clearly(gamma_prior):
    """An order carrying free symbols is refused, and the message says why.

    `sympy.diff` needs a concrete number of times to differentiate. Closed forms in
    the order exist for particular priors, but there is no general route, and `a(y)`
    comes from the data and is always a number.
    """
    n = sp.Symbol("n", positive=True, integer=True)

    with pytest.raises(NotImplementedError, match="symbolic number of times"):
        mgfDerivative(n, gamma_prior, method="symbolic", t=None)


def test_refusing_a_symbolic_order_does_not_warn_first(gamma_prior):
    """A warning about the result would concern one the caller never receives."""
    n = sp.Symbol("n", positive=True, integer=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotImplementedError):
            mgfDerivative(n, gamma_prior, method="symbolic", t=None)


# ==========================================================================
# The joint predictive
# ==========================================================================


def test_symbolic_joint_predictive_accepts_an_array(gamma_prior, substituted_prior):
    """Checked against the numeric posterior of the same prior, which takes a
    different code path.
    """

    def posterior(prior, **kwargs):
        return MGFDerivative(
            prior, data=[1, 2, 3], likelihood="poisson", scale=1.0, **kwargs
        )

    joint_symbolic = posterior(substituted_prior, method="symbolic").post_predictive(
        [2.0, 3.0], individual=False
    )
    joint_numeric = posterior(gamma_prior).post_predictive([2.0, 3.0], individual=False)

    assert float(joint_symbolic) == pytest.approx(float(joint_numeric), rel=1e-10)


def test_an_evidence_that_the_free_hyperparameter_does_not_enter():
    """At ``b = 0`` the second derivative is 6, whatever `slope` is."""
    slope = param("slope")
    prior = MGFPrior(
        mgf_sym=(1 - t) ** -2 + slope * t**3, pdf_sym=theta * sp.exp(-theta)
    ).as_MGFPrior()
    post = MGFDerivative(prior, [2.0, 2.0], likelihood="laplace", mean=2.0)
    # Two Laplace observations give order 2: E[theta^2] of a Gamma(2, 1) prior.
    assert post.log_abs == pytest.approx(np.log(6.0), rel=1e-12)
