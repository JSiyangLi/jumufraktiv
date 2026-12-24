"""Two-dimensional input must be rejected, by every entry point.

**These tests were written before the de-duplication in this same PR, so that
it could not change this behaviour invisibly.** The fourteen `like_stats`
modules carried a byte-identical `_extract_1d`, and folding those into one
shared helper necessarily makes their validation uniform. That is the point of
the refactor — but "uniform" could mean uniformly accepting or uniformly
rejecting, and with no test either outcome ships green.

What the entry points did before the shared helper landed, measured:

**`ready*`** aggregates over the sample, and ten of the fourteen rejected 2-D
input. The other four did not, and silently computed the wrong statistic:

===============  ==========================================================
likelihood       effect of passing [[1,2],[3,4]] instead of [1,2,3,4]
===============  ==========================================================
dagum            ``a`` 4.0 -> 2.0, the order of differentiation, halved
gamma            ``a`` 8.0 -> 4.0, same
inverse gamma    ``a`` 8.0 -> 4.0, same
poisson          ``b`` 4.0 -> 2.0, the evaluation point, halved
===============  ==========================================================

Halving `a` is not a small error. It is the order of the derivative, so the
package computed a different quantity entirely and reported it without comment.

**`each*`** returns per-observation statistics, and **none of the fourteen
rejected 2-D input**. Worse, all fourteen returned `a` and `b` with *mismatched
shapes* — thirteen gave `a` of shape (2,) beside `b` of shape (2, 2), and
poisson the mirror image. `post_predictive` consumes exactly these pairs.

Both are now fixed by construction rather than by agreement: the check lives
inside the one shared `_extract_1d`, which every entry point routes its data
through, so there is no longer a set of fourteen guards that could drift apart.
"""

import pytest
from likelihood_reference import KNOWN

from jumufraktiv.MGFDerivative_class import LIKELIHOOD_REGISTRY

FLAT = [1.0, 2.0, 3.0, 4.0]
NESTED = [[1.0, 2.0], [3.0, 4.0]]
COUNTS_FLAT = [1, 2, 3, 4]
COUNTS_NESTED = [[1, 2], [3, 4]]


def _data(name, nested):
    if name == "poisson":
        return COUNTS_NESTED if nested else COUNTS_FLAT
    return NESTED if nested else FLAT


# ==========================================================================
# ready*: aggregated statistics
# ==========================================================================
@pytest.mark.parametrize("name", sorted(KNOWN))
def test_ready_rejects_two_dimensional_data(name):
    """A 2-D sample is a caller error, not a shape to reinterpret."""
    ready, _, _ = LIKELIHOOD_REGISTRY[name]

    with pytest.raises(ValueError, match="1-dimensional"):
        ready(_data(name, nested=True), **KNOWN[name])


# ==========================================================================
# each*: per-observation statistics
# ==========================================================================
@pytest.mark.parametrize("name", sorted(KNOWN))
def test_each_rejects_two_dimensional_data(name):
    """Not one of the fourteen used to reject 2-D input; all fourteen now do."""
    _, _, each = LIKELIHOOD_REGISTRY[name]

    with pytest.raises(ValueError, match="1-dimensional"):
        each(_data(name, nested=True), **KNOWN[name])


# ==========================================================================
# The known parameters go through the same helper
# ==========================================================================
@pytest.mark.parametrize(
    ("name", "key"), [(n, k) for n in sorted(KNOWN) for k in KNOWN[n]]
)
def test_a_two_dimensional_known_parameter_is_rejected(name, key):
    """`_known_parameter` reads each of them, and dagum has two."""
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    bad = {**KNOWN[name], key: NESTED}

    for func in (ready, each):
        with pytest.raises(ValueError, match=f"{key} must be 1-dimensional"):
            func(_data(name, nested=False), **bad)


# ==========================================================================
# The de-duplication's own invariant
# ==========================================================================
def test_no_module_redefines_the_shared_helpers():
    """The fourteen copies must not come back.

    The helpers were byte-identical across all fourteen modules, which is how
    their validation managed to diverge in the first place: ten callers guarded
    dimensionality and four did not, and nothing made that visible. Keeping the
    definitions in one place is what makes the guard uniform by construction,
    so a module reintroducing its own copy is a regression rather than a style
    question.
    """
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "jumufraktiv" / "like_stats"
    offenders = []
    for path in sorted(root.glob("*.py")):
        if path.name == "_common.py":
            continue
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_extract_1d",
                "_is_1d_dataframe",
                "_as_float_array",
                "_sample",
                "_known_parameter",
                "_log1p_power",
                "_finite_statistics",
            ):
                offenders.append(f"{path.name}:{node.name}")

    assert offenders == [], f"helpers redefined locally: {offenders}"
