"""Contract tests for the ``like_stats`` modules.

Every likelihood module exports the same three functions, and the aggregated
and per-element forms must agree. The mathematics is checked in
``test_likelihood_correctness.py``; this file checks what the entry points
accept, what they refuse, and the shape of what they return.
"""

import numpy as np
import pandas as pd
import pytest
from likelihood_reference import KNOWN, KNOWN_VECTORS

from jumufraktiv.MGFDerivative_class import LIKELIHOOD_REGISTRY

#: Positive data, valid for every likelihood in the registry.
DATA = [0.5, 1.0, 1.5]

#: Counts, for the one discrete likelihood.
COUNTS = [1, 2, 3]

#: The known-parameter kwargs each likelihood needs.
LIKELIHOOD_KWARGS = KNOWN

ALL_LIKELIHOODS = sorted(LIKELIHOOD_REGISTRY)


def _call(name, func):
    data = COUNTS if name == "poisson" else DATA
    return func(data, **LIKELIHOOD_KWARGS[name])


@pytest.mark.parametrize("name", ALL_LIKELIHOODS)
def test_registry_entry_is_a_ready_c_each_triple(name):
    entry = LIKELIHOOD_REGISTRY[name]

    assert len(entry) == 3
    assert all(callable(f) for f in entry)


@pytest.mark.parametrize("name", ALL_LIKELIHOODS)
def test_ready_returns_scalar_statistics(name):
    ready, _, _ = LIKELIHOOD_REGISTRY[name]
    stats = _call(name, ready)

    assert set(stats) == {"a", "b", "log_c"}
    for key, value in stats.items():
        assert np.isscalar(value) or np.ndim(value) == 0, f"{key} is not a scalar"
        assert np.isfinite(float(value)), f"{key} is not finite"


@pytest.mark.parametrize("name", ALL_LIKELIHOODS)
def test_each_returns_per_element_statistics(name):
    _, _, each = LIKELIHOOD_REGISTRY[name]
    stats = _call(name, each)
    n = len(COUNTS if name == "poisson" else DATA)

    assert set(stats) == {"a", "b", "log_c"}
    for key, value in stats.items():
        assert np.shape(np.asarray(value)) == (n,), f"{key} is not length-{n}"
        assert np.all(np.isfinite(value)), f"{key} is not finite"


@pytest.mark.parametrize("name", ALL_LIKELIHOODS)
def test_each_aggregates_to_ready(name):
    """The sufficient statistics are additive over independent observations.

    This is the invariant that lets ``post_predictive`` use the per-element
    form and ``evidence`` use the aggregated form and still agree.
    """
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    aggregated = _call(name, ready)
    per_element = _call(name, each)

    for key in ("a", "b", "log_c"):
        assert np.sum(per_element[key]) == pytest.approx(
            float(aggregated[key]), rel=1e-12
        ), f"sum of per-element {key} does not match the aggregate"


@pytest.mark.parametrize("name", ALL_LIKELIHOODS)
def test_empty_data_is_rejected(name):
    ready, _, _ = LIKELIHOOD_REGISTRY[name]

    with pytest.raises(ValueError):
        ready([], **LIKELIHOOD_KWARGS[name])


@pytest.mark.parametrize("name", ALL_LIKELIHOODS)
def test_accepts_list_array_and_series_alike(name):
    """The three accepted input containers must give identical statistics."""
    ready, _, _ = LIKELIHOOD_REGISTRY[name]
    data = COUNTS if name == "poisson" else DATA
    kwargs = LIKELIHOOD_KWARGS[name]

    from_list = ready(list(data), **kwargs)
    from_array = ready(np.asarray(data, dtype=float), **kwargs)
    from_series = ready(pd.Series(data, dtype=float), **kwargs)

    for key in ("a", "b", "log_c"):
        assert float(from_array[key]) == pytest.approx(float(from_list[key]))
        assert float(from_series[key]) == pytest.approx(float(from_list[key]))


# ==========================================================================
# Known parameters
# ==========================================================================
#: One case per known parameter, so dagum contributes two.
PARAMETERS = [
    (name, key) for name in ALL_LIKELIHOODS for key in LIKELIHOOD_KWARGS[name]
]


@pytest.mark.parametrize(("name", "key"), PARAMETERS)
@pytest.mark.parametrize(
    "scalar",
    [2, np.int64(2), np.float32(2.0), np.array(2.0), [2.0] * 3],
    ids=["int", "int64", "float32", "0-d array", "vector"],
)
def test_every_form_of_a_known_parameter_agrees(name, key, scalar):
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    data = [3, 4, 5]

    for func in (ready, each):
        expected = func(data, **{**LIKELIHOOD_KWARGS[name], key: 2.0})
        got = func(data, **{**LIKELIHOOD_KWARGS[name], key: scalar})
        for statistic in ("a", "b", "log_c"):
            np.testing.assert_array_equal(got[statistic], expected[statistic])


@pytest.mark.parametrize(("name", "key"), PARAMETERS)
@pytest.mark.parametrize("length", [1, 2, 4])
def test_a_known_parameter_of_the_wrong_length_is_refused(name, key, length):
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    wrong = {**LIKELIHOOD_KWARGS[name], key: [0.1] * length}

    for func in (ready, each):
        with pytest.raises(ValueError, match=f"{key} must have same length as data"):
            func(COUNTS, **wrong)


#: Known parameters that locate the data, so any real value is allowed.
LOCATIONS = {("laplace", "mean"), ("normal", "mean"), ("levy", "location")}


@pytest.mark.parametrize(("name", "key"), sorted(set(PARAMETERS) - LOCATIONS))
@pytest.mark.parametrize("bad", [0.0, -2.0, [0.1, 0.0, 0.1], [0.1, 0.1, -2.0]])
def test_a_non_positive_known_parameter_is_refused(name, key, bad):
    ready, _, each = LIKELIHOOD_REGISTRY[name]

    for func in (ready, each):
        with pytest.raises(ValueError, match=f"{key} values must be positive"):
            func(COUNTS, **{**LIKELIHOOD_KWARGS[name], key: bad})


# ==========================================================================
# The support of each likelihood
# ==========================================================================
#: Values outside the support, at the known parameters in `LIKELIHOOD_KWARGS`.
#: `None` marks a likelihood supported on the whole real line.
OUTSIDE_SUPPORT = {
    "poisson": [-1.0],
    "gamma": [0.0, -1.0],
    "inverse gamma": [0.0, -1.0],
    "laplace": None,
    "normal": None,
    "levy": [LIKELIHOOD_KWARGS["levy"]["location"], -1.0],
    "weibull": [0.0, -1.0],
    "burrxii": [0.0, -1.0],
    "pareto": [0.9 * LIKELIHOOD_KWARGS["pareto"]["scale"], 0.0, -1.0],
    "dagum": [0.0, -1.0],
    "gompertz": [0.0, -1.0],
    "rayleigh": [0.0, -1.0],
    "maxwell-boltzmann": [0.0, -1.0],
    "halfnormal": [-1.0],
}


@pytest.mark.parametrize("name", ALL_LIKELIHOODS)
def test_data_outside_the_support_are_refused(name):
    ready, _, each = LIKELIHOOD_REGISTRY[name]
    outside = OUTSIDE_SUPPORT[name]

    for func in (ready, each):
        if outside is None:
            func([1.0, -1.0], **LIKELIHOOD_KWARGS[name])
            continue
        for bad in outside:
            with pytest.raises(ValueError, match="data values must be"):
                func([1.0, bad], **LIKELIHOOD_KWARGS[name])


# ==========================================================================
# Conversion to real numbers
# ==========================================================================
@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.ma.masked_array([1.0, 2.0, 999.0], mask=[0, 0, 1]), "masked"),
        (np.array([1.0 + 2.0j, 2.0, 3.0]), "real numbers"),
        ([1.0 + 2.0j, 2.0, 3.0], "real numbers"),
        (pd.Series([1.0 + 2.0j, 2.0, 3.0]), "real numbers"),
        (np.array(["2020-01-01"] * 3, dtype="datetime64[D]"), "real numbers"),
        (pd.Series(pd.to_datetime(["2020-01-01"] * 3)), "real numbers"),
        ([pd.Timestamp("2020-01-01")] * 3, "real numbers"),
        (pd.DataFrame({"x": pd.to_timedelta([1, 2, 3], unit="s")}), "real numbers"),
        (np.array([np.datetime64("2020-01-01")] * 3, dtype=object), "real numbers"),
        ([[1.0, 2.0], [3.0]], "real numbers"),
        ([1, 2, 10**400], "real numbers"),
    ],
    ids=[
        "masked",
        "complex array",
        "complex list",
        "complex Series",
        "datetime64",
        "datetime Series",
        "Timestamp list",
        "timedelta DataFrame",
        "datetime objects",
        "ragged list",
        "integer beyond float64",
    ],
)
def test_input_that_is_not_real_valued_is_refused(values, message):
    """NumPy converts each of these to float, and the numbers mean nothing."""
    for name in ("normal", "poisson"):
        ready, _, each = LIKELIHOOD_REGISTRY[name]
        key = next(iter(LIKELIHOOD_KWARGS[name]))
        for func in (ready, each):
            with pytest.raises(ValueError, match=f"data .*{message}"):
                func(values, **LIKELIHOOD_KWARGS[name])
            with pytest.raises(ValueError, match=f"{key} .*{message}"):
                func(COUNTS, **{key: values})


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.ma.masked, "masked entries"),
        (2.0 + 1.0j, "real numbers"),
        (np.datetime64("2020-01-01"), "real numbers"),
    ],
)
def test_a_scalar_that_is_not_real_valued_is_refused(bad, message):
    ready, _, _ = LIKELIHOOD_REGISTRY["poisson"]

    with pytest.raises(ValueError, match=f"scale .*{message}"):
        ready(COUNTS, scale=bad)


@pytest.mark.parametrize(
    "values",
    [
        ["1", "2", "3"],
        np.array(["1", "2", "3"]),
        pd.Series(["1", "2", "3"]),
        np.ma.masked_array([1.0, 2.0, 3.0]),
        pd.Series([1, 2, 3], dtype="Int64"),
        pd.Series([1, 2, 3], index=["_mask", "a", "b"]),
    ],
    ids=["str list", "str array", "str Series", "nothing masked", "Int64", "_mask"],
)
def test_values_that_convert_exactly_are_read(values):
    ready, _, _ = LIKELIHOOD_REGISTRY["poisson"]

    assert ready(values, scale=2.5) == ready(COUNTS, scale=2.5)
    assert ready(COUNTS, scale=values) == ready(COUNTS, scale=[1.0, 2.0, 3.0])


@pytest.mark.parametrize("name", ALL_LIKELIHOODS)
def test_per_element_statistics_do_not_share_memory(name):
    """Changing a returned array must not change the caller's data."""
    _, _, each = LIKELIHOOD_REGISTRY[name]
    data = np.array([3.0, 4.0, 5.0])
    known = {key: np.array(value) for key, value in KNOWN_VECTORS[name].items()}

    stats = each(data, **known)

    arrays = [data, *known.values(), *stats.values()]
    for i, first in enumerate(arrays):
        assert not any(np.shares_memory(first, other) for other in arrays[i + 1 :])
