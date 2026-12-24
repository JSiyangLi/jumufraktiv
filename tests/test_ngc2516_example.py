"""The NGC 2516 example script: its data checks and its likelihood.

The reference likelihood integrates the Poisson probability over the source and
background intensities by Gauss-Legendre quadrature. The densities are written
out here and nothing in the reference comes from the package or the script.
"""

import importlib.util
import itertools
import pathlib
import shutil

import numpy as np
import pytest
from scipy import stats
from scipy.special import logsumexp

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "examples/ngc2516_xray_bpl.py"
EXPOSURE_TIME = 5.0e4
BACKGROUND_COUNT = 633307
BACKGROUND_AREA = 60568671.6486

#: ``(gamma1, gamma2, g1, g2)`` near the posterior of the example.
PARAMETERS = (0.9, 2.3, 3.0e-11, 7.0e-10)


@pytest.fixture(scope="module")
def example():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    spec = importlib.util.spec_from_file_location("ngc2516_xray_bpl", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def data(example):
    return example.load_xray_segments()


@pytest.fixture(scope="module")
def sources(example, data):
    return example.split_segments(data)


# ---------------------------------------------------------------------------
# Quadrature reference
# ---------------------------------------------------------------------------
def _nodes(edges, order=24):
    """Gauss-Legendre nodes and weights on consecutive panels."""
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.asarray(edges, dtype=float)
    half = np.diff(edges)[:, None] / 2.0
    middle = (edges[1:] + edges[:-1])[:, None] / 2.0
    return (middle + half * x).ravel(), (half * w).ravel()


def _intensity_nodes(c, y, parameters):
    """Nodes of theta, and log of weight times broken power-law density.

    ``c`` is the total exposure of the source and ``y`` the total count, which
    fix the region where the Poisson probability is not negligible.
    """
    gamma1, gamma2, g1, g2 = parameters
    top = max((y + 15.0 * np.sqrt(y) + 60.0) / c, g1 + 60.0 / c)
    ends = [g1, g2, top] if top > g2 else [g1, top]
    panels = [np.geomspace(a, b, 9) for a, b in itertools.pairwise(ends)]
    theta, weight = _nodes(np.unique(np.concatenate(panels)))
    log_density = np.where(
        theta < g2,
        np.log(gamma1 / g1) - (gamma1 + 1.0) * np.log(theta / g1),
        gamma1 * np.log(g1 / g2)
        + np.log(gamma2 / g2)
        - (gamma2 + 1.0) * np.log(theta / g2),
    )
    return theta, np.log(weight) + log_density


def _log_segment_probability(y, source_mean, area):
    """``log p(y)`` given the source mean, local background integrated out."""
    background = stats.gamma(
        1.0e-6 + BACKGROUND_COUNT, scale=1.0 / (BACKGROUND_AREA * EXPOSURE_TIME)
    )
    mean, sd = background.mean(), background.std()
    xi, weight = _nodes([mean - 9.0 * sd, mean, mean + 9.0 * sd], order=16)
    log_weight = np.log(weight) + background.logpdf(xi)
    log_weight -= logsumexp(log_weight)
    rate = np.asarray(source_mean)[..., None] + area * EXPOSURE_TIME * xi
    return logsumexp(stats.poisson.logpmf(y, rate) + log_weight, axis=-1)


def _reference_isolated(data, segment, parameters):
    y, area = data["counts"][segment], data["areas"][segment]
    c = data["response"][segment].sum() * data["effective_areas"][segment]
    c *= EXPOSURE_TIME
    theta, log_weight = _intensity_nodes(c, y, parameters)
    return logsumexp(_log_segment_probability(y, c * theta, area) + log_weight)


def _reference_pair(data, parameters):
    response = data["response"]
    (shared,) = np.flatnonzero(np.count_nonzero(response, axis=1) == 2)
    first, second = np.flatnonzero(response[shared])
    exposure = response * data["effective_areas"][:, None] * EXPOSURE_TIME
    counts, areas = data["counts"], data["areas"]

    halves = []
    for source in (first, second):
        rows = np.flatnonzero(response[:, source])
        (private,) = rows[rows != shared]
        theta, log_weight = _intensity_nodes(
            exposure[rows, source].sum(), counts[rows].sum(), parameters
        )
        log_private = _log_segment_probability(
            counts[private], exposure[private, source] * theta, areas[private]
        )
        halves.append((exposure[shared, source] * theta, log_weight + log_private))

    (mean1, log1), (mean2, log2) = halves
    log_shared = _log_segment_probability(
        counts[shared], mean1[:, None] + mean2[None, :], areas[shared]
    )
    return logsumexp(log1[:, None] + log2[None, :] + log_shared)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def test_the_shipped_data_has_the_documented_layout(data, sources):
    isolated, binary = sources

    assert data["response"].shape == (87, 86)
    assert {data[key].shape for key in ("counts", "areas", "effective_areas")} == {
        (87,)
    }
    assert (data["background_count"], data["background_area"]) == (
        BACKGROUND_COUNT,
        BACKGROUND_AREA,
    )
    assert len(isolated) == 84
    assert len(binary) == 1


def test_the_counts_and_the_areas_refer_to_the_same_segments(data):
    """With the rows one off, five counts are far below the background alone."""
    background = data["areas"] * BACKGROUND_COUNT / BACKGROUND_AREA

    assert np.min((data["counts"] - background) / np.sqrt(background)) > -3.0


def _roll_counts(folder):
    table = np.loadtxt(folder / "xYroi.txt")
    table[:, 1] = np.roll(table[:, 1], 1)
    np.savetxt(folder / "xYroi.txt", table)


def _drop_a_row(folder):
    np.savetxt(folder / "xAroi.txt", np.loadtxt(folder / "xAroi.txt")[:-1])


def _double_a_column(folder):
    response = np.loadtxt(folder / "xRmat.txt")
    response[:, 3] *= 2.0
    np.savetxt(folder / "xRmat.txt", response)


def _drop_the_index(folder):
    np.savetxt(folder / "xEroi.txt", np.loadtxt(folder / "xEroi.txt")[:, 1])


def _drop_the_background_area(folder):
    (folder / "cbind_bkgd.txt").write_text("# Count: 633307\n")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_roll_counts, "last row of xYroi"),
        (_drop_a_row, "same number of rows"),
        (_double_a_column, "must sum to 0.9"),
        (_drop_the_index, "two columns"),
        (_drop_the_background_area, "'Area:' line"),
    ],
)
def test_the_loader_refuses_damaged_data(example, tmp_path, damage, message):
    for path in example.DATA_DIR.glob("*.txt"):
        shutil.copy(path, tmp_path)
    damage(tmp_path)

    with pytest.raises(ValueError, match=message):
        example.load_xray_segments(tmp_path, tmp_path / "cbind_bkgd.txt")


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------
def test_the_isolated_source_likelihood_matches_quadrature(example, data, sources):
    isolated, _ = sources
    prepared = example.prepare_isolated(isolated, *example.background_parameters(data))
    alone = np.count_nonzero(data["response"], axis=0) == 1
    segments, _ = np.nonzero(data["response"][:, alone])
    assert len(segments) == 84

    reference = sum(_reference_isolated(data, s, PARAMETERS) for s in segments)

    value = example.log_likelihood_isolated(prepared, PARAMETERS)
    assert value == pytest.approx(reference, abs=1e-6)


@pytest.mark.parametrize(
    ("parameters", "tolerance"),
    [
        (PARAMETERS, 1e-8),
        # The product of the scaled factors loses digits to underflow here ...
        ((1.5, 2.2, 3.6e-8, 5.0e-8), 1e-6),
        # ... and is exactly zero here.
        ((0.8, 2.2, 1.5e-7, 2.0e-7), 1e-6),
    ],
)
def test_the_pair_likelihood_matches_quadrature(
    example, data, sources, parameters, tolerance
):
    _, (pair,) = sources

    value = example.log_likelihood_binary(
        pair, parameters, *example.background_parameters(data)
    )

    assert value == pytest.approx(_reference_pair(data, parameters), abs=tolerance)


def test_a_failed_evaluation_is_raised(example, data, sources, monkeypatch):
    log_likelihood = example.build_log_likelihood(*sources, data)
    monkeypatch.setattr(
        example.bpl,
        "broken_power_law_log_mgf_derivative",
        lambda order, *_: np.full(np.shape(order), np.nan),
    )

    with pytest.raises(RuntimeError, match="nan at gamma1"):
        log_likelihood(PARAMETERS)


def test_figures_can_be_saved(example, tmp_path):
    example.finish_figure(example.plt.figure(), "panel", tmp_path / "new")

    assert (tmp_path / "new" / "panel.png").stat().st_size > 0
    assert not example.plt.get_fignums()
