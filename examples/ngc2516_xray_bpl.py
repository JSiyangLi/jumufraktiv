"""
X-ray source intensities in NGC 2516 with a broken power-law population prior
=============================================================================

Astronomical background
-----------------------
NGC 2516 (the "Southern Beehive") is a young, nearby open cluster whose members
share a common origin and therefore broadly similar physical properties.  The
cluster was observed with the High Resolution Camera Imaging detector (HRC-I)
on board the Chandra X-ray Observatory under ObsID 27.  The observation
commenced on 15 February 2000 and has an exposure time of 5e4 s.  The detector
image has 17690 x 17690 pixels and is centred at Right Ascension 07:58:07.10
and Declination -60:45:36.00.  Because the Chandra point spread function (PSF)
broadens with angular distance from the telescope optical axis, a circular
source region that encloses 90 per cent of the PSF photons has a radius that
grows towards the edge of the field.  In this example the source regions are
built from the 1.5 keV PSF map at an encircled-counts fraction of 0.9, and the
X-ray-detected sample is the catalogue of 86 sources returned by CIAO's
wavelet detection algorithm wavdetect (wavelet radii 1, 2, 4, 8 and 16 pixels,
false-detection threshold 1e-6).  The optical catalogue of Jeffries et al.
(2001) supplies an independent, much deeper list of cluster members; following
the analysis of Wang, Kashyap, van Dyk and Zezas, the X-ray-detected sources
and the optical catalogue are treated as two separate populations.

A photon count observed in a source region is a mixture of photons emitted by
the putative source and photons from the diffuse X-ray background.  If source
regions overlap, a photon detected in the intersection cannot be assigned to
one particular source.  The source regions are therefore partitioned into
non-overlapping segments: a segment is either the isolated part of one source
region or the intersection of two or more source regions.  For every segment s
we observe the photon count Y_s, the average effective area e_s, the segment
area a_s (pixels), and the matrix r_{s,i} giving the expected fraction of
photons from source i that fall in segment s (the columns of r sum to 0.9, the
90 per cent encircled-energy fraction).  The values of e_s are the column of
xEroi.txt, whose unit is an open question; see the README beside the data.
The wavelet-detected sample has 84 isolated sources and one binary overlapping
pair, giving 87 segments.  The binary pair consists of two non-overlapping
segments and one shared segment.  For the background, a source-free region with
area A = 60568671.6486 pixels contains X = 633307 photons; its outer radius is
5036.1892 pixels.

Conditional on the source intensities theta_i and the local background
intensities xi_s, the segment counts are independent Poisson variables,

    Y_s | theta, xi  ~  Poisson( T * (sum_i r_{s,i} e_s theta_i + a_s xi_s) ),

where T = 5e4 s is the exposure time.  The local background intensities are
independent Gamma variables whose population distribution is the posterior of
a single global background intensity xi given X:

    xi_s  ~  Gamma(alpha_b, beta_b),
    alpha_b = 1e-6 + X,
    beta_b  = A * T * (1 + 1e-12).

Population prior on the source intensities
------------------------------------------
The individual source intensities theta_i are conditionally independent draws
from a common population distribution.  Rather than the Gamma or zero-inflated
Gamma population prior used in earlier analyses of these data, this example
uses a two-component broken power-law (double Pareto) population distribution,

    p(theta | gamma1, gamma2, g1, g2)
        = (gamma1 / g1) (theta / g1)^(-(gamma1 + 1)) 1{g1 <= theta < g2}
        + (g2 / g1)^(-gamma1) (gamma2 / g2)
          (theta / g2)^(-(gamma2 + 1)) 1{theta >= g2},

where g1 is the population minimum intensity, g2 is the breakpoint, and
gamma1 and gamma2 are the slopes below and above the break.  This is the
double-Pareto population model of Autenrieth (2023, PhD thesis, Chapter 4),
formulated as a mixture of a Pareto distribution truncated to [g1, g2) and an
untruncated Pareto distribution on [g2, infinity).  The hyperpriors follow
Table C.1 of the thesis:

    gamma1 ~ Gamma(shape = 2, rate = 1),
    gamma2 ~ Gamma(shape = 2, rate = 1),
    g1     ~ Gamma(shape = 1.05, rate = 5e6),
    g2 | g1 ~ truncated Normal(mean = max(lambda_hat),
                               sd   = (max(lambda_hat) - min(lambda_hat)) / 2,
                               lower = g1, upper = 1),

where lambda_hat are preliminary intensity estimates of the isolated sources,
obtained by subtracting the expected background count and dividing by the
source exposure.

Marginal likelihood
-------------------
Integrating out the latent intensities gives the marginal likelihood of the
observed counts.  For an isolated source i, with source exposure
c_i = r_i e_i T and background exposure d_i = a_i T, the Poisson likelihood
factorises into a convolution of the source-count distribution and the
background-count distribution:

    p(Y_i | gamma1, gamma2, g1, g2)
        = sum_{k=0}^{Y_i} S_k(c_i) B_{Y_i - k}(d_i),

    S_k(c) = c^k / k! * E[theta^k exp(-c theta)],
    B_m(d) = d^m / m! * E[xi^m exp(-d xi)].

The background factor is the negative-binomial mass

    B_m(d) = Gamma(alpha_b + m) / (Gamma(alpha_b) m!)
             * (beta_b / (beta_b + d))^alpha_b * (d / (beta_b + d))^m,

and the source factor is obtained from derivatives of the broken power-law
MGF.  With z1 = c g1 and z2 = c g2,

    D^k M(-c) = c^(-k) * {
        gamma1 z1^gamma1 [Gamma(k - gamma1, z1) - Gamma(k - gamma1, z2)]
        + gamma2 (g1 / g2)^gamma1 z2^gamma2 Gamma(k - gamma2, z2)
    },

so S_k(c) = c^k D^k M(-c) / k!.  The derivative is evaluated by
broken_power_law_log_mgf_derivative in
jumufraktiv/MGFdictionary/brokenPowerLawMGF.py.

For the binary overlapping pair, let c_u1, c_w1 be the exposure multipliers of
source 1 in its private segment u and in the shared segment w, and c_v2, c_w2
the corresponding multipliers of source 2 in v and w.  With
C1 = c_u1 + c_w1 and C2 = c_v2 + c_w2, the joint probability of counts
(Y_u, Y_v, Y_w) is the coefficient of Delta_u^{Y_u} Delta_v^{Y_v}
Delta_w^{Y_w} in the product of the five moment-generating functions expanded
about t = (-1, -1, -1):

    p(Y_u, Y_v, Y_w) = sum_{m=0}^{Y_u} sum_{p=0}^{Y_v}
        sum_{n=0}^{Y_w} sum_{q=0}^{Y_w - n}
        A_{m,n} B_{p,q} C^{(u)}_{Y_u - m} C^{(v)}_{Y_v - p}
        C^{(w)}_{Y_w - n - q},

    A_{m,n} = binom(m + n, m) (c_u1 / C1)^m (c_w1 / C1)^n S_{m+n}(C1),
    B_{p,q} = binom(p + q, p) (c_v2 / C2)^p (c_w2 / C2)^q S_{p+q}(C2),

and C^{(s)}_j = B_j(a_s T).  The four-fold sum is evaluated as a convolution
of three one-dimensional sequences.  The logarithm of the total likelihood is
the sum of the 84 isolated-source log likelihoods and the binary-pair log
likelihood.

Inference
---------
The four population parameters (gamma1, gamma2, g1, g2) are sampled with the
nested sampler dynesty, using the prior transform implied by the hyperpriors
above.  The script also illustrates the jumufraktiv interface: after sampling,
the broken power-law prior is built through the package registry at the
posterior median parameters and combined with the count of the brightest
isolated source.  That last step has no background term.  It takes all 684
photons in the region as source photons, although about 264 of them are
expected from the background, so its posterior overstates the intensity of the
source.

Figures
-------
The four Chandra panels show the binned HRC-I image of ObsID 27 with X-ray
detections in green, optical-catalogue sources in blue and the outer background
boundary in magenta; the zoomed-out field; the background region and excluded
sources; and the zoomed-in core of the field.

Running the script
------------------
From the repository root:

    pip install -e ".[examples]"
    python examples/ngc2516_xray_bpl.py
    python examples/ngc2516_xray_bpl.py --save-figures figures

The second form writes the figures to a directory instead of showing them.  A
run takes one to two minutes.
"""

import argparse
import math
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import gammaln, logsumexp

import jumufraktiv
from jumufraktiv import registry
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFdictionary import brokenPowerLawMGF as bpl
from jumufraktiv.MGFPrior_class import MGFPrior

DATA_DIR = Path(jumufraktiv.__file__).resolve().parent / "data" / "ngc2516"
BACKGROUND_FILE = DATA_DIR / "cbind_bkgd.txt"
PICTURE_DIR = DATA_DIR / "pictures"
EXPOSURE_TIME = 5.0e4
ENCIRCLED_FRACTION = 0.9
NLIVE = 150
DLOGZ = 1.0
RANDOM_SEED = 2516


def finish_figure(figure, name, save_dir=None):
    """Save a figure, or show it if no directory is given, and close it.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        The finished figure.
    name : str
        File name without extension.
    save_dir : str or pathlib.Path, optional
        Directory for the PNG file, created if needed. Without it the figure is
        shown, unless the backend cannot display one.
    """
    if save_dir is not None:
        path = Path(save_dir) / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)
        print(f"saved {path}")
    elif "agg" not in plt.get_backend().lower():
        plt.show()
    plt.close(figure)


def show_chandra_images(save_dir=None):
    """Draw the four Chandra panels.

    Parameters
    ----------
    save_dir : str or pathlib.Path, optional
        Passed to `finish_figure`.
    """
    panels = [
        (
            "NGC2516 before optical filter.png",
            "Chandra HRC-I, ObsID 27 (32x32 binned); off-axis < 16'",
        ),
        (
            "NGC2516 zoom out.png",
            "Zoomed out: modelled X-ray and optical source regions",
        ),
        ("phantom.png", "Background region and excluded sources"),
        ("NGC2516 zoom in.png", "Zoomed in near the optical axis"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, (name, title) in zip(axes.ravel(), panels, strict=True):
        ax.imshow(mpimg.imread(PICTURE_DIR / name))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    finish_figure(figure, "ngc2516_chandra", save_dir)


def read_background_info(path):
    """Read the count and the area of the background region.

    Parameters
    ----------
    path : str or pathlib.Path
        Text file with one ``Count:`` line and one ``Area:`` line.

    Returns
    -------
    tuple of float
        Photon count, and area in pixels.

    Raises
    ------
    ValueError
        If either line is missing.
    """
    background_count = None
    background_area = None
    for line in Path(path).read_text().splitlines():
        if "Count:" in line:
            background_count = float(line.split(":")[1].strip())
        if "Area:" in line:
            background_area = float(line.split(":")[1].strip())
    if background_count is None or background_area is None:
        raise ValueError(f"{path} must have a 'Count:' line and an 'Area:' line")
    return background_count, background_area


def read_segment_column(path):
    """Read the value column of a two-column ``index value`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        File whose first column counts the rows from 0.

    Returns
    -------
    numpy.ndarray, shape (n_rows,)
        The second column.

    Raises
    ------
    ValueError
        If the file does not have two columns or the first is not 0, 1, 2, ...
    """
    table = np.loadtxt(path, ndmin=2)
    if table.shape[1] != 2 or not np.array_equal(table[:, 0], np.arange(len(table))):
        raise ValueError(f"{path} must have two columns, the first counting from 0")
    return table[:, 1]


def load_xray_segments(data_dir=DATA_DIR, background_file=BACKGROUND_FILE):
    """Load the segment data and drop the row for the rest of the field.

    That row is the last one in ``xYroi.txt`` and the first one in
    ``xAroi.txt``, ``xEroi.txt`` and ``xRmat.txt``, so row ``s`` of the counts
    belongs to row ``s + 1`` of the other three files.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        Directory with the four segment files.
    background_file : str or pathlib.Path
        File read by `read_background_info`.

    Returns
    -------
    dict
        ``counts``, ``areas`` (pixels) and ``effective_areas``, each of shape
        (n_segments,); ``response``, shape (n_segments, n_sources);
        ``background_count`` and ``background_area`` (pixels).

    Raises
    ------
    ValueError
        If the files disagree in length, the row for the rest of the field is
        not where it is expected, an area or effective area is not positive, or
        a column of the response matrix does not sum to 0.9.
    """
    data_dir = Path(data_dir)
    counts = read_segment_column(data_dir / "xYroi.txt")
    areas = read_segment_column(data_dir / "xAroi.txt")
    exposures = read_segment_column(data_dir / "xEroi.txt")
    response = np.loadtxt(data_dir / "xRmat.txt", ndmin=2)
    background_count, background_area = read_background_info(background_file)

    n_rows = len(counts)
    if not len(areas) == len(exposures) == len(response) == n_rows:
        raise ValueError(
            "xYroi, xAroi, xEroi and xRmat must have the same number of rows, got "
            f"{n_rows}, {len(areas)}, {len(exposures)} and {len(response)}"
        )
    if counts.argmax() != n_rows - 1 or areas.argmax() != 0 or response[0].any():
        raise ValueError(
            "the rest of the field must be the last row of xYroi and the first "
            "row of xAroi, xEroi and xRmat"
        )
    if not (np.all(areas[1:] > 0.0) and np.all(exposures[1:] > 0.0)):
        raise ValueError("every segment needs a positive area and effective area")
    column_sums = response.sum(axis=0)
    if not np.allclose(column_sums, ENCIRCLED_FRACTION, rtol=0.0, atol=1.0e-5):
        raise ValueError(
            f"each column of xRmat must sum to {ENCIRCLED_FRACTION}, got values "
            f"from {column_sums.min()} to {column_sums.max()}"
        )
    return {
        "counts": counts[:-1],
        "areas": areas[1:],
        "effective_areas": exposures[1:],
        "response": response[1:, :],
        "background_count": background_count,
        "background_area": background_area,
    }


def split_segments(data):
    """Group the segments into isolated sources and overlapping pairs.

    Parameters
    ----------
    data : dict
        Output of `load_xray_segments`.

    Returns
    -------
    isolated : list of dict
        One entry per isolated source: ``source`` (column of the response
        matrix), ``y`` (count), ``area`` and ``c``, the source exposure
        ``r * e * T``.
    binary : list of dict
        One entry per overlapping pair. Suffixes ``u`` and ``v`` are the private
        segments of the first and second source, ``w`` the shared segment;
        ``cu1`` and ``cw1`` are the exposures of source 1 in u and w, ``cv2``
        and ``cw2`` those of source 2 in v and w.

    Raises
    ------
    NotImplementedError
        If a group is neither one source with one segment nor two sources with
        two private segments and one shared segment.
    """
    response = data["response"]
    counts = data["counts"]
    areas = data["areas"]
    effective_areas = data["effective_areas"]
    n_segments, n_sources = response.shape

    rows = []
    for index in range(n_segments):
        columns = np.flatnonzero(response[index] != 0.0)
        rows.append((columns, response[index, columns]))

    parent = list(range(n_sources))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for columns, _ in rows:
        for column in columns[1:]:
            union(int(columns[0]), int(column))

    groups = {}
    for index, (columns, _) in enumerate(rows):
        groups.setdefault(find(int(columns[0])), []).append(index)

    def exposure(r_value, segment_index):
        return float(r_value * effective_areas[segment_index] * EXPOSURE_TIME)

    isolated = []
    binary = []
    for segment_indices in groups.values():
        sources = sorted(
            {
                int(column)
                for segment_index in segment_indices
                for column in rows[segment_index][0]
            }
        )
        if len(sources) == 1 and len(segment_indices) == 1:
            segment_index = segment_indices[0]
            columns, r_values = rows[segment_index]
            isolated.append(
                {
                    "source": sources[0],
                    "y": float(counts[segment_index]),
                    "area": float(areas[segment_index]),
                    "c": exposure(r_values[0], segment_index),
                }
            )
        elif len(sources) == 2 and len(segment_indices) == 3:
            private = {}
            shared = None
            for segment_index in segment_indices:
                columns, r_values = rows[segment_index]
                source_set = {int(column) for column in columns}
                if len(source_set) == 2:
                    shared = (segment_index, columns, r_values)
                else:
                    source = int(columns[0])
                    private[source] = (segment_index, columns, r_values)

            def exposure_in(item, source):
                segment_index, columns, r_values = item
                position = list(columns).index(source)
                return exposure(r_values[position], segment_index)

            u = private[sources[0]]
            v = private[sources[1]]
            w = shared
            binary.append(
                {
                    "sources": sources,
                    "yu": float(counts[u[0]]),
                    "yv": float(counts[v[0]]),
                    "yw": float(counts[w[0]]),
                    "au": float(areas[u[0]]),
                    "av": float(areas[v[0]]),
                    "aw": float(areas[w[0]]),
                    "cu1": exposure_in(u, sources[0]),
                    "cw1": exposure_in(w, sources[0]),
                    "cv2": exposure_in(v, sources[1]),
                    "cw2": exposure_in(w, sources[1]),
                }
            )
        else:
            raise NotImplementedError(
                "This example handles isolated sources with one segment and "
                "pairs with two private segments and one shared segment."
            )
    return isolated, binary


def background_parameters(data):
    """Shape and rate of the Gamma distribution of the local backgrounds.

    Parameters
    ----------
    data : dict
        Output of `load_xray_segments`.

    Returns
    -------
    tuple of float
        ``alpha_b``, and ``beta_b`` in pixel seconds.
    """
    alpha_b = 1.0e-6 + data["background_count"]
    beta_b = data["background_area"] * EXPOSURE_TIME * (1.0 + 1.0e-12)
    return alpha_b, beta_b


def log_background_pmf(m, d, alpha_b, beta_b):
    """Log mass ``log B_m(d)`` of the background count.

    Parameters
    ----------
    m : array-like
        Background count.
    d : array-like
        Background exposure, in pixel seconds.
    alpha_b, beta_b : float
        Output of `background_parameters`.

    Returns
    -------
    numpy.ndarray
        Values with the broadcast shape of `m` and `d`.
    """
    m = np.asarray(m, dtype=float)
    d = np.asarray(d, dtype=float)
    return (
        gammaln(alpha_b + m)
        - gammaln(alpha_b)
        - gammaln(m + 1.0)
        + alpha_b * (np.log(beta_b) - np.log(beta_b + d))
        + m * (np.log(d) - np.log(beta_b + d))
    )


def log_source_pmf(k, c, parameters):
    """Log mass ``log S_k(c)`` of the source count, intensity integrated out.

    Parameters
    ----------
    k : array-like
        Source count.
    c : array-like
        Source exposure.
    parameters : sequence of float
        ``(gamma1, gamma2, g1, g2)``.

    Returns
    -------
    numpy.ndarray
        Values with the broadcast shape of `k` and `c`.
    """
    gamma1, gamma2, g1, g2 = parameters
    k = np.asarray(k, dtype=float)
    c = np.asarray(c, dtype=float)
    log_derivative = bpl.broken_power_law_log_mgf_derivative(
        k, -c, gamma1, gamma2, g1, g2
    )
    return log_derivative + k * np.log(c) - gammaln(k + 1.0)


def prepare_isolated(isolated, alpha_b, beta_b):
    """Lay out the convolution terms of all isolated sources in flat arrays.

    Parameters
    ----------
    isolated : list of dict
        Isolated sources from `split_segments`.
    alpha_b, beta_b : float
        Output of `background_parameters`.

    Returns
    -------
    dict
        ``counts`` and ``starts``, the number of terms of each source and the
        position of its first one; ``k``, ``c_rep`` and ``log_background``, the
        source count, source exposure and log background mass of each term.
    """
    y = np.array([source["y"] for source in isolated])
    c = np.array([source["c"] for source in isolated])
    d = np.array([source["area"] * EXPOSURE_TIME for source in isolated])
    counts = y.astype(int) + 1
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    k = np.arange(counts.sum(), dtype=float) - np.repeat(starts, counts)
    m = np.repeat(y, counts) - k
    return {
        "counts": counts,
        "starts": starts,
        "k": k,
        "c_rep": np.repeat(c, counts),
        "log_background": log_background_pmf(m, np.repeat(d, counts), alpha_b, beta_b),
    }


def log_likelihood_isolated(prepared, parameters):
    """Log likelihood of all isolated sources.

    Parameters
    ----------
    prepared : dict
        Output of `prepare_isolated`.
    parameters : sequence of float
        ``(gamma1, gamma2, g1, g2)``.

    Returns
    -------
    float
        Sum over the sources of ``log p(Y_i | parameters)``.
    """
    log_source = log_source_pmf(prepared["k"], prepared["c_rep"], parameters)
    terms = log_source + prepared["log_background"]
    counts = prepared["counts"]
    starts = prepared["starts"]
    maxima = np.maximum.reduceat(terms, starts)
    scaled = np.add.reduceat(np.exp(terms - np.repeat(maxima, counts)), starts)
    return float(np.sum(maxima + np.log(scaled)))


def log_split_table(y_private, y_shared, c_private, c_shared, parameters):
    """Log mass of one source's counts in its private and shared segments.

    Parameters
    ----------
    y_private, y_shared : int
        Largest count needed in each segment.
    c_private, c_shared : float
        Source exposure in each segment.
    parameters : sequence of float
        ``(gamma1, gamma2, g1, g2)``.

    Returns
    -------
    numpy.ndarray, shape (y_private + 1, y_shared + 1)
        ``log A_{m,n}`` for source 1, or ``log B_{p,q}`` for source 2.
    """
    c_total = c_private + c_shared
    totals = np.arange(y_private + y_shared + 1, dtype=float)
    log_source = log_source_pmf(totals, np.full_like(totals, c_total), parameters)
    m = np.arange(y_private + 1)[:, None]
    n = np.arange(y_shared + 1)[None, :]
    k = m + n
    return (
        gammaln(k + 1.0)
        - gammaln(m + 1.0)
        - gammaln(n + 1.0)
        + m * math.log(c_private / c_total)
        + n * math.log(c_shared / c_total)
        + log_source[k]
    )


def log_likelihood_binary(pair, parameters, alpha_b, beta_b):
    """Log likelihood of the three counts of an overlapping pair.

    Parameters
    ----------
    pair : dict
        One overlapping pair from `split_segments`.
    parameters : sequence of float
        ``(gamma1, gamma2, g1, g2)``.
    alpha_b, beta_b : float
        Output of `background_parameters`.

    Returns
    -------
    float
        ``log p(Y_u, Y_v, Y_w | parameters)``.
    """
    yu, yv, yw = int(pair["yu"]), int(pair["yv"]), int(pair["yw"])
    du = pair["au"] * EXPOSURE_TIME
    dv = pair["av"] * EXPOSURE_TIME
    dw = pair["aw"] * EXPOSURE_TIME

    log_a = log_split_table(yu, yw, pair["cu1"], pair["cw1"], parameters)
    log_b = log_split_table(yv, yw, pair["cv2"], pair["cw2"], parameters)
    log_bu = log_background_pmf(np.arange(yu + 1), du, alpha_b, beta_b)
    log_bv = log_background_pmf(np.arange(yv + 1), dv, alpha_b, beta_b)
    log_bw = log_background_pmf(np.arange(yw + 1), dw, alpha_b, beta_b)

    max_a = float(log_a.max())
    max_b = float(log_b.max())
    max_bu = float(log_bu.max())
    max_bv = float(log_bv.max())
    max_w = float(log_bw.max())
    x_linear = np.exp(log_a - max_a).T @ np.exp(log_bu[::-1] - max_bu)
    y_linear = np.exp(log_b - max_b).T @ np.exp(log_bv[::-1] - max_bv)
    if x_linear.max() > 0.0 and y_linear.max() > 0.0:
        with np.errstate(divide="ignore"):
            log_x = np.log(x_linear) + max_a + max_bu
            log_y = np.log(y_linear) + max_b + max_bv
            max_x = float(log_x.max())
            max_y = float(log_y.max())
            convolution = np.convolve(
                np.convolve(np.exp(log_x - max_x), np.exp(log_y - max_y)),
                np.exp(log_bw - max_w),
            )
            value = float(np.log(convolution[yw]) + max_x + max_y + max_w)
        # Every factor is scaled to at most 1, so what underflow removed from the
        # sum is of order exp(-700). It matters if the sum is itself that small.
        if value - (max_a + max_bu + max_b + max_bv + max_w) > -650.0:
            return value

    log_x = logsumexp(log_a + log_bu[::-1, None], axis=0)
    log_y = logsumexp(log_b + log_bv[::-1, None], axis=0)
    n_index = np.arange(yw + 1)[:, None]
    q_index = np.arange(yw + 1)[None, :]
    mask = (n_index + q_index) <= yw
    values = log_x[:, None] + log_y[None, :] + log_bw[yw - (n_index + q_index)]
    return float(logsumexp(values[mask]))


def build_log_likelihood(isolated, binary, data):
    """Build the log likelihood of the four population parameters.

    Parameters
    ----------
    isolated, binary : list of dict
        Output of `split_segments`.
    data : dict
        Output of `load_xray_segments`.

    Returns
    -------
    callable
        ``log_likelihood(parameters)`` for ``(gamma1, gamma2, g1, g2)``. It
        returns -1e300 outside ``gamma1, gamma2 > 0`` and ``0 < g1 < g2``, and
        raises ``RuntimeError`` if the value inside is not finite.
    """
    alpha_b, beta_b = background_parameters(data)
    prepared = prepare_isolated(isolated, alpha_b, beta_b)

    def log_likelihood(parameters):
        gamma1, gamma2, g1, g2 = parameters
        if not (gamma1 > 0.0 and gamma2 > 0.0 and 0.0 < g1 < g2):
            return -1.0e300
        value = log_likelihood_isolated(prepared, parameters)
        for pair in binary:
            value += log_likelihood_binary(pair, parameters, alpha_b, beta_b)
        # The likelihood is positive for every valid parameter.
        if not np.isfinite(value):
            raise RuntimeError(
                f"the log likelihood is {value} at gamma1={gamma1}, "
                f"gamma2={gamma2}, g1={g1}, g2={g2}; "
                "check broken_power_law_log_mgf_derivative at this point"
            )
        return float(value)

    return log_likelihood


def starting_intensities(isolated, data):
    """Background-subtracted intensity estimates of the isolated sources.

    Parameters
    ----------
    isolated : list of dict
        Isolated sources from `split_segments`.
    data : dict
        Output of `load_xray_segments`.

    Returns
    -------
    numpy.ndarray, shape (n_isolated,)
        Count minus expected background, divided by the source exposure;
        negative estimates are set to 0.
    """
    alpha_b, beta_b = background_parameters(data)
    background_mean = alpha_b / beta_b
    estimates = []
    for source in isolated:
        background = source["area"] * EXPOSURE_TIME * background_mean
        estimates.append(max((source["y"] - background) / source["c"], 0.0))
    return np.asarray(estimates)


def make_prior_transform(isolated, data):
    """Build the map from the unit cube to the four population parameters.

    Parameters
    ----------
    isolated : list of dict
        Isolated sources from `split_segments`.
    data : dict
        Output of `load_xray_segments`.

    Returns
    -------
    prior_transform : callable
        Maps four numbers in [0, 1] to ``(gamma1, gamma2, g1, g2)``.
    mean_g2, sd_g2 : float
        Location and scale of the truncated Normal prior on ``g2``.
    """
    estimates = starting_intensities(isolated, data)
    mean_g2 = float(np.max(estimates))
    sd_g2 = float((np.max(estimates) - np.min(estimates)) / 2.0)

    def prior_transform(unit):
        unit = np.clip(unit, 1.0e-12, 1.0 - 1.0e-12)
        gamma1 = stats.gamma.ppf(unit[0], a=2.0, scale=1.0)
        gamma2 = stats.gamma.ppf(unit[1], a=2.0, scale=1.0)
        g1 = stats.gamma.ppf(unit[2], a=1.05, scale=1.0 / 5.0e6)
        lower = (g1 - mean_g2) / sd_g2
        upper = (1.0 - mean_g2) / sd_g2
        if lower >= upper:
            lower = upper - 1.0e-12
        g2 = stats.truncnorm.ppf(unit[3], a=lower, b=upper, loc=mean_g2, scale=sd_g2)
        return np.array([gamma1, gamma2, g1, g2], dtype=float)

    return prior_transform, mean_g2, sd_g2


def posterior_summary(results, names):
    """Weighted summaries of a nested-sampling run.

    Parameters
    ----------
    results : dynesty.results.Results
        Results of the sampler.
    names : list of str
        Parameter names, one per column of the samples.

    Returns
    -------
    list of tuple
        ``(name, mean, sd, median, 2.5% quantile, 97.5% quantile)`` for each
        parameter.
    """
    log_weights = results.logwt - results.logz[-1]
    weights = np.exp(log_weights)
    samples = results.samples
    rows = []
    for index, name in enumerate(names):
        values = samples[:, index]
        order = np.argsort(values)
        sorted_values = values[order]
        cumulative = np.cumsum(weights[order])
        cumulative /= cumulative[-1]
        median = float(np.interp(0.5, cumulative, sorted_values))
        lower = float(np.interp(0.025, cumulative, sorted_values))
        upper = float(np.interp(0.975, cumulative, sorted_values))
        mean = float(np.sum(weights * values))
        sd = float(np.sqrt(np.sum(weights * (values - mean) ** 2)))
        rows.append((name, mean, sd, median, lower, upper))
    return rows


def plot_posterior(results, save_dir=None):
    """Draw the marginal posterior of each population parameter.

    Parameters
    ----------
    results : dynesty.results.Results
        Results of the sampler.
    save_dir : str or pathlib.Path, optional
        Passed to `finish_figure`.
    """
    weights = np.exp(results.logwt - results.logz[-1])
    samples = results.samples
    labels = [r"$\gamma_1$", r"$\gamma_2$", r"$\log_{10} g_1$", r"$\log_{10} g_2$"]
    transformed = samples.copy()
    transformed[:, 2] = np.log10(transformed[:, 2])
    transformed[:, 3] = np.log10(transformed[:, 3])
    figure, axes = plt.subplots(2, 2, figsize=(10, 8))
    for index, (ax, label) in enumerate(zip(axes.ravel(), labels, strict=True)):
        values = transformed[:, index]
        ax.hist(values, bins=40, weights=weights, density=True, alpha=0.75)
        ax.set_xlabel(label)
        ax.set_ylabel("posterior density")
    plt.tight_layout()
    finish_figure(figure, "ngc2516_population_posterior", save_dir)


def main(save_dir=None):
    """Run the whole example.

    Parameters
    ----------
    save_dir : str or pathlib.Path, optional
        Directory for the figures. Without it they are shown.
    """
    # Imported here so that the likelihood can be used without the sampler.
    import dynesty

    show_chandra_images(save_dir)
    data = load_xray_segments()
    isolated, binary = split_segments(data)
    log_likelihood = build_log_likelihood(isolated, binary, data)
    prior_transform, mean_g2, sd_g2 = make_prior_transform(isolated, data)

    print(f"segments: {len(data['counts'])}")
    print(f"isolated sources: {len(isolated)}")
    print(f"binary overlapping pairs: {len(binary)}")
    print(f"background counts: {data['background_count']:.0f}")
    print(f"background area: {data['background_area']:.4f} pixels")
    print(f"g2 prior mean: {mean_g2:.6e}, sd: {sd_g2:.6e}")

    sampler = dynesty.NestedSampler(
        log_likelihood,
        prior_transform,
        ndim=4,
        nlive=NLIVE,
        bound="multi",
        sample="unif",
        rstate=np.random.default_rng(RANDOM_SEED),
    )
    sampler.run_nested(dlogz=DLOGZ, print_progress=False)
    results = sampler.results

    names = ["gamma1", "gamma2", "g1", "g2"]
    print(f"log evidence: {results.logz[-1]:.4f} +/- {results.logzerr[-1]:.4f}")
    summary = posterior_summary(results, names)
    for name, mean, sd, median, lower, upper in summary:
        print(
            f"{name:7s} mean={mean:.6e} sd={sd:.6e} "
            f"median={median:.6e} 95% CI=[{lower:.6e}, {upper:.6e}]"
        )

    plot_posterior(results, save_dir)

    median_parameters = np.array([row[3] for row in summary])
    print("posterior median parameters:", median_parameters)

    registry.initialize()
    prior = MGFPrior.from_registry(
        "broken power law",
        params={
            "gamma1": median_parameters[0],
            "gamma2": median_parameters[1],
            "g1": median_parameters[2],
            "g2": median_parameters[3],
        },
    )
    source = max(isolated, key=lambda item: item["y"])
    scale = source["c"]
    posterior = MGFDerivative(
        prior,
        data=[source["y"]],
        likelihood="poisson",
        scale=scale,
        method="expectation",
    )
    background = source["area"] * data["background_count"] / data["background_area"]
    print(
        f"brightest isolated source: {source['y']:.0f} counts, about "
        f"{background:.0f} of them expected from the background"
    )
    print(
        "jumufraktiv log evidence with all of these counts taken as source "
        f"counts (no background term): {posterior.evidence():.6f}"
    )
    grid = np.linspace(
        0.5 * median_parameters[2],
        4.0 * source["y"] / scale,
        200,
    )
    density = posterior.post_density(grid, log=False)
    figure = plt.figure(figsize=(7, 4))
    plt.plot(grid, density)
    plt.xlabel(r"$\theta$")
    plt.ylabel("posterior density")
    plt.title(
        f"Brightest isolated source, all {source['y']:.0f} counts taken as source "
        "counts",
        fontsize=9,
    )
    plt.tight_layout()
    finish_figure(figure, "ngc2516_brightest_region_posterior", save_dir)
    predictive_grid = np.arange(0, 5)
    log_predictive = posterior.post_predictive(predictive_grid, log=True)
    print("posterior predictive log mass for new counts 0..4, on the same assumption:")
    print(np.asarray(log_predictive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NGC 2516 X-ray sources with a broken power-law prior."
    )
    parser.add_argument(
        "--save-figures",
        metavar="DIR",
        help="write the figures to DIR as PNG files instead of showing them",
    )
    main(save_dir=parser.parse_args().save_figures)
