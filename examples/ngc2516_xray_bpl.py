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
we observe the photon count Y_s, the average effective area e_s (cm^2), the
segment area a_s (pixels), and the matrix r_{s,i} giving the expected fraction
of photons from source i that fall in segment s (the columns of r sum to 0.9,
the 90 per cent encircled-energy fraction).  The wavelet-detected sample has
84 isolated sources and one binary overlapping pair, giving 87 segments.  The
binary pair consists of two non-overlapping segments and one shared segment.
For the background, a source-free region with area A = 60568671.6486 pixels
contains X = 633307 photons; its outer radius is 5036.1892 pixels.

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

where lambda_hat are preliminary per-source intensity estimates obtained by
subtracting the expected background count and dividing by the source exposure.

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

so S_k(c) = c^k D^k M(-c) / k!.  The upper incomplete gamma functions are
evaluated with SciPy for positive orders and with a stable recurrence or
asymptotic expansion for negative orders.  This is the broken-power-law
analogue of the Gamma-prior Bell-polynomial computation in the R scripts.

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
of three one-dimensional sequences.  This is the broken-power-law counterpart
of the generalised-Leibniz coefficient computation in mgfDover.binary() in
the R code.  The logarithm of the total likelihood is the sum of the 84
isolated-source log likelihoods and the binary-pair log likelihood.

Inference
---------
The four population parameters (gamma1, gamma2, g1, g2) are sampled with the
nested sampler dynesty, using the prior transform implied by the hyperpriors
above.  The script also illustrates the jumufraktiv interface: after sampling,
the broken power-law prior is built through the package registry and used to
compute posterior quantities for an individual source.

Figures
-------
The four Chandra panels reproduce the layout of LSR.tex: the binned HRC-I
image of ObsID 27 with X-ray detections in green, optical-catalogue sources in
blue and the outer background boundary in magenta; the zoomed-out field; the
background region and excluded sources; and the zoomed-in core of the field.
"""

import math
from pathlib import Path

import dynesty
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import gammaln, logsumexp

from jumufraktiv import registry
from jumufraktiv.MGFDerivative_class import MGFDerivative
from jumufraktiv.MGFdictionary import brokenPowerLawMGF as bpl
from jumufraktiv.MGFPrior_class import MGFPrior

DATA_DIR = Path("/Users/jl1023/NGC2516/27/repro")
BACKGROUND_FILE = Path("/Users/jl1023/NGC2516/27/cochran/cbind_bkgd.txt")
PICTURE_DIR = Path(
    "/Users/jl1023/Library/CloudStorage/OneDrive-ImperialCollegeLondon/"
    "OneDrive-ImperialCollegeLondon (28-10-2026 14:50)/"
    "OneDrive-ImperialCollegeLondon/PhD/WorkBuddywork/analytical/PhD/"
    "pictures/CDFS"
)
EXPOSURE_TIME = 5.0e4
NLIVE = 150
DLOGZ = 1.0
RANDOM_SEED = 2516


def show_figures():
    if "agg" not in plt.get_backend().lower():
        plt.show()


def show_chandra_images():
    panels = [
        ("NGC2516 before optical filter.png",
         "Chandra HRC-I, ObsID 27 (32x32 binned); off-axis < 16'"),
        ("NGC2516 zoom out.png",
         "Zoomed out: modelled X-ray and optical source regions"),
        ("phantom.png",
         "Background region and excluded sources"),
        ("NGC2516 zoom in.png",
         "Zoomed in near the optical axis"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, (name, title) in zip(axes.ravel(), panels):
        image_path = PICTURE_DIR / name
        if image_path.exists():
            ax.imshow(mpimg.imread(image_path))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    show_figures()


def read_background_info(path):
    background_count = None
    background_area = None
    for line in Path(path).read_text().splitlines():
        if "Count:" in line:
            background_count = float(line.split(":")[1].strip())
        if "Area:" in line:
            background_area = float(line.split(":")[1].strip())
    return background_count, background_area


def load_xray_segments(data_dir=DATA_DIR, background_file=BACKGROUND_FILE):
    counts = np.loadtxt(Path(data_dir) / "xYroi.txt")[:, 1]
    areas = np.loadtxt(Path(data_dir) / "xAroi.txt")[:, 1]
    exposures = np.loadtxt(Path(data_dir) / "xEroi.txt")[:, 1]
    response = np.loadtxt(Path(data_dir) / "xRmat.txt")
    background_count, background_area = read_background_info(background_file)
    return {
        "counts": counts[:-1],
        "areas": areas[1:],
        "effective_areas": exposures[1:],
        "response": response[1:, :],
        "background_count": background_count,
        "background_area": background_area,
    }


def split_segments(data):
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
        if len(sources) == 1:
            segment_index = segment_indices[0]
            columns, r_values = rows[segment_index]
            isolated.append(
                {
                    "source": sources[0],
                    "y": float(counts[segment_index]),
                    "area": float(areas[segment_index]),
                    "effective_area": float(effective_areas[segment_index]),
                    "r": float(r_values[0]),
                }
            )
        elif len(sources) == 2:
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

            def r_for(item, source):
                _, columns, r_values = item
                position = list(columns).index(source)
                return float(r_values[position])

            u = private[sources[0]]
            v = private[sources[1]]
            w = shared
            binary.append(
                {
                    "sources": sources,
                    "yu": float(counts[u[0]]),
                    "yv": float(counts[v[0]]),
                    "yw": float(counts[w[0]]),
                    "eu": float(effective_areas[u[0]]),
                    "ev": float(effective_areas[v[0]]),
                    "ew": float(effective_areas[w[0]]),
                    "au": float(areas[u[0]]),
                    "av": float(areas[v[0]]),
                    "aw": float(areas[w[0]]),
                    "r1": r_for(u, sources[0]),
                    "r2": r_for(w, sources[0]),
                    "r3": r_for(v, sources[1]),
                    "r4": r_for(w, sources[1]),
                }
            )
        else:
            raise NotImplementedError(
                "This example handles isolated sources and binary overlaps only."
            )
    return isolated, binary


def background_parameters(data, exposure_time=EXPOSURE_TIME):
    alpha_b = 1.0e-6 + data["background_count"]
    beta_b = data["background_area"] * exposure_time * (1.0 + 1.0e-12)
    return alpha_b, beta_b


def log_background_pmf(m, d, alpha_b, beta_b):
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
    gamma1, gamma2, g1, g2 = parameters
    k = np.asarray(k, dtype=float)
    c = np.asarray(c, dtype=float)
    log_derivative = bpl.broken_power_law_log_mgf_derivative(
        k, -c, gamma1, gamma2, g1, g2
    )
    return log_derivative + k * np.log(c) - gammaln(k + 1.0)


def prepare_isolated(isolated, alpha_b, beta_b, exposure_time=EXPOSURE_TIME):
    y = np.array([source["y"] for source in isolated])
    c = np.array(
        [source["r"] * source["effective_area"] * exposure_time for source in isolated]
    )
    d = np.array([source["area"] * exposure_time for source in isolated])
    counts = y.astype(int) + 1
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    total = int(counts.sum())
    k = np.arange(total, dtype=float) - np.repeat(starts, counts)
    k = k.astype(float)
    c_rep = np.repeat(c, counts)
    d_rep = np.repeat(d, counts)
    y_rep = np.repeat(y.astype(int), counts)
    m = y_rep - k.astype(int)
    log_background = log_background_pmf(m, d_rep, alpha_b, beta_b)
    return {
        "counts": counts,
        "starts": starts,
        "k": k,
        "c_rep": c_rep,
        "log_c_rep": np.log(c_rep),
        "log_background": log_background,
        "y": y,
        "c": c,
        "d": d,
    }


def log_likelihood_isolated(prepared, parameters):
    gamma1, gamma2, g1, g2 = parameters
    log_derivative = bpl.broken_power_law_log_mgf_derivative(
        prepared["k"], -prepared["c_rep"], gamma1, gamma2, g1, g2
    )
    log_source = (
        log_derivative
        + prepared["k"] * prepared["log_c_rep"]
        - gammaln(prepared["k"] + 1.0)
    )
    terms = log_source + prepared["log_background"]
    counts = prepared["counts"]
    starts = prepared["starts"]
    maxima = np.maximum.reduceat(terms, starts)
    scaled = np.add.reduceat(
        np.exp(terms - np.repeat(maxima, counts)), starts
    )
    return float(np.sum(maxima + np.log(scaled)))


def log_likelihood_binary(pair, parameters, alpha_b, beta_b, exposure_time=EXPOSURE_TIME):
    gamma1, gamma2, g1, g2 = parameters
    yu, yv, yw = int(pair["yu"]), int(pair["yv"]), int(pair["yw"])
    cu1 = pair["r1"] * pair["eu"] * exposure_time
    cw1 = pair["r2"] * pair["ew"] * exposure_time
    cv2 = pair["r3"] * pair["ev"] * exposure_time
    cw2 = pair["r4"] * pair["ew"] * exposure_time
    c1 = cu1 + cw1
    c2 = cv2 + cw2
    du = pair["au"] * exposure_time
    dv = pair["av"] * exposure_time
    dw = pair["aw"] * exposure_time

    ks1 = np.arange(yu + yw + 1, dtype=float)
    log_s1 = bpl.broken_power_law_log_mgf_derivative(
        ks1, -np.full_like(ks1, c1), gamma1, gamma2, g1, g2
    ) + ks1 * math.log(c1) - gammaln(ks1 + 1.0)
    ks2 = np.arange(yv + yw + 1, dtype=float)
    log_s2 = bpl.broken_power_law_log_mgf_derivative(
        ks2, -np.full_like(ks2, c2), gamma1, gamma2, g1, g2
    ) + ks2 * math.log(c2) - gammaln(ks2 + 1.0)

    m = np.arange(yu + 1)[:, None]
    n = np.arange(yw + 1)[None, :]
    k = m + n
    log_a = (
        gammaln(k + 1.0)
        - gammaln(m + 1.0)
        - gammaln(n + 1.0)
        + m * math.log(cu1 / c1)
        + n * math.log(cw1 / c1)
        + log_s1[k]
    )
    p_index = np.arange(yv + 1)[:, None]
    q = np.arange(yw + 1)[None, :]
    k2 = p_index + q
    log_b = (
        gammaln(k2 + 1.0)
        - gammaln(p_index + 1.0)
        - gammaln(q + 1.0)
        + p_index * math.log(cv2 / c2)
        + q * math.log(cw2 / c2)
        + log_s2[k2]
    )

    log_bu = log_background_pmf(np.arange(yu + 1), du, alpha_b, beta_b)
    log_bv = log_background_pmf(np.arange(yv + 1), dv, alpha_b, beta_b)
    log_bw = log_background_pmf(np.arange(yw + 1), dw, alpha_b, beta_b)

    max_a = float(log_a.max())
    max_b = float(log_b.max())
    max_bu = float(log_bu.max())
    max_bv = float(log_bv.max())
    x_linear = np.exp(log_a - max_a).T @ np.exp(log_bu[::-1] - max_bu)
    y_linear = np.exp(log_b - max_b).T @ np.exp(log_bv[::-1] - max_bv)
    with np.errstate(divide="ignore"):
        log_x = np.log(x_linear) + max_a + max_bu
        log_y = np.log(y_linear) + max_b + max_bv

    max_x = float(log_x.max())
    max_y = float(log_y.max())
    max_w = float(log_bw.max())
    convolution = np.convolve(
        np.convolve(np.exp(log_x - max_x), np.exp(log_y - max_y)),
        np.exp(log_bw - max_w),
    )
    coefficient = convolution[yw]
    if coefficient > 0.0:
        return float(np.log(coefficient) + max_x + max_y + max_w)

    n_index = np.arange(yw + 1)[:, None]
    q_index = np.arange(yw + 1)[None, :]
    mask = (n_index + q_index) <= yw
    values = (
        log_x[:, None]
        + log_y[None, :]
        + log_bw[yw - (n_index + q_index)]
    )
    return float(logsumexp(values[mask]))


def build_log_likelihood(isolated, binary, data):
    alpha_b, beta_b = background_parameters(data)
    prepared = prepare_isolated(isolated, alpha_b, beta_b)

    def log_likelihood(parameters):
        gamma1, gamma2, g1, g2 = parameters
        if not (gamma1 > 0.0 and gamma2 > 0.0 and 0.0 < g1 < g2):
            return -1.0e300
        value = log_likelihood_isolated(prepared, parameters)
        for pair in binary:
            value += log_likelihood_binary(
                pair, parameters, alpha_b, beta_b
            )
        if not np.isfinite(value):
            return -1.0e300
        return float(value)

    return log_likelihood, prepared


def starting_intensities(isolated, data):
    alpha_b, beta_b = background_parameters(data)
    background_mean = alpha_b / beta_b
    estimates = []
    for source in isolated:
        exposure = source["r"] * source["effective_area"] * EXPOSURE_TIME
        background = source["area"] * EXPOSURE_TIME * background_mean
        estimates.append(max((source["y"] - background) / exposure, 0.0))
    return np.asarray(estimates)


def make_prior_transform(isolated, data):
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
        g2 = stats.truncnorm.ppf(
            unit[3], a=lower, b=upper, loc=mean_g2, scale=sd_g2
        )
        return np.array([gamma1, gamma2, g1, g2], dtype=float)

    return prior_transform, mean_g2, sd_g2


def posterior_summary(results, names):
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


def plot_posterior(results):
    weights = np.exp(results.logwt - results.logz[-1])
    samples = results.samples
    labels = [r"$\gamma_1$", r"$\gamma_2$", r"$\log_{10} g_1$", r"$\log_{10} g_2$"]
    transformed = samples.copy()
    transformed[:, 2] = np.log10(transformed[:, 2])
    transformed[:, 3] = np.log10(transformed[:, 3])
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for index, (ax, label) in enumerate(zip(axes.ravel(), labels)):
        values = transformed[:, index]
        ax.hist(values, bins=40, weights=weights, density=True, alpha=0.75)
        ax.set_xlabel(label)
        ax.set_ylabel("posterior density")
    plt.tight_layout()
    show_figures()


def main():
    show_chandra_images()
    data = load_xray_segments()
    isolated, binary = split_segments(data)
    log_likelihood, prepared = build_log_likelihood(isolated, binary, data)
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
    for name, mean, sd, median, lower, upper in posterior_summary(results, names):
        print(
            f"{name:7s} mean={mean:.6e} sd={sd:.6e} "
            f"median={median:.6e} 95% CI=[{lower:.6e}, {upper:.6e}]"
        )

    plot_posterior(results)

    weights = np.exp(results.logwt - results.logz[-1])
    median_parameters = np.array(
        [
            np.interp(
                0.5,
                np.cumsum(weights[np.argsort(results.samples[:, index])])
                / np.sum(weights),
                results.samples[np.argsort(results.samples[:, index]), index],
            )
            for index in range(4)
        ]
    )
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
    scale = source["r"] * source["effective_area"] * EXPOSURE_TIME
    posterior = MGFDerivative(
        prior,
        data=[source["y"]],
        likelihood="poisson",
        scale=scale,
        method="expectation",
    )
    print(
        "jumufraktiv log evidence for brightest isolated source "
        f"(source-only): {posterior.evidence():.6f}"
    )
    grid = np.linspace(
        0.5 * median_parameters[2],
        4.0 * source["y"] / scale,
        200,
    )
    density = posterior.post_density(grid, log=False)
    plt.figure(figsize=(7, 4))
    plt.plot(grid, density)
    plt.xlabel(r"$\theta$")
    plt.ylabel("posterior density")
    plt.tight_layout()
    show_figures()
    predictive_grid = np.arange(0, 5)
    log_predictive = posterior.post_predictive(predictive_grid, log=True)
    print("posterior predictive log mass for new counts 0..4:")
    print(np.asarray(log_predictive))


if __name__ == "__main__":
    main()
