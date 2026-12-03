"""Render the video of tutorial 10 (notebooks/assets/dpgmm_sweeps.mp4) and the numbers behind its tables and figures (dpgmm_runs.json).

    python scripts/make_assets/make_dpgmm_videos.py                      # everything; or: make assets
    python scripts/make_assets/make_dpgmm_videos.py --only sampler       # only the video (about four minutes)
    python scripts/make_assets/make_dpgmm_videos.py --only runs          # only dpgmm_runs.json
    python scripts/make_assets/make_dpgmm_videos.py --preview 22 f.png   # draw the frame after 22 sweeps of the video

The tutorial only *loads* the finished files. Everything uses the four default blobs of ``notebooks/tutorial_data.py`` and the Gaussian mixture's
Gibbs mode (``GaussianMixture(n_components=None)``) with the explicit NIW prior that ``GaussianMixture.suggest_priors`` returns.

The setup does not assume the answer: the prior of ``suggest_priors`` for ten groups (a generous guess of the cluster scale, not the four blobs),
``init_k=1`` (the sampler starts from a single cluster and has to create the others), and ``weight_threshold`` at 5% of the points, so that
``n_components_`` and ``n_components_history_`` count the clusters that hold more than 5% of the points ("clusters"; the smaller ones that keep
appearing and disappearing are "tiny clusters").

* ``dpgmm_sweeps``: one run, one frame per sweep: the clusters with their 95% regions, the number of clusters per sweep, and the share of the
  sweeps so far that had each number of clusters, whose largest bar is the best number of clusters so far.
* ``dpgmm_runs.json``: runs from different starts, concentration parameters and seeds (``runs``), and runs with very restrictive and very loose
  priors (``priors``): how many clusters they find and where.

The sampler is recorded with the private ``GaussianMixture._gibbs_hook`` (it draws no random numbers, so a recorded run is the run that ``fit``
makes with the same seed; the script asserts that the final partitions agree).
"""
import argparse
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebooks"))  # tutorial_data
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # _video

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

import _video  # noqa: E402
from adjusted_rand import adjusted_rand  # noqa: E402  (a tiny local helper: scikit-learn is not needed to render the video)
from tgmm import GaussianMixture  # noqa: E402  (importing tgmm applies the plotting theme the tutorials use)
from tutorial_data import make_default_data  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)  # the sampler is a loop over tiny tensors: one thread is several times faster than all of them
torch.set_default_dtype(torch.float64)

SEED = 0
X, Y = make_default_data(SEED, device="cpu")
X = X.double()
XN = X.numpy()
PRIOR_K = 10  # the prior's cluster scale comes from a k-means partition into this many groups: a generous guess, not the number of blobs
PRIOR = GaussianMixture.suggest_priors(X, n_components=PRIOR_K, random_state=0)  # (mean, precision, covariance, degrees of freedom)
BIG = 0.05  # a cluster holds at least this fraction of the points; it is also the model's weight_threshold (as an expected count)
XLIM, YLIM = (-5.0, 6.0), (-5.0, 7.0)
VIDEO_RUN = dict(init_k=1, alpha=1.0, sweeps=100)  # the run behind dpgmm_sweeps
SWEEPS = 150  # sweeps of every run of the tables


def make_prior(lam=None, nu=None, scale=None):
    """The default prior (``suggest_priors``, ten groups) with some of its numbers changed.

    ``lam``: ``mean_precision_prior`` (how many points' worth of belief that a cluster mean is near the data mean); ``nu``:
    ``degrees_of_freedom_prior`` (how many points' worth of belief in the covariance guess); ``scale``: the covariance guess ``Psi0 / nu0``
    as a multiple of its default value. The default has ``lam=0.1``, ``nu=d + 2`` and ``scale=1``.
    """
    mu0, lam0, psi0, nu0 = PRIOR
    nu_new = nu0 if nu is None else nu
    guess = (psi0 / nu0) * (1.0 if scale is None else scale)
    return mu0, (lam0 if lam is None else lam), nu_new * guess, nu_new


def make_model(init_k, alpha, sweeps, seed=SEED, burn_in=0, prior=None):
    """The Gibbs-mode model of the tutorial: explicit NIW prior (the default one unless ``prior`` is given), float64, CPU, ``weight_threshold`` at 5%."""
    mu0, lam0, psi0, nu0 = PRIOR if prior is None else prior
    return GaussianMixture(n_components=None, max_components=None, init_k=init_k, alpha=alpha, max_iter=sweeps, burn_in=burn_in, random_state=seed,
                           device="cpu", weight_threshold=BIG * len(XN), mean_prior=mu0, mean_precision_prior=lam0, covariance_prior=psi0,
                           degrees_of_freedom_prior=nu0)


# ---------------------------------------------------------------------------------------------------------------------------------
# recording the sampler through the private hook
# ---------------------------------------------------------------------------------------------------------------------------------
def cluster_colour(cluster_id):
    """A colour per cluster id. Ids only ever grow (a cluster that dies keeps its id forever), so a cluster keeps its colour for its whole life;
    the golden-ratio step in hue keeps neighbouring ids apart."""
    import colorsys
    hue = 0.78 * ((cluster_id * 0.6180339887) % 1.0)  # red to violet: the figure style has no pink or magenta
    return colorsys.hsv_to_rgb(hue, 0.65 + 0.25 * ((cluster_id * 7) % 3) / 2, 0.75 + 0.2 * ((cluster_id * 5) % 2))


class Recorder:
    """The hook of one run: a snapshot of the state before the first sweep and after every sweep."""

    def __init__(self, model):
        self.model = model
        self.sweeps = []

    def __call__(self, event, **info):
        if event not in ("init", "sweep"):
            return
        stats = info["stats"]
        ids = sorted(stats)
        n_k = torch.stack([stats[c][0] for c in ids])
        sum_x = torch.stack([stats[c][1] for c in ids])
        stat2 = torch.stack([stats[c][2] for c in ids])
        means, covs = self.model._gibbs_final_point_estimate(n_k, sum_x, stat2)
        self.sweeps.append(dict(sweep=info.get("sweep", -1), ids=ids, n=n_k.numpy().astype(int), means=means.numpy().copy(), covs=covs.numpy().copy(),
                                z=info["z"].numpy().copy()))


def record_run(init_k, alpha, sweeps, seed=SEED):
    """Fit once with the hook attached and check that the recorded run is the run ``fit`` makes without it."""
    model = make_model(init_k, alpha, sweeps, seed=seed)
    rec = Recorder(model)
    model._gibbs_hook = rec
    model.fit(X)
    plain = make_model(init_k, alpha, sweeps, seed=seed)
    plain.fit(X)
    assert torch.equal(model.weights_, plain.weights_) and torch.equal(model.means_, plain.means_), "the hook changed the run"
    return rec.sweeps


# ---------------------------------------------------------------------------------------------------------------------------------
# the video
# ---------------------------------------------------------------------------------------------------------------------------------
def ellipse(ax, mean, cov, color, level=2.0, **kw):
    """The ``level``-sigma contour of a 2-D Gaussian."""
    vals, vecs = np.linalg.eigh(np.asarray(cov))
    vals = np.clip(vals, 1e-12, None)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse(mean, 2 * level * np.sqrt(vals[1]), 2 * level * np.sqrt(vals[0]), angle=angle, fill=False, edgecolor=color, **kw))


def draw_clusters(ax, snap, big=None):
    """The clusters: the points of every cluster with at least ``big`` points (default 5% of the data) in the cluster's colour, with its 2-sigma
    ellipse; the points of the tiny clusters are grey and have no ellipse."""
    big = BIG * len(XN) if big is None else big
    size = dict(zip(snap["ids"], snap["n"]))
    colours = np.array([cluster_colour(int(t)) if size[int(t)] >= big else (0.75, 0.75, 0.75) for t in snap["z"]])
    ax.scatter(XN[:, 0], XN[:, 1], s=2, c=colours, alpha=0.55, rasterized=True, linewidths=0)
    for t, n, m, c in zip(snap["ids"], snap["n"], snap["means"], snap["covs"]):
        if n >= big:
            ellipse(ax, m, c, cluster_colour(int(t)), linewidth=1.2)


def draw_sweeps_frame(t, sweeps, true_k=4):
    snap = sweeps[t]
    big = BIG * XN.shape[0]
    counts = [int((sn["n"] >= big).sum()) for sn in sweeps]  # the number of clusters after each sweep (index 0: the start)
    k_now = counts[t]
    s = "s" if k_now != 1 else ""
    fig = plt.figure(figsize=(11, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.62, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    draw_clusters(ax, snap, big=big)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title((f"after sweep {snap['sweep'] + 1}" if snap["sweep"] >= 0 else "the start, before any sweep") + f": {k_now} cluster{s} (grey: tiny clusters)")
    # the number of clusters, sweep by sweep
    ax_k = fig.add_subplot(gs[0, 1])
    ax_k.plot(range(t + 1), [len(sn["ids"]) for sn in sweeps[:t + 1]], color="#999999", linewidth=0.9, label="including tiny clusters")
    ax_k.plot(range(t + 1), counts[:t + 1], color="#d95f02", linewidth=2.2, label=f"clusters (more than {int(100 * BIG)}% of the points)")
    ax_k.axhline(true_k, color="black", linestyle="--", linewidth=0.8)
    ax_k.set_xlim(0, len(sweeps) - 1)
    ax_k.set_ylim(0, max(len(sn["ids"]) for sn in sweeps) + 6)
    ax_k.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax_k.set_xlabel("sweep")
    ax_k.set_ylabel("number of clusters")
    ax_k.set_title(f"{k_now} cluster{s} now (dashed: the {true_k} blobs)", fontsize=9)
    ax_k.legend(loc="upper right", fontsize=6.5)
    # the share of the sweeps so far with each number of clusters: the highest bar is the best number of clusters so far
    ax_h = fig.add_subplot(gs[1, 1])
    k_max = max(counts) + 1
    ks = np.arange(1, k_max + 1)
    seen = counts[1:t + 1]  # the sweeps so far (the start is not a sweep)
    if seen:
        share = np.array([sum(1 for k in seen if k == j) / len(seen) for j in ks])
        best = int(ks[int(np.argmax(share))])
        ax_h.bar(ks, share, color=["#d95f02" if j == best else "#bbbbbb" for j in ks])
        for j, v in zip(ks, share):
            if v > 0.03:
                ax_h.text(j, v + 0.02, f"{100 * v:.0f}%", ha="center", fontsize=7)
        ax_h.set_title(f"best number of clusters so far: {best} ({100 * share.max():.0f}% of the sweeps)", fontsize=9)
    else:
        ax_h.set_title("best number of clusters so far: no sweep yet", fontsize=9)
    ax_h.set_xlim(0.4, k_max + 0.6)
    ax_h.set_ylim(0, 1.12)
    ax_h.set_xticks(ks)
    ax_h.set_yticks([0, 0.5, 1.0])
    ax_h.set_yticklabels(["0", "50%", "100%"])
    ax_h.set_xlabel("number of clusters")
    ax_h.set_ylabel("share of the sweeps")
    fig.subplots_adjust(top=0.92, bottom=0.12, left=0.06, right=0.98)
    return fig


def video_job(_):
    torch.set_num_threads(1)
    return record_run(VIDEO_RUN["init_k"], VIDEO_RUN["alpha"], VIDEO_RUN["sweeps"])


def render_video(sweeps):
    frames = _video.pick_frames(len(sweeps) - 1, max_frames=50)
    counts = [int((sn["n"] >= BIG * XN.shape[0]).sum()) for sn in sweeps]
    _video.write_asset("dpgmm_sweeps", lambda t: draw_sweeps_frame(t, sweeps), frames,
                       info=dict(run=VIDEO_RUN, clusters=counts, tiny_included=[len(sn["ids"]) for sn in sweeps],
                                 best=max(set(counts[1:]), key=counts[1:].count), final_sizes=sorted(sweeps[-1]["n"].tolist(), reverse=True)))


def preview(sweep, path):
    sweeps = record_run(VIDEO_RUN["init_k"], VIDEO_RUN["alpha"], int(sweep))
    with plt.rc_context(_video.RC):  # the frames of a video are drawn with these settings
        draw_sweeps_frame(len(sweeps) - 1, sweeps).savefig(path, dpi=_video.DPI)
    print("wrote", path)


# ---------------------------------------------------------------------------------------------------------------------------------
# the numbers: runs from different starts, alphas, seeds and priors (in parallel, one thread each)
# ---------------------------------------------------------------------------------------------------------------------------------
RUN_JOBS = (  # (name, keyword arguments of run_job); every run has the default prior and weight_threshold at 5% of the points
    [(f"init{k}_alpha1", dict(init_k=k, alpha=1.0)) for k in (1, 2, 4, 10, 20)]
    + [(f"init1_alpha{a:g}", dict(init_k=1, alpha=a)) for a in (0.01, 0.1, 10.0)]
    + [(f"init1_alpha1_seed{sd}", dict(init_k=1, alpha=1.0, seed=sd)) for sd in (1, 2, 3, 4)]
    + [(f"init1_alpha0.1_seed{sd}", dict(init_k=1, alpha=0.1, seed=sd)) for sd in (1, 2, 3, 4)]
)
# very restrictive and very loose priors: name -> make_prior arguments (everything else default; one cluster to start, alpha = 1)
PRIOR_JOBS = {
    "restrictive_tiny": dict(nu=1000.0, scale=0.05),    # a strong belief that clusters are tiny: no new cluster can be born
    "restrictive_small": dict(nu=1000.0, scale=1.0),    # a strong belief in the (small) default covariance: every blob is cut into pieces
    "restrictive_mean": dict(lam=100.0),                # a strong belief that every cluster mean is the data mean
    "loose_covariance": dict(nu=1.2),                   # the weakest covariance prior that is allowed (nu0 must exceed d - 1 = 1)
    "extremely_loose_mean": dict(lam=1e-6),             # an almost flat prior on the cluster means
}


def run_job(job):
    """One fit of ``SWEEPS`` sweeps (``burn_in=0`` so that the history covers every sweep): the numbers the tutorial quotes."""
    name, kw = job
    torch.set_num_threads(1)
    kw = dict(kw)
    prior_args = kw.pop("prior", None)
    model = make_model(kw.pop("init_k"), kw.pop("alpha"), SWEEPS, seed=kw.pop("seed", SEED), prior=None if prior_args is None else make_prior(**prior_args))
    raw = []
    model._gibbs_hook = lambda event, **info: raw.append(len(info["stats"])) if event == "sweep" else None  # every cluster, however small
    start = time.time()
    model.fit(X)
    labels = model.predict(X).numpy()
    n = len(XN)
    sizes = (model.weights_.numpy() * n).round().astype(int)  # the sampler's own partition after the last sweep
    big = sizes >= BIG * n
    order = np.argsort(-sizes[big])
    return dict(name=name, init_k=model.init_k, alpha=model.alpha, sweeps=SWEEPS, seconds=time.time() - start, n_components=int(model.n_components_),
                cluster_sizes=sizes[big][order].tolist(), tiny_clusters=int((~big & (sizes > 0)).sum()),
                clusters=dict(means=model.means_.numpy()[big][order].tolist(), covs=model.covariances_.numpy()[big][order].tolist()),
                ari=adjusted_rand(Y.numpy(), labels), clusters_per_sweep=[int(k) for k in model.n_components_history_], raw_per_sweep=raw)


def em_reference():
    em = GaussianMixture(n_components=4, covariance_type="full", n_init=5, random_state=0, device="cpu").fit(X)
    labels = em.predict(X).numpy()
    return dict(ari=adjusted_rand(Y.numpy(), labels), sizes=np.sort(np.bincount(labels))[::-1].tolist())


def compute_runs(with_video=True):
    """Run every job (and, unless ``with_video`` is False, the recorded run of the video) in parallel."""
    import concurrent.futures as cf
    import multiprocessing as mp
    jobs = RUN_JOBS + [(f"prior_{name}", dict(init_k=1, alpha=1.0, prior=args)) for name, args in PRIOR_JOBS.items()]
    with cf.ProcessPoolExecutor(max_workers=min(len(jobs) + 1, 22), mp_context=mp.get_context("spawn")) as pool:
        video = pool.submit(video_job, None) if with_video else None
        futures = {name: pool.submit(run_job, (name, kw)) for name, kw in jobs}
        results = {name: f.result() for name, f in futures.items()}
        sweeps = video.result() if video is not None else None
    return results, sweeps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", nargs=2, metavar=("SWEEPS", "PNG"))
    parser.add_argument("--only", choices=("sampler", "runs"), help="redo one part: the video, or dpgmm_runs.json")
    args = parser.parse_args()
    if args.preview:
        return preview(*args.preview)
    if args.only == "sampler":  # the recorded run alone (about four minutes: it is fitted twice, with and without the hook)
        return render_video(video_job(None))
    results, sweeps = compute_runs(with_video=args.only != "runs")
    if sweeps is not None:
        render_video(sweeps)
    prior_names = {f"prior_{name}" for name in PRIOR_JOBS}
    out = dict(meta=dict(n=int(XN.shape[0]), sweeps=SWEEPS, big_fraction=BIG, prior_groups=PRIOR_K, video_run=VIDEO_RUN, true_sizes=np.bincount(Y.numpy()).tolist(),
                         default_prior=dict(mean_precision=float(PRIOR[1]), degrees_of_freedom=float(PRIOR[3]), covariance=np.asarray(PRIOR[2]).tolist()),
                         prior_jobs=PRIOR_JOBS),
               runs={k: v for k, v in results.items() if k not in prior_names}, priors={k: v for k, v in results.items() if k in prior_names}, em_k4=em_reference())
    (_video.ASSETS / "dpgmm_runs.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote dpgmm_runs.json")


if __name__ == "__main__":
    main()
