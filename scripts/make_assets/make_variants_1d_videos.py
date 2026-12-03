"""Render the EM-versus-variant videos of tutorial 08 (notebooks/assets/em_vs_<variant>.mp4).

    python scripts/make_assets/make_variants_1d_videos.py                          # all five videos; or: make assets
    python scripts/make_assets/make_variants_1d_videos.py --preview cem 5 f.png    # draw one frame of one video to look at it

The tutorial only *loads* the finished videos. Each one runs EM and one variant side by side on the 1-D example of tutorial 01 (three
Gaussians at -2, 2 and 6, ``notebooks/tutorial_data.py``) from exactly the same deliberately bad start: all three components close
together around 10, each with standard deviation 2.5 (CEM and gradient EM start instead from the k-means solution, the default start of
``GaussianMixture``: from the bad start they fail, which the tables of tutorial 08 show). The iterations are recorded one at a time with ``tgmm``'s own ``_e_step``,
``_c_step``, ``_s_step`` and ``_m_step_frozen``, in the order of the library's loops, so what the M-step is fed is recorded, not redrawn
afterwards. Before anything is drawn, the log-likelihood history of every recorded run is compared with
``GaussianMixture(...).fit(X).log_likelihood_history_`` (they must agree to 1e-5), and the numbers the tutorial quotes are written
to ``em_vs_<variant>.json``.

Each frame has, for EM (top row) and the variant (bottom row): the fit (histogram, true mixture, fitted components) and the
*responsibilities*. The bars of the second panel are the data histogram, each bin split by the fraction of its points that the M-step
receives for every component (EM: the mean soft responsibility, CEM: the share whose arg-max is k, SEM: the share of sampled labels,
DAEM: the tempered responsibility, SAEM: the running average of the sampled labels, gradient EM: the soft responsibility again), and the
black lines are the curves r_k(x) that the current parameters assign. The right column is the log-likelihood of both runs so far.
"""
import argparse
import pathlib
import sys
import warnings
from bisect import bisect_right

import numpy as np
import torch
from scipy.stats import norm

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebooks"))  # tutorial_data
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # _video

import matplotlib.pyplot as plt  # noqa: E402

import _video  # noqa: E402
from tgmm import GaussianMixture  # noqa: E402  (importing tgmm applies the plotting theme the tutorials use)
from tutorial_data import REAL_MEANS_1D, REAL_STDS_1D, SIZES_1D, default_1d_data, default_1d_start  # noqa: E402

warnings.filterwarnings("ignore")

# Everything runs in float64. In float32 the mean log-likelihood on a plateau changes by less than float32 can resolve, so a run that the
# library's stopping rule would end there (relative change below tol) looks converged; the recorded runs have no stopping rule and would
# disagree with GaussianMixture.fit. In float64 the two agree for the whole horizon.

COLORS = ["#e41a1c", "#377eb8", "#4daf4a"]  # one colour per component, the same in every panel
N_BINS = 52
HORIZON = {"cem": 150, "sem": 1000, "daem": 1500, "saem": 1500, "gradient": 400}  # iterations shown per video
START = {"cem": "kmeans", "gradient": "kmeans"}  # every other video starts from the introduction's bad start ("intro")
START_LABEL = {"intro": "bad start of the introduction", "kmeans": "k-means start"}
NEAR = 0.005  # "reaches the optimum": within this much of EM's final mean log-likelihood

DATA = default_1d_data()
X = torch.tensor(DATA, dtype=torch.float64).reshape(-1, 1)
X_RANGE = (float(np.floor(DATA.min())) - 1.0, float(np.ceil(DATA.max())) + 1.0)
GRID = np.linspace(*X_RANGE, 600)
EDGES = np.linspace(*X_RANGE, N_BINS + 1)
BIN = np.clip(np.digitize(DATA, EDGES) - 1, 0, N_BINS - 1)
TRUE_W = np.array(SIZES_1D) / sum(SIZES_1D)

VARIANTS = {  # name: (label, what the M-step is fed)
    "cem": ("CEM", "arg-max (one-hot)"),
    "sem": ("SEM", "one sampled label"),
    "daem": ("DAEM", "tempered by $\\beta$"),
    "saem": ("SAEM", "averaged sampled labels"),
    "gradient": ("Gradient EM", "soft (gradient step)"),
}
SEED = 0  # SEM and SAEM
DAEM_TEMPERATURE = (0.9, 30)
GRADIENT = dict(optimizer="adam", lr=0.05)
SAEM_BURN_IN = 500  # sweeps with step size 1 (the SEM chain), long enough for it to leave the plateau; then the step size decays


def saem_step_size(t):
    """Two-phase step size: 1 for the first SAEM_BURN_IN sweeps (SEM), then (t - SAEM_BURN_IN)^-0.7 (a finite number of steps of size 1 does not
    change the conditions sum(gamma) = infinity, sum(gamma^2) < infinity of Delyon et al., 1999)."""
    return 1.0 if t <= SAEM_BURN_IN else (t - SAEM_BURN_IN) ** -0.7


# ------------------------------------------------------------------------------------------------------------------ recording
class Run:
    """The recorded states ``{iteration: state}`` of one run and its log-likelihood trace ``ll[t]`` (mean log-likelihood after t updates)."""

    def __init__(self, states, ll):
        self.states, self.ll = states, np.asarray(ll, dtype=float)
        self._keys = sorted(states)

    def at(self, t):
        return self.states[self._keys[max(0, bisect_right(self._keys, t) - 1)]]

    @property
    def n_iterations(self):
        return len(self.ll) - 1


def new_model(start="intro", **kw):
    """A model holding the parameters of the start: the introduction's bad one (``'intro'``) or k-means with ``random_state=0`` (``'kmeans'``)."""
    if start == "intro":
        means, variances, weights = default_1d_start()
        gmm = GaussianMixture(n_features=1, n_components=3, covariance_type="full", init_means=torch.tensor(means, dtype=torch.float64),
                              init_covariances=torch.tensor(variances, dtype=torch.float64), init_weights=torch.tensor(weights, dtype=torch.float64),
                              device="cpu", **kw)
        seed = False
    else:
        gmm = GaussianMixture(n_features=1, n_components=3, covariance_type="full", init_means="kmeans", random_state=0, device="cpu", **kw)
        seed = True
    gmm.dtype = X.dtype  # fit() takes the dtype from the data; the recorder allocates the parameters itself
    gmm._allocate_parameters(X, set_random_state=seed)
    return gmm


def snapshot(gmm, fed, beta=1.0):
    """The parameters of ``gmm``, the mean log-likelihood they reach, and ``fed`` (n, K): what the next M-step is given."""
    _, lp = gmm._e_step(X)
    return dict(means=gmm.means_.squeeze(-1).numpy().copy(), stds=gmm.covariances_[:, 0, 0].sqrt().numpy().copy(), weights=gmm.weights_.numpy().copy(),
                ll=lp.mean().item(), beta=beta, fed=fed.numpy().copy())


def record_em(n, start="intro"):
    g = new_model(start)
    resp, _ = g._e_step(X)
    states = []
    for _ in range(n + 1):
        states.append(snapshot(g, resp))
        g._m_step(X, resp)
        resp, _ = g._e_step(X)
    return Run(dict(enumerate(states)), [s["ll"] for s in states])


def record_cem(n, start="intro"):
    g = new_model(start)
    resp, _ = g._e_step(X)
    states, hard = [], g._c_step(resp)
    for _ in range(n + 1):
        states.append(snapshot(g, hard))
        g._m_step(X, hard)
        resp, _ = g._e_step(X)
        new_hard = g._c_step(resp)
        if torch.equal(new_hard, hard):  # the partition has stopped changing: the parameters will not either
            states.append(snapshot(g, new_hard))
            break
        hard = new_hard
    return Run(dict(enumerate(states)), [s["ll"] for s in states])


def record_sem(n, seed=SEED):
    torch.manual_seed(seed)
    g = new_model()
    resp, lp = g._e_step(X)
    states = []
    for _ in range(n + 1):
        z = g._s_step(resp)
        empty = z.sum(dim=0) < 1
        if bool(empty.any()):  # the library re-seeds an emptied component; the run recorded here must do the same
            g._reseed_empty_components(X, lp, empty)
        states.append(snapshot(g, z))
        g._m_step(X, z)
        resp, lp = g._e_step(X)
    return Run(dict(enumerate(states)), [s["ll"] for s in states])


def record_daem(n, temperature=DAEM_TEMPERATURE):
    g = new_model(temperature=temperature)
    beta = g._beta_for_iteration(0)
    resp, lp = g._e_step(X, beta=beta)
    states, ll_tempered = [], []
    for t in range(n + 1):
        states.append(snapshot(g, resp, beta=beta))
        ll_tempered.append(lp.mean().item())  # what GaussianMixture(temperature=...).log_likelihood_history_ stores
        g._m_step(X, resp)
        beta = g._beta_for_iteration(t + 1)
        resp, lp = g._e_step(X, beta=beta)
    run = Run(dict(enumerate(states)), [s["ll"] for s in states])
    run.ll_library = np.array(ll_tempered)
    return run


def record_saem(n, seed=SEED, step_size=saem_step_size):
    torch.manual_seed(seed)
    g = new_model(algorithm="saem", step_size=step_size)
    gamma_fn = g._resolve_step_size_fn()
    resp, _ = g._e_step(X)
    states, running, zbar = [], None, None
    for t in range(n + 1):
        z = g._s_step(resp)
        stats = g._fit_stats(X, z)
        if running is None:
            running, zbar = stats, z.clone()
        else:
            gamma = gamma_fn(t)
            running = g._blend_stats(running, stats, gamma, X.shape[0], new_scale=1.0)
            zbar = (1.0 - gamma) * zbar + gamma * z  # n_k and sum_i z_ik x_i of the running statistics are those of this average
        states.append(snapshot(g, zbar))
        g._m_step_frozen(running)
        resp, _ = g._e_step(X)
    return Run(dict(enumerate(states)), [s["ll"] for s in states])


def library_model(max_iter, start="intro", **kw):
    opts = dict(n_features=1, n_components=3, covariance_type="full", device="cpu", max_iter=max_iter, tol=1e-30)  # tol must be positive; with 1e-30 a run stops only when the mean log-likelihood repeats exactly
    if start == "intro":
        means, variances, weights = default_1d_start()
        opts.update(init_means=torch.tensor(means, dtype=torch.float64), init_covariances=torch.tensor(variances, dtype=torch.float64),
                    init_weights=torch.tensor(weights, dtype=torch.float64))
    else:
        opts.update(init_means="kmeans", random_state=0)
    opts.update(kw)
    return GaussianMixture(**opts)


def record_gradient(frames, n, start="intro", **kw):
    """Gradient EM is recorded from the library's own fits: one with ``max_iter=t`` for every frame t, and one full run for the trace."""
    full = library_model(n, start, algorithm="gradient", **kw).fit(X)
    states = {}
    for t in frames:
        g = new_model(start) if t == 0 else library_model(t, start, algorithm="gradient", **kw).fit(X)
        resp, _ = g._e_step(X)
        states[t] = snapshot(g, resp)
    trace = full.log_likelihood_history_.numpy()
    for t, state in states.items():  # the frame fits are separate runs: they must lie on the trace of the full run
        if t < len(trace):
            assert abs(state["ll"] - trace[t]) < 1e-5, f"gradient EM: the fit with max_iter={t} is not on the full run ({state['ll']} vs {trace[t]})"
    return Run(states, trace)


def check_against_library(name, run, start="intro", **lib_kw):
    """The recorded log-likelihoods must be the ones ``GaussianMixture(...).fit`` reports: the video shows the library, not a look-alike."""
    lib = library_model(run.n_iterations, start, **lib_kw).fit(X).log_likelihood_history_.numpy()
    rec = getattr(run, "ll_library", run.ll)
    n = min(len(rec), len(lib))
    diff = float(np.abs(rec[:n] - lib[:n]).max())
    assert diff < 1e-5, f"{name}: the recorded run differs from GaussianMixture({lib_kw}) by {diff:.2e}"
    return diff


# ------------------------------------------------------------------------------------------------------------------ drawing
def responsibility_curves(state):
    """r_k(x) of the state's parameters on the grid (tempered with the state's beta, as the E-step that fed the M-step)."""
    log_p = np.stack([np.log(state["weights"][k] + 1e-20) + norm.logpdf(GRID, state["means"][k], state["stds"][k]) for k in range(3)], axis=1)
    log_p = state["beta"] * log_p
    log_p -= log_p.max(axis=1, keepdims=True)
    p = np.exp(log_p)
    return p / p.sum(axis=1, keepdims=True)


def draw_fit(ax, state):
    ax.hist(DATA, bins=EDGES, density=True, color="0.86", edgecolor="none")
    ax.plot(GRID, sum(TRUE_W[k] * norm.pdf(GRID, REAL_MEANS_1D[k], REAL_STDS_1D[k]) for k in range(3)), "k--", lw=0.8, label="true mixture")
    total = np.zeros_like(GRID)
    for k in range(3):
        comp = state["weights"][k] * norm.pdf(GRID, state["means"][k], state["stds"][k])
        total += comp
        ax.plot(GRID, comp, color=COLORS[k], lw=1.3)
    ax.plot(GRID, total, "k-", lw=0.9, label="fitted mixture")
    ax.set_xlim(*X_RANGE)
    ax.set_ylim(0, 0.3)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_title("fit", fontsize=9)


def draw_responsibilities(ax, state, what):
    counts = np.bincount(BIN, minlength=N_BINS).astype(float)
    sums = np.stack([np.bincount(BIN, weights=state["fed"][:, k], minlength=N_BINS) for k in range(3)], axis=1)
    frac = np.divide(sums, counts[:, None], out=np.zeros_like(sums), where=counts[:, None] > 0)
    centres, width = 0.5 * (EDGES[1:] + EDGES[:-1]), EDGES[1] - EDGES[0]
    bottom = np.zeros(N_BINS)
    for k in range(3):
        ax.bar(centres, frac[:, k], width=width, bottom=bottom, color=COLORS[k], alpha=0.55, linewidth=0)
        bottom += frac[:, k]
    r = responsibility_curves(state)
    for edge in np.cumsum(r, axis=1)[:, :2].T:
        ax.plot(GRID, edge, "k-", lw=0.8)
    ax.set_xlim(*X_RANGE)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_title(f"responsibilities: {what}", fontsize=9)
    ax.text(0.99, 0.03, "n$_k$ = " + " / ".join(f"{v:.0f}" for v in state["fed"].sum(axis=0)), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.8", alpha=0.9))


def make_draw(em, var, name, horizon, start):
    label, what = VARIANTS[name]
    rows = (("EM", em, "soft (E-step)"), (label, var, what))
    shown = np.concatenate([run.ll[1:] for _, run, _ in rows])
    hi = float(shown.max())
    lo = max(float(shown.min()), hi - 0.35)  # the first iterations of a slow run can start far below: the axis shows the last 0.35
    pad = 0.06 * (hi - lo + 1e-9)
    below = float(shown.min()) < lo

    def draw(t):
        fig = plt.figure(figsize=(11, 6.4))
        gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.8], hspace=0.4, wspace=0.28, left=0.055, right=0.985, top=0.9, bottom=0.085)
        for row, (rlabel, run, rwhat) in enumerate(rows):
            state = run.at(t)
            ax = fig.add_subplot(gs[row, 0])
            draw_fit(ax, state)
            ax.set_ylabel(rlabel, fontsize=10, fontweight="bold")
            if row == 0:
                ax.legend(loc="upper left", frameon=False)
            ax = fig.add_subplot(gs[row, 1])
            draw_responsibilities(ax, state, rwhat)
            if state["beta"] < 1.0:
                ax.text(0.01, 0.03, f"$\\beta$ = {state['beta']:.2f}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
        ax = fig.add_subplot(gs[:, 2])
        for (rlabel, run, _), color in zip(rows, ("#1f77b4", "#d95f02")):
            m = min(t, run.n_iterations)
            ax.plot(np.arange(1, m + 1), run.ll[1:m + 1], color=color, label=rlabel)
        ax.set_xscale("log")
        ax.set_xlim(1, horizon)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("iteration (log scale)")
        ax.set_ylabel("mean log-likelihood")
        ax.set_title("log-likelihood so far", fontsize=9)
        ax.legend(loc="lower right")
        if below:
            ax.text(0.04, 0.02, f"values down to {float(shown.min()):.1f}\nare below the axis", transform=ax.transAxes, fontsize=7, va="bottom", color="0.35")
        fig.suptitle(f"EM and {label} from the same start ({START_LABEL[start]}): iteration {t}", fontsize=11)
        return fig

    return draw


# ------------------------------------------------------------------------------------------------------------------ main
def record(name, frames, n, start):
    if name == "cem":
        run = record_cem(n, start)
        return run, check_against_library(name, run, start, algorithm="cem")
    if name == "sem":
        run = record_sem(n)
        return run, check_against_library(name, run, algorithm="sem", random_state=SEED)
    if name == "daem":
        run = record_daem(n)
        return run, check_against_library(name, run, temperature=DAEM_TEMPERATURE)
    if name == "saem":
        run = record_saem(n)
        return run, check_against_library(name, run, algorithm="saem", random_state=SEED, step_size=saem_step_size)
    return record_gradient(frames, n, start, **GRADIENT), 0.0  # frame states and trace come from the library's own fits (checked against each other)


def summary(run, target):
    """What the tutorial quotes: the final state and the first iteration whose mean log-likelihood is within NEAR of ``target`` (or null)."""
    last = run.at(run.n_iterations)
    reached = np.nonzero(run.ll >= target - NEAR)[0]
    return dict(iterations=run.n_iterations, ll=run.ll[-1], weights=last["weights"].tolist(), means=last["means"].tolist(), stds=last["stds"].tolist(),
                nk_fed_last=last["fed"].sum(axis=0).tolist(), nk_fed_first=run.at(0)["fed"].sum(axis=0).tolist(),
                first_iteration_near_optimum=int(reached[0]) if len(reached) else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", nargs=3, metavar=("VARIANT", "ITERATION", "PNG"))
    args = parser.parse_args()
    names = [args.preview[0]] if args.preview else list(VARIANTS)
    references = {}  # EM is deterministic: the EM run of any video is a prefix of the run from its start
    for start in sorted({START.get(name, "intro") for name in names} | {"intro"}):
        n = max([HORIZON[name] for name in names if START.get(name, "intro") == start] + [1500 if start == "intro" else 0])
        reference = record_em(n, start)
        lib_em = library_model(n, start).fit(X).log_likelihood_history_.numpy()  # the library stops at an exact fixed point
        em_diff = float(np.abs(reference.ll[:len(lib_em)] - lib_em[:len(reference.ll)]).max())
        assert em_diff < 1e-5, f"EM ({start}): the recorded run differs from GaussianMixture by {em_diff:.2e}"
        references[start] = (reference, em_diff)
    target = float(references["intro"][0].ll[-1])  # EM's optimum, the same from both starts
    for name in names:
        start, n = START.get(name, "intro"), HORIZON[name]
        reference, em_diff = references[start]
        frames = _video.pick_frames(n, max_frames=56)
        em = Run({t: reference.states[t] for t in range(n + 1)}, reference.ll[:n + 1])
        run, diff = record(name, frames, n, start)
        draw = make_draw(em, run, name, n, start)
        if args.preview:
            draw(int(args.preview[1])).savefig(args.preview[2], dpi=110)
            return
        info = dict(variant=name, start=start, horizon=n, optimum_ll=target, near=NEAR, em=summary(em, target), variant_run=summary(run, target),
                    max_ll_difference_to_library=diff, em_difference_to_library=em_diff)
        _video.write_asset(f"em_vs_{name}", draw, frames, info=info)


if __name__ == "__main__":
    main()
