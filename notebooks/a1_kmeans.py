# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "marimo",
#     "tgmm",
#     "torch; sys_platform != 'emscripten'",
#     "numpy",
#     "matplotlib",
#     "scipy",
# ]
#
# [tool.marimo.display]
# dataframes = "plain"
# ///

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    # docs: hide-cell
    import marimo as mo

    return (mo,)


@app.cell
def _():
    # docs: hide-cell
    import os as _os

    # TGMM_DOCS_FAST=1 (set by CI) shrinks the slow calls; the defaults below are the realistic local ones.
    FAST = _os.environ.get("TGMM_DOCS_FAST") == "1"
    N_SEEDS_KPP = 60 if FAST else 300  # independent seedings per method in the seeding experiments (seeding is cheap: no EM)
    N_SEEDS_KMEANS = 30 if FAST else 100  # independent Lloyd runs per start in the sensitivity experiment
    return N_SEEDS_KMEANS, N_SEEDS_KPP


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Appendix A1: k-means++ and k-means: Seeding and Lloyd's Algorithm

    `init_means='kpp'` and `init_means='kmeans'` (see [3. Initialization](03_initialization.ipynb)) both start from **k-means++ seeding**, and `'kmeans'` then polishes the seeds with **Lloyd's algorithm**. This tutorial builds both step by step on the four-blob data, with a video of each, checks that the step-by-step versions reproduce `GMMInitializer.kpp` and `GMMInitializer.kmeans` exactly, and explains why the squared distance is the right seeding weight and how k-means relates to a Gaussian mixture.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    The next cell imports what the notebook needs and fixes the random seeds. It expects `tgmm` to be importable: `pip install tgmm`, or `pip install -e .` from a clone of the repository. Opened with `marimo edit --sandbox`, the dependencies listed in the header of this file are installed automatically.
    """)
    return


@app.cell
def _():
    import warnings

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from matplotlib.colors import ListedColormap

    from tgmm import ClusteringMetrics, GaussianMixture, GMMInitializer, generate_gmm_data
    from tgmm.plotting import CATEGORICAL_PALETTE
    from tutorial_data import make_default_data

    warnings.filterwarnings('ignore')
    # --- figure style (see notebooks/README.md) ---
    DOCS_RC = {'figure.dpi': 100, 'figure.titlesize': 12, 'axes.titlesize': 10.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
               'legend.fontsize': 8, 'lines.linewidth': 1.4, 'lines.markersize': 5}
    plt.rcParams.update(DOCS_RC)
    SEED = 0
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return (
        CATEGORICAL_PALETTE,
        ClusteringMetrics,
        GMMInitializer,
        GaussianMixture,
        ListedColormap,
        SEED,
        device,
        generate_gmm_data,
        make_default_data,
        np,
        plt,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The data are the default four blobs of [1. Introduction](01_introduction.ipynb), and we use $k=4$: four centres to seed in Part 1, four clusters to find in Part 2.
    """)
    return


@app.cell
def _(SEED, make_default_data):
    X_tensor, y_tensor = make_default_data(SEED, device='cpu')  # on the CPU: the page then matches the pre-rendered videos on every machine (the draws differ between devices)
    X = X_tensor.cpu().numpy()
    K = 4
    return K, X, X_tensor, y_tensor


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1: k-means++ seeding
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The algorithm

    Seeding means picking $k$ of the data points as starting centres $c_1,\dots,c_k$. Write

    $$
    D(x)=\min_{l<i}\lVert x-c_l\rVert
    $$

    for the distance from a point $x$ to the **nearest centre chosen so far**. k-means++ (Arthur & Vassilvitskii, 2007) is:

    1. Choose $c_1$ **uniformly at random** from the $N$ data points.
    2. For $i=2,\dots,k$: draw the next centre $c_i$ from the data with probability
       $$
       P(x_j)=\frac{D(x_j)^2}{\sum_{m=1}^{N}D(x_m)^2}.
       $$

    That is all. A point that is already a centre has $D=0$, so it can never be chosen twice, and a point far from every centre is likely to be chosen. The probability is a *sample*, not an argmax, so every point that is not yet covered keeps a chance.

    The tgmm implementation (`GMMInitializer.kpp(data, k, random_state)`) does exactly this with a seeded `torch.Generator`: `torch.randint` for $c_1$ and `torch.multinomial` on the probabilities for each later centre. The function below does the same step by step and keeps the probabilities it used, so that we can look at them.
    """)
    return


@app.cell
def _(torch):
    def kpp_trace(data, k, seed, power=2.0):
        """k-means++ seeding, step by step: the chosen indices and, for every step, the distances D(x) and the sampling probabilities.

        ``power`` is the exponent in P(x) ~ D(x)**power: 2 is k-means++ (and mirrors ``GMMInitializer.kpp`` call for call), 0 is uniform
        sampling, ``float('inf')`` is farthest-first (always the point with the largest D, like ``GMMInitializer.maxdist``).
        """
        n = data.shape[0]
        gen = torch.Generator(device=data.device)
        gen.manual_seed(seed)
        idx = [int(torch.randint(0, n, (1,), device=data.device, generator=gen))]
        dist = [None]
        prob = [torch.full((n,), 1.0 / n, device=data.device)]  # step 1: every point has probability 1/N
        for _ in range(1, k):
            _d2 = torch.cdist(data, data[idx]).pow(2).min(dim=1)[0]
            if power == float('inf'):
                _p = torch.zeros_like(_d2)
                _sel = int(torch.argmax(_d2))
                _p[_sel] = 1.0
            else:
                _w = _d2 if power == 2 else _d2.pow(power / 2)
                _p = _w / _w.sum()
                _sel = int(torch.multinomial(_p, 1, generator=gen))
            idx.append(_sel)
            dist.append(_d2.sqrt())
            prob.append(_p)
        return {'idx': idx, 'dist': dist, 'prob': prob}

    return (kpp_trace,)


@app.cell
def _(GMMInitializer, K, X_tensor, kpp_trace, torch):
    _same = [torch.equal(X_tensor[kpp_trace(X_tensor, K, _s)['idx']], GMMInitializer.kpp(X_tensor, K, random_state=_s)) for _s in range(20)]
    print(f'step-by-step kpp_trace == GMMInitializer.kpp for seeds 0..19: {all(_same)}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The two agree centre for centre (the check above compares the 4 centres for 20 different seeds), so what follows is what `init_means='kpp'` really does.

    ### Step by step on the four blobs

    Each panel shows the situation **just before** the next centre is drawn: every point is coloured and sized by its sampling probability relative to the largest one, $P(x)/\max P$, the centres chosen so far are the red crosses, and the black ring marks the point that was then sampled. In step 1 all points are equally likely. From step 2 on, the points near a cross are almost impossible to draw and the points far from every cross are the likely ones.
    """)
    return


@app.cell
def _(np):
    def rel_weight(trace, i):
        """Sampling probability of step i relative to its maximum (for farthest-first, whose probability is one point, the distance)."""
        _p = trace['prob'][i].cpu().numpy()
        if i > 0 and _p.max() >= 1.0 - 1e-12:  # a one-hot probability (farthest-first): show D/max D instead
            _d = trace['dist'][i].cpu().numpy()
            return _d / _d.max()
        return _p / _p.max()

    def draw_step(ax, X, trace, i, show_pick=True):
        """The probability map of step i: points coloured and sized by P(x)/max P, the chosen centres (red crosses) and the sampled point (ring)."""
        _w = rel_weight(trace, i)
        _order = np.argsort(_w)
        _size = np.full(len(_w), 6.0) if i == 0 else 4 + 6 * _w  # the point size follows the probability, within the standard 4-10
        _sc = ax.scatter(X[_order, 0], X[_order, 1], c=_w[_order], s=_size[_order], cmap='viridis', vmin=0, vmax=1, alpha=0.6, linewidths=0)
        _chosen = trace['idx'][:i]
        if _chosen:
            ax.scatter(X[_chosen, 0], X[_chosen, 1], marker='x', s=30, c='red', linewidths=1.2, zorder=4)
        if show_pick:
            _p = trace['idx'][i]
            ax.scatter(X[_p, 0], X[_p, 1], s=90, facecolor='none', edgecolor='k', linewidth=1.2, zorder=5)
        ax.set_aspect('equal')
        return _sc

    return draw_step, rel_weight


@app.cell
def _(K, SEED, X_tensor, kpp_trace):
    kpp_run = kpp_trace(X_tensor, K, SEED)
    return (kpp_run,)


@app.cell
def _(K, X, draw_step, plt, kpp_run):
    _fig, _axs = plt.subplots(3, 2, figsize=(11, 13.5), sharex=True, sharey=True, layout='constrained')
    for _i in range(K):
        _sc = draw_step(_axs.flat[_i], X, kpp_run, _i)
        _axs.flat[_i].set_title('step 1: the first centre is uniform' if _i == 0 else f'step {_i + 1}: sample with $P(x)\\propto D(x)^2$')
    _ax = _axs.flat[K]
    _ax.scatter(X[:, 0], X[:, 1], s=4, color='0.65', alpha=0.5, linewidths=0)
    _ax.scatter(X[kpp_run['idx'], 0], X[kpp_run['idx'], 1], marker='x', s=30, c='red', linewidths=1.2, zorder=4)
    for _n, _p in enumerate(kpp_run['idx']):
        _ax.annotate(str(_n + 1), (X[_p, 0], X[_p, 1]), textcoords='offset points', xytext=(6, 5), weight='bold')
    _ax.set_aspect('equal')
    _ax.set_title(f'the {K} seeds (numbered in the order drawn)')
    _axs.flat[K + 1].axis('off')
    _fig.colorbar(_sc, ax=_axs, shrink=0.55, location='right', label='relative sampling probability  $P(x)/\\max P$')
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The same run as a video

    Press play, or drag the timeline to scrub through the steps. Each step has two frames: first the probability map, then the same map with the sampled point ringed. The right-hand plot sorts the points by their distance $D$ to the nearest centre and shows how much of the sampling probability the nearest $x\%$ of the points carry. A straight diagonal means uniform sampling; the $D^2$ weighting bends the curve down, so that the farthest points carry far more than their share.
    """)
    return


@app.cell
def _(mo):
    # docs: hide-cell
    import base64 as _base64
    import json as _json
    import pathlib as _pathlib

    _RAW = 'https://raw.githubusercontent.com/adriansousapoza/tgmm/main/notebooks/assets'
    _SCRIPT = 'https://github.com/adriansousapoza/tgmm/blob/main/scripts/make_assets/make_seeding_videos.py'

    def _local(name, ext):
        _nb = mo.notebook_dir()
        _p = None if _nb is None else _pathlib.Path(_nb) / 'assets' / f'{name}.{ext}'
        return _p if _p is not None and _p.is_file() else None

    def asset_info(name):
        """The numbers the asset script wrote next to ``<name>.mp4`` ({} if they are not available)."""
        _p = _local(name, 'json')
        return _json.loads(_p.read_text()) if _p is not None else {}

    def show_video(name):
        """Show the pre-rendered ``notebooks/assets/<name>.mp4`` (play, pause, drag the timeline); no autoplay.

        The file is embedded in the page, so the exported docs page is self-contained; if the asset folder is not next to the notebook
        (e.g. the notebook was opened on its own), the same file on GitHub is used instead.
        """
        _mp4, _jpg = _local(name, 'mp4'), _local(name, 'jpg')
        if _mp4 is not None:
            _src = 'data:video/mp4;base64,' + _base64.b64encode(_mp4.read_bytes()).decode()
            _poster = '' if _jpg is None else f' poster="data:image/jpeg;base64,{_base64.b64encode(_jpg.read_bytes()).decode()}"'
        else:
            _src, _poster = f'{_RAW}/{name}.mp4', f' poster="{_RAW}/{name}.jpg"'
        _video = mo.Html(f'<video controls loop muted playsinline preload="metadata"{_poster} style="width:100%;height:auto"><source src="{_src}" type="video/mp4"></video>')
        _note = mo.md(f'*This video was rendered once by [`make_seeding_videos.py`]({_SCRIPT}) (`make assets` regenerates it), so the notebook only has to load it.*')
        return mo.vstack([_video, _note])

    return asset_info, show_video


@app.cell
def _(GMMInitializer, K, SEED, X_tensor, torch):
    def potential(data, centres):
        """The k-means cost of a set of centres: the sum over all points of the squared distance to the nearest centre."""
        return float(torch.cdist(data, centres).pow(2).min(dim=1)[0].sum())

    phi_kmeans = potential(X_tensor, GMMInitializer.kmeans(X_tensor, K, random_state=SEED))  # the cost after Lloyd's algorithm (Part 2)
    return phi_kmeans, potential


@app.cell
def _(show_video):
    show_video('kmeans_pp')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why the *squared* distance?

    Sampling $c_i$ with probability proportional to $D(x)^p$ gives a family of seeding rules, and three of them are familiar:

    | exponent $p$ | rule | what it does |
    |---|---|---|
    | $0$ | **uniform** (`points`) | ignores the centres: two seeds often land in the same blob and a small blob is easily missed |
    | $2$ | **k-means++** (`kpp`) | far points are likely, near points are not, but every uncovered point keeps a chance |
    | $\infty$ | **farthest-first** (`maxdist`) | always the single farthest point: deterministic, and the farthest point is typically an outlier |

    The squared distance is not arbitrary. The quantity k-means minimises is the **cost** (or *potential*)

    $$
    \phi(C)=\sum_{j=1}^{N}\min_{c\in C}\lVert x_j-c\rVert^2 ,
    $$

    and weighting by $D^2$ means choosing a point with probability proportional to its *contribution to the current cost*. Arthur & Vassilvitskii (2007) prove that this makes the seeding already competitive with the best possible clustering: if $\phi_{\mathrm{opt}}$ is the cost of an optimal set of $k$ centres, then

    $$
    \mathbb{E}\big[\phi(C_{\text{k-means++}})\big]\;\le\;8\,(\ln k+2)\,\phi_{\mathrm{opt}} .
    $$

    Uniform seeding has no such guarantee: it can be arbitrarily far from optimal. The table below puts numbers on the three rules for the seeds drawn in step 3 of the run above (two centres chosen, the third is about to be drawn): how much of the sampling probability sits on the farthest 1% of the points.
    """)
    return


@app.cell
def _(mo, np, kpp_run):
    _d = kpp_run['dist'][2].cpu().numpy()  # distance to the nearest of the first two centres
    _top = np.argsort(_d)[-max(1, len(_d) // 100):]  # the farthest 1% of the points
    _rows = []
    for _name, _p in (('uniform', 0.0), ('$D$', 1.0), ('$D^2$ (k-means++)', 2.0), ('$D^4$', 4.0)):
        _w = _d ** _p if _p else np.ones_like(_d)
        _rows.append(f'| {_name} ({"p = " + format(_p, "g")}) | {_w[_top].sum() / _w.sum():.1%} |')
    _rows.append('| farthest-first ($p=\\infty$) | 100% (all of it, on one point) |')
    mo.md('| sampling probability $\\propto$ | share on the farthest 1% of the points |\n|---|---|\n' + '\n'.join(_rows))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The share grows steadily with $p$: from the $1\%$ that uniform sampling gives, through $D^2$, to all of it for farthest-first. $D^2$ is the middle way: it concentrates the draw on the uncovered region (which is what makes the seeding spread out) but never on one point alone, so a single outlier cannot take over.

    ### How good are the seeds?

    Two quick experiments, both cheap because seeding needs no EM. The **cost ratio** is $\phi$ of the seeds divided by the cost $\phi_{\text{k-means}}$ after running Lloyd's algorithm to convergence (1.0 would be a perfect seeding; a ratio near 1 means Lloyd has little left to do). The **one centre per blob** rate uses a clean dataset of four unit-variance blobs 8 apart: a seeding succeeds when the four seeds fall in four different blobs and each lies within distance 4 of its blob's centre (half the distance between neighbouring blobs), so a seed placed on an outlier does not count. The last column adds 1% uniform outliers to the same data.
    """)
    return


@app.cell
def _(GMMInitializer, K, N_SEEDS_KPP, X_tensor, device, generate_gmm_data, mo, np, phi_kmeans, potential, torch):
    def seed_centres(method, data, k, s):
        torch.manual_seed(s)
        if method == 'kpp':
            return GMMInitializer.kpp(data, k, random_state=s)
        return getattr(GMMInitializer, method)(data, k)

    _true = np.array([(0, 0), (8, 0), (0, 8), (8, 8)], float)
    X_clean, _ = generate_gmm_data([c for c in _true], [np.eye(2)] * 4, [300] * 4, device=device, random_state=1)
    _out = torch.tensor(np.random.default_rng(0).uniform(-12, 20, (12, 2)), dtype=X_clean.dtype, device=device)
    X_outl = torch.cat([X_clean, _out])
    _true_t = torch.tensor(_true, dtype=X_clean.dtype, device=device)

    def one_per_blob(data, method):
        _ok = 0
        for _s in range(N_SEEDS_KPP):
            _c = seed_centres(method, data, 4, _s)
            _d, _blob = torch.cdist(_c, _true_t).min(dim=1)  # each seed's distance to, and index of, its nearest true blob centre
            _ok += int(len(set(_blob.tolist())) == 4 and bool((_d < 4).all()))  # four different blobs, every seed inside its blob (< half the spacing)
        return _ok / N_SEEDS_KPP

    results = {}
    _rows = []
    for _method in ('points', 'random', 'kpp', 'maxdist'):
        _ratio = np.array([potential(X_tensor, seed_centres(_method, X_tensor, K, _s)) / phi_kmeans for _s in range(N_SEEDS_KPP)])
        results[_method] = (float(np.median(_ratio)), one_per_blob(X_clean, _method), one_per_blob(X_outl, _method))
        _rows.append(f'| `{_method}` | {results[_method][0]:.2f} | {results[_method][1]:.0%} | {results[_method][2]:.0%} |')
    mo.md(f'Median over {N_SEEDS_KPP} seedings per method:\n\n| `init_means=` | cost ratio $\\phi_{{seed}}/\\phi_{{k-means}}$ (default blobs) | one centre per blob (clean) | one centre per blob (+1% outliers) |\n|---|---|---|---|\n' + '\n'.join(_rows))
    return (results,)


@app.cell(hide_code=True)
def _(mo, results):
    mo.md(rf"""
    Reading the table:

    - **Cost ratio.** `kpp` seeds cost about {results['kpp'][0]:.1f} times the converged k-means cost, against {results['points'][0]:.1f} for uniformly chosen data points and {results['random'][0]:.1f} for `random`, which draws its centres from a Gaussian fitted to the whole dataset and so ignores the clusters. `maxdist` ({results['maxdist'][0]:.1f}) is high on these overlapping blobs because it reaches for the extreme points.
    - **One centre per blob, clean data.** Farthest-first finds all four blobs in {results['maxdist'][1]:.0%} of the runs, k-means++ in {results['kpp'][1]:.0%}, uniform points in {results['points'][1]:.0%}: when the clusters are compact and well separated, being deterministic about the farthest point pays off.
    - **With 1% outliers.** The picture reverses: farthest-first drops to {results['maxdist'][2]:.0%} (it spends its centres on the outliers) while k-means++ keeps {results['kpp'][2]:.0%}, because the outliers are only a tiny share of the total $D^2$ mass.

    That robustness is why `kpp` (and `kmeans`, which starts from it) is the default choice and `maxdist` is reserved for clean, well-separated data.

    ### Practical notes

    - **Cost.** Each step computes the distances from all $N$ points to the new centre, so seeding costs $O(Nkd)$: the same as *one* iteration of Lloyd's algorithm. It is inherently sequential (the probabilities of step $i$ depend on the centre drawn in step $i-1$). For very large data a parallel variant, k-means$\parallel$ (Bahmani et al., 2012), draws several centres per round.
    - **Greedy k-means++.** The common refinement (used by scikit-learn) draws a few candidates per step and keeps the one that lowers the cost most. It is not in `GMMInitializer`; `n_init` restarts play a similar role.
    - **Seeding is not the end.** The seeds are data points, not cluster means. `init_means='kmeans'` therefore polishes them with Lloyd's algorithm (Part 2 below), and EM then refines everything including weights and covariances.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2: k-means (Lloyd's algorithm)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The algorithm

    k-means looks for $k$ centres $\mu_1,\dots,\mu_k$ and an assignment $c_j\in\{1,\dots,k\}$ of every point to a centre that make the **within-cluster sum of squares** (the *inertia*) as small as possible:

    $$
    J(\mu, c)=\sum_{j=1}^{N}\lVert x_j-\mu_{c_j}\rVert^2 .
    $$

    Minimising $J$ over both at once is hard, but each half is easy when the other is fixed. **Lloyd's algorithm** (1957, published 1982) alternates the two:

    1. **Assignment step.** With the centres fixed, give every point to its nearest centre:
       $$
       c_j=\arg\min_{i}\lVert x_j-\mu_i\rVert^2 .
       $$
    2. **Update step.** With the assignments fixed, move every centre to the mean of its cluster $C_i=\{j: c_j=i\}$:
       $$
       \mu_i=\frac{1}{|C_i|}\sum_{j\in C_i}x_j .
       $$

    **Why $J$ can only go down.** The assignment step picks, for every point separately, the centre that makes its term smallest, so it cannot increase $J$. The update step cannot increase $J$ either: for a cluster with mean $\bar x$ and any centre $\mu$,
    $$
    \sum_{j\in C}\lVert x_j-\mu\rVert^2=\sum_{j\in C}\lVert x_j-\bar x\rVert^2+|C|\,\lVert\bar x-\mu\rVert^2 ,
    $$
    which is smallest exactly at $\mu=\bar x$. There are finitely many ways to partition $N$ points, and $J$ strictly decreases unless the partition stays the same, so the algorithm reaches a fixed point after finitely many iterations. The fixed point is a **local** minimum of $J$, not necessarily the global one, which is why the starting centres matter. Each iteration costs $O(Nkd)$.

    ### What tgmm does at the edges

    `GMMInitializer.kmeans(data, k, max_iter, atol, random_state)`:

    - **Start.** The centres start from k-means++ seeding, `GMMInitializer.kpp(data, k, random_state)` (Part 1 above).
    - **Empty clusters.** If a cluster loses all its points it has no mean (0/0). tgmm re-seeds it at the data point that is farthest from its own assigned centre, the usual remedy.
    - **Stopping rule.** It stops when `torch.allclose(old_centres, new_centres, atol=atol)` holds (`atol` $=10^{-4}$ by default, together with PyTorch's default relative tolerance $10^{-5}$), or after `max_iter` iterations, and it returns the **old** centres of that last iteration (they differ from the new ones by less than the tolerance).

    The function below does exactly this, step by step, and keeps what each iteration did.
    """)
    return


@app.cell
def _(torch):
    def lloyd_trace(data, init, max_iter=1000, atol=1e-4):
        """Lloyd's algorithm from the centres ``init``, keeping every iteration; mirrors ``GMMInitializer.kmeans`` (which starts from kpp seeding).

        Per iteration t it records the centres at the start of the iteration (``centroids[t]``), the assignment of the points to them
        (``labels[t]``), the inertia of that assignment (``inertia[t]``) and the centres after the update step (``updated[t]``).
        ``final`` are the centres the library returns.
        """
        _c = init.clone()
        _k = _c.shape[0]
        _cents, _labs, _J, _upd = [], [], [], []
        for _ in range(max_iter):
            _dist = torch.cdist(data, _c)
            _lab = _dist.argmin(dim=1)
            _cents.append(_c.cpu().numpy())
            _labs.append(_lab.cpu().numpy())
            _J.append(float(_dist.min(dim=1)[0].pow(2).sum()))
            _means, _empty = [], []
            for _i in range(_k):
                _member = _lab == _i
                if bool(_member.any()):
                    _means.append(data[_member].mean(dim=0))
                else:
                    _means.append(None)
                    _empty.append(_i)
            if _empty:  # re-seed each empty cluster at the points farthest from their assigned centre
                _assigned = _dist[torch.arange(data.shape[0], device=data.device), _lab]
                _order = torch.argsort(_assigned, descending=True)
                for _n, _i in enumerate(_empty):
                    _means[_i] = data[_order[_n % data.shape[0]]].clone()
            _new = torch.stack(_means)
            _upd.append(_new.cpu().numpy())
            if torch.allclose(_c, _new, atol=atol):
                break
            _c = _new
        return {'centroids': _cents, 'labels': _labs, 'inertia': _J, 'updated': _upd, 'final': _c}

    return (lloyd_trace,)


@app.cell
def _(GMMInitializer, K, X_tensor, lloyd_trace, torch):
    _same = [torch.equal(lloyd_trace(X_tensor, GMMInitializer.kpp(X_tensor, K, random_state=_s))['final'], GMMInitializer.kmeans(X_tensor, K, random_state=_s)) for _s in range(20)]
    print(f'step-by-step lloyd_trace == GMMInitializer.kmeans for seeds 0..19: {all(_same)}')
    return


@app.cell
def _(GMMInitializer, K, SEED, X_tensor, lloyd_trace, np):
    lloyd_run = lloyd_trace(X_tensor, GMMInitializer.kpp(X_tensor, K, random_state=SEED))
    n_iter = len(lloyd_run['inertia'])
    _drops = np.diff(lloyd_run['inertia'])
    print(f'{n_iter} iterations; inertia {lloyd_run["inertia"][0]:,.0f} -> {lloyd_run["inertia"][-1]:,.0f}; largest increase between iterations: {max(0.0, _drops.max()):.2e} (never goes up)')
    return n_iter, lloyd_run


@app.cell(hide_code=True)
def _(mo, n_iter, lloyd_run):
    mo.md(rf"""
    The two lines above say what to expect: the step-by-step version returns the same centres as the library for 20 different seeds, and on the default seed the algorithm stops after {n_iter} iterations with the inertia falling from {lloyd_run['inertia'][0]:,.0f} (the k-means++ seeds, each point assigned to its nearest seed) to {lloyd_run['inertia'][-1]:,.0f}. It never rises.

    ### Iteration by iteration

    Every picture shows the state at the **start** of an iteration. The shaded regions are the **Voronoi cells** of the current centres (the set of locations nearer to one centre than to any other, which is exactly the assignment step applied to every possible point), the points are coloured by the cluster they belong to, the black hexagons are the current centres and the arrows show where the update step is about to move them. The thin lines are the paths the centres have taken so far.
    """)
    return


@app.cell
def _(CATEGORICAL_PALETTE, ListedColormap, X, np, plt):
    PALETTE = list(CATEGORICAL_PALETTE)
    _pad = 0.6
    XLIM = (X[:, 0].min() - _pad, X[:, 0].max() + _pad)
    YLIM = (X[:, 1].min() - _pad, X[:, 1].max() + _pad)
    _gx, _gy = np.meshgrid(np.linspace(*XLIM, 240), np.linspace(*YLIM, 240))
    GRID = np.stack([_gx.ravel(), _gy.ravel()], axis=1)
    GRID_SHAPE = _gx.shape

    def draw_lloyd(ax, trace, t, show_arrows=True):
        """The state at the start of iteration t: Voronoi cells, points coloured by cluster, centres, update arrows and centre paths."""
        _c = trace['centroids'][t]
        _k = _c.shape[0]
        _cells = np.argmin(((GRID[:, None, :] - _c[None]) ** 2).sum(-1), axis=1).reshape(GRID_SHAPE)
        ax.contourf(np.linspace(*XLIM, GRID_SHAPE[1]), np.linspace(*YLIM, GRID_SHAPE[0]), _cells, levels=np.arange(_k + 1) - 0.5, colors=[PALETTE[_i % len(PALETTE)] for _i in range(_k)], alpha=0.16)
        _lab = trace['labels'][t]
        ax.scatter(X[:, 0], X[:, 1], s=4, c=[PALETTE[_i % len(PALETTE)] for _i in _lab], alpha=0.5, linewidths=0)
        _path = np.stack(trace['centroids'][:t + 1])  # (t+1, k, d)
        for _i in range(_k):
            ax.plot(_path[:, _i, 0], _path[:, _i, 1], color=PALETTE[_i % len(PALETTE)], lw=1.0, alpha=0.9)  # thin
        ax.scatter(_c[:, 0], _c[:, 1], marker='h', s=25, c='black', zorder=5)  # centres look the same in every tutorial: black hexagons
        if show_arrows:
            _u = trace['updated'][t]
            for _i in range(_k):
                if np.linalg.norm(_u[_i] - _c[_i]) > 1e-3:
                    ax.annotate('', xy=_u[_i], xytext=_c[_i], arrowprops={'arrowstyle': '->', 'color': 'k', 'lw': 1.0}, zorder=6)
        ax.set_xlim(XLIM)
        ax.set_ylim(YLIM)
        ax.set_aspect('equal')

    def draw_inertia(ax, trace, t):
        """The inertia of every iteration (grey) and the part reached so far (black), with the current iteration marked."""
        _J = np.array(trace['inertia'])
        ax.plot(np.arange(len(_J)), _J, color='0.8', lw=1)
        ax.plot(np.arange(t + 1), _J[:t + 1], color='k', lw=1.4, marker='o', ms=3)
        ax.scatter([t], [_J[t]], marker='8', color='orange', edgecolor='white', s=30, zorder=5)  # the current iteration: orange octagon
        ax.set_xlabel('iteration')
        ax.set_ylabel('inertia $J$')
        ax.set_title('the objective, never increasing')
        ax.set_xlim(-0.5, len(_J) - 0.5)

    return PALETTE, draw_inertia, draw_lloyd


@app.cell
def _(draw_inertia, draw_lloyd, n_iter, np, plt, lloyd_run):
    _shown = sorted(set(int(_t) for _t in np.clip([0, 1, 2, 4, n_iter - 1], 0, n_iter - 1)))
    _fig, _axs = plt.subplots(3, 2, figsize=(11, 13.5), layout='constrained')
    for _ax, _t in zip(_axs.ravel(), _shown):
        draw_lloyd(_ax, lloyd_run, _t)
        _ax.set_title(f'iteration {_t}' + (' (the k-means++ seeds)' if _t == 0 else ' (converged)' if _t == n_iter - 1 else ''))
    for _ax in _axs.ravel()[len(_shown):-1]:
        _ax.axis('off')
    draw_inertia(_axs.ravel()[-1], lloyd_run, n_iter - 1)
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The same run as a video

    Press play, or drag the timeline to scrub through the iterations. The left plot is the state at the start of each iteration (as above); the right plot is the inertia, which falls fast at first and then flattens out as the centres settle.
    """)
    return


@app.cell
def _(show_video):
    show_video('kmeans')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### k-means and the Gaussian mixture

    k-means is the **hard-assignment limit** of EM for a Gaussian mixture. Take a mixture with equal weights $\pi_k=1/k$ and the same spherical covariance $\Sigma_k=\sigma^2I$ for every component. The E-step responsibilities are

    $$
    r_{ik}=\frac{\exp\!\big(-\lVert x_i-\mu_k\rVert^2/2\sigma^2\big)}{\sum_l\exp\!\big(-\lVert x_i-\mu_l\rVert^2/2\sigma^2\big)} ,
    $$

    and as $\sigma\to0$ they become $0/1$: $r_{ik}\to1$ for the nearest centre and $0$ for all others. That is the assignment step. The M-step mean $\mu_k=\sum_ir_{ik}x_i/\sum_ir_{ik}$ then becomes the plain mean of the cluster, which is the update step. So Lloyd's algorithm is EM with soft assignments replaced by hard ones and with the covariances frozen to $\sigma^2I$. Allowing every cluster its own covariance while keeping the hard assignments gives **Classification EM** ([7. Classification EM (CEM)](08_cem_stochastic_em.ipynb)); keeping soft assignments gives the full GMM.

    That relationship explains both why k-means is a good initialiser and why it is not a good model:

    - **A good initialiser.** Its centres are cheap to compute, sit inside the clusters and are already a fixed point of a hard version of EM, which is close to where EM wants to go.
    - **A biased model.** Because every cluster is judged by the Euclidean distance to its centre, k-means implicitly assumes round clusters of similar size. Its cells are the convex Voronoi regions above, with straight boundaries halfway between centres. An elongated or tilted cluster, like the thin diagonal blob here, cannot be represented by one centre and gets cut up.

    The next cell measures the second point on the default data: the adjusted Rand index (ARI, 1 is a perfect match with the true blobs) of the k-means partition against that of a full-covariance GMM started from the same k-means centres.
    """)
    return


@app.cell
def _(ClusteringMetrics, GaussianMixture, K, SEED, X_tensor, mo, lloyd_run, y_tensor):
    _labels_km = lloyd_run['labels'][-1]
    _ari_km = ClusteringMetrics.adjusted_rand_score(y_tensor, y_tensor.new_tensor(_labels_km))
    _gmm = GaussianMixture(n_components=K, covariance_type='full', init_means='kmeans', random_state=SEED).fit(X_tensor)
    _ari_gmm = ClusteringMetrics.adjusted_rand_score(y_tensor, _gmm.predict(X_tensor))
    ari_km, ari_gmm = float(_ari_km), float(_ari_gmm)
    mo.md(f'| method | ARI against the true blobs |\n|---|---|\n| k-means (Lloyd) | {ari_km:.3f} |\n| GMM with full covariances, started from the k-means centres | {ari_gmm:.3f} |')
    return ari_gmm, ari_km


@app.cell(hide_code=True)
def _(ari_gmm, ari_km, mo):
    mo.md(rf"""
    The mixture ends up closer to the truth ({ari_gmm:.2f} against {ari_km:.2f}) because it can describe the stretched blob with its own covariance, which k-means cannot. That is the reason for using k-means only to *start* EM, not instead of it.

    ### How sensitive is k-means to its start?

    Lloyd's algorithm finds a local minimum of $J$, so different starting centres can end in different ones. The experiment below runs it from many starts of two kinds and records the inertia it ends at: from **k-means++ seeds** (what tgmm uses) and from **uniformly chosen data points** (the `points` initialiser), for the $k=4$ of this tutorial and for a harder $k=8$. A run counts as successful when it reaches an inertia within 0.5% of the best one found for that $k$.
    """)
    return


@app.cell
def _(GMMInitializer, N_SEEDS_KMEANS, X_tensor, lloyd_trace, mo, np, torch):
    def _start(kind, k, s):
        if kind == 'kpp':
            return GMMInitializer.kpp(X_tensor, k, random_state=s)
        _g = torch.Generator(device=X_tensor.device)
        _g.manual_seed(s)
        return X_tensor[torch.randperm(X_tensor.shape[0], device=X_tensor.device, generator=_g)[:k]]

    sens = {}
    _rows = []
    for _k in (4, 8):
        _runs = {}
        for _kind in ('kpp', 'points'):
            _res = [lloyd_trace(X_tensor, _start(_kind, _k, _s)) for _s in range(N_SEEDS_KMEANS)]
            _runs[_kind] = (np.array([_r['inertia'][-1] for _r in _res]), np.array([len(_r['inertia']) for _r in _res]))
        _best = min(_runs['kpp'][0].min(), _runs['points'][0].min())
        for _kind, _label in (('kpp', 'k-means++ seeds'), ('points', 'uniform data points')):
            _J, _its = _runs[_kind]
            _ok = float((_J < 1.005 * _best).mean())
            sens[(_k, _kind)] = (_ok, float(_J.max() / _best), float(_its.mean()))
            _rows.append(f'| {_k} | {_label} | {_best:,.0f} | {_ok:.0%} | {_J.max() / _best:.3f} | {_its.mean():.0f} |')
    mo.md(f'Over {N_SEEDS_KMEANS} runs per start:\n\n| $k$ | start | best inertia found | runs reaching it (within 0.5%) | worst final inertia / best | mean iterations |\n|---|---|---|---|---|---|\n' + '\n'.join(_rows))
    return (sens,)


@app.cell(hide_code=True)
def _(mo, sens):
    mo.md(rf"""
    With $k=4$ the four blobs leave little room for a bad solution: {sens[(4, 'kpp')][0]:.0%} of the runs from k-means++ seeds and {sens[(4, 'points')][0]:.0%} of the runs from uniform points reach the best inertia. With $k=8$ it is different: only {sens[(8, 'kpp')][0]:.0%} (k-means++ seeds) and {sens[(8, 'points')][0]:.0%} (uniform points) of the runs reach the best one, and the worst run ends {sens[(8, 'kpp')][1] - 1:.1%} and {sens[(8, 'points')][1] - 1:.1%} above it. The number of local minima grows with $k$, and a careful seeding such as k-means++ does not remove them, so what helps is to restart. The practical consequences:

    - Run k-means several times and keep the lowest inertia (this is what `n_init` does for the whole mixture, see [3. Initialization](03_initialization.ipynb)).
    - The number of clusters $k$ is an input, not something k-means can choose: the inertia always falls as $k$ grows, so it cannot tell the right $k$ (model selection is the subject of [13. Model Selection](12_model_selection.ipynb)).
    - Euclidean distance is scale dependent: standardise features that are measured in different units before clustering.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it yourself (interactive version)

    The page you are reading shows the defaults. In the interactive version of this notebook (open it with the link at the top of the page, or run `marimo edit notebooks/a1_kmeans.py` from a clone) the controls below change the number of centres $k$, the random seed and the sampling rule of the seeding (first part), and the number of clusters $k$, the seed and the kind of start of Lloyd's algorithm (second part); the pictures update. The defaults here ($k=6$, seed 1) differ from the runs above. The results are static figures: no video is made for your own settings, which would be too slow.

    ### k-means++ seeding
    """)
    return


@app.cell
def _(mo):
    # docs: hide-cell
    kpp_k = mo.ui.number(start=2, stop=12, step=1, value=6, label='number of centres k', debounce=True)
    kpp_seed = mo.ui.number(start=0, stop=999, step=1, value=1, label='seed', debounce=True)
    kpp_power = mo.ui.dropdown(
        options={'D² (k-means++)': 2.0, 'uniform (p = 0)': 0.0, 'D (p = 1)': 1.0, 'D⁴ (p = 4)': 4.0, 'farthest-first (p = ∞)': float('inf')},
        value='D² (k-means++)',
        label='sampling probability ∝',
    )
    return kpp_k, kpp_power, kpp_seed


@app.cell
def _(kpp_k, mo, kpp_power, kpp_seed):
    # docs: hide-cell
    mo.hstack([kpp_k, kpp_seed, kpp_power], justify='start')
    return


@app.cell
def _(X, X_tensor, draw_step, kpp_k, kpp_trace, np, plt, potential, kpp_power, kpp_seed):
    _k = int(kpp_k.value)
    _trace = kpp_trace(X_tensor, _k, int(kpp_seed.value), power=float(kpp_power.value))
    _nrows = (_k + 1) // 2
    _fig, _axs = plt.subplots(_nrows, 2, figsize=(11, 4.5 * _nrows), sharex=True, sharey=True, squeeze=False, layout='constrained')
    _sc = None
    for _i, _ax in enumerate(_axs.ravel()):
        if _i < _k:
            _sc = draw_step(_ax, X, _trace, _i)
            _ax.set_title(f'pick {_i + 1}')
        else:
            _ax.axis('off')
    _fig.colorbar(_sc, ax=_axs, shrink=0.5, location='right', label='relative sampling probability (farthest-first: relative distance $D$)')
    _fig.suptitle(f'k = {_k}, seed {int(kpp_seed.value)}: cost of these seeds $\\phi_{{seed}}$ = {potential(X_tensor, X_tensor[_trace["idx"]]):,.0f}')
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Lloyd's algorithm
    """)
    return


@app.cell
def _(mo):
    # docs: hide-cell
    km_k = mo.ui.number(start=2, stop=8, step=1, value=6, label='number of clusters k', debounce=True)
    km_seed = mo.ui.number(start=0, stop=999, step=1, value=1, label='seed', debounce=True)
    km_start = mo.ui.dropdown(options={'k-means++ seeds': 'kpp', 'uniform data points': 'points'}, value='k-means++ seeds', label='start')
    return km_k, km_seed, km_start


@app.cell
def _(km_k, mo, km_seed, km_start):
    # docs: hide-cell
    mo.hstack([km_k, km_seed, km_start], justify='start')
    return


@app.cell
def _(GMMInitializer, X_tensor, draw_inertia, draw_lloyd, km_k, lloyd_trace, np, plt, km_seed, km_start, torch):
    _k, _s = int(km_k.value), int(km_seed.value)
    if km_start.value == 'kpp':
        _init = GMMInitializer.kpp(X_tensor, _k, random_state=_s)
    else:
        _g = torch.Generator(device=X_tensor.device)
        _g.manual_seed(_s)
        _init = X_tensor[torch.randperm(X_tensor.shape[0], device=X_tensor.device, generator=_g)[:_k]]
    _trace = lloyd_trace(X_tensor, _init)
    _n = len(_trace['inertia'])
    _shown = sorted(set(int(_t) for _t in np.clip([0, 1, 2, 4, _n - 1], 0, _n - 1)))
    _fig, _axs = plt.subplots(3, 2, figsize=(11, 13.5), layout='constrained')
    for _ax, _t in zip(_axs.ravel(), _shown):
        draw_lloyd(_ax, _trace, _t)
        _ax.set_title(f'iteration {_t}' + (' (start)' if _t == 0 else ' (converged)' if _t == _n - 1 else ''))
    for _ax in _axs.ravel()[len(_shown):-1]:
        _ax.axis('off')
    draw_inertia(_axs.ravel()[-1], _trace, _n - 1)
    _fig.suptitle(f'k = {_k}, seed {_s}: {_n} iterations, final inertia {_trace["inertia"][-1]:,.0f}')
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    - Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory* 28(2), 129-137.
    - Arthur, D. and Vassilvitskii, S. (2007). k-means++: the advantages of careful seeding. *Proceedings of the 18th ACM-SIAM Symposium on Discrete Algorithms*, 1027-1035.
    - Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science* 38, 293-306 (farthest-first traversal).
    - Bahmani, B., Moseley, B., Vattani, A., Kumar, R. and Vassilvitskii, S. (2012). Scalable k-means++. *Proceedings of the VLDB Endowment* 5(7), 622-633.
    - Celeux, G. and Govaert, G. (1992). A classification EM algorithm for clustering and two stochastic versions. *Computational Statistics & Data Analysis* 14(3), 315-332.
    """)
    return


if __name__ == "__main__":
    app.run()
