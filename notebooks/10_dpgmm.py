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
    return (FAST,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dirichlet Process Mixtures: Finding the Number of Clusters

    `GaussianMixture(n_components=None)` fits a Gaussian mixture without being told how many clusters there are. It gives the mixture a Dirichlet-process prior, which allows any number of clusters but prefers few, and lets Gibbs sampling decide how many the data support. This tutorial explains the model, the sampler and the prior, and then runs it on the four blobs of the other tutorials, where it finds four clusters. Choosing between this and a fixed number of components (BIC, ICL), in high dimensions and with many clusters, is the subject of [12 -- Model Selection](12_model_selection.ipynb).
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
    import base64
    import json

    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    from scipy import stats

    from tgmm import ClusteringMetrics, GaussianMixture, confidence_ellipse_std_devs, gmm_proxy, plot_gmm
    from tgmm.plotting import CATEGORICAL_PALETTE
    from tutorial_data import make_default_data

    # --- figure style (see notebooks/README.md) ---
    DOCS_RC = {'figure.dpi': 100, 'figure.titlesize': 12, 'axes.titlesize': 10.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
               'legend.fontsize': 8, 'lines.linewidth': 1.4, 'lines.markersize': 5}
    plt.rcParams.update(DOCS_RC)
    SEED = 0
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_default_dtype(torch.float64)   # the sampler's marginal likelihoods are sums of many small terms: float64
    CONF_95 = confidence_ellipse_std_devs(0.95)  # one 95% confidence region per cluster

    X_tensor, y_tensor = make_default_data(SEED, device='cpu')
    X_tensor = X_tensor.double()
    X = X_tensor.numpy()
    return (
        CATEGORICAL_PALETTE,
        CONF_95,
        ClusteringMetrics,
        GaussianMixture,
        SEED,
        X,
        X_tensor,
        base64,
        gmm_proxy,
        json,
        np,
        plot_gmm,
        plt,
        stats,
        torch,
        y_tensor,
    )


@app.cell
def _(base64, json, mo):
    # docs: hide-cell
    _RAW = 'https://raw.githubusercontent.com/adriansousapoza/tgmm/main/notebooks/assets/'  # where a hosted copy of this notebook finds the files

    def asset_info(name):
        """The numbers saved next to notebooks/assets/<name>.mp4 (``{}`` if the file is not there)."""
        _dir = mo.notebook_dir()
        _path = _dir / 'assets' / f'{name}.json' if _dir is not None else None
        return json.loads(_path.read_text()) if _path is not None and _path.exists() else {}

    def show_video(name):
        """Show the video notebooks/assets/<name>.mp4 (with its poster frame). The videos are rendered ahead of time by scripts/make_assets/."""
        _dir = mo.notebook_dir()
        _mp4 = _dir / 'assets' / f'{name}.mp4' if _dir is not None else None
        if _mp4 is not None and _mp4.exists():  # embedded, so the exported docs page is self-contained
            _src = 'data:video/mp4;base64,' + base64.b64encode(_mp4.read_bytes()).decode()
            _jpg = _mp4.with_suffix('.jpg')
            _poster = 'data:image/jpeg;base64,' + base64.b64encode(_jpg.read_bytes()).decode() if _jpg.exists() else ''
        else:
            _src, _poster = _RAW + f'{name}.mp4', _RAW + f'{name}.jpg'
        return mo.Html(f'<video controls loop muted playsinline preload="metadata" poster="{_poster}" style="width:100%;height:auto">'
                       f'<source src="{_src}" type="video/mp4"></video>')

    VIDEO_NOTE = mo.md("<small>This video was rendered ahead of time by [`scripts/make_assets/make_dpgmm_videos.py`](https://github.com/adriansousapoza/tgmm/blob/main/scripts/make_assets/make_dpgmm_videos.py) (`make assets` regenerates it); the notebook only loads it from `notebooks/assets/`.</small>")

    RUNS = asset_info('dpgmm_runs')            # the runs of the sampler behind the results below (150 sweeps each)
    SWEEP_VIDEO = asset_info('dpgmm_sweeps')   # the run recorded in the video

    def run(name):
        """One run of the experiments: from ``RUNS['runs']`` (starts, alphas, seeds) or ``RUNS['priors']`` (the priors of section 4)."""
        return RUNS.get('runs', {}).get(name) or RUNS.get('priors', {}).get(name) or {}

    def num(value, spec=''):
        return 'n/a' if value is None else (format(value, spec) if spec else str(value))

    def share_of_four(name, after=50):
        """Share of the sweeps after ``after`` in which the sampler had exactly four clusters (``clusters_per_sweep`` is the library's own
        ``n_components_history_``, which counts the clusters above ``weight_threshold``: here 5% of the points)."""
        _t = run(name).get('clusters_per_sweep', [])[after:]
        return None if not _t else sum(1 for _k in _t if _k == 4) / len(_t)

    def first_four(name):
        """First sweep (counted from 1) with exactly four clusters."""
        return next((_i + 1 for _i, _k in enumerate(run(name).get('clusters_per_sweep', [])) if _k == 4), None)

    return RUNS, SWEEP_VIDEO, VIDEO_NOTE, first_four, num, run, share_of_four, show_video


@app.cell
def _(np, stats, torch):
    # docs: hide-cell
    def shown_clusters(model, data):
        """The clusters to draw (the active ones) and the hard assignment of ``data`` to them: weight times Gaussian density, largest wins.
        (``predict`` also assigns points to the tiny clusters, which are not active.)"""
        _keep = model.active_
        _w, _m, _c = model.weights_[_keep].numpy(), model.means_[_keep].numpy(), model.covariances_[_keep].numpy()
        _logp = np.stack([np.log(_w[k]) + stats.multivariate_normal(_m[k], _c[k]).logpdf(data.numpy()) for k in range(len(_w))], axis=1)
        return _keep, torch.as_tensor(_logp.argmax(axis=1))

    def make_prior(prior, lam=None, nu=None, scale=None):
        """``prior`` (what ``suggest_priors`` returned) with some numbers changed: ``lam`` is ``mean_precision_prior``, ``nu`` is ``degrees_of_freedom_prior``,
        ``scale`` multiplies the covariance guess ``covariance_prior / degrees_of_freedom_prior`` (``covariance_prior`` is rebuilt as ``nu * guess``)."""
        _mu0, _lam0, _psi0, _nu0 = prior
        _nu = _nu0 if nu is None else nu
        return _mu0, (_lam0 if lam is None else lam), _nu * (_psi0 / _nu0) * (1.0 if scale is None else scale), _nu

    return make_prior, shown_clusters


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The model: clusters whose weights come from a stick

    A finite mixture fixes the number of clusters $K$ in advance:

    $$p(x) = \sum_{k=1}^K \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k), \qquad \sum_{k=1}^K \pi_k = 1.$$

    A **Dirichlet process (DP) mixture** keeps this form with infinitely many clusters and a prior under which almost all of them get a negligible weight, so that the data decide how many matter. The weights come from **stick-breaking**. Take a stick of length 1, break off a fraction $v_1$ of it and call that piece $\pi_1$, break a fraction $v_2$ of *what is left* for $\pi_2$, and so on:

    $$v_k \sim \mathrm{Beta}(1, \alpha), \qquad \pi_k = v_k \prod_{j<k} (1 - v_j).$$

    The pieces shrink, so the weights sum to 1 although there are infinitely many. The **concentration parameter** $\alpha$ decides how the stick is used: $\mathbb{E}[v_k]=1/(1+\alpha)$, so a small $\alpha$ gives a few large pieces (few clusters) and a large $\alpha$ many small ones (many clusters). The figure shows one draw for three values of $\alpha$ (30 breaks each; grey is what is left).
    """)
    return


@app.cell
def _(CATEGORICAL_PALETTE, SEED, np, plt):
    def stick_pieces(alpha, n_pieces, seed):
        _v = np.random.RandomState(seed).beta(1.0, alpha, size=n_pieces)
        return _v * np.concatenate([[1.0], np.cumprod(1.0 - _v)[:-1]])

    _alphas = [0.5, 2.0, 10.0]
    _fig, _axes = plt.subplots(len(_alphas), 1, figsize=(11, 3.8), sharex=True)
    for _ax, _alpha in zip(_axes, _alphas):
        _pi = stick_pieces(_alpha, 30, SEED + 3)
        _left = 0.0
        for _k, _p in enumerate(_pi):
            _ax.barh(0, _p, left=_left, color=CATEGORICAL_PALETTE[_k % len(CATEGORICAL_PALETTE)], edgecolor='white', linewidth=0.6)
            _left += _p
        _ax.barh(0, 1 - _left, left=_left, color='#d9d9d9')
        _ax.set_xlim(0, 1)
        _ax.set_yticks([])
        _ax.set_ylabel(f'$\\alpha={_alpha:g}$', rotation=0, ha='right', va='center')
        _ax.set_title(f'the first piece is {_pi[0]:.2f} of the stick, the first five together {_pi[:5].sum():.2f}')
    _axes[-1].set_xlabel('the unit stick, broken into the pieces $\\pi_1, \\pi_2, \\dots$ (colours repeat after eight)')
    plt.tight_layout()
    plt.gcf()
    return (stick_pieces,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The weights say how big each cluster is. What each cluster looks like (its mean and covariance) comes from a prior, which section 4 explains.

    ## 2. The sampler: one point at a time

    The fit does not break sticks. Integrating the weights out leaves a simple rule, the *Chinese restaurant process* (points are customers, clusters are tables): a point joins an existing cluster with probability proportional to the number of points $n_k$ already in it, or starts a new cluster with probability proportional to $\alpha$. Gibbs sampling applies this rule to the data one point at a time (Neal's 2000 Algorithm 3). One **sweep** does, for every point $i$:

    1. take $i$ out of its cluster (a cluster that empties disappears);
    2. for every cluster $k$, compute how well it explains $x_i$: the predictive density $p(x_i\mid\text{the other points of cluster }k)$ (below);
    3. for a new cluster, compute the same density under the prior alone;
    4. put $i$ in cluster $k$ with probability proportional to $n_k\,p(x_i\mid k)$, or in a new cluster with probability proportional to $\alpha\,p(x_i\mid\text{prior})$.

    A big cluster attracts points (the $n_k$), a cluster that fits the point attracts it (the density), and $\alpha$ is the pull of an empty cluster. The sampler does not stop at one best partition: it keeps exploring them, and what you read off is how many clusters it keeps.

    ### The predictive density

    Write $n_k$, $\bar x_k$ and $S_k=\sum_{j\in k}(x_j-\bar x_k)(x_j-\bar x_k)^\top$ for the number, mean and scatter of the points of cluster $k$ (without $i$). With the Normal-Inverse-Wishart prior of section 4 ($\mu_0,\lambda_0,\Psi_0,\nu_0$) the cluster's posterior is

    $$\lambda_n=\lambda_0+n_k,\quad \nu_n=\nu_0+n_k,\quad
    \mu_n=\frac{\lambda_0\mu_0+n_k\bar x_k}{\lambda_n},\quad
    \Psi_n=\Psi_0+S_k+\frac{\lambda_0n_k}{\lambda_n}(\bar x_k-\mu_0)(\bar x_k-\mu_0)^\top,$$

    and integrating the cluster's mean and covariance out of $x_i\mid\mu_k,\Sigma_k$ leaves a multivariate Student-$t$:

    $$x_i\mid X_k^{-i}\ \sim\ t_{\nu_n-d+1}\!\Big(\mu_n,\ \frac{\lambda_n+1}{\lambda_n(\nu_n-d+1)}\,\Psi_n\Big).$$

    A new cluster is the same formula with $n_k=0$: the prior alone. `diag` and `spherical` covariances change only this density (a product of univariate Student-$t$ densities, or one isotropic $t$); `tied_*` types and the GPCM codes are not supported, because a covariance shared by all clusters couples them and breaks the one-cluster-at-a-time factorisation.

    ### Unbounded and truncated

    `max_components=None` (**unbounded**) lets the number of clusters grow without a cap. An integer `max_components=K` (**truncated**) fixes $K$ slots, scores cluster $k$ with $(n_k^{-i}+\alpha/K)\,p(x_i\mid k)$ (the finite Dirichlet-multinomial approximation of the rule above) and lets an empty slot play the part of a new cluster. Truncation bounds the cost of a sweep, since a point is scored against at most $K$ clusters.

    ### What `fit` returns

    The fitted parameters come from the partition of the **final sweep**: one draw, not an average (the labels permute between sweeps). For `full`, $\mu_k=\mu_n$, $\Sigma_k=\Psi_n/\nu_n$ and $\pi_k=n_k/n$. A cluster is *active*, and counted in `n_components_` and `n_components_history_`, when its expected count $\pi_kn$ exceeds `weight_threshold` (default 1, so a cluster of a single point does not count). The threshold is a count, so `weight_threshold=0.05 * n` makes both refer to the clusters with more than 5% of the points, which is how the next section reads off the number of clusters.

    - `max_iter` is an **exact sweep count** (no convergence test): pass an explicit, small value, since each sweep is a Python loop over the points.
    - `init_k` is the number of clusters the unbounded sampler starts from ($k$-means; default $\max(2,\min(20,n/2))$). `burn_in` (default `max_iter // 5`) is how many sweeps `n_components_history_` skips.
    - Gibbs mode needs an explicit prior and does not support `labels=`, the constraints of [05 -- Constraints and Weights](05_constraints_and_weights.ipynb) or online EM.

    ## 3. Finding the number of clusters on the four blobs

    The four blobs overlap strongly (the thin tilted one crosses two wide ones), so this is a hard case. Three choices, each an ordinary argument of `GaussianMixture`, let the sampler find the number of clusters without being told it:

    - **Start from one cluster** (`init_k=1`). The default start is 20 $k$-means clusters, which the sampler merges only slowly (see the table below). From one cluster it creates clusters where the data call for them.
    - **Take the prior from `suggest_priors`** with `n_components=10`, a generous guess of how large a cluster is and not the number of blobs (section 4 explains the prior).
    - **Count the large clusters**: `weight_threshold=0.05 * n`. The raw number of clusters keeps changing, because tiny clusters are born and die all the time; the clusters with more than 5% of the points are what the data support.

    The call below runs the sampler from one cluster for 40 sweeps (about a second per sweep for these 3000 points on one CPU thread; the longer runs of this section were recorded ahead of time).
    """)
    return


@app.cell
def _(ClusteringMetrics, CONF_95, FAST, GaussianMixture, SEED, X, X_tensor, gmm_proxy, plot_gmm, plt, shown_clusters, y_tensor):
    PRIOR = GaussianMixture.suggest_priors(X_tensor, n_components=10, random_state=SEED)
    LIVE_SWEEPS = 4 if FAST else 40
    gmm_live = GaussianMixture(n_components=None, max_components=None, init_k=1, alpha=1.0, max_iter=LIVE_SWEEPS, burn_in=0, random_state=SEED, device='cpu',
                               weight_threshold=0.05 * X.shape[0], mean_prior=PRIOR[0], mean_precision_prior=PRIOR[1], covariance_prior=PRIOR[2],
                               degrees_of_freedom_prior=PRIOR[3])
    gmm_live.fit(X_tensor)
    _active, _labels = shown_clusters(gmm_live, X_tensor)
    _proxy = gmm_proxy(means=gmm_live.means_[_active], covariances=gmm_live.covariances_[_active], weights=gmm_live.weights_[_active] / gmm_live.weights_[_active].sum(),
                       covariance_type='full', predicted_labels=_labels)
    plot_gmm(X, gmm=_proxy, color_by_cluster=True, cluster_colors='turbo', ellipse_std_devs=CONF_95, ellipse_fill=False, point_size=6, legend=False,
             title=f'after {LIVE_SWEEPS} sweeps from one cluster: n_components_ = {gmm_live.n_components_}, ARI = {ClusteringMetrics.adjusted_rand_score(y_tensor, _labels):.2f}')
    print('clusters per sweep (n_components_history_):', gmm_live.n_components_history_)
    plt.gcf()
    return LIVE_SWEEPS, PRIOR, gmm_live


@app.cell(hide_code=True)
def _(SWEEP_VIDEO, mo, num):
    _run = SWEEP_VIDEO.get('run', {})
    _counts = SWEEP_VIDEO.get('clusters', [])
    _first = next((i for i, k in enumerate(_counts) if k == 4), None)

    def _best(t):  # the most frequent number of clusters among sweeps 1..t
        _seen = _counts[1:t + 1]
        return max(range(1, max(_counts) + 1), key=lambda j: (_seen.count(j), -j)) if _seen else None

    _best_from = next((t for t in range(1, len(_counts)) if all(_best(u) == 4 for u in range(t, len(_counts)))), None)
    _share = _counts[1:].count(4) / max(len(_counts) - 1, 1)
    mo.md(f"""
    The video follows the same run for {num(_run.get('sweeps'))} sweeps. The left panel shows the clusters: the points of every cluster with more than 5% of the points in the cluster's colour, with its 95% region; the points of tiny clusters are grey. The top right panel counts the clusters sweep by sweep (the thin grey line also counts the tiny ones). The bottom right panel shows, for the sweeps so far, how often the sampler had each number of clusters; the highest bar is the **best number of clusters so far**. The sampler starts with one cluster, splits clusters off from sweep 3 on, and reaches four clusters at sweep {num(_first)}, one for each blob, and stays there. Four becomes the best number of clusters at sweep {num(_best_from)} and ends as the best number with {100 * _share:.0f}% of the sweeps.
    """)
    return


@app.cell
def _(VIDEO_NOTE, mo, show_video):
    mo.vstack([show_video('dpgmm_sweeps'), VIDEO_NOTE])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Does it always find four?

    One run is one draw, so the table below repeats it. Every row is a run of 150 sweeps with the same data and prior. The first five start from different numbers of clusters (with $\alpha=1$), the last three change $\alpha$ (all started from one cluster). "First sweep with 4" is the first sweep with exactly four clusters, "sweeps with 4" the share of sweeps 51 to 150 with exactly four, and the ARI compares the final partition with the generating blobs.
    """)
    return


@app.cell
def _(first_four, mo, num, run, share_of_four):
    _rows = ['| run | clusters at the start | $\\alpha$ | first sweep with 4 | sweeps with 4 | final clusters (sizes) | ARI |', '|---|---|---|---|---|---|---|']
    for _name, _label in (('init1_alpha1', 'from 1 cluster'), ('init2_alpha1', 'from 2 clusters'), ('init4_alpha1', 'from 4 clusters'), ('init10_alpha1', 'from 10 clusters'),
                          ('init20_alpha1', 'from 20 clusters (the default)'), ('init1_alpha0.01', '$\\alpha=0.01$'), ('init1_alpha0.1', '$\\alpha=0.1$'), ('init1_alpha10', '$\\alpha=10$')):
        _r = run(_name)
        _share = share_of_four(_name)
        _sizes = _r.get('cluster_sizes', [])
        _rows.append(f"| {_label} | {num(_r.get('init_k'))} | {num(_r.get('alpha'))} | {num(first_four(_name))} | {'n/a' if _share is None else f'{100 * _share:.0f}%'} | "
                     f"{len(_sizes)} ({', '.join(str(s) for s in _sizes) or 'n/a'}) | {num(_r.get('ari'), '.2f')} |")
    mo.md('\n'.join(_rows))
    return


@app.cell
def _(CATEGORICAL_PALETTE, np, plt, run):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for _ax, _names, _title in ((_axes[0], [('init1_alpha1', 'start: 1 cluster'), ('init2_alpha1', 'start: 2'), ('init10_alpha1', 'start: 10'), ('init20_alpha1', 'start: 20 (default)')], 'different starts, $\\alpha=1$'),
                                (_axes[1], [('init1_alpha0.01', '$\\alpha=0.01$'), ('init1_alpha0.1', '$\\alpha=0.1$'), ('init1_alpha1', '$\\alpha=1$'), ('init1_alpha10', '$\\alpha=10$')], 'different $\\alpha$, start: 1 cluster')):
        for _i, (_name, _label) in enumerate(_names):
            _trace = run(_name).get('clusters_per_sweep', [])
            if _trace:
                _ax.plot(np.arange(1, len(_trace) + 1), _trace, color=CATEGORICAL_PALETTE[_i], label=_label)
        _ax.axhline(4, color='black', linestyle='--', linewidth=0.8)
        _ax.set_xlabel('sweep')
        _ax.set_title(f'number of clusters: {_title}')
        _ax.legend(loc='upper right')
    _axes[0].set_ylabel('number of clusters')
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(RUNS, first_four, mo, np, num, run, share_of_four):
    _em = RUNS.get('em_k4', {})
    _seeds = ['init1_alpha1'] + [f'init1_alpha1_seed{s}' for s in (1, 2, 3, 4)]
    _seeds_01 = ['init1_alpha0.1'] + [f'init1_alpha0.1_seed{s}' for s in (1, 2, 3, 4)]
    _ok = sum(len(run(n).get('cluster_sizes', [])) == 4 for n in _seeds)
    _ok01 = sum(len(run(n).get('cluster_sizes', [])) == 4 for n in _seeds_01)
    _firsts = [first_four(n) for n in _seeds if first_four(n) is not None]
    _ari01 = [run(n).get('ari') for n in _seeds_01 if run(n).get('ari') is not None]
    _pct = lambda v: 'n/a' if v is None else f'{100 * v:.0f}'  # noqa: E731
    mo.md(f"""
    **From one cluster the sampler finds four.** With $\\alpha=1$ it ends with four clusters in {_ok} of 5 seeds, reaching four after {min(_firsts) if _firsts else 'n/a'} to {max(_firsts) if _firsts else 'n/a'} sweeps, with an ARI of {num(run('init1_alpha1').get('ari'), '.2f')}, close to the {num(_em.get('ari'), '.2f')} of EM with four components, which is *told* the number. The sizes of the four clusters do not match those the blobs were drawn with (800, 200, 1000, 1000): the blobs overlap, the tilted one crosses two others, and no partition of the points can return the generating labels exactly.

    **The start matters.** From the default 20 clusters the sampler first reaches four after {num(first_four('init20_alpha1'))} sweeps and has exactly four in only {_pct(share_of_four('init20_alpha1'))}% of sweeps 51 to 150; from 10 clusters it takes {num(first_four('init10_alpha1'))} sweeps. Crowded clusters merge slowly, because a point can only move to a cluster that already explains it well, whereas a new cluster is cheap.

    **$\\alpha$ has a sweet spot.** At $\\alpha=1$ the sampler is reliable. At $\\alpha=0.1$ it is slower and less so ({_ok01} of 5 seeds end with four clusters, and the mean ARI is {num(float(np.mean(_ari01)) if _ari01 else None, '.2f')}); at $\\alpha=0.01$ new clusters are born too rarely and it stays at {len(run('init1_alpha0.01').get('cluster_sizes', []))}; at $\\alpha=10$ it finds {len(run('init1_alpha10').get('cluster_sizes', []))} clusters, but they hold only {sum(run('init1_alpha10').get('cluster_sizes', []))} of the {num(RUNS.get('meta', {}).get('n'))} points, the rest sits in many tiny clusters, and the ARI is {num(run('init1_alpha10').get('ari'), '.2f')}. The Dirichlet-process mixture is a known poor estimator of the number of components (its posterior does not concentrate on the true number even for data that really are Gaussian; Miller & Harrison, 2013, 2014). Starting from one cluster, a moderate $\\alpha$ and counting the large clusters are a practical way around that, not a guarantee.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Defining the prior

    Gibbs mode needs the prior of the clusters spelled out. A cluster has a mean $\mu$ and a covariance $\Sigma$, and their prior is the Normal-Inverse-Wishart of [04 -- Priors](04_priors.ipynb), $\Sigma\sim\mathcal{IW}(\Psi_0,\nu_0)$ and $\mu\mid\Sigma\sim\mathcal{N}(\mu_0,\Sigma/\lambda_0)$, given by four arguments:

    | argument | symbol | what it says | a large value | a small value |
    |---|---|---|---|---|
    | `mean_prior` | $\mu_0$ | where cluster means are expected | | |
    | `mean_precision_prior` | $\lambda_0$ | how many points' worth of belief that a cluster mean is near $\mu_0$ | means pulled to $\mu_0$ | means free |
    | `covariance_prior` | $\Psi_0$ | with $\nu_0$, the covariance a cluster is expected to have: $\Psi_0/\nu_0$ | | |
    | `degrees_of_freedom_prior` | $\nu_0$ | how many points' worth of belief in that covariance (must exceed $d-1$) | covariances fixed at the guess | covariances learned from the data |

    A prior is a belief with a weight: $\lambda_0$ and $\nu_0$ count points. A cluster with $n_k$ points has the covariance $(\Psi_0+S_k)/(\nu_0+n_k)$, so a prior worth $\nu_0=1000$ points dominates every cluster with fewer points than that. And a new cluster is scored with the prior *alone* (step 3 of the sampler), so the prior also decides how readily clusters are born: a point can only start a cluster if the prior makes a cluster around it believable.

    `GaussianMixture.suggest_priors(X, n_components)` returns a weak, data-driven prior: $\mu_0$ is the data mean, $\lambda_0=0.1$, $\nu_0=d+2$, and $\Psi_0$ is the pooled within-cluster covariance of a $k$-means partition into `n_components` groups (the number is a guess of the cluster *scale*, not a constraint). The six panels below show that prior in the middle of the bottom row and what happens if you replace some of its numbers with very restrictive or very loose ones; every panel is a run of 150 sweeps from one cluster with $\alpha=1$, and "guess $\times s$" means the covariance guess $\Psi_0/\nu_0$ is $s$ times the one of `suggest_priors`.
    """)
    return


@app.cell
def _(CONF_95, X, gmm_proxy, plot_gmm, plt, run):
    _panels = [('prior_restrictive_tiny', 'restrictive: $\\nu_0=1000$, guess $\\times0.05$'), ('prior_restrictive_small', 'restrictive: $\\nu_0=1000$, guess $\\times1$'),
               ('prior_restrictive_mean', 'restrictive: $\\lambda_0=100$'), ('init1_alpha1', 'suggest_priors: $\\lambda_0=0.1$, $\\nu_0=4$'),
               ('prior_loose_covariance', 'loose: $\\nu_0=1.2$'), ('prior_extremely_loose_mean', 'very loose: $\\lambda_0=10^{-6}$')]
    _fig, _axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True)
    for _ax, (_name, _title) in zip(_axes.ravel(), _panels):
        _r = run(_name)
        _ax.scatter(X[:, 0], X[:, 1], s=3, color='#cccccc', alpha=0.6)
        _c = _r.get('clusters', {})
        if _c.get('means'):
            plot_gmm(X, gmm=gmm_proxy(means=_c['means'], covariances=_c['covs'], covariance_type='full'), ax=_ax, show_points=False, ellipse_std_devs=CONF_95, ellipse_fill=False,
                     legend=False, ellipse_colors='#d95f02', ellipse_line_color='#d95f02', ellipse_line_style='solid', ellipse_line_width=1.6, ellipse_line_alpha=0.9,
                     mean_color='#d95f02', title='')
        _k = len(_r.get('cluster_sizes', []))
        _ax.set_title(f"{_title}\n{_k} cluster{'s' if _k != 1 else ''}, ARI {_r.get('ari', float('nan')):.2f}", fontsize=9)
        _ax.set_xlim(-6, 7)
        _ax.set_ylim(-5, 7)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo, run):
    _k = lambda name: len(run(name).get('cluster_sizes', []))  # noqa: E731
    _ari = lambda name: run(name).get('ari', float('nan'))  # noqa: E731
    _tiny = lambda name: run(name).get('tiny_clusters', 0)  # noqa: E731
    mo.md(f"""
    **Restrictive beliefs decide the answer for you.** In the top row the prior is worth many points. A strong belief in *tiny* clusters (guess $\\times0.05$) leaves no way to start a cluster: the prior only believes in small clusters around the data mean, so no point can start one, and the sampler stays at {_k('prior_restrictive_tiny')} cluster. A strong belief in the small covariance of `suggest_priors` ($\\times1$) lets clusters be born but never grow beyond that size, so the blobs are cut into pieces: {_k('prior_restrictive_small')} clusters with more than 5% of the points and {_tiny('prior_restrictive_small')} tiny ones, and an ARI of {_ari('prior_restrictive_small'):.2f}. A strong belief that cluster means are at the data mean ($\\lambda_0=100$) holds every new cluster near the data mean, which makes clusters slow to separate: {_k('prior_restrictive_mean')} clusters after 150 sweeps and an ARI of {_ari('prior_restrictive_mean'):.2f}.

    **Loose beliefs are fine, up to a point.** In the bottom row, a covariance prior of the smallest weight that is allowed ($\\nu_0=1.2$) is hardly a belief at all and the data decide the covariances: {_k('prior_loose_covariance')} clusters and an ARI of {_ari('prior_loose_covariance'):.2f}, as with `suggest_priors`. But a nearly flat prior on the cluster means ($\\lambda_0=10^{{-6}}$) says a new cluster could be anywhere, so the density of any particular point under a new cluster is almost zero and clusters are almost never born (the Bartlett-Lindley paradox of vague priors): {_k('prior_extremely_loose_mean')} clusters and an ARI of {_ari('prior_extremely_loose_mean'):.2f}.

    So use `suggest_priors` unless you have a real belief to express. It takes the scale from the data, and weak values of $\\lambda_0$ and $\\nu_0$ keep the data in charge without being absurdly vague. If the number of clusters looks wrong, change $\\alpha$ and the covariance guess before anything else, and check that the answer does not depend on the guess.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it yourself (interactive version)

    The page you are reading shows the default setting of each control below. Open the interactive version (the link at the top of the page: molab, or `marimo edit` on your machine) to change them.

    ### Run the sampler with your own settings

    Choose the concentration $\alpha$, the number of clusters the sampler starts from, the number of sweeps, and how much to thin the data (every `thinning`-th point of the four blobs; 1 keeps all 3000 and costs about a second per sweep). The prior controls change the numbers of `suggest_priors`: the mean precision $\lambda_0$, the strength $\nu_0$ of the covariance prior (the default is $d+2=4$) and the covariance guess as a multiple of the default one. The left plot shows the clusters after the last sweep, the right one the number of clusters sweep by sweep.
    """)
    return


@app.cell
def _(FAST, mo):
    # docs: hide-cell
    alpha_widget = mo.ui.dropdown({'0.01': 0.01, '0.1': 0.1, '1': 1.0, '10': 10.0}, value='1', label='alpha')
    init_widget = mo.ui.slider(1, 20, value=1, step=1, label='clusters at the start', debounce=True, show_value=True)
    sweeps_widget = mo.ui.slider(2, 60, value=4 if FAST else 25, step=1, label='sweeps', debounce=True, show_value=True)
    thin_widget = mo.ui.dropdown({'1': 1, '2': 2, '4': 4, '8': 8}, value='4', label='thinning')
    lam_widget = mo.ui.dropdown({'1e-6': 1e-6, '0.001': 1e-3, '0.1 (default)': 0.1, '10': 10.0, '100': 100.0}, value='0.1 (default)', label='lambda_0')
    nu_widget = mo.ui.dropdown({'1.2': 1.2, '4 (default)': 4.0, '100': 100.0, '1000': 1000.0}, value='4 (default)', label='nu_0')
    scale_widget = mo.ui.dropdown({'0.05': 0.05, '0.25': 0.25, '1 (default)': 1.0, '4': 4.0, '25': 25.0}, value='1 (default)', label='covariance guess x')
    mo.vstack([mo.hstack([alpha_widget, init_widget, sweeps_widget, thin_widget], justify='start'), mo.hstack([lam_widget, nu_widget, scale_widget], justify='start')])
    return alpha_widget, init_widget, lam_widget, nu_widget, scale_widget, sweeps_widget, thin_widget


@app.cell
def _(ClusteringMetrics, CONF_95, GaussianMixture, PRIOR, SEED, X, X_tensor, alpha_widget, gmm_proxy, init_widget, lam_widget, make_prior, nu_widget, plot_gmm, plt, scale_widget, shown_clusters, sweeps_widget, thin_widget, y_tensor):
    from matplotlib.ticker import MaxNLocator as _MaxNLocator

    _step = thin_widget.value
    _Xt, _yt = X_tensor[::_step], y_tensor[::_step]
    _prior = make_prior(PRIOR, lam=lam_widget.value, nu=nu_widget.value, scale=scale_widget.value)
    _model = GaussianMixture(n_components=None, max_components=None, init_k=init_widget.value, alpha=alpha_widget.value, max_iter=sweeps_widget.value, burn_in=0,
                             random_state=SEED, device='cpu', weight_threshold=0.05 * len(_Xt), mean_prior=_prior[0], mean_precision_prior=_prior[1],
                             covariance_prior=_prior[2], degrees_of_freedom_prior=_prior[3])
    _model.fit(_Xt)
    _active, _labels = shown_clusters(_model, _Xt)
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.5))
    _proxy = gmm_proxy(means=_model.means_[_active], covariances=_model.covariances_[_active], weights=_model.weights_[_active] / _model.weights_[_active].sum(),
                       covariance_type='full', predicted_labels=_labels)
    plot_gmm(X[::_step], gmm=_proxy, ax=_axes[0], color_by_cluster=True, cluster_colors='turbo', ellipse_std_devs=CONF_95, ellipse_fill=False, point_size=6, legend=False,
             title=f'{_model.n_components_} clusters, ARI = {ClusteringMetrics.adjusted_rand_score(_yt, _labels):.2f} ({len(_Xt)} points)')
    _axes[1].plot(range(1, len(_model.n_components_history_) + 1), _model.n_components_history_, marker='o', markersize=3)
    _axes[1].axhline(4, color='black', linestyle='--', linewidth=0.8)
    _axes[1].xaxis.set_major_locator(_MaxNLocator(integer=True))
    _axes[1].yaxis.set_major_locator(_MaxNLocator(integer=True))
    _axes[1].set_xlabel('sweep')
    _axes[1].set_ylabel('number of clusters')
    _axes[1].set_title('clusters per sweep (dashed: the four blobs)')
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    - Ferguson, T. S. (1973). A Bayesian analysis of some nonparametric problems. *The Annals of Statistics*, 1(2), 209-230.
    - Blackwell, D. & MacQueen, J. B. (1973). Ferguson distributions via Polya urn schemes. *The Annals of Statistics*, 1(2), 353-355.
    - Sethuraman, J. (1994). A constructive definition of Dirichlet priors. *Statistica Sinica*, 4(2), 639-650.
    - Escobar, M. D. & West, M. (1995). Bayesian density estimation and inference using mixtures. *Journal of the American Statistical Association*, 90(430), 577-588.
    - Rasmussen, C. E. (2000). The infinite Gaussian mixture model. *Advances in Neural Information Processing Systems 12*.
    - Neal, R. M. (2000). Markov chain sampling methods for Dirichlet process mixture models. *Journal of Computational and Graphical Statistics*, 9(2), 249-265.
    - Murphy, K. P. (2007). Conjugate Bayesian analysis of the Gaussian distribution. Technical report, University of British Columbia.
    - Miller, J. W. & Harrison, M. T. (2013). A simple example of Dirichlet process mixture inconsistency for the number of components. *Advances in Neural Information Processing Systems 26*.
    - Miller, J. W. & Harrison, M. T. (2014). Inconsistency of Pitman-Yor process mixtures for the number of components. *Journal of Machine Learning Research*, 15, 3333-3370.
    """)
    return


if __name__ == "__main__":
    app.run()
