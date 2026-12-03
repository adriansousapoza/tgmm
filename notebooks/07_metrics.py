# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "marimo",
#     "tgmm",
#     "torch; sys_platform != 'emscripten'",
#     "numpy",
#     "matplotlib",
#     "pandas",
#     "scipy",
#     "seaborn",
# ]
#
# [tool.marimo.display]
# dataframes = "plain"
# ///

import marimo

__generated_with = "0.25.2"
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
    MAX_ITER = 100 if FAST else 1000
    N_INIT = 1 if FAST else 5
    return FAST, MAX_ITER


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Metrics and Distances: Evaluating Gaussian Mixture Models

    A fitted Gaussian mixture can be judged four ways, shown here on the mixtures with $K=1,\dots,9$ components fitted to the default blobs: the **information criteria** (BIC, AIC, ICL) need the model, the **unsupervised indices** need only the data and the hard assignments, the **supervised scores** compare the assignments with ground-truth labels, and the **distances between distributions** compare the model with another model or with a sample. The indices and scores live in `ClusteringMetrics`, a collection of static methods (call them on the class; there is no instance to construct), and the distances in `tgmm.divergences`. The notebook covers the definitions, how each one behaves (separation, the choice of $K$) and how to use it.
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
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import torch
    import matplotlib.pyplot as plt

    from tgmm import GaussianMixture, ClusteringMetrics, STATUS_OK, confidence_ellipse_std_devs, plot_gmm, match_predicted_to_true_labels
    from tgmm import l2_distance_gmm, cauchy_schwarz_divergence_gmm, mixture_wasserstein_gmm, jensen_shannon_gmm, sinkhorn_divergence, mmd, energy_distance
    from tutorial_data import make_default_data

    # --- figure style (see notebooks/README.md) ---
    DOCS_RC = {'figure.dpi': 100, 'figure.titlesize': 12, 'axes.titlesize': 10.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
               'legend.fontsize': 8, 'lines.linewidth': 1.4, 'lines.markersize': 5}
    plt.rcParams.update(DOCS_RC)

    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    CONF_95 = confidence_ellipse_std_devs(0.95)  # the radius that encloses 95% of a 2-D Gaussian (about 2.45 standard deviations)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return (
        CONF_95,
        ClusteringMetrics,
        GaussianMixture,
        SEED,
        STATUS_OK,
        cauchy_schwarz_divergence_gmm,
        device,
        energy_distance,
        jensen_shannon_gmm,
        l2_distance_gmm,
        make_default_data,
        match_predicted_to_true_labels,
        mixture_wasserstein_gmm,
        mmd,
        np,
        pd,
        plot_gmm,
        plt,
        sinkhorn_divergence,
        sns,
        torch,
    )


@app.cell
def _(SEED, device, make_default_data):
    # The default four blobs of 01 -- Introduction (see tutorial_data.py)
    X_tensor, y_tensor = make_default_data(SEED, device=device)
    n_features = X_tensor.shape[1]
    n_components = 4
    return X_tensor, n_components, n_features, y_tensor


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The Fitted Mixtures

    We fit a full-covariance `GaussianMixture` with $K=1,\dots,9$ components to the default blobs of [01 -- Introduction](01_introduction.ipynb) (k-means initialisation, the same seed for every $K$) and keep every fit: the information criteria, the unsupervised indices, the supervised scores and the distances below are all computed on these nine models. The data have four true blobs, and they overlap, so which of the nine fits is the right one is not obvious from the picture; that is the question every section below answers in its own way.
    """)
    return


@app.cell
def _(GaussianMixture, MAX_ITER, SEED, X_tensor, device, n_features, np):
    components_all = np.arange(1, 10)  # K = 1, ..., 9
    gmms_by_k = {}
    labels_by_k = {}
    for _k in components_all:
        _gmm = GaussianMixture(n_features=n_features, n_components=int(_k), covariance_type='full', max_iter=MAX_ITER, init_means='kmeans', device=device, random_state=SEED, tol=1e-05, reg_covar=1e-07)
        _gmm.fit(X_tensor)
        gmms_by_k[int(_k)] = _gmm
        labels_by_k[int(_k)] = _gmm.predict(X_tensor)
    return components_all, gmms_by_k, labels_by_k


@app.cell
def _(
    CONF_95,
    X_tensor,
    components_all,
    gmms_by_k,
    n_components,
    plot_gmm,
    plt,
):
    _X = X_tensor.cpu().numpy()
    _fig, _axs = plt.subplots(3, 3, figsize=(11, 11.4))
    for _i, (_ax, _k) in enumerate(zip(_axs.ravel(), components_all)):
        plot_gmm(_X, gmm=gmms_by_k[int(_k)], ax=_ax, title=f'K = {_k}' + (' (true K)' if _k == n_components else ''), legend=False, color_by_cluster=True,
                 ellipse_std_devs=CONF_95, ellipse_alpha=0.1, xlabel='Feature 1' if _i >= 6 else '', ylabel='Feature 2' if _i % 3 == 0 else '')
    plt.suptitle('The fitted mixtures: K = 1 to 9 components')
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Information Criteria (BIC, AIC, ICL)

    Unlike the indices further down, which judge a partition, the information criteria judge a *model*. BIC and AIC only need a model's own log-likelihood and parameter count, so they are `bic`/`aic`/`icl` *methods on every fitted mixture* (`GaussianMixture`, including `n_components=None` in Gibbs mode), not `ClusteringMetrics` calls. With $\ell(\hat\theta)=\sum_i\log p(x_i\mid\hat\theta)$ the maximized *total* log-likelihood and $p$ the number of free parameters,

    $$
    \mathrm{BIC}=-2\,\ell(\hat\theta)+p\ln n,\qquad \mathrm{AIC}=-2\,\ell(\hat\theta)+2p,
    $$

    both "lower is better" (BIC: Schwarz, 1978; AIC: Akaike, 1974). BIC's $\ln n$ penalty is heavier than AIC's $2$ once $n>7$, so BIC prefers smaller models and, under regularity conditions, is consistent for the true $K$ when the model family is correct (Keribin, 2000), while AIC targets predictive accuracy and tends to pick more components. For `GaussianMixture`, $p=(K-1)+Kd+p_\Sigma$: $K-1$ free weights, $Kd$ means, and $p_\Sigma$ covariance parameters, which depend on the covariance structure (the table of $p_\Sigma$ for all 20 types is in [02 -- Covariance Types](02_covariance_types.ipynb)). In Gibbs mode $K$ is the number of *active* components.

    **ICL** (Biernacki, Celeux & Govaert, 2000) adds an entropy penalty for ambiguous assignments. With responsibilities $r_{ik}$ and $\hat z_i=\arg\max_k r_{ik}$,

    $$
    \mathrm{ICL}_{\text{hard}}=\mathrm{BIC}-2\sum_i\ln r_{i\hat z_i},\qquad
    \mathrm{ICL}_{\text{soft}}=\mathrm{BIC}-2\sum_{i,k}r_{ik}\ln r_{ik}.
    $$

    Both penalties are $\ge0$, so $\mathrm{ICL}\ge\mathrm{BIC}$, and the two coincide when the responsibilities are one-hot (perfectly separated clusters). ICL is BIC applied to the *completed* (data plus labels) likelihood, so it penalizes solutions whose components overlap and tends to prefer fewer, better-separated components. The hard form is the criterion of Biernacki et al. (2000), the complete-data BIC at the MAP assignments (Bouveyron et al., 2019, Sec. 2.6); the soft form replaces the assignments by the responsibilities and is the "ICL-BIC" approximation of McLachlan & Peel (2000, Sec. 6.10, eq. 6.75). The worked BIC-vs-ICL comparison, and `select_model` (which sweeps `n_components` and `covariance_type` in one call), are in [12 -- Model Selection](12_model_selection.ipynb).
    """)
    return


@app.cell
def _(X_tensor, components_all, gmms_by_k, n_components, np, plt):
    ic_vals = {'BIC': [], 'AIC': [], 'ICL': []}
    for _k in components_all:
        _gmm = gmms_by_k[int(_k)]
        ic_vals['BIC'].append(float(_gmm.bic(X_tensor)))
        ic_vals['AIC'].append(float(_gmm.aic(X_tensor)))
        ic_vals['ICL'].append(float(_gmm.icl(X_tensor)))
    ic_vals = {_name: np.array(_v) for _name, _v in ic_vals.items()}
    ic_best_k = {_name: int(components_all[_v.argmin()]) for _name, _v in ic_vals.items()}
    _fig, _axs = plt.subplots(1, 3, figsize=(11, 3.8))
    for _ax, (_name, _v) in zip(_axs, ic_vals.items()):
        _ax.plot(components_all, _v, 'o-')
        _ax.axvline(x=n_components, color='k', linestyle='--', label='True # of Components')
        _ax.axvline(x=ic_best_k[_name], color='orange', linestyle='-', label='Predicted Ideal # of Components')
        _ax.set_title(f'{_name} (lower is better)')
        _ax.set_xlabel('Number of Components')
        _ax.grid(True)
    _axs[0].legend(loc='upper right')
    plt.tight_layout()
    plt.gcf()
    return ic_best_k, ic_vals


@app.cell(hide_code=True)
def _(components_all, ic_best_k, ic_vals, mo, n_components):
    _gap = ic_vals['ICL'] - ic_vals['BIC']
    _at = {int(_k): _i for _i, _k in enumerate(components_all)}
    mo.md(f"""
    With the true $K={n_components}$, BIC picks $K={ic_best_k['BIC']}$, AIC $K={ic_best_k['AIC']}$ and ICL $K={ic_best_k['ICL']}$. AIC's penalty is lighter than BIC's, so it tends to pick at least as many components, and ICL adds the entropy of the assignments, so it tends to pick fewer. That entropy term, ICL $-$ BIC, is {_gap[0]:.1f} for $K=1$ (one component has nothing to be confused with), {_gap[_at[n_components]]:.1f} at $K={n_components}$ and {_gap[-1]:.1f} at $K={int(components_all[-1])}$.
    """)
    return


@app.cell
def _(X_tensor, gmms_by_k, n_components, torch):
    _ref = gmms_by_k[n_components]  # the true-K mixture of the sweep
    print(f'The K = {n_components} mixture:')
    _bic = _ref.bic(X_tensor)
    print(f'BIC            : {_bic:.2f}')
    print(f"ICL (hard)     : {_ref.icl(X_tensor):.2f}   (ICL - BIC = {_ref.icl(X_tensor) - _bic:.2f} >= 0)")
    print(f"ICL (soft)     : {_ref.icl(X_tensor, mode='soft'):.2f}")
    _n = X_tensor.shape[0]
    _ll_total = _ref.score(X_tensor) * _n
    _K, _d = _ref.n_components, _ref.n_features
    _p = (_K - 1) + _K * _d + _K * _d * (_d + 1) // 2  # full covariance: K d (d+1)/2
    print(f'BIC from -2*loglik + p*ln(n) with p = {_p}: {-2 * _ll_total + _p * torch.log(torch.tensor(float(_n))):.2f}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Unsupervised Cluster Indices

    These indices judge a partition from the data and the assignments alone. They apply to any clustering (here: the hard assignments `gmm.predict` of each fitted mixture) and take `labels` and, optionally, `n_components`.

    **Notation.** A clustering assigns each of $n$ points $x_i$ to one of $K$ clusters $C_1,\dots,C_K$ with sizes $n_k=|C_k|$ and centroids $c_k=\frac1{n_k}\sum_{x\in C_k}x$. This is the plain coordinate-wise mean of the *hard* assignment, not the mixture's `means_`. $d(\cdot,\cdot)$ is the chosen `metric` (Euclidean by default), and $\bar x$ is the global mean. With

    $$
    \mathrm{SSW}=\sum_{k}\sum_{x\in C_k} d(x,c_k)^2,\qquad
    \mathrm{SSB}=\sum_{k} n_k\, d(c_k,\bar x)^2
    $$

    the within- and between-cluster sums of squared distances (for the Euclidean metric $\mathrm{SSW}+\mathrm{SSB}$ is the total sum of squares).

    ### Silhouette Score

    For a point $i$ in cluster $C_{k(i)}$ (Rousseeuw, 1987),

    $$
    a(i)=\frac{1}{n_{k(i)}-1}\sum_{j\in C_{k(i)},\,j\ne i} d(i,j),\qquad
    b(i)=\min_{l\ne k(i)}\frac1{n_l}\sum_{j\in C_l} d(i,j),
    $$

    the mean distance to its own cluster and to the *nearest other* cluster. Then

    $$
    s(i)=\frac{b(i)-a(i)}{\max\{a(i),b(i)\}},\qquad \text{Silhouette}=\frac1n\sum_i s(i),
    $$

    with $s(i)=0$ for singleton clusters (and where $a(i)=b(i)=0$, as in scikit-learn). It lies in $[-1,1]$ (higher is better; 0 means overlapping clusters) and needs at least two clusters.

    ### Davies-Bouldin Index

    Davies & Bouldin (1979). With the within-cluster scatter $S_k=\frac1{n_k}\sum_{x\in C_k}d(x,c_k)$ (mean distance to the centroid) and the centroid separation $M_{kl}=d(c_k,c_l)$,

    $$
    \mathrm{DB}=\frac1K\sum_{k=1}^K\max_{l\ne k}\frac{S_k+S_l}{M_{kl}},
    $$

    the average over clusters of the similarity to the *most similar* other cluster: large when two clusters are wide and close. It lies in $[0,\infty)$ and **lower is better**.

    ### Calinski-Harabasz Score

    The variance-ratio (pseudo-$F$) statistic of Caliński & Harabasz (1974)

    $$
    \mathrm{CH}=\frac{\mathrm{SSB}/(K-1)}{\mathrm{SSW}/(n-K)},
    $$

    in $[0,\infty)$, **higher is better**.

    ### WB-Index

    $$
    \mathrm{WB}=K\,\frac{\mathrm{SSW}}{\mathrm{SSB}}
    $$

    (Zhao, Xu & Fränti, 2009; Zhao & Fränti, 2014): the same SSW/SSB as Calinski-Harabasz, with the number of clusters as a built-in penalty. In $[0,\infty)$, **lower is better**.

    ### Wemmert-Gancarski Index

    Compare each point's distance to its own centroid with its distance to the *nearest other* centroid (Wemmert, Gançarski & Korczak, 2000):

    $$
    R(x)=\frac{d(x,c_{k(x)})}{\min_{l\ne k(x)}d(x,c_l)},\qquad
    J_k=\max\Big(0,\,1-\frac1{n_k}\sum_{x\in C_k}R(x)\Big),\qquad
    \mathrm{WG}=\frac1n\sum_k n_kJ_k .
    $$

    A cluster contributes $0$ when, on average, its points are no closer to their own centroid than to another's. In $[0,1]$ ($R\ge0$ makes every $J_k\le1$), **higher is better**.

    ### DBCV (Density-Based Clustering Validation)

    DBCV (Moulavi, Jaskowiak, Campello, Zimek & Sander, 2014) is the natural index for density-based partitions such as `HDBSCAN` output (see [11 -- HDBSCAN](11_hdbscan.ipynb)), where centroid-based indices like Davies-Bouldin make no sense for non-convex clusters. For every cluster $C$, with $d_f$ the number of features:

    1. The **all-points core distance** of $x\in C$ is $a_{\text{core}}(x)=\Big(\frac1{|C|-1}\sum_{y\in C,\,y\ne x}d(x,y)^{-d_f}\Big)^{-1/d_f}$.
    2. The **mutual reachability** is $d_{\text{mreach}}(x,y)=\max\{a_{\text{core}}(x),\,a_{\text{core}}(y),\,d(x,y)\}$.
    3. A **minimum spanning tree** (MST) over $C$'s mutual-reachability graph gives the **density sparseness** $\mathrm{DSC}(C)$, the largest weight among the *internal* edges of the tree, those whose two endpoints both have degree $\ge2$ (the leaves are dropped, so one far-out point cannot dominate; with no internal edge, the largest edge of the tree).
    4. The **density separation** $\mathrm{DSPC}(C_i,C_j)$ is the smallest mutual-reachability distance between an *internal* node (MST degree $\ge2$) of $C_i$ and one of $C_j$.

    The per-cluster validity and the index are

    $$
    V(C_i)=\frac{\min_{j\ne i}\mathrm{DSPC}(C_i,C_j)-\mathrm{DSC}(C_i)}{\max\{\min_{j\ne i}\mathrm{DSPC}(C_i,C_j),\,\mathrm{DSC}(C_i)\}},\qquad
    \mathrm{DBCV}=\sum_i\frac{n_i}{n}V(C_i),
    $$

    where $n$ **includes the noise points**, which add to the denominator only. That is DBCV's own noise handling: `dbcv` takes a `noise_label` (default `-1`, HDBSCAN's convention) to find the noise points, and none of the other indices in this notebook has a notion of noise. Clusters with fewer than 2 points contribute $0$. The core distance here is the all-points one of the DBCV paper, not the $k$-NN core distance `HDBSCAN` uses internally. In $[-1,1]$, **higher is better**. The mutual-reachability graph has many tied weights, so its MST is not unique and different valid trees have different leaves: DBCV is only defined up to that choice (Beer et al., 2025), and the value can move by several tenths between valid trees, between implementations and with the order of the points. `tgmm` breaks the ties as `hdbscan.validity.validity_index` does (each point hangs from the lowest-index point already in the tree at the same distance) and reproduces its values ([Appendix A1](a2_benchmarks.ipynb)), but other implementations can differ. Compare partitions within one implementation, and do not read small differences.

    ### Dunn Index

    $$
    D=\frac{\min_{k\ne l}\,d(C_k,C_l)}{\max_{k}\,\mathrm{diam}(C_k)},\qquad
    d(C_k,C_l)=\min_{x\in C_k,\,y\in C_l}d(x,y),\quad
    \mathrm{diam}(C_k)=\max_{x,y\in C_k}d(x,y),
    $$

    the smallest between-cluster gap over the largest within-cluster diameter (Dunn, 1974). It depends on only two pairs of points, so it is very sensitive to outliers. In $[0,\infty)$, **higher is better**.

    > **Which to prefer.** In the clustering-validity benchmark of Simpson, Campello & Stojanovski (2026), the Silhouette, Calinski-Harabasz (called VRC there), WB-Index, Wemmert-Gancarski and DBCV were among the indices that performed best overall; the paper lists them with no preferred order and stresses that the best index depends on the clustering problem. The Dunn Index ranked 25th of 26 by the mean Spearman correlation with the external-index ranking of partitions on their Type 1 datasets (23rd on Type 2), and Davies-Bouldin 18th and 16th. The benchmark does not cover model-based measures such as BIC, which it names as standard practice for EM-GMMs, and it found Wemmert-Gancarski weaker on EM-GMM partitions. `tgmm` keeps Dunn for completeness and familiarity, but prefer the others, and look at several indices rather than one.

    These indices compare clusters with each other, so they need at least two: they are undefined for the one-component mixture, and the sweep below starts at $K=2$.

    **Reading the sweep below.** In practice the ideal number of clusters is where the Silhouette, Calinski-Harabasz, Wemmert-Gancarski, DBCV and Dunn indices are *maximal* and the Davies-Bouldin and WB values are *minimal*.
    """)
    return


@app.cell
def _(ClusteringMetrics, X_tensor, components_all, device, labels_by_k, torch):
    components_range = components_all[components_all >= 2]  # the indices compare clusters, so they need K >= 2
    _nk = len(components_range)
    silhouette_vals = torch.zeros(_nk, device=device)
    davies_vals = torch.zeros(_nk, device=device)
    calinski_vals = torch.zeros(_nk, device=device)
    dunn_vals = torch.zeros(_nk, device=device)
    wb_vals = torch.zeros(_nk, device=device)
    wg_vals = torch.zeros(_nk, device=device)
    dbcv_vals = torch.zeros(_nk, device=device)
    for _i, _n in enumerate(components_range):
        _lab = labels_by_k[int(_n)]
        silhouette_vals[_i] = ClusteringMetrics.silhouette_score(X_tensor, _lab, n_components=_n)
        davies_vals[_i] = ClusteringMetrics.davies_bouldin_index(X_tensor, _lab, n_components=_n)
        calinski_vals[_i] = ClusteringMetrics.calinski_harabasz_score(X_tensor, _lab, n_components=_n)
        dunn_vals[_i] = ClusteringMetrics.dunn_index(X_tensor, _lab, n_components=_n)
        wb_vals[_i] = ClusteringMetrics.wb_index(X_tensor, _lab, n_components=_n)
        wg_vals[_i] = ClusteringMetrics.wemmert_gancarski_index(X_tensor, _lab, n_components=_n)
        dbcv_vals[_i] = ClusteringMetrics.dbcv(X_tensor, _lab)
    sweep = {
        'Silhouette': (silhouette_vals, 'max', 'o-'),
        'Davies-Bouldin': (davies_vals, 'min', 'o-'),
        'Calinski-Harabasz': (calinski_vals, 'max', 'o-'),
        'Dunn': (dunn_vals, 'max', 'o-'),
        'WB-Index': (wb_vals, 'min', 'o-'),
        'Wemmert-Gancarski': (wg_vals, 'max', 'o-'),
        'DBCV': (dbcv_vals, 'max', 'o-'),
    }
    best_k = {_name: int(components_range[(_v.argmax() if _w == 'max' else _v.argmin()).item()]) for _name, (_v, _w, _f) in sweep.items()}
    return best_k, components_range, sweep


@app.cell
def _(best_k, components_range, n_components, plt, sweep):
    _names = ['Silhouette', 'Davies-Bouldin', 'Calinski-Harabasz', 'Dunn', 'WB-Index', 'Wemmert-Gancarski', 'DBCV']
    _fig, _axs = plt.subplots(4, 2, figsize=(11, 16))
    _axs = _axs.ravel()
    for _ax, _name in zip(_axs, _names):
        _vals, _dir, _fmt = sweep[_name]
        _ax.plot(components_range, _vals.cpu(), _fmt)
        _ax.axvline(x=n_components, color='k', linestyle='--', label='True # of Components')
        _ax.axvline(x=best_k[_name], color='orange', linestyle='-', label='Predicted Ideal # of Components')
        _ax.set_title(f"{_name} ({'higher' if _dir == 'max' else 'lower'} is better)")
        _ax.set_xlabel('Number of Components')
        _ax.grid(True)
    _handles, _labels = _axs[0].get_legend_handles_labels()
    _axs[-1].axis('off')  # the eighth slot holds the legend that every panel shares
    _axs[-1].legend(_handles, _labels, loc='center')
    plt.suptitle('Unsupervised Clustering Metrics for a GMM')
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(best_k, components_range, labels_by_k, mo, n_components, np, y_tensor):
    _top = int(components_range.max())
    _lab_top = labels_by_k[_top].cpu().numpy()
    _y = y_tensor.cpu().numpy()
    _pieces = np.zeros(n_components, int)  # components of the largest-K fit whose majority comes from each true blob
    for _c in np.unique(_lab_top):
        _pieces[np.bincount(_y[_lab_top == _c], minlength=n_components).argmax()] += 1

    _right = [_n for _n, _k in best_k.items() if _k == n_components]
    _edge = [_n for _n, _k in best_k.items() if _k >= _top - 1]
    _rest = {_n: _k for _n, _k in best_k.items() if _n not in _right and _n not in _edge}
    _msg = f"With the true $K={n_components}$, {' and '.join(_right) if _right else 'no index'} recover{'s' if len(_right) == 1 else ''} it in this run. "
    if _edge:
        _msg += (f"{', '.join(_edge)} run to the top of the range ($K\\ge{_top - 1}$ of at most {_top}): these indices keep rewarding finer partitions of this data, most likely because the elongated blobs "
                 f"are cut into several compact pieces that a centroid-based index scores better than one stretched cluster, whereas a mixture likelihood describes the elongation with a single covariance "
                 f"(in the $K={_top}$ fit the blobs are covered by {', '.join(str(int(_p)) for _p in _pieces)} components, in the order of the true labels: the wide flat blob and the long thin tilted one are the ones cut up). ")
    if _rest:
        _msg += "The rest pick " + ", ".join(f"{_n} $K={_k}$" for _n, _k in _rest.items()) + ". "
    _msg += "No single index should be trusted alone. (Results in the fast docs build, which caps EM at 100 iterations, can differ slightly.)"
    mo.md(_msg)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Shared options: `n_components`, `metric`, `chunk_size`

    `silhouette_score`, `davies_bouldin_index`, `calinski_harabasz_score`, `dunn_index`, `wb_index` and `wemmert_gancarski_index` share the same extra keyword arguments:

    - **`n_components`** is optional and kept for backward compatibility: the clusters are always the distinct values in `labels`, which need not be contiguous or 0-indexed. A component id that no point carries (for example a mixture component that is never the arg-max) is an empty cluster and is ignored, and passing fewer than the number of distinct labels raises a `ValueError`.
    - **`metric`** is `'euclidean'` (default), `'manhattan'`, `'cosine'`, `'mahalanobis'` (pass the precision matrix as `VI`) or, for `silhouette_score` and `dunn_index` only, `'precomputed'` (pass an $(n,n)$ distance matrix as `X`). The other four indices average points into a cluster centroid, which a precomputed distance matrix does not support, and raise a clear `ValueError`. Passing the pooled precision of a fitted `GaussianMixture` (`torch.linalg.inv` of the weighted average of `covariances_`) as `VI` gives the GMM-matched version of an index.
    - **`chunk_size`** (silhouette and Dunn only) is the row-chunk size of the pairwise-distance computation. It bounds peak memory regardless of the number of samples (default `4096`), and chunking is not an approximation: it only changes the order of the float additions, so the two silhouettes printed below agree to at most about $10^{-8}$ (float32 rounding).

    `dbcv` has its own simpler signature (`metric` and `noise_label=-1`, the label of HDBSCAN's noise points). The cell below checks, on the fitted four-component mixture, that chunking changes nothing but float32 rounding and that other metrics plug in through the same call.
    """)
    return


@app.cell
def _(
    ClusteringMetrics,
    X_tensor,
    gmms_by_k,
    labels_by_k,
    n_components,
    torch,
):
    _gmm = gmms_by_k[n_components]  # the true-K mixture of the sweep
    _labels = labels_by_k[n_components]
    _pooled = (_gmm.weights_[:, None, None] * _gmm.covariances_).sum(0)
    _VI = torch.linalg.inv(_pooled)
    print('Chunking changes nothing but float32 rounding, and other metrics plug in through the same call:')
    print(f'silhouette, default chunk_size       : {ClusteringMetrics.silhouette_score(X_tensor, _labels):.12f}')
    print(f'silhouette, chunk_size=256           : {ClusteringMetrics.silhouette_score(X_tensor, _labels, chunk_size=256):.12f}')
    print(f"silhouette, metric='manhattan'       : {ClusteringMetrics.silhouette_score(X_tensor, _labels, metric='manhattan'):.4f}")
    print(f"silhouette, metric='mahalanobis' (pooled GMM precision as VI): {ClusteringMetrics.silhouette_score(X_tensor, _labels, metric='mahalanobis', VI=_VI):.4f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Supervised Cluster Scores

    When ground-truth labels are available, a clustering can be scored against them in two ways. The **confusion matrix and the classification report** treat the clusters as predictions of the classes: they count *points* that are right or wrong, so the predicted cluster ids must first be matched to the class ids. The **partition-comparison scores** (Rand, mutual information, ...) compare two partitions as a whole, by counting *pairs* of points or through the contingency table, so cluster ids are arbitrary and no matching is needed. We start with the first kind, because the second one reuses its vocabulary of true positives, false positives and false negatives, only counted over pairs of points instead of points.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Confusion Matrix and Classification Report

    #### Understanding the confusion matrix

    The confusion matrix provides a detailed breakdown of correct and incorrect predictions for each class. Clustering algorithms assign arbitrary label numbers, so before computing it we use **label matching** (`match_predicted_to_true_labels`, the Hungarian algorithm) to align predicted cluster labels with true class labels. Without it the diagonal does not mean "correct". The first figure shows the result of the matching for the four-component mixture: a point is green when its matched cluster is its true class and red when it is not.

    `ClusteringMetrics.confusion_matrix(labels_true, labels_pred, labels=None)` indexes rows (true labels) and columns (predicted labels) by the sorted **union** of the labels present in `labels_true` and `labels_pred`, so a predicted id that never occurs in `labels_true` gets its own (all-zero) row and a column instead of being silently dropped. Pass `labels=[...]` to fix the order (and, as in scikit-learn, to ignore samples with other labels).

    The heatmap below shows the confusion matrix as percentages, normalized by the true class sizes.

    #### Classification report

    `classification_report` treats each true class $c$ one-vs-rest, with $TP_c$, $FP_c$ and $FN_c$ (the *points* of class $c$ predicted $c$, of another class predicted $c$, and of class $c$ predicted otherwise):

    $$
    \text{precision}=\frac{TP}{TP+FP},\quad
    \text{recall}=\frac{TP}{TP+FN},\quad
    F_1=\frac{2PR}{P+R},\quad
    \text{Jaccard}=\frac{TP}{TP+FP+FN},
    $$

    and also reports the **support** (the number of true instances of the class) and a `roc_auc`. Like the confusion matrix it matches predicted and true labels by *value*, so align cluster ids to class ids first. The classes are the sorted union of the true and predicted labels, and a label that is only ever predicted is listed with support 0.
    """)
    return


@app.cell
def _(
    CONF_95,
    STATUS_OK,
    X_tensor,
    gmms_by_k,
    labels_by_k,
    n_components,
    plot_gmm,
    plt,
    y_tensor,
):
    _gmm = gmms_by_k[n_components]  # the true-K mixture of the sweep
    labels_pred_1 = labels_by_k[n_components]
    _fig, _ax = plt.subplots(figsize=(6.5, 4.5))
    plot_gmm(X=X_tensor.cpu().numpy(), gmm=_gmm, true_labels=y_tensor, match_labels_to_true=True, ax=_ax, title='GMM predictions: correct and wrong assignments', show_ellipses=True, show_incorrect_predictions=True, correct_color=STATUS_OK, ellipse_fill=False, ellipse_colors='#0b0b0b', ellipse_std_devs=CONF_95)
    plt.gcf()
    return (labels_pred_1,)


@app.cell
def _(
    ClusteringMetrics,
    labels_pred_1,
    match_predicted_to_true_labels,
    plt,
    sns,
    torch,
    y_tensor,
):
    matched_pred = match_predicted_to_true_labels(y_tensor, labels_pred_1)
    cm = ClusteringMetrics.confusion_matrix(y_tensor.clone().detach().to(dtype=torch.long), matched_pred.clone().detach().to(dtype=torch.long))
    cm_np = cm.cpu().numpy().astype(float)
    cm_percent = (cm_np.T / cm_np.sum(axis=1)).T * 100
    plt.figure(figsize=(6.5, 4.5))
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues')
    plt.title('Confusion Matrix (%)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.gcf()
    return cm_np, matched_pred


@app.cell
def _(ClusteringMetrics, matched_pred, pd, torch, y_tensor):
    report = ClusteringMetrics.classification_report(y_tensor.clone().detach().to(dtype=torch.long), matched_pred.clone().detach().to(dtype=torch.long))
    report_df = pd.DataFrame(report).T
    report_df
    return (report,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **A note on `roc_auc`.** `ClusteringMetrics.roc_auc_score` is the rank-based (Mann-Whitney) AUC (Hanley & McNeil, 1982) with average ranks for ties,

    $$
    \mathrm{AUC}=\frac{\sum_{i:\,y_i=1}\operatorname{rank}(s_i)-n_+(n_++1)/2}{n_+n_-},
    $$

    so it equals `sklearn.metrics.roc_auc_score` and does not depend on the order of the samples. Inside `classification_report` it is applied to the *binary* one-vs-rest **hard** predictions, where it reduces to $(\mathrm{TPR}+\mathrm{TNR})/2$, the balanced accuracy. For a real AUC pass scores or probabilities to `roc_auc_score` directly. It is `1.0` by convention when only one class is present. The check below recomputes each class's `roc_auc` from the confusion matrix:
    """)
    return


@app.cell
def _(cm_np, report):
    _n = cm_np.sum()
    _errs = []
    for _c in range(cm_np.shape[0]):
        _tp = cm_np[_c, _c]
        _fn = cm_np[_c].sum() - _tp
        _fp = cm_np[:, _c].sum() - _tp
        _tn = _n - _tp - _fn - _fp
        _bal_acc = 0.5 * (_tp / (_tp + _fn) + _tn / (_tn + _fp))
        _errs.append(abs(_bal_acc - report[_c]['roc_auc'] if _c in report else abs(_bal_acc - report[str(_c)]['roc_auc'])))
    print(f'max |balanced accuracy from the confusion matrix - reported roc_auc| over classes: {max(_errs):.2e}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Partition-Comparison Scores: Pair Counting and Information Theory

    These scores measure the agreement between a predicted partition $V$ (`labels_pred`) and a reference partition $U$ (`labels_true`) as a whole, so unlike the confusion matrix they need no matching of the cluster ids. Most are built from the **contingency table**

    $$
    n_{ij}=|\{x:\ u(x)=i,\ v(x)=j\}|,\qquad a_i=\sum_j n_{ij},\quad b_j=\sum_i n_{ij},\quad n=\sum_{ij}n_{ij},
    $$

    with row sums $a_i$ and column sums $b_j$. Cluster labels are arbitrary, so every score in this part is invariant to relabeling the clusters.

    > **Label format.** The supervised scores build the contingency table from the distinct label values, so the ids need not be contiguous or start at 0, and a `-1` is just another label. For density-based output with noise points, decide whether to score the noise as a cluster of its own or to drop those rows first.

    #### Rand Index (RI) and Adjusted Rand Index (ARI)

    Count pairs of points (Rand, 1971). These $TP$, $TN$, $FP$ and $FN$ count *pairs*, unlike the points of the classification report: $TP$ are the pairs together in both partitions, $TN$ the pairs apart in both, and $FP$/$FN$ the disagreements (together only in the predicted / only in the true partition). Then

    $$
    \mathrm{RI}=\frac{TP+TN}{\binom n2}\in[0,1].
    $$

    The **Adjusted Rand Index** (Hubert & Arabie, 1985) subtracts the Rand index's expected value under random labeling with the same cluster sizes (the generalized hypergeometric model) and rescales:

    $$
    \mathrm{ARI}=\frac{\sum_{ij}\binom{n_{ij}}2-\Big[\sum_i\binom{a_i}2\sum_j\binom{b_j}2\Big]\Big/\binom n2}{\tfrac12\Big[\sum_i\binom{a_i}2+\sum_j\binom{b_j}2\Big]-\Big[\sum_i\binom{a_i}2\sum_j\binom{b_j}2\Big]\Big/\binom n2}.
    $$

    ARI is at most 1 (perfect agreement), about 0 for a random labeling, and negative for worse-than-chance agreement.

    #### Mutual Information (MI), NMI and AMI

    With $p_{ij}=n_{ij}/n$, $p_i=a_i/n$, $p_j=b_j/n$ and entropies $H(U)=-\sum_ip_i\ln p_i$, $H(V)=-\sum_jp_j\ln p_j$ (all in nats),

    $$
    \mathrm{MI}(U,V)=\sum_{ij}p_{ij}\ln\frac{p_{ij}}{p_i\,p_j},\qquad
    \mathrm{NMI}(U,V)=\frac{2\,\mathrm{MI}(U,V)}{H(U)+H(V)}\in[0,1].
    $$

    NMI divides by the arithmetic mean of the entropies (the normalization of Manning, Raghavan & Schütze, 2008); Strehl & Ghosh (2002) divide by the geometric mean $\sqrt{H(U)H(V)}$ instead (`average_method='geometric'`), and Vinh, Epps & Bailey (2010) compare all four normalizations, so NMI values from different packages are only comparable under the same convention. MI is non-negative and bounded by $\min\{H(U),H(V)\}$, not by 1. The **Adjusted Mutual Information** corrects MI for chance,

    $$
    \mathrm{AMI}=\frac{\mathrm{MI}-\mathbb E[\mathrm{MI}]}{\tfrac12\big(H(U)+H(V)\big)-\mathbb E[\mathrm{MI}]},
    $$

    where the expectation is the **exact** one under the permutation (hypergeometric) model of Vinh, Epps & Bailey (2010):

    $$
    \mathbb E[\mathrm{MI}]=\sum_{i,j}\ \sum_{n_{ij}=\max(1,\,a_i+b_j-n)}^{\min(a_i,\,b_j)}
    \frac{n_{ij}}{n}\ln\frac{n\,n_{ij}}{a_ib_j}\;
    \frac{a_i!\,b_j!\,(n-a_i)!\,(n-b_j)!}{n!\,n_{ij}!\,(a_i-n_{ij})!\,(b_j-n_{ij})!\,(n-a_i-b_j+n_{ij})!}.
    $$

    The summand depends only on $(a_i,b_j)$, so `tgmm` groups equal cluster sizes and evaluates each distinct pair once, vectorised over $n_{ij}$ with log-gamma in float64 (adapted from scikit-learn's `expected_mutual_information`, BSD-3). The exact expectation is exposed as `ClusteringMetrics.expected_mutual_information(contingency)`. `adjusted_mutual_info_score` and `normalized_mutual_info_score` take `average_method` (`'arithmetic'` by default, `'min'`, `'max'`, `'geometric'`) and agree with scikit-learn to about $10^{-8}$ or better. NMI is $1$ for perfect agreement and $0$ for independent labelings; AMI is nominally at most 1 and can be slightly negative.

    #### Fowlkes-Mallows Index (FMI)

    The geometric mean of pairwise precision and recall (Fowlkes & Mallows, 1983),

    $$
    \mathrm{FMI}=\sqrt{\frac{TP}{TP+FP}\cdot\frac{TP}{TP+FN}},\qquad TP=\sum_{ij}\binom{n_{ij}}2\ .
    $$

    #### Homogeneity, Completeness and V-Measure

    Homogeneity asks "does each cluster contain only one true class?", and completeness asks "is each true class kept in one cluster?" (Rosenberg & Hirschberg, 2007):

    $$
    h=1-\frac{H(U\mid V)}{H(U)},\qquad
    c=1-\frac{H(V\mid U)}{H(V)},\qquad
    V_\beta=\frac{(1+\beta)\,h\,c}{\beta\,h+c},
    $$

    with the conventions $h=1$ when $H(U)=0$ and $c=1$ when $H(V)=0$. The V-measure is their weighted harmonic mean. `beta=1.0` (the default) weighs them equally and gives $2hc/(h+c)$, which equals NMI with arithmetic normalization. `beta>1` favours completeness and `beta<1` favours homogeneity.

    #### Normalized Information Distance (NID)

    $$
    \mathrm{NID}=1-\frac{I(U;V)}{\max\{H(U),H(V)\}}
    $$

    (Vinh, Epps & Bailey, 2010) is an information-theoretic *distance* between two partitions, in $[0,1]$: **lower is better** and $0$ for identical partitions.

    #### Purity

    $$
    \mathrm{purity}=\frac1n\sum_j\max_i n_{ij}
    $$

    is the fraction of points that belong to the majority true class of their predicted cluster (Manning, Raghavan & Schütze, 2008). Splitting a cluster never lowers it (a cluster per point has purity 1), so it does not penalise extra clusters: only compare it at the same $K$.

    **Interpretation guidelines**

    - **Higher is better:** RI, ARI, MI, NMI, AMI, FMI, homogeneity, completeness, V-measure and purity. **Lower is better:** NID.
    - **Range $[0,1]$:** RI, NMI, FMI, homogeneity, completeness, V-measure, purity and NID (AMI is nominally in $[0,1]$ and can dip slightly below 0 for near-random labelings).
    - **Other ranges:** ARI can be negative; MI is non-negative but not capped at 1.
    - **Perfect clustering:** RI, ARI, NMI, AMI, FMI, homogeneity, completeness, V-measure and purity all equal 1, and NID equals 0.
    """)
    return


@app.cell
def _(
    CONF_95,
    ClusteringMetrics,
    STATUS_OK,
    X_tensor,
    gmms_by_k,
    labels_pred_1,
    n_components,
    plot_gmm,
    plt,
    torch,
    y_tensor,
):
    _yt = y_tensor.clone().detach().to(dtype=torch.long)
    _yp = labels_pred_1.clone().detach().to(dtype=torch.long)
    _cont = ClusteringMetrics.confusion_matrix(_yt, _yp).to(torch.float64)  # true classes by predicted clusters: the contingency table (both use the ids 0-3 here)
    _n = _cont.sum()
    _a, _b = _cont.sum(1), _cont.sum(0)
    _H = lambda c: -(c / _n * torch.log(c / _n)).sum()
    _HU, _HV = _H(_a), _H(_b)
    _mi = ClusteringMetrics.mutual_info_score(_yt, _yp)
    _emi = ClusteringMetrics.expected_mutual_information(_cont)
    _ami_by_hand = (_mi - _emi) / (0.5 * (_HU + _HV) - _emi)
    _h = ClusteringMetrics.homogeneity_score(_yt, _yp)
    _c = ClusteringMetrics.completeness_score(_yt, _yp)
    _rows = [
        ('MI', _mi),
        ('E[MI] (exact, hypergeometric)', _emi),
        ('AMI, by hand from MI, E[MI], H(U), H(V)', float(_ami_by_hand)),
        ('AMI, adjusted_mutual_info_score', ClusteringMetrics.adjusted_mutual_info_score(_yt, _yp)),
        ('NMI', ClusteringMetrics.normalized_mutual_info_score(_yt, _yp)),
        ('V-measure, beta=1 (equals NMI)', ClusteringMetrics.v_measure_score(_yt, _yp)),
        ('V-measure, beta=0.5 (favours homogeneity)', ClusteringMetrics.v_measure_score(_yt, _yp, beta=0.5)),
        ('V-measure, beta=2 (favours completeness)', ClusteringMetrics.v_measure_score(_yt, _yp, beta=2.0)),
        ('homogeneity h', _h),
        ('completeness c', _c),
        ('NID (lower is better)', ClusteringMetrics.normalized_information_distance(_yt, _yp)),
        ('purity', ClusteringMetrics.purity_score(_yt, _yp)),
    ]
    # the clustering that the scores describe (the true-K mixture of the sweep) on the left, the scores on the right
    _fig = plt.figure(figsize=(11, 4.8))
    _gs = _fig.add_gridspec(1, 2, width_ratios=[1.0, 0.95], wspace=0.06)
    _ax = _fig.add_subplot(_gs[0, 0])
    plot_gmm(X=X_tensor.cpu().numpy(), gmm=gmms_by_k[n_components], true_labels=y_tensor, match_labels_to_true=True, ax=_ax, title='GMM predictions: correct and wrong assignments', show_ellipses=True, show_incorrect_predictions=True, correct_color=STATUS_OK, ellipse_fill=False, ellipse_colors='#0b0b0b', ellipse_std_devs=CONF_95)
    _ax_table = _fig.add_subplot(_gs[0, 1])
    _ax_table.axis('off')
    _table = _ax_table.table(cellText=[[_name, f'{float(_value):.4f}'] for _name, _value in _rows], colLabels=['score', 'value'], colWidths=[0.78, 0.22],
                             cellLoc='left', colLoc='left', loc='center', edges='horizontal')
    _table.auto_set_font_size(False)
    _table.set_fontsize(8.5)
    _table.scale(1, 1.7)
    for (_r, _), _cell in _table.get_celld().items():
        _cell.set_edgecolor('0.8')
        _cell.set_linewidth(0.6)
        if _r == 0:
            _cell.set_text_props(fontweight='bold')
    _ax_table.set_title('Partition-comparison scores of this clustering')
    plt.gcf()
    return


@app.cell
def _(
    ClusteringMetrics,
    GaussianMixture,
    MAX_ITER,
    SEED,
    X_tensor,
    device,
    n_components,
    n_features,
    pd,
    y_tensor,
):
    _rows = []
    for _cov_type in ['full', 'diag', 'spherical', 'tied_full']:
        _g = GaussianMixture(n_features=n_features, n_components=n_components, covariance_type=_cov_type, max_iter=MAX_ITER, init_means='kmeans', device=device, random_state=SEED).fit(X_tensor)
        _lab = _g.predict(X_tensor)
        _rows.append({
            'covariance_type': _cov_type,
            'silhouette': ClusteringMetrics.silhouette_score(X_tensor, _lab, n_components=n_components),
            'davies_bouldin': ClusteringMetrics.davies_bouldin_index(X_tensor, _lab, n_components=n_components),
            'log_likelihood': _g.score(X_tensor) * X_tensor.shape[0],
            'bic': _g.bic(X_tensor),
            'aic': _g.aic(X_tensor),
            'ARI': ClusteringMetrics.adjusted_rand_score(y_tensor.long(), _lab.long()),
        })
    pd.DataFrame(_rows).set_index('covariance_type')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparing Distributions

    The indices and scores above judge one fitted model. Sometimes the question is how far apart two *distributions* are: a fit and the truth, two fits of the same data, or a model and a sample. `tgmm` offers eight ways, which differ in what they need (the parameters of two mixtures, or just samples), in whether they are symmetric or a metric, and in what they react to. The Monte Carlo KL divergence is in `ClusteringMetrics` and returns a float; the other seven are in `tgmm.divergences` and return 0-dimensional tensors, so `float(...)` gives a number. Throughout, the reference $P$ is the four-component mixture of the sweep and $Q_K$ the $K$-component one, so every measure compares the same pairs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### KL Divergence

    The **KL divergence** $D_{KL}(P\parallel Q)$ (Kullback & Leibler, 1951) measures how a distribution $P$ diverges from a reference distribution $Q$:

    $$
    D_{KL}(P\parallel Q)=\int p(x)\log\frac{p(x)}{q(x)}\,dx=\mathbb E_{x\sim p}\big[\log p(x)-\log q(x)\big].
    $$

    It has no closed form for mixtures, so `ClusteringMetrics.kl_divergence_gmm(gmm_p, gmm_q, n_samples=10000)` estimates it by Monte Carlo,

    $$
    D_{KL}(P\parallel Q)\approx\frac1N\sum_{i=1}^N\big[\log p(x_i)-\log q(x_i)\big],\qquad x_i\sim P,
    $$

    averaging over samples drawn from the first mixture. Properties:

    - $D_{KL}(P\parallel Q)=0$ when $P=Q$, and it is always non-negative.
    - It is **asymmetric**: $D_{KL}(P\parallel Q)\ne D_{KL}(Q\parallel P)$ in general.
    - The Monte Carlo estimate has noise proportional to $1/\sqrt{N}$ (`n_samples`).
    - **Lower values** indicate more similar distributions.

    The comparison of all the measures at the end of this section keeps the reference mixture $P$ fixed at the true number of components and varies the number of components of the test mixture $Q$. The cell below compares the two directions and the Monte Carlo noise for the largest mixture of the sweep.
    """)
    return


@app.cell
def _(ClusteringMetrics, components_all, gmms_by_k, n_components, torch):
    # the K = 4 reference against the largest mixture of the sweep: both directions, and the Monte Carlo noise
    _top = int(components_all[-1])
    _p, _q = gmms_by_k[n_components], gmms_by_k[_top]
    torch.manual_seed(0)
    _pq = ClusteringMetrics.kl_divergence_gmm(_p, _q, n_samples=10000)
    _qp = ClusteringMetrics.kl_divergence_gmm(_q, _p, n_samples=10000)
    _small = torch.tensor([ClusteringMetrics.kl_divergence_gmm(_p, _q, n_samples=100) for _ in range(20)])
    _large = torch.tensor([ClusteringMetrics.kl_divergence_gmm(_p, _q, n_samples=10000) for _ in range(20)])
    print(f'KL({n_components}-component || {_top}-component) = {_pq:.4f}   KL({_top}-component || {n_components}-component) = {_qp:.4f}   (asymmetric)')
    print(f'std of the estimate over 20 repeats: n_samples=100 -> {_small.std():.4f}, n_samples=10000 -> {_large.std():.4f}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Between Mixtures: Jensen-Shannon, L2, Cauchy-Schwarz and Mixture-Wasserstein

    These four read the weights, means and covariances of two fitted mixtures (any covariance type, and only the active components of a Gibbs-mode fit).

    **Jensen-Shannon** (`jensen_shannon_gmm`; Lin, 1991) symmetrises KL through the midpoint $M=\tfrac12(P+Q)$,

    $$
    \mathrm{JS}(P,Q)=\tfrac12D_{KL}(P\parallel M)+\tfrac12D_{KL}(Q\parallel M)\in[0,\ln2],
    $$

    so it is symmetric and bounded, and, like KL, it is estimated by Monte Carlo, here from samples of both mixtures.

    **L2 distance and Cauchy-Schwarz divergence** (`l2_distance_gmm`, `cauchy_schwarz_divergence_gmm`; the latter in closed form for mixtures by Kampa, Hasanbelliu & Principe, 2011) need no sampling at all, because the integral of the product of two Gaussians is again a Gaussian density, $\int\mathcal N(x;\mu_1,\Sigma_1)\,\mathcal N(x;\mu_2,\Sigma_2)\,dx=\mathcal N(\mu_1-\mu_2;0,\Sigma_1+\Sigma_2)$. For $P=\sum_i\pi_i\mathcal N(\mu_i,\Sigma_i)$ and $Q=\sum_j\rho_j\mathcal N(\nu_j,\Gamma_j)$ this gives $\int pq=\sum_{i,j}\pi_i\rho_j\,\mathcal N(\mu_i-\nu_j;0,\Sigma_i+\Gamma_j)$, and

    $$
    \|p-q\|_2=\Big(\int p^2+\int q^2-2\int pq\Big)^{1/2},\qquad
    D_{CS}(P,Q)=-\ln\frac{\int pq}{\sqrt{\int p^2\int q^2}}.
    $$

    The L2 distance is a metric but has the units of a density, so it grows when the components get narrower. $D_{CS}\ge0$ is unchanged when both distributions are rescaled together, but it is not a metric: a search over random triples of one-dimensional Gaussians finds violations of the triangle inequality, also for its square root.

    **Mixture-Wasserstein** (`mixture_wasserstein_gmm`; Delon & Desolneux, 2020) restricts optimal transport to couplings that are themselves Gaussian mixtures. The problem then reduces to a small transport problem between the components, with the closed-form Wasserstein distance between two Gaussians (Dowson & Landau, 1982) as the cost:

    $$
    \mathrm{MW}_2^2(P,Q)=\min_{w\in\Pi(\pi,\rho)}\sum_{i,j}w_{ij}\,W_2^2\big(\mathcal N(\mu_i,\Sigma_i),\mathcal N(\nu_j,\Gamma_j)\big),\qquad
    W_2^2=\|\mu-\nu\|^2+\operatorname{tr}\Big(\Sigma+\Gamma-2\big(\Sigma^{1/2}\Gamma\Sigma^{1/2}\big)^{1/2}\Big),
    $$

    where $\Pi(\pi,\rho)$ are the nonnegative matrices with row sums $\pi$ and column sums $\rho$. It is a metric on Gaussian mixtures (their Proposition 5), needs no samples, and is never smaller than the Wasserstein distance between the two densities, $W_2\le\mathrm{MW}_2$ (Proposition 6). Unlike L2 and Jensen-Shannon, which stop growing once the mixtures no longer overlap, it keeps growing with the distance between the components; `return_plan=True` also returns the optimal coupling of the components.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Between Samples: Sinkhorn Divergence, MMD and Energy Distance

    These three only need two point clouds $x_1,\dots,x_n$ and $y_1,\dots,y_m$, so they compare the data with a draw from a fitted mixture just as well as two mixtures.

    **Sinkhorn divergence** (`sinkhorn_divergence`; Genevay, Peyre & Cuturi, 2018; Feydy et al., 2019). With the cost $c(x,y)=\|x-y\|^2$, entropic optimal transport between the two empirical distributions $\alpha$ and $\beta$ is

    $$
    \mathrm{OT}_\varepsilon(\alpha,\beta)=\min_\pi\ \langle c,\pi\rangle+\varepsilon\,\mathrm{KL}(\pi\,|\,\alpha\otimes\beta),
    $$

    which Sinkhorn's matrix-scaling iterations solve fast (Cuturi, 2013; `tgmm` runs them in the log domain, so a small $\varepsilon$ does not underflow). The entropy biases the value, so the divergence subtracts the two self terms:

    $$
    S_\varepsilon(\alpha,\beta)=\mathrm{OT}_\varepsilon(\alpha,\beta)-\tfrac12\mathrm{OT}_\varepsilon(\alpha,\alpha)-\tfrac12\mathrm{OT}_\varepsilon(\beta,\beta).
    $$

    It is $0$ exactly when $\alpha=\beta$ and positive otherwise, it needs no kernel bandwidth, and $\varepsilon$ sets the scale at which the shape of the clouds matters: as $\varepsilon\to0$ it tends to the squared Wasserstein distance $W_2^2$, and as $\varepsilon\to\infty$ to the squared distance between the two means (Feydy et al., eq. 4). The default $\varepsilon$ is 5% of the mean squared distance between the clouds. The result is differentiable with respect to the points, so it can serve as a loss, and the cost matrices are dense (memory $O(nm)$), so subsample large clouds.

    **MMD** (`mmd`; Gretton et al., 2012) is the distance between the two samples' mean embeddings in the feature space of a kernel. With the Gaussian kernel $k(x,y)=\exp(-\|x-y\|^2/2\sigma^2)$,

    $$
    \mathrm{MMD}^2=\mathbb E\,k(X,X')+\mathbb E\,k(Y,Y')-2\,\mathbb E\,k(X,Y),
    $$

    estimated by sample averages (`unbiased=True` leaves the diagonal out of the two within-sample averages, which is unbiased but can be negative). The kernel is characteristic, so $\mathrm{MMD}=0$ only for equal distributions. The bandwidth $\sigma$ is the median distance between the points of the pooled sample (Gretton et al., Sec. 8), which matters: a much smaller $\sigma$ sees only the nearest neighbours and a much larger one only the means.

    **Energy distance** (`energy_distance`; Szekely & Rizzo, 2013) has no parameter to tune,

    $$
    D^2(X,Y)=2\,\mathbb E\|X-Y\|-\mathbb E\|X-X'\|-\mathbb E\|Y-Y'\|\ \ge0,\qquad D=\sqrt{D^2},
    $$

    with the expectations replaced by averages of Euclidean distances. It equals the MMD of the kernel $-\|x-y\|$, is $0$ only for equal distributions in any dimension, and in one dimension it is the distance `scipy.stats.energy_distance` returns.
    """)
    return


@app.cell
def _(
    ClusteringMetrics,
    FAST,
    SEED,
    cauchy_schwarz_divergence_gmm,
    components_all,
    energy_distance,
    gmms_by_k,
    jensen_shannon_gmm,
    l2_distance_gmm,
    mixture_wasserstein_gmm,
    mmd,
    n_components,
    sinkhorn_divergence,
    torch,
):
    n_dist = 500 if FAST else 2000  # points per sample for the sample-based measures
    dist_names = ['KL', 'Jensen-Shannon', 'L2', 'Cauchy-Schwarz', 'Mixture-Wasserstein', 'Sinkhorn', 'MMD', 'Energy']
    dist_vals = {_n: [] for _n in dist_names}
    dist_samples = {}
    _ref = gmms_by_k[n_components]  # P: the true-K mixture of the sweep
    torch.manual_seed(SEED)
    dist_ref_sample, _ = _ref.sample(n_dist)
    for _k in components_all:
        _q = gmms_by_k[int(_k)]  # Q_K
        _y, _ = _q.sample(n_dist)
        dist_samples[int(_k)] = _y
        dist_vals['KL'].append(ClusteringMetrics.kl_divergence_gmm(_ref, _q, n_samples=10000))
        dist_vals['Jensen-Shannon'].append(float(jensen_shannon_gmm(_ref, _q, n_samples=10000)))
        dist_vals['L2'].append(float(l2_distance_gmm(_ref, _q)))
        dist_vals['Cauchy-Schwarz'].append(float(cauchy_schwarz_divergence_gmm(_ref, _q)))
        dist_vals['Mixture-Wasserstein'].append(float(mixture_wasserstein_gmm(_ref, _q)))
        dist_vals['Sinkhorn'].append(float(sinkhorn_divergence(dist_ref_sample, _y)))
        dist_vals['MMD'].append(float(mmd(dist_ref_sample, _y)))
        dist_vals['Energy'].append(float(energy_distance(dist_ref_sample, _y)))
    return dist_names, dist_ref_sample, dist_samples, dist_vals, n_dist


@app.cell
def _(components_all, dist_names, dist_vals, n_components, plt):
    _titles = {'KL': 'KL divergence KL(P || Q)', 'Jensen-Shannon': 'Jensen-Shannon divergence', 'L2': 'L2 distance', 'Cauchy-Schwarz': 'Cauchy-Schwarz divergence',
               'Mixture-Wasserstein': 'Mixture-Wasserstein MW2', 'Sinkhorn': 'Sinkhorn divergence', 'MMD': 'MMD squared (Gaussian kernel)', 'Energy': 'Energy distance'}
    _fig, _axs = plt.subplots(4, 2, figsize=(11, 12))
    for _ax, _name in zip(_axs.ravel(), dist_names):
        _ax.plot(components_all, dist_vals[_name], 'o-')
        _ax.axvline(x=n_components, color='k', linestyle='--', label='True # of Components')
        _ax.set_title(_titles[_name])
        _ax.set_xlabel('Number of Components of Q')
        _ax.grid(True)
    _axs[0, 0].legend(loc='upper right')
    plt.suptitle('Distances between the true-K mixture P and the K-component mixture Q')
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.gcf()
    return


@app.cell
def _(components_all, dist_vals, pd):
    pd.DataFrame(dist_vals, index=pd.Index([int(_k) for _k in components_all], name='K'))
    return


@app.cell(hide_code=True)
def _(components_all, dist_vals, mo, n_components, n_dist):
    _ks = [int(_k) for _k in components_all]
    _at = {_k: _i for _i, _k in enumerate(_ks)}
    _closed = ['L2', 'Cauchy-Schwarz', 'Mixture-Wasserstein']
    _mc = ['KL', 'Jensen-Shannon']
    _sampled = ['Sinkhorn', 'MMD', 'Energy']
    _peak = {_n: _ks[max(range(len(_ks)), key=lambda _i: _v[_i])] for _n, _v in dist_vals.items()}
    _at_one = [_n for _n, _k in _peak.items() if _k == _ks[0]]
    _elsewhere = {_n: _k for _n, _k in _peak.items() if _k != _ks[0]}
    _msg = (f"At the true $K={n_components}$ the reference is compared with itself: the closed forms ({', '.join(_closed)}) are $0$ up to rounding "
            f"(at most {max(dist_vals[_n][_at[n_components]] for _n in _closed):.1e}) and KL and Jensen-Shannon are {max(abs(dist_vals[_n][_at[n_components]]) for _n in _mc):.1e}, because both terms are scored under the same model. "
            f"The sample-based measures compare two independent samples of {n_dist} points of the same mixture instead, so they sit at a noise floor "
            f"(Sinkhorn {dist_vals['Sinkhorn'][_at[n_components]]:.4f}, MMD$^2$ {dist_vals['MMD'][_at[n_components]]:.5f}, energy {dist_vals['Energy'][_at[n_components]]:.4f}, against "
            f"{dist_vals['Sinkhorn'][0]:.3f}, {dist_vals['MMD'][0]:.4f} and {dist_vals['Energy'][0]:.3f} for the one-component mixture): differences below that floor are noise. ")
    _msg += (f"{', '.join(_at_one)} {'is' if len(_at_one) == 1 else 'are'} largest for the one-component mixture"
             + (f"; the others peak at {', '.join(f'{_n} $K={_k}$' for _n, _k in _elsewhere.items())}. " if _elsewhere else ". "))
    _top = _ks[-1]
    _rel = {_n: dist_vals[_n][_at[_top]] / dist_vals[_n][0] for _n in _mc + _closed}
    _msg += (f"The mixture-based measures disagree about the {_top}-component mixture, which has more components than $P$. Relative to the one-component mixture, "
             f"KL falls to {_rel['KL']:.1%}, Jensen-Shannon to {_rel['Jensen-Shannon']:.1%}, L2 to {_rel['L2']:.1%} and Cauchy-Schwarz to {_rel['Cauchy-Schwarz']:.1%}, "
             f"but Mixture-Wasserstein only to {_rel['Mixture-Wasserstein']:.0%}: it compares the components, not just the densities, so a good density fit whose components do not match "
             "those of $P$ is still far away. Use it to compare mixtures with the same structure, and KL, Jensen-Shannon, L2 or Cauchy-Schwarz to compare densities. "
             "In general the measures react to different things: KL to the density ratio, L2 and Cauchy-Schwarz to the overlap of the densities (absolute and relative to their size), "
             "Mixture-Wasserstein to how far the components have to move.")
    mo.md(_msg)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The Regularisation of the Sinkhorn Divergence

    $\varepsilon$ is the one parameter of the Sinkhorn divergence. The table compares the sample of $P$ with the sample of the one-component mixture $Q_1$ for $\varepsilon$ from a small to a very large multiple of the mean squared distance between the two clouds, together with the two limits: the exact squared Wasserstein distance $W_2^2$ (for two samples of the same size with uniform weights the optimal transport is an assignment problem) and the squared distance between the means.
    """)
    return


@app.cell
def _(dist_ref_sample, dist_samples, pd, sinkhorn_divergence, torch):
    from scipy.optimize import linear_sum_assignment as _assign
    _x = dist_ref_sample
    _y = dist_samples[1].to(_x.device)  # the sample of the one-component mixture
    _cost = (torch.cdist(_x, _y, compute_mode='donot_use_mm_for_euclid_dist') ** 2).double().cpu().numpy()
    _scale = float(_cost.mean())
    _r, _c = _assign(_cost)  # exact optimal transport between two uniform samples of the same size
    _rows = [(f'{_m:g} x mean cost', float(sinkhorn_divergence(_x, _y, epsilon=_m * _scale, max_iter=5000))) for _m in (0.05, 0.25, 1, 5, 50, 1000)]
    _rows.append(('limit epsilon -> 0: squared Wasserstein W2^2', float(_cost[_r, _c].mean())))
    _rows.append(('limit epsilon -> infinity: squared distance between the means', float(((_x.mean(0) - _y.mean(0)) ** 2).sum())))
    pd.DataFrame(_rows, columns=['epsilon', 'Sinkhorn divergence'])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    - Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716-723. doi:10.1109/TAC.1974.1100705
    - Beer, A., Krieger, L., Weber, P., Ritzert, M., Assent, I. & Plant, C. (2025). Internal evaluation of density-based clusterings with noise. arXiv:2503.00127.
    - Biernacki, C., Celeux, G. & Govaert, G. (2000). Assessing a mixture model for clustering with the integrated completed likelihood. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 22(7), 719-725. doi:10.1109/34.865189
    - Bouveyron, C., Celeux, G., Murphy, T. B. & Raftery, A. E. (2019). *Model-Based Clustering and Classification for Data Science: With Applications in R*. Cambridge University Press, Sec. 2.6. doi:10.1017/9781108644181
    - Caliński, T. & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1-27. doi:10.1080/03610927408827101
    - Cuturi, M. (2013). Sinkhorn distances: lightspeed computation of optimal transport. *Advances in Neural Information Processing Systems 26*. arXiv:1306.0895.
    - Davies, D. L. & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224-227. doi:10.1109/TPAMI.1979.4766909
    - Delon, J. & Desolneux, A. (2020). A Wasserstein-type distance in the space of Gaussian mixture models. *SIAM Journal on Imaging Sciences*, 13(2), 936-970. doi:10.1137/19M1301047
    - Dowson, D. C. & Landau, B. V. (1982). The Fréchet distance between multivariate normal distributions. *Journal of Multivariate Analysis*, 12(3), 450-455. doi:10.1016/0047-259X(82)90077-X
    - Dunn, J. C. (1974). Well-separated clusters and optimal fuzzy partitions. *Journal of Cybernetics*, 4(1), 95-104. doi:10.1080/01969727408546059
    - Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S.-I., Trouvé, A. & Peyré, G. (2019). Interpolating between optimal transport and MMD using Sinkhorn divergences. *Proceedings of AISTATS 2019*. arXiv:1810.08278.
    - Fowlkes, E. B. & Mallows, C. L. (1983). A method for comparing two hierarchical clusterings. *Journal of the American Statistical Association*, 78(383), 553-569. doi:10.1080/01621459.1983.10478008
    - Genevay, A., Peyré, G. & Cuturi, M. (2018). Learning generative models with Sinkhorn divergences. *Proceedings of AISTATS 2018*. arXiv:1706.00292.
    - Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B. & Smola, A. (2012). A kernel two-sample test. *Journal of Machine Learning Research*, 13, 723-773.
    - Hanley, J. A. & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29-36. doi:10.1148/radiology.143.1.7063747
    - Hubert, L. & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193-218. doi:10.1007/BF01908075
    - Kampa, K., Hasanbelliu, E. & Príncipe, J. C. (2011). Closed-form Cauchy-Schwarz PDF divergence for mixture of Gaussians. *Proceedings of the International Joint Conference on Neural Networks (IJCNN)*, 2578-2585. doi:10.1109/IJCNN.2011.6033555
    - Keribin, C. (2000). Consistent estimation of the order of mixture models. *Sankhyā, Series A*, 62(1), 49-66.
    - Kullback, S. & Leibler, R. A. (1951). On information and sufficiency. *Annals of Mathematical Statistics*, 22(1), 79-86. doi:10.1214/aoms/1177729694
    - Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE Transactions on Information Theory*, 37(1), 145-151. doi:10.1109/18.61115
    - Manning, C. D., Raghavan, P. & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press, Sec. 16.3. doi:10.1017/CBO9780511809071
    - McLachlan, G. & Peel, D. (2000). *Finite Mixture Models*. Wiley, Sec. 6.10.
    - Moulavi, D., Jaskowiak, P. A., Campello, R. J. G. B., Zimek, A. & Sander, J. (2014). Density-based clustering validation. *Proceedings of the SIAM International Conference on Data Mining*, 839-847. doi:10.1137/1.9781611973440.96
    - Rand, W. M. (1971). Objective criteria for the evaluation of clustering methods. *Journal of the American Statistical Association*, 66(336), 846-850. doi:10.1080/01621459.1971.10482356
    - Rosenberg, A. & Hirschberg, J. (2007). V-measure: a conditional entropy-based external cluster evaluation measure. *Proceedings of EMNLP-CoNLL*, 410-420.
    - Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53-65. doi:10.1016/0377-0427(87)90125-7
    - Schwarz, G. (1978). Estimating the dimension of a model. *Annals of Statistics*, 6(2), 461-464. doi:10.1214/aos/1176344136
    - Simpson, C., Campello, R. J. G. B. & Stojanovski, E. (2026). Benchmarking of clustering validity measures revisited. *Statistical Analysis and Data Mining*, 19(1), e70061. doi:10.1002/sam.70061 (arXiv:2511.05983)
    - Strehl, A. & Ghosh, J. (2002). Cluster ensembles: a knowledge reuse framework for combining multiple partitions. *Journal of Machine Learning Research*, 3, 583-617.
    - Székely, G. J. & Rizzo, M. L. (2013). Energy statistics: a class of statistics based on distances. *Journal of Statistical Planning and Inference*, 143(8), 1249-1272. doi:10.1016/j.jspi.2013.03.018
    - Vinh, N. X., Epps, J. & Bailey, J. (2010). Information theoretic measures for clusterings comparison: variants, properties, normalization and correction for chance. *Journal of Machine Learning Research*, 11, 2837-2854.
    - Wemmert, C., Gançarski, P. & Korczak, J. J. (2000). A collaborative approach to combine multiple learning methods. *International Journal on Artificial Intelligence Tools*, 9(1), 59-78. doi:10.1142/S0218213000000069
    - Zhao, Q. & Fränti, P. (2014). WB-index: a sum-of-squares based index for cluster validity. *Data & Knowledge Engineering*, 92, 77-89. doi:10.1016/j.datak.2014.07.008
    - Zhao, Q., Xu, M. & Fränti, P. (2009). Sum-of-squares based cluster validity index and significance analysis. *Adaptive and Natural Computing Algorithms (ICANNGA 2009)*, 313-322. doi:10.1007/978-3-642-04921-7_32
    """)
    return


if __name__ == "__main__":
    app.run()
