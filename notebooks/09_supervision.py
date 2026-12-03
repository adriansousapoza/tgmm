# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "marimo",
#     "tgmm",
#     "torch; sys_platform != 'emscripten'",
#     "numpy",
#     "matplotlib",
#     "scikit-learn",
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Supervised, Semi-Supervised and Positive-Unlabeled Fitting

    `fit(X, labels=...)` turns the same `GaussianMixture` into a supervised, a semi-supervised or (through `PositiveUnlabeledMixture`) a positive-unlabeled learner, depending on how many labels you have: with every row labelled the fit is a single closed-form M-step, with `-1` marking unknown rows it is semi-supervised EM, and when only positives are ever labelled it is positive-unlabeled learning (Elkan & Noto, 2008). All three parts use the four blobs of the other tutorials, one class per blob.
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

    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    from tgmm import ClusteringMetrics, GaussianMixture, PositiveUnlabeledMixture, confidence_ellipse_std_devs, gmm_proxy, plot_gmm
    from tutorial_data import make_default_data

    # --- figure style (see notebooks/README.md) ---
    DOCS_RC = {'figure.dpi': 100, 'figure.titlesize': 12, 'axes.titlesize': 10.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
               'legend.fontsize': 8, 'lines.linewidth': 1.4, 'lines.markersize': 5}
    plt.rcParams.update(DOCS_RC)
    # n_init > 1 reports which random states it uses, and a run that uses its whole budget reports that it did not converge: expected below
    warnings.filterwarnings('ignore', message='.*n_init.*')
    warnings.filterwarnings('ignore', message='.*Best result from random_state.*')
    warnings.filterwarnings('ignore', message='.*did not converge.*')
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    CONF_95 = confidence_ellipse_std_devs(0.95)  # one 95% confidence region per component (not "2 standard deviations")

    X_tensor, y_tensor = make_default_data(SEED, device=device)
    X = X_tensor.cpu().numpy()
    y_true = y_tensor.cpu().numpy()
    return (
        CONF_95,
        ClusteringMetrics,
        GaussianMixture,
        PositiveUnlabeledMixture,
        SEED,
        gmm_proxy,
        X,
        X_tensor,
        device,
        np,
        plot_gmm,
        plt,
        torch,
        y_tensor,
        y_true,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1: supervised fitting

    Write $c_i$ for the known class of point $i$ and give each class its own component, $k = c_i$. The responsibilities are then not estimated, they are *given*:

    $$
    r_{ik} = \mathbb{1}[c_i = k].
    $$

    With one-hot $r_{ik}$ the E-step no longer depends on the parameters, so the M-step is a fixed point and a single pass finishes the fit. For `covariance_type='full'` it reads

    $$
    \pi_k = \frac{n_k}{n},\qquad
    \mu_k = \frac{1}{n_k}\sum_{i:\,c_i=k} x_i,\qquad
    \Sigma_k = \frac{1}{n_k}\sum_{i:\,c_i=k}(x_i-\mu_k)(x_i-\mu_k)^{\top},
    $$

    the class proportion, mean and covariance of each class. This maximises the complete-data log-likelihood $\sum_i \log \pi_{c_i}\,\mathcal N(x_i\mid\mu_{c_i},\Sigma_{c_i})$ of a generative classifier (quadratic discriminant analysis for `full`, linear discriminant analysis for `tied_full`); the other covariance types use their usual M-step on the same one-hot responsibilities (see [02 -- Covariance Types](02_covariance_types.ipynb)). It is where CEM ([08 -- EM Variants](08_cem_stochastic_em.ipynb)) ends up when it is started from the correct partition. Priors, if given, are applied in the same M-step.

    ```python
    gmm = GaussianMixture(n_components=4).fit(X, labels=y)
    ```

    `n_components` must equal the number of distinct labels, the label values need not be contiguous (`classes_` records them), and `predict` returns a component index while `predict_class` returns the original label. They coincide here.
    """)
    return


@app.cell
def _(CONF_95, GaussianMixture, X, X_tensor, plot_gmm, plt, y_tensor):
    gmm_sup = GaussianMixture(n_components=4)
    gmm_sup.fit(X_tensor, labels=y_tensor)
    plot_gmm(X=X, gmm=gmm_sup, title='Supervised fit: one Gaussian per class', ellipse_std_devs=CONF_95, legend=False)
    plt.gcf()
    return (gmm_sup,)


@app.cell
def _(X, gmm_sup, mo, np, y_true):
    _pi = np.array([(y_true == _c).mean() for _c in range(4)])
    _mu = np.stack([X[y_true == _c].mean(0) for _c in range(4)])
    _S = np.stack([np.cov(X[y_true == _c].T, bias=True) for _c in range(4)])
    _d = lambda a, b: float(abs(a.cpu().numpy() - b).max())
    mo.md(f"""
    The fit took {gmm_sup.n_iter_} iteration (`converged_` is {gmm_sup.converged_}), and it is the closed form above: the largest difference from the class proportions is {_d(gmm_sup.weights_, _pi):.1e}, from the class means {_d(gmm_sup.means_, _mu):.1e} and from the class covariances {_d(gmm_sup.covariances_, _S):.1e}. The differences are of the order of `reg_covar` (default $10^{{-6}}$), which is added to every covariance diagonal for numerical stability.
    """)
    return


@app.cell
def _(
    ClusteringMetrics,
    GaussianMixture,
    SEED,
    X_tensor,
    gmm_sup,
    mo,
    y_tensor,
):
    _em = GaussianMixture(n_components=4, random_state=SEED).fit(X_tensor)
    _ari = lambda g: ClusteringMetrics.adjusted_rand_score(y_tensor, g.predict(X_tensor))
    mo.md(f"""
    For comparison, plain unsupervised EM from the default k-means start finds almost the same mixture here: mean log-likelihood {_em.score(X_tensor):.4f} against {gmm_sup.score(X_tensor):.4f} for the supervised fit, and an adjusted Rand index against the true blobs of {_ari(_em):.3f} against {_ari(gmm_sup):.3f}. When the blobs are this well identified, the labels mostly tell you *which component is which class*, which an unsupervised fit cannot. The next part is about what happens when only some rows have labels, or the fit is started badly.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2: semi-supervised fitting

    Let the classes be $c\in\{1,\dots,C\}$ (`classes_`, the sorted distinct label values). The $K$ components are partitioned into contiguous **blocks** $B_c$, one per class: with `components_per_class=m` every class owns $m$ components (the default is one, as above), and with a dict class $c$ owns `components_per_class[c]` of them (the idea of mclust's MclustDA). An observation *without* a label has the ordinary mixture density, and one with known class $c$ has the restriction of that sum to its block:

    $$
    p(x)=\sum_{k=1}^{K}\pi_kf_k(x),\qquad p(x,c)=\sum_{k\in B_c}\pi_kf_k(x).
    $$

    With $L$ the labeled rows (class $c_i$ for $i\in L$) and $U$ the unlabeled ones, the semi-supervised log-likelihood is

    $$
    \ell_\text{SS}(\theta)=\sum_{i\in L}\log\sum_{k\in B_{c_i}}\pi_kf_k(x_i)\;+\;\sum_{i\in U}\log\sum_{k=1}^{K}\pi_kf_k(x_i),
    $$

    which is what `lower_bound_` reports (averaged over rows). Unlabeled rows are marked `-1`:

    ```python
    labels = torch.full((X.shape[0],), -1)      # -1 = unknown
    labels[known_idx] = known_labels
    gmm = GaussianMixture(n_components=4).fit(X, labels=labels)
    gmm.predict_class(X)                         # class labels, not raw component indices
    ```

    **The algorithm.** With every row labeled there is nothing to iterate: one M-step (Part 1). Otherwise the **E-step** computes the ordinary posterior $r_{ik}\propto\pi_kf_k(x_i)$ for every row and then *clamps* the labeled rows to their class block: for $i\in L$, $r_{ik}\leftarrow\pi_kf_k(x_i)\big/\sum_{j\in B_{c_i}}\pi_jf_j(x_i)$ if $k\in B_{c_i}$ and $0$ otherwise (one-hot when the block has one component). A labeled row can then never "vote" for another class, while unlabeled rows keep the full posterior. This is the exact E-step for $\ell_\text{SS}$, and the **M-step** is the usual Gaussian one run on the clamped $r_{ik}$ (the updates of [01 -- Introduction](01_introduction.ipynb)), so the log-likelihood never decreases.

    **The start.** The class of a component is fixed by its index, so an unsupervised start (k-means by default) would put component $k$ wherever k-means happened to number its clusters. A semi-supervised fit therefore starts from the labeled rows: the initial components are matched to the classes (a Hungarian assignment on the labeled rows), and a class that owns one component starts at the mean of its labeled rows, and at their covariance when there are more labeled rows than features. Explicit `init_means`, `init_weights` or `init_covariances` tensors are used as given.

    Two knobs weaken the labels. `unlabeled_weight` $=w$ (default `1.0`) multiplies the responsibilities of the unlabeled rows before the M-step, so $w=0$ fits the labeled rows alone and a small $w$ keeps a mis-specified density from letting the (usually far more numerous) unlabeled rows swamp the labels. `label_confidence` $=c<1$ moves mass $1-c$ of every labeled row to the *other* classes' components, a blunt heuristic for occasionally wrong labels that is **not** part of the likelihood. Partial labels support `algorithm='em'` and `'cem'` (with CEM the unlabeled rows are hard-assigned and the labeled rows stay clamped), not `'sem'`, `'saem'` or online EM, and not the Gibbs sampler (`n_components=None`).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How many labels does it take?

    We fit the four blobs with 1%, 5%, 10% and 20% of the rows labeled, everything else at its default (`GaussianMixture(n_components=4)`, k-means start). The labeled rows are drawn at random *within each class*, so every class has the same fraction labeled (and at least one row): at 1% that is 8, 2, 10 and 10 rows for the four blobs. The score is the adjusted Rand index against the true blobs (see [07 -- Metrics, Scores and Distances](07_metrics.ipynb)), which is invariant to how the clusters are numbered, and the *class accuracy*, the fraction of rows whose `predict_class` is the true class, which uses the class identity that the labels provide.
    """)
    return


@app.cell
def _(ClusteringMetrics, GaussianMixture, X_tensor, torch, y_tensor):
    N_SEEDS = 10
    label_fracs = [0.01, 0.05, 0.1, 0.2]

    def partial_labels(frac, seed):
        # a fraction `frac` of every class, at random (at least one row per class); the other rows are -1
        _gen = torch.Generator().manual_seed(seed)
        _labels = torch.full_like(y_tensor, -1)
        for _c in torch.unique(y_tensor).tolist():
            _idx = (y_tensor == _c).nonzero(as_tuple=True)[0]
            _n = max(1, round(frac * _idx.numel()))
            _labels[_idx[torch.randperm(_idx.numel(), generator=_gen).to(_idx.device)[:_n]]] = _c
        return _labels

    aris = {_f: [] for _f in label_fracs}
    accuracies = {_f: [] for _f in label_fracs}
    example_models, example_labels = {}, {}
    for _seed in range(N_SEEDS):
        for _f in label_fracs:
            _labels = partial_labels(_f, 100 + _seed)
            _g = GaussianMixture(n_components=4, random_state=_seed).fit(X_tensor, labels=_labels)  # the default k-means start; random_state varies it
            _pred = _g.predict_class(X_tensor)
            aris[_f].append(ClusteringMetrics.adjusted_rand_score(y_tensor, _pred))
            accuracies[_f].append(float((_pred == y_tensor).float().mean()))
            if _seed == 0:
                example_models[_f], example_labels[_f] = _g, _labels
    return N_SEEDS, accuracies, aris, example_labels, example_models, label_fracs


@app.cell
def _(CONF_95, ClusteringMetrics, X, X_tensor, example_labels, example_models, label_fracs, plot_gmm, plt, y_tensor):
    _fig, _axes = plt.subplots(2, 2, figsize=(11, 9))  # four panels: a 2-column grid
    for _ax, _frac in zip(_axes.ravel(), label_fracs):
        _gmm, _labels = example_models[_frac], example_labels[_frac]
        _ari = ClusteringMetrics.adjusted_rand_score(y_tensor, _gmm.predict_class(X_tensor))
        _known = (_labels >= 0).cpu().numpy()
        plot_gmm(X, gmm=_gmm, ax=_ax, title=f'{_frac:.0%} labeled ({int(_known.sum())} rows, ARI={_ari:.2f})', color_by_cluster=True, ellipse_std_devs=CONF_95, point_size=6, legend=False)  # one 95% region per component
        _ax.scatter(X[_known, 0], X[_known, 1], s=18, facecolors='none', edgecolors='black', linewidths=0.6)  # the rows that carry a label
    plt.tight_layout()
    plt.gcf()


@app.cell
def _(ClusteringMetrics, GaussianMixture, N_SEEDS, X_tensor, accuracies, aris, gmm_sup, label_fracs, mo, np, y_tensor):
    _rows = [f'| labeled rows | mean ARI over {N_SEEDS} runs | worst ARI | mean class accuracy | worst class accuracy |', '|---|---|---|---|---|']
    for _f in label_fracs:
        _rows.append(f'| {_f:.0%} | {np.mean(aris[_f]):.3f} | {np.min(aris[_f]):.3f} | {np.mean(accuracies[_f]):.3f} | {np.min(accuracies[_f]):.3f} |')
    _unsup = GaussianMixture(n_components=4, random_state=0).fit(X_tensor)
    _unsup_ari = ClusteringMetrics.adjusted_rand_score(y_tensor, _unsup.predict(X_tensor))
    _sup_ari = ClusteringMetrics.adjusted_rand_score(y_tensor, gmm_sup.predict_class(X_tensor))
    mo.md('\n'.join(_rows) + f"""

    Each run draws other labeled rows and uses another k-means start (`random_state`). Plain unsupervised EM from the default start reaches an ARI of {_unsup_ari:.3f} and the fully labeled fit of Part 1 {_sup_ari:.3f}: the blobs overlap, so no fit separates them perfectly, and on these well-identified blobs the labels do not improve the clusters. What a handful of labels buys is that the components *are* the classes: even 1% labeled rows (two of them in the small blob) gives the same ARI as 20%, and a class accuracy of {np.mean(accuracies[label_fracs[0]]):.2f} that an unsupervised fit cannot report without first matching its clusters to the classes. The rows that remain wrong lie where the blobs overlap, which no number of labels can tell apart.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 3: positive-unlabeled learning

    Now only **one** class has labels. Take the small blob at $(2,-2)$ (class 1, 200 of the 3000 points) as the "positive" cells, and label a fifth of them. Every other row, the remaining positives and all of the other three blobs, is unlabeled, and the question is which unlabeled rows are positive and what fraction of them are.

    **The model.** `PositiveUnlabeledMixture` models the unlabeled density as

    $$
    p_U(x)=\pi\,f_P(x)+(1-\pi)\,f_N(x),
    $$

    with $f_P$ and $f_N$ themselves mixtures (a positive block of `n_components_positive` components and a negative block of `n_components_negative`, here 1 and 3: the other three blobs), and estimates both densities and $\pi$ jointly:

    ```python
    pu = PositiveUnlabeledMixture(n_components_positive=1, n_components_negative=3)
    pu.fit(X, positive_mask)                # bool mask, True = confirmed positive
    pu.class_prior_                         # estimated fraction of *unlabeled* rows that are positive
    pu.predict_proba_positive(X)            # P(positive) for arbitrary X
    pu.predict_positive(X, threshold=0.5)
    ```

    **How it is fit.** It is a thin wrapper over the semi-supervised fit of Part 2: it builds a `GaussianMixture` with `components_per_class={1: n_components_positive, 0: n_components_negative}` (so the negative block comes *first* in component order, the positive block last), labels `1` on `positive_mask` and `-1` everywhere else, and fits it. The labeled positives are clamped to the positive block, each unlabeled row keeps the full posterior over both blocks, and with $P$ the positive block

    $$
    P(\text{positive}\mid x)=\sum_{k\in P}r_k(x)\quad(\texttt{predict\_proba\_positive}),\qquad
    \hat\pi=\frac1{|U|}\sum_{i\in U}\sum_{k\in P}r_{ik}\quad(\texttt{class\_prior\_}),
    $$

    i.e. `class_prior_` is the average positive-block responsibility over the *unlabeled* rows only. Do not read it off `weights_`: the mixture weights are estimated over *all* rows, labeled positives included, so the positive block's total weight is $\approx(n_L+\hat\pi|U|)/n$, larger than $\hat\pi$.

    **SCAR.** This assumes the labeled positives are a uniform random sample of *all* true positives (*Selected Completely At Random*; Elkan & Noto, 2008), not a biased subset such as "the easiest-to-confirm cases". Under SCAR the labeled positives are draws from $f_P$ itself, which is what allows them to be clamped to the positive block; if they were selected some other way, `class_prior_` and the fitted densities can be biased. Estimating $\pi$, the mixing proportion of the unobserved positive class inside the unlabeled pool, is also called **mixture proportion estimation**. A related problem is **semi-supervised novelty detection** (Blanchard, Lee & Scott, 2010): given a labeled "normal" sample and an unlabeled mix of normal and novel points, decide which unlabeled points are novel; it is closer to `anchor='fixed'` below than to the `'prior'` default.
    """)
    return


@app.cell
def _(PositiveUnlabeledMixture, SEED, X_tensor, device, torch, y_tensor):
    POSITIVE_CLASS = 1
    LABEL_FRAC = 0.2
    true_positive = (y_tensor == POSITIVE_CLASS).cpu()
    _gen = torch.Generator().manual_seed(SEED + 1)
    _positive_idx = true_positive.nonzero(as_tuple=True)[0]
    _labeled_idx = _positive_idx[torch.randperm(_positive_idx.numel(), generator=_gen)[:int(LABEL_FRAC * _positive_idx.numel())]]
    positive_mask = torch.zeros(X_tensor.shape[0], dtype=torch.bool)
    positive_mask[_labeled_idx] = True

    pu = PositiveUnlabeledMixture(n_components_positive=1, n_components_negative=3, random_state=SEED, n_init=3, max_iter=200, device=device)
    pu.fit(X_tensor, positive_mask)
    return positive_mask, pu, true_positive


@app.cell
def _(X_tensor, mo, positive_mask, pu, true_positive):
    _pred = pu.predict_positive(X_tensor).cpu()
    _tp, _fp, _fn = (_pred & true_positive).sum().item(), (_pred & ~true_positive).sum().item(), (~_pred & true_positive).sum().item()
    _precision, _recall, _f1 = _tp / max(_tp + _fp, 1), _tp / max(_tp + _fn, 1), 2 * _tp / max(2 * _tp + _fp + _fn, 1)
    _truth = true_positive[~positive_mask].float().mean().item()
    mo.md(f"""
    {int(positive_mask.sum())} of the {int(true_positive.sum())} positives are labeled, so the unlabeled pool has {int((~positive_mask).sum())} rows, {int(true_positive[~positive_mask].sum())} of them positive. The fit estimates `class_prior_` = {pu.class_prior_:.3f} against the true fraction of positives among the unlabeled rows, {_truth:.3f}, and `predict_positive` on all rows gives precision {_precision:.3f}, recall {_recall:.3f} and F1 {_f1:.3f} (against the true positives, labeled ones included).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The positive-probability map

    Colour shows `predict_proba_positive` for every row, the model's estimate of how likely each point is to be positive; the confirmed-labeled positives are marked with a diamond, and the ellipses are the 95% regions of the fitted components: the three negative ones (grey) and the single positive one (red). The blob at $(2,-2)$ is the positive class, and its 160 unlabeled members are found without ever having been labeled.
    """)
    return


@app.cell
def _(CONF_95, X, X_tensor, gmm_proxy, plot_gmm, plt, positive_mask, pu):
    from matplotlib.lines import Line2D

    _p = pu.predict_proba_positive(X_tensor).cpu().numpy()
    _known = positive_mask.numpy()
    _model = pu.model_
    _is_positive = (_model.class_of_component_ == 1).cpu().numpy()  # the positive block is the last one
    _means, _covs = _model.means_.cpu().numpy(), _model.covariances_.cpu().numpy()
    _fig, _ax = plt.subplots(figsize=(6.5, 4.5))
    _sc = _ax.scatter(X[:, 0], X[:, 1], c=_p, cmap='viridis', s=8, alpha=0.6, vmin=0, vmax=1)
    _ax.scatter(X[_known, 0], X[_known, 1], marker='D', s=28, facecolors='none', edgecolors='black', linewidths=1.0, label='labeled positive')
    for _mask, _color in ((~_is_positive, '#555555'), (_is_positive, '#d62728')):  # the fitted clusters: negative block, positive block
        plot_gmm(X, gmm=gmm_proxy(means=_means[_mask], covariances=_covs[_mask], covariance_type='full'), ax=_ax, show_points=False, ellipse_std_devs=CONF_95, ellipse_fill=False,
                 ellipse_colors=_color, ellipse_line_color=_color, ellipse_line_style='solid', ellipse_line_width=1.6, ellipse_line_alpha=0.9, mean_color=_color, legend=False)
    _handles, _ = _ax.get_legend_handles_labels()
    _ax.legend(handles=_handles + [Line2D([0], [0], color='#555555', lw=1.6, label='negative components (95%)'), Line2D([0], [0], color='#d62728', lw=1.6, label='positive component (95%)')], loc='lower left')
    _fig.colorbar(_sc, ax=_ax, label='P(positive)')
    _ax.set_title('positive-probability map and fitted clusters')
    _ax.set_xlabel('feature 1')
    _ax.set_ylabel('feature 2')
    plt.gcf()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Picking `anchor`

    The mixture proportion $\pi$ is only identifiable if the negative block cannot simply absorb the positive one (a sufficiently flexible negative block can explain every unlabeled point and drive $\hat\pi\to0$). `anchor` controls how tightly the positive block stays tied to the labeled positives. All three variants start from a first fit of the positive block on the labeled positives alone, $(\mu_P^0,\Sigma_P^0)$:

    | `anchor` | positive block | corresponds to |
    | --- | --- | --- |
    | `'fixed'` | frozen at the labeled-only fit after every M-step (through `frozen_components`); only the negative block and the weights keep moving | classical mixture-proportion estimation / semi-supervised novelty detection |
    | `'prior'` (default) | used as an NIW prior of strength $n_L$ (below), so unlabeled positives can refine it without drifting towards the negatives | a softer version of the same |
    | `'free'` | initialised from the labeled-only fit, then plain semi-supervised EM with no further anchoring | plain PU learning with no identifiability safeguard: can drift towards the negatives on strongly overlapping data |

    For `'prior'`, after each M-step the positive block's parameters are replaced by an NIW posterior (the conjugate update of [04 -- Priors](04_priors.ipynb)) with prior mean $\mu_P^0$, prior scale $\Psi_0=n_L\Sigma_P^0$ and prior strength $\lambda_0=\nu_0=n_L$ (the number of labeled positives), using the positive block's current responsibilities:

    $$
    \mu_P=\frac{\lambda_0\mu_P^0+n_P\bar y_P}{\lambda_0+n_P},\qquad
    \Sigma_P=\frac{\Psi_0+W_P+\frac{\lambda_0n_P}{\lambda_0+n_P}(\bar y_P-\mu_P^0)(\bar y_P-\mu_P^0)^\top}{\nu_0+n_P},
    $$

    where $n_P$, $\bar y_P$, $W_P$ are that block's effective count, weighted mean and scatter. Any keyword not listed (`covariance_type`, `random_state`, `max_iter`, ...) is forwarded to the underlying `GaussianMixture`, and anything not defined on `PositiveUnlabeledMixture` itself (`bic`, `score`, `sample`, ...) is forwarded to the fitted mixture, `pu.model_`. `n_components_negative=None` (an unbounded Gibbs sampler for the negative block) is not implemented and raises `NotImplementedError`.
    """)
    return


@app.cell
def _(
    PositiveUnlabeledMixture,
    SEED,
    X_tensor,
    device,
    mo,
    positive_mask,
    true_positive,
):
    _truth = true_positive[~positive_mask].float().mean().item()
    _rows = ['| `anchor` | `class_prior_` | F1 |', '|---|---|---|']
    for _anchor in ['fixed', 'prior', 'free']:
        _m = PositiveUnlabeledMixture(n_components_positive=1, n_components_negative=3, anchor=_anchor, random_state=SEED, n_init=3, max_iter=200, device=device).fit(X_tensor, positive_mask)
        _pred = _m.predict_positive(X_tensor).cpu()
        _tp, _fp, _fn = (_pred & true_positive).sum().item(), (_pred & ~true_positive).sum().item(), (~_pred & true_positive).sum().item()
        _rows.append(f'| `{_anchor}` | {_m.class_prior_:.3f} | {2 * _tp / max(2 * _tp + _fp + _fn, 1):.3f} |')
    mo.md('\n'.join(_rows) + f"""

    The true fraction of positives among the unlabeled rows is {_truth:.3f}. The three anchors agree closely here because the positive blob is compact and far from the others; they differ when the positive class overlaps the negatives strongly or when few positives are labeled, and then `'fixed'` and `'prior'` are the safe choices.
    """)
    return


@app.cell
def _(X_tensor, mo, positive_mask, pu):
    _positive_block = pu.model_.class_of_component_ == 1
    _w_positive = float(pu.weights_[_positive_block].sum())
    _n_l, _n_u, _n = int(positive_mask.sum()), int((~positive_mask).sum()), X_tensor.shape[0]
    mo.md(f"""
    A reminder that `weights_` is not the class prior: the total weight of the positive block is {_w_positive:.4f}, which equals $(n_L+\\hat\\pi|U|)/n$ = {(_n_l + pu.class_prior_ * _n_u) / _n:.4f}, while `class_prior_` is {pu.class_prior_:.4f}. Consequently `predict_proba_positive` uses the fitted mixture weights, which include the labeled positives, whereas `class_prior_` is the right estimate of the positive fraction in a fresh unlabeled sample.

    Two further caveats. `class_prior_` depends on the negative block being able to model the negative class without wandering into the positive region: more negative components make that easier *and* make identifiability harder, so check that it is stable across `n_components_negative`. And labeled positives are clamped to the positive block, so with the default `label_confidence=1` a mislabeled "positive" is never corrected; pass `label_confidence=c` with $c<1$ to allow that.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    - Celeux, G. & Govaert, G. (1992). A classification EM algorithm for clustering and two stochastic versions. *Computational Statistics & Data Analysis*, 14(3), 315-332.
    - McLachlan, G. & Peel, D. (2000). *Finite Mixture Models*. Wiley.
    - Elkan, C. & Noto, K. (2008). Learning classifiers from only positive and unlabeled data. *KDD*.
    - Fraley, C. & Raftery, A. E. (2002). Model-based clustering, discriminant analysis, and density estimation. *JASA*, 97(458), 611-631 (MclustDA).
    - Blanchard, G., Lee, G. & Scott, C. (2010). Semi-supervised novelty detection. *JMLR*, 11, 2973-3009.
    """)
    return


if __name__ == "__main__":
    app.run()
