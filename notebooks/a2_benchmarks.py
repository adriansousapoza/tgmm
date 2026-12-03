# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "marimo",
#     "tgmm",
#     "torch; sys_platform != 'emscripten'",
#     "numpy",
#     "matplotlib",
#     "scikit-learn",
#     "pandas",
#     "scipy",
#     "torchmetrics",
#     "hdbscan",
#     "POT",
#     "geomloss",
#     "pomegranate",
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
    return FAST, MAX_ITER


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Appendix A2: Benchmarks Against Other Packages

    Every number in the tutorials comes from `tgmm`'s own PyTorch code. This appendix checks it against the packages that implement the same quantities: scikit-learn (the Gaussian mixture, the indices and the scores), torchmetrics (the same indices and scores in PyTorch), `hdbscan` (DBCV), POT and GeomLoss (optimal transport), scipy (the energy distance) and pomegranate (another PyTorch Gaussian mixture), and against short NumPy versions of the definitions where no package has the quantity. Two rules keep the comparisons meaningful. Every library scores the same inputs, the same data, the same labels and the same fitted parameters, because two independently converged fits differ for reasons that have nothing to do with the formulas. And the differences are reported as computed numbers, whatever they turn out to be: where two packages define a quantity differently, that is a finding, not a failure.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    The comparison packages are listed in the header of this file (`marimo edit --sandbox` installs them). A package that is missing is skipped, and its columns stay empty.
    """)
    return


@app.cell
def _():
    import importlib
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    from scipy import stats
    from scipy.spatial.distance import cdist
    from sklearn import metrics as skm
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture as SkGMM
    from sklearn.metrics.pairwise import rbf_kernel

    from tgmm import GaussianMixture, ClusteringMetrics
    from tgmm import l2_distance_gmm, cauchy_schwarz_divergence_gmm, mixture_wasserstein_gmm, jensen_shannon_gmm, sinkhorn_divergence, mmd, energy_distance
    from tutorial_data import make_default_data

    # --- figure style (see notebooks/README.md) ---
    DOCS_RC = {'figure.dpi': 100, 'figure.titlesize': 12, 'axes.titlesize': 10.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
               'legend.fontsize': 8, 'lines.linewidth': 1.4, 'lines.markersize': 5}
    plt.rcParams.update(DOCS_RC)

    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def try_import(name):
        # the comparison packages are optional: a missing one leaves its columns empty
        try:
            return importlib.import_module(name)
        except Exception:
            return None

    tm = try_import('torchmetrics.functional.clustering')
    hdb = try_import('hdbscan.validity')  # `hdbscan.validity`, not `hdbscan`: a folder named hdbscan next to the notebook would shadow the package
    pot = try_import('ot')
    pot_gmm = try_import('ot.gmm')
    geomloss = try_import('geomloss')
    pgm = try_import('pomegranate.gmm')
    pgm_dist = try_import('pomegranate.distributions')

    def reldiff(a, b):
        # relative difference |a - b| / |b|; NaN when the reference is missing
        if a is None or b is None:
            return float('nan')
        return abs(float(a) - float(b)) / max(abs(float(b)), 1e-300)

    return (
        ClusteringMetrics,
        GaussianMixture,
        KMeans,
        SEED,
        SkGMM,
        cauchy_schwarz_divergence_gmm,
        cdist,
        device,
        energy_distance,
        geomloss,
        hdb,
        jensen_shannon_gmm,
        l2_distance_gmm,
        make_default_data,
        mixture_wasserstein_gmm,
        mmd,
        np,
        pd,
        pgm,
        pgm_dist,
        plt,
        pot,
        pot_gmm,
        rbf_kernel,
        reldiff,
        sinkhorn_divergence,
        skm,
        stats,
        tm,
        torch,
    )


@app.cell(hide_code=True)
def _(geomloss, hdb, mo, pd, pgm, pot, tm):
    import importlib.metadata as _md

    def _version(dist):
        try:
            return _md.version(dist)
        except Exception:
            return None

    _rows = [(name, 'installed ' + _version(dist) if mod is not None else 'not installed, its columns stay empty', use)
             for name, dist, mod, use in [
                 ('scikit-learn', 'scikit-learn', True, 'Gaussian mixture, indices, supervised scores, RBF kernel'),
                 ('torchmetrics', 'torchmetrics', tm, 'clustering indices and scores in PyTorch'),
                 ('hdbscan', 'hdbscan', hdb, 'DBCV (`hdbscan.validity.validity_index`)'),
                 ('POT', 'POT', pot, 'Gaussian-mixture optimal transport, Sinkhorn plans'),
                 ('GeomLoss', 'geomloss', geomloss, 'Sinkhorn divergence'),
                 ('pomegranate', 'pomegranate', pgm, 'Gaussian mixture'),
             ]]
    mo.md('Installed here:\n\n' + '\n'.join(f'- **{n}**: {s} ({u})' for n, s, u in _rows))
    return


@app.cell
def _(GaussianMixture, MAX_ITER, SEED, device, make_default_data, np, torch):
    # The default four blobs of 01 -- Introduction, and the same nine full-covariance mixtures as in 06 -- Metrics
    X_tensor, y_tensor = make_default_data(SEED, device=device)
    n_features = X_tensor.shape[1]
    n_components = 4
    X_np = X_tensor.cpu().numpy().astype(np.float64)
    y_np = y_tensor.cpu().numpy()
    components_all = np.arange(1, 10)
    gmms_by_k = {}
    labels_by_k = {}
    for _k in components_all:
        _gmm = GaussianMixture(n_features=n_features, n_components=int(_k), covariance_type='full', max_iter=MAX_ITER, init_means='kmeans', device=device, random_state=SEED, tol=1e-05, reg_covar=1e-07)
        _gmm.fit(X_tensor)
        gmms_by_k[int(_k)] = _gmm
        labels_by_k[int(_k)] = _gmm.predict(X_tensor).cpu().numpy()
    X64 = torch.tensor(X_np, dtype=torch.float64)
    return X64, X_np, X_tensor, components_all, gmms_by_k, labels_by_k, n_components, n_features, y_np, y_tensor


# ---------------------------------------------------------------------------------------------------------------------
# 1. Gaussian mixtures
# ---------------------------------------------------------------------------------------------------------------------

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Gaussian Mixtures: Log-Likelihood and Information Criteria

    **The same parameters in every library.** scikit-learn fits a four-component mixture for each covariance structure it supports; its weights, means and covariances are then copied into `tgmm` and, where it has the structure, pomegranate, and every library scores the same 3000 points. The mean log-likelihood, the number of free parameters (recovered from $\mathrm{BIC}=-2\ell+p\ln n$) and BIC and AIC must then agree, and so must the hard assignments.
    """)
    return


@app.cell
def _(GaussianMixture, MAX_ITER, SEED, SkGMM, X64, X_np, np, pd, pgm, pgm_dist, reldiff, torch):
    _n = X_np.shape[0]
    _rows = []
    for _tg, _sk, _pg in [('full', 'full', 'full'), ('diag', 'diag', 'diag'), ('spherical', 'spherical', 'sphere'), ('tied_full', 'tied', None)]:
        _s = SkGMM(n_components=4, covariance_type=_sk, init_params='kmeans', max_iter=MAX_ITER, tol=1e-05, reg_covar=1e-07, random_state=SEED).fit(X_np)
        _g = GaussianMixture(n_features=2, n_components=4, covariance_type=_tg, device='cpu')
        _g.dtype = torch.float64
        _g.fitted_ = True
        _g.converged_ = True
        _g.weights_ = torch.tensor(_s.weights_, dtype=torch.float64)
        _g.means_ = torch.tensor(_s.means_, dtype=torch.float64)
        _g.covariances_ = torch.tensor(_s.covariances_, dtype=torch.float64)
        if _tg == 'full':
            sk_full, tg_full = _s, _g
        _params = lambda bic, ll: (bic + 2 * _n * ll) / np.log(_n)  # BIC = -2 n ll + p ln n
        _row = {
            'covariance_type': _tg,
            'free parameters (tgmm / sklearn)': f'{_params(_g.bic(X64), _g.score(X64)):.0f} / {_params(_s.bic(X_np), _s.score(X_np)):.0f}',
            'mean log-lik tgmm': _g.score(X64),
            'mean log-lik sklearn': _s.score(X_np),
            'BIC rel. diff': reldiff(_g.bic(X64), _s.bic(X_np)),
            'AIC rel. diff': reldiff(_g.aic(X64), _s.aic(X_np)),
            'same hard labels': float((_g.predict(X64).cpu().numpy() == _s.predict(X_np)).mean()),
            'mean log-lik pomegranate': float('nan'),
        }
        if pgm is not None and _pg is not None:
            _xf = torch.tensor(X_np, dtype=torch.float32)
            _dists = []
            for _k in range(4):
                _cov = torch.tensor(_s.covariances_[_k], dtype=torch.float32)
                if _pg == 'sphere':
                    _cov = _cov.expand(2)  # pomegranate wants the variance repeated per feature
                _dists.append(pgm_dist.Normal(means=torch.tensor(_s.means_[_k], dtype=torch.float32), covs=_cov, covariance_type=_pg))
            _row['mean log-lik pomegranate'] = float(pgm.GeneralMixtureModel(_dists, priors=torch.tensor(_s.weights_, dtype=torch.float32)).log_probability(_xf).mean())
        _rows.append(_row)
    pd.DataFrame(_rows).set_index('covariance_type')
    return sk_full, tg_full


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    pomegranate computes in float32, so its log-likelihood agrees to about $10^{-6}$ and not to the $10^{-15}$ of the float64 columns.

    **EM from the same start.** Now each library fits the full-covariance mixture itself, from the same k-means centres, equal weights and the pooled covariance, with a tiny tolerance so that all of them run to the same local optimum. They then differ only by how they implement the E and M steps.
    """)
    return


@app.cell
def _(GaussianMixture, KMeans, SEED, SkGMM, X64, X_np, np, pd, pgm, pgm_dist, torch):
    _centres = KMeans(n_clusters=4, n_init=1, random_state=SEED).fit(X_np).cluster_centers_
    _w0 = np.full(4, 0.25)
    _cov0 = np.stack([np.cov(X_np.T)] * 4)
    _s = SkGMM(n_components=4, covariance_type='full', weights_init=_w0, means_init=_centres, precisions_init=np.linalg.inv(_cov0),
               max_iter=3000, tol=1e-12, reg_covar=1e-6).fit(X_np)
    _g = GaussianMixture(n_features=2, n_components=4, covariance_type='full', max_iter=3000, tol=1e-12, reg_covar=1e-6, device='cpu',
                         init_means=torch.tensor(_centres), init_weights=torch.tensor(_w0), init_covariances=torch.tensor(_cov0)).fit(X64)
    _fits = {'scikit-learn': (_s.n_iter_, _s.score(X_np), _s.weights_, _s.means_, _s.covariances_)}
    _fits['tgmm'] = (_g.n_iter_, _g.score(X64), _g.weights_.cpu().numpy(), _g.means_.cpu().numpy(), _g.covariances_.cpu().numpy())
    if pgm is not None:
        _xf = torch.tensor(X_np, dtype=torch.float32)
        _dists = [pgm_dist.Normal(means=torch.tensor(_centres[_k], dtype=torch.float32), covs=torch.tensor(_cov0[_k], dtype=torch.float32), covariance_type='full') for _k in range(4)]
        _p = pgm.GeneralMixtureModel(_dists, priors=torch.tensor(_w0, dtype=torch.float32), max_iter=3000, tol=1e-9).fit(_xf)
        _fits['pomegranate'] = (None, float(_p.log_probability(_xf).mean()), _p.priors.detach().numpy(),
                                np.stack([_d.means.detach().numpy() for _d in _p.distributions]), np.stack([_d.covs.detach().numpy() for _d in _p.distributions]))
    _ref = _fits['tgmm']
    pd.DataFrame([{
        'library': _name, 'iterations': _v[0], 'mean log-lik': _v[1],
        'max |means - tgmm|': float(np.abs(_v[3] - _ref[3]).max()), 'max |weights - tgmm|': float(np.abs(_v[2] - _ref[2]).max()),
        'max |covariances - tgmm|': float(np.abs(_v[4] - _ref[4]).max()),
    } for _name, _v in _fits.items()]).set_index('library')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    scikit-learn and `tgmm` end at the same optimum, with parameters that agree to $10^{-5}$ or better (the table shows the largest difference of each); their iteration counts differ slightly. pomegranate (float32) ends at the same mean log-likelihood to the digits shown, but its parameters differ from `tgmm`'s by about $10^{-3}$ or more, so its log-likelihood is flat to that precision there.

    **ICL.** No other package has the integrated completed likelihood, so `tgmm`'s two forms are compared with the textbook formulas applied to scikit-learn's own responsibilities and BIC (the mixture of the first table, copied into `tgmm`):

    $$
    \mathrm{ICL}_{\text{hard}}=\mathrm{BIC}-2\sum_i\ln\max_kr_{ik},\qquad
    \mathrm{ICL}_{\text{soft}}=\mathrm{BIC}-2\sum_{i,k}r_{ik}\ln r_{ik}.
    $$
    """)
    return


@app.cell
def _(X64, X_np, np, pd, sk_full, tg_full):
    _r = sk_full.predict_proba(X_np)
    _bic = sk_full.bic(X_np)
    _hard = _bic - 2 * np.log(_r.max(axis=1)).sum()
    _soft = _bic - 2 * (_r * np.log(np.clip(_r, 1e-300, None))).sum()
    pd.DataFrame({'ICL hard': [tg_full.icl(X64), _hard, abs(tg_full.icl(X64) - _hard)],
                  'ICL soft': [tg_full.icl(X64, mode='soft'), _soft, abs(tg_full.icl(X64, mode='soft') - _soft)]},
                 index=['tgmm', 'formula on scikit-learn responsibilities', 'absolute difference'])
    return


# ---------------------------------------------------------------------------------------------------------------------
# 2. Unsupervised indices
# ---------------------------------------------------------------------------------------------------------------------

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Unsupervised Indices

    The nine partitions of the sweep (the hard assignments of the nine fitted mixtures) are scored by `tgmm`, by scikit-learn and torchmetrics where they have the index, by `hdbscan` for DBCV, and by short NumPy versions of the definitions (the next cell) for the indices that no scikit-learn function has. The table gives, for every index, the largest relative difference to each reference over the partitions with $K\ge2$. The `tgmm` rows are computed on the float32 data of the tutorials and on the same data in float64.
    """)
    return


@app.cell
def _(cdist, np):
    # NumPy versions of the definitions (independent of tgmm and of scikit-learn); labels are remapped to 0..K-1
    def _dense(labels):
        return np.unique(labels, return_inverse=True)[1]

    def _centroids(X, lab):
        return np.stack([X[lab == k].mean(axis=0) for k in range(lab.max() + 1)])

    def np_silhouette(X, labels):
        lab = _dense(labels); n = len(X); K = lab.max() + 1
        onehot = np.eye(K)[lab]; sums = cdist(X, X) @ onehot; count = onehot.sum(axis=0)
        own = count[lab]; a = sums[np.arange(n), lab] / np.maximum(own - 1, 1)
        mean = sums / count; mean[np.arange(n), lab] = np.inf
        b = mean.min(axis=1)
        return np.where(own > 1, (b - a) / np.maximum(a, b), 0.0).mean()

    def np_davies_bouldin(X, labels):
        lab = _dense(labels); C = _centroids(X, lab); K = len(C)
        S = np.array([np.linalg.norm(X[lab == k] - C[k], axis=1).mean() for k in range(K)])
        M = cdist(C, C)
        return np.mean([max((S[k] + S[l]) / M[k, l] for l in range(K) if l != k) for k in range(K)])

    def _ssw_ssb(X, lab):
        C = _centroids(X, lab); g = X.mean(axis=0)
        ssw = sum(((X[lab == k] - C[k]) ** 2).sum() for k in range(len(C)))
        ssb = sum((lab == k).sum() * ((C[k] - g) ** 2).sum() for k in range(len(C)))
        return ssw, ssb, len(C)

    def np_calinski_harabasz(X, labels):
        lab = _dense(labels); ssw, ssb, K = _ssw_ssb(X, lab)
        return (ssb / (K - 1)) / (ssw / (len(X) - K))

    def np_wb(X, labels):
        lab = _dense(labels); ssw, ssb, K = _ssw_ssb(X, lab)
        return K * ssw / ssb

    def np_wemmert_gancarski(X, labels):
        lab = _dense(labels); C = _centroids(X, lab); D = cdist(X, C); total = 0.0
        for k in range(len(C)):
            member = lab == k
            R = D[member, k] / np.delete(D[member], k, axis=1).min(axis=1)
            total += member.sum() * max(0.0, 1 - R.mean())
        return total / len(X)

    def np_dunn(X, labels):
        lab = _dense(labels); D = cdist(X, X); same = lab[:, None] == lab[None, :]
        return D[~same].min() / D[same].max()

    def np_contingency(a, b):
        ua, ia = np.unique(a, return_inverse=True); ub, ib = np.unique(b, return_inverse=True)
        table = np.zeros((len(ua), len(ub))); np.add.at(table, (ia, ib), 1)
        return table

    return (np_calinski_harabasz, np_contingency, np_davies_bouldin, np_dunn, np_silhouette, np_wb, np_wemmert_gancarski)


@app.cell
def _(
    ClusteringMetrics,
    X64,
    X_np,
    X_tensor,
    hdb,
    labels_by_k,
    np,
    np_calinski_harabasz,
    np_davies_bouldin,
    np_dunn,
    np_silhouette,
    np_wb,
    np_wemmert_gancarski,
    pd,
    reldiff,
    skm,
    tm,
    torch,
):
    _ks = [_k for _k in sorted(labels_by_k) if _k >= 2]
    _X32 = X_tensor.cpu()
    _tm = (lambda f: (lambda lab: float(f(_X32, torch.tensor(lab))))) if tm is not None else (lambda f: None)
    _specs = [
        # name, tgmm (data tensor, labels), scikit-learn, torchmetrics, NumPy definition, hdbscan
        ('Silhouette', lambda X, l: ClusteringMetrics.silhouette_score(X, l), lambda l: skm.silhouette_score(X_np, l), None, lambda l: np_silhouette(X_np, l), None),
        ('Davies-Bouldin', lambda X, l: ClusteringMetrics.davies_bouldin_index(X, l), lambda l: skm.davies_bouldin_score(X_np, l), _tm(tm.davies_bouldin_score) if tm else None, lambda l: np_davies_bouldin(X_np, l), None),
        ('Calinski-Harabasz', lambda X, l: ClusteringMetrics.calinski_harabasz_score(X, l), lambda l: skm.calinski_harabasz_score(X_np, l), _tm(tm.calinski_harabasz_score) if tm else None, lambda l: np_calinski_harabasz(X_np, l), None),
        ('Dunn', lambda X, l: ClusteringMetrics.dunn_index(X, l), None, _tm(tm.dunn_index) if tm else None, lambda l: np_dunn(X_np, l), None),
        ('WB-index', lambda X, l: ClusteringMetrics.wb_index(X, l), None, None, lambda l: np_wb(X_np, l), None),
        ('Wemmert-Gancarski', lambda X, l: ClusteringMetrics.wemmert_gancarski_index(X, l), None, None, lambda l: np_wemmert_gancarski(X_np, l), None),
        ('DBCV', lambda X, l: ClusteringMetrics.dbcv(X, l), None, None, None, (lambda l: hdb.validity_index(X_np, l)) if hdb is not None else None),
    ]
    _rows = []
    for _name, _tg, _sk, _tmf, _bf, _hd in _specs:
        for _label, _data in (('float32', _X32), ('float64', X64.cpu())):
            _vals = {_k: _tg(_data, torch.tensor(labels_by_k[_k])) for _k in _ks}
            _col = lambda ref: max(reldiff(_vals[_k], ref(labels_by_k[_k])) for _k in _ks) if ref is not None else float('nan')
            _rows.append({'index': _name, 'tgmm input': _label, 'vs scikit-learn': _col(_sk), 'vs torchmetrics': _col(_tmf), 'vs NumPy definition': _col(_bf), 'vs hdbscan': _col(_hd)})
    pd.DataFrame(_rows).set_index(['index', 'tgmm input'])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The float32 rows differ from the references at the $10^{-6}$ to $10^{-7}$ level because the data and the distances are float32, and the float64 rows at rounding level (the Calinski-Harabasz rows are the same in both because `tgmm` computes its sums of squares in float64); the torchmetrics columns are at the float32 level too, because torchmetrics computes in float32. The Dunn index, a minimum over pairs, uses exact distances, because `torch.cdist`'s default matrix-product formula lost the small distances to rounding and had put the float32 Dunn row at $10^{-2}$ (this appendix found it). The torchmetrics Dunn index is a *different quantity*: it divides the distance between the cluster centroids by the largest distance from a point to its own centroid, whereas the Dunn index (Dunn, 1974), as `tgmm` and the NumPy version compute it, divides the smallest distance between points of different clusters by the largest cluster diameter. The DBCV row compares `tgmm` with `hdbscan.validity.validity_index`; the two agree because `tgmm` uses that implementation's convention for the ties of the spanning tree (see the DBCV note in 06).
    """)
    return


# ---------------------------------------------------------------------------------------------------------------------
# 3. Supervised scores
# ---------------------------------------------------------------------------------------------------------------------

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Supervised Scores

    The same nine partitions ($K=1,\dots,9$) are scored against the true labels. The pair-counting and information-theoretic scores are compared with scikit-learn, torchmetrics (called as `f(preds, target)`) and NumPy versions of the definitions built from the contingency table (the next cell); the confusion matrix and the classification report are compared with scikit-learn.
    """)
    return


@app.cell
def _(ClusteringMetrics, labels_by_k, np, np_contingency, pd, reldiff, skm, tm, torch, y_np, y_tensor):
    from scipy.special import comb as _comb
    _ks = sorted(labels_by_k)
    _y = y_np

    def _entropy(counts):
        p = counts[counts > 0] / counts.sum()
        return -(p * np.log(p)).sum()

    def _np_scores(lab):
        t = np_contingency(_y, lab); n = t.sum(); a, b = t.sum(1), t.sum(0)
        nz = t > 0
        mi = (t[nz] / n * np.log(t[nz] * n / np.outer(a, b)[nz])).sum()
        hu, hv = _entropy(a), _entropy(b)
        tp = _comb(t, 2).sum(); sum_a, sum_b = _comb(a, 2).sum(), _comb(b, 2).sum(); pairs = _comb(n, 2)
        h = 1.0 if hu == 0 else mi / hu  # 1 - H(U|V)/H(U) = I / H(U)
        c = 1.0 if hv == 0 else mi / hv
        expected = sum_a * sum_b / pairs
        return {
            'Rand index': (tp + (pairs - sum_a - sum_b + tp)) / pairs,
            'Adjusted Rand index': (tp - expected) / (0.5 * (sum_a + sum_b) - expected) if (0.5 * (sum_a + sum_b) - expected) != 0 else 1.0,
            'Mutual information': mi,
            'NMI': mi / (0.5 * (hu + hv)) if hu + hv > 0 else 1.0,
            'Fowlkes-Mallows': tp / np.sqrt(sum_a * sum_b) if tp > 0 else 0.0,
            'Homogeneity': h, 'Completeness': c,
            'V-measure': 0.0 if h + c == 0 else 2 * h * c / (h + c),
            'Purity': t.max(axis=0).sum() / n,
            'NID': 0.0 if max(hu, hv) == 0 else 1 - mi / max(hu, hv),
        }

    _tgmm = {
        'Rand index': ClusteringMetrics.rand_score, 'Adjusted Rand index': ClusteringMetrics.adjusted_rand_score, 'Mutual information': ClusteringMetrics.mutual_info_score,
        'NMI': ClusteringMetrics.normalized_mutual_info_score, 'Adjusted mutual information': ClusteringMetrics.adjusted_mutual_info_score,
        'Fowlkes-Mallows': ClusteringMetrics.fowlkes_mallows_score, 'Homogeneity': ClusteringMetrics.homogeneity_score, 'Completeness': ClusteringMetrics.completeness_score,
        'V-measure': ClusteringMetrics.v_measure_score, 'Purity': ClusteringMetrics.purity_score, 'NID': ClusteringMetrics.normalized_information_distance,
    }
    _sk = {
        'Rand index': skm.rand_score, 'Adjusted Rand index': skm.adjusted_rand_score, 'Mutual information': skm.mutual_info_score, 'NMI': skm.normalized_mutual_info_score,
        'Adjusted mutual information': skm.adjusted_mutual_info_score, 'Fowlkes-Mallows': skm.fowlkes_mallows_score, 'Homogeneity': skm.homogeneity_score,
        'Completeness': skm.completeness_score, 'V-measure': skm.v_measure_score,
    }
    _tm = {} if tm is None else {
        'Rand index': tm.rand_score, 'Adjusted Rand index': tm.adjusted_rand_score, 'Mutual information': tm.mutual_info_score, 'NMI': tm.normalized_mutual_info_score,
        'Adjusted mutual information': tm.adjusted_mutual_info_score, 'Fowlkes-Mallows': tm.fowlkes_mallows_index, 'Homogeneity': tm.homogeneity_score,
        'Completeness': tm.completeness_score, 'V-measure': tm.v_measure_score,
    }
    _np_names = set(_np_scores(labels_by_k[_ks[0]]))
    _rows = []
    for _name, _fn in _tgmm.items():
        _vals = {_k: _fn(y_tensor.cpu(), torch.tensor(labels_by_k[_k])) for _k in _ks}
        _vs_sk = max(reldiff(_vals[_k], _sk[_name](_y, labels_by_k[_k])) for _k in _ks) if _name in _sk else float('nan')
        _vs_tm = max(reldiff(_vals[_k], float(_tm[_name](torch.tensor(labels_by_k[_k]), y_tensor.cpu()))) for _k in _ks) if _name in _tm else float('nan')
        _vs_np = max(reldiff(_vals[_k], _np_scores(labels_by_k[_k])[_name]) for _k in _ks) if _name in _np_names else float('nan')
        _rows.append({'score': _name, 'vs scikit-learn': _vs_sk, 'vs torchmetrics': _vs_tm, 'vs NumPy definition': _vs_np})
    pd.DataFrame(_rows).set_index('score')
    return


@app.cell
def _(ClusteringMetrics, labels_by_k, np, pd, skm, torch, y_np, y_tensor):
    # confusion matrix and classification report against scikit-learn, on the unmatched labels of every partition (union of the ids)
    _worst = {'confusion matrix (counts)': 0.0, 'precision': 0.0, 'recall': 0.0, 'F1': 0.0, 'support': 0.0, 'Jaccard': 0.0}
    for _k, _lab in labels_by_k.items():
        _ids = np.union1d(y_np, _lab)
        _cm = ClusteringMetrics.confusion_matrix(y_tensor.cpu(), torch.tensor(_lab)).numpy()
        _worst['confusion matrix (counts)'] = max(_worst['confusion matrix (counts)'], float(np.abs(_cm - skm.confusion_matrix(y_np, _lab, labels=_ids)).max()))
        _rep = ClusteringMetrics.classification_report(y_tensor.cpu(), torch.tensor(_lab))
        _p, _r, _f, _s = skm.precision_recall_fscore_support(y_np, _lab, labels=_ids, zero_division=0)
        _j = skm.jaccard_score(y_np, _lab, labels=_ids, average=None, zero_division=0)
        for _i, _c in enumerate(_ids):
            for _key, _ref in (('precision', _p[_i]), ('recall', _r[_i]), ('F1', _f[_i]), ('support', _s[_i]), ('Jaccard', _j[_i])):
                _name = {'F1': 'f1-score'}.get(_key, _key.lower())
                _worst[_key] = max(_worst[_key], abs(_rep[int(_c)][_name] - float(_ref)))
    pd.DataFrame({'largest absolute difference to scikit-learn': _worst})
    return


# ---------------------------------------------------------------------------------------------------------------------
# 4. Distances between distributions
# ---------------------------------------------------------------------------------------------------------------------

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Distances Between Distributions

    Most of these have no counterpart in the usual packages, so the references are different in kind: exact formulas for single Gaussians, numerical integration of `tgmm`'s own densities on a fine grid for the closed forms between mixtures, POT for the mixture-Wasserstein distance, POT and GeomLoss for the Sinkhorn divergence, and scikit-learn and scipy for the kernel and energy statistics.

    **KL divergence between two Gaussians** has a closed form, $\tfrac12\big[\operatorname{tr}(\Gamma^{-1}\Sigma)+(\nu-\mu)^\top\Gamma^{-1}(\nu-\mu)-d+\ln\frac{\det\Gamma}{\det\Sigma}\big]$ for $\mathcal N(\mu,\Sigma)\to\mathcal N(\nu,\Gamma)$, against which the Monte Carlo estimate of `ClusteringMetrics.kl_divergence_gmm` can be checked: here the one-component mixture of the sweep against a shifted and widened copy, with $10^5$ samples and ten repetitions.
    """)
    return


@app.cell
def _(ClusteringMetrics, GaussianMixture, gmms_by_k, np, pd, torch):
    _p = gmms_by_k[1]
    _mu = _p.means_[0].cpu().double().numpy()
    _S = _p.covariances_[0].cpu().double().numpy()
    _nu = _mu + np.array([1.0, -0.5])
    _G = 1.5 * _S
    _q = GaussianMixture(n_features=2, n_components=1, covariance_type='full', device='cpu')
    _q.dtype = _p.dtype
    _q.fitted_ = True
    _q.weights_ = torch.ones(1, dtype=_p.dtype)
    _q.means_ = torch.tensor(_nu, dtype=_p.dtype)[None]
    _q.covariances_ = torch.tensor(_G, dtype=_p.dtype)[None]
    _exact = 0.5 * (np.trace(np.linalg.solve(_G, _S)) + (_nu - _mu) @ np.linalg.solve(_G, _nu - _mu) - 2 + np.log(np.linalg.det(_G) / np.linalg.det(_S)))
    _p_cpu = GaussianMixture(n_features=2, n_components=1, covariance_type='full', device='cpu')
    _p_cpu.dtype = _p.dtype
    _p_cpu.fitted_ = True
    _p_cpu.weights_ = torch.ones(1, dtype=_p.dtype)
    _p_cpu.means_ = _p.means_.cpu()
    _p_cpu.covariances_ = _p.covariances_.cpu()
    torch.manual_seed(0)
    _mc = np.array([ClusteringMetrics.kl_divergence_gmm(_p_cpu, _q, n_samples=100000) for _ in range(10)])
    pd.DataFrame({'KL(P || Q)': [_exact, _mc.mean(), _mc.std(), abs(_mc.mean() - _exact) / _mc.std() * np.sqrt(10)]},
                 index=['closed form', 'Monte Carlo, mean of 10', 'Monte Carlo, std of one estimate', '|mean - closed form| in standard errors']).T
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **L2, Cauchy-Schwarz, Jensen-Shannon and KL between mixtures** are checked against Riemann sums of `tgmm`'s own densities on a $700\times700$ grid over the bounding box of the data enlarged by 6 on every side (several standard deviations of the widest blob), for the true four-component mixture $P$ against the mixtures with $K=2$ and $K=6$ components. The grid sum is a different computation from the closed forms (which use the integral of a product of Gaussians), so agreement is evidence; KL and Jensen-Shannon have no closed form, and their Monte Carlo estimates (the mean of ten repetitions with $10^5$ samples each) are compared with the grid as well, in units of the standard error of that mean. One estimate has a standard error of a few $10^{-3}$, so a single draw can easily sit a few percent away from the grid.
    """)
    return


@app.cell
def _(
    ClusteringMetrics,
    X_np,
    cauchy_schwarz_divergence_gmm,
    gmms_by_k,
    jensen_shannon_gmm,
    l2_distance_gmm,
    n_components,
    np,
    pd,
    torch,
):
    _lo, _hi = X_np.min(axis=0) - 6, X_np.max(axis=0) + 6
    _gx, _gy = np.linspace(_lo[0], _hi[0], 700), np.linspace(_lo[1], _hi[1], 700)
    _cell = (_gx[1] - _gx[0]) * (_gy[1] - _gy[0])
    _grid = torch.tensor(np.stack(np.meshgrid(_gx, _gy), axis=-1).reshape(-1, 2), dtype=gmms_by_k[1].means_.dtype, device=gmms_by_k[1].means_.device)
    _density = lambda g: torch.exp(g.score_samples(_grid).double()).cpu().numpy()
    _P = gmms_by_k[n_components]
    _p = _density(_P)
    _rows = []
    for _k in (2, 6):
        _Q = gmms_by_k[_k]
        _q = _density(_Q)
        _integral = lambda f: float(f.sum() * _cell)
        _m = 0.5 * (_p + _q)
        with np.errstate(divide='ignore', invalid='ignore'):  # empty tail cells give 0 * log(0 / 0), which is 0 here
            _plogratio = lambda a, b: np.where(a > 0, a * np.log(a / b), 0.0)
            _grid_values = {
                'L2 distance': np.sqrt(_integral((_p - _q) ** 2)),
                'Cauchy-Schwarz': -np.log(_integral(_p * _q) / np.sqrt(_integral(_p ** 2) * _integral(_q ** 2))),
                'Jensen-Shannon': 0.5 * _integral(_plogratio(_p, _m)) + 0.5 * _integral(_plogratio(_q, _m)),
                'KL(P || Q)': _integral(_plogratio(_p, _q)),
            }
        torch.manual_seed(0)
        _js = np.array([float(jensen_shannon_gmm(_P, _Q, n_samples=100000)) for _ in range(10)])
        _kl = np.array([ClusteringMetrics.kl_divergence_gmm(_P, _Q, n_samples=100000) for _ in range(10)])
        _tgmm_values = {'L2 distance': float(l2_distance_gmm(_P, _Q)), 'Cauchy-Schwarz': float(cauchy_schwarz_divergence_gmm(_P, _Q)),
                        'Jensen-Shannon': _js.mean(), 'KL(P || Q)': _kl.mean()}
        _se = {'Jensen-Shannon': _js.std(ddof=1) / np.sqrt(10), 'KL(P || Q)': _kl.std(ddof=1) / np.sqrt(10)}
        for _name in _grid_values:
            _diff = abs(_tgmm_values[_name] - _grid_values[_name])
            _rows.append({'Q': f'{_k} components', 'measure': _name, 'tgmm': _tgmm_values[_name], 'grid': _grid_values[_name], 'absolute difference': _diff,
                          'standard errors': _diff / _se[_name] if _name in _se else float('nan'), 'tgmm method': 'Monte Carlo (mean of 10)' if _name in _se else 'closed form'})
    pd.DataFrame(_rows).set_index(['Q', 'measure'])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Mixture-Wasserstein** is compared with POT's `ot.gmm.gmm_ot_loss` (which returns the squared distance $\mathrm{MW}_2^2$) for the true mixture against each of the nine fitted ones. The parameters are float32 here, which is why the relative differences reach $10^{-6}$; at $K=4$ both are $0$ up to rounding, so only the absolute difference means anything.
    """)
    return


@app.cell
def _(components_all, gmms_by_k, mixture_wasserstein_gmm, n_components, np, pd, pot_gmm, reldiff):
    _P = gmms_by_k[n_components]
    _par = lambda g: (g.means_.cpu().double().numpy(), g.covariances_.cpu().double().numpy(), g.weights_.cpu().double().numpy())
    _rows = []
    for _k in components_all:
        _Q = gmms_by_k[int(_k)]
        _ours = float(mixture_wasserstein_gmm(_P, _Q, squared=True))
        _pot = None
        if pot_gmm is not None:
            (_m1, _c1, _w1), (_m2, _c2, _w2) = _par(_P), _par(_Q)
            _pot = float(pot_gmm.gmm_ot_loss(_m1, _m2, _c1, _c2, _w1, _w2))
        _rows.append({'K': int(_k), 'tgmm MW2 squared': _ours, 'POT gmm_ot_loss': _pot if _pot is not None else float('nan'),
                      'absolute difference': abs(_ours - _pot) if _pot is not None else float('nan'), 'relative difference': reldiff(_ours, _pot) if (_pot or 0) > 1e-6 else float('nan')})
    pd.DataFrame(_rows).set_index('K')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Sinkhorn divergence.** GeomLoss's `SamplesLoss('sinkhorn', p=2, blur=s)` uses the cost $\tfrac12\|x-y\|^2$ and $\varepsilon=s^2$, so it equals half of `sinkhorn_divergence(x, y, epsilon=2 s**2)`; its own $\varepsilon$-scaling makes it approximate unless `scaling` is close to 1 (it is run with `scaling=0.999`, and the differences to it are its own remaining approximation, up to $10^{-5}$ at the smallest $\varepsilon$; they shrink as `scaling` approaches 1). POT's `sinkhorn` returns the coupling, from which the entropic transport cost $\langle c,\pi\rangle+\varepsilon\,\mathrm{KL}(\pi\,|\,a\otimes b)$ and then the divergence follow (its own `sinkhorn2` returns the cost without the entropy term, a different number). Two samples of the sweep's mixtures are compared for three values of $\varepsilon$.
    """)
    return


@app.cell
def _(FAST, SEED, geomloss, gmms_by_k, n_components, np, pd, pot, reldiff, sinkhorn_divergence, torch):
    _n = 300 if FAST else 600
    torch.manual_seed(SEED)
    _x, _ = gmms_by_k[n_components].sample(_n)
    _y, _ = gmms_by_k[2].sample(_n)
    _x, _y = _x.cpu().double(), _y.cpu().double()
    _cost = {'xy': torch.cdist(_x, _y) ** 2, 'xx': torch.cdist(_x, _x) ** 2, 'yy': torch.cdist(_y, _y) ** 2}
    _scale = float(_cost['xy'].mean())
    _a = np.full(_n, 1.0 / _n)

    def _pot_entropic_ot(C, eps):
        C = C.numpy()
        plan = pot.sinkhorn(_a, _a, C, reg=eps, method='sinkhorn_log', numItermax=20000, stopThr=1e-12)
        return float((plan * C).sum() + eps * (plan * np.log(np.clip(plan, 1e-300, None) / np.outer(_a, _a))).sum())

    _rows = []
    for _m in (0.05, 0.25, 1.0):
        _eps = _m * _scale
        _ours = float(sinkhorn_divergence(_x, _y, epsilon=_eps, max_iter=20000))
        _gl = 2 * float(geomloss.SamplesLoss('sinkhorn', p=2, blur=float(np.sqrt(_eps / 2)), scaling=0.999)(_x, _y)) if geomloss is not None else None
        _pt = (_pot_entropic_ot(_cost['xy'], _eps) - 0.5 * _pot_entropic_ot(_cost['xx'], _eps) - 0.5 * _pot_entropic_ot(_cost['yy'], _eps)) if pot is not None else None
        _rows.append({'epsilon': f'{_m:g} x mean cost', 'tgmm': _ours, 'GeomLoss (2 x)': _gl if _gl is not None else float('nan'), 'POT, from the coupling': _pt if _pt is not None else float('nan'),
                      'rel. diff. GeomLoss': reldiff(_ours, _gl), 'rel. diff. POT': reldiff(_ours, _pt)})
    pd.DataFrame(_rows).set_index('epsilon')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **MMD and energy distance.** The MMD (with the median-heuristic bandwidth, in its plug-in and unbiased forms) is compared with the same average of scikit-learn's `rbf_kernel` Gram matrices, and the energy distance with `scipy.stats.energy_distance` on each coordinate separately (it is one-dimensional) and with the definition in NumPy for the two-dimensional points.
    """)
    return


@app.cell
def _(SEED, cdist, energy_distance, gmms_by_k, mmd, n_components, np, pd, rbf_kernel, reldiff, stats, torch):
    torch.manual_seed(SEED)
    _x, _ = gmms_by_k[n_components].sample(800)
    _y, _ = gmms_by_k[2].sample(600)
    _xn, _yn = _x.cpu().double().numpy(), _y.cpu().double().numpy()
    _x, _y = torch.tensor(_xn), torch.tensor(_yn)
    _pooled = cdist(np.vstack([_xn, _yn]), np.vstack([_xn, _yn]))
    _pairs = _pooled[np.triu_indices_from(_pooled, k=1)]
    _sigma = float(np.median(_pairs[_pairs > 0]))  # the median heuristic
    _gamma = 1.0 / (2 * _sigma ** 2)
    _kxx, _kyy, _kxy = rbf_kernel(_xn, _xn, gamma=_gamma), rbf_kernel(_yn, _yn, gamma=_gamma), rbf_kernel(_xn, _yn, gamma=_gamma)
    _m, _n = len(_xn), len(_yn)
    _plugin = _kxx.mean() + _kyy.mean() - 2 * _kxy.mean()
    _unbiased = (_kxx.sum() - np.trace(_kxx)) / (_m * (_m - 1)) + (_kyy.sum() - np.trace(_kyy)) / (_n * (_n - 1)) - 2 * _kxy.mean()
    _dxx, _dyy, _dxy = cdist(_xn, _xn), cdist(_yn, _yn), cdist(_xn, _yn)
    _energy_sq = 2 * _dxy.mean() - _dxx.mean() - _dyy.mean()
    _rows = [
        ('MMD^2, plug-in', float(mmd(_x, _y)), _plugin, 'scikit-learn rbf_kernel'),
        ('MMD^2, unbiased', float(mmd(_x, _y, unbiased=True)), _unbiased, 'scikit-learn rbf_kernel'),
        ('energy distance, feature 1', float(energy_distance(_x[:, :1], _y[:, :1])), stats.energy_distance(_xn[:, 0], _yn[:, 0]), 'scipy.stats.energy_distance'),
        ('energy distance, feature 2', float(energy_distance(_x[:, 1:], _y[:, 1:])), stats.energy_distance(_xn[:, 1], _yn[:, 1]), 'scipy.stats.energy_distance'),
        ('energy distance squared, 2-D', float(energy_distance(_x, _y, squared=True)), _energy_sq, 'NumPy definition'),
    ]
    pd.DataFrame([{'quantity': q, 'tgmm': a, 'reference': b, 'reference is': r, 'relative difference': reldiff(a, b)} for q, a, b, r in _rows]).set_index('quantity')
    return


if __name__ == "__main__":
    app.run()
