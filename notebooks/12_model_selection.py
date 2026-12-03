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
    # Model Selection: Which Gaussian Mixture Should I Use?

    Fitting a mixture takes two decisions before the first EM step: how many components, and what covariance structure. A third, whether a Gaussian mixture is the right model at all, depends on the data: how many points and dimensions there are, whether clusters overlap, whether there is background noise, whether the clusters are Gaussian. This tutorial starts with the tools (`bic`, `aic`, `icl`, `select_model`) and then runs one small experiment per situation, so that every recommendation in the table at the end comes with a number.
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
    import json
    import warnings

    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    from tgmm import HDBSCAN, GaussianMixture, generate_gmm_data, select_model
    from tgmm.plotting import CATEGORICAL_PALETTE
    from tutorial_data import make_default_data

    # --- figure style (see notebooks/README.md) ---
    DOCS_RC = {'figure.dpi': 100, 'figure.titlesize': 12, 'axes.titlesize': 10.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
               'legend.fontsize': 8, 'lines.linewidth': 1.4, 'lines.markersize': 5}
    plt.rcParams.update(DOCS_RC)
    # n_init > 1 reports which random states it uses, and a fit that uses its whole budget reports that it did not converge: expected in the sweeps below
    warnings.filterwarnings('ignore', message='.*n_init.*')
    warnings.filterwarnings('ignore', message='.*Best result from random_state.*')
    warnings.filterwarnings('ignore', message='.*did not converge.*')
    SEED = 0
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_default_dtype(torch.float64)

    X_tensor, y_tensor = make_default_data(SEED, device='cpu')
    X_tensor = X_tensor.double()
    return CATEGORICAL_PALETTE, GaussianMixture, HDBSCAN, SEED, X_tensor, generate_gmm_data, json, np, plt, select_model, torch, y_tensor


@app.cell
def _(json, mo):
    # docs: hide-cell
    def asset_info(name):
        """The numbers saved in notebooks/assets/<name>.json (``{}`` if the file is not there)."""
        _dir = mo.notebook_dir()
        _path = _dir / 'assets' / f'{name}.json' if _dir is not None else None
        return json.loads(_path.read_text()) if _path is not None and _path.exists() else {}

    TABLES = asset_info('model_selection_tables')   # the experiments of sections 2 to 6, run ahead of time by scripts/make_assets/make_model_selection_tables.py
    META = TABLES.get('meta', {})

    def rows(exp, **match):
        """The results of one experiment, filtered by fields (``rows('samples', n=100)``)."""
        return [_r for _r in TABLES.get('results', []) if _r['exp'] == exp and all(_r.get(_k) == _v for _k, _v in match.items())]

    def num(value, spec=''):
        return 'n/a' if value is None else (format(value, spec) if spec else str(value))

    TABLES_NOTE = mo.md("<small>The numbers of this section were computed ahead of time by [`scripts/make_assets/make_model_selection_tables.py`](https://github.com/adriansousapoza/tgmm/blob/main/scripts/make_assets/make_model_selection_tables.py) (`make assets` reruns them), because the published page is built with reduced budgets; the notebook only loads them from `notebooks/assets/`.</small>")
    return META, TABLES, TABLES_NOTE, asset_info, num, rows


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The criteria, and what `select_model` does

    Let $\hat\ell=\sum_i\log p(x_i\mid\hat\theta)$ be the maximised log-likelihood of $n$ points and $p$ the number of free parameters. Then

    $$
    \mathrm{AIC}=-2\hat\ell+2p,\qquad
    \mathrm{BIC}=-2\hat\ell+p\ln n,\qquad
    \mathrm{ICL}=\mathrm{BIC}+2\,\mathrm{EN}.
    $$

    All three are *lower is better* (`gmm.aic(X)`, `gmm.bic(X)`, `gmm.icl(X)`). BIC charges $\ln n$ per parameter, AIC only $2$, so BIC prefers smaller models once $n>e^2\approx7$. The entropy term $\mathrm{EN}\ge0$ is the classification-entropy penalty of Biernacki, Celeux & Govaert (2000). With `mode='hard'` (default)

    $$
    \mathrm{EN}=-\sum_i\log\hat\tau_i,\qquad \hat\tau_i=\max_k r_{ik},
    $$

    the log posterior probability of the cluster each point is assigned to; with `mode='soft'` it is the full responsibility entropy $-\sum_{i,k}r_{ik}\log r_{ik}$. $\mathrm{EN}=0$ exactly when every responsibility is one-hot, so ICL then equals BIC; the more the components overlap, the larger EN and the further ICL rises above BIC. BIC and AIC ask for a mixture that *describes the density* well; ICL asks for one whose components are also *distinct clusters*.

    **Parameter count.** $p=(K-1)+Kd+p_\Sigma$: the weights (they sum to 1), the means, and the covariance parameters $p_\Sigma$, which depend on `covariance_type`:

    | `covariance_type` | $p_\Sigma$ |
    |---|---|
    | `full` | $K\,d(d+1)/2$ |
    | `diag` | $K\,d$ |
    | `spherical` | $K$ |
    | `tied_full` | $d(d+1)/2$ |
    | `tied_diag` | $d$ |
    | `tied_spherical` | $1$ |

    The 14 GPCM models have their own counts, listed in [02 -- Covariance Types](02_covariance_types.ipynb). Parameters you freeze or fix ([05 -- Constraints and Weights](05_constraints_and_weights.ipynb)) are not counted. `full` grows with $d^2$ and everything else at most linearly in $d$, which is the whole story of section 3.

    `select_model(X, n_components=range(1, 11), covariance_types=..., criterion='bic', n_init=1, random_state=None, **gmm_kwargs)` fits a `GaussianMixture` for every pair $(K,\text{type})$, stores `bic`, `aic`, `icl`, the log-likelihood and the fitted model for each in `result.table` and `result.models_`, and keeps the best one under `criterion` in `result.best_`. A pair whose fit fails is recorded with `None` scores instead of stopping the sweep. Any other `GaussianMixture` argument (`max_iter`, `reg_covar`, priors, ...) is forwarded to every fit. The cell below sweeps $K=1,\dots,8$ and the six classic covariance types on the four blobs of the other tutorials (the covariance type and $K$ are chosen together):
    """)
    return


@app.cell
def _(FAST, X_tensor, select_model):
    COV_TYPES = ('spherical', 'tied_spherical', 'diag', 'tied_diag', 'full', 'tied_full')
    KS = list(range(1, 7 if FAST else 9))
    sweep_blobs = select_model(X_tensor, n_components=KS, covariance_types=COV_TYPES, n_init=1 if FAST else 3, random_state=0, device='cpu')
    return COV_TYPES, KS, sweep_blobs


@app.cell
def _(CATEGORICAL_PALETTE, COV_TYPES, KS, np, plt, sweep_blobs):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for _ax, _crit in zip(_axes, ('bic', 'icl')):
        for _i, _t in enumerate(COV_TYPES):
            _y = np.array([next(r[_crit] for r in sweep_blobs.table if r['n_components'] == k and r['covariance_type'] == _t) for k in KS], dtype=float)
            _ax.plot(KS, _y, marker='o', color=CATEGORICAL_PALETTE[_i], label=_t)
            _ax.plot(KS[int(np.nanargmin(_y))], np.nanmin(_y), 'kD', ms=6)  # the minimum of this curve: a black diamond
        _ax.set_xlabel('n_components (K)')
        _ax.set_title(f'{_crit.upper()} (lower is better)')
    _axes[0].set_ylabel('criterion')
    _axes[0].legend(loc='upper right')
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(KS, mo, sweep_blobs):
    def _best(crit):
        _rows = [r for r in sweep_blobs.table if r[crit] is not None]
        _r = min(_rows, key=lambda r: r[crit])
        return _r['n_components'], _r['covariance_type']

    _bic, _aic, _icl = _best('bic'), _best('aic'), _best('icl')

    def _gap(crit, k):
        _full = next((r[crit] for r in sweep_blobs.table if r['n_components'] == k and r['covariance_type'] == 'full'), None)
        _others = [r[crit] for r in sweep_blobs.table if r['n_components'] == k and r['covariance_type'] != 'full' and r[crit] is not None]
        return None if _full is None or not _others else min(_others) - _full

    mo.md(f"""
    The black diamonds mark the minimum of each curve. On these blobs BIC picks $K={_bic[0]}$ with `{_bic[1]}`, AIC $K={_aic[0]}$ with `{_aic[1]}` and ICL $K={_icl[0]}$ with `{_icl[1]}` (sweeping $K\\le{KS[-1]}$). The four blobs have four different shapes (a round one, a small round one, an elongated axis-aligned one and a tilted one), so a restricted covariance type cannot describe them all: at $K=4$ the best type other than `full` is {_gap('bic', 4):.0f} BIC points behind it. Covariance type and $K$ trade off (a restricted type needs more components to cover an elongated blob), which is why the sweep over both is the safe default. The next sections change one property of the data at a time.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Few points or many?

    The same four blobs (the proportions of the other tutorials) with 40, 100, 300, 1000 and 3000 points, 20 random draws each; for every draw, the number of full-covariance components that BIC, AIC and ICL choose among $K=1,\dots,8$. The bands are the minimum and maximum over the 20 draws.
    """)
    return


@app.cell
def _(CATEGORICAL_PALETTE, META, TABLES_NOTE, mo, np, plt, rows):
    _ns = META.get('sample_sizes', [])
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for _i, (_crit, _label) in enumerate((('k_bic', 'BIC'), ('k_aic', 'AIC'), ('k_icl', 'ICL'))):
        _ks = [[r[_crit] for r in rows('samples', n=_n)] for _n in _ns]
        _mean, _lo, _hi = (np.array([f(k) for k in _ks]) for f in (np.mean, np.min, np.max))
        _axes[0].plot(_ns, _mean, marker='o', color=CATEGORICAL_PALETTE[_i], label=_label)
        _axes[0].fill_between(_ns, _lo, _hi, color=CATEGORICAL_PALETTE[_i], alpha=0.15)
    _axes[0].axhline(4, color='black', linestyle='--', linewidth=0.8)
    _axes[0].set_xscale('log')
    _axes[0].set_xlabel('number of points n')
    _axes[0].set_ylabel('chosen K (mean, and min to max)')
    _axes[0].set_title('number of components chosen')
    _axes[0].legend(loc='upper left')
    _axes[1].plot(_ns, [np.mean([r['ari_bic'] for r in rows('samples', n=_n)]) for _n in _ns], marker='o', color=CATEGORICAL_PALETTE[0])
    _axes[1].set_xscale('log')
    _axes[1].set_xlabel('number of points n')
    _axes[1].set_ylabel('ARI against the generating blobs')
    _axes[1].set_title('partition of the BIC choice (mean over draws)')
    plt.tight_layout()
    mo.vstack([plt.gcf(), TABLES_NOTE])
    return


@app.cell(hide_code=True)
def _(META, mo, np, num, rows):
    _ns = META.get('sample_sizes', [])

    def _share(n, crit, k=4):
        return np.mean([r[crit] == k for r in rows('samples', n=n)])

    _lines = ['| n | BIC: mean K, share with K = 4 | AIC: mean K, share with K = 4 | ICL: mean K, share with K = 4 | ARI of the BIC choice |', '|---|---|---|---|---|']
    for _n in _ns:
        _cells = [f"{np.mean([r[c] for r in rows('samples', n=_n)]):.1f}, {100 * _share(_n, c):.0f}%" for c in ('k_bic', 'k_aic', 'k_icl')]
        _lines.append(f"| {_n} | {_cells[0]} | {_cells[1]} | {_cells[2]} | {num(np.mean([r['ari_bic'] for r in rows('samples', n=_n)]), '.2f') if rows('samples', n=_n) else 'n/a'} |")
    mo.md('\n'.join(_lines))
    return


@app.cell(hide_code=True)
def _(mo, np, rows):
    def _m(crit, n):
        _v = [r[crit] for r in rows('samples', n=n)]
        return 'n/a' if not _v else f'{np.mean(_v):.1f}'

    def _range(crit, n):
        _v = [r[crit] for r in rows('samples', n=n)]
        return 'n/a' if not _v else f'{min(_v)} to {max(_v)}'

    def _share(crit, n, k=4):
        _v = [r[crit] == k for r in rows('samples', n=n)]
        return 'n/a' if not _v else f'{100 * np.mean(_v):.0f}%'

    mo.md(f"""
    The number of points decides what the criteria can do. With 40 points the choice is close to noise: BIC picks anything from {_range('k_bic', 40)} components across the draws. At 100 points BIC and ICL under-count (on average {_m('k_bic', 100)} and {_m('k_icl', 100)}) while AIC over-counts ({_m('k_aic', 100)}). From 300 points BIC finds $K=4$ in {_share('k_bic', 300)} of the draws, while ICL, whose entropy penalty punishes the overlap of the blobs, still under-counts ({_m('k_icl', 300)} at 300 points, {_m('k_icl', 1000)} at 1000) and AIC keeps adding components ({_m('k_aic', 300)} at 300, {_m('k_aic', 1000)} at 1000); at 3000 points the three agree on {_m('k_bic', 3000)}. The rule of thumb: a few hundred points are enough for BIC to resolve these blobs; with fewer, no criterion is reliable and a restricted covariance type or a prior (next section) helps more than the choice of criterion. AIC is the criterion that over-counts, ICL the one that merges overlapping clusters.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. How many dimensions?

    Four clusters in $d=2$ to $40$ dimensions with full covariances (moderately correlated, centres spread so that the separation relative to the cluster radius is the same in every $d$), 300 training points and 2000 held-out points, 10 random draws each. With $K=4$ known, the figure compares the held-out log-likelihood per point of five models, relative to the diagonal one: `full`, `tied_full`, `diag`, `spherical`, and `full` with an inverse-Wishart prior on the covariances ($\Psi_0=\nu_0 I$, $\nu_0=d+2$; see [04 -- Priors](04_priors.ipynb)).
    """)
    return


@app.cell
def _(CATEGORICAL_PALETTE, META, TABLES_NOTE, mo, np, plt, rows):
    _ds = META.get('dimensions', [])
    _names = ['full', 'tied_full', 'diag', 'spherical', 'full + prior']
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for _i, _name in enumerate(_names):
        _mean, _sd = [], []
        for _d in _ds:
            _vals = [r['models'][_name]['test_ll'] - r['models']['diag']['test_ll'] for r in rows('dimension', d=_d) if 'test_ll' in r['models'].get(_name, {}) and 'test_ll' in r['models'].get('diag', {})]
            _mean.append(np.mean(_vals) if _vals else np.nan)
            _sd.append(np.std(_vals) if _vals else np.nan)
        _axes[0].errorbar(_ds, _mean, yerr=_sd, marker='o', color=CATEGORICAL_PALETTE[_i], label=_name, capsize=2)
    _axes[0].axhline(0, color='black', linewidth=0.8)
    _axes[0].set_xscale('log')
    _axes[0].set_xticks(_ds)
    _axes[0].set_xticklabels(_ds)
    _axes[0].set_xlabel('dimension d')
    _axes[0].set_ylabel('held-out log-likelihood per point, minus that of `diag`')
    _axes[0].set_title('300 training points, K = 4 known')
    _axes[0].set_yscale('symlog', linthresh=1.0)
    _axes[0].set_yticks([-16, -4, -1, 0, 1])
    _axes[0].set_yticklabels(['-16', '-4', '-1', '0', '1'])
    _axes[0].legend(loc='lower left')
    _plain = ['full', 'tied_full', 'diag', 'spherical']
    _share = {_n: [np.mean([min(_plain, key=lambda t: r['models'][t]['bic']) == _n for r in rows('dimension', d=_d)]) for _d in _ds] for _n in _plain}
    _bottom = np.zeros(len(_ds))
    for _i, _n in enumerate(_plain):
        _axes[1].bar(range(len(_ds)), _share[_n], bottom=_bottom, color=CATEGORICAL_PALETTE[_i], label=_n)
        _bottom += np.array(_share[_n])
    _axes[1].set_xticks(range(len(_ds)))
    _axes[1].set_xticklabels(_ds)
    _axes[1].set_xlabel('dimension d')
    _axes[1].set_ylabel('share of the 10 draws')
    _axes[1].set_title('covariance type with the lowest BIC (K = 4)')
    _axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=4)
    plt.tight_layout()
    mo.vstack([plt.gcf(), TABLES_NOTE])
    return


@app.cell(hide_code=True)
def _(META, mo, np, rows):
    _ds = META.get('dimensions', [])
    _lines = ['| d | parameters, `full` | parameters, `diag` | held-out LL per point, `full` | `tied_full` | `diag` | `spherical` | `full` + prior |', '|---|---|---|---|---|---|---|---|']
    for _d in _ds:
        _r = rows('dimension', d=_d)

        def _ll(name):
            _v = [x['models'][name]['test_ll'] for x in _r if 'test_ll' in x['models'].get(name, {})]
            return f'{np.mean(_v):.1f}' if _v else 'n/a'

        _pf = next((x['models']['full']['n_parameters'] for x in _r if 'n_parameters' in x['models'].get('full', {})), None)
        _pd = next((x['models']['diag']['n_parameters'] for x in _r if 'n_parameters' in x['models'].get('diag', {})), None)
        _lines.append(f"| {_d} | {_pf} | {_pd} | {_ll('full')} | {_ll('tied_full')} | {_ll('diag')} | {_ll('spherical')} | {_ll('full + prior')} |")
    mo.md('\n'.join(_lines))
    return


@app.cell(hide_code=True)
def _(META, mo, np, rows):
    def _ll(name, d):
        _v = [r['models'][name]['test_ll'] for r in rows('dimension', d=d) if 'test_ll' in r['models'].get(name, {})]
        return None if not _v else float(np.mean(_v))

    def _bic_share(d, name):
        _plain = ['full', 'tied_full', 'diag', 'spherical']
        _r = rows('dimension', d=d)
        return None if not _r else float(np.mean([min(_plain, key=lambda t: x['models'][t]['bic']) == name for x in _r]))

    _d_lo, _d_mid, _d_hi = 10, 20, 40

    def _fmt(v, spec='.1f'):
        return 'n/a' if v is None else format(v, spec)

    mo.md(f"""
    The clusters here *are* full-covariance Gaussians, and `full` is still the best of the four plain types only while the data can pay for its $d(d+1)/2$ parameters per component: at $d={_d_lo}$ its held-out log-likelihood per point is {_fmt(_ll('full', _d_lo), '.2f')} against {_fmt(_ll('diag', _d_lo), '.2f')} for `diag`, at $d={_d_mid}$ it is already the worst ({_fmt(_ll('full', _d_mid), '.2f')} against {_fmt(_ll('diag', _d_mid), '.2f')}), and at $d={_d_hi}$ it collapses ({_fmt(_ll('full', _d_hi), '.1f')} against {_fmt(_ll('spherical', _d_hi), '.1f')} for `spherical`): with 75 points per cluster the estimated covariances are noisy, and singular once $n_k<d$. At $d={_d_lo}$ BIC already picks `spherical` in {_fmt(100 * (_bic_share(_d_lo, 'spherical') or 0), '.0f')}% of the draws, a doubling of $d$ earlier than the held-out likelihood turns against `full`: with $\\ln 300\\approx5.7$ per parameter its penalty is conservative when there are few points per cluster. The prior on the covariances ([04 -- Priors](04_priors.ipynb)) is the middle way. It keeps the full structure but shrinks it towards a spherical guess, and here it is the best or tied for the best model from $d=5$ on ({_fmt(_ll('full + prior', _d_lo), '.2f')} at $d={_d_lo}$, {_fmt(_ll('full + prior', _d_hi), '.1f')} at $d={_d_hi}$, ahead of `spherical`). It works because $\\Psi_0=\\nu_0 I$ is a good guess of the scale of these clusters; a prior with the wrong scale would hurt. So in high dimensions with few points per cluster, choose a restricted covariance type or `full` with a prior, and compare them with BIC or a held-out score.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Many components in many dimensions: a BIC sweep or the Dirichlet process?

    With $K=5$, $10$ or $20$ true clusters in $d=10$ dimensions and 1000 points (unit covariances, centres drawn with `spread=8` for well-separated clusters and `spread=4` for overlapping ones; 3 draws each), two ways to find $K$: fit $K=1,\dots,30$ with full covariances and take the minimum of BIC, AIC or ICL, or run the Dirichlet-process sampler of [10 -- Dirichlet Process Mixtures](10_dpgmm.ipynb) once (truncated at 30 tables, or unbounded from 30 tables; $\alpha=1$, 50 sweeps, a prior from `suggest_priors` with 10 groups) and count its active tables.
    """)
    return


@app.cell
def _(CATEGORICAL_PALETTE, META, TABLES_NOTE, mo, np, plt, rows):
    _ks = META.get('many', {}).get('k', [])
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for _ax, _regime in zip(_axes, ('separated', 'overlapping')):
        for _i, (_key, _label) in enumerate((('bic', 'BIC, full covariances'), ('aic', 'AIC, full'), ('icl', 'ICL, full'), ('bic_types', 'BIC, full / diag / spherical'),
                                             ('dp_truncated', 'DP, truncated'), ('dp_unbounded', 'DP, unbounded'))):
            _ax.plot(np.array(_ks) + 0.22 * (_i - 2.5), [np.mean([r[_key]['k'] for r in rows('many', k_true=_k, regime=_regime)]) for _k in _ks], marker='o', linewidth=0.8, color=CATEGORICAL_PALETTE[_i], label=_label)  # small x offsets: several methods find the same K
        _ax.plot(_ks, _ks, color='black', linestyle='--', linewidth=0.8, label='true K')
        _ax.set_xlabel('true number of clusters')
        _ax.set_xticks(_ks)
        _ax.set_title(f'{_regime} clusters (d = 10, n = 1000)')
    _axes[0].set_ylabel('components found (mean of 3 draws)')
    _axes[0].legend(loc='upper left')
    plt.tight_layout()
    mo.vstack([plt.gcf(), TABLES_NOTE])
    return


@app.cell(hide_code=True)
def _(META, mo, np, rows):
    _ks = META.get('many', {}).get('k', [])
    _lines = ['| clusters | regime | K: BIC / AIC / ICL, full covariances | K: BIC over the three covariance types | K: DP truncated / unbounded | ARI: BIC full / BIC types / DP unbounded | seconds: sweep (full) / sweep (3 types) / one DP run |',
              '|---|---|---|---|---|---|---|']
    for _regime in ('separated', 'overlapping'):
        for _k in _ks:
            _r = rows('many', k_true=_k, regime=_regime)
            if not _r:
                continue

            def _m(key, field='k', spec='.1f'):
                return f"{np.mean([x[key][field] for x in _r]):{spec}}"

            _types = sorted({x['bic_types']['covariance_type'] for x in _r})
            _lines.append(f"| {_k} | {_regime} | {_m('bic')} / {_m('aic')} / {_m('icl')} | {_m('bic_types')} (`{'`, `'.join(_types)}`) | {_m('dp_truncated')} / {_m('dp_unbounded')} | "
                          f"{_m('bic', 'ari', '.2f')} / {_m('bic_types', 'ari', '.2f')} / {_m('dp_unbounded', 'ari', '.2f')} "
                          f"| {np.mean([x['sweep_seconds'] for x in _r]):.0f} / {np.mean([x['bic_types']['seconds'] for x in _r]):.0f} / {np.mean([x['dp_unbounded']['seconds'] for x in _r]):.0f} |")
    mo.md('\n'.join(_lines))
    return


@app.cell(hide_code=True)
def _(META, mo, np, rows):
    def _f(key, k, regime, field='k'):
        _v = [r[key][field] for r in rows('many', k_true=k, regime=regime)]
        return 'n/a' if not _v else f'{np.mean(_v):.1f}'

    mo.md(f"""
    Up to 10 well-separated clusters BIC and ICL find the true number (AIC over-counts); the covariance model starts to matter at 20 clusters. With 20 clusters and 50 points each, a full covariance costs 65 parameters per component, and BIC with full covariances under-counts (it finds {_f('bic', 20, 'separated')} components for separated clusters and {_f('bic', 20, 'overlapping')} for overlapping ones; ICL is the same, AIC over-counts with {_f('aic', 20, 'separated')} and {_f('aic', 20, 'overlapping')}). Letting `select_model` choose the covariance type too fixes that: BIC picks `spherical` (the clusters here have unit covariance) and finds {_f('bic_types', 20, 'separated')} and {_f('bic_types', 20, 'overlapping')}. The Dirichlet-process sampler, with its inverse-Wishart prior regularising the covariances, finds {_f('dp_unbounded', 20, 'separated')} and {_f('dp_unbounded', 20, 'overlapping')} in a single run, with no range of $K$ to choose. On the overlapping, differently shaped blobs of tutorial 10 it finds four only from a start with one table and a moderate $\\alpha$, and by counting the large tables, so its number of tables is only as reliable as $\\alpha$, the start and the prior scale make it. Cost is the same order for both: a sweep of 30 fits with full covariances takes seconds, the sweep over three covariance types and one sampler run take tens of seconds. So for many components in high dimension: sweep the covariance type together with $K$ (BIC or ICL), and use the Dirichlet process when you would rather not fix a range of $K$, then look at the weights of the tables it keeps.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Noise

    A Gaussian mixture has no noise model: every point must belong to some Gaussian, so uniform background points are explained by extra components, broad ones that cover the background. Four well-separated blobs (1000 points) plus 0 to 400 uniform points in the bounding box, 5 draws each. The left panel gives the $K$ that BIC and ICL choose among $K=1,\dots,10$, once on all the points and once after dropping the points that [HDBSCAN](11_hdbscan.ipynb) calls noise (`min_cluster_size=40`, `min_samples=10`), the recipe of tutorial 11. The right panel gives the ARI of the BIC choice, computed on the clean points that each fit saw.
    """)
    return


@app.cell
def _(CATEGORICAL_PALETTE, META, TABLES_NOTE, mo, np, plt, rows):
    _counts = META.get('noise_counts', [])
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for _i, (_key, _field, _label) in enumerate((('plain', 'k_bic', 'BIC, all points'), ('plain', 'k_icl', 'ICL, all points'), ('filtered', 'k_bic', 'BIC, after HDBSCAN'), ('filtered', 'k_icl', 'ICL, after HDBSCAN'))):
        _axes[0].plot(_counts, [np.mean([r[_key][_field] for r in rows('noise', count=_c)]) for _c in _counts], marker='o', color=CATEGORICAL_PALETTE[_i], label=_label)
    _axes[0].axhline(4, color='black', linestyle='--', linewidth=0.8)
    _axes[0].set_xlabel('uniform noise points added to 1000')
    _axes[0].set_ylabel('chosen K (mean of 5 draws)')
    _axes[0].set_title('number of components chosen')
    _axes[0].legend(loc='upper left')
    for _i, (_key, _label) in enumerate((('plain', 'BIC choice, all points'), ('filtered', 'BIC choice, after HDBSCAN'))):
        _axes[1].plot(_counts, [np.mean([r[_key]['ari'] for r in rows('noise', count=_c)]) for _c in _counts], marker='o', color=CATEGORICAL_PALETTE[_i * 2], label=_label)
    _axes[1].set_xlabel('uniform noise points added to 1000')
    _axes[1].set_ylabel('ARI on the clean points')
    _axes[1].set_ylim(0.9, 1.005)
    _axes[1].set_title('partition of the clean points')
    _axes[1].legend(loc='lower left')
    plt.tight_layout()
    mo.vstack([plt.gcf(), TABLES_NOTE])
    return


@app.cell(hide_code=True)
def _(META, mo, np, rows):
    _lines = ['| noise points | noise removed by HDBSCAN | clean points removed | K by BIC, all points | K by BIC, after HDBSCAN | K by ICL, after HDBSCAN |', '|---|---|---|---|---|---|']
    for _c in META.get('noise_counts', []):
        _r = rows('noise', count=_c)
        if not _r:
            continue
        _removed = [x['filtered']['noise_removed'] for x in _r if x['filtered']['noise_removed'] is not None]
        _lines.append(f"| {_c} | {f'{100 * np.mean(_removed):.0f}%' if _removed else 'n/a'} | {100 * np.mean([x['filtered']['clean_removed'] for x in _r]):.1f}% "
                      f"| {np.mean([x['plain']['k_bic'] for x in _r]):.1f} | {np.mean([x['filtered']['k_bic'] for x in _r]):.1f} | {np.mean([x['filtered']['k_icl'] for x in _r]):.1f} |")
    mo.md('\n'.join(_lines))
    return


@app.cell(hide_code=True)
def _(mo, np, rows):
    def _m(key, field, count):
        _v = [r[key][field] for r in rows('noise', count=count)]
        return 'n/a' if not _v else f'{np.mean(_v):.1f}'

    def _removed(count):
        _v = [r['filtered']['noise_removed'] for r in rows('noise', count=count) if r['filtered']['noise_removed'] is not None]
        return 'n/a' if not _v else f'{100 * np.mean(_v):.0f}%'

    mo.md(f"""
    Noise inflates $K$ and barely touches the partition of the clean points. With 400 noise points BIC chooses {_m('plain', 'k_bic', 400)} components instead of 4 (ICL {_m('plain', 'k_icl', 400)}: its entropy penalty makes the broad noise components less attractive), yet the ARI on the clean points stays close to 1. Filtering first removes the part of the noise that HDBSCAN can tell apart from the clusters ({_removed(200)} of the 200 noise points, with almost no clean point lost) and brings $K$ back to {_m('filtered', 'k_bic', 200)} (BIC, 200 noise points) and {_m('filtered', 'k_icl', 400)} (ICL, 400 noise points). The noise that falls inside a blob cannot be removed, and the mixture does not need it removed. So with background noise: choose $K$ with ICL, or remove the noise first when the clusters are dense and separated, and never read a large $K$ as "many clusters" without looking at the weights of the extra components (a broad component with a small weight is a noise component).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Data that are not Gaussian

    A mixture of Gaussians approximates any smooth density if it has enough components, but then a component is a piece of a density, not a cluster. Three non-Gaussian datasets of 1000 points: two moons, two concentric rings, and the four blobs with heavy-tailed (Student-$t$, 3 degrees of freedom) noise. The top row is the partition of the full-covariance mixture with the $K\le12$ that BIC chooses; the bottom row is `HDBSCAN` (`min_cluster_size=40`, `min_samples=10`, grey: noise).
    """)
    return


@app.cell
def _(HDBSCAN, SEED, generate_gmm_data, np, select_model, torch):
    # the three datasets of the experiment (the same generators as scripts/make_assets/make_model_selection_tables.py)
    def moons(n, seed, noise=0.08):
        _rng = np.random.RandomState(seed)
        _t = _rng.uniform(0, np.pi, n // 2)
        _X = np.vstack([np.c_[np.cos(_t), np.sin(_t)], np.c_[1 - np.cos(_t), 0.5 - np.sin(_t)]]) + noise * _rng.randn(2 * (n // 2), 2)
        return torch.tensor(_X), np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)

    def rings(n, seed, noise=0.08):
        _rng = np.random.RandomState(seed)
        _t = _rng.uniform(0, 2 * np.pi, n)
        _r = np.where(np.arange(n) < n // 2, 1.0, 2.5)
        return torch.tensor(np.c_[_r * np.cos(_t), _r * np.sin(_t)] + noise * _rng.randn(n, 2)), (np.arange(n) >= n // 2).astype(int)

    def heavy_tailed(n, seed, df=3):
        from tutorial_data import CENTERS, COVS, N_SAMPLES
        _rng = np.random.RandomState(seed)
        _parts, _labels = [], []
        for _k, (_c, _S, _s) in enumerate(zip(CENTERS, COVS, N_SAMPLES)):
            _m = int(round(n * _s / sum(N_SAMPLES)))
            _parts.append(_c + (_rng.standard_t(df, size=(_m, 2)) / np.sqrt(df / (df - 2))) @ np.linalg.cholesky(_S).T)
            _labels += [_k] * _m
        return torch.tensor(np.vstack(_parts)), np.array(_labels)

    SHAPES = {'two moons': moons(1000, SEED), 'two rings': rings(1000, SEED), 'heavy-tailed blobs': heavy_tailed(1000, SEED)}
    SHAPE_FITS = {}
    for _name, (_X, _y) in SHAPES.items():
        _res = select_model(_X, n_components=range(1, 13), covariance_types=('full',), n_init=2, random_state=0, device='cpu')
        _labels = HDBSCAN(min_cluster_size=40, min_samples=10, device='cpu').fit_predict(_X).numpy()
        SHAPE_FITS[_name] = (_res.best_.n_components, _res.best_.predict(_X).numpy(), _labels)
    return SHAPES, SHAPE_FITS, heavy_tailed, moons, rings


@app.cell
def _(CATEGORICAL_PALETTE, SHAPES, SHAPE_FITS, plt):
    _fig, _axes = plt.subplots(2, 3, figsize=(11, 7))
    for _col, (_name, (_X, _y)) in enumerate(SHAPES.items()):
        _k, _gmm_labels, _hdb_labels = SHAPE_FITS[_name]
        for _row, (_labels, _title) in enumerate(((_gmm_labels, f'{_name}: GMM, K = {_k} by BIC'), (_hdb_labels, f'{_name}: HDBSCAN'))):
            _ax = _axes[_row, _col]
            _xn = _X.numpy()
            for _lab in sorted(set(_labels.tolist())):
                _m = _labels == _lab
                _ax.scatter(_xn[_m, 0], _xn[_m, 1], s=5, color='#bbbbbb' if _lab < 0 else CATEGORICAL_PALETTE[_lab % len(CATEGORICAL_PALETTE)], alpha=0.7)
            _ax.set_title(_title)
            _ax.set_aspect('equal', adjustable='datalim')
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(META, mo, np, rows):
    _lines = ['| dataset | true clusters | K by BIC | K by ICL | ARI, GMM at the BIC choice | ARI, GMM with the true K | ARI, HDBSCAN | HDBSCAN: clusters, share called noise |', '|---|---|---|---|---|---|---|---|']
    for _name in ('moons', 'rings', 'heavy-tailed blobs'):
        _r = rows('shapes', name=_name)
        if not _r:
            continue
        _lines.append(f"| {_name} | {_r[0]['k_true']} | {np.mean([x['k_bic'] for x in _r]):.1f} | {np.mean([x['k_icl'] for x in _r]):.1f} | {np.mean([x['ari_bic'] for x in _r]):.2f} "
                      f"| {np.mean([x['ari_true_k'] for x in _r]):.2f} | {np.mean([x['ari_hdbscan'] for x in _r]):.2f} | {np.mean([x['hdbscan_clusters'] for x in _r]):.1f}, {100 * np.mean([x['hdbscan_noise'] for x in _r]):.0f}% |")
    mo.md('\n'.join(_lines) + f"\n\n(Means over {META.get('shape_seeds', 'n/a')} draws; the figure shows one of them.)")
    return


@app.cell(hide_code=True)
def _(mo, np, rows):
    def _m(name, key, spec='.1f'):
        _v = [r[key] for r in rows('shapes', name=name)]
        return 'n/a' if not _v else f'{np.mean(_v):{spec}}'

    mo.md(f"""
    For the moons and the rings BIC asks for many components ({_m('moons', 'k_bic')} and {_m('rings', 'k_bic')}, the second at the largest $K$ allowed): each is a Gaussian piece of an arc, so $K$ is a statement about how many pieces describe the *density*, not about the number of clusters. The ARI against the two true clusters is poor at the BIC choice ({_m('moons', 'ari_bic', '.2f')} and {_m('rings', 'ari_bic', '.2f')}) and at the true $K=2$ ({_m('moons', 'ari_true_k', '.2f')} and {_m('rings', 'ari_true_k', '.2f')}), while HDBSCAN recovers both shapes ({_m('moons', 'ari_hdbscan', '.2f')} and {_m('rings', 'ari_hdbscan', '.2f')}). If the goal is a density estimate or a generative model, the BIC choice is right and the mixture is a good one; if the goal is clusters of arbitrary shape, use a density-based method ([11 -- HDBSCAN](11_hdbscan.ipynb)). Heavy tails are the intermediate case: the extra components spent on the tails inflate $K$ (BIC {_m('heavy-tailed blobs', 'k_bic')}, ICL {_m('heavy-tailed blobs', 'k_icl')}, against 4), the partition is still close to the blobs (ARI {_m('heavy-tailed blobs', 'ari_bic', '.2f')} at the BIC choice, {_m('heavy-tailed blobs', 'ari_true_k', '.2f')} at $K=4$), and HDBSCAN is *worse* ({_m('heavy-tailed blobs', 'ari_hdbscan', '.2f')}): the four blobs overlap, and its noise label takes a large share of the points.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Choosing a model

    | Your situation | Use | Evidence above |
    |---|---|---|
    | A few hundred points or fewer | BIC or ICL for $K$, expecting it to under-count when clusters overlap, and a restricted covariance type or a prior; AIC over-counts | sections 2 and 3 |
    | Many points, low $d$ | `select_model` over $K$ and the covariance type with BIC | sections 1 and 2 |
    | High $d$ relative to the points per cluster | `diag`, `spherical` or a `tied_*` type, or `full` with a covariance prior; choose among them with BIC or a held-out score | section 3 |
    | Many components, few points each | sweep the covariance type together with $K$ (a full-covariance sweep under-counts), or a Dirichlet-process run with its prior when you would rather not fix a range of $K$ | section 4, tutorial 10 |
    | Uniform background noise | ICL for $K$, or remove the noise first with HDBSCAN when the clusters are dense and separated | section 5 |
    | Clusters that are not Gaussian | BIC for a density estimate; HDBSCAN when you want the clusters themselves | section 6 |
    | You already know $K$ and the structure | fit it directly; the criteria compare alternatives, they do not validate one model | tutorial 05 for constraints |

    Two habits help in every row. Always look at the weights and sizes of the fitted components, since a tiny or a very broad component is usually a symptom (noise, a heavy tail, a too-large $K$), and compare a few criteria rather than trusting one: when BIC and ICL agree the clusters are distinct, and when they disagree the clusters overlap.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it yourself (interactive version)

    The page you are reading shows the default setting of each control below. Open the interactive version (the link at the top of the page: molab, or `marimo edit` on your machine) to change them.

    ### BIC, AIC and ICL on data of your choosing

    Choose the number of points, the dimension, the true number of clusters, how far apart the cluster centres are (in units of the cluster radius) and how many uniform noise points are added. The left plot is the `full` covariance sweep over $K=1,\dots,10$, the right one `diag`; the black diamonds are the minima.
    """)
    return


@app.cell
def _(mo):
    # docs: hide-cell
    n_widget = mo.ui.dropdown({'100': 100, '300': 300, '1000': 1000, '3000': 3000}, value='300', label='number of points')
    d_widget = mo.ui.dropdown({'2': 2, '5': 5, '10': 10, '20': 20}, value='2', label='dimension')
    k_widget = mo.ui.slider(2, 8, value=4, step=1, label='true clusters', show_value=True, debounce=True)
    sep_widget = mo.ui.slider(1.0, 6.0, value=3.0, step=0.5, label='separation', show_value=True, debounce=True)
    noise_widget = mo.ui.slider(0, 400, value=0, step=50, label='noise points', show_value=True, debounce=True)
    mo.vstack([mo.hstack([n_widget, d_widget, k_widget], justify='start'), mo.hstack([sep_widget, noise_widget], justify='start')])
    return d_widget, k_widget, n_widget, noise_widget, sep_widget


@app.cell
def _(CATEGORICAL_PALETTE, FAST, SEED, d_widget, generate_gmm_data, k_widget, n_widget, noise_widget, np, plt, sep_widget, select_model, torch):
    _d, _k, _n = d_widget.value, k_widget.value, n_widget.value
    _rng = np.random.RandomState(SEED)
    _centres = sep_widget.value * _rng.randn(_k, _d)  # the centres have standard deviation `separation` per coordinate (the clusters have 1)
    _X, _ = generate_gmm_data(list(_centres), [np.eye(_d)] * _k, [_n // _k] * _k, device='cpu', random_state=SEED)
    _X = _X.double()
    if noise_widget.value:
        _lo, _hi = _X.min(0).values.numpy() - 1, _X.max(0).values.numpy() + 1
        _X = torch.cat([_X, torch.tensor(_rng.uniform(_lo, _hi, size=(noise_widget.value, _d)))])
    _ks = list(range(1, 7 if FAST else 11))
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for _ax, _type in zip(_axes, ('full', 'diag')):
        _res = select_model(_X, n_components=_ks, covariance_types=(_type,), n_init=1, random_state=0, device='cpu')
        for _i, _crit in enumerate(('bic', 'aic', 'icl')):
            _y = np.array([next(r[_crit] for r in _res.table if r['n_components'] == k) if any(r['n_components'] == k and r[_crit] is not None for r in _res.table) else np.nan for k in _ks])
            _ax.plot(_ks, _y, marker='o', color=CATEGORICAL_PALETTE[_i], label=_crit.upper())
            if np.isfinite(_y).any():
                _ax.plot(_ks[int(np.nanargmin(_y))], np.nanmin(_y), 'kD', ms=6)
        _ax.axvline(_k, color='black', linestyle='--', linewidth=0.8)
        _ax.set_xlabel('n_components (K)')
        _ax.set_title(f'{_type} covariances (dashed: the true K = {_k})')
    _axes[0].set_ylabel('criterion (lower is better)')
    _axes[0].legend(loc='upper right')
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    - Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716-723.
    - Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461-464.
    - Celeux, G. & Govaert, G. (1995). Gaussian parsimonious clustering models. *Pattern Recognition*, 28(5), 781-793.
    - Biernacki, C., Celeux, G. & Govaert, G. (2000). Assessing a mixture model for clustering with the integrated completed likelihood. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 22(7), 719-725.
    - Keribin, C. (2000). Consistent estimation of the order of mixture models. *Sankhya, Series A*, 62(1), 49-66.
    - McLachlan, G. & Peel, D. (2000). *Finite Mixture Models*. Wiley.
    - Fraley, C. & Raftery, A. E. (2002). Model-based clustering, discriminant analysis, and density estimation. *Journal of the American Statistical Association*, 97(458), 611-631.
    - Baudry, J.-P., Raftery, A. E., Celeux, G., Lo, K. & Gottardo, R. (2010). Combining mixture components for clustering. *Journal of Computational and Graphical Statistics*, 19(2), 332-353.
    - Campello, R. J. G. B., Moulavi, D. & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD 2013*, 160-172.
    - Bouveyron, C. & Brunet-Saumard, C. (2014). Model-based clustering of high-dimensional data: a review. *Computational Statistics & Data Analysis*, 71, 52-78.
    - Miller, J. W. & Harrison, M. T. (2014). Inconsistency of Pitman-Yor process mixtures for the number of components. *Journal of Machine Learning Research*, 15, 3333-3370.
    """)
    return


if __name__ == "__main__":
    app.run()
