# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "marimo",
#     "tgmm",
#     "torch; sys_platform != 'emscripten'",
#     "numpy",
#     "matplotlib",
#     "scikit-learn",
#     "scipy",
#     "seaborn",
#     "tqdm",
#     "ipywidgets",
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
    # EM Variants: Classification, Stochastic, Annealed and Gradient EM

    EM feeds its M-step the soft responsibilities $r_{ik}$. Each variant in this notebook changes what the M-step is fed, or how the M-step is carried out: **CEM** feeds it the hard arg-max, **SEM** one sampled label per point, **DAEM** tempered responsibilities, **SAEM** a running average of sampled statistics, **online EM** mini-batch statistics, and **gradient EM** replaces the M-step by steps of a `torch.optim` optimiser. Each is run next to plain EM on the 1-D example of [01 -- Introduction](01_introduction.ipynb), from the same deliberately bad start (CEM and gradient EM, which fail from it, start from k-means instead), and the videos show the *responsibilities*, which is where the variants differ, next to the log-likelihood. The table that compares all of them is at the end. In `tgmm` the variant is `GaussianMixture(algorithm='em' | 'cem' | 'sem' | 'saem' | 'gradient')`; annealing (`temperature`) and online EM (`batch_size`, `step_size`) are options layered on top.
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

    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    from tutorial_data import REAL_MEANS_1D, REAL_STDS_1D, SIZES_1D, START_MEANS_1D, START_STD_1D, default_1d_data, default_1d_start

    # --- figure style (see notebooks/README.md) ---
    DOCS_RC = {'figure.dpi': 100, 'figure.titlesize': 12, 'axes.titlesize': 10.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
               'legend.fontsize': 8, 'lines.linewidth': 1.4, 'lines.markersize': 5}
    plt.rcParams.update(DOCS_RC)
    SEED = 0
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    return (
        REAL_MEANS_1D,
        REAL_STDS_1D,
        SIZES_1D,
        START_MEANS_1D,
        START_STD_1D,
        base64,
        default_1d_data,
        default_1d_start,
        norm,
        np,
        plt,
        torch,
    )


@app.cell
def _(base64, mo):
    # docs: hide-cell
    import json as _json

    _RAW = 'https://raw.githubusercontent.com/adriansousapoza/tgmm/main/notebooks/assets/'  # where a hosted copy of this notebook finds the files

    def asset_info(name):
        """The numbers saved next to notebooks/assets/<name>.mp4 (``{}`` if the file is not there)."""
        _dir = mo.notebook_dir()
        _path = _dir / 'assets' / f'{name}.json' if _dir is not None else None
        return _json.loads(_path.read_text()) if _path is not None and _path.exists() else {}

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

    VIDEO_NOTE = mo.md("<small>This video was rendered ahead of time by [`scripts/make_assets/make_variants_1d_videos.py`](https://github.com/adriansousapoza/tgmm/blob/main/scripts/make_assets/make_variants_1d_videos.py) (`make assets` regenerates it); the notebook only loads it from `notebooks/assets/`.</small>")

    VIDEO_INFO = {_n: asset_info(f'em_vs_{_n}') for _n in ('cem', 'sem', 'daem', 'saem', 'gradient')}

    def vnum(name, who, key, spec=''):
        """A number from the json next to a video (``who``: 'em' or 'variant_run'), formatted, or 'n/a' if it is missing."""
        _v = VIDEO_INFO[name].get(who, {}).get(key)
        return 'n/a' if _v is None else (format(_v, spec) if spec else str(_v))

    def vlist(name, who, key, spec=''):
        _v = VIDEO_INFO[name].get(who, {}).get(key)
        return 'n/a' if _v is None else ', '.join(format(_x, spec) for _x in _v)

    return VIDEO_INFO, VIDEO_NOTE, asset_info, show_video, vlist, vnum


@app.cell
def _(VIDEO_INFO, asset_info, default_1d_data, torch):
    # docs: hide-cell
    DATA1 = default_1d_data()
    X1 = torch.tensor(DATA1, dtype=torch.float64).reshape(-1, 1)

    # The numbers of the tables were computed ahead of time by scripts/make_assets/make_variants_tables.py (like the videos): the published tutorial
    # is built with TGMM_DOCS_FAST=1 and must show the same full-budget numbers as a local run.
    TABLES = asset_info('variants_tables')
    META = TABLES.get('meta', {})
    BUDGETS = META.get('budgets', {})
    NEAR = META.get('near', 0.005)  # "reaches the optimum": within this much of EM's final mean log-likelihood
    OPT = META.get('optimum_ll', VIDEO_INFO['cem'].get('optimum_ll', float('nan')))

    def rec(key, start='intro'):
        """The recorded fit ``key`` from ``start`` (``{}`` if the file with the tables is not there)."""
        return TABLES.get('fits', {}).get(f'{key}|{start}', {})

    def num(x, spec=''):
        return 'n/a' if x is None else (format(x, spec) if spec else str(x))

    def until(r):
        """Iterations until within NEAR of the optimum, or 'not within <budget>'."""
        _f = r.get('first')
        return str(_f) if _f is not None else f"not within {r.get('history_length', 1) - 1}"

    def weights_of(r, spec='.2f', ordered=False):
        _w = r.get('weights', [])
        return ', '.join(format(_x, spec) for _x in (sorted(_w) if ordered else _w))

    def outcome(r):
        if 'll' not in r:
            return 'n/a'
        if r['ll'] >= OPT - NEAR:
            return 'optimum'
        return 'a weight below 0.01' if r['min_weight'] < 0.01 else 'short of the optimum'

    return (
        BUDGETS,
        DATA1,
        META,
        NEAR,
        OPT,
        TABLES,
        X1,
        num,
        outcome,
        rec,
        until,
        weights_of,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The example, and the M-step all variants share

    All comparisons use the 1-D example of [01 -- Introduction](01_introduction.ipynb) (`tutorial_data.default_1d_data`): 6000 points from three Gaussians with means $-2,\,2,\,6$, standard deviations $2,\,1,\,3$ and weights $1/3,\,1/6,\,1/2$. The start is the introduction's too, a deliberately bad one: all three components begin close together around $10$ (means $9.5,\,10,\,10.5$), each with standard deviation $2.5$ and weight $1/3$. They are far from two of the three true clusters and almost indistinguishable from one another, so at first the responsibilities carry little information. The videos of CEM and gradient EM, which fail from this start, start from the k-means solution instead (the default start of `GaussianMixture`); the table at the end runs every variant from both starts.
    """)
    return


@app.cell
def _(
    DATA1,
    REAL_MEANS_1D,
    REAL_STDS_1D,
    SIZES_1D,
    START_MEANS_1D,
    START_STD_1D,
    default_1d_start,
    norm,
    np,
    plt,
):
    _x = np.linspace(DATA1.min() - 1, DATA1.max() + 1, 600)
    _w = np.array(SIZES_1D) / sum(SIZES_1D)
    _, _, _w0 = default_1d_start()
    _fig, _ax = plt.subplots(figsize=(6.5, 4.5))
    _ax.hist(DATA1, bins=60, density=True, color='0.85', label='data')
    _ax.plot(_x, sum(_w[_k] * norm.pdf(_x, REAL_MEANS_1D[_k], REAL_STDS_1D[_k]) for _k in range(3)), 'k--', label='true mixture')
    _start = sum(_w0[_k] * norm.pdf(_x, START_MEANS_1D[_k], START_STD_1D) for _k in range(3))
    _ax.plot(_x, _start, color='C3', label='the start (mixture of the three initial components)')
    _ax.set_xlabel('x')
    _ax.set_ylabel('density')
    _ax.set_title('The data and the common start')
    _ax.legend()
    plt.gcf()
    return


@app.cell
def _(META, NEAR, OPT, asset_info, mo, num, rec, until):
    _intro_iterations = asset_info('em_1d').get('iterations', 'about 400')
    mo.md(f"""
    From this start the mean log-likelihood is {num(META.get('em_ll0'), '.2f')}. A single EM iteration lifts it to {num(META.get('em_ll1'), '.3f')}, and then EM crawls: it is at {num(META.get('em_ll100'), '.4f')} after 100 iterations and at {num(META.get('em_ll200'), '.4f')} after 200, and it needs {until(rec('em'))} iterations to come within {NEAR:g} of the optimum {OPT:.4f}. That crawl is what makes this start a good test bed: the variants differ in what they do on it.

    Two conventions hold for everything below. The videos and the tables run each variant for a fixed number of iterations *without a stopping rule*, so that the whole path is visible; stopping rules are the subject of a section of their own. And all fits use **float64**: on a plateau the mean log-likelihood changes by less than float32 can resolve (about $2\\times10^{{-7}}$ near $-2.9$), so a stopping rule based on its change fires there and a run looks converged while it is still on the plateau. The introduction's recording of this run stops when the log-likelihood changes by less than $10^{{-9}}$, which happens after {_intro_iterations} iterations in float32 and after {num(META.get('em_iterations_intro_rule_float64'))} in float64; the library's `tol=1e-10` ends EM after {num(META.get('em_iterations_tol_1e_10'))} iterations in float64.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The M-step

    In one dimension, for any weights $\tilde r_{ik}\ge0$ with $\sum_k\tilde r_{ik}=1$ (soft or one-hot), the M-step is

    $$
    n_k=\sum_i\tilde r_{ik},\qquad
    \pi_k=\frac{n_k}{n},\qquad
    \mu_k=\frac1{n_k}\sum_i\tilde r_{ik}\,x_i,\qquad
    \sigma_k^2=\frac1{n_k}\sum_i\tilde r_{ik}\,(x_i-\mu_k)^2 ,
    $$

    plus `reg_covar` on the variance, and the covariance forms of [02 -- Covariance Types](02_covariance_types.ipynb) in more dimensions. It is the maximiser over $\theta=(\pi,\mu,\sigma^2)$ of the expected complete-data log-likelihood

    $$
    Q(\theta\mid\tilde r)=\frac1n\sum_{i=1}^n\sum_{k=1}^K\tilde r_{ik}\Big[\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\sigma_k^2)\Big].
    $$

    **EM** takes $\tilde r_{ik}=r_{ik}(\theta^{(t)})=\pi_k\mathcal N(x_i\mid\mu_k,\sigma_k^2)\big/\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\sigma_j^2)$, the E-step of [01 -- Introduction](01_introduction.ipynb), computed with the current parameters. Every variant below except gradient EM keeps this M-step and changes $\tilde r$ (or the statistics $n_k$, $\sum_i\tilde r_{ik}x_i$, $\sum_i\tilde r_{ik}x_i^2$ built from it); gradient EM keeps $\tilde r=r(\theta^{(t)})$ and changes the M-step.

    ### How to read the videos

    Each video has EM in the top row and one variant in the bottom row, both started from the same parameters. The **left** panel is the fit: the histogram, the true mixture (dashed), the three fitted components and their sum. The **middle** panel is the *responsibilities*. The black lines are the curves $r_k(x)$ that the current parameters assign (stacked: the lower line is $r_1(x)$, the upper one $r_1(x)+r_2(x)$). The bars are the histogram, each bin split into the share of its points that the M-step receives for each component: for EM that share is the average of $r_{ik}$ over the bin, so the bars follow the lines. For a variant the bars show what it feeds the M-step, and how they depart from the lines is what each video is about; $n_k$, the column sums of what is fed, is printed in the corner. The **right** panel is the mean log-likelihood of each run so far, on a logarithmic iteration axis (for DAEM it is the likelihood of the current parameters, not the tempered quantity). The colour of a component is the same in every panel.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Classification EM (CEM)

    Recall that EM maximises the mixture log-likelihood $\ell(\theta)=\sum_i\log\sum_k\pi_k\mathcal N(x_i\mid\mu_k,\sigma_k^2)$. CEM (Celeux and Govaert, 1992) maximises instead the **classification log-likelihood** over the parameters *and* a hard labelling $z_i\in\{1,\dots,K\}$:

    $$
    \ell_C(\theta,z)=\sum_{i=1}^{n}\log\big(\pi_{z_i}\,\mathcal N(x_i\mid\mu_{z_i},\sigma_{z_i}^2)\big)
    =\ell(\theta)+\sum_{i=1}^{n}\log r_{i z_i}(\theta),
    $$

    where the second form follows from $\pi_k\mathcal N(x_i\mid\mu_k,\sigma_k^2)=r_{ik}(\theta)\,f(x_i\mid\theta)$ with $f$ the mixture density. Since $\log r_{iz_i}\le0$, $\ell_C\le\ell$: CEM maximises the likelihood minus a penalty for every point that its component does not own with certainty, and the two coincide only when the responsibilities are all $0$ or $1$ (well-separated components). It maximises $\ell_C$ by coordinate ascent, so one iteration is

    1. **E-step**: the responsibilities $r_{ik}(\theta^{(t)})$;
    2. **C-step**: $\hat z_i=\arg\max_k r_{ik}$, which maximises $\sum_i\log r_{iz_i}$ over $z$;
    3. **M-step**: the formulas above with $\tilde r_{ik}=\mathbb 1[\hat z_i=k]$, which maximises $\ell_C(\theta,\hat z)$ over $\theta$.

    Neither step can decrease $\ell_C$ and there are finitely many partitions, so CEM stops after finitely many iterations, as soon as the partition no longer changes. What it finds is a fixed point of $\ell_C$, not of $\ell$: its estimates are biased when components overlap, because they ignore the points a component shares with its neighbours. In `tgmm`: `GaussianMixture(algorithm='cem')`.
    """)
    return


@app.cell
def _(mo, vnum):
    mo.md(f"""
    ### CEM against EM

    This video starts both runs from the k-means solution, the default start of `GaussianMixture`, and not from the introduction's bad start: from that one CEM fails outright, as shown below the video. EM (top) feeds the M-step the soft responsibilities, so in a bin where two components overlap the bar is split between them and follows the black lines. CEM (bottom) feeds it the arg-max: every point goes wholly to the component with the largest $r_{{ik}}$, so a bar has a single colour unless its bin straddles a boundary, and the boundaries are steps, not the smooth curves. EM gets within 0.005 of the optimum after {vnum('cem', 'em', 'first_iteration_near_optimum')} iterations; the CEM partition stops changing after {vnum('cem', 'variant_run', 'iterations')}. **Press play, or drag the timeline to scrub through the iterations.**
    """)
    return


@app.cell(hide_code=True)
def _(VIDEO_NOTE, mo, show_video):
    mo.vstack([show_video('em_vs_cem'), VIDEO_NOTE])
    return


@app.cell
def _(META, TABLES, VIDEO_INFO, mo, num, rec, vlist, vnum, weights_of):
    _em_ll = VIDEO_INFO['cem'].get('em', {}).get('ll')
    _cem_ll = VIDEO_INFO['cem'].get('variant_run', {}).get('ll')
    _gap = f'{_em_ll - _cem_ll:.3f}' if _em_ll is not None and _cem_ll is not None else 'n/a'
    _em_w = sorted(rec('em', 'kmeans').get('weights', []))  # EM's converged weights (the video shows the first 150 iterations)
    _cem_w = sorted(VIDEO_INFO['cem'].get('variant_run', {}).get('weights', []))
    _s, _bad = TABLES.get('cem_from_em_optimum', {}), TABLES.get('cem_intro_start', {})
    mo.md(f"""
    CEM ends at a fixed point of its own objective: a mean log-likelihood of {vnum('cem', 'variant_run', 'll', '.4f')}, {_gap} below EM's {vnum('cem', 'em', 'll', '.4f')}, with (sorted) weights {', '.join(f'{_w:.2f}' for _w in _cem_w)} against EM's {', '.join(f'{_w:.2f}' for _w in _em_w)}. It is biased, and not because of the start: started from EM's own solution it does not stay either, it moves to {num(_s.get('ll'), '.4f')} (weights {weights_of(_s, ordered=True)}). The components of this example overlap, so this is the bias of $\\ell_C$ at work: each component is fitted to the points that fall on its side of the partition, not to the points it generated.

    **From the introduction's bad start CEM fails.** The first C-step gives every point to the component with the largest $\\pi_k\\mathcal N$, which with equal weights and equal variances is the component with the nearest mean. So the component at $9.5$ takes everything left of $9.75$, and the first M-step receives $n_k=$ {', '.join(f'{_n:.0f}' for _n in _bad.get('nk_first', []))}. The partition stops changing after {_bad.get('iterations')} iterations, with weights {', '.join(f'{_w:.3f}' for _w in _bad.get('weights', []))} and standard deviations {', '.join(f'{_w:.3f}' for _w in _bad.get('stds', []))}: one wide component owns almost all of the data, and the other two have shrunk onto the few points they were given. The mean log-likelihood there is {num(_bad.get('ll'), '.4f')}, hardly better than what a single Gaussian reaches ({num(META.get('single_gaussian_ll'), '.4f')}). With hard assignments there is no way back: a component that has shrunk onto a handful of points explains those points far better than any other component could, so the C-step keeps them there and nothing is shared. The table at the end has this run in its bad-start columns.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stochastic EM (SEM)

    SEM (Celeux and Diebolt, 1985) keeps the soft E-step but replaces the C-step by a random one. Each iteration draws a label for every point from its responsibilities,

    $$
    z_i^{(t)}\sim\operatorname{Categorical}\big(r_{i1}(\theta^{(t)}),\dots,r_{iK}(\theta^{(t)})\big),\qquad
    \tilde r_{ik}=\mathbb 1\big[z_i^{(t)}=k\big],
    $$

    and runs the usual M-step on that one-hot matrix, i.e. maximises the complete-data log-likelihood of the *imputed* data. Because $\mathbb E[\tilde r_{ik}]=r_{ik}$, the statistics SEM feeds the M-step are an unbiased but noisy version of EM's: $n_k$ is a sum of $n$ independent Bernoulli draws, so it fluctuates by about $\sqrt{\sum_i r_{ik}(1-r_{ik})}$ from sweep to sweep, and in a histogram bin with $m$ points the sampled share of a component has standard deviation $\sqrt{r(1-r)/m}$ around the curve $r_k(x)$.

    The sequence $\theta^{(t)}$ is a **Markov chain**: given $\theta^{(t)}$ the next value depends only on fresh draws, so it does not converge to a point but wanders around a stationary distribution located near the maximum-likelihood estimate (Celeux and Diebolt, 1985; Nielsen, 2000). `tgmm` therefore runs exactly `max_iter` sweeps (no stopping rule) and reports one estimate from the sweeps after a burn-in (`sem_burn_in`, by default a fifth of the sweeps): the sweep with the highest likelihood, `sem_estimate='best'` (the default), or the average of the sweeps, `sem_estimate='mean'`. A component that is emptied by the sampling (fewer than one point) is re-seeded and counted in `n_empty_components_`.
    """)
    return


@app.cell
def _(mo, vlist, vnum):
    mo.md(f"""
    ### SEM against EM from the bad start

    In the video the SEM bars (bottom) jitter around the black lines, a little where a bin holds many points and visibly more in the sparse tails, while EM's bars (top) sit exactly on them. The LL panel shows what that noise buys and costs. SEM (seed 0) gets within 0.005 of the optimum after {vnum('sem', 'variant_run', 'first_iteration_near_optimum')} sweeps, EM after {vnum('sem', 'em', 'first_iteration_near_optimum')} iterations, and after {vnum('sem', 'variant_run', 'iterations')} sweeps SEM's mean log-likelihood is {vnum('sem', 'variant_run', 'll', '.4f')} against EM's {vnum('sem', 'em', 'll', '.4f')}; the trace keeps a small wobble where EM's is flat, which is the Markov chain moving around its stationary distribution. Its $n_k$ at the end, {vlist('sem', 'variant_run', 'nk_fed_last', '.0f')}, are one draw's counts, not the weights. **One seed is an anecdote**, so the table below repeats the run.
    """)
    return


@app.cell(hide_code=True)
def _(VIDEO_NOTE, mo, show_video):
    mo.vstack([show_video('em_vs_sem'), VIDEO_NOTE])
    return


@app.cell
def _(BUDGETS, NEAR, TABLES, mo, rec, until):
    _rows = [f'| seed | sweeps until within {NEAR:g} of the optimum | final mean log-likelihood, `sem_estimate=\'best\'` | final mean log-likelihood, `sem_estimate=\'mean\'` |', '|---|---|---|---|']
    _firsts = []
    for _r in TABLES.get('sem_seeds', []):
        _firsts.append(_r['first'])
        _rows.append(f"| {_r['seed']} | {_r['first'] if _r['first'] is not None else 'not within ' + str(BUDGETS.get('sem_sweeps'))} | {_r['ll_best']:.4f} | {_r['ll_mean']:.4f} |")
    _done = [_f for _f in _firsts if _f is not None]
    mo.md('\n'.join(_rows) + f"""

    EM needs {until(rec('em'))} iterations. {len(_done)} of the {len(_firsts)} seeds get within {NEAR:g} of the optimum in {BUDGETS.get('sem_sweeps')} sweeps, the fastest after {min(_done) if _done else 'n/a'} sweeps and the slowest after {max(_done) if _done else 'n/a'}: SEM's randomness is not a reliable way off a plateau, it makes the time to leave it random (some seeds leave it earlier than EM, some later). The `'mean'` estimate averages parameters over the sweeps after the burn-in, which is only sensible once the chain has settled: while a run is still moving from the plateau to the optimum, the average of the parameters along that path is not a good fit.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Deterministic annealing EM (DAEM)

    DAEM (Ueda and Nakano, 1998) keeps EM's M-step and **tempers the E-step**: the responsibilities are computed at an inverse temperature $\beta\in(0,1]$,

    $$
    r_{ik}(\beta)=\frac{\big(\pi_k\mathcal N(x_i\mid\mu_k,\sigma_k^2)\big)^{\beta}}{\sum_j\big(\pi_j\mathcal N(x_i\mid\mu_j,\sigma_j^2)\big)^{\beta}} .
    $$

    This is the exact maximiser over a distribution $q_i$ of $\sum_k q_{ik}\log(\pi_k\mathcal N(x_i\mid\mu_k,\sigma_k^2))-\frac1\beta\sum_k q_{ik}\log q_{ik}$, the EM bound with its entropy term weighted by $1/\beta$ (a free energy at temperature $1/\beta$). At $\beta=1$ it is EM's E-step; as $\beta\to0$ every $r_{ik}\to1/K$, so the early M-steps see almost no assignment at all and cannot commit to a poor partition. The schedule raises $\beta$ geometrically from $\beta_0$ to $1$ over $n_\text{anneal}$ iterations,

    $$
    \beta_t=\beta_0^{\,1-t/n_\text{anneal}}\quad(t<n_\text{anneal}),\qquad\beta_t=1\quad\text{afterwards},
    $$

    and the run is plain EM from there on. In `tgmm`: `GaussianMixture(temperature=(beta_0, n_anneal))`. While $\beta<1$ the convergence test is suspended and `log_likelihood_history_` holds the tempered normaliser, not the log-likelihood; the video draws the likelihood of the current parameters.
    """)
    return


@app.cell
def _(mo, vnum):
    mo.md(f"""
    ### DAEM against EM from the bad start

    In the video, DAEM (bottom, $\\beta_0=0.9$, $n_\\text{{anneal}}=30$) starts with responsibilities that are visibly flatter than EM's, the lines being those of the tempered posterior, and by iteration 30 they have become EM's. What that changes in the long run is what the LL panel shows: DAEM is within 0.005 of the optimum at iteration {vnum('daem', 'variant_run', 'first_iteration_near_optimum')}, EM at {vnum('daem', 'em', 'first_iteration_near_optimum')}. Tempering did not rescue EM from this start, it did not make it faster either. The table varies the starting temperature.
    """)
    return


@app.cell(hide_code=True)
def _(VIDEO_NOTE, mo, show_video):
    mo.vstack([show_video('em_vs_daem'), VIDEO_NOTE])
    return


@app.cell
def _(BUDGETS, META, NEAR, TABLES, mo, num, rec, until):
    _rows = [f"| `temperature` | spread of the three means after the 30 annealing iterations | iterations until within {NEAR:g} of the optimum | mean log-likelihood after {BUDGETS.get('daem')} iterations | iterations when stopped by `tol=1e-10` |", '|---|---|---|---|---|']
    _by = {_r['beta0']: _r for _r in TABLES.get('daem_beta0', [])}
    _e = rec('em')
    _rows.append(f"| none (plain EM) | - | {until(_e)} | {num(_e.get('ll'), '.4f')} | {num(META.get('em_iterations_tol_1e_10'))} |")
    for _b, _r in _by.items():
        _rows.append(f"| ({_b:g}, 30) | {_r['spread_after_annealing']:.1e} | {_r['first'] if _r['first'] is not None else 'not within ' + str(BUDGETS.get('daem'))} | {_r['ll']:.4f} | {_r['library_tol_1e_10_iterations']} |")
    _lo = [_by[_b] for _b in (0.5, 0.3) if _b in _by]
    _all = all(_r['first'] is not None for _r in _by.values())
    mo.md('\n'.join(_rows) + f"""

    The count starts after the 30 annealing iterations, whose recorded values are tempered, and the runs have no stopping rule. A stronger annealing (smaller $\\beta_0$) flattens the early responsibilities more, and from this start {'every setting reaches' if _all else 'not every setting reaches'} EM's optimum within the budget, later the stronger the annealing. With $\\beta_0=0.5$ and $0.3$ the three components are almost identical when the annealing ends (the second column): the likelihood is that of a single Gaussian ({num(META.get('single_gaussian_ll'), '.4f')}) and grows so slowly that `tol=1e-10` stops a `fit` right there (last column), although iterating on does lead out of that state, after {' and '.join(str(_r['first']) for _r in _lo) if _lo else 'n/a'} iterations. Annealing is meant for early assignments that are over-confident and wrong; here the start's problem is that the components lie on top of each other, and tempering pushes them further together instead of apart.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stochastic approximation EM (SAEM)

    SAEM (Delyon, Lavielle and Moulines, 1999) removes SEM's wobble by averaging. Write $s(\tilde r)=\big(n_k,\ \sum_i\tilde r_{ik}x_i,\ \sum_i\tilde r_{ik}x_i^2\big)_k$ for the sufficient statistics the M-step needs (the M-step is a closed-form map $\theta=\mathcal M(s)$ of them). Each iteration draws labels $z^{(t)}$ as in SEM, but instead of using their statistics directly it moves a running estimate $\hat s_t$ towards them with a Robbins-Monro step,

    $$
    \hat s_t=\hat s_{t-1}+\gamma_t\big(s(z^{(t)})-\hat s_{t-1}\big),\qquad\theta^{(t)}=\mathcal M(\hat s_t).
    $$

    With $\gamma_t=1$ this is exactly SEM. With $\gamma_t<1$ the sampling noise is averaged over iterations; if $\sum_t\gamma_t=\infty$ and $\sum_t\gamma_t^2<\infty$, the sequence converges to a stationary point of $\ell$ (Delyon et al., 1999), so, unlike SEM, SAEM *does* converge to a point. The price is that the running average remembers the start: $\hat s_t$ is a weighted average of all the draws so far, including the early ones from a poor $\theta$. The `tgmm` default is $\gamma_t=(t+2)^{-0.7}$ (`step_size='auto'`); `step_size` also takes a number or a function $t\mapsto\gamma_t$. The averaged sampled labels, $\bar z_t$ with $\bar z_t=\bar z_{t-1}+\gamma_t(z^{(t)}-\bar z_{t-1})$, have the same $n_k$ and $\sum_i\bar z_{ik}x_i$ as $\hat s_t$ (the video shows them), and so does $\sum_i\bar z_{ik}x_i^2$. `tgmm` blends the centred scatter $W_k=\sum_i\tilde r_{ik}(x_i-\bar x_k)^2$ of each draw instead of the raw second moment, and that blend is only approximate while the means are still moving, because the scatter about a moving mean also has a between-iteration term; the approximation vanishes as the iterates settle.
    """)
    return


@app.cell
def _(BUDGETS, NEAR, mo, num, rec, until):
    _rows = [f"| `step_size` | iterations until within {NEAR:g} of the optimum | mean log-likelihood after {BUDGETS.get('budget')} iterations |", '|---|---|---|']
    for _label, _key in (("`'auto'`, $\\gamma_t=(t+2)^{-0.7}$ (the default)", 'saem_default'), ('two-phase: $\\gamma_t=1$ for $t\\le500$, then $(t-500)^{-0.7}$', 'saem_two_phase')):
        _r = rec(_key)
        _rows.append(f"| {_label} | {until(_r)} | {num(_r.get('ll'), '.4f')} |")
    mo.md('\n'.join(_rows) + f"""

    From this start the default schedule is far too slow: it starts damping the updates at the second iteration, long before the chain has left the plateau, and {BUDGETS.get('budget')} iterations later it is still not near the optimum. The standard remedy is a **two-phase** schedule: $\\gamma_t=1$ for a burn-in, which is SEM, so that the chain explores and leaves the plateau, and a decaying $\\gamma_t$ afterwards, which averages the noise out. The burn-in has to be longer than the time the chain needs to leave the plateau (500 sweeps here, chosen by looking at the SEM traces above); a finite number of steps of size 1 does not change the conditions on $\\sum\\gamma_t$ and $\\sum\\gamma_t^2$. The video shows that schedule: the first 500 iterations are the SEM run of the previous section (same seed), and after that SAEM's responsibilities and likelihood stop wobbling and settle at the optimum.
    """)
    return


@app.cell(hide_code=True)
def _(VIDEO_NOTE, mo, show_video):
    mo.vstack([show_video('em_vs_saem'), VIDEO_NOTE])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Gradient EM

    EM's M-step is a closed-form maximisation of $Q(\theta\mid\theta^{(t)})$, and for many models there is none. **Gradient EM** does the E-step as usual and then takes *steps of a gradient-based optimiser on $-Q$* with the responsibilities held fixed, instead of maximising it exactly (Balakrishnan, Wainwright and Yu, 2017; for Gaussian mixtures also Zhou et al., 2025). With $r=r(\theta^{(t)})$ fixed,

    $$
    Q(\theta\mid\theta^{(t)})=\frac1n\sum_{i,k}r_{ik}\Big[\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\sigma_k^2)\Big],\qquad
    \theta\leftarrow\text{optimiser step on }-Q(\theta\mid\theta^{(t)}).
    $$

    Why this is a sensible update. By Fisher's identity, the gradient of $Q(\theta\mid\theta^{(t)})$ at $\theta=\theta^{(t)}$ is the gradient of the mean log-likelihood $\frac1n\ell(\theta^{(t)})$, so a gradient step on $Q$ is a gradient step on the likelihood. And any step that increases $Q$ increases $\ell$: $\ell(\theta')\ge\mathcal F(r,\theta')$, the EM bound of [01 -- Introduction](01_introduction.ipynb), and $\mathcal F(r,\theta')-\mathcal F(r,\theta^{(t)})=n\,\big[Q(\theta'\mid\theta^{(t)})-Q(\theta^{(t)}\mid\theta^{(t)})\big]$ (with $\mathcal F$ the sum over the points, as there; the entropy term does not depend on $\theta$), so the likelihood is non-decreasing for every step that improves $Q$ (a *generalised EM*, Dempster, Laird and Rubin, 1977). A step so large that it overshoots and lowers $Q$ carries no such guarantee, and the log-likelihood can go down.

    **EM is itself a gradient step, with a preconditioner.** For the means in one dimension, $\partial Q/\partial\mu_k=\frac{n_k}{n}\,\frac{\bar x_k-\mu_k}{\sigma_k^2}$ with $\bar x_k=\sum_ir_{ik}x_i/n_k$, so

    $$
    \mu_k^{\text{EM}}=\bar x_k=\mu_k+\underbrace{\frac{n\,\sigma_k^2}{n_k}}_{\text{step size of component }k}\ \frac{\partial Q}{\partial\mu_k}.
    $$

    The M-step is a gradient step whose size is matched to each component's curvature, large for a wide or sparsely populated component. Likewise the gradient of $Q$ with respect to the weight logits $a_k$ ($\pi=\operatorname{softmax}(a)$) is $\frac{n_k}{n}-\pi_k$, which vanishes exactly when $\pi$ equals the M-step weights. The same holds for the covariances and in several dimensions, with a positive-definite matrix in place of the scalar $n\sigma_k^2/n_k$ (Xu and Jordan, 1996; Lange, 1995). A fixed learning rate cannot match all of these at once, and that is the difference between gradient EM and EM that this section is about. The cell below checks the identity on the start of this notebook.
    """)
    return


@app.cell
def _(X1, default_1d_start, mo, torch):
    _m, _v, _w = default_1d_start()
    _x = X1.squeeze(1).double()
    _n = _x.shape[0]
    _mu = torch.tensor(_m.ravel(), dtype=torch.float64, requires_grad=True)
    _var = torch.tensor(_v.ravel(), dtype=torch.float64)
    _pi = torch.tensor(_w, dtype=torch.float64)
    _pi = _pi / _pi.sum()
    _logp = torch.log(_pi) - 0.5 * torch.log(2 * torch.pi * _var) - 0.5 * (_x[:, None] - _mu) ** 2 / _var  # log(pi_k N(x_i | mu_k, var_k))
    _r = torch.softmax(_logp, dim=1).detach()
    _q = (_r * _logp).sum() / _n
    (_grad,) = torch.autograd.grad(_q, _mu)
    _nk = _r.sum(0)
    _em = (_r * _x[:, None]).sum(0) / _nk
    _eta = _n * _var / _nk
    _pre = _mu.detach() + _eta * _grad
    _rows = ['| component | start $\\mu_k$ | EM (M-step) | gradient step with $\\eta_k=n\\sigma_k^2/n_k$ | gradient step with $\\eta=1$ | $\\eta_k$ |', '|---|---|---|---|---|---|']
    for _k in range(3):
        _rows.append(f'| {_k + 1} | {_mu[_k].item():.3f} | {_em[_k].item():.6f} | {_pre[_k].item():.6f} | {(_mu.detach() + _grad)[_k].item():.4f} | {_eta[_k].item():.1f} |')
    mo.md('\n'.join(_rows) + f"""

    The preconditioned gradient step lands on EM's mean for every component (largest difference {(_pre - _em).abs().max().item():.1e}); with a step size of 1 the means barely move, because $\\eta_k$ here is about {_eta.mean().item():.0f}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Gradient EM in `tgmm`

    ```python
    GaussianMixture(n_components=3, algorithm='gradient', optimizer='adam', lr=0.05, inner_steps=1).fit(X)
    ```

    Each iteration is one E-step followed by `inner_steps` steps of `optimizer` on $-Q$. `optimizer` is the name of any `torch.optim` optimiser (`'sgd'`, `'adam'`, `'adamw'`, `'rmsprop'`, `'adagrad'`, `'lbfgs'`, ...), a `torch.optim.Optimizer` subclass (built as `cls(params, lr=lr, **optimizer_kwargs)`), or a function `params -> optimizer` that takes over all settings, for instance to give parameter groups their own learning rates (the parameters are passed as `[weight logits, means, covariance parameters]`). The optimiser works in an unconstrained parametrisation, so every step is a valid mixture: weights are the softmax of logits, means are free, and a covariance is a Cholesky factor with log-diagonal (`'full'`) or log-variances (`'diag'`, `'spherical'`, and the tied versions), plus `reg_covar` on the diagonal as in the M-step. `lr` is the learning rate, and `tol`, `convergence`, `temperature` and `batch_size` work as for EM; the log-likelihood is *not* guaranteed to increase, and a step that produces non-finite parameters stops the run with a warning at the last finite ones. Options that act on the M-step itself (priors, weight, mean and covariance bounds or fixed values, frozen components, sample weights, GPCM covariance codes and the Gibbs sampler) are refused rather than silently ignored.
    """)
    return


@app.cell
def _(mo, rec, vnum):
    _adam = rec('adam', 'intro')
    mo.md(f"""
    ### Gradient EM against EM

    The video runs Adam with learning rate $0.05$, the optimiser and rate one would reach for first, from the k-means start, where it works; the table below shows what the same optimiser does from the introduction's bad start. EM (top) is within 0.005 of the optimum at iteration {vnum('gradient', 'em', 'first_iteration_near_optimum')}. Gradient EM (bottom) feeds its optimiser the *same kind* of responsibilities, soft ones from the E-step, so the bars follow the lines just as EM's do. What differs is the update: gradient EM is within 0.005 at iteration {vnum('gradient', 'variant_run', 'first_iteration_near_optimum')}, because an Adam step moves each parameter by about `lr` per iteration, where EM's M-step jumps to the maximiser of $Q$. After {vnum('gradient', 'variant_run', 'iterations')} iterations the run is at {vnum('gradient', 'variant_run', 'll', '.4f')}, EM at {vnum('gradient', 'em', 'll', '.4f')}.

    **From the bad start the same run fails**: after {_adam.get('n_iter')} iterations it has a mean log-likelihood of {_adam.get('ll', float('nan')):.4f} and weights {', '.join(f'{_w:.3f}' for _w in _adam.get('weights', []))}, one component that has taken the data and two that have lost their weight.
    """)
    return


@app.cell(hide_code=True)
def _(VIDEO_NOTE, mo, show_video):
    mo.vstack([show_video('em_vs_gradient'), VIDEO_NOTE])
    return


@app.cell
def _(BUDGETS, mo, num, outcome, rec, until, weights_of):
    _configs = [('Adam, `lr=0.05` (the video)', 'adam'), ('Adam, `lr=0.05`, but `0.001` for the weight logits', 'adam_small_logit_lr'),
                ('SGD, `lr=0.5`', 'sgd_small'), ('SGD, `lr=2`', 'sgd_large'), ('SGD, `lr=3`', 'sgd_diverges'), ('L-BFGS, `lr=0.5`', 'lbfgs')]
    _rows = [f"| optimiser | bad start: mean log-likelihood after at most {BUDGETS.get('gradient')} iterations | bad start: result | weights | k-means start: iterations until within 0.005 of the optimum |", '|---|---|---|---|---|']
    _em, _em_k = rec('em'), rec('em', 'kmeans')
    _rows.append(f"| EM (reference) | {num(_em.get('ll'), '.4f')} | {outcome(_em)} | {weights_of(_em)} | {until(_em_k)} |")
    _good_bad, _ratios = [], []
    for _label, _key in _configs:
        _g, _k = rec(_key), rec(_key, 'kmeans')
        _rows.append(f"| {_label} | {num(_g.get('ll'), '.4f')} | {outcome(_g)} | {weights_of(_g)} | {until(_k)} |")
        if outcome(_g) == 'optimum':
            _good_bad.append(_label.split(',')[0])
        if _k.get('first') is not None and _em_k.get('first'):
            _ratios.append(_k['first'] / _em_k['first'])
    mo.md('\n'.join(_rows) + f"""

    **The start matters more than for EM.** From the k-means start, {len(_ratios)} of the {len(_configs)} optimiser settings get within 0.005 of the optimum, in {min(_ratios, default=float('nan')):.0f} to {max(_ratios, default=float('nan')):.0f} times as many iterations as EM ({_em_k.get('first')}). From the bad start only {' and '.join(_good_bad) if _good_bad else 'none'} reach{'es' if len(_good_bad) == 1 else ''} it, and then in several times EM's iterations.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Adam collapses** because it divides each gradient by a running root-mean-square, so every parameter moves at a speed close to `lr` whatever the size of its gradient. The weight logits, whose gradient $n_k/n-\pi_k$ is tiny near the symmetric start, are amplified until one weight wins and the other components starve. The second row is the evidence: with a 50 times smaller learning rate for the logits alone, the weights stay near $1/3$ (the run is then still on the plateau when its budget ends). **Plain SGD** has a single learning rate for all parameters, while EM's own step for the means is $\eta_k=n\sigma_k^2/n_k$, between 12 and 35 here (the table above): from the bad start `lr=0.5` ends with one component holding 97% of the weight, `lr=2` with a component at weight 0, and a larger rate diverges (`lr=3`: the mean log-likelihood falls far below its start; `lr=5` produces non-finite parameters and the run stops with a warning). **L-BFGS** estimates the curvature, which is the information a fixed learning rate lacks. EM avoids all of this by solving the M-step in closed form. Use gradient EM when there is no closed form, when you want to train the mixture jointly with something else in PyTorch, or when the usual optimiser tools (schedules, momentum, mini-batches) are what you need, and choose and tune the optimiser as for any other non-convex problem.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mini-batch and online EM

    With `batch_size` alone, the E-step and the statistics accumulation run in row chunks. This is **exact** (a per-row softmax and additive statistics) and only bounds the peak memory. Adding `step_size` switches to **online EM** (Cappé and Moulines, 2009): in each epoch the data are shuffled, and for every mini-batch $B$ the statistics $s_B$ are computed from the current parameters, rescaled to the full data size and blended into a running estimate with step $\gamma_t$ ($t$ counts mini-batches), and the M-step is run from it:

    $$
    \hat s\leftarrow(1-\gamma_t)\,\hat s+\gamma_t\,\frac{n}{|B|}\,s_B(r(\theta)),\qquad \theta\leftarrow\mathcal M(\hat s).
    $$

    This is the SAEM recursion of the previous section with the soft statistics of a mini-batch in place of a sampled draw: the randomness comes from the choice of the batch, and the same step-size conditions apply. `max_iter` counts epochs; there is no `tol` test, and `log_likelihood_history_` has one entry per epoch.
    """)
    return


@app.cell
def _(BUDGETS, NEAR, mo, num, rec, until):
    _rows = [f"| fit | epochs until within {NEAR:g} of the optimum | mean log-likelihood after {BUDGETS.get('epochs')} epochs |", '|---|---|---|']
    for _label, _key in (("`batch_size=250`, `step_size='auto'`", 'online_auto'), ('`batch_size=250`, `step_size=0.1` (constant)', 'online_constant')):
        _r = rec(_key)
        _rows.append(f"| {_label} | {until(_r)} | {num(_r.get('ll'), '.4f')} |")
    mo.md('\n'.join(_rows) + """

    From the bad start the default decaying step is too slow, as for SAEM, and a constant step of $0.1$ gets close to the optimum but keeps some noise (a constant step does not average it out). On 6000 points that fit in memory, EM is the better choice; online EM is for data that do not.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stopping rules

    Let $L_t=\frac1n\ell(\theta^{(t)})$ be the mean log-likelihood (`lower_bound_`). `convergence='relative'` (the default) stops EM, CEM, SAEM and gradient EM when

    $$
    \frac{|L_t-L_{t-1}|}{|L_{t-1}|}<\texttt{tol}.
    $$

    `convergence='aitken'` uses Aitken's acceleration. EM's log-likelihood sequence is asymptotically geometric, so with $a_t=\dfrac{L_t-L_{t-1}}{L_{t-1}-L_{t-2}}$ (when $a_t<1$) the limit is estimated as $L_\infty=L_{t-1}+\dfrac{L_t-L_{t-1}}{1-a_t}$, and the fit stops when $L_\infty-L_t<\texttt{tol}$, an *absolute* gap to the extrapolated limit. The table compares the two rules from the two starts of this notebook; for each `tol` it lists the iterations used and the remaining gap to the optimum.
    """)
    return


@app.cell
def _(TABLES, mo):
    _rows = ['| start | `tol` | relative: iterations | relative: gap to optimum | aitken: iterations | aitken: gap to optimum |', '|---|---|---|---|---|---|']
    stop_results = TABLES.get('stopping', [])
    for _r in stop_results:
        _label = "the introduction's" if _r['start'] == 'intro' else 'k-means'
        _rows.append(f"| {_label} | {_r['tol']:g} | {_r['relative_iterations']} | {_r['relative_gap']:.1e} | {_r['aitken_iterations']} | {_r['aitken_gap']:.1e} |")
    mo.md('\n'.join(_rows))
    return (stop_results,)


@app.cell
def _(mo, stop_results):
    _intro = [_r for _r in stop_results if _r['start'] == 'intro']
    _km = {_r['tol']: _r for _r in stop_results if _r['start'] == 'kmeans'}
    _stuck = [_r['tol'] for _r in _intro if min(_r['relative_gap'], _r['aitken_gap']) > 0.005]
    _lines = []
    if _stuck:
        _lines.append(f"- From the introduction's start both rules stop on the plateau, short of the optimum by more than 0.005, for `tol` = {', '.join(f'{_t:g}' for _t in _stuck)}: a convergence test cannot tell a plateau from an optimum, it sees only that the likelihood has stopped moving, so only a tighter `tol` keeps EM running until it leaves the plateau.")
    _a_its = sorted({_r['aitken_iterations'] for _r in _intro})
    _lines.append(f"- Aitken's rule is no remedy there: it stops after {', '.join(str(_i) for _i in _a_its)} iterations for every `tol` tried.")
    if 1e-4 in _km:
        _r = _km[1e-4]
        _lines.append(f"- From the k-means start Aitken's rule is the more careful one: at `tol=1e-4` it runs {_r['aitken_iterations']} iterations and ends {_r['aitken_gap']:.1e} below the optimum, the relative rule {_r['relative_iterations']} iterations and {_r['relative_gap']:.1e} below.")
    _lines.append("- The safeguard is not a better rule but restarts from several initialisations (`n_init`, see [03 -- Initialization](03_initialization.ipynb)) and keeping the best fit, or a start that is not on top of the plateau.")
    mo.md('\n'.join(_lines))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## All variants side by side

    | variant | what the M-step is fed | what it climbs | stops by | the options | when to use it | what it costs |
    | --- | --- | --- | --- | --- | --- | --- |
    | EM (`'em'`, the default) | soft responsibilities $r_{ik}(\theta^{(t)})$ | the log-likelihood $\ell$, never decreasing | `tol` (`convergence`) | `tol`, `convergence`, `n_init` | almost always | from a bad start it can crawl on a plateau or end in a poor optimum: restart from several initialisations first |
    | CEM (`'cem'`) | one-hot arg-max $\mathbb 1[k=\arg\max_j r_{ij}]$ | the classification likelihood $\ell_C=\ell+\sum_i\log r_{iz_i}$ | the partition stops changing | the same as EM | well-separated clusters, when a crisp partition is what you need | biased when clusters overlap, and the most sensitive to the start of all variants (it collapsed from the bad start) |
    | SEM (`'sem'`) | one label sampled from $r_{i\cdot}$ | nothing: a Markov chain around the maximum-likelihood estimate | never: always `max_iter` sweeps | `sem_burn_in`, `sem_estimate` | a diagnostic for too many components (`n_empty_components_`) | noisy estimate; random time to leave a plateau |
    | DAEM (`temperature=(beta_0, n_anneal)`) | tempered responsibilities $r_{ik}(\beta)$, $\beta$ rising to 1 | the likelihood, after the annealing | as EM, once $\beta=1$ | `beta_0`, `n_anneal` | early assignments that are over-confident and wrong | a heuristic: it can help, change nothing or hurt (it was slower than EM above) |
    | SAEM (`'saem'`) | statistics averaged over sampled sweeps with step $\gamma_t$ | the likelihood, converging to a stationary point | `tol` | `step_size` | SEM's exploration with a stopping rule and a convergent estimate | needs a burn-in schedule; slower than EM, and for a Gaussian mixture, whose E-step is exact, with no accuracy advantage over it |
    | online EM (`batch_size`, `step_size`) | mini-batch soft statistics blended with step $\gamma_t$ | the likelihood, approximately | never: `max_iter` epochs | `batch_size`, `step_size` | data that do not fit in memory or that stream | approximate; slow to converge, and noisy with a constant step |
    | gradient EM (`'gradient'`) | soft responsibilities, but the update is `inner_steps` optimiser steps on $-Q$ | the likelihood when the steps increase $Q$; not guaranteed | `tol` | `optimizer`, `lr`, `optimizer_kwargs`, `inner_steps` | no closed-form M-step, joint training in PyTorch, or an optimiser tool you want | sensitive to the optimiser, its learning rate and the start; refuses options that act on the M-step |
    | `batch_size` alone | the same as the algorithm, computed in chunks | the same | the same | `batch_size` | the data do not fit in memory | nothing: it is exact |

    The table below runs them all from the two starts of this notebook, with the settings used above: the mean log-likelihood after the budget, the iterations (epochs, sweeps) until it is within 0.005 of the optimum, and the smallest fitted weight, which shows a component that has collapsed.
    """)
    return


@app.cell
def _(NEAR, OPT, mo, num, rec):
    _methods = [('EM', 'em'), ('CEM', 'cem'), ('SEM (seed 0)', 'sem'), ('DAEM (0.9, 30)', 'daem'), ('SAEM, default step size', 'saem_default'),
                ('SAEM, two-phase step size', 'saem_two_phase'), ("online EM, `step_size='auto'`", 'online_auto'), ('online EM, `step_size=0.1`', 'online_constant'),
                ('gradient EM, Adam `lr=0.05`', 'adam'), ('gradient EM, L-BFGS `lr=0.5`', 'lbfgs')]
    _rows = ["| variant | bad start: mean log-likelihood | until within 0.005 | smallest weight | k-means start: mean log-likelihood | until within 0.005 | smallest weight |", '|---|---|---|---|---|---|---|']
    all_results = {}
    for _label, _key in _methods:
        _cells = []
        for _start in ('intro', 'kmeans'):
            _r = rec(_key, _start)
            all_results[(_key, _start)] = dict(first=_r.get('first'))
            _cells += [num(_r.get('ll'), '.4f'), '-' if _r.get('first') is None else str(_r['first']), num(_r.get('min_weight'), '.3f')]
        _rows.append(f'| {_label} | ' + ' | '.join(_cells) + ' |')
    mo.md('\n'.join(_rows) + f"""

    The optimum is {OPT:.4f}; "-" means the variant did not get within {NEAR:g} of it in its budget. Online EM counts epochs, SEM sweeps.
    """)
    return (all_results,)


@app.cell
def _(NEAR, OPT, all_results, mo):
    _names = {'em': 'EM', 'cem': 'CEM', 'sem': 'SEM', 'daem': 'DAEM', 'saem_default': 'SAEM with the default step', 'saem_two_phase': 'SAEM with the two-phase step',
              'online_auto': 'online EM with the default step', 'online_constant': 'online EM with a constant step', 'adam': 'gradient EM with Adam', 'lbfgs': 'gradient EM with L-BFGS'}
    _join = lambda keys: ', '.join(_names[_k] for _k in keys) if keys else 'none'
    _ok = lambda start: [_k for (_k, _s), _v in all_results.items() if _s == start and _v['first'] is not None]
    _no = lambda start: [_k for (_k, _s), _v in all_results.items() if _s == start and _v['first'] is None]
    _km_firsts = {_k: _v['first'] for (_k, _s), _v in all_results.items() if _s == 'kmeans' and _v['first'] is not None}
    _em_k = _km_firsts['em']
    _slow = [_k for _k, _f in _km_firsts.items() if _f > 4 * _em_k]
    _verb = lambda keys: 'does' if len(keys) == 1 else 'do'
    mo.md(f"""
    **What the table says.** From the bad start, {_join(_ok('intro'))} get within {NEAR:g} of the optimum ({OPT:.4f}) in their budget, and {_join(_no('intro'))} do not: CEM and Adam end at the one-component or near one-component fits (the weights column), and the two with decaying step sizes, SAEM with its default and online EM with its default, are still climbing when the budget ends. From the k-means start, which separates the clusters, {_join(_ok('kmeans'))} get there and {_join(_no('kmeans'))} {_verb(_no('kmeans'))} not, in {min(_km_firsts.values())} to {max(_km_firsts.values())} iterations against EM's {_em_k}; all but {_join(_slow)} need no more than four times EM's. So a good initialisation removes most of the differences, and what is left is cost and settings: the variants that work need about as many iterations as EM, with extra knobs to set. They are for the situations in the "when to use it" column, not a general upgrade on a good start plus EM.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    - Celeux, G. and Govaert, G. (1992). A classification EM algorithm for clustering and two stochastic versions. *Computational Statistics & Data Analysis* 14(3), 315-332 (CEM and SEM).
    - Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem. *Computational Statistics Quarterly* 2, 73-82.
    - Nielsen, S. F. (2000). The stochastic EM algorithm: estimation and asymptotic results. *Bernoulli* 6(3), 457-489.
    - Ueda, N. and Nakano, R. (1998). Deterministic annealing EM algorithm. *Neural Networks* 11(2), 271-282.
    - Delyon, B., Lavielle, M. and Moulines, E. (1999). Convergence of a stochastic approximation version of the EM algorithm. *Annals of Statistics* 27(1), 94-128.
    - Cappé, O. and Moulines, E. (2009). On-line expectation-maximization algorithm for latent data models. *Journal of the Royal Statistical Society B* 71(3), 593-613.
    - Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society B* 39(1), 1-38.
    - Lange, K. (1995). A gradient algorithm locally equivalent to the EM algorithm. *Journal of the Royal Statistical Society B* 57(2), 425-437.
    - Xu, L. and Jordan, M. I. (1996). On convergence properties of the EM algorithm for Gaussian mixtures. *Neural Computation* 8(1), 129-151.
    - Balakrishnan, S., Wainwright, M. J. and Yu, B. (2017). Statistical guarantees for the EM algorithm: from population to sample-based analysis. *Annals of Statistics* 45(1), 77-120 (gradient EM).
    - Zhou, M., Xu, W., Fazel, M. and Du, S. S. (2025). Global convergence of gradient EM for over-parameterized Gaussian mixtures. arXiv:2506.06584.
    - Kingma, D. P. and Ba, J. (2015). Adam: a method for stochastic optimization. *International Conference on Learning Representations*, arXiv:1412.6980.
    - Liu, D. C. and Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming* 45, 503-528.
    """)
    return


if __name__ == "__main__":
    app.run()
