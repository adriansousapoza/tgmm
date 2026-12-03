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
#     "mpltern",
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
    # Priors: MAP Estimation and the Normal-Inverse-Wishart Prior

    Priors turn the maximum-likelihood M-step of EM into a **maximum a posteriori (MAP)** update: each parameter estimate is pulled toward a prior guess by an amount that depends on how much data supports the component. This regularizes the model, prevents degenerate (collapsed) components, and lets you encode domain knowledge. This notebook builds up the three priors `tgmm` supports, deriving the distributions involved and showing how each one changes a fit, and then studies the conjugate **Normal-Inverse-Wishart (NIW)** prior that tgmm uses when a mean prior and a covariance prior are given together.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The priors at a glance

    All priors are conjugate, and each one only changes the corresponding M-step update (the E-step is untouched; see [01](01_introduction.ipynb)). Throughout, $n_k=\sum_i r_{ik}$ is the effective size of component $k$, $\bar y_k=\frac1{n_k}\sum_i r_{ik}x_i$ its responsibility-weighted mean and $W_k=\sum_i r_{ik}(x_i-\bar y_k)(x_i-\bar y_k)^\top$ its scatter.

    | parameter | prior | constructor arguments | MAP update (`covariance_type='full'`) |
    | --- | --- | --- | --- |
    | weights $\pi$ | $\operatorname{Dirichlet}(\alpha_1,\dots,\alpha_K)$ | `weight_concentration_prior` $=\alpha$ | $\pi_k=\dfrac{n_k+\alpha_k-1}{n+\sum_j\alpha_j-K}$ |
    | mean $\mu_k$ | $\mathcal N(\mu_{0,k},\,\Sigma_k/\kappa_0)$ | `mean_prior` $=\mu_0$, `mean_precision_prior` $=\kappa_0$ | $\mu_k=\dfrac{n_k\bar y_k+\kappa_0\mu_{0,k}}{n_k+\kappa_0}$ |
    | covariance $\Sigma_k$ | $\operatorname{Inverse\text{-}Wishart}(\Psi_0,\nu_0)$ | `covariance_prior` $=\Psi_0$, `degrees_of_freedom_prior` $=\nu_0$ | $\Sigma_k=\dfrac{\Psi_0+W_k+\varepsilon I}{\nu_0+n_k}$ |

    A prior is only active when *both* of its arguments are given (`mean_prior` needs `mean_precision_prior`, `covariance_prior` needs `degrees_of_freedom_prior`). Passing **both** a mean and a covariance prior switches to the *joint* Normal-Inverse-Wishart update, which is the subject of the NIW section below. `weight_concentration_prior` is independent of all this and works with every covariance type, including the 14 GPCM codes; `mean_prior` / `covariance_prior` work with the six classic types only (the 8 GPCM-only codes raise `NotImplementedError`).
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
    import torch
    import matplotlib.pyplot as plt
    import warnings
    import scipy.special
    from scipy.stats import wishart, invgamma
    from scipy.ndimage import gaussian_filter


    from tgmm import GaussianMixture, GMMInitializer, confidence_ellipse_std_devs, plot_gmm
    from tgmm.plotting import CATEGORICAL_PALETTE
    from tutorial_data import make_default_data

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # --- figure style (see notebooks/README.md) ---
    DOCS_RC = {'figure.dpi': 100, 'figure.titlesize': 12, 'axes.titlesize': 10.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
               'legend.fontsize': 8, 'lines.linewidth': 1.4, 'lines.markersize': 5}
    plt.rcParams.update(DOCS_RC)
    plt.rcParams['figure.dpi'] = 60  # lower than the style's 100 only because this notebook has about 40 panels: it keeps the export under 8 MB

    def fig_size(nrows, ncols):
        """Figure size of the figure style: 6.5 in wide for one column, else 11 in; 4.5 in per row (3.8 for three columns)."""
        return (6.5 if ncols == 1 else 11, (3.8 if ncols == 3 else 4.5) * nrows)

    CONF95 = confidence_ellipse_std_devs(0.95)  # one ellipse per component: the region holding 95% of its data (about 2.45 sd in 2-D)

    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f'Using device: {device}')
    return (
        CATEGORICAL_PALETTE,
        CONF95,
        GMMInitializer,
        GaussianMixture,
        SEED,
        device,
        fig_size,
        gaussian_filter,
        invgamma,
        make_default_data,
        np,
        plot_gmm,
        plt,
        scipy,
        torch,
        warnings,
        wishart,
    )


@app.cell
def _(SEED, device, make_default_data):
    # The default four blobs of 01 -- Introduction (see tutorial_data.py)
    X_tensor, _ = make_default_data(SEED, device=device)
    X = X_tensor.cpu().numpy()
    legend_labels = [f'Component {i + 1}' for i in range(4)]
    n_features = X.shape[1]
    n_components = 4
    return X, X_tensor, n_components, n_features


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Dirichlet Distribution: Definition and Derivation from the Beta Distribution

    The Dirichlet distribution is a multivariate generalization of the Beta distribution. For a vector
    $$
    \mathbf{x} = (x_1, x_2, \dots, x_K)
    $$
    that lies in the $(K-1)$-simplex, i.e.,
    $$
    \sum_{i=1}^K x_i = 1 \quad \text{and} \quad x_i \ge 0 \quad \text{for all } i,
    $$
    the Dirichlet distribution with parameter vector
    $$
    \boldsymbol{\alpha} = (\alpha_1, \alpha_2, \dots, \alpha_K) \quad \text{with} \quad \alpha_i > 0,
    $$
    is defined by its probability density function
    $$
    f(x_1, \dots, x_K; \boldsymbol{\alpha}) = \frac{1}{B(\boldsymbol{\alpha})} \prod_{i=1}^K x_i^{\alpha_i - 1},
    $$
    where the normalizing constant $B(\boldsymbol{\alpha})$ is the multivariate Beta function:
    $$
    B(\boldsymbol{\alpha}) = \frac{\prod_{i=1}^K \Gamma(\alpha_i)}{\Gamma\left(\sum_{i=1}^K \alpha_i\right)}.
    $$

    ### Derivation from the Beta Distribution

    For the special case $K=2$, let
    $$
    x_1 = x \quad \text{and} \quad x_2 = 1 - x.
    $$
    Then the Dirichlet density becomes
    $$
    f(x; \alpha_1, \alpha_2) = \frac{1}{B(\alpha_1, \alpha_2)} x^{\alpha_1 - 1} (1 - x)^{\alpha_2 - 1},
    $$
    with
    $$
    B(\alpha_1, \alpha_2) = \frac{\Gamma(\alpha_1)\Gamma(\alpha_2)}{\Gamma(\alpha_1 + \alpha_2)}.
    $$
    This is exactly the density of the Beta distribution, denoted as
    $$
    \operatorname{Beta}(\alpha_1,\alpha_2).
    $$

    ### Symmetric Dirichlet Distribution
    In its most general form, the Dirichlet distribution has a parameter vector $\boldsymbol{\alpha} = (\alpha_1, \alpha_2, \dots, \alpha_K)$, with each $\alpha_i$ playing a role similar to that in the Beta distribution. However, in many practical applications—especially when there is no prior reason to favor one category over another—a **symmetric Dirichlet distribution** is used. In the symmetric case, all parameters are set equal, i.e.,
    $$
    \alpha_1 = \alpha_2 = \cdots = \alpha_K = \alpha.
    $$
    This reduces the number of free parameters from $K$ to one, and the density function simplifies to
    $$
    f(x_1,\dots,x_K; \alpha) = \frac{\Gamma(K\alpha)}{[\Gamma(\alpha)]^K} \prod_{i=1}^K x_i^{\alpha - 1}.
    $$
    Thus, while the general Dirichlet has $K$ parameters, the symmetric case is completely described by a single concentration parameter $\alpha$.

    ### How Does $\alpha$ Affect the Dirichlet Distribution?

    - **Small $\alpha$ ($\alpha \ll 1$):**
      When $\alpha$ is much less than 1, the distribution is *sparse*, favoring configurations where one or a few weights are near 1 while the others are close to 0. This tends to lead to “hard” clustering where only a few components dominate.

    - **Uniform Case ($\alpha = 1$):**
      For $\alpha = 1$, the Dirichlet distribution is uniform over the simplex, meaning that all weight configurations are equally likely a priori.

    - **Large $\alpha$ ($\alpha \gg 1$):**
      With a large $\alpha$, the distribution becomes more concentrated around the center of the simplex, promoting balanced weights across all components.

    The plots below visualize how different $\alpha$ values affect the Dirichlet density over a ternary plot (each corner is one component with weight 1; the colour is the density, brighter is higher, and every panel has its own colour scale). Reading them in order: $(1,1,1)$ is flat; $(1,1,2)$ tilts the density toward the corner of the component with the larger $\alpha$ and $(1,2,2)$ toward the edge between the two components with the larger $\alpha$; $(2,2,2)$ and $(8,8,8)$ concentrate around the centre, more tightly for the larger $\alpha$; and $(0.5,0.5,0.5)$ goes the other way, the density grows toward the edges and corners, so the weights prefer to be sparse. For $\alpha<1$ the density diverges at the boundary, so that panel caps it at its 98th percentile and spaces the levels logarithmically.
    """)
    return


@app.cell
def _(fig_size, np, plt, scipy):
    import mpltern  # noqa: F401  (importing it registers matplotlib's 'ternary' projection)

    def dirichlet_pdf(x, y, z, alpha):
        """
        Compute the Dirichlet density for point (x, y, z)
        given parameters alpha = (α1, α2, α3).
        """
        a1, a2, a3 = alpha
        B = scipy.special.gamma(a1) * scipy.special.gamma(a2) * scipy.special.gamma(a3) / scipy.special.gamma(a1 + a2 + a3)
        return x ** (a1 - 1) * y ** (a2 - 1) * z ** (a3 - 1) / B
    alpha_list = [((1, 1, 1), 'Dirichlet Density (α=1,1,1)'), ((1, 1, 2), 'Dirichlet Density (α=1,1,2)'), ((1, 2, 2), 'Dirichlet Density (α=1,2,2)'), ((2, 2, 2), 'Dirichlet Density (α=2,2,2)'), ((8, 8, 8), 'Dirichlet Density (α=8,8,8)'), ((0.95, 0.95, 0.95), 'Dirichlet Density (α=0.95,0.95,0.95)')]
    N = 200
    a_vals = np.linspace(0.0001, 0.9999, N)
    b_vals = np.linspace(0.0001, 0.9999, N)
    A, B_mesh = np.meshgrid(a_vals, b_vals)
    C = 1 - A - B_mesh
    mask = C > 0
    x_grid = A[mask]
    y_grid = B_mesh[mask]
    z_grid = C[mask]
    _nrows, _ncols = (3, 2)
    _fig, _axes = plt.subplots(nrows=_nrows, ncols=_ncols, subplot_kw={'projection': 'ternary'}, figsize=fig_size(_nrows, _ncols))
    for _ax, (_alpha, _title) in zip(_axes.flat, alpha_list):
        densities = dirichlet_pdf(x_grid, y_grid, z_grid, _alpha)
        _levels = 15
        if min(_alpha) < 1:
            # for alpha < 1 the density diverges at the edges and corners (it is 3e8 in the corners here): cap it at its 98th percentile
            # and space the levels logarithmically, otherwise the whole triangle is one colour
            densities = np.minimum(densities, np.percentile(densities, 98))
            _levels = np.geomspace(densities.min(), densities.max(), 16)
        vertices = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, 1)]
        _ax.plot([v[0] for v in vertices], [v[1] for v in vertices], [v[2] for v in vertices], color='k')
        triang = _ax.tricontourf(x_grid, y_grid, z_grid, densities, levels=_levels, cmap='viridis')
        _ax.tricontour(x_grid, y_grid, z_grid, densities, levels=triang.levels, colors='k', linewidths=0.5)
        _ax.grid(False)
        _ax.set_title(_title)
    plt.suptitle('Different Dirichlet Distributions', y=1.02)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Weight Priors in GMM: Small vs. Large $\alpha$

    Weight priors directly influence the mixing proportions of the GMM. Here, we compare the effects of setting a very small versus a very large $\alpha$ value:

    - **Small $\alpha$ ($<1$):** removes about $1-\alpha_k$ pseudo-observations from each component. That only matters for sparsely populated components, so with well-populated components like these (hundreds of points each) the weights stay at the maximum-likelihood values; the prior sparsifies a fit only where a component is already close to empty.
    - **Large $\alpha$:** pulls the weights toward equal values whatever the data say, so all components end up with roughly the same weight. The stronger the prior relative to the number of points (here 3000), the closer to equal: $\alpha=100$ only evens the weights out a little, $\alpha=1000$ much more and $\alpha=10000$ almost completely.

    With a Dirichlet prior $\mathrm{Dir}(\alpha_1,\dots,\alpha_K)$ (`weight_concentration_prior`), tgmm's M-step replaces the maximum-likelihood weights $\pi_k = n_k / n$ by the MAP estimate

    $$
    \pi_k = \frac{n_k + \alpha_k - 1}{n + \sum_j \alpha_j - K}.
    $$

    Each $\alpha_k$ therefore acts like $\alpha_k - 1$ extra pseudo-observations assigned to component $k$. For $\alpha_k < 1$ the numerator can become negative for sparsely populated components; tgmm clamps the weights to a tiny positive floor so they stay valid.

    Each subplot shows the fitted GMM components (ellipses and means) along with the log-likelihood (LL) achieved.
    """)
    return


@app.cell
def _(
    CONF95,
    GaussianMixture,
    MAX_ITER,
    SEED,
    X,
    X_tensor,
    device,
    fig_size,
    n_components,
    n_features,
    np,
    plot_gmm,
    plt,
):
    weigths = np.array([0.0001, 100.0, 1000.0, 10000.0])
    _nrows, _ncols = (2, 2)
    _figsize = fig_size(_nrows, _ncols)
    _fig, _axs = plt.subplots(nrows=_nrows, ncols=_ncols, figsize=_figsize)
    _fig.suptitle('Different Priors: Small vs Large Weight')
    for _ax, _weight in zip(_axs.ravel(), weigths):
        _gmm_weight_prior = GaussianMixture(n_features=n_features, n_components=n_components, covariance_type='full', max_iter=MAX_ITER, device=device, weight_concentration_prior=_weight, random_state=SEED, init_means='random')
        _gmm_weight_prior.fit(X_tensor)
        plot_gmm(X=X, gmm=_gmm_weight_prior, ax=_ax, title=f'alpha={_weight:g}\nLL={_gmm_weight_prior.lower_bound_:.4f}', scale_alpha_by_weight=True, scale_size_by_weight=False, ellipse_std_devs=CONF95)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Unbalanced Weight Priors: Dominant Component Effect

    In this example, we apply unbalanced weight priors by assigning some components a significantly higher concentration parameter than the others: one, two or three dominant components, and finally a single component whose prior is ten times stronger still. As expected, the dominant components capture a larger share of the data than they would without the prior (the ellipses are drawn with transparency scaled by the fitted weight). The log-likelihood in each title is lower than for the unconstrained fit, because the prior pushes the weights away from the data's own proportions, but it does not simply fall as more components become dominant: which local maximum EM reaches matters as well. The last panel shows the limit: a prior that is strong compared with the 3000 points lets one component absorb almost everything, and the others fade out (their ellipses are nearly transparent).
    """)
    return


@app.cell
def _(
    CONF95,
    GaussianMixture,
    MAX_ITER,
    SEED,
    X,
    X_tensor,
    device,
    fig_size,
    n_components,
    n_features,
    plot_gmm,
    plt,
    torch,
):
    # Example: One dominant prior and three nearly zero priors.
    # Here, we expect the first component to dominate; the last panel makes that prior ten times stronger.
    weight1 = torch.tensor([1000.0, 1, 1, 1], device=device)
    weight2 = torch.tensor([1000.0, 1000.0, 1, 1], device=device)
    weight3 = torch.tensor([1000.0, 1000.0, 1000.0, 1], device=device)
    weight4 = torch.tensor([10000.0, 1, 1, 1], device=device)  # one component ten times stronger still
    _weights = [weight1, weight2, weight3, weight4]
    _nrows, _ncols = (2, 2)
    _figsize = fig_size(_nrows, _ncols)
    _fig, _axs = plt.subplots(nrows=_nrows, ncols=_ncols, figsize=_figsize)
    _fig.suptitle('Different Priors: Unbalanced Weights')
    for _ax, _weight in zip(_axs.ravel(), _weights):
        _gmm_weight_prior = GaussianMixture(n_features=n_features, n_components=n_components, covariance_type='full', max_iter=MAX_ITER, device=device, weight_concentration_prior=_weight, random_state=SEED, init_means='random')
        _gmm_weight_prior.fit(X_tensor)
        plot_gmm(X=X, gmm=_gmm_weight_prior, ax=_ax, title=f'alpha={[int(_a) for _a in _weight.tolist()]}\nLL={_gmm_weight_prior.lower_bound_:.4f}', scale_alpha_by_weight=True, scale_size_by_weight=False, ellipse_std_devs=CONF95)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Prior on the Means in Gaussian Mixture Models

    A **Gaussian prior** on the component means regularizes the model and guides Maximum a Posteriori (MAP) estimation. It keeps the estimated means from drifting too far from a reasonable location, which is particularly useful when the data are noisy or scarce.

    ### Gaussian Prior on the Means

    tgmm uses the form of the mean prior that is conjugate to a Gaussian with covariance $\Sigma_k$:

    $$
    p(\mu_k \mid \Sigma_k) = \mathcal{N}\!\left(\mu_k;\ \mu_0,\ \tfrac{1}{\kappa_0}\,\Sigma_k\right),
    $$

    where:
    - $\mu_0$ is the **prior mean** (`mean_prior`, often set from a K-means initialization),
    - $\kappa_0$ is the **mean precision** (`mean_precision_prior`).

    Written this way, the prior's spread scales with the component's own covariance and $\kappa_0$ acts as a number of *pseudo-observations* sitting at $\mu_0$. The MAP M-step update for the mean is

    $$
    \mu_k = \frac{\sum_i r_{ik}\,x_i + \kappa_0\,\mu_0}{n_k + \kappa_0}
          = \frac{n_k\,\bar y_k + \kappa_0\,\mu_0}{n_k + \kappa_0},
    $$

    a weighted average of the data mean $\bar y_k$ (weight $n_k$) and the prior mean $\mu_0$ (weight $\kappa_0$).

    With a mean prior *only*, the covariance update stays maximum likelihood, but its scatter is taken about the *shrunk* mean $\mu_k$, not about $\bar y_k$. By the parallel-axis identity $\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top=W_k+n_k(\bar y_k-\mu_k)(\bar y_k-\mu_k)^\top$, so a component whose mean is pulled away from its data gets a slightly wider covariance.

    ### Impact of the Mean Precision Prior

    - **Weak prior (small $\kappa_0$).** The prior has little influence and the means are determined mostly by the data. This is flexible but can overfit when data are noisy.
    - **Strong prior (large $\kappa_0$).** The estimated means are pulled strongly toward $\mu_0$. This helps with limited data or when you have prior knowledge about where the clusters sit, but a very strong prior can prevent the model from adapting to the data.
    """)
    return


@app.cell
def _(
    CATEGORICAL_PALETTE,
    GMMInitializer,
    X_tensor,
    device,
    fig_size,
    n_components,
    np,
    plt,
):
    # Visualize the mean prior distributions as 1D Gaussians
    _precision_values = [0.1, 1, 10, 100]
    _init_means_kmeans = GMMInitializer.kmeans(X_tensor.cpu(), k=n_components)
    # Create the initial means using K-means on the CPU
    _mean_prior = _init_means_kmeans.clone().to(device)
    x_range = np.linspace(-3, 5, 1000)
    _nrows, _ncols = (2, 2)
    # Create a range for plotting the Gaussian distributions
    _figsize = fig_size(_nrows, _ncols)
    _fig, _axs = plt.subplots(nrows=_nrows, ncols=_ncols, figsize=_figsize)
    _fig.suptitle('Mean Prior Distributions (1D Visualization)', y=1)
    colors = CATEGORICAL_PALETTE[:4]
    component_labels = [f'Component {i + 1}' for i in range(n_components)]
    for _ax, _precision in zip(_axs.ravel(), _precision_values):
        prior_std = 1.0 / np.sqrt(_precision)
        for _i in range(n_components):
            mean_val = _mean_prior[_i, 0].cpu().numpy()
            gaussian_pdf = 1 / (prior_std * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x_range - mean_val) / prior_std) ** 2)
            _ax.plot(x_range, gaussian_pdf, color=colors[_i], label=f'{component_labels[_i]}')
            _ax.axvline(mean_val, color=colors[_i], linestyle='--', alpha=0.7)  # Standard deviation of the prior (inverse of precision)
        _ax.set_title(f'Precision λ = {_precision} (σ = {prior_std:.4f})')
        _ax.set_xlabel('Mean Value (First Dimension)')
        _ax.set_ylabel('Prior Density')  # Plot Gaussian distributions for each component's mean prior
        _ax.legend(loc='upper right')
        _ax.grid(True, alpha=0.3)  # Use the first dimension of the mean for visualization
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(
    CONF95,
    GMMInitializer,
    GaussianMixture,
    MAX_ITER,
    SEED,
    X,
    X_tensor,
    device,
    fig_size,
    n_components,
    n_features,
    plot_gmm,
    plt,
):
    # Define a list of precision values to compare
    _precision_values = [1, 10, 100, 1000]
    _init_means_kmeans = GMMInitializer.kmeans(X_tensor.cpu(), k=n_components)
    # Create the initial means using K-means on the CPU
    _mean_prior = _init_means_kmeans.clone().to(device)
    _nrows, _ncols = (2, 2)
    _figsize = fig_size(_nrows, _ncols)
    _fig, _axs = plt.subplots(nrows=_nrows, ncols=_ncols, figsize=_figsize)
    for _ax, _precision in zip(_axs.ravel(), _precision_values):
        gmm_mean_prior = GaussianMixture(n_features=n_features, n_components=n_components, covariance_type='full', max_iter=MAX_ITER, device=device, mean_prior=_mean_prior, mean_precision_prior=_precision, random_state=SEED, init_means=_mean_prior)
        gmm_mean_prior.fit(X_tensor)
        _title = f'Mean Prior (precision={_precision})\nLL={gmm_mean_prior.lower_bound_:.2f}'
        plot_gmm(X=X, gmm=gmm_mean_prior, ax=_ax, title=_title, show_initial_means=True, initial_mean_marker='x', initial_mean_size=30, initial_mean_color='red', ellipse_std_devs=CONF95, scale_alpha_by_weight=True, scale_size_by_weight=False)  # Create a new GMM instance for each precision value
        _ax.legend()
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The Gamma Distribution and its Inverse

    The Gamma distribution is given by the density function

    $$
    f(x; \alpha, \theta) = \frac{1}{\Gamma(\alpha)\,\theta^\alpha}\, x^{\alpha-1} \exp\left(-\frac{x}{\theta}\right), \quad x > 0,
    $$

    where:
    - $\alpha$ is the **shape parameter**,
    - $\theta$ is the **scale parameter**,
    - $\Gamma(\alpha)$ is the gamma function.

    The mean of the Gamma distribution is

    $$
    E[X] = \alpha \theta.
    $$

    If we define

    $$
    Y = \frac{1}{X},
    $$

    then using the standard transformation method the density of $Y$ becomes

    $$
    \begin{aligned}
    f_Y(y) &= f_X\left(\frac{1}{y}\right) \left|\frac{d}{dy}\left(\frac{1}{y}\right)\right| \\
    &= \frac{1}{\Gamma(\alpha)\,\theta^\alpha} \left(\frac{1}{y}\right)^{\alpha-1} \exp\left(-\frac{1}{\theta y}\right) \frac{1}{y^2} \\
    &= \frac{1}{\Gamma(\alpha)\,\theta^\alpha}\, y^{-\alpha-1} \exp\left(-\frac{1}{\theta y}\right), \quad y > 0.
    \end{aligned}
    $$

    This density is of the form of an inverse Gamma distribution. A standard parameterization for the inverse Gamma distribution is:

    $$
    f_Y(y; \alpha, \beta) = \frac{\beta^\alpha}{\Gamma(\alpha)}\, y^{-\alpha-1} \exp\left(-\frac{\beta}{y}\right), \quad y > 0,
    $$

    where $\beta > 0$ is the **scale parameter** of the inverse Gamma. By comparing the two forms, we identify

    $$
    \beta^\alpha = \frac{1}{\theta^\alpha} \quad \Longrightarrow \quad \beta = \frac{1}{\theta}.
    $$

    ### Mean of the Inverse Gamma Distribution

    For the inverse Gamma distribution with parameters $\alpha$ and $\beta$, the mean exists for $\alpha > 1$ and is given by

    $$
    E[Y] = \frac{\beta}{\alpha - 1}.
    $$

    Substituting $\beta = \frac{1}{\theta}$ into the formula, we get

    $$
    E[Y] = \frac{1/\theta}{\alpha - 1} = \frac{1}{\theta (\alpha - 1)}.
    $$

    ### Impact of the Parameters

    - **Shape ($\alpha$)**:
      The shape parameter $\alpha$ affects the tail behavior and the concentration of the distribution. Increasing $\alpha$ (with $\beta$ fixed) causes both the mean and the mode to decrease:

      $$
      E[Y] = \frac{\beta}{\alpha - 1}, \qquad \text{mode} = \frac{\beta}{\alpha + 1}.
      $$

      Thus, a higher $\alpha$ results in a distribution that is more concentrated near zero and has lighter tails, while a lower $\alpha$ produces heavier tails.

    - **Scale ($\beta$)**:
      The scale parameter $\beta$ shifts the distribution. A larger $\beta$ leads to higher values of the mean and mode. In many Bayesian contexts, the inverse gamma is obtained by inverting a Gamma-distributed variable with scale parameter $\theta$, where $\beta = \frac{1}{\theta}$. In that case, increasing $\theta$ (making the Gamma distribution more spread out) results in a smaller $\beta$, which in turn shifts the inverse gamma distribution toward lower values.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Visualizing the Inverse Gamma Distribution

    The three panels below (the first two side by side, the third across the bottom) demonstrate the following scenarios:

    1. **Varying $\alpha$ with Fixed $\theta$:**
       How changes in the shape parameter alter the spread and concentration of the distribution.

    2. **Fixed $\alpha$ with Varying $\theta$:**
       The effect of the scale parameter on the location and spread of the distribution.

    3. **Varying Both to Maintain the Same Mode:**
       How different combinations of $\alpha$ and $\theta$ can yield the same mode, illustrating the trade-off between the parameters.
    """)
    return


@app.cell
def _(fig_size, invgamma, np, plt):
    _x = np.linspace(0.001, 2, 1000)
    _fig = plt.figure(figsize=fig_size(2, 2))
    _gs = _fig.add_gridspec(2, 2)  # two columns: panels 1 and 2 side by side, panel 3 (the longest title) across the bottom
    _axes = [_fig.add_subplot(_gs[0, 0]), _fig.add_subplot(_gs[0, 1]), _fig.add_subplot(_gs[1, :])]
    fixed_theta = 1
    alphas = [1, 2, 3, 7]
    # -------------------------------
    # Plot 1: Varying $\alpha$, fixed $\theta$
    for _alpha in alphas:
        beta = 1 / fixed_theta
        pdf_vals = invgamma.pdf(_x, a=_alpha, scale=beta)
        mode = beta / (_alpha + 1)
        line, = _axes[0].plot(_x, pdf_vals, label=f'$\\alpha={_alpha},\\,\\theta={fixed_theta},\\,\\mathrm{{mode}}={mode:.3f}$')
        _axes[0].axvline(mode, linestyle='dashed', color=line.get_color(), linewidth=1.5)
    _axes[0].set_title('Inverse Gamma PDF (Varying $\\alpha$, Fixed $\\theta$)')
    _axes[0].set_xlabel('$x$')
    _axes[0].set_ylabel('Density')
    _axes[0].legend()
    _axes[0].grid(True)
    fixed_alpha = 3
    thetas = [0.25, 0.5, 1, 2]
    for theta in thetas:
        beta = 1 / theta
        pdf_vals = invgamma.pdf(_x, a=fixed_alpha, scale=beta)
        mode = beta / (fixed_alpha + 1)
        line, = _axes[1].plot(_x, pdf_vals, label=f'$\\alpha={fixed_alpha},\\,\\theta={theta},\\,\\mathrm{{mode}}={mode:.3f}$')
        _axes[1].axvline(mode, linestyle='dashed', color=line.get_color(), linewidth=1.5)
    # Plot 2: Fixed $\alpha$, varying $\theta$
    _axes[1].set_title('Inverse Gamma PDF (Fixed $\\alpha$, Varying $\\theta$)')
    _axes[1].set_xlabel('$x$')
    _axes[1].set_ylabel('Density')
    _axes[1].legend()
    _axes[1].grid(True)
    alphas_equal = [1, 3, 7, 15]
    thetas_equal = [1, 0.5, 0.25, 0.125]
    for _alpha, theta in zip(alphas_equal, thetas_equal):
        beta = 1 / theta
        pdf_vals = invgamma.pdf(_x, a=_alpha, scale=beta)
        mode = beta / (_alpha + 1)
        line, = _axes[2].plot(_x, pdf_vals, label=f'$\\alpha={_alpha},\\,\\theta={theta},\\,\\mathrm{{mode}}={mode:.3f}$')
        _axes[2].axvline(mode, linestyle='dashed', color=line.get_color(), linewidth=1.5)
    _axes[2].set_title('Inverse Gamma PDF (Varying both $\\alpha$ and $\\theta$ to get the same mode)')
    _axes[2].set_xlabel('$x$')
    _axes[2].set_ylabel('Density')
    _axes[2].legend()
    _axes[2].grid(True)
    plt.tight_layout()
    # Plot 3: Varying both $\alpha$ and $\theta$ to get the same mode
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The Wishart Distribution and its Inverse

    In Bayesian modeling of Gaussian mixtures, a key step is placing a prior on the covariance matrices of each Gaussian component. Since these matrices must be positive-definite (i.e., all eigenvalues are positive), the prior must respect this constraint. While the (non-inverse) Wishart distribution is a natural multivariate analogue of the Gamma distribution, it has characteristics that are not ideal for covariance priors in a MAP estimation context. Instead, the **inverse Wishart** (and its one-dimensional counterpart, the **inverse Gamma**) is commonly used. Let’s explore why.

    ### From the Gamma to the Wishart Distribution

    #### The Gamma Distribution (Scalar Case)

    The Gamma distribution is defined as

    $$
    f(x; \alpha, \theta) = \frac{1}{\Gamma(\alpha)\,\theta^\alpha}\, x^{\alpha-1} \exp\left(-\frac{x}{\theta}\right), \quad x > 0,
    $$

    where:
    - $ \alpha $ is the **shape parameter**,
    - $ \theta $ is the **scale parameter**, and
    - $ \Gamma(\alpha) $ is the Gamma function.

    For many Bayesian models, the Gamma distribution is used as a conjugate prior for positive parameters (e.g. precision). Notice that—even though certain parameter choices can put high density near zero—its support is strictly $ (0, \infty) $, so the probability of $ x=0 $ is exactly zero.

    #### The Wishart Distribution (Multivariate Case)

    When we generalize to matrices, the Wishart distribution arises naturally. Its density over $ d \times d $ positive-definite matrices is

    $$
    p(\mathbf{S}; \nu, \Psi) \propto |\mathbf{S}|^{\frac{\nu-d-1}{2}} \exp\left(-\frac{1}{2}\operatorname{tr}\left(\Psi^{-1} \mathbf{S}\right)\right),
    $$

    where:
    - $ \mathbf{S} $ is a positive-definite matrix,
    - $ \nu $ is the **degrees of freedom** (playing a role similar to the shape parameter),
    - $ \Psi $ is the **scale matrix**, and
    - $ d $ is the dimension.

    For $ d = 1 $, the Wishart reduces to the Gamma distribution (up to constants), which shows their close connection.

    ### Why Use the Inverse Wishart and Inverse Gamma?

    There are two main reasons for preferring the inverse distributions as priors on covariance matrices in a GMM:

    **The Density Vanishes at Zero**

    A Gamma density with shape $\alpha \le 1$ (or a Wishart density with $\nu \le d+1$) does not vanish near zero -- it can even diverge there -- so a Gamma or Wishart prior placed on a variance or covariance can favor degenerate, near-zero values. The inverse Gamma and inverse Wishart densities go to zero as $y \to 0$ (exponentially fast, through the $\exp(-\beta/y)$ factor; for matrices, as $\Sigma$ approaches singularity). The prior itself therefore rules out collapsed components, which is crucial for well-defined Gaussian likelihoods.

    **Longer Right-Hand Tail**

    The inverse distributions typically have a heavier (longer) tail on the right-hand side. This longer tail means that while the prior penalizes extremely small covariances (preventing singularity), it is more tolerant of large covariance estimates.

    For covariance matrices, this is important because the empirical covariance can vary widely—especially in high-dimensional settings. The long tail ensures that the prior does not overly constrain large values, thus preserving flexibility. In 2D, for example, the determinant of the covariance matrix (which is proportional to the area of the corresponding ellipse) can be thought of as capturing the “size” of the uncertainty. A heavy right tail in the inverse Wishart better accommodates the possibility of large uncertainty, similar in spirit (though not strictly proportional) to how the surface area of a circle increases with its radius.
    """)
    return


@app.cell
def _(fig_size, gaussian_filter, np, plt, wishart):
    covariance_matrix = np.array([[1, 0.5], [0.5, 1]])
    dfs = [2, 3, 4]
    scales = [0.5, 1, 2]
    scale_matrices = [covariance_matrix * scale for scale in scales]
    inv_wishart_samples_list = []
    for df in dfs:
        for scale_matrix in scale_matrices:
            _samples = wishart.rvs(df=df, scale=scale_matrix, size=1000000)
            inv_samples = np.linalg.inv(_samples)
            inv_wishart_samples_list.append((df, scale_matrix, inv_samples))
    xmin, xmax = (-0.01, 2)
    ymin, ymax = (-0.01, 2)
    _nrows, _ncols = (len(dfs), len(scale_matrices))
    _figsize = fig_size(_nrows, _ncols)
    _fig, _axes = plt.subplots(nrows=_nrows, ncols=_ncols, figsize=_figsize)
    _fig.suptitle('Hexbin Plots with Smoothed Gradient Contours\nof 2D Inverse Wishart Distributions')
    idx = 0
    for _i, df in enumerate(dfs):
        for _j, scale_matrix in enumerate(scale_matrices):
            df_current, scale_matrix_current, inv_samples = inv_wishart_samples_list[idx]
            idx = idx + 1
            _x = inv_samples[:, 0, 0]
            y = inv_samples[:, 1, 1]
            _ax = _axes[_i, _j]
            hb = _ax.hexbin(_x, y, gridsize=30, cmap='PiYG', extent=[xmin, xmax, ymin, ymax])
            _fig.colorbar(hb, ax=_ax, orientation='vertical')
            H, xedges, yedges = np.histogram2d(_x, y, bins=20, range=[[xmin, xmax], [ymin, ymax]])
            H_smooth = gaussian_filter(H, sigma=1)
            Xc = (xedges[:-1] + xedges[1:]) / 2
            Yc = (yedges[:-1] + yedges[1:]) / 2
            X_mesh, Y_mesh = np.meshgrid(Xc, Yc)
            _ax.contour(X_mesh, Y_mesh, H_smooth.T, colors='k', linewidths=1, alpha=1, levels=10)
            _ax.set_aspect('equal')
            _ax.set_xlim([xmin, xmax])
            _ax.set_ylim([ymin, ymax])
            _ax.set_title(f'DF={df}, Scale={np.round(scale_matrix[0, 0], 1)}')
            _ax.set_xlabel('Diagonal Element 1')
            _ax.set_ylabel('Diagonal Element 2')
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Covariance Priors in GMM

    Next, we demonstrate how covariance priors affect the GMM. In the following three sections, we vary:

    1. **Prior Strength:** The covariance prior is scaled by different factors.
    2. **Degrees of Freedom (DOF):** The DOF of the prior distribution is varied.
    3. **Strength and DOF:** Varying both the prior strength and the DOF.

    ### 1. Varying Prior Strength

    Here, the DOF is fixed and the covariance prior strength is varied.
    ### How the covariance prior enters the M-step

    With an inverse-Wishart prior $\Sigma_k \sim \mathcal{IW}(\Psi_0, \nu_0)$ (`covariance_prior` $=\Psi_0$, `degrees_of_freedom_prior` $=\nu_0$) and **no** mean prior, tgmm's MAP covariance update for `covariance_type='full'` is

    $$
    \Sigma_k = \frac{\Psi_0 + W_k + \varepsilon I}{\nu_0 + n_k},
    $$

    where $W_k$ is the scatter about the (unshrunk) mean and $\varepsilon$ is `reg_covar`. Read it as a weighted average: the prior contributes $\nu_0$ pseudo-observations with total scatter $\Psi_0$, so the prior's best guess for $\Sigma_k$ is $\Psi_0/\nu_0$. To encode a prior covariance guess $\Sigma^{\ast}$ with strength $\nu_0$, pass `covariance_prior`$=\nu_0\,\Sigma^{\ast}$.

    The other covariance types use the same recipe in structured form (`covariance_prior` has the shape of `covariances_`; $\nu_0$ is a float):

    | `covariance_type` | $\Sigma$ |
    | --- | --- |
    | `full` | $(\Psi_0+W_k+\varepsilon I)/(\nu_0+n_k)$ |
    | `diag` | per coordinate $j$: $(\psi_{0,j}+(W_k)_{jj}+\varepsilon)/(\nu_0+n_k)$ |
    | `spherical` | $\sigma_k^2=(\psi_0+\operatorname{tr}W_k+\varepsilon)/\big((\nu_0+n_k)\,d\big)$ |
    | `tied_full`, `tied_diag` | the same with $W_k$ summed over $k$ and $\nu_0+\sum_kn_k$ in the denominator |
    | `tied_spherical` | $(\psi_0+\sum_k\operatorname{tr}W_k+\varepsilon)/\big((\nu_0+\sum_kn_k)\,d\big)$ |

    The cells below pass only `covariance_prior` and `degrees_of_freedom_prior`, so they exercise exactly this update.

    !!! note
        The denominator is $\nu_0 + n_k$, not the textbook inverse-Wishart posterior mode $\nu_0 + n_k + d + 1$ (nor the mean's $\nu_0 + n_k - d - 1$). tgmm deliberately uses the simple ratio $\Psi_n/\nu_n$: unlike the textbook formulas it stays finite and positive for every $\nu_n > 0$, and the two agree closely when $\nu_n \gg d$.
    """)
    return


@app.cell
def _(
    CONF95,
    GaussianMixture,
    MAX_ITER,
    X,
    X_tensor,
    device,
    fig_size,
    n_components,
    n_features,
    np,
    plot_gmm,
    plt,
    torch,
):
    _data_covariance = np.cov(X_tensor.cpu().numpy(), rowvar=False)  # shape (2, 2)
    _data_covariance = torch.tensor(_data_covariance, dtype=torch.float32, device=device)
    _data_covariance = _data_covariance.unsqueeze(0).expand(n_components, -1, -1)
    degrees_of_freedom_prior = float(n_features + 2)
    _prior_strengths = [1, 5, 25, 100]
    _nrows, _ncols = (2, 2)
    _figsize = fig_size(_nrows, _ncols)
    _fig, _axs = plt.subplots(nrows=_nrows, ncols=_ncols, figsize=_figsize)
    _fig.suptitle('Covariance Priors: Varying Strength')
    for _ax, _strength in zip(_axs.ravel(), _prior_strengths):
        _cov_prior = _data_covariance * _strength
        _gmm_cov_prior = GaussianMixture(n_features=n_features, n_components=n_components, covariance_type='full', max_iter=10 * MAX_ITER, device=device, covariance_prior=_cov_prior, degrees_of_freedom_prior=degrees_of_freedom_prior)
        _gmm_cov_prior.fit(X_tensor)
        _title = f'DOF={degrees_of_freedom_prior}, Strength={_strength}\nLL={_gmm_cov_prior.lower_bound_:.2f}'
        plot_gmm(X=X, gmm=_gmm_cov_prior, ax=_ax, title=_title, ellipse_std_devs=CONF95)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2. Varying Degrees of Freedom (DOF)

    Here, the covariance prior strength is fixed and we vary the DOF.

    Note: For 2D, DOF must be greater than 1.
    """)
    return


@app.cell
def _(
    CONF95,
    GaussianMixture,
    MAX_ITER,
    X,
    X_tensor,
    device,
    fig_size,
    n_components,
    n_features,
    np,
    plot_gmm,
    plt,
    torch,
):
    _data_covariance = np.cov(X_tensor.cpu().numpy(), rowvar=False)  # shape (2, 2)
    _data_covariance = torch.tensor(_data_covariance, dtype=torch.float32, device=device)
    _data_covariance = _data_covariance.unsqueeze(0).expand(n_components, -1, -1)
    _dof_values = [n_features + 8, n_features + 98, n_features + 498, n_features + 1998]
    # Instead of varying strength, we fix the strength and vary DOF.
    fixed_strength = 5
    _nrows, _ncols = (2, 2)
    _figsize = fig_size(_nrows, _ncols)
    _fig, _axs = plt.subplots(nrows=_nrows, ncols=_ncols, figsize=_figsize)
    _fig.suptitle('Covariance Priors: Varying DOF')
    for _ax, _dof in zip(_axs.ravel(), _dof_values):
        _cov_prior = _data_covariance * fixed_strength
        _gmm_cov_prior = GaussianMixture(n_features=n_features, n_components=n_components, covariance_type='full', max_iter=10 * MAX_ITER, device=device, covariance_prior=_cov_prior, degrees_of_freedom_prior=_dof)
        _gmm_cov_prior.fit(X_tensor)
        _title = f'DOF={_dof}, Strength={fixed_strength}\nLL={_gmm_cov_prior.lower_bound_:.2f}'
        plot_gmm(X=X, gmm=_gmm_cov_prior, ax=_ax, title=_title, ellipse_std_devs=CONF95)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3. Varying Strength and Degrees of Freedom

    Here, both the covariance prior strength and the DOF are varied.
    """)
    return


@app.cell
def _(
    CONF95,
    GaussianMixture,
    MAX_ITER,
    X,
    X_tensor,
    device,
    fig_size,
    n_components,
    n_features,
    np,
    plot_gmm,
    plt,
    torch,
):
    # Compute data covariance from the tensor data.
    _data_covariance = np.cov(X_tensor.cpu().numpy(), rowvar=False)  # shape (2, 2)
    _data_covariance = torch.tensor(_data_covariance, dtype=torch.float32, device=device)
    _data_covariance = _data_covariance.unsqueeze(0).expand(n_components, -1, -1)
    _prior_strengths = [25, 10, 5]
    # Define the lists of prior strengths and degrees of freedom to explore.
    _dof_values = [n_features + 8, n_features + 98, n_features + 498]
    _nrows, _ncols = (len(_dof_values), len(_prior_strengths))
    _figsize = fig_size(_nrows, _ncols)
    # Create a 3x3 grid.
    _fig, _axs = plt.subplots(nrows=_nrows, ncols=_ncols, figsize=_figsize)
    _fig.suptitle('Covariance Priors: Varying Strength and DOF')
    for _i, _dof in enumerate(_dof_values):
        for _j, _strength in enumerate(_prior_strengths):
            _ax = _axs[_i, _j]
    # Loop over DOF values (rows) and prior strengths (columns)
            _cov_prior = _data_covariance * _strength
            _gmm_cov_prior = GaussianMixture(n_features=n_features, n_components=n_components, covariance_type='full', max_iter=10 * MAX_ITER, device=device, covariance_prior=_cov_prior, degrees_of_freedom_prior=_dof)  # Compute covariance prior for this combination.
            _gmm_cov_prior.fit(X_tensor)
            _title = f'DOF={_dof}, Strength={_strength}\nLL={_gmm_cov_prior.lower_bound_:.2f}'
            plot_gmm(X=X, gmm=_gmm_cov_prior, ax=_ax, title=_title, ellipse_std_devs=CONF95)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## All Three Priors Together

    Give a weight prior, a mean prior and a covariance prior at once and `tgmm` applies the Dirichlet MAP update to the weights and the *joint* Normal-Inverse-Wishart update to means and covariances (the mean and covariance priors are not applied independently once both are present; the NIW section below explains the difference).

    To see what that does, the cell below fits the default blobs twice from the same k-means starting centres, so that any difference comes from the priors alone: by maximum likelihood (no priors) and with a prior worth **50 pseudo-points per component** for each ingredient:

    - **weights:** `weight_concentration_prior` $\alpha_k=50$ for every component pulls the mixing weights toward equal values;
    - **means:** `mean_prior` $\mu_0$ = the overall data mean with `mean_precision_prior` $\kappa_0=50$ pulls every mean toward the centre, by the fraction $\kappa_0/(\kappa_0+n_k)$;
    - **covariances:** `covariance_prior` $\Psi_0=50\,I$ with `degrees_of_freedom_prior` $\nu_0=50$ says "a component's covariance is probably about $\Psi_0/\nu_0=I$, and I trust that as much as 50 observations".
    """)
    return


@app.cell
def _(
    CONF95,
    GaussianMixture,
    MAX_ITER,
    SEED,
    X,
    X_tensor,
    device,
    fig_size,
    n_components,
    n_features,
    plot_gmm,
    plt,
    torch,
):
    # Both fits start from the same k-means centres, so the differences come from the priors alone
    _common = dict(n_features=n_features, n_components=n_components, covariance_type='full', max_iter=10 * MAX_ITER, tol=1e-9, device=device, random_state=SEED, init_means='kmeans')
    gmm_mle = GaussianMixture(**_common).fit(X_tensor)
    gmm_map = GaussianMixture(
        **_common,
        weight_concentration_prior=torch.full((n_components,), 50.0, device=device),                                          # alpha_k = 50
        mean_prior=X_tensor.mean(0, keepdim=True).repeat(n_components, 1), mean_precision_prior=50.0,                          # mu_0 = data mean, kappa_0 = 50
        covariance_prior=50.0 * torch.eye(n_features, device=device).unsqueeze(0).repeat(n_components, 1, 1), degrees_of_freedom_prior=50.0,  # Psi_0 = 50 I, nu_0 = 50
    ).fit(X_tensor)
    print(f'MLE: converged={gmm_mle.converged_}, mean log-likelihood = {gmm_mle.score(X_tensor):.4f}')
    print(f'MAP: converged={gmm_map.converged_}, mean log-likelihood = {gmm_map.score(X_tensor):.4f}')
    _fig, _axs = plt.subplots(1, 2, figsize=fig_size(1, 2))
    for _ax, _gmm, _name in zip(_axs, (gmm_mle, gmm_map), ('MLE (no priors)', 'MAP (weight + NIW priors)')):
        plot_gmm(X, gmm=_gmm, ax=_ax, title=f'{_name}\nmean log-lik = {_gmm.score(X_tensor):.3f}', legend=False, ellipse_std_devs=CONF95)
    plt.tight_layout()
    plt.gcf()
    return gmm_map, gmm_mle


@app.cell(hide_code=True)
def _(X_tensor, gmm_map, gmm_mle, mo):
    _w0, _w1 = gmm_mle.weights_.cpu().numpy(), gmm_map.weights_.cpu().numpy()
    _pull = 50.0 / (50.0 + gmm_mle.weights_.cpu().numpy() * X_tensor.shape[0])  # share of the prior in the mean update, from the MLE sizes
    _rows = '\n'.join(f'| {_k + 1} | {_w0[_k]:.3f} | {_w1[_k]:.3f} | {100 * _pull[_k]:.0f}% |' for _k in range(len(_w0)))
    mo.md(f"""
    | component | MLE weight | MAP weight | share of the prior in the mean update $\\kappa_0/(\\kappa_0+n_k)$ |
    |---|---|---|---|
    {_rows}

    The MAP fit has a *lower* log-likelihood on the training data ({gmm_map.score(X_tensor):.3f} against {gmm_mle.score(X_tensor):.3f}). That is by construction: MAP maximises likelihood times prior, not the likelihood, and the prior here is deliberately not the truth (equal weights, one shared centre, unit covariances). What it buys is regularisation, and how much that matters depends on how much data there is: the next sections quantify it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The Normal-Inverse-Wishart Prior

    The mean prior $\mathcal N(\mu_0,\Sigma_k/\kappa_0)$ is written in terms of the component covariance $\Sigma_k$, and the covariance prior is an inverse Wishart on that same $\Sigma_k$. Together they form the **Normal-Inverse-Wishart (NIW)** prior, the conjugate prior for a Gaussian whose mean *and* covariance are both unknown:

    $$
    p(\mu,\Sigma)=\mathcal N\!\left(\mu\,\middle|\,\mu_0,\tfrac1{\kappa_0}\Sigma\right)\cdot\mathcal{IW}(\Sigma\mid\Psi_0,\nu_0),
    $$

    with $\mu_0$ = `mean_prior`, $\kappa_0$ = `mean_precision_prior`, $\Psi_0$ = `covariance_prior` and $\nu_0$ = `degrees_of_freedom_prior`. With **both** a mean prior and a covariance prior given, `GaussianMixture` uses the closed-form NIW posterior in the M-step, instead of applying the two priors independently.

    **Properties.**

    1. *Conjugacy:* the posterior is again NIW, so the update is analytic.
    2. *Coupling:* the prior covariance of $\mu$ is $\Sigma/\kappa_0$, so a broad component automatically has a less informative mean prior.
    3. *Pseudo-observations:* $\kappa_0$ counts pseudo-observations for the mean and $\nu_0$ for the covariance.

    **Posterior update.** Given the effective size $n_k=\sum_ir_{ik}$, the weighted mean $\bar y_k$ and the scatter $W_k$ of component $k$ (see the table at the top):

    $$
    \kappa_n=\kappa_0+n_k,\qquad \nu_n=\nu_0+n_k,\qquad
    \mu_n=\frac{\kappa_0\mu_0+n_k\bar y_k}{\kappa_0+n_k},
    $$

    $$
    \Psi_n=\Psi_0+W_k+\frac{\kappa_0n_k}{\kappa_0+n_k}(\bar y_k-\mu_0)(\bar y_k-\mu_0)^{\top}.
    $$

    tgmm sets $\mu_k=\mu_n$ and $\Sigma_k=\Psi_n/\nu_n$, *not* the textbook inverse-Wishart posterior mean $\Psi_n/(\nu_n-d-1)$, which is undefined once $\nu_n\le d+1$. So $\Psi_0/\nu_0$ is the prior's best guess for the covariance. The last term of $\Psi_n$ is the new ingredient compared with using a covariance prior alone: it grows when the data mean disagrees with $\mu_0$. It vanishes as $n_k\to\infty$ or $\kappa_0\to0$, and with $\kappa_0\to0$, $\Psi_0\to0$ the update reduces to the maximum-likelihood $W_k/n_k$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    $\Psi_n$ also receives `reg_covar` ($\varepsilon I$). The other covariance types use the same $\Psi_n$ in structured form:

    | `covariance_type` | $\Psi_n$ | $\Sigma$ |
    | --- | --- | --- |
    | `full` | $\Psi_0+W_k+\frac{\kappa_0n_k}{\kappa_n}(\bar y_k-\mu_{0,k})(\bar y_k-\mu_{0,k})^\top+\varepsilon I$ | $\Psi_n/\nu_n$ |
    | `diag` | per coordinate: $\psi_{0,j}+(W_k)_{jj}+\frac{\kappa_0n_k}{\kappa_n}(\bar y_{kj}-\mu_{0,kj})^2+\varepsilon$ | $\Psi_n/\nu_n$ per coordinate |
    | `spherical` | $\psi_0+\operatorname{tr}W_k+\frac{\kappa_0n_k}{\kappa_n}\lVert\bar y_k-\mu_{0,k}\rVert^2+d\,\varepsilon$ | $\sigma_k^2=\Psi_n/(\nu_n\,d)$ |
    | `tied_full` | $\Psi_0+\sum_kW_k+\sum_k\frac{\kappa_0n_k}{\kappa_n}(\bar y_k-\mu_{0,k})(\bar y_k-\mu_{0,k})^\top+\varepsilon I$ | $\Psi_n/(\nu_0+\sum_kn_k)$ |
    | `tied_diag`, `tied_spherical` | the tied analogues (sums over $k$) | $\Psi_n/(\nu_0+\sum_kn_k)$, divided by $d$ for spherical |

    (For `tied_spherical` the code adds $\varepsilon\,d$ once to the trace, as for `spherical`.) The weight prior is independent of all this and is applied on top.

    !!! note "Restrictions"
        The mean/covariance priors (hence NIW) are implemented for the six classic covariance types only; the 8 GPCM-only codes raise `NotImplementedError`, because a conjugate prior would have to be derived per parameterization. `GaussianMixture.suggest_priors(X, n_components, covariance_type)` returns a data-driven starting point `(mean_prior, mean_precision_prior, covariance_prior, degrees_of_freedom_prior)`; it is required in Gibbs mode ([10 -- Dirichlet Process Mixtures](10_dpgmm.ipynb)).

    ### NIW versus a single prior

    tgmm has no "independent mean and covariance priors" variant: both together always select the joint NIW update, so "separate" here means supplying *only one* of the two. That coupling is what makes the pair conjugate, and so the update closed-form: the mean prior $\mathcal N(\mu_0,\Sigma_k/\kappa_0)$ is scaled by the component's own covariance, which is also why $\Psi_n$ gains the cross term below. An *independent* Gaussian prior $\mu_k\sim\mathcal N(\mu_0,P_0^{-1})$ would make the mean update depend on $\Sigma_k$, $\mu_k=(n_k\Sigma_k^{-1}+P_0)^{-1}(n_k\Sigma_k^{-1}\bar y_k+P_0\mu_0)$, and is not available.

    - **Mean prior only.** The mean is shrunk, $\mu_k=(n_k\bar y_k+\kappa_0\mu_0)/(n_k+\kappa_0)$, and the covariance stays maximum likelihood, but its scatter is taken about the shrunk mean.
    - **Covariance prior only.** The mean stays maximum likelihood, $\mu_k=\bar y_k$, and $\Sigma_k=(\Psi_0+W_k+\varepsilon I)/(\nu_0+n_k)$.
    - **NIW (both).** Both are updated jointly, and $\Psi_n$ gains the extra term $\frac{\kappa_0n_k}{\kappa_0+n_k}(\bar y_k-\mu_0)(\bar y_k-\mu_0)^\top$.

    The cells below fit all three, and the maximum-likelihood fit for reference, on a small dataset where the differences are visible.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Data and hyperparameters for the NIW experiments

    The experiments below use a second, smaller dataset (four well-separated corner blobs with 100 points each, drawn from fixed covariances) so that the effect of each prior is easy to see. One shared set of NIW hyperparameters is used for every configuration, for a fair comparison: $\kappa_0=20$, $\nu_0=d+100$, $\mu_0=0$ and $\Psi_0=100\,I$, so the prior's best guess for the covariance is $\Psi_0/\nu_0\approx0.98\,I$ (about unit covariances).
    """)
    return


@app.cell
def _(SEED, device, np, torch):
    niw_true_means = np.array([[2.0, 2.0], [-2.0, -2.0], [2.0, -2.0], [-2.0, 2.0]])
    niw_true_covs = np.array([[[0.5, 0.2], [0.2, 0.3]], [[0.8, -0.1], [-0.1, 0.4]], [[0.3, 0.0], [0.0, 0.6]], [[0.4, 0.1], [0.1, 0.5]]])
    _rng = np.random.default_rng(SEED)
    niw_X = np.vstack([_rng.multivariate_normal(_m, _c, 100) for _m, _c in zip(niw_true_means, niw_true_covs)])
    niw_X_tensor = torch.tensor(niw_X, dtype=torch.float32, device=device)
    print(f'NIW experiments data: {niw_X.shape[0]} samples with {niw_X.shape[1]} features (100 per component)')

    # Shared NIW hyperparameters
    niw_kappa0 = 20  # mean precision (pseudo-observations for the mean): moderate coupling
    niw_nu0 = niw_X.shape[1] + 100  # degrees of freedom (pseudo-observations for the covariance)
    niw_mu0 = torch.zeros(4, niw_X.shape[1], device=device)  # prior mean at the origin
    niw_Psi0 = torch.eye(niw_X.shape[1], device=device).unsqueeze(0).expand(4, -1, -1) * 100.0  # scale matrix: prior guess Psi0/nu0 ~ unit covariance
    print(f'kappa0={niw_kappa0}, nu0={niw_nu0}, mu0=0, Psi0=100*I  ->  prior guess for the covariance: Psi0/nu0 = {100.0 / niw_nu0:.3f} * I')
    return (
        niw_Psi0,
        niw_X,
        niw_X_tensor,
        niw_kappa0,
        niw_mu0,
        niw_nu0,
        niw_true_covs,
        niw_true_means,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mean prior only, covariance prior only, and NIW

    Four fits of the same data and hyperparameters: no prior (maximum likelihood) for reference, a prior on the means only (covariances maximum likelihood), a prior on the covariances only (means maximum likelihood), and both together (the joint NIW update).
    """)
    return


@app.cell
def _(
    CONF95,
    GaussianMixture,
    MAX_ITER,
    device,
    fig_size,
    n_components,
    n_features,
    niw_Psi0,
    niw_X,
    niw_X_tensor,
    niw_kappa0,
    niw_mu0,
    niw_nu0,
    plot_gmm,
    plt,
):
    _fig, _axes = plt.subplots(2, 2, figsize=fig_size(2, 2))
    _fig.suptitle('Comparison: Different Prior Configurations')
    _configs = {
        'No Prior (MLE)': dict(),
        'Mean Prior Only': dict(mean_prior=niw_mu0, mean_precision_prior=niw_kappa0),
        'Covariance Prior Only': dict(covariance_prior=niw_Psi0, degrees_of_freedom_prior=niw_nu0),
        'NIW Conjugate Prior': dict(mean_prior=niw_mu0, mean_precision_prior=niw_kappa0, covariance_prior=niw_Psi0, degrees_of_freedom_prior=niw_nu0),
    }
    for _ax, (_name, _kw) in zip(_axes.ravel(), _configs.items()):
        _gmm = GaussianMixture(n_features=n_features, n_components=n_components, covariance_type='full', max_iter=MAX_ITER, device=device, **_kw)
        _gmm.fit(niw_X_tensor)
        plot_gmm(X=niw_X, gmm=_gmm, ax=_ax, title=f'{_name}\nLL: {_gmm.lower_bound_:.2f}', ellipse_std_devs=CONF95)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(SENS_D, SENS_K, mo):
    mo.md(rf"""
    ## Sensitivity: Weight and Covariance Priors

    How much does the fit depend on the priors, and on how much data there is? A prior can only help when a component has more parameters than its data can pin down, so this section uses a bigger problem than the 2-D blobs above: **{SENS_K} components in {SENS_D} dimensions**, where every component has {SENS_D} mean parameters and {SENS_D * (SENS_D + 1) // 2} covariance parameters. The data come from a random ground truth (centres drawn from $\mathcal N(0,2^2I)$, and a random full covariance per component with eigenvalues between 0.3 and 1.5). The interactive version at the end of the notebook lets you change the number of components, the dimension and the number of points.

    The two priors worth tuning are the one on the **weights** (`weight_concentration_prior`, the Dirichlet $\alpha$) and the one on the **covariances** ($\nu_0$ and $\Psi_0$). The means are best left free, so they get a very weak prior throughout: $\mu_0$ is the mean of the training data and $\kappa_0=0.01$, worth a hundredth of an observation. One heatmap then tries every combination of the other two, loosest in the top-left corner and strictest in the bottom-right:

    - **Rows, the weight prior**, from loose to strict: a flat prior ($\alpha=1$, which leaves the maximum-likelihood weights alone), then equal $\alpha=10$, $100$ and $1000$ (small, medium and large next to the hundreds of points of a component; they pull the weights toward equal values), and an *unequal* prior with $\alpha$ running from 1 to 1000 in the order of the components' maximum-likelihood weights, so that it makes the biggest component bigger still.
    - **Columns, the covariance prior**: for each strength $\nu_0$, from loose to strict ($d+2$, $d+10$, $d+50$ and $d+200$ pseudo-observations), three guesses $\sigma_0^2=0.3$, $1$ and $3$ for the covariance. Here $\Psi_0=\nu_0\,\sigma_0^2\,I$, so that $\nu_0$ is only the *strength* of the belief and $\sigma_0^2$ its content (as above: to encode a guess $\Sigma^\ast$ with strength $\nu_0$, pass $\nu_0\Sigma^\ast$). The true eigenvalues lie between 0.3 and 1.5, so $\sigma_0^2=1$ is about right while 0.3 is too tight and 3 too wide.

    Each cell answers one question: **did the prior improve on maximum likelihood?** It shows the mean log-likelihood of the MAP fit on a large *held-out* sample from the same ground truth, minus that of the maximum-likelihood fit to the same training data (both start from the same k-means centres, so the prior is the only difference). **Green** means the prior beats the MLE, yellow means no difference, **red** means it is worse; the figure title gives the MLE's own held-out log-likelihood for reference. Held-out data are needed because on the training data the MLE maximises the log-likelihood by construction, so a MAP fit can never be above it there (the section *All Three Priors Together* above shows this). The colour scale is symmetric-logarithmic, so gains of a hundredth of a nat and losses of many nats are both visible. The numbers in the cells are exact.
    """)
    return


@app.cell
def _(SEED, device, np, torch):
    SENS_K, SENS_D = 6, 10  # components and dimensions of the figures below (the interactive section at the end changes them)

    def true_mixture(n_components, n_features, seed):
        """A random ground truth: component centres ~ N(0, 2^2 I) and a random full covariance per component (eigenvalues in [0.3, 1.5])."""
        rng = np.random.default_rng(seed)
        means = rng.normal(0.0, 2.0, size=(n_components, n_features))
        covs = []
        for _k in range(n_components):
            q, _ = np.linalg.qr(rng.normal(size=(n_features, n_features)))
            covs.append((q * rng.uniform(0.3, 1.5, size=n_features)) @ q.T)
        return means, np.array(covs)

    def draw_mixture(truth, n_per, seed):
        """Points from the ground truth: n_per[k] from component k (or n_per from each component, if it is an int), as a float32 tensor."""
        means, covs = truth
        rng = np.random.default_rng(seed)
        if np.isscalar(n_per):
            n_per = [int(n_per)] * len(means)
        X = np.vstack([rng.multivariate_normal(m, c, int(n)) for m, c, n in zip(means, covs, n_per)])
        return torch.tensor(X, dtype=torch.float32, device=device)

    sens_truth = true_mixture(SENS_K, SENS_D, SEED)
    return SENS_D, SENS_K, draw_mixture, sens_truth, true_mixture


@app.cell
def _(GaussianMixture, SEED, device, np, plt, torch, warnings):
    from matplotlib.colors import SymLogNorm

    def analyze_prior_grid(X_train, X_test, n_components, n_features, title_suffix=''):
        """Weight priors (rows) against covariance priors (columns), loosest in the top-left corner and strictest in the bottom-right, with a very
        weak prior on the means throughout. Each cell is the mean log-likelihood on the held-out `X_test` of the MAP fit to `X_train` MINUS that of the
        maximum-likelihood fit (green: the prior helped). Returns `(figure, summary)`."""
        K, d = n_components, n_features
        # columns: the strength nu_0 of the covariance prior (groups, loose to strict) times three guesses sigma_0^2 for the covariance, Psi_0 = nu_0 sigma_0^2 I
        nu_grid = [d + 2, d + 10, d + 50, d + 200]
        sig_grid = [0.3, 1.0, 3.0]
        columns = [(nu, sig) for nu in nu_grid for sig in sig_grid]
        mean_prior = X_train.mean(0, keepdim=True).repeat(K, 1)  # the means roam free: a very weak prior at the data mean
        mean_precision = 0.01
        identity = torch.eye(d, device=device).unsqueeze(0).expand(K, -1, -1)

        # The reference: maximum likelihood from the same k-means start as every MAP fit, so the priors are the only difference
        fit_kw = dict(n_features=d, n_components=K, covariance_type='full', max_iter=1000, device=device, init_means='kmeans', random_state=SEED)
        n_unconverged = 0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # not-converged / near-zero-weight warnings are expected in the extreme corners of the grid
            mle = GaussianMixture(**fit_kw).fit(X_train)
            mle_heldout = mle.score(X_test)
            # rows: the Dirichlet prior on the weights, from loose to strict. Component numbers are arbitrary, so the unequal prior is defined
            # through the data: alpha grows from 1 to 1000 with the component's maximum-likelihood weight (it exaggerates the imbalance).
            unequal = np.empty(K)
            unequal[np.argsort(mle.weights_.cpu().numpy())] = np.geomspace(1.0, 1000.0, K)
            weight_rows = [('flat, α=1', np.ones(K)), ('equal, small: α=10', np.full(K, 10.0)), ('equal, medium: α=100', np.full(K, 100.0)),
                           ('equal, large: α=1000', np.full(K, 1000.0)), ('unequal: α=1…1000', unequal)]
            gain = np.full((len(weight_rows), len(columns)), np.nan)  # held-out log-likelihood of the MAP fit minus that of the MLE fit
            for i, (_label, alpha) in enumerate(weight_rows):
                alpha = torch.tensor(alpha, dtype=torch.float32, device=device)
                for j, (nu, sig) in enumerate(columns):
                    model = GaussianMixture(weight_concentration_prior=alpha, mean_prior=mean_prior, mean_precision_prior=mean_precision,
                                            covariance_prior=identity * (nu * sig), degrees_of_freedom_prior=float(nu), **fit_kw).fit(X_train)
                    n_unconverged += not model.converged_
                    gain[i, j] = model.score(X_test) - mle_heldout
        summary = dict(n_cells=int(gain.size), n_green=int((gain > 0).sum()), best=float(np.nanmax(gain)), median=float(np.nanmedian(gain)),
                       worst=float(np.nanmin(gain)), mle=float(mle_heldout), n_unconverged=int(n_unconverged), gain=gain)

        # A colour scale centred on 0 (= as good as the MLE). It is symmetric-logarithmic: gains are small next to losses, and both have to be visible.
        limit = max(float(np.nanmax(np.abs(gain))), 0.02)
        norm = SymLogNorm(linthresh=0.01, vmin=-limit, vmax=limit, base=10)
        fig, ax = plt.subplots(figsize=(11, 4.8), layout='constrained')
        im = ax.imshow(gain, cmap='RdYlGn', norm=norm, aspect='auto')
        ax.grid(False)
        ax.set_yticks(range(len(weight_rows)))
        ax.set_yticklabels([label for label, _ in weight_rows])
        ax.set_ylabel('weight prior (loose to strict)')
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels([f'{sig:g}' for _, sig in columns])
        ax.set_xlabel('covariance guess σ₀² within each strength ν₀ (loose to strict from left to right)')
        for edge in range(len(sig_grid), len(columns), len(sig_grid)):
            ax.axvline(edge - 0.5, color='white', linewidth=3)  # one group per strength nu_0
        top = ax.secondary_xaxis('top')
        top.set_xticks([len(sig_grid) * g + (len(sig_grid) - 1) / 2 for g in range(len(nu_grid))])
        top.set_xticklabels([f'ν₀ = {nu}' for nu in nu_grid])
        top.tick_params(length=0)
        for i in range(gain.shape[0]):
            for j in range(gain.shape[1]):
                dark = not 0.12 < float(norm(gain[i, j])) < 0.88  # white text on the dark ends of the colour scale
                ax.text(j, i, f'{gain[i, j]:+.3g}', ha='center', va='center', fontweight='bold', fontsize=8, color='white' if dark else 'black')
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('held-out log-likelihood: MAP minus MLE (symlog scale)')
        fig.suptitle(f'Weight and covariance priors against maximum likelihood on new data, with a very weak prior on the means{title_suffix}\n'
                     f'(MLE held-out log-likelihood = {mle_heldout:.3f}; green: the prior is better, red: worse)')
        return fig, summary

    def describe_niw(s):
        """One line with the numbers of a sensitivity figure, so the text under a figure always matches it."""
        line = (f"**In this run** the prior beats maximum likelihood in {s['n_green']} of the {s['n_cells']} cells ({100 * s['n_green'] / s['n_cells']:.0f}%), "
                f"by up to {s['best']:+.3g} nats per point; the median cell is {s['median']:+.3g} and the worst {s['worst']:+.3g}.")
        return line + (f" {s['n_unconverged']} of the fits stopped at the iteration limit." if s['n_unconverged'] else '')

    return analyze_prior_grid, describe_niw


@app.cell
def _(SEED, SENS_D, SENS_K, analyze_prior_grid, draw_mixture, sens_truth):
    niw_fig1, niw_sum1 = analyze_prior_grid(draw_mixture(sens_truth, 100, SEED + 1), draw_mixture(sens_truth, 20000 // SENS_K, SEED + 100), SENS_K, SENS_D, title_suffix=' (n=100/comp)')
    niw_fig1
    return (niw_sum1,)


@app.cell(hide_code=True)
def _(describe_niw, mo, niw_sum1):
    mo.md(rf"""
    {describe_niw(niw_sum1)}

    Read the grid column by column first: the covariance prior decides almost everything. In every strength group the middle column, the right guess $\sigma_0^2=1$, is the greenest, and it stays green up to $\nu_0=d+50$; a guess that is too tight ($0.3$) or too wide ($3$) is green only for the loosest strength and turns red as the prior gets stricter. Then row by row: the first two rows are the same, because $\alpha=10$ is worth only 9 pseudo-points next to the 100 points of a component; $\alpha=100$ and $\alpha=1000$ cost more and more, since the true weights are equal and already well estimated, so pulling them toward equal can only add bias; and the unequal prior, which exaggerates the imbalance, is the worst weight prior in most columns. The strict bottom-right corner is the most expensive, and the only gains are in the loose, roughly right top rows.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What happens with more points per component?

    The covariance prior counts as $\nu_0$ pseudo-observations and a weight prior as $\alpha_k-1$, so with more data their influence fades. Same ground truth, 1000 points per component.
    """)
    return


@app.cell
def _(SEED, SENS_D, SENS_K, analyze_prior_grid, draw_mixture, sens_truth):
    niw_fig2, niw_sum2 = analyze_prior_grid(draw_mixture(sens_truth, 1000, SEED + 1), draw_mixture(sens_truth, 20000 // SENS_K, SEED + 100), SENS_K, SENS_D, title_suffix=' (n=1000/comp)')
    niw_fig2
    return (niw_sum2,)


@app.cell(hide_code=True)
def _(describe_niw, mo, niw_sum2):
    mo.md(rf"""
    {describe_niw(niw_sum2)}

    The same grid, but with many times more points than parameters per component the maximum-likelihood fit is already accurate and there is almost nothing left to gain: the best cell is worth about a thousandth of a nat. The first four rows are identical (nothing that a thousand points per component already pin down is moved by an equal weight prior of up to $\alpha=1000$), the strictest covariance prior ($\nu_0=d+200$) is red whatever the guess, and the unequal weight prior, which is wrong about the weights, costs a little in every column.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What happens with different numbers of points per component?

    With unequal component sizes the maximum-likelihood weights are unequal too, and the small components feel the priors much more strongly than the large ones. Here the component sizes grow geometrically from 100 to 5000 points. The held-out sample has the same number of points from every component (a new draw from the same ground truth), so every component counts equally on new data; with held-out data in the training proportions the large components would dominate the score and hide what the priors do to the small ones.
    """)
    return


@app.cell
def _(SEED, SENS_D, SENS_K, analyze_prior_grid, draw_mixture, np, sens_truth):
    _n_per = np.geomspace(100, 5000, SENS_K).round().astype(int)
    niw_fig3, niw_sum3 = analyze_prior_grid(draw_mixture(sens_truth, _n_per, SEED + 2), draw_mixture(sens_truth, 20000 // SENS_K, SEED + 100), SENS_K, SENS_D, title_suffix=f' (n={_n_per.tolist()})')
    niw_fig3
    return (niw_sum3,)


@app.cell(hide_code=True)
def _(describe_niw, mo, niw_sum3):
    mo.md(rf"""
    {describe_niw(niw_sum3)}

    Now the weight rows matter. The training proportions are unequal, but the held-out sample gives every component the same weight, so a prior toward *equal* weights helps: $\alpha=1000$ gains about $+0.1$ to $+0.14$ nats in every column up to $\nu_0=d+50$, $\alpha=100$ a little, and the unequal prior, which exaggerates the imbalance, does not. A weight prior is a statement about the weights of the data you will see *next*, not about the training sample, so it pays only when you expect them to differ from the training proportions in the direction it pushes. The covariance columns behave as before, and are now dominated by the components with only a few hundred points, since the prior's share of component $k$ is $\nu_0/(\nu_0+n_k)$.
    """)
    return


@app.cell(hide_code=True)
def _(SENS_D, SENS_K, mo):
    mo.md(rf"""
    ## The Prior and the Amount of Data: What It Means for New Data

    The heatmaps above show one thing again and again: **how much a prior matters depends on how many points each component has, relative to how many parameters it has.** The M-step formulas say why. In the update of component $k$ the prior is worth $\kappa_0$ pseudo-observations for the mean and $\nu_0$ for the covariance, next to the $n_k$ real ones:

    $$
    \mu_k=\frac{{n_k\bar y_k+\kappa_0\mu_0}}{{n_k+\kappa_0}},\qquad
    \Sigma_k=\frac{{\Psi_0+W_k+\dots}}{{\nu_0+n_k}},
    $$

    so the prior's share of the mean is $\kappa_0/(\kappa_0+n_k)$ and of the covariance $\nu_0/(\nu_0+n_k)$. With $n_k$ in the single digits the prior dominates; with $n_k$ in the hundreds it is negligible.

    This matters most when a fitted mixture is applied to **new, unseen data**. A maximum-likelihood fit on a handful of points can place a component on a few observations and give it a tiny, nearly singular covariance, which scores well on the training data and terribly on anything else, and the problem grows with the dimension: a full covariance has $d(d+1)/2$ parameters, and with $n_k\le d$ points it is singular. A prior is a regulariser against exactly that. The experiment below measures it on the same ground truth as above ({SENS_K} components in {SENS_D} dimensions): fit by maximum likelihood and with a weakly informative NIW prior on training sets of growing size, and score both on a large held-out set. The prior is set from the training data only, with the library's own helper `GaussianMixture.suggest_priors`: $\mu_0$ the training mean, $\kappa_0=0.1$, $\nu_0=d+2$ and a covariance guess $\Sigma^\ast$ equal to the pooled within-cluster covariance of a k-means partition, passed as `covariance_prior`$=\nu_0\Sigma^\ast$.
    """)
    return


@app.cell
def _(GaussianMixture, SEED, SENS_D, SENS_K, device, draw_mixture, fig_size, np, plt, true_mixture, warnings):
    def heldout_experiment(n_components, n_features, sizes=(10, 20, 50, 100, 300, 1000), n_repeats=10):
        """Mean held-out log-likelihood of a maximum-likelihood fit and of a weak, data-driven NIW fit, for growing numbers of training points per component."""
        truth = true_mixture(n_components, n_features, SEED)
        X_heldout = draw_mixture(truth, 20000 // n_components, 10000 + SEED)

        def heldout_ll(X_train, with_prior):
            kw = {}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')  # tiny training sets make tgmm warn about near-zero weights: expected here
                    if with_prior:
                        mu0, kappa0, sigma0, nu0 = GaussianMixture.suggest_priors(X_train, n_components, 'full', random_state=0)
                        kw = dict(mean_prior=mu0.unsqueeze(0).repeat(n_components, 1), mean_precision_prior=kappa0,
                                  covariance_prior=(nu0 * sigma0).unsqueeze(0).repeat(n_components, 1, 1), degrees_of_freedom_prior=nu0)
                    g = GaussianMixture(n_components=n_components, n_features=n_features, covariance_type='full', init_means='kmeans', random_state=0, max_iter=500, device=device, **kw).fit(X_train)
                    return float(g.score(X_heldout))
            except Exception:  # a degenerate (singular) fit counts as a failed run
                return float('nan')

        ll_mle = np.full((len(sizes), n_repeats), np.nan)
        ll_map = np.full((len(sizes), n_repeats), np.nan)
        for i, n in enumerate(sizes):
            for r in range(n_repeats):
                X_train = draw_mixture(truth, n, r)  # the same training set for both fits
                ll_mle[i, r] = heldout_ll(X_train, False)
                ll_map[i, r] = heldout_ll(X_train, True)
        return dict(K=n_components, d=n_features, sizes=list(sizes), ll_mle=ll_mle, ll_map=ll_map, gap=ll_map - ll_mle)  # gap: positive means the prior helped on new data

    def plot_heldout(res):
        sizes = res['sizes']
        fig, axs = plt.subplots(1, 2, figsize=fig_size(1, 2))
        def band(a):  # median and its 10th-90th percentile range over the training sets, as error-bar lengths
            med, lo, hi = np.nanmedian(a, axis=1), np.nanpercentile(a, 10, axis=1), np.nanpercentile(a, 90, axis=1)
            return med, [med - lo, hi - med]

        for ll, label, color in ((res['ll_mle'], 'maximum likelihood', 'tab:red'), (res['ll_map'], 'NIW prior (MAP)', 'tab:green')):
            med, err = band(ll)
            axs[0].errorbar(sizes, med, yerr=err, marker='o', capsize=3, color=color, label=label)
        axs[0].set_xscale('log')
        axs[0].set_yscale('symlog', linthresh=10)  # a fit with fewer points than dimensions scores thousands of nats worse: keep the rest visible
        axs[0].set_xlabel('training points per component $n_k$')
        axs[0].set_ylabel('log-likelihood per held-out point')
        axs[0].set_title('Held-out log-likelihood (median, 10-90%)')
        axs[0].legend()
        med, err = band(res['gap'])
        axs[1].errorbar(sizes, med, yerr=err, marker='o', capsize=3, color='k')
        axs[1].axhline(0, color='gray', ls='--', lw=1)
        axs[1].set_xscale('log')
        axs[1].set_yscale('symlog', linthresh=0.01)
        axs[1].set_xlabel('training points per component $n_k$')
        axs[1].set_ylabel('MAP minus MLE')
        axs[1].set_title('Gain from the prior (above 0: it helps)')
        fig.suptitle(f"{res['K']} components, {res['d']} dimensions: a full covariance has {res['d'] * (res['d'] + 1) // 2} parameters")
        fig.tight_layout()
        return fig

    def heldout_md(res):
        """The table and the numbers quoted in the text under the held-out figure, computed from `res`."""
        sizes, ll_mle, ll_map, gap, d = res['sizes'], res['ll_mle'], res['ll_map'], res['gap'], res['d']

        def f(x, sign=False):
            if not np.isfinite(x):
                return 'n/a'
            s = '+' if sign else ''
            return format(x, s + '.4f') if abs(x) < 0.01 else format(x, s + '.3f') if abs(x) < 1000 else format(x, s + '.0f')

        def cell(a, sign=False):  # median [10th percentile, 90th percentile]
            return f'{f(np.nanmedian(a), sign)} [{f(np.nanpercentile(a, 10), sign)}, {f(np.nanpercentile(a, 90), sign)}]'

        rows = '\n'.join(f'| {n} | {cell(ll_mle[i])} | {cell(ll_map[i])} | {cell(gap[i], True)} |' for i, n in enumerate(sizes))
        n0, nl = sizes[0], sizes[-1]
        with np.errstate(all='ignore'):
            g0, gl = np.nanmedian(gap[0]), np.nanmedian(gap[-1])
        singular = f", which is not more than the {d} dimensions, so the sample covariance is singular" if n0 <= d else ''
        verdict = (f"the typical gain from the prior is {f(g0, True)} ({'positive: the prior helps' if g0 > 0 else 'negative: the prior hurts'})"
                   if np.isfinite(g0) else 'the gain cannot be computed there because a fit failed (see the note below the table)')
        failed = (" A failed fit means a covariance matrix that is not positive definite. For the data-driven prior this happens, for example, when the whole "
                  f"training set has fewer than $d+K={d + res['K']}$ points, because the pooled covariance that serves as the guess is then singular." if np.isnan(ll_map).any() else '')
        return rf"""
| points per component $n_k$ | MLE (held-out) | MAP (held-out) | MAP − MLE |
|---|---|---|---|
{rows}

(Median over {ll_mle.shape[1]} training sets with the 10th and 90th percentile in brackets, because the failure of the maximum-likelihood fit on tiny training sets is heavy-tailed; the right column is the paired difference. Failed fits: MLE {int(np.isnan(ll_mle).sum())}, MAP {int(np.isnan(ll_map).sum())}.{failed}) With only {n0} points per component{singular}, the maximum-likelihood fit scores {f(np.nanmedian(ll_mle[0]) if not np.isnan(ll_mle[0]).all() else np.nan)} on the held-out data, and {verdict}. By $n_k={nl}$ the two fits are practically the same ({f(gl, True)}): the prior has washed out.

**Take-aways for using a fitted mixture on new data.**

- The prior's weight is $\kappa_0/(\kappa_0+n_k)$ and $\nu_0/(\nu_0+n_k)$: it regularises a fit with few points per component and disappears with many. The same hyperparameters therefore behave very differently on a small and a large training set.
- What the prior buys grows with the number of parameters per component, that is, with the dimension: in two dimensions it is negligible from a few dozen points per component, in ten it is still noticeable at a hundred (change $K$ and $d$ in the interactive section below to see this).
- A prior is a guess, and a wrong one costs something while the data are still few enough to feel it (the red cells of the heatmaps above). Here the guess comes from the training data themselves, which is why it helps; keep $\kappa_0$ and $\nu_0$ small compared with the component sizes you expect (a few observations, not hundreds) unless you know the structure.
- Judge the choice on held-out data, not on the training log-likelihood: the MAP fit always has the lower training log-likelihood (it optimises likelihood times prior), but that is not the number that matters for new data.
"""

    heldout_res = heldout_experiment(SENS_K, SENS_D)
    heldout_fig = plot_heldout(heldout_res)
    heldout_fig
    return heldout_experiment, heldout_md, heldout_res, plot_heldout


@app.cell(hide_code=True)
def _(heldout_md, heldout_res, mo):
    mo.md(heldout_md(heldout_res))
    return


@app.cell(hide_code=True)
def _(SENS_D, SENS_K, mo):
    mo.md(rf"""
    ## Try it yourself (interactive version)

    The page you are reading shows the default problem ({SENS_K} components in {SENS_D} dimensions). In the interactive version of this notebook (the link at the top of the page, on molab, or `marimo edit` locally) the controls below change the **number of components**, the **dimension** and, for the heatmap, the **points per component**, and redraw the sensitivity heatmap and the held-out experiment for that problem. The prior is worth most when the dimension is high and the components have few points; try $d=2$ against $d=20$, or 30 points per component against 1000.
    """)
    return


@app.cell
def _(SENS_D, SENS_K, mo):
    # docs: hide-cell
    sens_k = mo.ui.slider(2, 12, step=1, value=SENS_K, label='components K', debounce=True, show_value=True)
    sens_d = mo.ui.slider(2, 30, step=1, value=SENS_D, label='dimension d', debounce=True, show_value=True)
    sens_n = mo.ui.dropdown(options={'30': 30, '100': 100, '300': 300, '1000': 1000}, value='100', label='points per component (heatmap)')
    mo.hstack([sens_k, sens_d, sens_n], justify='start')
    return sens_d, sens_k, sens_n


@app.cell
def _(SEED, SENS_D, SENS_K, analyze_prior_grid, describe_niw, draw_mixture, mo, sens_d, sens_k, sens_n, true_mixture):
    # docs: hide-cell
    _K, _d, _n = int(sens_k.value), int(sens_d.value), int(sens_n.value)
    if (_K, _d, _n) == (SENS_K, SENS_D, 100):
        _out = mo.md(f'*Change a control to redraw the heatmap for another problem ({SENS_K} components, {SENS_D} dimensions, 100 points per component is the first heatmap above).*')
    else:
        _truth = true_mixture(_K, _d, SEED)
        _fig, _s = analyze_prior_grid(draw_mixture(_truth, _n, SEED + 1), draw_mixture(_truth, 20000 // _K, SEED + 100), _K, _d, title_suffix=f' (K={_K}, d={_d}, n={_n}/comp)')
        _out = mo.vstack([_fig, mo.md(describe_niw(_s))])
    _out
    return


@app.cell
def _(SENS_D, SENS_K, heldout_experiment, heldout_md, mo, plot_heldout, sens_d, sens_k):
    # docs: hide-cell
    _K, _d = int(sens_k.value), int(sens_d.value)
    if (_K, _d) == (SENS_K, SENS_D):
        _out = mo.md(f'*Change the number of components or the dimension to redraw the held-out experiment for another problem ({SENS_K} components, {SENS_D} dimensions is the figure above).*')
    else:
        _res = heldout_experiment(_K, _d)
        _out = mo.vstack([plot_heldout(_res), mo.md(heldout_md(_res))])
    _out
    return


if __name__ == "__main__":
    app.run()
