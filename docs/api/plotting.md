# Plotting API

`plot_gmm` draws a two-dimensional mixture (data, covariance ellipses, means) and is the plotting function used throughout the tutorials.
For data with more than two features, fit in the original space and project only the means and covariances: a PCA projection
$y=A(x-\bar x)$ maps a component $\mathcal N(\mu,\Sigma)$ exactly to $\mathcal N(A(\mu-\bar x),A\Sigma A^\top)$, as in the
[Dirichlet Process tutorial](../notebooks/10_dpgmm.ipynb).

::: tgmm.plotting
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2
