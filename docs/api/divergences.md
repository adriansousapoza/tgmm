# Distances between distributions

Seven ways to compare two distributions: four between fitted mixtures (`l2_distance_gmm`,
`cauchy_schwarz_divergence_gmm`, `mixture_wasserstein_gmm`, `jensen_shannon_gmm`) and three between samples
(`sinkhorn_divergence`, `mmd`, `energy_distance`). The Monte Carlo KL divergence between mixtures stays
`ClusteringMetrics.kl_divergence_gmm`. The [Metrics tutorial](../notebooks/07_metrics.ipynb) defines each of them and
compares them on one example.

::: tgmm.divergences.l2_distance_gmm
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2

::: tgmm.divergences.cauchy_schwarz_divergence_gmm
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2

::: tgmm.divergences.mixture_wasserstein_gmm
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2

::: tgmm.divergences.jensen_shannon_gmm
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2

::: tgmm.divergences.sinkhorn_divergence
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2

::: tgmm.divergences.mmd
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2

::: tgmm.divergences.energy_distance
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2
