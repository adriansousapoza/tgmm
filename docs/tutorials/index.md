# Tutorials

The tutorials are the documentation: each one is a [marimo](https://marimo.io) notebook with the mathematics,
the code and the figures together, numbered in the suggested reading order. Every page has an **Open the
interactive version** link at the top, which opens the same notebook with real tgmm so you can change the data
and the settings (the first tutorial lets you move, reshape, add and remove the Gaussians). Locally:
`uvx marimo edit --sandbox notebooks/01_introduction.py`.

## Core

1. [**Introduction: Gaussian Mixtures and EM**](../notebooks/01_introduction.ipynb): build the data (and design your own), the model, the EM algorithm, fitting and inspecting a `GaussianMixture`
2. [**Covariance Types**](../notebooks/02_covariance_types.ipynb): the six classic types and the 14 GPCM models, and how each is estimated
3. [**Initialization**](../notebooks/03_initialization.ipynb): means, covariances, weights and `n_init`
4. [**Priors (MAP and NIW)**](../notebooks/04_priors.ipynb): regularising the fit with prior distributions
5. [**Constraints, Frozen Components and Sample Weights**](../notebooks/05_constraints_and_weights.ipynb): telling the fit what you know with lower and upper bounds (or a fixed value) on the weights, means and covariances, per component, and fitting weighted rows
6. [**Sampling**](../notebooks/06_sampling.ipynb): drawing from a fitted mixture, with and without constraints

## Fitting and evaluation

7. [**Metrics, Scores and Distances**](../notebooks/07_metrics.ipynb): the information criteria, the unsupervised indices, the supervised scores (confusion matrix first) and eight distances between distributions, on mixtures with 1 to 9 components
8. [**EM Variants**](../notebooks/08_cem_stochastic_em.ipynb): CEM, SEM, DAEM, SAEM, online EM and gradient EM (with `torch.optim` optimisers), each compared with EM on the 1-D example of the introduction through its responsibilities, and a table of when each is worth using
9. [**Supervised, Semi-Supervised and PU Fitting**](../notebooks/09_supervision.ipynb): `fit(X, labels=...)` with all, some or only the positive labels, on the four default blobs

## Nonparametric and robust methods

10. [**Dirichlet Process Mixtures**](../notebooks/10_dpgmm.ipynb): stick-breaking and Gibbs sampling in plain steps, how to define the prior (and what a very restrictive or a very loose one does), and a video of the sampler finding four clusters on the four default blobs
11. [**HDBSCAN**](../notebooks/11_hdbscan.ipynb)
12. [**Model Selection (BIC, AIC, ICL)**](../notebooks/12_model_selection.ipynb): the criteria and `select_model`, then which Gaussian mixture to use for few or many points, high dimensions, many components, noise and non-Gaussian data, with one experiment for each

## Appendix

A1. [**k-means++ and k-means (Lloyd's Algorithm) Step by Step**](../notebooks/a1_kmeans.ipynb): how `init_means='kpp'` picks its centres and how `init_means='kmeans'` iterates, with the sampling probabilities, the Voronoi regions, the centroid paths and the inertia

A2. [**Benchmarks Against Other Packages**](../notebooks/a2_benchmarks.ipynb): the Gaussian mixture, the indices, the scores and the distances checked against scikit-learn, torchmetrics, hdbscan, POT, GeomLoss, scipy and pomegranate, on identical inputs
