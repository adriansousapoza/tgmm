# Changelog

All notable changes to this project are documented here. Format loosely
follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

## [0.5.0] -- 2026-12-03

tgmm is now a package for **Gaussian mixtures only**. Breaking: the Student-t, von Mises-Fisher and generic mixtures, the uniform noise component and the
missing-value EM are removed (see *Removed* below), so this is a minor release. New: gradient EM, one API for bounds and fixed values on the
weights, means and covariances, the `tgmm.divergences` module, exact-`K` HDBSCAN, semi-supervised fits that start from the labeled rows, a metrics audit with several
fixes, and a new set of 12 tutorials with two appendices.

### Added

- `GaussianMixture(algorithm='gradient')`: **gradient EM**. The E-step is EM's; the M-step is replaced by `inner_steps` steps of a `torch.optim`
  optimiser (`optimizer`: a name such as `'sgd'`, `'adam'`, `'rmsprop'`, `'lbfgs'`, an `Optimizer` subclass, or a function `params -> optimizer`;
  `lr`, `optimizer_kwargs`) on the expected complete-data log-likelihood with the responsibilities held fixed (Lange, 1995; Balakrishnan, Wainwright & Yu, 2017).
  The parameters are optimised unconstrained (weight logits, free means, Cholesky factors with log-diagonal or log-variances, plus `reg_covar`), so
  every step is a valid mixture. Supported: the six classic covariance types, `temperature`, `batch_size`, `convergence`. Refused with an
  explicit error rather than ignored: priors, weight/mean/covariance bounds or fixed values, frozen components, `step_size`,
  `sample_weight`, GPCM covariance codes and the Gibbs sampler. The log-likelihood is not guaranteed to increase; a step that produces non-finite
  parameters stops the run with a warning at the last finite ones.
- `HDBSCAN(n_clusters=K)` selects exactly `K` non-nested clusters of the condensed tree: the set with the largest total stability (the
  objective of the default `'eom'` selection with a cardinality constraint, solved exactly by dynamic programming in the spirit of
  FOSC, Campello et al. 2013); points outside them are noise. It raises `InsufficientClustersError` (a `ValueError`) asking for a smaller
  `min_cluster_size` if the tree has fewer than `K` clusters. Cutting the raw single-linkage tree with
  `scipy.cluster.hierarchy.fcluster(..., 'maxclust')` is not an alternative (it peels off tiny clusters one by one), and tuning
  `cluster_selection_epsilon` until `K` clusters appear works only if the data has `K` separated density peaks.
- `plot_gmm(correct_color=...)`: with `show_incorrect_predictions`, draws every correctly classified point in one colour (e.g. the new `STATUS_OK` green)
  under a single "Correct" legend entry, so the figure only separates right from wrong. The default (`None`) keeps the cluster colours.
- `tgmm.divergences`: seven ways to compare distributions, all in PyTorch (no new dependency), returning 0-dimensional tensors.
  Between fitted mixtures (any covariance type, Gibbs-mode active components only): `l2_distance_gmm` and
  `cauchy_schwarz_divergence_gmm` (closed form), `mixture_wasserstein_gmm` (optimal transport between the components with Gaussian
  Wasserstein costs, Delon & Desolneux 2020; equal to POT's `ot.gmm.gmm_ot_loss`) and `jensen_shannon_gmm` (Monte Carlo). Between
  samples: `sinkhorn_divergence` (debiased entropic optimal transport in the log domain, differentiable, agrees with GeomLoss at
  convergence), `mmd` (Gaussian kernel, median heuristic) and `energy_distance` (agrees with `scipy.stats.energy_distance` in 1-D).
- `ClusteringMetrics.evaluate_clustering` also returns `normalized_information_distance`, `wb_index`, `wemmert_gancarski_index` and, when asked for
  by name, `dbcv` (it is left out of the default set because it builds dense per-cluster float64 distance matrices).
- Tutorial 11 (HDBSCAN) shows how to initialise a Gaussian mixture from an HDBSCAN run: the number of clusters, the means, the weights and the
  covariances come from the cluster assignments and are passed to `GaussianMixture` as initialisation tensors.

### Removed (breaking)

tgmm now only provides **Gaussian mixtures**. These are last available in 0.4.3 (the Student-t and von Mises-Fisher classes were introduced in 0.4.0, `GenericMixture` in 0.4.1):

- `StudentTMixture` (`tgmm.mixtures.student_t`) and `VonMisesFisherMixture` (`tgmm.mixtures.vmf`).
- The von Mises-Fisher plotting helpers `plot_vmf`, `plot_vmf_cosine`, `vmf_angle_density` and `vmf_cap_angle`.
- `GenericMixture` and the `Component` protocol (`tgmm.mixtures.generic`, `tgmm.mixtures.protocol`): the "bring your own distribution" framework, with its
  exponential/normal example.
- The `family` argument of `PositiveUnlabeledMixture` (it had `'gaussian'`, `'student_t'` and `'vmf'`; the model is Gaussian only now, so
  `PositiveUnlabeledMixture(family='gaussian', ...)` becomes `PositiveUnlabeledMixture(...)`).
- The two tutorials on the Student-t and von Mises-Fisher families, the `GenericMixture` section of the noise/missing-values/conditioning tutorial, and
  these classes' API pages; the other tutorials are renumbered and the old URLs redirect.

Code that imports or constructs the removed classes breaks, so the next release should bump the minor version (0.5.0). The shared
`BaseMixture` machinery stays: it underlies `GaussianMixture` and `ConditionalGaussianMixture`.

The **uniform noise component** and the generic noise handling of the metrics are removed as well: noise handling is better done outside the
mixture (for example by fitting on the points that `HDBSCAN` keeps), and the library no longer does it for you.

- `GaussianMixture(noise=..., noise_volume=..., noise_prior=..., noise_init=...)`, the attributes `noise_weight_` and `noise_bounds_`, the method
  `noise_proba`, the extra last column of `predict_proba` and the `-1` that `predict` and `sample` returned for noise. Models saved with `noise=True`
  can no longer be loaded (`load` and `load_state_dict` raise a `ValueError` that says so), because loading them without the component would
  silently change their predictions.
- The `noise_label` argument of `silhouette_score`, `davies_bouldin_index`, `calinski_harabasz_score`, `dunn_index`, `wb_index` and
  `wemmert_gancarski_index` (it dropped the noise rows and rescaled the result by `(n - n_noise) / n`; drop the rows yourself). `dbcv` keeps its
  `noise_label` (default `-1`): counting the noise points in the denominator is part of that index's definition, and `HDBSCAN` output is what it is for.
- The noise-component section of the "Noise, Missing Values and Conditioning" tutorial, whose remaining sections went with the missing-value tutorial (see below), and the
  noise parts of the metrics and sampling tutorials.

**Missing-value EM is removed** (it was added in 0.4.1). Incomplete data is better handled before the mixture sees it, and the feature made every
E-step and M-step carry a second code path.

- `GaussianMixture(missing='em')` and `impute()`: the constructor no longer takes `missing` (passing it raises `TypeError`), and `NaN` in `X` now always raises
  `ValueError` in `fit`, `partial_fit`, `predict`, `score_samples` and the rest. Saved models and state dicts that carry a `missing` entry still load; the entry is ignored.
  Fits on finite data are unchanged, bit for bit.
- The missing-values tutorial (the old 13). The marginal and conditional distributions it also covered stay: `GaussianMixture.marginal`, `condition` and
  `ConditionalGaussianMixture` are documented on their [API page](https://adriansousapoza.github.io/tgmm/api/conditional-gaussian-mixture/); the old tutorial URLs redirect there.
  Fill or drop incomplete rows before fitting (for example with scikit-learn's imputers); a per-entry weight of 0 (`sample_weight` of shape `(n_samples, n_features)`, diagonal
  and spherical covariances) is the way to make a finite but untrusted entry invisible to the fit.

### Changed

- `n_components_history_` of the unbounded Gibbs sampler now counts the *active* tables of every sweep (expected point count above `weight_threshold`, the rule `n_components_` applies, as the docstring
  always said), not every table. With the default `weight_threshold=1` the difference is the tables with a single point; with `weight_threshold=0.05 * n_samples` the history is the number of large tables per sweep.
- `tqdm` is no longer a dependency (nothing used it).
- **Tutorials 10 and 12 are rewritten.** Tutorial 10 (Dirichlet process mixtures) now uses the four default blobs like the other tutorials, explains the model and the sampler, shows how to define the
  prior (what a very restrictive and a very loose prior do), and has one video: 100 sweeps of the sampler from a single cluster, which ends on the best number of clusters, four. With the sampler started from one
  cluster, `weight_threshold` at 5% of the points and the default prior it finds the four blobs. The 10-dimensional, many-cluster comparisons moved out of it. Tutorial 12 (model selection) is a guide to
  which Gaussian mixture to use, with one experiment each for the number of points, the dimension, many components, noise and non-Gaussian data (`scripts/make_assets/make_model_selection_tables.py`).
  The collapsed Gibbs sampler gained a private hook (`GaussianMixture._gibbs_hook`, not API) that records a run without changing it.
- **One way to bound or fix the weights, means and covariances.** `weight_bounds`, `mean_bounds` and `covariance_bounds` each take `(lower, upper)` with `None` for
  a side that stays open, or a dict: `{'lower': lo}`, `{'upper': hi}`, `{'lower': lo, 'upper': hi}` or `{'fixed': value}`. Every entry can be given per component
  (a `(n_components,)` tensor for the weights and the covariance bounds, a `(n_components, n_features)` tensor for the means), so each component has its own box.
  `fixed_weights` is deprecated: use `weight_bounds={'fixed': weights}` (it still works and warns). A fixed covariance bound pins the variances (the eigenvalues
  for `'full'`, so `v * I`); a covariance *matrix* is held with `frozen_covariances`. `covariance_bounds` works for the six classic covariance types and not for
  the 8 GPCM codes whose volume, shape or orientation is shared across components (a clipped covariance would leave that structure).
- `plot_gmm` leaves the "Component 1 ... K" entries out of the legend when the components are not drawn in different colours (unfilled ellipses, or one shared
  `ellipse_colors` colour): they would be K identical swatches. The `[1σ, 2σ, 3σ]` and `Component Mean` entries stay, and filled ellipses keep their entries.

### Fixed

An audit of `ClusteringMetrics` against scikit-learn and independent brute-force implementations (the supervised scores, Silhouette, Davies-Bouldin,
Calinski-Harabasz, WB, Wemmert-Gancarski and Dunn agree to float64 rounding; BIC/AIC/ICL match an independent computation) found:

- `dbcv`: the density sparseness of a cluster was the largest edge of its minimum spanning tree. The index takes the largest *internal* edge, one whose two
  endpoints both have degree >= 2, so a single far-out leaf point cannot dominate; with no internal edge it falls back to the largest edge. DBCV values
  change (for the true partition of the two-moons test data, from -0.05 to +0.48; the old value was too low whenever an outlying point attached as a leaf).
  `dbcv` now reproduces `hdbscan.validity.validity_index` to rounding (30 partitions checked, largest difference 1e-14), including that implementation's
  tie convention for the spanning tree. The mutual-reachability tree has many tied weights, so DBCV is only defined up to the choice of tree (Beer et al.,
  2025, arXiv:2503.00127): the value can differ by several tenths between valid trees and implementations. It also computes in float64 now (the core
  distance overflowed float32 for ~40 features).
- `dunn_index` on float32 data was off by up to 1% (a relative error of 1e-2 on the tutorial data) because `torch.cdist`'s default matrix-product formula loses small
  distances to rounding and the index is a minimum over pairs; it now uses the direct computation (1e-7).
- `metric='cosine'` computed `1 - cos` in the data's dtype, which is rounding noise (even negative) for near-parallel points in float32 and made
  `dunn_index(..., metric='cosine')` wrong by orders of magnitude; it is now computed in float64 and clamped at 0.
- The internal indices (`silhouette_score`, `davies_bouldin_index`, `calinski_harabasz_score`, `wb_index`, `wemmert_gancarski_index`, `dunn_index`) returned
  `nan` when `n_components` named an id that no point carries (for example a mixture component that is never the arg-max, which `evaluate_clustering` hits)
  and failed with an obscure `IndexError` when it was smaller than the number of distinct labels. The clusters are now always the distinct labels, an unused id
  is ignored and too few `n_components` raises a `ValueError`.
- Degenerate inputs follow scikit-learn: every point coincident gives Silhouette 0, Davies-Bouldin 0 and Calinski-Harabasz 1 (they returned `nan`), and two
  coincident centroids no longer make Davies-Bouldin infinite. Wemmert-Gancarski is 0 (not 1) for indistinguishable clusters.
- `evaluate_clustering` ignored metric names it did not know (the tutorial asked for `bic_score` and `aic_score` and silently got nothing); it now raises a
  `ValueError` listing the valid names.

### Fixed (semi-supervised fitting)

- Semi-supervised and positive-unlabeled fits (`fit(X, labels=...)` with `-1` rows, `PositiveUnlabeledMixture`) now start from the labeled rows. Before, the
  unsupervised start (k-means by default) was used as it came, so component `k` was forced to be class `k` wherever its initial mean sat, and a few labels
  could leave the fit *worse* than unsupervised EM: on the four default blobs, 5% labeled rows gave an adjusted Rand index of 0.57 on average over the k-means
  seeds (as low as 0.24) against 0.82 unsupervised. The initial components are now matched to the classes (Hungarian assignment on the labeled rows) and a class
  with one component starts at the mean (and, with more labeled rows than features, the covariance) of its labeled rows; the same fits give 0.81 to 0.82 for
  1%, 5%, 10% and 20% labeled rows. Explicit `init_means`, `init_weights` and `init_covariances` tensors are used as given.

### Changed (documentation)

- Tutorial 7 is now "Metrics, Scores and Distances", in this order: information criteria, unsupervised indices, supervised scores (the confusion matrix and
  classification report first, because the pair-counting scores reuse their vocabulary), and a new section comparing distributions. The scikit-learn comparison
  table moved to the new Appendix A2, Benchmarks Against Other Packages (`notebooks/a2_benchmarks.py`), which checks the Gaussian mixture (log-likelihood, BIC/AIC/ICL, EM from the same start), the
  indices, the scores and the distances against scikit-learn, torchmetrics, hdbscan, POT, GeomLoss, scipy and pomegranate on identical inputs. The docs build needs
  those packages (`docs/requirements.txt`); a missing one leaves its columns empty.
- Metrics: the Simpson, Campello & Stojanovski benchmark is cited as published (2026, *Statistical Analysis and Data Mining*) and described as the paper does:
  Silhouette, Calinski-Harabasz (VRC), WB, Wemmert-Gancarski and DBCV were among the best overall, Dunn 25th of 26 by mean correlation on its Type 1 datasets.
  The Wemmert-Gancarski index is in [0, 1], not [0, infinity); the supervised scores accept any integer label ids (negative or non-contiguous); the NMI normalization conventions (arithmetic, Manning et al.; geometric, Strehl & Ghosh) are stated; the originals of every index (Rousseeuw,
  Davies & Bouldin, Calinski & Harabasz, Zhao & Fränti, Wemmert et al., Dunn, Rand, Hubert & Arabie, Fowlkes & Mallows, ...) are cited in the docstrings and the
  tutorial's references.
- The documentation is now one set of tutorials (marimo notebooks) plus the API reference. The separate user guide and the
  in-browser explainers are gone; their content was merged into the tutorials, and the old URLs redirect.
- Tutorials are reordered and renumbered (12 tutorials and two appendices): 01 Introduction (EM videos; the blob designer is at the end), 02 Covariance types,
  03 Initialization (new), 04 Priors (MAP and NIW, merged), 05 Constraints, frozen components and sample weights (new; right after the priors, because it is
  the other way of telling the fit what you know), 06 Sampling, 07 Metrics and evaluation (the mixtures with 1 to 9 components, then the
  information criteria, the unsupervised indices and the supervised scores), 08 EM variants (CEM, SEM, DAEM, SAEM, online EM and gradient EM, each compared with EM through its
  responsibilities on the 1-D example of the introduction, one video each, and a table of all variants at the end), 09 Supervised, semi-supervised and PU fitting (all on the
  four default blobs: every class is one blob, and the positive class of the PU example is one blob with labels for a fifth of it), 10 Dirichlet process mixtures, 11 HDBSCAN,
  12 Model selection; Appendix A1, k-means++ and k-means (Lloyd), with
  step-by-step videos, and Appendix A2, benchmarks against other packages. The default four-blob dataset lives in `notebooks/tutorial_data.py`;
  every notebook's interactive controls live in a final "Try it yourself" section.
- The PCA plotting tutorial is removed (the plotting API page and the `plot_gmm` docstrings say how to project means and covariances); its old URLs redirect to the plotting API page.
- The Visualization tutorial is gone: the [`plot_gmm` API reference](https://adriansousapoza.github.io/tgmm/api/plotting/) documents every option
  (the docstring was rewritten to match the signature, and has examples). Its old URL redirects there.
- Tutorials that belong together are one notebook each, and the old URLs redirect to them: EM variants (07, which compares CEM, SEM, DAEM, SAEM, online EM and gradient EM
  with EM on the same data), supervised and semi-supervised fitting with positive-unlabeled learning (08), and
  k-means++ seeding with k-means (15).
- Every tutorial page links to an interactive (molab) version of the notebook.
- Tutorial data: the default four-blob dataset is the one the tutorials always showed. An earlier `generate_gmm_data` sampled with
  `Z @ cov`, so the matrices requested then (`1.0*I`, `0.5*I`, `[[2, 0], [0, 0.5]]`, `[[0.2, 0.5], [0.5, 2]]`) really produced
  `covᵀ·cov`; the tutorials now state those matrices explicitly.

## [0.4.3] -- 2026-10-21

Adds fixed values and bounds for `GaussianMixture` parameters. Purely additive: with the new arguments off, fits are bit-identical to 0.4.2.

### Added (constraints)

- `GaussianMixture` can **fix** or **bound** its parameters: `weight_bounds=(lo, hi)`, `fixed_weights`, `mean_bounds=(lo, hi)`,
  `covariance_bounds=(lo, hi)` (variances for `diag`/`spherical`/`tied_diag`/`tied_spherical`, eigenvalues for `full`/`tied_full`),
  `frozen_means` and `frozen_covariances`. The constrained M-step maximises the expected complete-data log-likelihood block by block, each block
  exactly (water-filling for the weights, clipping or coordinate ascent for the means, variance / eigenvalue clipping for the covariances), so the
  log-likelihood stays monotone. Works with every algorithm, `batch_size`, online EM, `sample_weight`, `missing='em'`, `select_model` and
  save / load; `bic` / `aic` discount the fixed parameters; `active_constraints_` reports the binding bounds. With the new arguments off a
  fit is bit-identical to 0.4.2. See "Fixed values and bounds" in the user guide.
- New module `tgmm.constraints` with the block solvers (`water_fill_weights`, `box_qp_coordinate_ascent`, `clip_eigenvalues`).

## [0.4.2] -- 2026-10-21

Patch release for a bug in 0.4.1.

### Fixed

- `GaussianMixture.sample()` raised `ValueError: Unsupported covariance type` for the eight GPCM-only covariance codes (`'VEI'`, `'EVI'`,
  `'VEE'`, `'EVE'`, `'EEV'`, `'VVE'`, `'VEV'`, `'EVV'`): plain sampling, per-component sampling (`component=`) and constrained sampling
  (`std_radius=`, `std_range=`, `confidence=`, ...) only recognised `'full'`, although these codes store dense `(K, d, d)` covariances like
  `'full'`. The documentation already said sampling works unchanged for all 14 codes.

## [0.4.1] -- 2026-10-19

Supersedes 0.4.0. It fixes numerical and correctness bugs found after the 0.4.0 release (Student-t spherical variance,
semi-supervised weights, metrics against scikit-learn, HDBSCAN `cluster_selection_epsilon`, the data generator, packaging,
`tied_spherical` summation order), adds the first v0.5 features (uniform noise component, missing-value EM, marginal /
conditional, frozen components and sample weights, the component protocol and `GenericMixture`), and moves the tutorials to
marimo notebooks. Users of 0.4.0 should upgrade; fits can differ at rounding level, and a few results change (see *Fixed*).

### Added (v0.5 Phase 1.6: documentation and acceptance)

- User-guide page "Noise, Missing Values and Conditioning" (equations for the uniform noise component, missing-value EM,
  marginals/conditionals, frozen components, sample weights and the component protocol) and tutorial
  `19_noise_missing_conditioning` (marimo).
- `tests/test_v05_phase1_acceptance.py`: cross-feature matrix over `em`/`cem`/`sem` and bit-identical-defaults checks for
  `GaussianMixture`, `StudentTMixture` and `VonMisesFisherMixture`.

### Added (v0.5 Phase 1.5: component protocol and `GenericMixture`)

- `tgmm.mixtures.protocol.Component`: a runtime-checkable `typing.Protocol` for a mixture component
  (`log_probability(X)`, `summarize(X, sample_weight)`, `from_summaries()`; optional `sample`, `n_parameters`,
  `frozen`, `reseed`), after the pomegranate 1.x API (credited in the module docstring; tgmm does not import
  pomegranate).
- `tgmm.GenericMixture(components=[...])` (also the v0.4 section 4.4 `GenericMixture`): a `BaseMixture` over
  user-supplied components. Protocol components are updated through `summarize` per row chunk and one
  `from_summaries` per M-step, so `batch_size` works unchanged; `nn.Module` components with `log_prob(X)` get a
  generalised EM step (`_gem_step`, accepted only on improvement), so the log-likelihood stays monotone.
  Supports `em`/`cem`/`sem`, `temperature`, `batch_size`, `frozen_components` (and a component-level `frozen`
  attribute), row `sample_weight`, a noise component with an explicit `noise_volume`, the semi-supervised `labels`
  path, `bic`/`aic`/`icl` and `save`/`load`. Not supported (clear errors): `saem` and online EM (opaque state cannot be
  blended), `n_init > 1` (restarts would start from the same components), `missing='em'`, per-feature weights.
  Design: `docs/superpowers/specs/2026-10-15-v05-component-protocol-design.md`.

### Added (v0.5 Phase 1.4: frozen components and sample weights)

- `frozen_components=(...)` on `GaussianMixture`, `StudentTMixture` and `VonMisesFisherMixture`: the listed
  components keep their *initial* `means_` / `covariances_` (and `dof_` / `kappa_`) for the whole fit while their
  mixing weights (and the noise weight) still update. Priors never shrink them and SEM never re-seeds them. Not
  available for tied covariances, the 8 GPCM codes without a classic name, `dof='shared'`,
  `concentration='shared'` or Gibbs mode (`ValueError`). Persisted by save/load.
- `fit(X, sample_weight=...)` for every family. Shape `(n,)`: row `i` counts `w_i` times (integer weights equal
  duplicating rows, weight 0 equals dropping the row, an all-ones vector is bit-identical to no weights;
  `n_eff = sum w` normalises the mixing weights and MAP priors, and `lower_bound_` is the weighted mean
  log-likelihood). Shape `(n, d)`: per-feature weights for `GaussianMixture` `'diag'`/`'spherical'` and
  `StudentTMixture` `'diag'` (maximum likelihood only); weight 0 on an entry hides that feature for that row.
  Works with `em`/`cem`/`sem`/`saem`, `batch_size`, `n_init`, `warm_start`, `noise` and (row weights)
  `missing='em'`; not with `labels=`, Gibbs mode or online EM. `inertia` is deliberately not added: `step_size`
  is the same control.
  Design: `docs/superpowers/specs/2026-10-15-v05-frozen-sample-weight-design.md`.

### Fixed

- `PositiveUnlabeledMixture(anchor='fixed')` left `weights_` unnormalised (e.g. `[0.60, 1.00]`: the positive block's
  block-local weight was copied back after every M-step), which biased `class_prior_`. The positive block is now
  frozen through `frozen_components`, `weights_` sums to 1 and `class_prior_` follows. `frozen_components` can no
  longer be passed through `PositiveUnlabeledMixture`'s `**family_kwargs`.

### Added (v0.5 Phase 1.1: uniform noise component)

- `noise=True` on `GaussianMixture` (all 14 covariance codes), `StudentTMixture` and `VonMisesFisherMixture`:
  an extra, parameter-free uniform component (Banfield & Raftery, 1993). New arguments `noise_volume`
  (`'bbox'` or a float hypervolume; the sphere's surface area for vMF), `noise_prior` (initial noise weight)
  and `noise_init` (initial noise mask, or `HDBSCAN` labels with `-1` = noise). Responsibilities and
  `predict_proba` gain a last column; `predict` returns `-1` for noise; new `noise_proba(X)`,
  `noise_weight_`, `noise_bounds_`; `sample` draws noise points (index `-1`); `bic`/`aic`/`icl`/`select_model`
  count the extra weight. Works with `em`/`cem`/`sem`/`saem`, `temperature`, `batch_size`, `n_init`,
  `warm_start` and save/load. Not supported (raises): Gibbs mode, `labels=`, online EM/`partial_fit`,
  `weight_concentration_prior`, constrained `sample`. Default fits are bit-identical with `noise=False`.
  Design: `docs/superpowers/specs/2026-10-15-v05-noise-component-design.md`.

### Added (v0.5 Phase 1.2: missing values)

- `missing='em'` on `GaussianMixture` (all six classic covariance types and the 14 GPCM codes) and
  `StudentTMixture`: `NaN` entries of `X` are missing-at-random and EM maximises the likelihood of the observed
  entries (Ghahramani & Jordan, 1994; Hunt & Jorgensen, 2003). Rows are grouped by missingness pattern; the E-step uses
  the observed-block marginal and the M-step statistics the conditional mean/covariance of the missing block, so MAP/NIW
  priors, `batch_size`, `cem`/`sem`/`saem` and `temperature` work unchanged. For `StudentTMixture` the weights use the
  number of observed entries and the degrees of freedom are updated with the exact (textbook) conditional step.
  `predict`, `predict_proba`, `score_samples`, `score`, `bic`/`aic`/`icl` accept incomplete rows; new `impute(X)`
  (posterior-weighted conditional means) and `StudentTMixture.sample_weights` accept them too. Initialisation uses the
  column-mean-imputed data. A warning is raised for more than 1000 distinct patterns.
  Not supported (raises): `noise=True`, Gibbs mode, `labels=`, online EM / `partial_fit`,
  `StudentTMixture(scale_update='ecme')`; rows or columns with no observed entry are rejected at fit time.
  Design: `docs/superpowers/specs/2026-10-15-v05-missing-values-design.md`.
- Behaviour note: with the default `missing='error'`, a `NaN` in `X` now raises `ValueError` (in `fit`, `predict`,
  `score_samples`, ... of every family, including `VonMisesFisherMixture`) instead of silently producing `NaN`
  parameters. Fits on finite data are bit-identical to before, and `missing='em'` on data without `NaN` is identical
  to `'error'`.

### Added (v0.5 Phase 1.3: `marginal` and `condition`)

- `GaussianMixture.marginal(dims)`: the marginal mixture over a subset of coordinates (a new fitted
  `GaussianMixture`; `diag`/`spherical`/`tied_*` keep their type, `full` and the GPCM codes give `full`).
  `GaussianMixture.condition(x_obs, obs_dims)`: Gaussian conditioning component by component, returning the new
  `ConditionalGaussianMixture` with per-sample weights `weights_ (n, K)`, conditional means `means_ (n, K, d_m)`,
  sample-independent conditional covariances `covariances_ (K, d_m, d_m)` and `mean()` (Gaussian mixture
  regression), `log_prob(Y)`, `sample(n_draws)`, `as_gmm(i)`. Works for every covariance type and GPCM code;
  `StudentTMixture.marginal` is exact, `StudentTMixture.condition` raises `NotImplementedError` (the conditional t
  needs a sample-dependent scale and `nu + d_obs` degrees of freedom). Gibbs-mode and `noise=True` models raise.
  Design: `docs/superpowers/specs/2026-10-15-v05-marginal-condition-design.md`.

### Fixed

- `GaussianMixture(covariance_type='tied_spherical')`: the v0.4 sufficient-statistics refactor summed the pooled scatter per
  component first, which differs from tgmm <= 0.3.0 in the last digit; iterated fits (training loops, warm starts) amplified that
  into a different model. The single-reduction order of 0.3.0 is restored for the unchunked path, and fits are bit-identical to
  0.3.0 again (float32 and float64). Other covariance types still differ from 0.3.0 at rounding level; see
  `docs/superpowers/specs/2026-10-19-tied-spherical-summation-order.md`.
- `StudentTMixture(covariance_type='spherical')` divided the scale update by `n_k` instead of `d * n_k`, making the variance
  `d` times too large (also under `missing='em'` and `sample_weight`).
- `GaussianMixture` NIW update for `tied_spherical` added `reg_covar * n * d` instead of `reg_covar * d` to the scale matrix
  (a ~1e-7 relative change).
- Semi-supervised fitting: `weights_` summed to less than 1 when `unlabeled_weight < 1`, and labeled rows whose class-block
  posterior underflowed (below `1e-20`) silently lost their responsibility mass. Weights are renormalised and those rows are
  computed in log space.
- k-means++ / k-means initialisation produced `NaN` for empty clusters and when `k` exceeded the number of distinct points,
  and the empirical covariance init produced `NaN` for singleton clusters (e.g. `GaussianMixture(n_components=25,
  algorithm='sem')` on ~180 points).
- `save` / `load` / `to_dict` / `save_state_dict` / `load_state_dict` of `GaussianMixture`, `StudentTMixture` and
  `VonMisesFisherMixture` now keep `components_per_class`, `unlabeled_weight`, `label_confidence`, `noise_init`, `classes_`
  and `class_of_component_` (and vMF `missing`).
- `generate_gmm_data` sampled `X = Z @ cov`, so a component's actual covariance was `cov.T @ cov` (the square of the
  requested one). It now samples with a Cholesky factor, so `covs` really are the covariances. **Data generated with a given
  `random_state` changes for any `covs` other than the identity**; pass the old effective covariance (`cov.T @ cov`) to
  reproduce earlier data. Tutorials were re-run accordingly.
- `ClusteringMetrics.roc_auc_score` is now the rank-based AUC with average ranks for ties (equal to scikit-learn, independent
  of sample order); this also corrects the `roc_auc` entry of `classification_report`.
- `ClusteringMetrics.confusion_matrix` no longer drops predicted labels that do not occur in `labels_true` (the matrix covers
  the sorted union of labels; new optional `labels=`), and `classification_report` lists predicted-only labels with support 0.
- `ClusteringMetrics.adjusted_mutual_info_score` uses the exact expected mutual information (Vinh, Epps & Bailey 2010) and
  matches scikit-learn; it and `normalized_mutual_info_score` accept `average_method`; new `expected_mutual_information`.
- `ClusteringMetrics.calinski_harabasz_score` computes in float64. Rand, ARI, MI, NMI and Fowlkes-Mallows use a float64
  contingency table with exact entropies, accept non-contiguous labels and follow scikit-learn's edge cases; Fowlkes-Mallows
  returns 0.0 instead of `nan` when no pair agrees.
- `HDBSCAN(cluster_selection_epsilon=...)` was accepted but ignored; it now merges clusters born below the given distance,
  following scikit-learn-contrib/hdbscan. `allow_single_cluster=True` now follows the reference (a root-only result labels only
  points that stayed in the root until a high enough density, and `max_cluster_size` applies to the root); this changes results
  for `allow_single_cluster=True`. `HDBSCAN` no longer raises `IndexError` for fewer points than `min_samples`. Docstring:
  `min_cluster_size` defaults to 10 and `min_samples` counts the point itself (reference `min_samples=k-1`).
- Packaging: `pip install tgmm` now installs everything `import tgmm` needs (scipy, matplotlib, seaborn, tqdm were missing) and
  `python_requires` is `>=3.9`.
- Docstrings: the Student-t and vMF class docstrings no longer claim supervised fitting is Gaussian-only, the ECME note says
  ECM and ECME reach the same fit, and the MAP covariance docstrings describe what the code does.

### Added (HDBSCAN)

- `cluster_selection_method='leaf'` alongside `'eom'` (the default), combinable with `cluster_selection_epsilon`.

### Changed (tutorials are marimo notebooks)

- The 18 tutorials are now [marimo](https://marimo.io) notebooks, `notebooks/NN_name.py` (the only committed form);
  `.ipynb` pages are generated in CI into `docs/notebooks/` (git-ignored) and rendered by `mkdocs-jupyter`, so the
  published URLs are unchanged. Conventions: `notebooks/README.md`; design: `docs/superpowers/specs/2026-10-15-marimo-integration-design.md`.
- `.github/workflows/docs.yml` runs the notebooks as tests on every PR (`pytest -m notebooks`, `TGMM_DOCS_FAST=1`,
  `marimo check`), executes and exports them with CPU PyTorch, builds the site with `mkdocs build --strict` and
  deploys on pushes to `main`. `make docs` reproduces the build locally. `pytest.ini` excludes the notebook tests from
  the default run.
- Every tutorial page gets an "Open in molab" badge (`scripts/postprocess_notebooks.py`).
- The Student-t / von Mises-Fisher tutorial is split into `16_student_t` and `17_von_mises_fisher`; semi-supervised
  fitting is now `18_semi_supervised_pu`.
- `docs/notebooks` is no longer a symlink to `notebooks/`.

### Added (interactive explainers)

- Four in-browser explainer pages (`docs/explainers/`, `mkdocs-marimo` islands running NumPy/SciPy/matplotlib through
  Pyodide): GPCM covariance shapes, EM step by step, deterministic annealing, clustering metrics and model selection.

### Added

- `tgmm.plot_vmf` (circle / sphere view of a `VonMisesFisherMixture`: points, mean
  directions, spherical caps holding a chosen probability mass),
  `tgmm.plot_vmf_cosine` (angle-to-mean histograms vs. the fitted density, any
  dimension), and the helpers `vmf_angle_density` / `vmf_cap_angle`. Tutorial 16
  gains a gallery of vMF distributions and these plots.

### Changed

- Documentation: detailed derivations (E-step, M-step per covariance type,
  MAP/NIW, EM variants, Gibbs sampler, Student-t/vMF, semi-supervised/PU,
  metrics, information criteria) in the user guide; index/README/quickstart
  updated for v0.4.
- Tutorials: all 17 notebooks share one format (title/intro, setup cell,
  summary); `15_gpcm_models.ipynb` is replaced by
  `15_covariance_models.ipynb` (the six classic covariance types, the 14
  GPCM models and how each is estimated); `01_gmm.ipynb` no longer carries the
  covariance-type comparison.
- `mstep_gpcm` (`VEE`): the inner-loop stopping test now evaluates the
  objective at the updated parameters (it previously used a stale inverse).

## [0.4.0] -- 2026-10-14

> Superseded by 0.4.1, which fixes bugs found after this release (see the *Fixed* section there).

### Added (Phase 5: semi-supervised and positive-unlabeled fitting)

- `fit(X, labels=...)` is generalized from `GaussianMixture`-only into
  `BaseMixture`, so `StudentTMixture` and `VonMisesFisherMixture` get it
  too. With every row labeled (no `-1`), behavior is unchanged from
  before for the default `components_per_class=1`; `-1` for an unknown
  label now triggers **semi-supervised EM** instead of requiring every
  row to be labeled.
- `components_per_class` (`int` or `dict`, default `1`): a class can own
  more than one component (MclustDA-style), e.g.
  `components_per_class={0: 2, 1: 1}` for a bimodal class 0. Not
  supported together with a tied covariance type
  (`tied_full`/`tied_diag`/`tied_spherical`) when any block is `> 1`.
- `unlabeled_weight` (default `1.0`) and `label_confidence` (default
  `1.0`): control how strongly unlabeled rows and (possibly noisy)
  labeled rows, respectively, influence a semi-supervised fit.
  `unlabeled_weight=0` recovers a fit using only the labeled rows.
- `predict_class(X)`: class labels (via `classes_`), as opposed to
  `predict(X)`'s raw component indices.
- Semi-supervised fitting (partial labels) supports `algorithm` `'em'`/
  `'cem'` only in this release; `'sem'`/`'saem'`/online EM
  (`step_size` set) raise `NotImplementedError`.
- **Behavior note**: `classes_`/`class_of_component_` are now always
  present and `None` when not applicable, rather than sometimes absent
  (`hasattr(model, 'classes_')` used to be the way to check; now check
  `model.classes_ is None`). This also makes them available on
  `StudentTMixture`/`VonMisesFisherMixture`, which never had a supervised
  fit at all before this release.
- `tgmm.PositiveUnlabeledMixture` (`tgmm/semi_supervised.py`): positive-
  unlabeled (PU) learning (Elkan & Noto, 2008) under the SCAR assumption.
  Models `pi * f_P(x) + (1-pi) * f_N(x)` for `family in ('gaussian',
  'student_t', 'vmf')`, with `anchor` controlling how tightly the positive
  block stays tied to the labeled positives for identifiability:
  `'fixed'` (freeze it after an initial labeled-only fit), `'prior'`
  (default; NIW-blend it toward that fit each M-step, Gaussian-only), or
  `'free'` (no special treatment beyond initialization). Exposes
  `class_prior_`, `predict_proba_positive(X)`, `predict_positive(X,
  threshold=0.5)`, and transparently forwards any other attribute/method
  to the underlying fitted mixture. `n_components_negative=None`
  (unbounded Gibbs sampler for the negative block) is out of scope for
  this release and raises `NotImplementedError`.
- Fixed a real pre-existing bug: `StudentTMixture`/
  `VonMisesFisherMixture`'s `_allocate_parameters` never reset
  `converged_`/`fitted_`/`n_iter_`/`lower_bound_` between `n_init` runs,
  so a converged run's bookkeeping could leak onto a later run that never
  actually converged. `GaussianMixture`'s own `_allocate_parameters`
  already did this reset; the other two families now match it.

### Added (Phase 4: `BaseMixture`, `StudentTMixture`, `VonMisesFisherMixture`)

- New `tgmm.mixtures` package with `BaseMixture`, the shared base class
  every mixture family now builds on: the EM/CEM/SEM/SAEM/online-EM loop,
  `n_init` best-run selection, `predict`/`predict_proba`/`score`/
  `score_samples`/`bic`/`aic`/`icl`, and a generic `sample()` shell, all
  behind a small abstract-method contract
  (`_component_log_prob`/`_compute_stats`/`_m_step_from_stats`/
  `_allocate_parameters`/`_n_parameters`/`_sample_component`).
  `GaussianMixture` is rebased onto `BaseMixture` with **zero behavior
  change**: it keeps its own `fit()` (Gibbs-sampling and supervised-fit
  dispatch), `sample()` (confidence regions, rejection sampling), and
  `save`/`load`/`save_state_dict`/`load_state_dict` exactly as they were,
  overriding `BaseMixture`'s versions where its existing behavior doesn't
  generalize. Verified: the full pre-existing test suite passes unchanged,
  and seeded fits are bit-identical pre/post-rebase across every algorithm
  (EM/CEM/SEM/SAEM/online/DAEM/Aitken/supervised/Gibbs) and covariance
  type tested.
- `tgmm.StudentTMixture`: a robust alternative to `GaussianMixture` (Peel
  & McLachlan, 2000). Each component is a multivariate Student-t with
  mean, scale matrix (`covariances_`), and degrees of freedom (`dof_`,
  `'per_component'`/`'shared'`/a fixed float, found each M-step by
  bisection+Newton on the digamma equation). `covariance_type` supports
  `'full'`/`'diag'`/`'spherical'`/`'tied_full'`; `scale_update='ecm'`
  (default) or `'ecme'`. `sample_weights(X)` returns each point's
  robustness weight at its predicted component, for flagging outliers.
  Verified against `scipy.stats.multivariate_t.logpdf` (~1e-6 agreement),
  parity with `GaussianMixture` at a large fixed `dof`, and real
  robustness gains over `GaussianMixture` under 5% uniform contamination.
- `tgmm.VonMisesFisherMixture`: a mixture of von Mises-Fisher
  distributions (Banerjee, Dhillon, Ghosh & Sra, 2005) for L2-normalized
  (directional) data, e.g. cosine-similarity embeddings. Each component
  has a unit-norm mean direction and a concentration (`kappa_`,
  `'per_component'` or `'shared'`, fit via the Banerjee closed-form
  approximation refined by two Newton steps, Sra 2012). `init_means=
  'kmeans'` runs spherical k-means (cosine similarity) with cosine-
  distance k-means++ seeding. `fit`/`predict`/`predict_proba`/
  `score_samples`/`score`/`partial_fit` all auto-normalize non-unit-norm
  input with a one-time warning. `sample()` uses Wood's (1994) rejection
  sampler. `_log_bessel_iv` (the log Bessel-I term in the normalizing
  constant) verified against `mpmath.besseli` at `d` in
  `{2, 10, 128, 768}`.
- `SufficientStats` gains an optional `aux: dict[str, Tensor]` field for
  family-specific accumulators that don't fit the `nk`/`s1`/`s2` shape
  (used by `StudentTMixture`'s u-weighted sums); fully backward
  compatible -- `GaussianMixture` never sets it, and `__add__`/`scale`
  are no-ops on it when absent.
- New user guide page "Other Mixture Families" and notebook
  `16_student_t.ipynb` / `17_von_mises_fisher.ipynb` (t-mixture vs Gaussian under contamination
  with the outlier-weight map; vMF vs `GaussianMixture(covariance_type=
  'diag')` on simulated 768-d unit-norm embeddings).

### Added (Phase 3: the 14 GPCM covariance models)

- `GaussianMixture(covariance_type=...)` now accepts all 14 Celeux &
  Govaert (1995) GPCM mclust codes (`EII`, `VII`, `EEI`, `VEI`, `EVI`,
  `VVI`, `EEE`, `VEE`, `EVE`, `EEV`, `VVE`, `VEV`, `EVV`, `VVV`,
  case-insensitive), alongside the 6 existing tgmm names (which are
  aliases for `EII`/`VII`/`EEI`/`VVI`/`EEE`/`VVV`). New
  `covariance_type_` attribute always holds the canonical mclust code.
  M-steps for the 8 new codes live in `tgmm.covariance.gpcm.mstep_gpcm`,
  derived from the Celeux & Govaert (1995) equations directly (tgmm is
  MIT; `mclust`/`mixture` are GPL and were not read or ported -- see the
  design doc). 5 of the 8 (`VEI`, `VEE`, `VEV`, `EVE`, `VVE`) are
  iterative, warm-started each EM iteration from the previous iteration's
  decomposition; `EVE`/`VVE` additionally solve a small
  orthogonal-manifold (Stiefel) optimization each inner iteration for the
  shared orientation, since no closed form exists once that orientation
  must jointly serve every component's own differently-shaped scatter.
- `volume_`/`shape_`/`orientation_`: the fitted decomposition
  `Sigma_k = volume_k * orientation_k @ diag(shape_k) @ orientation_k^T`
  for the 8 new codes (`None` for the 6 pre-existing ones).
- `gpcm_tol`/`gpcm_max_iter` constructor args controlling the 5 iterative
  codes' inner-loop stopping rule.
- `select_model`'s default `covariance_types` is now all 14 GPCM codes
  (previously 4 of the 6 pre-existing types) -- the mclust-style
  model-selection workflow the plan describes.
- MAP/NIW priors (`mean_prior`/`covariance_prior`) and Gibbs mode
  (`n_components=None`) both raise `NotImplementedError` for the 8 new
  codes (a conjugate-prior derivation per parameterization, and a
  per-component-factored Gibbs sampler for a covariance that couples
  components, are both out of scope); `weight_concentration_prior` works
  with all 14, since it doesn't depend on the covariance parameterization.

### Added (Phase 2: Stochastic EM, deterministic annealing, SAEM, mini-batch EM)

- `algorithm='sem'` (Stochastic EM, Celeux & Diebolt 1985): samples a hard
  assignment from the responsibilities each iteration instead of taking
  the argmax. Always runs the full `max_iter` sweeps (no pointwise
  convergence; `converged_` is unconditionally `True`, same convention as
  Gibbs mode). New `sem_burn_in`/`sem_estimate` ('best'/'mean', both
  restricted to post-burn-in sweeps) control the final estimate;
  `n_empty_components_` counts component re-seeds (mean -> worst-explained
  point, covariance -> dataset's own covariance for non-tied types).
- `algorithm='saem'` (Stochastic Approximation EM, Delyon, Lavielle &
  Moulines 1999): SEM blended into a running statistics accumulator with a
  decaying step size, so it *does* converge pointwise and `tol` applies.
- `temperature=(beta_0, n_anneal)` (Deterministic Annealing EM, Ueda &
  Nakano 1998): tempers the E-step's joint log-density by a `beta` rising
  geometrically from `beta_0` to `1.0`; convergence checks suspended while
  `beta < 1.0`. Works with `algorithm in ('em', 'cem', 'sem')`. Schedule
  actually used recorded in `annealing_schedule_`.
- `step_size` + existing `batch_size` (Phase 0): mini-batch/online EM for
  `algorithm='em'` (`fit()` shuffles into mini-batches per epoch, blending
  each batch's sufficient statistics into a running accumulator) and
  `partial_fit(X_batch)` for streaming continuation after an initial fit.
- `log_likelihood_history_`: per-iteration/sweep/epoch log-likelihood
  trace, now recorded for every EM-mode algorithm (not just SEM/online EM
  -- extended during this phase so the comparison notebook could plot all
  four algorithms' traces together).
- Gibbs mode (`n_components=None`) now rejects any `algorithm` but `'em'`
  at construction, with a clear error (previously silently ignored, like
  `cem`).

### Added (Phase 1: clustering metrics and model selection)

- `GaussianMixture.icl(X, mode='hard'|'soft')`: Integrated Completed
  Likelihood (Biernacki, Celeux & Govaert, 2000) -- `bic` plus an entropy
  penalty for ambiguous/overlapping-cluster assignments.
- `tgmm.model_selection.select_model(...)` / `ModelSelectionResult`:
  sweeps `GaussianMixture` over a grid of `(n_components, covariance_type)`
  and compares by BIC/AIC/ICL. A combination whose fit raises gets a
  `None`-scored row instead of aborting the sweep. Both exported from
  `tgmm` top-level.
- Three new `ClusteringMetrics` internal (no-ground-truth) indexes that
  ranked at the top of the Simpson, Campello & Stojanovski (2025)
  clustering-validity benchmark: `wb_index` (Zhao & Fränti, 2014),
  `wemmert_gancarski_index`, and `dbcv` (Moulavi et al., 2014).
- `silhouette_score`, `davies_bouldin_index`, `calinski_harabasz_score`,
  `dunn_index`, `wb_index`, `wemmert_gancarski_index` all gained: optional
  `n_components` (inferred from `labels` when omitted; labels no longer
  need to be contiguous or 0-indexed), `metric` (`'euclidean'`,
  `'manhattan'`, `'cosine'`, `'mahalanobis'` via `VI`, and -- for
  `silhouette_score`/`dunn_index` -- `'precomputed'`), and `noise_label`
  (drops those rows, rescales the result by `(n - n_noise) / n`).
  `silhouette_score`/`dunn_index` also gained `chunk_size`-bounded memory.
- `normalized_information_distance` (Vinh, Epps & Bailey, 2010).
- `v_measure_score(labels_true, labels_pred, beta=1.0)`: weighted
  homogeneity/completeness harmonic mean (`beta=1.0` recovers the previous
  unweighted formula exactly).

### Fixed

- `homogeneity_score`/`completeness_score` (and therefore `v_measure_score`,
  which is built from them) had their entropy denominators swapped --
  `homogeneity_score` divided by `H(K)` instead of `H(C)` and vice versa
  for `completeness_score`. Invisible on roughly-balanced same-cardinality
  labels (where `H(C) ~= H(K)`, which is what the only prior test
  exercised) but seriously wrong otherwise: on an asymmetric-cardinality
  check written while fixing this (3 true classes vs. 10 predicted
  clusters), `homogeneity_score` returned 0.64 against sklearn's 0.34, and
  `completeness_score` returned **-0.53** (outside its own [0, 1] range)
  against sklearn's 0.18. Rewritten using `torch.special.xlogy` (and
  `float64` internally) throughout, now within 1e-6 of sklearn across both
  the original symmetric case and the asymmetric one.
- `tgmm.hdbscan.prim_mst` (factored out of `HDBSCAN._build_linkage_tree`
  below) allocated its internal `min_distances` tensor at the default
  dtype regardless of the input distance matrix's dtype, raising
  `RuntimeError` on any float64 input. Latent in `HDBSCAN` before this
  phase (not previously exercised at float64); surfaced immediately by
  `dbcv`'s float64 usage.

### Internal

- `tgmm.hdbscan.prim_mst`: the Prim's-algorithm MST construction inside
  `HDBSCAN._build_linkage_tree` is now a standalone function (same
  algorithm, zero behaviour change there), so `ClusteringMetrics.dbcv` can
  reuse it for its own per-cluster MSTs instead of a second implementation.
- `GaussianMixture.bic`/`aic`'s active-components-only machinery (Gibbs
  mode with pruned slots) is shared with `icl` via a new
  `_active_e_step`/`_is_pruned_gibbs_fit`/`_resp_for_information_criterion`
  split, rather than duplicating the weights/means/covariances swap.

### Added (Phase 0: sufficient-statistics M-step, algorithm switch, memory fixes)

- `tgmm.stats.SufficientStats`: a small accumulator (`nk`, `s1`, `s2`,
  `n_samples`) for the Gaussian mixture M-step, with `__add__` and
  `scale()` for combining/reweighting accumulators across chunks or
  mini-batches. Exported from `tgmm.__init__`.
- `GaussianMixture(..., algorithm='em')`: explicit algorithm selection,
  `'em'` (standard) or `'cem'` (Classification EM). `cem=True` still works
  but is deprecated in favour of `algorithm='cem'` (emits
  `DeprecationWarning`). `algorithm='sem'` is accepted for forward
  compatibility but not runnable yet.
- `GaussianMixture(..., batch_size=None)`: when set, the E-step and
  sufficient-statistics accumulation process `X` in row chunks, bounding
  peak memory to roughly `O(batch_size * n_components * n_features)`
  regardless of `n_samples`. Chunking is exact (not an approximation).
- `GaussianMixture(..., convergence='relative')`: new `'aitken'` option, an
  Aitken-accelerated stopping rule that can detect convergence earlier on
  slowly-crawling fits.

### Fixed

- `GaussianMixture` with `covariance_type='full'` (and the MAP/NIW variants
  of it) no longer materializes an `(n_samples, n_components, n_features,
  n_features)` tensor during the M-step -- replaced with an
  einsum-based second-moment computation. Peak memory for a
  `n_samples=20000, n_components=10, n_features=64` float32 fit dropped
  from ~3.3 GB to well under 2 GB.
- The E-step for `covariance_type='full'` and `'tied_full'` no longer
  triggers an implicit `(n_samples, n_components, n_features,
  n_features)` broadcast inside `torch.cholesky_solve` (PyTorch expands
  mismatched batch shapes to a contiguous copy before solving); samples
  are now passed as right-hand-side columns within each component's
  triangular solve instead of as an independent broadcast batch
  dimension, eliminating the same class of memory blow-up from the E-step
  as well as the M-step.

### Internal

- `GaussianMixture._m_step(X, resp)` is now a thin wrapper over
  `_compute_stats(X, resp, batch_size=self.batch_size)` and
  `_m_step_from_stats(stats)`. All MLE/MAP/NIW covariance update methods
  now read from a `SufficientStats` instance instead of re-deriving
  deviations from `X`/`resp`; see
  `docs/superpowers/specs/2026-10-14-phase0-sufficient-stats-design.md`
  for the derivation showing this is a zero-behaviour-change refactor
  (verified against a pre-refactor fixture at `atol=1e-10`, float64, for
  all six covariance types x {MLE, MAP, NIW}).
- `_fit_single_run` now dispatches the classification step on
  `self.algorithm` rather than `self.cem`.

## [0.3.0] and earlier

Not retroactively documented here -- see git history.
