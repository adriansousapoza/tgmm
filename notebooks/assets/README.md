# Pre-rendered assets of the tutorials

The tutorials only **load** the videos in this folder; they never render them. A simulation that animates dozens of EM or k-means
iterations takes minutes, so the code that produces each video lives in `scripts/make_assets/` and the finished files are committed here.

For every asset `<name>` there are up to three files:

| File | What it is |
| --- | --- |
| `<name>.mp4` | the video: H.264, yuv420p, 4 frames per second, `+faststart` (plays in every browser; no autoplay, the reader can play, pause and scrub) |
| `<name>.jpg` | the poster frame (the first frame), shown before the video is played |
| `<name>.json` | the numbers the notebook quotes in its prose (iterations, log-likelihoods, ...), so the text always matches the video |

| Asset | Used by | Rendered by |
| --- | --- | --- |
| `em_1d` | `01_introduction`: EM on a 1-D mixture from a bad start | `scripts/make_assets/make_em_videos.py` |
| `em_2d` | `01_introduction`: EM on the four default blobs, started with all components around (0, 0) | `scripts/make_assets/make_em_videos.py` |
| `em_vs_cem`, `em_vs_sem`, `em_vs_daem`, `em_vs_saem`, `em_vs_gradient` | `08_cem_stochastic_em`: EM (top row) and one variant (bottom row) on the 1-D example of `01_introduction`, from the same bad start (CEM and gradient EM, which fail from it, start from k-means), with the responsibilities each feeds its M-step and both log-likelihoods | `scripts/make_assets/make_variants_1d_videos.py` |
| `variants_tables` (json only) | `08_cem_stochastic_em`: the numbers of its tables (SEM seeds, DAEM temperatures, SAEM step sizes, gradient-EM optimisers, online EM, stopping rules, all variants from two starts), precomputed because the docs are built with the reduced `TGMM_DOCS_FAST` budgets | `scripts/make_assets/make_variants_tables.py` |
| `dpgmm_sweeps` | `10_dpgmm`: 100 sweeps of the unbounded Gibbs sampler on the four blobs, started from one cluster with the default prior: the clusters, the number of clusters per sweep and the share of the sweeps with each number of clusters (the highest bar is the best number of clusters) | `scripts/make_assets/make_dpgmm_videos.py` |
| `dpgmm_runs` (json only) | `10_dpgmm`: the runs behind its tables and figures (different starts, concentration parameters, seeds, and very restrictive and very loose priors), precomputed because a sweep takes about a second | `scripts/make_assets/make_dpgmm_videos.py` |
| `model_selection_tables` (json only) | `12_model_selection`: the experiments of its sections 2 to 6 (number of points, dimension, many components, noise, non-Gaussian data; BIC, AIC, ICL, covariance types, the Dirichlet-process sampler, HDBSCAN), precomputed because the docs are built with the reduced `TGMM_DOCS_FAST` budgets | `scripts/make_assets/make_model_selection_tables.py` |
| `kmeans_pp` | `a1_kmeans`: k-means++ seeding step by step | `scripts/make_assets/make_seeding_videos.py` |
| `kmeans` | `a1_kmeans`: Lloyd's algorithm iteration by iteration | `scripts/make_assets/make_seeding_videos.py` |

## How a notebook loads them

Each notebook has a small hidden cell (`show_video(name)`, `asset_info(name)`) that reads `notebooks/assets/<name>.mp4`, `.jpg` and `.json`
next to the notebook and embeds the video in the page as a `<video controls>` (base64, so the exported docs page is self-contained). If the files
are not next to the notebook (for example a hosted copy of a single notebook), it falls back to the same names under
`https://raw.githubusercontent.com/adriansousapoza/tgmm/main/notebooks/assets/`.

## Regenerating

After changing a script in `scripts/make_assets/` (or the data it uses, `notebooks/tutorial_data.py`), render the videos again and commit the result:

```bash
pip install -r scripts/make_assets/requirements.txt   # numpy, matplotlib, scipy, pillow, imageio-ffmpeg (a pip-bundled ffmpeg)
make assets                                           # or: python scripts/make_assets/make_em_videos.py, make_variants_1d_videos.py, make_variants_tables.py, make_seeding_videos.py, make_dpgmm_videos.py, make_model_selection_tables.py
```

This takes a few minutes. The scripts are deterministic (fixed seeds), so running them twice gives the same videos. Nothing in the docs build
re-renders them: if a script changes and the assets are not regenerated, the page shows the old video.
