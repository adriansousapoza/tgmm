"""The numbers behind the tables and figures of tutorial 12 (notebooks/assets/model_selection_tables.json).

    python scripts/make_assets/make_model_selection_tables.py        # from the repository root; or: make assets

Tutorial 12 asks which Gaussian mixture to use. Every answer in it is a small experiment, and the slow ones are run here, in parallel (one
thread per process), so that the published tutorial, which is built with the reduced ``TGMM_DOCS_FAST`` budgets, shows the same full-budget
numbers in every build. The experiments:

* ``samples``: the four default blobs with 40, 100, 300, 1000 and 3000 points (same proportions), 20 seeds each; the K that BIC, AIC and ICL choose
  among 1..8 full-covariance components, and the ARI of the BIC choice.
* ``dimension``: four clusters in 2 to 40 dimensions with 300 training points, 10 seeds each; full, tied, diagonal and spherical covariances
  (and full covariances with an inverse-Wishart prior) with K = 4 known; held-out log-likelihood per point.
* ``many``: 5, 10 and 20 clusters in 10 dimensions, 1000 points, well separated and overlapping (the settings of the old Dirichlet-process
  tutorial), 3 seeds each; BIC, AIC and ICL over K = 1..30 with full covariances, BIC over K and the covariance type (full, diagonal, spherical), and the Dirichlet-process
  sampler (truncated and unbounded).
* ``noise``: four well-separated blobs (1000 points) plus 0 to 400 uniform background points, 5 seeds each; BIC and ICL, with and without removing the
  points that HDBSCAN calls noise first.
* ``shapes``: two moons, two rings and four heavy-tailed blobs, 5 seeds each; BIC, ICL and HDBSCAN.

Everything is float64 on the CPU. Run time: a few minutes on a machine with 20 cores.
"""
import concurrent.futures as cf
import json
import multiprocessing as mp
import pathlib
import sys
import time
import warnings

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebooks"))  # tutorial_data
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # adjusted_rand

from adjusted_rand import adjusted_rand  # noqa: E402
from tgmm import HDBSCAN, GaussianMixture, generate_gmm_data, select_model  # noqa: E402
from tutorial_data import CENTERS, COVS, N_SAMPLES  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
OUT = ROOT / "notebooks" / "assets" / "model_selection_tables.json"

SAMPLE_SIZES = (40, 100, 300, 1000, 3000)
SAMPLE_SEEDS = range(20)
DIMENSIONS = (2, 5, 10, 20, 40)
DIM_SEEDS = range(10)
DIM_TRAIN, DIM_TEST, DIM_K = 300, 2000, 4
MANY_K = (5, 10, 20)
MANY_SPREADS = {"separated": 8.0, "overlapping": 4.0}
MANY_D, MANY_N, MANY_SEEDS, MANY_KMAX = 10, 1000, range(3), 30
DP_SWEEPS = 50
NOISE_COUNTS = (0, 50, 100, 200, 400)
NOISE_SEEDS = range(5)
SHAPE_SEEDS = range(5)


def fit_sweep(X, ks, covariance_types=("full",), n_init=2, seed=0, **kw):
    """``select_model`` over ``ks``: the K chosen by each criterion and the fitted models."""
    res = select_model(X, n_components=ks, covariance_types=covariance_types, n_init=n_init, random_state=seed, device="cpu", **kw)
    rows = [r for r in res.table if r["bic"] is not None]
    chosen = {c: min(rows, key=lambda r: r[c]) for c in ("bic", "aic", "icl")}
    return res, chosen


def ari_of(model, X, labels):
    return adjusted_rand(np.asarray(labels), model.predict(X).numpy())


# ---------------------------------------------------------------------------------------------------------------------------------
# data generators
# ---------------------------------------------------------------------------------------------------------------------------------
def four_blobs(n, seed):
    sizes = [max(2, int(round(n * s / sum(N_SAMPLES)))) for s in N_SAMPLES]
    X, y = generate_gmm_data([c.copy() for c in CENTERS], [c.copy() for c in COVS], sizes, device="cpu", random_state=seed)
    return X.double(), y.numpy()


def clusters_in_d(d, k, n, seed, centre_scale=1.5, mix=0.45):
    """``k`` Gaussian clusters in ``d`` dimensions: centres ``centre_scale * N(0, I)`` (so the separation relative to the cluster radius does not
    change with ``d``) and full covariances ``A A^T`` with ``A = I + mix * N(0, I) / sqrt(d)`` (moderately correlated)."""
    rng = np.random.RandomState(seed)
    centres = centre_scale * rng.randn(k, d)
    covs = []
    for _ in range(k):
        A = np.eye(d) + mix * rng.randn(d, d) / np.sqrt(d)
        covs.append(A @ A.T)
    X, y = generate_gmm_data(list(centres), covs, [n // k] * k, device="cpu", random_state=seed)
    return X.double(), y.numpy()


def separated_blobs(n, seed):
    """Four well-separated blobs of standard deviation 0.7 to 1.0 at the corners of a square of side 8: the noise experiment's clean data."""
    centres = [np.array(c, dtype=float) for c in ((-4, -4), (4, -4), (-4, 4), (4, 4))]
    covs = [s * np.eye(2) for s in (1.0, 0.6, 0.8, 0.5)]
    X, y = generate_gmm_data(centres, covs, [n // 4] * 4, device="cpu", random_state=seed)
    return X.double(), y.numpy()


def many_clusters(k, spread, seed, d=MANY_D, n=MANY_N):
    rng = np.random.RandomState(seed)
    centres = [rng.randn(d) * spread for _ in range(k)]
    X, y = generate_gmm_data(centres, [np.eye(d)] * k, [n // k] * k, device="cpu", random_state=seed)
    return X.double(), y.numpy()


def moons(n, seed, noise=0.08):
    rng = np.random.RandomState(seed)
    t = rng.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]
    b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([a, b]) + noise * rng.randn(2 * (n // 2), 2)
    return torch.tensor(X), np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)


def rings(n, seed, noise=0.08):
    rng = np.random.RandomState(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    r = np.where(np.arange(n) < n // 2, 1.0, 2.5)
    X = np.c_[r * np.cos(t), r * np.sin(t)] + noise * rng.randn(n, 2)
    return torch.tensor(X), (np.arange(n) >= n // 2).astype(int)


def heavy_tailed(n, seed, df=3):
    rng = np.random.RandomState(seed)
    sizes = [int(round(n * s / sum(N_SAMPLES))) for s in N_SAMPLES]
    parts, labels = [], []
    for k, (c, S, m) in enumerate(zip(CENTERS, COVS, sizes)):
        z = rng.standard_t(df, size=(m, 2)) / np.sqrt(df / (df - 2))  # unit variance
        parts.append(c + z @ np.linalg.cholesky(S).T)
        labels += [k] * m
    return torch.tensor(np.vstack(parts)), np.array(labels)


# ---------------------------------------------------------------------------------------------------------------------------------
# the experiments (each returns a small dict; they run in worker processes)
# ---------------------------------------------------------------------------------------------------------------------------------
def run_samples(n, seed):
    X, y = four_blobs(n, seed)
    res, chosen = fit_sweep(X, range(1, 9), seed=0)
    return dict(exp="samples", n=n, seed=seed, **{f"k_{c}": chosen[c]["n_components"] for c in chosen}, ari_bic=ari_of(res.best_, X, y))


def run_dimension(d, seed):
    Xall, yall = clusters_in_d(d, DIM_K, DIM_TRAIN + DIM_TEST, seed)
    rng = np.random.RandomState(seed + 1000)
    perm = rng.permutation(len(Xall))
    train, test = perm[:DIM_TRAIN], perm[DIM_TRAIN:DIM_TRAIN + DIM_TEST]
    X, y, Xt = Xall[train], yall[train], Xall[test]
    out = dict(exp="dimension", d=d, seed=seed, models={})
    nu0 = d + 2.0
    specs = {"full": dict(covariance_type="full"), "tied_full": dict(covariance_type="tied_full"), "diag": dict(covariance_type="diag"),
             "spherical": dict(covariance_type="spherical"),
             "full + prior": dict(covariance_type="full", n_features=d, covariance_prior=torch.eye(d).expand(DIM_K, d, d).contiguous() * nu0, degrees_of_freedom_prior=nu0)}
    for name, kw in specs.items():
        try:
            m = GaussianMixture(n_components=DIM_K, n_init=2, random_state=0, device="cpu", max_iter=200, **kw).fit(X)
            out["models"][name] = dict(test_ll=float(m.score(Xt)), train_ll=float(m.score(X)), bic=float(m.bic(X)), ari=ari_of(m, X, y), n_parameters=int(m._n_parameters()))
        except Exception as exc:  # a singular covariance at d = 40
            out["models"][name] = dict(error=str(exc)[:80])
    return out


def dp_fit(X, y, prior_k, **kw):
    start = time.time()
    prior = GaussianMixture.suggest_priors(X, n_components=prior_k, random_state=0)
    m = GaussianMixture(n_components=None, alpha=1.0, max_iter=DP_SWEEPS, burn_in=(DP_SWEEPS * 3) // 10, random_state=0, device="cpu", mean_prior=prior[0],
                        mean_precision_prior=prior[1], covariance_prior=prior[2], degrees_of_freedom_prior=prior[3], **kw).fit(X)
    sizes = np.bincount(m.predict(X).numpy())
    return dict(k=int(m.n_components_), ari=ari_of(m, X, y), seconds=time.time() - start, groups=int((sizes >= 0.01 * len(X)).sum()))


def run_many(k_true, regime, seed):
    X, y = many_clusters(k_true, MANY_SPREADS[regime], seed)
    start = time.time()
    res, chosen = fit_sweep(X, range(1, MANY_KMAX + 1), seed=0)
    sweep_seconds = time.time() - start
    out = dict(exp="many", k_true=k_true, regime=regime, seed=seed, sweep_seconds=sweep_seconds)
    for c in ("bic", "aic", "icl"):
        out[c] = dict(k=chosen[c]["n_components"], ari=ari_of(res.models_[(chosen[c]["n_components"], "full")], X, y))
    start = time.time()
    res3, chosen3 = fit_sweep(X, range(1, MANY_KMAX + 1), covariance_types=("full", "diag", "spherical"), seed=0)  # the covariance type is chosen as well
    k3, t3 = chosen3["bic"]["n_components"], chosen3["bic"]["covariance_type"]
    out["bic_types"] = dict(k=k3, covariance_type=t3, ari=ari_of(res3.models_[(k3, t3)], X, y), seconds=time.time() - start)
    out["dp_truncated"] = dp_fit(X, y, 10, max_components=MANY_KMAX)
    out["dp_unbounded"] = dp_fit(X, y, 10, max_components=None, init_k=MANY_KMAX)
    return out


def run_noise(count, seed):
    Xc, y = separated_blobs(1000, seed)
    rng = np.random.RandomState(seed + 500)
    lo, hi = Xc.min(0).values.numpy(), Xc.max(0).values.numpy()
    pad = 0.1 * (hi - lo)
    noise = torch.tensor(rng.uniform(lo - pad, hi + pad, size=(count, 2)))
    X = torch.cat([Xc, noise])
    clean = np.arange(len(X)) < len(Xc)
    out = dict(exp="noise", count=count, seed=seed)
    res, chosen = fit_sweep(X, range(1, 11), seed=0)
    out["plain"] = dict(k_bic=chosen["bic"]["n_components"], k_icl=chosen["icl"]["n_components"], ari=adjusted_rand(y, res.best_.predict(X).numpy()[clean]))
    labels = HDBSCAN(min_cluster_size=40, min_samples=10, device="cpu").fit_predict(X).numpy()
    keep = labels >= 0
    kept_clean = keep & clean
    res2, chosen2 = fit_sweep(X[torch.tensor(keep)], range(1, 11), seed=0)
    pred = res2.best_.predict(X[torch.tensor(kept_clean)]).numpy()
    out["filtered"] = dict(k_bic=chosen2["bic"]["n_components"], k_icl=chosen2["icl"]["n_components"], ari=adjusted_rand(y[kept_clean[:len(y)]], pred),
                           noise_removed=float((~keep[~clean]).mean()) if count else None, clean_removed=float((~keep[clean]).mean()))
    return out


def run_shapes(name, seed):
    make = {"moons": lambda s: moons(1000, s), "rings": lambda s: rings(1000, s), "heavy-tailed blobs": lambda s: heavy_tailed(1000, s)}[name]
    X, y = make(seed)
    k_true = len(set(y.tolist()))
    res, chosen = fit_sweep(X, range(1, 13), seed=0)
    truth = GaussianMixture(n_components=k_true, n_init=3, random_state=0, device="cpu").fit(X)
    labels = HDBSCAN(min_cluster_size=40, min_samples=10, device="cpu").fit_predict(X).numpy()
    return dict(exp="shapes", name=name, seed=seed, k_true=k_true, k_bic=chosen["bic"]["n_components"], k_icl=chosen["icl"]["n_components"],
                ari_bic=ari_of(res.best_, X, y), ari_true_k=ari_of(truth, X, y), ari_hdbscan=adjusted_rand(y, labels), hdbscan_clusters=int(len(set(labels.tolist()) - {-1})),
                hdbscan_noise=float((labels < 0).mean()))


def task(spec):
    torch.set_num_threads(1)
    fn, args = spec
    return {"samples": run_samples, "dimension": run_dimension, "many": run_many, "noise": run_noise, "shapes": run_shapes}[fn](*args)


def main():
    specs = ([("many", (k, regime, s)) for k in MANY_K for regime in MANY_SPREADS for s in MANY_SEEDS]  # the slow ones first
             + [("samples", (n, s)) for n in SAMPLE_SIZES for s in SAMPLE_SEEDS]
             + [("dimension", (d, s)) for d in DIMENSIONS for s in DIM_SEEDS]
             + [("noise", (c, s)) for c in NOISE_COUNTS for s in NOISE_SEEDS]
             + [("shapes", (name, s)) for name in ("moons", "rings", "heavy-tailed blobs") for s in SHAPE_SEEDS])
    start = time.time()
    results = []
    with cf.ProcessPoolExecutor(max_workers=min(20, len(specs)), mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(task, s) for s in specs]
        for i, f in enumerate(cf.as_completed(futures), 1):
            results.append(f.result())
            if i % 20 == 0 or i == len(specs):
                print(f"{i}/{len(specs)} done after {time.time() - start:.0f} s", flush=True)
    results.sort(key=lambda r: (r["exp"], str(r.get("n", r.get("d", r.get("k_true", r.get("count", r.get("name", "")))))).zfill(8), str(r.get("regime", "")), r.get("seed", 0)))  # completion order is not stable
    meta = dict(sample_sizes=SAMPLE_SIZES, sample_seeds=len(SAMPLE_SEEDS), dimensions=DIMENSIONS, dim_seeds=len(DIM_SEEDS), dim_train=DIM_TRAIN, dim_test=DIM_TEST,
                many=dict(k=MANY_K, spreads=MANY_SPREADS, d=MANY_D, n=MANY_N, seeds=len(MANY_SEEDS), kmax=MANY_KMAX, dp_sweeps=DP_SWEEPS),
                noise_counts=NOISE_COUNTS, noise_seeds=len(NOISE_SEEDS), shape_seeds=len(SHAPE_SEEDS), seconds=time.time() - start)
    OUT.write_text(json.dumps(dict(meta=meta, results=results), indent=1, default=float))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
