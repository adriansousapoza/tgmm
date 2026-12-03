"""
DBCV (Moulavi et al. 2014) tests for ClusteringMetrics.dbcv.

The reference implementation below is written independently of
tgmm.metrics.ClusteringMetrics.dbcv (own distance computation via
scipy.spatial.distance.cdist, own degree/internal-node/DSC/DSPC/V/weighting
math) from the algorithmic description of the index.

It deliberately *shares* the MST primitive (tgmm.hdbscan.prim_mst) with the
production implementation rather than using, say,
scipy.sparse.csgraph.minimum_spanning_tree: mutual-reachability distance is
max(core_dist(x), core_dist(y), d(x, y)), and whenever one point's own core
distance dominates several of its edges, those edges all tie at exactly
that value -- which happens routinely, not as a rare edge case. A graph
with tied edge weights can have multiple equally-minimal spanning trees
with different topologies (different internal-vs-leaf node sets), so two
*independently-but-correctly* implemented MST algorithms can legitimately
produce different valid MSTs and therefore different DBCV values on the
exact same ties (Beer et al. 2025, arXiv:2503.00127). Sharing the MST step
isolates the test to what's actually novel in DBCV -- the core-distance,
DSC/DSPC/V, and noise-weighting formulas -- rather than failing on an MST
tie-breaking difference that doesn't indicate either implementation is wrong.

The tie convention itself (each point hangs from the lowest-index tied point already in the tree) is the one of
`hdbscan.validity.validity_index`, so `test_dbcv_matches_the_hdbscan_reference_implementation` checks the whole index
against that package when it is installed.

DSC is the largest weight among the *internal* MST edges, the ones whose two
endpoints both have degree >= 2 (the subgraph induced by the internal nodes);
with no internal edge it is the largest MST edge, as in
`hdbscan.validity.validity_index`.
"""
import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist

from tgmm.hdbscan import prim_mst
from tgmm.metrics import ClusteringMetrics


def dbcv_reference(X: np.ndarray, labels: np.ndarray, noise_label=-1) -> float:
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n, d = X.shape

    mask = labels != noise_label if noise_label is not None else np.ones(n, dtype=bool)
    cluster_ids = np.unique(labels[mask])

    info = {}
    for cid in cluster_ids:
        idx = np.where(labels == cid)[0]
        Xc = X[idx]
        nc = len(idx)
        if nc < 2:
            info[cid] = dict(nc=nc)
            continue

        D = cdist(Xc, Xc)
        D_safe = D.copy()
        np.fill_diagonal(D_safe, np.inf)
        D_safe = np.clip(D_safe, 1e-12, None)

        mean_inv_pow = (D_safe ** (-d)).sum(axis=1) / (nc - 1)
        core = mean_inv_pow ** (-1.0 / d)

        mreach = np.maximum(np.maximum(core[:, None], core[None, :]), D)
        np.fill_diagonal(mreach, 0.0)

        mst_edges = prim_mst(torch.tensor(mreach, dtype=torch.float64)).copy()
        # tie convention of hdbscan.validity: each point hangs from the lowest-index tied point already in the tree
        in_tree = np.zeros(nc, dtype=bool)
        in_tree[int(mst_edges[0, 0])] = True
        for e in range(len(mst_edges)):
            child = int(mst_edges[e, 1])
            mst_edges[e, 0] = np.where(in_tree & np.isclose(mreach[child], mst_edges[e, 2]))[0][0]
            in_tree[child] = True
        u, v = mst_edges[:, 0].astype(int), mst_edges[:, 1].astype(int)
        weights = mst_edges[:, 2]

        degree = np.zeros(nc)
        for a, b in zip(u, v):
            degree[a] += 1
            degree[b] += 1
        internal = degree >= 2
        internal_edge = internal[u] & internal[v]
        dsc = weights[internal_edge].max() if internal_edge.any() else weights.max()
        if not internal.any():
            internal = np.ones(nc, dtype=bool)

        info[cid] = dict(nc=nc, Xc=Xc, core=core, internal=internal, dsc=dsc)

    total = 0.0
    for cid in cluster_ids:
        ii = info[cid]
        if ii['nc'] < 2:
            continue

        min_dspc = np.inf
        Xi = ii['Xc'][ii['internal']]
        ci = ii['core'][ii['internal']]
        for oid in cluster_ids:
            if oid == cid:
                continue
            jj = info[oid]
            if jj['nc'] < 2:
                continue
            Xj = jj['Xc'][jj['internal']]
            cj = jj['core'][jj['internal']]
            Dc = cdist(Xi, Xj)
            mreach_cross = np.maximum(np.maximum(ci[:, None], cj[None, :]), Dc)
            min_dspc = min(min_dspc, mreach_cross.min())

        dsc_i = ii['dsc']
        if min_dspc == np.inf:
            v = 0.0
        else:
            denom = max(min_dspc, dsc_i)
            v = (min_dspc - dsc_i) / denom if denom > 0 else 0.0

        total += (ii['nc'] / n) * v

    return total


def _make_blobs(seed, n_per=40, d=3, n_clusters=3, spread=1.0, center_scale=6.0):
    rng = np.random.RandomState(seed)
    chunks = []
    labels = []
    for k in range(n_clusters):
        center = rng.uniform(-center_scale, center_scale, size=d)
        chunks.append(rng.randn(n_per, d) * spread + center)
        labels.append(np.full(n_per, k))
    return np.concatenate(chunks, axis=0), np.concatenate(labels)


SEEDS = [0, 1, 2, 3, 4]


@pytest.mark.parametrize("seed", SEEDS)
def test_dbcv_matches_numpy_reference(seed):
    X, labels = _make_blobs(seed)
    ref = dbcv_reference(X, labels, noise_label=None)
    got = ClusteringMetrics.dbcv(
        torch.tensor(X, dtype=torch.float64), torch.tensor(labels), noise_label=None
    )
    assert got == pytest.approx(ref, abs=1e-8)


def test_dbcv_matches_reference_with_noise():
    X, labels = _make_blobs(seed=7, n_per=30)
    rng = np.random.RandomState(7)
    noise_mask = rng.rand(len(labels)) < 0.1
    labels = labels.copy()
    labels[noise_mask] = -1

    ref = dbcv_reference(X, labels, noise_label=-1)
    got = ClusteringMetrics.dbcv(torch.tensor(X, dtype=torch.float64), torch.tensor(labels), noise_label=-1)
    assert got == pytest.approx(ref, abs=1e-8)


def test_dbcv_range():
    X, labels = _make_blobs(seed=2)
    value = ClusteringMetrics.dbcv(
        torch.tensor(X, dtype=torch.float64), torch.tensor(labels), noise_label=None
    )
    assert -1.0 - 1e-8 <= value <= 1.0 + 1e-8


def test_dbcv_prefers_correct_2moons_partition_over_kmeans():
    pytest.importorskip("sklearn")
    from sklearn.cluster import KMeans
    from sklearn.datasets import make_moons

    X_np, y_true = make_moons(n_samples=300, noise=0.07, random_state=0)
    X = torch.tensor(X_np, dtype=torch.float64)

    kmeans_labels = torch.tensor(
        KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X_np)
    )
    true_labels = torch.tensor(y_true)

    dbcv_true = ClusteringMetrics.dbcv(X, true_labels, noise_label=None)
    dbcv_kmeans = ClusteringMetrics.dbcv(X, kmeans_labels, noise_label=None)
    assert dbcv_true > dbcv_kmeans


def test_dbcv_float32_high_dimension_is_finite_and_matches_float64():
    # d(x, y)^-d overflows float32 for ~40 features; dbcv computes in float64.
    X, labels = _make_blobs(seed=3, n_per=30, d=40, spread=1.0, center_scale=3.0)
    f32 = ClusteringMetrics.dbcv(torch.tensor(X, dtype=torch.float32), torch.tensor(labels), noise_label=None)
    f64 = ClusteringMetrics.dbcv(torch.tensor(X, dtype=torch.float64), torch.tensor(labels), noise_label=None)
    assert np.isfinite(f32)
    assert f32 == pytest.approx(f64, abs=1e-4)


def test_dbcv_density_sparseness_ignores_a_far_leaf_point():
    # One far-out point attached to a cluster is a leaf of its MST, so it must not dominate the cluster's sparseness
    # the way it would if DSC were the largest of *all* MST edges.
    rng = np.random.RandomState(5)
    a = rng.randn(60, 2)
    b = rng.randn(60, 2) + np.array([12.0, 0.0])
    X = np.concatenate([a, b])
    labels = np.array([0] * 60 + [1] * 60)
    clean = ClusteringMetrics.dbcv(torch.tensor(X), torch.tensor(labels), noise_label=None)
    X_out = np.concatenate([X, np.array([[0.0, 9.0]])])
    out = ClusteringMetrics.dbcv(torch.tensor(X_out), torch.tensor(np.append(labels, 0)), noise_label=None)
    assert out > clean - 0.1


def test_dbcv_matches_the_hdbscan_reference_implementation():
    # hdbscan is only a test-time oracle (it is not a dependency of tgmm)
    validity = pytest.importorskip("hdbscan.validity")
    validity_index = validity.validity_index
    from sklearn.cluster import KMeans
    from sklearn.datasets import make_blobs, make_moons

    cases = []
    for seed in range(4):
        X, y = make_blobs(n_samples=200, centers=3 + seed % 2, n_features=2 + 3 * (seed % 2), cluster_std=1.0 + 0.5 * seed, random_state=seed)
        cases += [(X, y), (X, KMeans(3, n_init=2, random_state=0).fit_predict(X))]
    X, y = make_moons(300, noise=0.07, random_state=1)
    noisy = y.copy()
    noisy[np.random.RandomState(0).rand(300) < 0.1] = -1
    cases += [(X, y), (X, noisy)]
    for X, y in cases:
        got = ClusteringMetrics.dbcv(torch.tensor(X), torch.tensor(y))
        assert got == pytest.approx(validity_index(X.astype(float), y), abs=1e-9)
