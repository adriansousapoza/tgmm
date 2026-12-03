"""Oracle tests (scikit-learn) for the metrics bug fixes: ROC-AUC with ties, confusion_matrix with
predicted-only labels, exact AMI, float32 Calinski-Harabasz, plus a randomized sweep of every metric
that has a scikit-learn counterpart."""
import numpy as np
import pytest
import torch
import sklearn.metrics as skm

from tgmm.metrics import ClusteringMetrics as CM
from tgmm.metrics import ClusteringMetrics  # noqa: F401  (the name used by the label-handling tests below)


def _t(a, dtype=torch.long):
    return torch.as_tensor(np.asarray(a), dtype=dtype)


# ---------------------------------------------------------------- ROC AUC
@pytest.mark.parametrize("seed", range(5))
def test_roc_auc_continuous_scores_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 300)
    s = rng.normal(size=300) + y
    assert CM.roc_auc_score(_t(y, torch.float64), _t(s, torch.float64)) == pytest.approx(skm.roc_auc_score(y, s), abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_roc_auc_hard_predictions_ties(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(400) < 0.3).astype(int)
    pred = np.where(rng.random(400) < 0.8, y, 1 - y)  # hard 0/1 predictions, many ties
    expected = skm.roc_auc_score(y, pred)
    assert CM.roc_auc_score(_t(y, torch.float32), _t(pred, torch.float32)) == pytest.approx(expected, abs=1e-12)
    # independent of the order the samples come in (ties must not depend on sort order)
    perm = rng.permutation(400)
    assert CM.roc_auc_score(_t(y[perm], torch.float32), _t(pred[perm], torch.float32)) == pytest.approx(expected, abs=1e-12)


def test_roc_auc_integer_and_heavy_ties_and_imbalance():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.02).astype(int)
    s = rng.integers(0, 4, 1000)
    assert CM.roc_auc_score(_t(y), _t(s)) == pytest.approx(skm.roc_auc_score(y, s), abs=1e-12)


def test_roc_auc_degenerate_single_class_keeps_documented_value():
    assert CM.roc_auc_score(torch.ones(5), torch.rand(5)) == 1.0
    assert CM.roc_auc_score(torch.zeros(5), torch.rand(5)) == 1.0


def test_classification_report_roc_auc_is_hard_label_auc():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 300)
    pred = np.where(rng.random(300) < 0.7, y, rng.integers(0, 3, 300))
    rep = CM.classification_report(_t(y), _t(pred))
    for c in range(3):
        assert rep[c]["roc_auc"] == pytest.approx(skm.roc_auc_score(y == c, pred == c), abs=1e-12)


# ------------------------------------------------------- confusion matrix
def test_confusion_matrix_matches_sklearn_when_pred_subset_of_true():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 200)
    p = rng.integers(0, 3, 200)
    np.testing.assert_array_equal(CM.confusion_matrix(_t(y), _t(p)).numpy(), skm.confusion_matrix(y, p, labels=np.arange(4)))


def test_confusion_matrix_keeps_predicted_only_labels():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0, 2, 1, 2, 1])  # label 2 is never a true label
    cm = CM.confusion_matrix(_t(y), _t(p)).numpy()
    np.testing.assert_array_equal(cm, skm.confusion_matrix(y, p))  # union {0,1,2}, sorted
    assert cm.sum() == 5  # nothing silently dropped


def test_confusion_matrix_labels_argument():
    y = np.array([3, 3, 7, 7]); p = np.array([3, 7, 7, 7])
    cm = CM.confusion_matrix(_t(y), _t(p), labels=[7, 3]).numpy()
    np.testing.assert_array_equal(cm, skm.confusion_matrix(y, p, labels=[7, 3]))


def test_classification_report_lists_predicted_only_label_with_zero_support():
    y = np.array([0, 0, 1, 1]); p = np.array([0, 2, 1, 2])
    rep = CM.classification_report(_t(y), _t(p))
    assert set(rep) == {0, 1, 2}
    assert rep[2]["support"] == 0 and rep[2]["precision"] == 0.0 and rep[2]["recall"] == 0.0


# ------------------------------------------------------------------- AMI
def _labels(seed, n, kt, kp):
    rng = np.random.default_rng(seed)
    return rng.integers(0, kt, n), rng.integers(0, kp, n)


@pytest.mark.parametrize("seed,n,kt,kp", [(0, 50, 3, 3), (1, 200, 5, 8), (2, 1000, 10, 4), (3, 30, 2, 12), (4, 500, 1, 3)])
def test_ami_matches_sklearn_exactly(seed, n, kt, kp):
    y, p = _labels(seed, n, kt, kp)
    assert CM.adjusted_mutual_info_score(_t(y), _t(p)) == pytest.approx(skm.adjusted_mutual_info_score(y, p), abs=1e-8)


def test_ami_correlated_labelings():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 6, 800)
    p = np.where(rng.random(800) < 0.6, y, rng.integers(0, 6, 800))
    assert CM.adjusted_mutual_info_score(_t(y), _t(p)) == pytest.approx(skm.adjusted_mutual_info_score(y, p), abs=1e-8)


@pytest.mark.parametrize("method", ["arithmetic", "min", "max", "geometric"])
def test_ami_average_methods(method):
    y, p = _labels(7, 300, 4, 6)
    assert CM.adjusted_mutual_info_score(_t(y), _t(p), average_method=method) == pytest.approx(
        skm.adjusted_mutual_info_score(y, p, average_method=method), abs=1e-8)


def test_ami_identical_and_degenerate():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert CM.adjusted_mutual_info_score(_t(y), _t(y)) == pytest.approx(1.0, abs=1e-12)
    one = np.zeros(10, dtype=int)
    assert CM.adjusted_mutual_info_score(_t(one), _t(one)) == pytest.approx(skm.adjusted_mutual_info_score(one, one))


def test_ami_non_contiguous_labels_and_large_table():
    rng = np.random.default_rng(8)
    y = rng.integers(0, 100, 20000); p = rng.integers(0, 100, 20000)
    assert CM.adjusted_mutual_info_score(_t(y * 3 + 5), _t(p * 2 + 1)) == pytest.approx(skm.adjusted_mutual_info_score(y, p), abs=1e-8)


# ---------------------------------------------------- Calinski-Harabasz
def test_calinski_harabasz_float32_matches_sklearn_tightly():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 5)).astype(np.float32)
    y = rng.integers(0, 4, 500)
    expected = skm.calinski_harabasz_score(X.astype(np.float64), y)
    got = CM.calinski_harabasz_score(torch.from_numpy(X), _t(y))
    assert abs(got - expected) / expected < 1e-6  # float32 *input* quantisation is the only error left
    X64 = torch.from_numpy(X).double()
    assert abs(CM.calinski_harabasz_score(X64, _t(y)) - expected) / expected < 1e-12


# ----------------------------------------- randomized oracle sweep (all)
LABEL_METRICS = [
    ("rand_score", skm.rand_score, 1e-12),
    ("adjusted_rand_score", skm.adjusted_rand_score, 1e-12),
    ("mutual_info_score", skm.mutual_info_score, 1e-6),
    ("normalized_mutual_info_score", skm.normalized_mutual_info_score, 1e-6),
    ("homogeneity_score", skm.homogeneity_score, 1e-10),
    ("completeness_score", skm.completeness_score, 1e-10),
    ("v_measure_score", skm.v_measure_score, 1e-10),
    ("fowlkes_mallows_score", skm.fowlkes_mallows_score, 1e-6),
]


@pytest.mark.parametrize("name,oracle,tol", LABEL_METRICS)
@pytest.mark.parametrize("seed,n,kt,kp", [(0, 100, 3, 3), (1, 400, 6, 4), (2, 60, 2, 9), (3, 1000, 10, 10)])
def test_label_metrics_match_sklearn(name, oracle, tol, seed, n, kt, kp):
    y, p = _labels(seed, n, kt, kp)
    got = getattr(CM, name)(_t(y), _t(p))
    assert got == pytest.approx(oracle(y, p), abs=tol)


@pytest.mark.parametrize("name,oracle,tol", LABEL_METRICS)
def test_label_metrics_edge_cases(name, oracle, tol):
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3]); p_single = np.zeros(8, dtype=int); p_single_each = np.arange(8)
    for p in (p_single, p_single_each, y.copy()):
        assert getattr(CM, name)(_t(y), _t(p)) == pytest.approx(oracle(y, p), abs=max(tol, 1e-7))


def test_purity_matches_definition():
    y, p = _labels(0, 300, 4, 6)
    cont = skm.cluster.contingency_matrix(y, p)
    assert CM.purity_score(_t(y), _t(p)) == pytest.approx(cont.max(axis=0).sum() / 300, abs=1e-12)


@pytest.mark.parametrize("seed", range(3))
def test_internal_indices_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(300, 4)); y = rng.integers(0, 5, 300)
    Xt = torch.from_numpy(X)
    assert CM.silhouette_score(Xt, _t(y)) == pytest.approx(skm.silhouette_score(X, y), abs=1e-10)
    assert CM.davies_bouldin_index(Xt, _t(y)) == pytest.approx(skm.davies_bouldin_score(X, y), abs=1e-10)
    assert CM.calinski_harabasz_score(Xt, _t(y)) == pytest.approx(skm.calinski_harabasz_score(X, y), rel=1e-10)


def test_silhouette_singleton_cluster_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3)); y = rng.integers(0, 3, 60); y[0] = 3  # a singleton cluster
    assert CM.silhouette_score(torch.from_numpy(X), _t(y)) == pytest.approx(skm.silhouette_score(X, y), abs=1e-10)


# ---- label handling and degenerate inputs of the internal indices ----------------------------------------------

INTERNAL = ["silhouette_score", "davies_bouldin_index", "calinski_harabasz_score", "wb_index", "wemmert_gancarski_index", "dunn_index"]


def _three_blobs():
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=120, centers=3, random_state=0)
    return torch.tensor(X, dtype=torch.float64), torch.tensor(y)


@pytest.mark.parametrize("name", INTERNAL)
def test_internal_index_ignores_an_unused_cluster_id(name):
    # a mixture component that is never the arg-max leaves an id with no samples: it is an empty cluster, not NaN
    X, y = _three_blobs()
    fn = getattr(ClusteringMetrics, name)
    assert fn(X, y, n_components=5) == pytest.approx(fn(X, y), rel=1e-12)


@pytest.mark.parametrize("name", INTERNAL)
def test_internal_index_with_too_few_n_components_raises(name):
    X, y = _three_blobs()
    with pytest.raises(ValueError, match="distinct values"):
        getattr(ClusteringMetrics, name)(X, y, n_components=2)


def test_internal_indices_on_coincident_points_follow_scikit_learn():
    from sklearn import metrics as skm
    X = torch.zeros(6, 2, dtype=torch.float64)
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    assert ClusteringMetrics.silhouette_score(X, y) == skm.silhouette_score(X.numpy(), y.numpy()) == 0.0
    assert ClusteringMetrics.davies_bouldin_index(X, y) == skm.davies_bouldin_score(X.numpy(), y.numpy()) == 0.0
    assert ClusteringMetrics.calinski_harabasz_score(X, y) == skm.calinski_harabasz_score(X.numpy(), y.numpy()) == 1.0
    assert ClusteringMetrics.wemmert_gancarski_index(X, y) == 0.0  # indistinguishable clusters


def test_davies_bouldin_with_two_coincident_centroids_matches_scikit_learn():
    from sklearn import metrics as skm
    X = torch.tensor([[0., 0.], [2., 0.], [0., 1.], [2., 1.], [10., 10.], [11., 10.]], dtype=torch.float64)
    y = torch.tensor([0, 0, 1, 1, 2, 2])  # distinct centroids (1, 0), (1, 1), (10.5, 10)
    X2 = torch.tensor([[-1., 0.], [1., 0.], [0., 1.], [0., -1.], [10., 10.], [11., 10.]], dtype=torch.float64)
    y2 = torch.tensor([0, 0, 1, 1, 2, 2])  # clusters 0 and 1 both have centroid (0, 0)
    assert ClusteringMetrics.davies_bouldin_index(X2, y2) == pytest.approx(skm.davies_bouldin_score(X2.numpy(), y2.numpy()), rel=1e-12)
    assert ClusteringMetrics.davies_bouldin_index(X, y) == pytest.approx(skm.davies_bouldin_score(X.numpy(), y.numpy()), rel=1e-12)


def test_wemmert_gancarski_stays_in_unit_interval():
    from sklearn.datasets import make_blobs
    rng = np.random.RandomState(0)
    for seed in range(20):
        X, y = make_blobs(n_samples=90, centers=4, cluster_std=float(rng.uniform(0.5, 8.0)), random_state=seed)
        lab = rng.randint(0, 4, len(X)) if seed % 2 else y
        v = ClusteringMetrics.wemmert_gancarski_index(torch.tensor(X), torch.tensor(lab))
        assert 0.0 <= v <= 1.0


def test_supervised_scores_accept_negative_and_non_contiguous_labels():
    # the contingency table is built from the distinct label values, so ids like -1 or 100 are fine
    from sklearn import metrics as skm
    rng = np.random.RandomState(1)
    u = rng.randint(0, 4, 200)
    v = np.where(rng.rand(200) < 0.7, u, rng.randint(0, 4, 200))
    ut, vt = np.array([-1, 5, 9, 12])[u], np.array([7, -3, 100, 42])[v]
    t, p = torch.tensor(ut), torch.tensor(vt)
    assert ClusteringMetrics.adjusted_rand_score(t, p) == pytest.approx(skm.adjusted_rand_score(ut, vt), abs=1e-12)
    assert ClusteringMetrics.adjusted_mutual_info_score(t, p) == pytest.approx(skm.adjusted_mutual_info_score(ut, vt), abs=1e-10)
    assert ClusteringMetrics.v_measure_score(t, p) == pytest.approx(skm.v_measure_score(ut, vt), abs=1e-12)
    assert np.array_equal(ClusteringMetrics.confusion_matrix(t, p).numpy(),
                          skm.confusion_matrix(ut, vt, labels=np.union1d(ut, vt)))


def test_evaluate_clustering_reports_every_listed_metric_and_rejects_unknown_names():
    from tgmm import GaussianMixture
    X, y = _three_blobs()
    gmm = GaussianMixture(n_features=2, n_components=3, covariance_type="full", max_iter=100, init_means="kmeans",
                          random_state=0, device="cpu").fit(X)
    every_name = list(ClusteringMetrics._SUPERVISED_METRICS) + list(ClusteringMetrics._UNSUPERVISED_METRICS)
    # the default skips dbcv (dense per-cluster matrices); everything else is reported
    scores = ClusteringMetrics.evaluate_clustering(gmm, X, true_labels=y)
    assert set(scores) == set(every_name) - {"dbcv"}
    assert set(ClusteringMetrics.evaluate_clustering(gmm, X, true_labels=y, metrics=every_name)) == set(every_name)
    # the unsupervised ones alone, without labels
    assert set(ClusteringMetrics.evaluate_clustering(gmm, X)) == set(ClusteringMetrics._UNSUPERVISED_METRICS) - {"dbcv"}
    with pytest.raises(ValueError, match="bic_score"):
        ClusteringMetrics.evaluate_clustering(gmm, X, true_labels=y, metrics=["rand_score", "bic_score"])


def test_cosine_distance_indices_are_finite_and_non_negative_in_float32():
    # 1 - cos(x, y) is rounding noise for near-parallel points in float32; it is computed in float64 and clamped at 0
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=150, centers=3, n_features=4, random_state=0)
    X = np.abs(X) + 5.0  # all points in one orthant, many nearly parallel
    for dtype in (torch.float32, torch.float64):
        Xt, yt = torch.tensor(X, dtype=dtype), torch.tensor(y)
        D = ClusteringMetrics._pairwise_distances(Xt, Xt, "cosine")
        assert D.dtype == dtype and bool((D >= 0).all())
        assert ClusteringMetrics.dunn_index(Xt, yt, metric="cosine") >= 0
    d32 = ClusteringMetrics.dunn_index(torch.tensor(X, dtype=torch.float32), torch.tensor(y), metric="cosine")
    d64 = ClusteringMetrics.dunn_index(torch.tensor(X, dtype=torch.float64), torch.tensor(y), metric="cosine")
    assert d32 == pytest.approx(d64, rel=1e-3)


def test_dunn_index_float32_keeps_the_small_distances():
    # torch.cdist's default matrix-product formula loses small distances to rounding (~1e-4 relative in float32); the Dunn index is a
    # minimum over pairs, so it uses the direct computation. Points far from the origin with a small gap between the two clusters.
    from scipy.spatial.distance import cdist
    rng = np.random.RandomState(0)
    a = rng.randn(400, 3) * 0.5 + 40.0
    b = rng.randn(400, 3) * 0.5 + np.array([40.0, 40.0, 43.2])
    X = np.vstack([a, b])
    labels = np.array([0] * 400 + [1] * 400)
    D = cdist(X, X)
    same = labels[:, None] == labels[None, :]
    reference = D[~same].min() / D[same].max()
    got = ClusteringMetrics.dunn_index(torch.tensor(X, dtype=torch.float32), torch.tensor(labels))
    assert got == pytest.approx(reference, rel=1e-4)
