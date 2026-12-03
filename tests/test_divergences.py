"""Tests for tgmm.divergences: closed forms, mixture-Wasserstein, Sinkhorn divergence, MMD and energy distance.

Oracles: 1-D quadrature (closed forms and Jensen-Shannon), POT (`ot.gmm.gmm_ot_loss`, `ot.emd2`), GeomLoss (Sinkhorn),
scipy (`energy_distance`, `sqrtm`) and brute-force numpy. The packages are test-time oracles only: a missing one skips its test.
"""
import math
import types
import warnings

import numpy as np
import pytest
import torch
from scipy import integrate, stats

from tgmm import (GaussianMixture, cauchy_schwarz_divergence_gmm, energy_distance, jensen_shannon_gmm, l2_distance_gmm, mixture_wasserstein_gmm,
                  mmd, sinkhorn_divergence)
from tgmm.divergences import _gmm_parameters

F64 = torch.float64


def mixture(weights, means, covs, covariance_type="full"):
    """A fitted-looking GaussianMixture holding exactly these parameters."""
    means = torch.tensor(np.asarray(means, dtype=float), dtype=F64)
    gmm = GaussianMixture(n_features=means.shape[1], n_components=means.shape[0], covariance_type=covariance_type, device="cpu")
    gmm.weights_ = torch.tensor(np.asarray(weights, dtype=float), dtype=F64)
    gmm.means_ = means
    gmm.covariances_ = torch.tensor(np.asarray(covs, dtype=float), dtype=F64)
    gmm.fitted_ = True
    gmm.n_components_ = means.shape[0]
    gmm.dtype = F64
    return gmm


def spd(rng, d):
    a = rng.normal(size=(d, d))
    return a @ a.T + 0.3 * np.eye(d)


@pytest.fixture
def two_1d():
    p = mixture([0.3, 0.7], [[0.0], [3.0]], [[[1.0]], [[0.5]]])
    q = mixture([0.5, 0.5], [[0.5], [2.5]], [[[0.8]], [[1.5]]])
    return p, q


def density_1d(g):
    w, m, c = (t.numpy() for t in _gmm_parameters(g))
    return lambda x: sum(w[k] * stats.norm.pdf(x, m[k, 0], math.sqrt(c[k, 0, 0])) for k in range(len(w)))


@pytest.fixture
def two_3d():
    rng = np.random.default_rng(0)
    d = 3
    p = mixture(rng.dirichlet(np.ones(3)), rng.normal(size=(3, d)), np.stack([spd(rng, d) for _ in range(3)]))
    q = mixture(rng.dirichlet(np.ones(4)), rng.normal(size=(4, d)) + 1, np.stack([spd(rng, d) for _ in range(4)]))
    return p, q


# ---------------------------------------------------------------------------------------------------------------- closed forms

def test_l2_and_cauchy_schwarz_match_quadrature(two_1d):
    p, q = two_1d
    P, Q = density_1d(p), density_1d(q)
    quad = lambda f: integrate.quad(f, -40, 40, epsabs=1e-13, epsrel=1e-13)[0]
    l2sq = quad(lambda x: (P(x) - Q(x)) ** 2)
    cs = -math.log(quad(lambda x: P(x) * Q(x)) / math.sqrt(quad(lambda x: P(x) ** 2) * quad(lambda x: Q(x) ** 2)))
    assert float(l2_distance_gmm(p, q, squared=True)) == pytest.approx(l2sq, rel=1e-9)
    assert float(l2_distance_gmm(p, q)) == pytest.approx(math.sqrt(l2sq), rel=1e-9)
    assert float(cauchy_schwarz_divergence_gmm(p, q)) == pytest.approx(cs, rel=1e-9)


def test_closed_forms_are_zero_on_equal_symmetric_and_independent_of_component_order(two_3d):
    p, q = two_3d
    for f in (l2_distance_gmm, cauchy_schwarz_divergence_gmm, mixture_wasserstein_gmm):
        assert float(f(p, p)) == pytest.approx(0.0, abs=1e-6)
        assert float(f(p, q)) == pytest.approx(float(f(q, p)), rel=1e-9)
        assert float(f(p, q)) > 0
    perm = [2, 0, 1]
    pp = mixture(p.weights_[perm].numpy(), p.means_[perm].numpy(), p.covariances_[perm].numpy())
    for f in (l2_distance_gmm, cauchy_schwarz_divergence_gmm, mixture_wasserstein_gmm):
        assert float(f(pp, q)) == pytest.approx(float(f(p, q)), rel=1e-9)


def test_cauchy_schwarz_does_not_change_when_both_mixtures_are_scaled_together():
    # scaling x by c: every covariance by c^2 and every mean by c
    rng = np.random.default_rng(1)
    d = 2
    w1, w2 = rng.dirichlet(np.ones(2)), rng.dirichlet(np.ones(3))
    m1, m2 = rng.normal(size=(2, d)), rng.normal(size=(3, d))
    c1, c2 = np.stack([spd(rng, d) for _ in range(2)]), np.stack([spd(rng, d) for _ in range(3)])
    base = float(cauchy_schwarz_divergence_gmm(mixture(w1, m1, c1), mixture(w2, m2, c2)))
    scaled = float(cauchy_schwarz_divergence_gmm(mixture(w1, 3 * m1, 9 * c1), mixture(w2, 3 * m2, 9 * c2)))
    assert scaled == pytest.approx(base, rel=1e-9)
    # while L2 does change (it has the units of a density)
    assert float(l2_distance_gmm(mixture(w1, 3 * m1, 9 * c1), mixture(w2, 3 * m2, 9 * c2))) != pytest.approx(
        float(l2_distance_gmm(mixture(w1, m1, c1), mixture(w2, m2, c2))), rel=1e-3)


from tgmm.gmm import _NEW_GPCM_CODES  # the 8 mclust codes stored as dense (K, d, d); the other 6 resolve to the tgmm names


@pytest.mark.parametrize("covariance_type", ["full", "diag", "spherical", "tied_full", "tied_diag", "tied_spherical", *_NEW_GPCM_CODES])
def test_every_covariance_type_is_expanded_like_the_dense_matrices(covariance_type):
    rng = np.random.default_rng(2)
    X = torch.tensor(np.concatenate([rng.normal(size=(120, 3)), rng.normal(size=(120, 3)) * 1.5 + 2.5]), dtype=torch.float32)
    fit = GaussianMixture(n_features=3, n_components=2, covariance_type=covariance_type, max_iter=50, random_state=0, device="cpu").fit(X)
    w, m, cov = _gmm_parameters(fit)
    assert cov.shape == (2, 3, 3) and torch.allclose(cov, cov.transpose(-1, -2), atol=1e-6)
    # a mixture with those dense matrices behaves identically in every function
    dense = mixture(w.numpy(), m.numpy(), cov.numpy())
    other = mixture([0.5, 0.5], [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], np.stack([np.eye(3), 2 * np.eye(3)]))
    for f in (l2_distance_gmm, cauchy_schwarz_divergence_gmm, mixture_wasserstein_gmm):
        assert float(f(fit, other)) == pytest.approx(float(f(dense, other)), rel=1e-12)
    # and the expanded covariances are what the fitted model uses (log-likelihood of the dense twin matches)
    assert float(dense.score(X.double())) == pytest.approx(float(fit.score(X)), rel=1e-4)


def test_only_the_active_components_of_a_gibbs_fit_count():
    rng = np.random.default_rng(3)
    full = mixture([0.5, 0.3, 0.2], rng.normal(size=(3, 2)), np.stack([spd(rng, 2) for _ in range(3)]))
    active = torch.tensor([True, False, True])
    proxy = types.SimpleNamespace(weights_=full.weights_, means_=full.means_, covariances_=full.covariances_, covariance_type="full",
                                  active_=active, n_components=None)
    w, m, c = _gmm_parameters(proxy)
    assert w.shape == (2,) and float(w.sum()) == pytest.approx(1.0)
    assert float(w[0]) == pytest.approx(0.5 / 0.7)
    twin = mixture(w.numpy(), m.numpy(), c.numpy())
    other = mixture([1.0], [[0.3, -0.2]], [np.eye(2)])
    assert float(mixture_wasserstein_gmm(proxy, other)) == pytest.approx(float(mixture_wasserstein_gmm(twin, other)), rel=1e-12)


def test_functions_reject_mixtures_of_different_dimension():
    a = mixture([1.0], [[0.0, 0.0]], [np.eye(2)])
    b = mixture([1.0], [[0.0, 0.0, 0.0]], [np.eye(3)])
    for f in (l2_distance_gmm, cauchy_schwarz_divergence_gmm, mixture_wasserstein_gmm):
        with pytest.raises(ValueError, match="dimension"):
            f(a, b)


# ---------------------------------------------------------------------------------------------------------- mixture-Wasserstein

def test_mixture_wasserstein_equals_the_gaussian_w2_for_one_component_each():
    sla = pytest.importorskip("scipy.linalg")
    rng = np.random.default_rng(4)
    d = 4
    m1, m2 = rng.normal(size=d), rng.normal(size=d) + 1
    s1, s2 = spd(rng, d), spd(rng, d)
    root = sla.sqrtm(s1)
    w2sq = ((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * sla.sqrtm(root @ s2 @ root)).real
    a, b = mixture([1.0], m1[None], s1[None]), mixture([1.0], m2[None], s2[None])
    assert float(mixture_wasserstein_gmm(a, b, squared=True)) == pytest.approx(w2sq, rel=1e-9)
    assert float(mixture_wasserstein_gmm(a, b)) == pytest.approx(math.sqrt(w2sq), rel=1e-9)


def test_mixture_wasserstein_matches_pot(two_3d):
    gmm_module = pytest.importorskip("ot.gmm")
    p, q = two_3d
    wp, mp, sp = (t.numpy() for t in _gmm_parameters(p))
    wq, mq, sq = (t.numpy() for t in _gmm_parameters(q))
    pot = float(gmm_module.gmm_ot_loss(mp, mq, sp, sq, wp, wq))  # POT returns the squared distance
    assert float(mixture_wasserstein_gmm(p, q, squared=True)) == pytest.approx(pot, rel=1e-9)


def test_mixture_wasserstein_plan_has_the_right_marginals_and_splitting_a_component_changes_nothing(two_3d):
    p, q = two_3d
    value, plan = mixture_wasserstein_gmm(p, q, return_plan=True)
    assert plan.shape == (3, 4)
    assert torch.allclose(plan.sum(1), p.weights_, atol=1e-9) and torch.allclose(plan.sum(0), q.weights_, atol=1e-9)
    assert value > 0
    # the same density written with component 0 split into two identical halves
    w, m, c = (t.numpy() for t in _gmm_parameters(p))
    split = mixture(np.r_[w[0] / 2, w[0] / 2, w[1:]], np.r_[m[:1], m[:1], m[1:]], np.r_[c[:1], c[:1], c[1:]])
    assert float(mixture_wasserstein_gmm(p, split, squared=True)) == pytest.approx(0.0, abs=1e-9)
    assert float(l2_distance_gmm(p, split)) == pytest.approx(0.0, abs=1e-6)


def test_mixture_wasserstein_obeys_the_triangle_inequality():
    rng = np.random.default_rng(5)
    gmms = [mixture(rng.dirichlet(np.ones(k)), rng.normal(size=(k, 2)) * 2, np.stack([spd(rng, 2) for _ in range(k)])) for k in (2, 3, 2)]
    a, b, c = gmms
    d = lambda x, y: float(mixture_wasserstein_gmm(x, y))
    assert d(a, c) <= d(a, b) + d(b, c) + 1e-9


# ------------------------------------------------------------------------------------------------------------- Jensen-Shannon

def test_jensen_shannon_matches_quadrature_and_is_bounded_by_ln2(two_1d):
    p, q = two_1d
    P, Q = density_1d(p), density_1d(q)
    f = lambda A, B: integrate.quad(lambda x: 0.0 if A(x) < 1e-300 else A(x) * math.log(2 * A(x) / (A(x) + B(x))), -25, 25, epsabs=1e-12)[0]
    exact = 0.5 * f(P, Q) + 0.5 * f(Q, P)
    torch.manual_seed(0)
    estimates = np.array([float(jensen_shannon_gmm(p, q, 20000)) for _ in range(8)])
    assert estimates.mean() == pytest.approx(exact, abs=5 * estimates.std() / math.sqrt(len(estimates)) + 1e-4)
    far = mixture([1.0], [[40.0]], [[[1.0]]])
    torch.manual_seed(1)
    assert float(jensen_shannon_gmm(p, far, 4000)) == pytest.approx(math.log(2), abs=1e-6)
    assert float(jensen_shannon_gmm(p, p, 4000)) == pytest.approx(0.0, abs=1e-12)


# -------------------------------------------------------------------------------------------------------------------- Sinkhorn

@pytest.fixture
def clouds():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(80, 2, generator=g, dtype=F64)
    y = torch.randn(60, 2, generator=g, dtype=F64) * 1.3 + 1.0
    return x, y


def test_sinkhorn_divergence_is_zero_on_equal_clouds_symmetric_and_positive(clouds):
    x, y = clouds
    assert float(sinkhorn_divergence(x, x)) == pytest.approx(0.0, abs=1e-8)
    assert float(sinkhorn_divergence(x, y)) == pytest.approx(float(sinkhorn_divergence(y, x)), rel=1e-7)
    assert float(sinkhorn_divergence(x, y)) > 0
    assert float(sinkhorn_divergence(x, y + 5.0)) > float(sinkhorn_divergence(x, y))


def test_sinkhorn_divergence_matches_geomloss_at_fine_scaling(clouds):
    geomloss = pytest.importorskip("geomloss")
    x, y = clouds
    for blur in (0.5, 0.25):
        # GeomLoss: cost |x-y|^2 / 2 and eps = blur^2; ours: cost |x-y|^2 and eps, so S_ours(eps=2 blur^2) = 2 S_geomloss(blur)
        reference = 2 * float(geomloss.SamplesLoss("sinkhorn", p=2, blur=blur, scaling=0.9999)(x, y))
        assert float(sinkhorn_divergence(x, y, epsilon=2 * blur ** 2)) == pytest.approx(reference, rel=1e-6)


def test_sinkhorn_divergence_approaches_the_squared_wasserstein_distance_as_epsilon_shrinks():
    ot = pytest.importorskip("ot")
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(25, 2, generator=g, dtype=F64), torch.randn(25, 2, generator=g, dtype=F64) + 1.0
    w2sq = float(ot.emd2(np.full(25, 1 / 25), np.full(25, 1 / 25), ot.dist(x.numpy(), y.numpy())))  # squared Euclidean cost
    values = [float(sinkhorn_divergence(x, y, epsilon=e, max_iter=20000, tol=1e-4)) for e in (1.0, 0.1, 0.02)]
    assert abs(values[2] - w2sq) < abs(values[1] - w2sq) < abs(values[0] - w2sq)
    assert values[2] == pytest.approx(w2sq, rel=0.06)


def test_sinkhorn_divergence_tends_to_the_squared_distance_between_the_means_for_large_epsilon(clouds):
    # Feydy et al. 2019, eq. (4): S_eps -> (1/2) ||alpha - beta||^2_{-c}, which for c = |x - y|^2 is |mean(x) - mean(y)|^2
    x, y = clouds
    target = float(((x.mean(0) - y.mean(0)) ** 2).sum())
    assert float(sinkhorn_divergence(x, y, epsilon=1e5)) == pytest.approx(target, rel=1e-3)


def test_sinkhorn_divergence_gradient_matches_finite_differences():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(12, 2, generator=g, dtype=F64).requires_grad_(True)
    y = torch.randn(10, 2, generator=g, dtype=F64) + 0.7
    eps = 0.5
    sinkhorn_divergence(x, y, epsilon=eps, tol=1e-13, max_iter=20000).backward()
    numeric = torch.zeros_like(x)
    for i in range(3):
        for j in range(2):
            step = torch.zeros_like(x)
            step[i, j] = 1e-5
            hi = float(sinkhorn_divergence((x + step).detach(), y, epsilon=eps, tol=1e-13, max_iter=20000))
            lo = float(sinkhorn_divergence((x - step).detach(), y, epsilon=eps, tol=1e-13, max_iter=20000))
            numeric[i, j] = (hi - lo) / 2e-5
    assert torch.allclose(x.grad[:3], numeric[:3], atol=1e-7, rtol=1e-5)


def test_sinkhorn_divergence_weights_are_the_same_as_repeating_points():
    g = torch.Generator().manual_seed(3)
    x, y = torch.randn(10, 2, generator=g, dtype=F64), torch.randn(8, 2, generator=g, dtype=F64) + 1
    repeated = torch.cat([x, x[:3]])  # points 0..2 twice
    weights = torch.ones(10, dtype=F64)
    weights[:3] = 2.0
    assert float(sinkhorn_divergence(repeated, y, epsilon=0.3)) == pytest.approx(float(sinkhorn_divergence(x, y, a=weights, epsilon=0.3)), rel=1e-7)


def test_sinkhorn_divergence_warns_when_it_cannot_converge_and_float32_default_is_quiet(clouds):
    x, y = clouds
    with pytest.warns(RuntimeWarning, match="did not converge"):
        sinkhorn_divergence(x, y, epsilon=0.01, max_iter=3)
    x32, y32 = x.float(), y.float()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = sinkhorn_divergence(x32, y32)
    assert value.dtype == torch.float32 and value.dim() == 0


def test_sinkhorn_divergence_validates_its_inputs(clouds):
    x, y = clouds
    with pytest.raises(ValueError, match="same number of features"):
        sinkhorn_divergence(x, torch.randn(5, 3, dtype=F64))
    with pytest.raises(ValueError, match="epsilon"):
        sinkhorn_divergence(x, y, epsilon=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        sinkhorn_divergence(x, y, a=-torch.ones(80, dtype=F64))


# ----------------------------------------------------------------------------------------------------------------- MMD, energy

def brute_mmd(x, y, sigma, unbiased):
    k = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * sigma ** 2))
    x, y = x.numpy(), y.numpy()
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    m, n = len(x), len(y)
    if unbiased:
        return (kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean()
    return kxx.mean() + kyy.mean() - 2 * kxy.mean()


@pytest.mark.parametrize("unbiased", [False, True])
def test_mmd_matches_brute_force_and_scikit_learn(clouds, unbiased):
    x, y = clouds
    assert float(mmd(x, y, bandwidth=1.3, unbiased=unbiased)) == pytest.approx(brute_mmd(x, y, 1.3, unbiased), rel=1e-12)
    pairwise = pytest.importorskip("sklearn.metrics.pairwise")
    gamma = 1 / (2 * 1.3 ** 2)
    kxx, kyy, kxy = (pairwise.rbf_kernel(a.numpy(), b.numpy(), gamma=gamma) for a, b in ((x, x), (y, y), (x, y)))
    plug_in = kxx.mean() + kyy.mean() - 2 * kxy.mean()
    if not unbiased:
        assert float(mmd(x, y, bandwidth=1.3)) == pytest.approx(plug_in, rel=1e-12)


def test_mmd_median_heuristic_and_properties(clouds):
    x, y = clouds
    pooled = torch.cat([x, y])
    dist = torch.pdist(pooled)
    sigma = float(np.median(dist[dist > 0].numpy()))
    assert float(mmd(x, y)) == pytest.approx(float(mmd(x, y, bandwidth=sigma)), rel=1e-12)
    assert float(mmd(x, x)) == pytest.approx(0.0, abs=1e-12)
    assert float(mmd(x, y)) == pytest.approx(float(mmd(y, x)), rel=1e-12)
    assert float(mmd(x, y, squared=False)) == pytest.approx(math.sqrt(float(mmd(x, y))), rel=1e-12)
    assert float(mmd(x, y + 4.0)) > float(mmd(x, y))
    with pytest.raises(ValueError, match="at least two"):
        mmd(x[:1], y, unbiased=True)


def test_energy_distance_matches_scipy_in_one_dimension_and_brute_force_in_three():
    g = torch.Generator().manual_seed(4)
    x1, y1 = torch.randn(200, 1, generator=g, dtype=F64), torch.randn(160, 1, generator=g, dtype=F64) + 0.5
    assert float(energy_distance(x1, y1)) == pytest.approx(stats.energy_distance(x1[:, 0].numpy(), y1[:, 0].numpy()), rel=1e-10)
    x3, y3 = torch.randn(70, 3, generator=g, dtype=F64), torch.randn(50, 3, generator=g, dtype=F64) * 1.4 + 0.3
    D = lambda a, b: np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    a, b = x3.numpy(), y3.numpy()
    squared = 2 * D(a, b).mean() - D(a, a).mean() - D(b, b).mean()
    assert float(energy_distance(x3, y3, squared=True)) == pytest.approx(squared, rel=1e-10)
    assert float(energy_distance(x3, y3)) == pytest.approx(math.sqrt(squared), rel=1e-10)
    m, n = len(a), len(b)
    unbiased = 2 * D(a, b).mean() - D(a, a).sum() / (m * (m - 1)) - D(b, b).sum() / (n * (n - 1))
    assert float(energy_distance(x3, y3, unbiased=True, squared=True)) == pytest.approx(unbiased, rel=1e-10)
    assert float(energy_distance(x3, x3)) == pytest.approx(0.0, abs=1e-12)


def test_the_sample_based_functions_follow_the_dtype_of_the_points(clouds):
    x, y = clouds
    for f in (sinkhorn_divergence, mmd, energy_distance):
        out = f(x.float(), y.float())
        assert out.dtype == torch.float32 and out.dim() == 0
        assert f(x, y).dtype == F64


@pytest.mark.parametrize("n_x, n_y", [(40, 41), (41, 41)])  # an even and an odd number of pairs
def test_mmd_median_heuristic_is_the_numpy_median(n_x, n_y):
    # torch.median returns the lower of the two middle values, numpy.median their mean; the bandwidth is the numpy one
    from scipy.spatial.distance import cdist
    g = torch.Generator().manual_seed(7)
    x, y = torch.randn(n_x, 3, generator=g, dtype=F64), torch.randn(n_y, 3, generator=g, dtype=F64) + 0.4
    pooled = np.vstack([x.numpy(), y.numpy()])
    pairs = cdist(pooled, pooled)[np.triu_indices(n_x + n_y, k=1)]
    sigma = float(np.median(pairs[pairs > 0]))
    assert float(mmd(x, y)) == pytest.approx(float(mmd(x, y, bandwidth=sigma)), rel=1e-12)
