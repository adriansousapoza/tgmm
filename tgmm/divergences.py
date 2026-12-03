r"""
Distances and divergences between distributions.

Seven ways to ask "how far apart are two distributions?", in two families, plus the Monte Carlo KL divergence that
`ClusteringMetrics.kl_divergence_gmm` already provides:

*Between two fitted mixtures* (they read the weights, means and covariances; every covariance type is supported, and a
Gibbs-mode fit contributes its active components only):

- `l2_distance_gmm`, `cauchy_schwarz_divergence_gmm`: closed form, no sampling noise.
- `mixture_wasserstein_gmm`: optimal transport between the components with Gaussian Wasserstein costs (Delon & Desolneux, 2020).
- `jensen_shannon_gmm`: symmetric and bounded by $\ln 2$, by Monte Carlo (like KL).

*Between two samples* (any two point clouds, for example the data and a draw from a fitted mixture):

- `sinkhorn_divergence`: debiased entropic optimal transport (Genevay, Peyre & Cuturi, 2018; Feydy et al., 2019).
- `mmd`: the maximum mean discrepancy with a Gaussian kernel (Gretton et al., 2012).
- `energy_distance`: the energy distance (Szekely & Rizzo, 2013).

Every function returns a 0-dimensional tensor, so the sample-based ones can be used as losses (the Sinkhorn divergence is
differentiable with respect to the points) and `float(...)` turns any of them into a Python number. Nothing here needs a
dependency beyond PyTorch and SciPy.
"""
import math
import warnings
from typing import Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

__all__ = [
    "l2_distance_gmm", "cauchy_schwarz_divergence_gmm", "mixture_wasserstein_gmm", "jensen_shannon_gmm",
    "sinkhorn_divergence", "mmd", "energy_distance",
]


# ======================================================================================================================
# Mixture parameters
# ======================================================================================================================

def _gmm_parameters(gmm) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    `(weights (K,), means (K, d), covariances (K, d, d))` of a fitted mixture in float64, whatever its covariance type.

    The covariances are expanded to dense `(K, d, d)` matrices. For a Gibbs-mode fit only the active components are kept
    and their weights renormalised, the mixture that `bic`/`aic` and `predict` use.
    """
    if getattr(gmm, "weights_", None) is None:
        raise ValueError("The mixture must be fitted (it has no `weights_`).")
    weights = gmm.weights_.detach().to(torch.float64)
    means = gmm.means_.detach().to(torch.float64)
    cov = gmm.covariances_.detach().to(torch.float64)
    n_components, n_features = means.shape
    eye = torch.eye(n_features, dtype=torch.float64, device=cov.device)
    kind = gmm.covariance_type
    if kind == "diag":
        cov = torch.diag_embed(cov)
    elif kind == "spherical":
        cov = cov.reshape(n_components, 1, 1) * eye
    elif kind == "tied_full":
        cov = cov.expand(n_components, n_features, n_features)
    elif kind == "tied_diag":
        cov = torch.diag_embed(cov).expand(n_components, n_features, n_features)
    elif kind == "tied_spherical":
        cov = (cov * eye).expand(n_components, n_features, n_features)
    # 'full' and the dense GPCM codes are already (K, d, d)
    active = getattr(gmm, "active_", None)
    if active is not None and getattr(gmm, "n_components", None) is None:
        weights, means, cov = weights[active], means[active], cov[active]
        weights = weights / weights.sum()
    return weights, means, cov


def _log_cross_integral(p, q) -> torch.Tensor:
    r"""
    $\log\int p(x)\,q(x)\,dx$ for two Gaussian mixtures, from the identity
    $\int \mathcal N(x;\mu_1,\Sigma_1)\,\mathcal N(x;\mu_2,\Sigma_2)\,dx=\mathcal N(\mu_1-\mu_2;0,\Sigma_1+\Sigma_2)$.
    """
    w1, m1, s1 = p
    w2, m2, s2 = q
    d = m1.shape[1]
    cov = s1[:, None] + s2[None, :]  # (K1, K2, d, d)
    diff = (m1[:, None] - m2[None, :]).unsqueeze(-1)  # (K1, K2, d, 1)
    chol = torch.linalg.cholesky(cov)
    maha = (diff * torch.cholesky_solve(diff, chol)).sum(dim=(-2, -1))
    logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    log_normal = -0.5 * (d * math.log(2.0 * math.pi) + logdet + maha)
    return torch.logsumexp(torch.log(w1)[:, None] + torch.log(w2)[None, :] + log_normal, dim=(0, 1))


def _cross_terms(gmm_p, gmm_q):
    p, q = _gmm_parameters(gmm_p), _gmm_parameters(gmm_q)
    if p[1].shape[1] != q[1].shape[1]:
        raise ValueError(f"The mixtures live in different dimensions ({p[1].shape[1]} and {q[1].shape[1]}).")
    q = tuple(t.to(p[0].device) for t in q)
    return _log_cross_integral(p, p), _log_cross_integral(q, q), _log_cross_integral(p, q)


# ======================================================================================================================
# Closed forms between mixtures
# ======================================================================================================================

def l2_distance_gmm(gmm_p, gmm_q, squared: bool = False) -> torch.Tensor:
    r"""
    $L^2$ distance between two Gaussian mixtures, in closed form.

    $$ \|p-q\|_2^2=\int p^2+\int q^2-2\int pq,\qquad
       \int pq=\sum_{i,j}\pi_i\rho_j\,\mathcal N(\mu_i-\nu_j;\,0,\,\Sigma_i+\Gamma_j) $$

    for $p=\sum_i\pi_i\mathcal N(\mu_i,\Sigma_i)$ and $q=\sum_j\rho_j\mathcal N(\nu_j,\Gamma_j)$. Symmetric, zero only for
    equal densities, and not scale invariant: it grows as the components get narrower.

    Parameters
    ----------
    gmm_p, gmm_q : GaussianMixture
        Fitted mixtures in the same number of features; any covariance type.
    squared : bool, optional
        Return $\|p-q\|_2^2$ instead of $\|p-q\|_2$. (default: False)

    Returns
    -------
    torch.Tensor
        0-dimensional float64 tensor.
    """
    log_pp, log_qq, log_pq = _cross_terms(gmm_p, gmm_q)
    value = (torch.exp(log_pp) + torch.exp(log_qq) - 2.0 * torch.exp(log_pq)).clamp_min(0.0)
    return value if squared else value.sqrt()


def cauchy_schwarz_divergence_gmm(gmm_p, gmm_q) -> torch.Tensor:
    r"""
    Cauchy-Schwarz divergence between two Gaussian mixtures, in closed form (Kampa, Hasanbelliu & Principe, 2011).

    $$ D_{CS}(p,q)=-\ln\frac{\int pq}{\sqrt{\int p^2\int q^2}}
       =-\ln\int pq+\tfrac12\ln\int p^2+\tfrac12\ln\int q^2 $$

    It is $\ge0$ by the Cauchy-Schwarz inequality, symmetric, zero only for equal densities, and unlike $L^2$ it does
    not change when both densities are rescaled together. It is not a metric (no triangle inequality).

    Parameters
    ----------
    gmm_p, gmm_q : GaussianMixture
        Fitted mixtures in the same number of features; any covariance type.

    Returns
    -------
    torch.Tensor
        0-dimensional float64 tensor.
    """
    log_pp, log_qq, log_pq = _cross_terms(gmm_p, gmm_q)
    return (-log_pq + 0.5 * log_pp + 0.5 * log_qq).clamp_min(0.0)


# ======================================================================================================================
# Mixture-Wasserstein
# ======================================================================================================================

def _gaussian_w2_squared(m1, s1, m2, s2) -> torch.Tensor:
    r"""`(K1, K2)` squared 2-Wasserstein distances between the Gaussians $\mathcal N(m_1,S_1)$ and $\mathcal N(m_2,S_2)$."""
    eigval, eigvec = torch.linalg.eigh(s1)
    root1 = (eigvec * eigval.clamp_min(0.0).sqrt().unsqueeze(-2)) @ eigvec.transpose(-1, -2)  # S_1^{1/2}, (K1, d, d)
    inner = root1[:, None] @ s2[None, :] @ root1[:, None]  # S_1^{1/2} S_2 S_1^{1/2}, (K1, K2, d, d)
    inner = 0.5 * (inner + inner.transpose(-1, -2))
    trace_root = torch.linalg.eigvalsh(inner).clamp_min(0.0).sqrt().sum(-1)  # tr (S_1^{1/2} S_2 S_1^{1/2})^{1/2}
    trace = torch.diagonal(s1, dim1=-2, dim2=-1).sum(-1)[:, None] + torch.diagonal(s2, dim1=-2, dim2=-1).sum(-1)[None, :]
    return ((m1[:, None] - m2[None, :]) ** 2).sum(-1) + trace - 2.0 * trace_root


def _transport_plan(cost: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r"""Exact optimal coupling of the discrete measures `a` and `b` for the `(K1, K2)` cost, as a linear program."""
    k1, k2 = cost.shape
    rows = np.concatenate([np.repeat(np.arange(k1), k2), k1 + np.tile(np.arange(k2), k1)])
    cols = np.concatenate([np.arange(k1 * k2), np.arange(k1 * k2)])
    constraints = coo_matrix((np.ones(2 * k1 * k2), (rows, cols)), shape=(k1 + k2, k1 * k2)).tocsr()
    result = linprog(cost.ravel(), A_eq=constraints, b_eq=np.concatenate([a, b]), bounds=(0, None), method="highs")
    if not result.success:  # pragma: no cover - a transport polytope is never empty
        raise RuntimeError(f"The component-level transport problem failed: {result.message}")
    return result.x.reshape(k1, k2)


def mixture_wasserstein_gmm(gmm_p, gmm_q, squared: bool = False, return_plan: bool = False):
    r"""
    Mixture-Wasserstein distance between two Gaussian mixtures (Delon & Desolneux, 2020).

    The optimal transport problem is restricted to couplings that are themselves Gaussian mixtures, which reduces it to a
    small discrete problem between the components, with the closed-form 2-Wasserstein distance between Gaussians
    (Dowson & Landau, 1982) as the cost:

    $$ \mathrm{MW}_2^2(p,q)=\min_{w\in\Pi(\pi,\rho)}\sum_{i,j}w_{ij}\,W_2^2\big(\mathcal N(\mu_i,\Sigma_i),\mathcal N(\nu_j,\Gamma_j)\big),
       \qquad W_2^2=\|\mu-\nu\|^2+\operatorname{tr}\Big(\Sigma+\Gamma-2\big(\Sigma^{1/2}\Gamma\Sigma^{1/2}\big)^{1/2}\Big), $$

    where $\Pi(\pi,\rho)$ are the nonnegative matrices with row sums $\pi$ and column sums $\rho$. It is a metric on the
    set of finite Gaussian mixtures (Delon & Desolneux, 2020, Proposition 5; the same density written with a component
    split into identical copies is at distance 0), it needs no samples, and it is at least $W_2(p,q)$ because it
    minimises over fewer couplings (their Proposition 6).

    Parameters
    ----------
    gmm_p, gmm_q : GaussianMixture
        Fitted mixtures in the same number of features; any covariance type.
    squared : bool, optional
        Return $\mathrm{MW}_2^2$ instead of $\mathrm{MW}_2$. (default: False)
    return_plan : bool, optional
        Also return the `(K_p, K_q)` optimal coupling between the components. (default: False)

    Returns
    -------
    torch.Tensor or (torch.Tensor, torch.Tensor)
        0-dimensional float64 tensor (and the coupling if `return_plan`).
    """
    wp, mp, sp = _gmm_parameters(gmm_p)
    wq, mq, sq = _gmm_parameters(gmm_q)
    if mp.shape[1] != mq.shape[1]:
        raise ValueError(f"The mixtures live in different dimensions ({mp.shape[1]} and {mq.shape[1]}).")
    wq, mq, sq = wq.to(wp.device), mq.to(wp.device), sq.to(wp.device)
    cost = _gaussian_w2_squared(mp, sp, mq, sq).clamp_min(0.0)
    plan = _transport_plan(cost.cpu().numpy(), wp.cpu().numpy(), wq.cpu().numpy())
    plan = torch.as_tensor(plan, dtype=torch.float64, device=cost.device)
    value = (plan * cost).sum().clamp_min(0.0)
    value = value if squared else value.sqrt()
    return (value, plan) if return_plan else value


# ======================================================================================================================
# Jensen-Shannon (Monte Carlo)
# ======================================================================================================================

def jensen_shannon_gmm(gmm_p, gmm_q, n_samples: int = 10000) -> torch.Tensor:
    r"""
    Jensen-Shannon divergence between two mixtures, in nats, estimated by Monte Carlo (Lin, 1991).

    $$ \mathrm{JS}(p,q)=\tfrac12\,\mathbb E_{x\sim p}\ln\frac{p(x)}{m(x)}+\tfrac12\,\mathbb E_{x\sim q}\ln\frac{q(x)}{m(x)},
       \qquad m=\tfrac12(p+q) $$

    Unlike KL it is symmetric and always finite and lies in $[0,\ln 2]$ (each Monte Carlo term is at most $\ln 2$, so the
    estimate respects the bound), but, like `ClusteringMetrics.kl_divergence_gmm`, it has noise of order
    $1/\sqrt{n_{\text{samples}}}$ and uses the global torch random state.

    Parameters
    ----------
    gmm_p, gmm_q : GaussianMixture
        Fitted mixtures (anything with `sample` and `score_samples`).
    n_samples : int, optional
        Number of samples drawn from each mixture. (default: 10000)

    Returns
    -------
    torch.Tensor
        0-dimensional float64 tensor.
    """
    def one_side(own, other):
        x, _ = own.sample(n_samples)
        as_own = x.to(device=own.means_.device, dtype=own.means_.dtype)
        as_other = x.to(device=other.means_.device, dtype=other.means_.dtype)
        log_own = own.score_samples(as_own).to(torch.float64)
        log_other = other.score_samples(as_other).to(torch.float64).to(log_own.device)
        log_mix = torch.logaddexp(log_own, log_other) - math.log(2.0)
        return (log_own - log_mix).mean()

    return 0.5 * one_side(gmm_p, gmm_q) + 0.5 * one_side(gmm_q, gmm_p)


# ======================================================================================================================
# Sample-based: Sinkhorn divergence, MMD, energy distance
# ======================================================================================================================

def _distances(u: torch.Tensor, v: Optional[torch.Tensor] = None) -> torch.Tensor:
    r"""Euclidean distances between the rows of `u` and `v` (of `u` with itself if `v` is None, with an exactly zero diagonal)."""
    # the default matrix-product formula loses the small distances to rounding (~1e-8 in float64), which would show
    # up as a nonzero distance between a sample and itself; the direct computation is exact
    if v is None:
        dist = torch.cdist(u, u, compute_mode="donot_use_mm_for_euclid_dist")
        return dist - torch.diag_embed(torch.diagonal(dist))
    return torch.cdist(u, v, compute_mode="donot_use_mm_for_euclid_dist")


def _as_points(x: torch.Tensor, name: str) -> torch.Tensor:
    x = torch.as_tensor(x)
    if x.dim() != 2:
        raise ValueError(f"`{name}` must have shape (n_samples, n_features), got {tuple(x.shape)}.")
    return x if x.is_floating_point() else x.to(torch.get_default_dtype())


def _weights(w: Optional[torch.Tensor], n: int, like: torch.Tensor, name: str) -> torch.Tensor:
    if w is None:
        return torch.full((n,), 1.0 / n, dtype=like.dtype, device=like.device)
    w = torch.as_tensor(w, dtype=like.dtype, device=like.device)
    if w.shape != (n,) or bool((w < 0).any()) or float(w.sum()) <= 0:
        raise ValueError(f"`{name}` must be {n} non-negative weights with a positive sum.")
    return w / w.sum()


def _entropic_ot(cost: torch.Tensor, a: torch.Tensor, b: torch.Tensor, epsilon: float, max_iter: int, tol: float,
                 name: str, symmetric: bool = False) -> torch.Tensor:
    r"""
    $\mathrm{OT}_\varepsilon(a,b)=\min_\pi\langle c,\pi\rangle+\varepsilon\,\mathrm{KL}(\pi\,|\,a\otimes b)$ by log-domain
    Sinkhorn iterations, returned as the dual objective at the converged potentials.

    The potentials are found without tracking gradients; the returned value is then recomputed with the cost attached, which
    is the envelope theorem: the dual objective is stationary in the potentials, so the gradient with respect to the cost
    (and so to the points) is the coupling. With `symmetric` (the cost is symmetric and `b is a`) the potentials are
    equal and iterated with the averaged update $f\leftarrow\frac12(f+T(f))$, which converges much faster than the alternating
    one on this problem (Feydy et al., 2019).
    """
    log_a, log_b = torch.log(a), torch.log(b)

    def update_f(g):  # f_i = -eps log sum_j b_j exp((g_j - c_ij) / eps): makes the rows of the coupling sum to a
        return -epsilon * torch.logsumexp(log_b[None, :] + (g[None, :] - cost) / epsilon, dim=1)

    def update_g(f):  # the same for the columns
        return -epsilon * torch.logsumexp(log_a[:, None] + (f[:, None] - cost) / epsilon, dim=0)

    with torch.no_grad():
        error = float("inf")
        if symmetric:
            f = torch.zeros_like(a)
            for _ in range(max_iter):
                f_t = update_f(f)
                # the coupling's row sums are a * exp((f - T(f)) / epsilon): their distance to `a`
                error = float((a * torch.expm1((f - f_t) / epsilon).abs()).sum())
                f = 0.5 * (f + f_t)
                if error < tol:
                    break
            g = f
            converged = error < tol
        else:
            g = torch.zeros_like(b)
            f = update_f(g)
            for _ in range(max_iter):
                g = update_g(f)  # the columns of the coupling now sum to b exactly
                f_next = update_f(g)
                # its row sums are a * exp((f - f_next) / epsilon): the distance of the coupling's marginal to `a`
                error = float((a * torch.expm1((f - f_next) / epsilon).abs()).sum())
                f = f_next
                if error < tol:
                    break
            converged = error < tol
        if not converged:
            warnings.warn(f"sinkhorn_divergence: the {name} problem did not converge in {max_iter} iterations (marginal "
                          f"error {error:.2e} > tol {tol:.0e}); raise `max_iter`, or use a larger `epsilon`.", RuntimeWarning,
                          stacklevel=3)
    f, g = f.detach(), g.detach()
    coupling = a[:, None] * b[None, :] * torch.exp((f[:, None] + g[None, :] - cost) / epsilon)
    return (a * f).sum() + (b * g).sum() - epsilon * (coupling.sum() - 1.0)


def sinkhorn_divergence(x: torch.Tensor, y: torch.Tensor, epsilon: Optional[float] = None, a: Optional[torch.Tensor] = None,
                        b: Optional[torch.Tensor] = None, max_iter: int = 1000, tol: Optional[float] = None) -> torch.Tensor:
    r"""
    Sinkhorn divergence between two samples: debiased entropic optimal transport with the squared Euclidean cost.

    With $c(x,y)=\|x-y\|^2$ and $\mathrm{OT}_\varepsilon(\alpha,\beta)=\min_\pi\langle c,\pi\rangle+\varepsilon\,
    \mathrm{KL}(\pi\,|\,\alpha\otimes\beta)$ over the couplings of $\alpha=\sum_ia_i\delta_{x_i}$ and
    $\beta=\sum_jb_j\delta_{y_j}$,

    $$ S_\varepsilon(\alpha,\beta)=\mathrm{OT}_\varepsilon(\alpha,\beta)-\tfrac12\mathrm{OT}_\varepsilon(\alpha,\alpha)
       -\tfrac12\mathrm{OT}_\varepsilon(\beta,\beta). $$

    The two self terms remove the bias of the entropic regularisation (Genevay, Peyre & Cuturi, 2018; Feydy et al., 2019):
    $S_\varepsilon\ge0$, it is $0$ exactly when $\alpha=\beta$ (Feydy et al., 2019, Theorem 1), it tends to the squared
    2-Wasserstein distance as $\varepsilon\to0$ and, for this cost, to the squared distance between the two means as
    $\varepsilon\to\infty$ (their eq. 4: an MMD with the kernel $-c$), and it needs no kernel bandwidth. The iterations are Sinkhorn's algorithm in the log domain (Cuturi, 2013), so small $\varepsilon$ does
    not underflow, and the result is differentiable with respect to `x` and `y` (and the weights). The cost matrices are dense,
    so memory is $O(nm+n^2+m^2)$; subsample large clouds.

    Compared with GeomLoss, `SamplesLoss('sinkhorn', p=2, blur=s)` uses the cost $\tfrac12\|x-y\|^2$ and
    $\varepsilon=s^2$, so `sinkhorn_divergence(x, y, epsilon=2 * s**2)` equals `2 * SamplesLoss(...)(x, y)`.

    Parameters
    ----------
    x, y : torch.Tensor
        Points, shapes `(n, d)` and `(m, d)`.
    epsilon : float, optional
        Entropic regularisation, in units of the squared distance. Smaller is closer to Wasserstein and slower. Default:
        5% of the mean squared distance between `x` and `y`.
    a, b : torch.Tensor, optional
        Nonnegative weights of the points (normalised to sum to 1); uniform by default.
    max_iter : int, optional
        Iteration cap of each of the three Sinkhorn problems. (default: 1000)
    tol : float, optional
        Stop when the coupling's row marginal is within `tol` of `a` in L1. A `RuntimeWarning` is raised if the cap is hit
        first. Default: 1e-9 for float64 points, 1e-5 for float32 (a tighter tolerance is below float32 rounding).

    Returns
    -------
    torch.Tensor
        0-dimensional tensor in the dtype of the points.
    """
    x, y = _as_points(x, "x"), _as_points(y, "y")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"`x` and `y` must have the same number of features, got {x.shape[1]} and {y.shape[1]}.")
    y = y.to(device=x.device, dtype=x.dtype)
    a, b = _weights(a, x.shape[0], x, "a"), _weights(b, y.shape[0], x, "b")
    if tol is None:
        tol = 1e-9 if x.dtype == torch.float64 else 1e-5
    c_xy, c_xx, c_yy = _distances(x, y) ** 2, _distances(x) ** 2, _distances(y) ** 2
    if epsilon is None:
        epsilon = 0.05 * float(c_xy.detach().mean())
    if not epsilon > 0:
        raise ValueError(f"`epsilon` must be positive, got {epsilon}.")
    ot_xy = _entropic_ot(c_xy, a, b, epsilon, max_iter, tol, "x-y")
    ot_xx = _entropic_ot(c_xx, a, a, epsilon, max_iter, tol, "x-x", symmetric=True)
    ot_yy = _entropic_ot(c_yy, b, b, epsilon, max_iter, tol, "y-y", symmetric=True)
    return ot_xy - 0.5 * ot_xx - 0.5 * ot_yy


def _median_bandwidth(x: torch.Tensor, y: torch.Tensor) -> float:
    dist = torch.pdist(torch.cat([x, y]))
    dist = dist[dist > 0].sort().values
    if dist.numel() == 0:
        return 1.0
    middle = (dist.numel() - 1) // 2
    return float(0.5 * (dist[middle] + dist[dist.numel() // 2]))  # the median; torch.median would take the lower of two middle values


def mmd(x: torch.Tensor, y: torch.Tensor, bandwidth: Optional[float] = None, unbiased: bool = False,
        squared: bool = True) -> torch.Tensor:
    r"""
    Maximum mean discrepancy between two samples with the Gaussian kernel $k(x,y)=\exp(-\|x-y\|^2/2\sigma^2)$
    (Gretton et al., 2012).

    $$ \mathrm{MMD}^2=\mathbb E\,k(X,X')+\mathbb E\,k(Y,Y')-2\,\mathbb E\,k(X,Y), $$

    estimated by the plug-in (V-statistic) averages, which are $\ge0$, or, with `unbiased=True`, by the U-statistic that leaves
    out the diagonal terms of the two within-sample averages (unbiased for $\mathrm{MMD}^2$, but it can be negative). For a
    characteristic kernel such as this one the MMD is zero only when the distributions are equal.

    Parameters
    ----------
    x, y : torch.Tensor
        Points, shapes `(n, d)` and `(m, d)`.
    bandwidth : float, optional
        Kernel width $\sigma$. Default: the median heuristic, the median distance between distinct points of the pooled sample.
    unbiased : bool, optional
        Use the unbiased U-statistic. (default: False)
    squared : bool, optional
        Return $\mathrm{MMD}^2$; otherwise its square root (clamped at 0). (default: True)

    Returns
    -------
    torch.Tensor
        0-dimensional tensor in the dtype of the points.
    """
    x, y = _as_points(x, "x"), _as_points(y, "y")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"`x` and `y` must have the same number of features, got {x.shape[1]} and {y.shape[1]}.")
    y = y.to(device=x.device, dtype=x.dtype)
    sigma = _median_bandwidth(x.detach(), y.detach()) if bandwidth is None else float(bandwidth)
    if not sigma > 0:
        raise ValueError(f"`bandwidth` must be positive, got {bandwidth}.")

    def kernel(dist):
        return torch.exp(-(dist ** 2) / (2.0 * sigma ** 2))

    m, n = x.shape[0], y.shape[0]
    k_xx, k_yy, k_xy = kernel(_distances(x)), kernel(_distances(y)), kernel(_distances(x, y))
    if unbiased:
        if m < 2 or n < 2:
            raise ValueError("The unbiased estimator needs at least two points in each sample.")
        term_x = (k_xx.sum() - k_xx.diagonal().sum()) / (m * (m - 1))
        term_y = (k_yy.sum() - k_yy.diagonal().sum()) / (n * (n - 1))
    else:
        term_x, term_y = k_xx.mean(), k_yy.mean()
    value = term_x + term_y - 2.0 * k_xy.mean()
    return value if squared else value.clamp_min(0.0).sqrt()


def energy_distance(x: torch.Tensor, y: torch.Tensor, unbiased: bool = False, squared: bool = False) -> torch.Tensor:
    r"""
    Energy distance between two samples (Szekely & Rizzo, 2013).

    $$ D^2(X,Y)=2\,\mathbb E\|X-Y\|-\mathbb E\|X-X'\|-\mathbb E\|Y-Y'\|\ \ge 0, \qquad D=\sqrt{D^2}, $$

    with the expectations replaced by sample averages of Euclidean distances (the V-statistic, which is $\ge0$; with
    `unbiased=True` the two within-sample averages leave out the zero diagonal, which can make the estimate negative).
    $D=0$ only for equal distributions, in any dimension, and there is nothing to tune. In one dimension $D$ is the
    distance `scipy.stats.energy_distance` returns. It is the MMD whose kernel is the negative Euclidean distance.

    Parameters
    ----------
    x, y : torch.Tensor
        Points, shapes `(n, d)` and `(m, d)`.
    unbiased : bool, optional
        Use the unbiased U-statistic for the within-sample terms. (default: False)
    squared : bool, optional
        Return $D^2$ instead of $D$. (default: False)

    Returns
    -------
    torch.Tensor
        0-dimensional tensor in the dtype of the points.
    """
    x, y = _as_points(x, "x"), _as_points(y, "y")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"`x` and `y` must have the same number of features, got {x.shape[1]} and {y.shape[1]}.")
    y = y.to(device=x.device, dtype=x.dtype)
    m, n = x.shape[0], y.shape[0]
    d_xy, d_xx, d_yy = _distances(x, y), _distances(x), _distances(y)
    if unbiased:
        if m < 2 or n < 2:
            raise ValueError("The unbiased estimator needs at least two points in each sample.")
        term_x, term_y = d_xx.sum() / (m * (m - 1)), d_yy.sum() / (n * (n - 1))
    else:
        term_x, term_y = d_xx.mean(), d_yy.mean()
    value = 2.0 * d_xy.mean() - term_x - term_y
    return value if squared else value.clamp_min(0.0).sqrt()
