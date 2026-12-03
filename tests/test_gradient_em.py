"""Gradient EM (`GaussianMixture(algorithm='gradient')`): the maths it rests on, the options it supports and the ones it refuses."""
import warnings

import pytest
import torch

from tgmm import GaussianMixture
from tgmm._gradient_em import SUPPORTED_COVARIANCE_TYPES, resolve_optimizer, to_constrained, to_unconstrained

F64 = torch.float64


def make_data(d=2, n=500, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, d, generator=g, dtype=F64)
    b = torch.randn(n // 2, d, generator=g, dtype=F64) * 0.7 + 3.0
    return torch.cat([a, b])


def model(covariance_type="full", d=2, algorithm="em", **kw):
    kw.setdefault("max_iter", 400)
    return GaussianMixture(n_features=d, n_components=2, covariance_type=covariance_type, init_means="kmeans", random_state=0,
                           device="cpu", algorithm=algorithm, **kw)


def fit_quiet(gmm, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gmm.fit(X)


# ----------------------------------------------------------------------------------------------------------------- the maths

@pytest.mark.parametrize("covariance_type", SUPPORTED_COVARIANCE_TYPES)
def test_gradient_of_q_at_the_current_parameters_is_the_gradient_of_the_mean_log_likelihood(covariance_type):
    # Fisher's identity: grad_theta Q(theta | theta_t) at theta = theta_t equals grad_theta of the log-likelihood, in any parametrisation
    X = make_data()
    gmm = fit_quiet(model(covariance_type, max_iter=3), X)
    reg = gmm.reg_covar
    params = to_unconstrained(covariance_type, gmm.weights_, gmm.means_, gmm.covariances_, reg)
    with torch.no_grad():
        resp, _ = gmm._e_step(X)

    def log_joint():
        w, mu, cov = to_constrained(covariance_type, params, reg)
        gmm.weights_, gmm.means_, gmm.covariances_ = w, mu, cov
        return gmm._component_log_prob(X) + torch.log(w).unsqueeze(0)

    q = (resp * log_joint()).sum() / X.shape[0]
    grad_q = torch.autograd.grad(q, list(params.values()))
    ll = torch.logsumexp(log_joint(), dim=1).mean()
    grad_ll = torch.autograd.grad(ll, list(params.values()))
    for gq, gl in zip(grad_q, grad_ll):
        assert torch.allclose(gq, gl, atol=1e-9, rtol=1e-7)


def test_a_preconditioned_gradient_step_on_q_is_the_em_step_for_the_means():
    # d(-Q)/d mu_k = -(n_k / n) Sigma_k^{-1} (ybar_k - mu_k), so mu_k + (n / n_k) Sigma_k * grad Q = ybar_k: the M-step mean
    X = make_data()
    gmm = fit_quiet(model("full", max_iter=2), X)
    with torch.no_grad():
        resp, _ = gmm._e_step(X)
    mu = gmm.means_.clone().requires_grad_(True)
    cov = gmm.covariances_.clone()
    w = gmm.weights_.clone()
    gmm.means_ = mu
    q = (resp * (gmm._component_log_prob(X) + torch.log(w).unsqueeze(0))).sum() / X.shape[0]
    (grad,) = torch.autograd.grad(q, mu)
    n_k = resp.sum(0)
    stepped = mu.detach() + (X.shape[0] / n_k)[:, None] * torch.einsum("kij,kj->ki", cov, grad)
    em_means = (resp.T @ X) / n_k[:, None]
    assert torch.allclose(stepped, em_means, atol=1e-9)


@pytest.mark.parametrize("covariance_type", SUPPORTED_COVARIANCE_TYPES)
def test_the_parametrisation_round_trips_the_stored_parameters(covariance_type):
    X = make_data()
    gmm = fit_quiet(model(covariance_type, max_iter=5), X)
    params = to_unconstrained(covariance_type, gmm.weights_, gmm.means_, gmm.covariances_, gmm.reg_covar)
    w, mu, cov = to_constrained(covariance_type, params, gmm.reg_covar)
    assert torch.allclose(w, gmm.weights_, atol=1e-9) and torch.allclose(mu, gmm.means_)
    assert cov.shape == gmm.covariances_.shape and torch.allclose(cov, gmm.covariances_, atol=1e-8)


# ----------------------------------------------------------------------------------------------------------------- the fits

@pytest.mark.parametrize("covariance_type", SUPPORTED_COVARIANCE_TYPES)
def test_gradient_em_reaches_the_em_optimum_for_every_supported_covariance_type(covariance_type):
    X = make_data()
    em = fit_quiet(model(covariance_type, max_iter=500, tol=1e-10), X)
    gem = fit_quiet(model(covariance_type, algorithm="gradient", optimizer="adam", lr=0.05, max_iter=3000, tol=1e-12), X)
    assert gem.log_likelihood_history_[0] == pytest.approx(em.log_likelihood_history_[0], abs=1e-9)  # the same start
    assert gem.lower_bound_ == pytest.approx(em.lower_bound_, abs=2e-3)
    assert not any(t.requires_grad for t in (gem.weights_, gem.means_, gem.covariances_))
    assert float(gem.weights_.sum()) == pytest.approx(1.0, abs=1e-6)


def test_gradient_em_works_with_a_class_a_factory_lbfgs_and_optimizer_kwargs():
    X = make_data()
    em = fit_quiet(model(max_iter=500, tol=1e-10), X)
    variants = {
        "class": dict(optimizer=torch.optim.Adam, lr=0.05),
        "sgd with momentum": dict(optimizer="sgd", lr=0.2, optimizer_kwargs={"momentum": 0.8}),
        "factory": dict(optimizer=lambda params: torch.optim.RMSprop(params, lr=0.02)),
        "lbfgs (closure)": dict(optimizer="lbfgs", lr=1.0, inner_steps=1),
        "inner steps": dict(optimizer="sgd", lr=0.5, inner_steps=5),
    }
    for name, kw in variants.items():
        gem = fit_quiet(model(algorithm="gradient", max_iter=2000, tol=1e-10, **kw), X)
        assert gem.lower_bound_ == pytest.approx(em.lower_bound_, abs=5e-3), name


def test_gradient_em_with_a_large_learning_rate_stops_at_finite_parameters_and_warns():
    X = make_data()
    gmm = model(algorithm="gradient", optimizer="sgd", lr=1e6, max_iter=50)
    with pytest.warns(RuntimeWarning, match="non-finite"):
        gmm.fit(X)
    assert torch.isfinite(gmm.means_).all() and torch.isfinite(gmm.covariances_).all() and not gmm.converged_
    assert gmm.log_likelihood_history_.shape[0] >= 1


def test_gradient_em_supports_annealing_and_chunked_data():
    X = make_data()
    plain = fit_quiet(model(algorithm="gradient", lr=0.05, max_iter=300), X)
    chunked = fit_quiet(model(algorithm="gradient", lr=0.05, max_iter=300, batch_size=137), X)
    assert chunked.lower_bound_ == pytest.approx(plain.lower_bound_, abs=1e-4)  # chunking is exact
    annealed = fit_quiet(model(algorithm="gradient", lr=0.05, max_iter=300, temperature=(0.5, 20)), X)
    assert annealed.annealing_schedule_ is not None and annealed.annealing_schedule_[0] == pytest.approx(0.5)


def test_predict_score_and_save_work_after_a_gradient_fit(tmp_path):
    X = make_data()
    gem = fit_quiet(model(algorithm="gradient", optimizer="sgd", lr=0.5, optimizer_kwargs={"momentum": 0.5}, inner_steps=2, max_iter=100), X)
    assert gem.predict(X).shape == (X.shape[0],) and torch.isfinite(gem.predict_proba(X)).all()
    state = gem.save_state_dict()
    assert (state["optimizer"], state["lr"], state["inner_steps"], state["optimizer_kwargs"]) == ("sgd", 0.5, 2, {"momentum": 0.5})
    other = GaussianMixture(n_features=2, n_components=2, device="cpu")
    other.load_state_dict(state)
    assert (other.algorithm, other.optimizer, other.lr, other.inner_steps) == ("gradient", "sgd", 0.5, 2)


# ------------------------------------------------------------------------------------------------------- what it refuses

def test_gradient_em_refuses_options_it_would_silently_ignore():
    X = make_data()
    prior = dict(weight_concentration_prior=torch.ones(2))
    bad_constructions = {
        "priors": dict(**prior),
        "weight bounds": dict(weight_bounds=(0.1, 0.9)),
        "fixed weights": dict(weight_bounds={'fixed': torch.tensor([0.5, 0.5])}),
        "mean bounds": dict(mean_bounds=(-5.0, 5.0)),
        "covariance bounds": dict(covariance_bounds=(0.1, 5.0)),
        "frozen components": dict(frozen_components=[0]),
        "step size": dict(step_size="auto"),
        "a GPCM code": dict(covariance_type="VEV"),
    }
    for name, extra in bad_constructions.items():
        kw = dict(n_features=2, n_components=2, algorithm="gradient", device="cpu")
        kw.update(extra)
        with pytest.raises((NotImplementedError, ValueError)):
            GaussianMixture(**kw)
    with pytest.raises(NotImplementedError, match="sample_weight"):
        model(algorithm="gradient").fit(X, sample_weight=0.5 + torch.rand(X.shape[0], dtype=F64))  # all-ones would count as unweighted
    with pytest.raises(ValueError, match="Gibbs"):
        GaussianMixture(n_features=2, n_components=None, algorithm="gradient", device="cpu")


def test_the_optimizer_options_are_validated_early():
    with pytest.raises(ValueError, match="Unknown optimizer"):
        GaussianMixture(n_features=2, n_components=2, algorithm="gradient", optimizer="adamm", device="cpu")
    with pytest.raises(TypeError):
        GaussianMixture(n_features=2, n_components=2, algorithm="gradient", optimizer=3, device="cpu")
    with pytest.raises(ValueError, match="lr"):
        GaussianMixture(n_features=2, n_components=2, algorithm="gradient", lr=0.0, device="cpu")
    with pytest.raises(ValueError, match="inner_steps"):
        GaussianMixture(n_features=2, n_components=2, algorithm="gradient", inner_steps=0, device="cpu")
    assert callable(resolve_optimizer("SGD")) and callable(resolve_optimizer(torch.optim.Adam))


def test_an_optimizer_factory_receives_logits_means_and_covariance_parameters_in_that_order():
    X = make_data()
    seen = []

    def factory(params):
        seen.append([tuple(p.shape) for p in params])
        return torch.optim.Adam(params, lr=0.05)

    fit_quiet(model(algorithm="gradient", optimizer=factory, max_iter=2), X)
    assert seen and seen[0] == [(2,), (2, 2), (2, 2, 2)]  # K logits, (K, d) means, (K, d, d) Cholesky factors of the 'full' covariances
