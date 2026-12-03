r"""
Building blocks of gradient EM (`GaussianMixture(algorithm='gradient')`).

Gradient EM replaces the M-step, a closed-form maximisation of the expected complete-data log-likelihood

.. math::
    Q(\theta\mid\theta^{(t)})=\frac1n\sum_{i,k}r_{ik}\big[\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\Sigma_k)\big],
    \qquad r_{ik}=p(z_i=k\mid x_i,\theta^{(t)}),

by one (or a few) steps of a gradient-based optimiser on :math:`-Q` with the responsibilities held fixed
(Balakrishnan, Wainwright & Yu, 2017; Lange, 1995). The optimiser is any `torch.optim` optimiser. The parameters are
optimised in an unconstrained parametrisation so that every step stays valid:

- weights: logits, :math:`\pi=\operatorname{softmax}(a)`;
- means: free;
- covariances: a lower-triangular factor with log-diagonal (`full`, `tied_full`) or log-variances (`diag`, `spherical` and
  their tied versions), plus `reg_covar` on the diagonal, as in the M-step.

This module holds the parametrisation and the optimiser lookup; the loop itself is
`GaussianMixture._fit_single_run_gradient`.
"""
from typing import Callable, Dict, Tuple

import torch

SUPPORTED_COVARIANCE_TYPES = ('full', 'diag', 'spherical', 'tied_full', 'tied_diag', 'tied_spherical')

_OPTIMIZERS = {
    name.lower(): cls
    for name, cls in vars(torch.optim).items()
    if isinstance(cls, type) and issubclass(cls, torch.optim.Optimizer) and cls is not torch.optim.Optimizer
}


def resolve_optimizer(optimizer) -> Callable:
    r"""
    A function `(params, lr, kwargs) -> torch.optim.Optimizer` for the `optimizer` argument of `GaussianMixture`.

    `optimizer` is the name of a `torch.optim` optimiser (case-insensitive: `'sgd'`, `'adam'`, `'adamw'`, `'rmsprop'`,
    `'adagrad'`, `'lbfgs'`, ...), a `torch.optim.Optimizer` subclass (built as `cls(params, lr=lr, **kwargs)`), or a
    callable `params -> optimizer` that takes the learning rate and every other setting into its own hands.
    """
    if isinstance(optimizer, str):
        key = optimizer.lower()
        if key not in _OPTIMIZERS:
            raise ValueError(
                f"Unknown optimizer {optimizer!r}. Use the name of a torch.optim optimizer ({', '.join(sorted(_OPTIMIZERS))}), "
                "a torch.optim.Optimizer subclass, or a callable params -> optimizer."
            )
        cls = _OPTIMIZERS[key]
        return lambda params, lr, kwargs: cls(params, lr=lr, **kwargs)
    if isinstance(optimizer, type) and issubclass(optimizer, torch.optim.Optimizer):
        return lambda params, lr, kwargs: optimizer(params, lr=lr, **kwargs)
    if callable(optimizer):
        return lambda params, lr, kwargs: optimizer(params)
    raise TypeError(f"optimizer must be a name, a torch.optim.Optimizer subclass or a callable, got {type(optimizer)}.")


def _chol_to_param(cov: torch.Tensor, reg: float) -> torch.Tensor:
    # the factor of cov - reg*I when it is positive definite (so the parametrisation reproduces cov exactly), else of cov
    eye = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
    try:
        chol = torch.linalg.cholesky(cov - reg * eye)
    except RuntimeError:
        chol = torch.linalg.cholesky(cov)
    return torch.tril(chol, -1) + torch.diag_embed(torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)))


def _param_to_cov(a: torch.Tensor, reg: float) -> torch.Tensor:
    chol = torch.tril(a, -1) + torch.diag_embed(torch.exp(torch.diagonal(a, dim1=-2, dim2=-1)))
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    return chol @ chol.transpose(-1, -2) + reg * eye


def to_unconstrained(covariance_type: str, weights: torch.Tensor, means: torch.Tensor, covariances: torch.Tensor,
                     reg: float) -> Dict[str, torch.Tensor]:
    r"""Leaf tensors (requires_grad) holding the unconstrained parameters of a mixture."""
    if covariance_type not in SUPPORTED_COVARIANCE_TYPES:
        raise NotImplementedError(
            f"algorithm='gradient' supports covariance_type in {SUPPORTED_COVARIANCE_TYPES}, got {covariance_type!r}."
        )
    cov = covariances.detach()
    if covariance_type in ('full', 'tied_full'):
        shape_param = _chol_to_param(cov, reg)
    else:  # diag, spherical and the tied versions are all log-variances
        shape_param = torch.log(torch.clamp(cov - reg, min=1e-12))
    params = {
        'logits': torch.log(weights.detach() + 1e-20),
        'means': means.detach().clone(),
        'cov': shape_param.clone(),
    }
    return {k: v.clone().requires_grad_(True) for k, v in params.items()}


def to_constrained(covariance_type: str, params: Dict[str, torch.Tensor], reg: float) -> Tuple[torch.Tensor, ...]:
    r"""`(weights, means, covariances)` in the shapes `GaussianMixture` stores, as differentiable functions of `params`."""
    weights = torch.softmax(params['logits'], dim=0)
    if covariance_type in ('full', 'tied_full'):
        cov = _param_to_cov(params['cov'], reg)
    else:
        cov = torch.exp(params['cov']) + reg
    return weights, params['means'], cov
