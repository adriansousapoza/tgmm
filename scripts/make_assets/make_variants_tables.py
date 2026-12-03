"""The numbers behind the tables of tutorial 08 (notebooks/assets/variants_tables.json).

    python scripts/make_assets/make_variants_tables.py        # from the repository root; or: make assets

The tables compare EM and its variants on the 1-D example of tutorial 01 from the introduction's bad start and from a k-means start. Running
them takes about two minutes, and the published tutorial is built with the reduced ``TGMM_DOCS_FAST`` budgets, so the notebook only *loads* this
file (like the videos) and the page shows the same full-budget numbers in every build. The settings are those of the videos
(``make_variants_1d_videos.py``): float64, the same data, the same start, the same two-phase SAEM step size.

Every fit uses ``tol=1e-30``, so that the budget, not the stopping rule, ends a run (a run stops early only when the mean log-likelihood repeats
exactly); the stopping rules have a table of their own at the end. "Reaches the optimum" means: the mean log-likelihood of an iteration is within
0.005 of EM's final one.
"""
import json
import pathlib
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # make_variants_1d_videos (it puts notebooks/ on the path)

import make_variants_1d_videos as v  # noqa: E402
from tgmm import GaussianMixture  # noqa: E402
from tutorial_data import default_1d_start  # noqa: E402

warnings.filterwarnings("ignore")

X = v.X
NEAR = v.NEAR
BUDGET, SEM_SWEEPS, N_SEEDS, GRAD_BUDGET, EPOCHS, DAEM_BUDGET = 1500, 1000, 6, 1500, 100, 2500
OUT = v.ROOT / "notebooks" / "assets" / "variants_tables.json"


def fit1d(start="intro", **kw):
    """Three components on the 1-D example from the introduction's start (``'intro'``) or from k-means (``'kmeans'``)."""
    opts = dict(n_features=1, n_components=3, covariance_type="full", device="cpu", tol=1e-30, max_iter=BUDGET)
    if start == "intro":
        means, variances, weights = default_1d_start()
        opts.update(init_means=torch.tensor(means, dtype=torch.float64), init_covariances=torch.tensor(variances, dtype=torch.float64),
                    init_weights=torch.tensor(weights, dtype=torch.float64))
    else:
        opts.update(init_means="kmeans", random_state=0)
    opts.update(kw)
    return GaussianMixture(**opts).fit(X)


def adam_logit_lr(logit_lr, lr):
    """Adam with a smaller learning rate for the weight logits (the optimiser receives [logits, means, covariance parameters])."""
    def make(params):
        return torch.optim.Adam([{"params": params[:1], "lr": logit_lr}, {"params": params[1:], "lr": lr}])
    return make


SPECS = {  # the settings of the videos, and of the tables of the tutorial
    "em": {},
    "cem": dict(algorithm="cem"),
    "sem": dict(algorithm="sem", random_state=v.SEED, max_iter=SEM_SWEEPS),
    "daem": dict(temperature=v.DAEM_TEMPERATURE),
    "saem_default": dict(algorithm="saem", random_state=v.SEED),
    "saem_two_phase": dict(algorithm="saem", random_state=v.SEED, step_size=v.saem_step_size),
    "online_auto": dict(batch_size=250, step_size="auto", max_iter=EPOCHS, random_state=0),
    "online_constant": dict(batch_size=250, step_size=0.1, max_iter=EPOCHS, random_state=0),
    "adam": dict(algorithm="gradient", optimizer="adam", lr=0.05, max_iter=GRAD_BUDGET),
    "adam_small_logit_lr": dict(algorithm="gradient", optimizer=adam_logit_lr(0.001, 0.05), max_iter=GRAD_BUDGET),
    "sgd_small": dict(algorithm="gradient", optimizer="sgd", lr=0.5, max_iter=GRAD_BUDGET),
    "sgd_large": dict(algorithm="gradient", optimizer="sgd", lr=2.0, max_iter=GRAD_BUDGET),
    "sgd_diverges": dict(algorithm="gradient", optimizer="sgd", lr=3.0, max_iter=GRAD_BUDGET),
    "lbfgs": dict(algorithm="gradient", optimizer="lbfgs", lr=0.5, max_iter=GRAD_BUDGET),
}


def history(gmm):
    return gmm.log_likelihood_history_.numpy()


def record(gmm, optimum, first_from=0):
    h = history(gmm)
    near = np.nonzero(h[first_from:] >= optimum - NEAR)[0]
    return dict(ll=float(gmm.lower_bound_), n_iter=int(gmm.n_iter_), history_length=len(h), first=int(near[0]) + first_from if len(near) else None,
                weights=gmm.weights_.tolist(), means=gmm.means_.squeeze(-1).tolist(), stds=gmm.covariances_[:, 0, 0].sqrt().tolist(),
                min_weight=float(gmm.weights_.min()))


def main():
    reference = fit1d("intro", max_iter=3000)  # EM to (near) float64 precision
    optimum = float(reference.lower_bound_)
    h_em = history(reference)
    single = float(torch.distributions.Normal(X.mean(), X.std(unbiased=False)).log_prob(X).mean())
    rule = fit1d("intro", tol=1e-10, max_iter=3000)  # EM stopped by the library's default kind of rule
    meta = dict(optimum_ll=optimum, near=NEAR, single_gaussian_ll=single, em_ll0=float(h_em[0]), em_ll1=float(h_em[1]), em_ll100=float(h_em[100]),
                em_ll200=float(h_em[200]), em_iterations_tol_1e_10=int(rule.n_iter_), em_iterations_until_ll_repeats=int(reference.n_iter_),
                budgets=dict(budget=BUDGET, sem_sweeps=SEM_SWEEPS, seeds=N_SEEDS, gradient=GRAD_BUDGET, epochs=EPOCHS, daem=DAEM_BUDGET))
    # the first iteration at which |LL change| < 1e-9, the rule that stops the introduction's recording (in float32 it fires after 399)
    steps = np.nonzero(np.abs(np.diff(h_em)) < 1e-9)[0]
    meta["em_iterations_intro_rule_float64"] = int(steps[0]) + 1 if len(steps) else None
    print("optimum", optimum, meta["em_iterations_tol_1e_10"], meta["em_iterations_intro_rule_float64"])

    fits = {}
    for key, spec in SPECS.items():
        for start in ("intro", "kmeans"):
            gmm = fit1d(start, **spec)
            fits[f"{key}|{start}"] = record(gmm, optimum, first_from=30 if key == "daem" else 0)  # the first 30 DAEM values are tempered
            print(key, start, fits[f"{key}|{start}"]["ll"], fits[f"{key}|{start}"]["first"], flush=True)

    sem_seeds = []
    for seed in range(N_SEEDS):
        best = fit1d("intro", algorithm="sem", random_state=seed, max_iter=SEM_SWEEPS)
        mean = fit1d("intro", algorithm="sem", random_state=seed, max_iter=SEM_SWEEPS, sem_estimate="mean")
        sem_seeds.append(dict(seed=seed, first=record(best, optimum)["first"], ll_best=float(best.lower_bound_), ll_mean=float(mean.lower_bound_)))

    # DAEM at several starting temperatures, recorded like the video (no stopping rule at all: the library's own rule would end the two coldest
    # runs where the three components have merged, which is also reported)
    daem_beta0 = []
    for beta0 in (0.95, 0.9, 0.7, 0.5, 0.3):
        run = v.record_daem(DAEM_BUDGET, temperature=(beta0, 30))
        near = np.nonzero(run.ll[30:] >= optimum - NEAR)[0]
        after_annealing = np.ptp(run.at(30)["means"])
        library = fit1d("intro", temperature=(beta0, 30), max_iter=DAEM_BUDGET, tol=1e-10)
        daem_beta0.append(dict(beta0=beta0, spread_after_annealing=float(after_annealing), first=int(near[0]) + 30 if len(near) else None,
                               ll=float(run.ll[-1]), iterations=run.n_iterations, library_tol_1e_10_iterations=int(library.n_iter_)))

    stopping = []
    for start in ("intro", "kmeans"):
        best_ll = float(fit1d(start, tol=1e-12, max_iter=3000).lower_bound_)
        for tol in (1e-3, 1e-4, 1e-5, 1e-6):
            relative = fit1d(start, tol=tol, convergence="relative", max_iter=3000)
            aitken = fit1d(start, tol=tol, convergence="aitken", max_iter=3000)
            stopping.append(dict(start=start, tol=tol, relative_iterations=int(relative.n_iter_), relative_gap=best_ll - float(relative.lower_bound_),
                                 aitken_iterations=int(aitken.n_iter_), aitken_gap=best_ll - float(aitken.lower_bound_)))

    # CEM started from EM's own optimum: does it stay (then the bias is not the start's) or move (the bias of the classification likelihood)?
    cem_from_em = GaussianMixture(n_features=1, n_components=3, covariance_type="full", device="cpu", tol=1e-30, max_iter=500, algorithm="cem",
                                  init_means=reference.means_.clone(), init_covariances=reference.covariances_.clone(),
                                  init_weights=reference.weights_.clone()).fit(X)
    # the first C-step and the fixed point of CEM from the introduction's start (its video starts from k-means instead)
    cem_bad = v.record_cem(100, "intro")
    last = cem_bad.at(cem_bad.n_iterations)
    cem_intro_start = dict(nk_first=cem_bad.at(0)["fed"].sum(axis=0).tolist(), iterations=cem_bad.n_iterations, ll=float(cem_bad.ll[-1]),
                           weights=last["weights"].tolist(), stds=last["stds"].tolist())
    out = dict(meta=meta, fits=fits, sem_seeds=sem_seeds, daem_beta0=daem_beta0, stopping=stopping, cem_from_em_optimum=record(cem_from_em, optimum),
               cem_intro_start=cem_intro_start)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
