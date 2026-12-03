"""The default dataset shared by the tutorials: four 2-D Gaussian blobs.

Tutorial 01 (Introduction) builds and explains this dataset; every later tutorial that needs "the four blobs" imports it from here, so the
settings live in one place and the later notebooks need no data section of their own::

    from tutorial_data import make_default_data
    X_tensor, y_tensor = make_default_data(SEED, device=device)

This is a plain module, not a notebook (it is not listed in the tutorial nav and is not exported to the docs).
"""
import numpy as np

from tgmm import generate_gmm_data

N_SAMPLES = [800, 200, 1000, 1000]
CENTERS = [np.array([0, 2]), np.array([2, -2]), np.array([0, 0]), np.array([2, 2])]
COVS = [
    np.eye(2),                              # spherical covariance
    0.25 * np.eye(2),                       # spherical covariance, small and with few points
    np.array([[4.0, 0.0], [0.0, 0.25]]),    # diagonal covariance, elongated along x
    np.array([[0.29, 1.1], [1.1, 4.25]]),   # full covariance: very elongated and tilted (correlation 0.99)
]
# These are the blobs the tutorials have always shown (an earlier version of generate_gmm_data sampled with Z @ cov, so the matrices
# requested then, 1.0*I, 0.5*I, [[2, 0], [0, 0.5]] and [[0.2, 0.5], [0.5, 2]], really produced cov.T @ cov: the matrices above).


def default_blobs():
    """(centers, covs, n_samples) of the default four blobs, as fresh copies."""
    return [c.copy() for c in CENTERS], [S.copy() for S in COVS], list(N_SAMPLES)


def make_default_data(seed, device='cpu'):
    """Draw the default dataset with ``generate_gmm_data``: ``(X_tensor, y_tensor)``, seeded so the same ``seed`` gives the same points."""
    centers, covs, n_samples = default_blobs()
    return generate_gmm_data(centers, covs, n_samples, device=device, random_state=seed)


# ---- the 1-D example of tutorial 01 (section "A 1-D Example"): three Gaussians and a deliberately bad start ----
SEED_1D = 0
REAL_MEANS_1D = [-2, 2, 6]
REAL_STDS_1D = [2, 1, 3]
SIZES_1D = [2000, 1000, 3000]
START_MEANS_1D = [9.5, 10.0, 10.5]  # all three components start close together, far from two of the true ones ...
START_STD_1D = 2.5                  # ... with a shared, overly wide standard deviation
START_WEIGHTS_1D = [0.33, 0.33, 0.33]


def default_1d_data(seed=SEED_1D):
    """The 1-D data of tutorial 01 as a NumPy array: a fixed slice of a seeded stream of standard normals, so the draws never depend on
    what else is drawn (tutorial 01 builds the same array inline)."""
    z = np.random.RandomState(seed).standard_normal(12000)[6000:]
    parts, start = [], 0
    for mean, std, size in zip(REAL_MEANS_1D, REAL_STDS_1D, SIZES_1D):
        parts.append(mean + std * z[start:start + size])
        start += size
    return np.concatenate(parts)


def default_1d_start():
    """``(means, variances, weights)`` of the bad start of tutorial 01, as the NumPy arrays ``GaussianMixture`` takes as ``init_*``."""
    k = len(START_MEANS_1D)
    return (np.array(START_MEANS_1D, dtype=float).reshape(k, 1), np.full((k, 1, 1), START_STD_1D ** 2), np.array(START_WEIGHTS_1D, dtype=float))
