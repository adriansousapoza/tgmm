__version__ = "0.5.0"

from .gmm import GaussianMixture
from .gmm_init import GMMInitializer
from .hdbscan import HDBSCAN
from .metrics import ClusteringMetrics
from .mixtures import BaseMixture, ConditionalGaussianMixture
from .model_selection import ModelSelectionResult, select_model
from .semi_supervised import PositiveUnlabeledMixture
from .stats import SufficientStats
from .divergences import (
    l2_distance_gmm, cauchy_schwarz_divergence_gmm, mixture_wasserstein_gmm, jensen_shannon_gmm,
    sinkhorn_divergence, mmd, energy_distance,
)
from .plotting import (
    plot_gmm, dynamic_figsize, match_predicted_to_true_labels,
    confidence_ellipse_std_devs, gmm_proxy,
    CATEGORICAL_PALETTE, SEQUENTIAL_CMAP, STATUS_CRITICAL, STATUS_OK,
)
from .synthetic_data import generate_gmm_data