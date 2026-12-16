from ._center_based import CenterBasedNNClassifier
from ._dann import DANNClassifier
from ._dual_weighted import DualWeightedKNNClassifier
from ._edited import EditedNNClassifier
from ._fuzzy_knn import FuzzyKNNClassifier
from ._hubness import HubnessFuzzyKNNClassifier
from ._kncn import KNCNClassifier
from ._knn_variants import (
    AdaptiveKNNClassifier,
    DistanceWeightedKNNClassifier,
    LocalMeanKNNClassifier,
    OptimallyWeightedNNClassifier,
    PseudoNearestNeighborClassifier,
)
from ._lmkncn import LMKNCNClassifier
from ._local_mean_variants import LMKHNCNClassifier, LMPNNClassifier
from ._loess import LoessRegressor
from ._mlm_khnn import MLMKHNNClassifier
from ._specht import GeneralRegressionNNRegressor, ProbabilisticNNClassifier

__all__ = [
    "AdaptiveKNNClassifier",
    "CenterBasedNNClassifier",
    "DANNClassifier",
    "DistanceWeightedKNNClassifier",
    "DualWeightedKNNClassifier",
    "EditedNNClassifier",
    "FuzzyKNNClassifier",
    "GeneralRegressionNNRegressor",
    "HubnessFuzzyKNNClassifier",
    "KNCNClassifier",
    "LMKHNCNClassifier",
    "LMKNCNClassifier",
    "LMPNNClassifier",
    "LocalMeanKNNClassifier",
    "LoessRegressor",
    "MLMKHNNClassifier",
    "OptimallyWeightedNNClassifier",
    "ProbabilisticNNClassifier",
    "PseudoNearestNeighborClassifier",
]
