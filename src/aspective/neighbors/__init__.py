from ._dann import DANNClassifier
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
from ._loess import LoessRegressor
from ._mlm_khnn import MLMKHNNClassifier

__all__ = [
    "AdaptiveKNNClassifier",
    "DANNClassifier",
    "DistanceWeightedKNNClassifier",
    "EditedNNClassifier",
    "FuzzyKNNClassifier",
    "HubnessFuzzyKNNClassifier",
    "KNCNClassifier",
    "LMKNCNClassifier",
    "LocalMeanKNNClassifier",
    "LoessRegressor",
    "MLMKHNNClassifier",
    "OptimallyWeightedNNClassifier",
    "PseudoNearestNeighborClassifier",
]
