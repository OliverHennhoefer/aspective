from ._dann import DANNClassifier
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
from ._loess import LoessRegressor

__all__ = [
    "AdaptiveKNNClassifier",
    "DANNClassifier",
    "DistanceWeightedKNNClassifier",
    "FuzzyKNNClassifier",
    "HubnessFuzzyKNNClassifier",
    "KNCNClassifier",
    "LocalMeanKNNClassifier",
    "LoessRegressor",
    "OptimallyWeightedNNClassifier",
    "PseudoNearestNeighborClassifier",
]
