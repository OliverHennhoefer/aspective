from ._dann import DANNClassifier
from ._fuzzy_knn import FuzzyKNNClassifier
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
    "LocalMeanKNNClassifier",
    "LoessRegressor",
    "OptimallyWeightedNNClassifier",
    "PseudoNearestNeighborClassifier",
]
