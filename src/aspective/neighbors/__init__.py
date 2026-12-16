from ._dann import DANNClassifier
from ._edited import EditedNNClassifier
from ._enn import ENNClassifier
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
from ._shrunken_centroids import NearestShrunkenCentroidClassifier

__all__ = [
    "AdaptiveKNNClassifier",
    "DANNClassifier",
    "DistanceWeightedKNNClassifier",
    "ENNClassifier",
    "EditedNNClassifier",
    "FuzzyKNNClassifier",
    "HubnessFuzzyKNNClassifier",
    "KNCNClassifier",
    "LMKNCNClassifier",
    "LocalMeanKNNClassifier",
    "LoessRegressor",
    "NearestShrunkenCentroidClassifier",
    "OptimallyWeightedNNClassifier",
    "PseudoNearestNeighborClassifier",
]
