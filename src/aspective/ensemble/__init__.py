"""Ensembles of trees and boosting variants."""

from ._arcing import ArcX4Classifier, MadaBoostClassifier
from ._gentleboost import GentleAdaBoostClassifier
from ._iterated_bagging import IteratedBaggingRegressor
from ._llf import LocalLinearForestRegressor
from ._logitboost import LogitBoostClassifier
from ._multiboost import MultiBoostClassifier
from ._oblique_forest import ObliqueRandomForestClassifier
from ._rotation_forest import RotationForestClassifier

__all__ = [
    "ArcX4Classifier",
    "GentleAdaBoostClassifier",
    "IteratedBaggingRegressor",
    "LocalLinearForestRegressor",
    "LogitBoostClassifier",
    "MadaBoostClassifier",
    "MultiBoostClassifier",
    "ObliqueRandomForestClassifier",
    "RotationForestClassifier",
]
