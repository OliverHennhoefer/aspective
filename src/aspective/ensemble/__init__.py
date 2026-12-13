"""Ensembles of trees and boosting variants."""

from ._cforest import ConditionalInferenceForestClassifier, ConditionalInferenceForestRegressor
from ._drf import DistributionalRandomForestRegressor
from ._gentleboost import GentleAdaBoostClassifier
from ._llf import LocalLinearForestRegressor
from ._logitboost import LogitBoostClassifier
from ._multiboost import MultiBoostClassifier
from ._rotation_forest import RotationForestClassifier

__all__ = [
    "ConditionalInferenceForestClassifier",
    "ConditionalInferenceForestRegressor",
    "DistributionalRandomForestRegressor",
    "GentleAdaBoostClassifier",
    "LocalLinearForestRegressor",
    "LogitBoostClassifier",
    "MultiBoostClassifier",
    "RotationForestClassifier",
]
