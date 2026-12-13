"""Ensembles of trees and boosting variants."""

from ._gentleboost import GentleAdaBoostClassifier
from ._llf import LocalLinearForestRegressor
from ._logitboost import LogitBoostClassifier
from ._multiboost import MultiBoostClassifier
from ._rotation_forest import RotationForestClassifier

__all__ = [
    "GentleAdaBoostClassifier",
    "LocalLinearForestRegressor",
    "LogitBoostClassifier",
    "MultiBoostClassifier",
    "RotationForestClassifier",
]
