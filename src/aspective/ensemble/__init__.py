"""Ensembles of trees and boosting variants."""

from ._arcing import ArcX4Classifier, AveBoost2Classifier, MadaBoostClassifier
from ._forest_rc import ForestRCClassifier
from ._gentleboost import GentleAdaBoostClassifier
from ._iterated_bagging import IteratedBaggingRegressor
from ._ivote import IvoteClassifier
from ._llf import LocalLinearForestRegressor
from ._logitboost import LogitBoostClassifier
from ._modestboost import ModestAdaBoostClassifier
from ._multiboost import MultiBoostClassifier
from ._oblique_forest import ObliqueRandomForestClassifier
from ._ordered_bagging import OrderedBaggingClassifier
from ._rotation_forest import RotationForestClassifier
from ._rotboost import RotBoostClassifier
from ._rp_ensemble import RandomProjectionEnsembleClassifier
from ._rulefit import RuleFitRegressor

__all__ = [
    "ArcX4Classifier",
    "AveBoost2Classifier",
    "ForestRCClassifier",
    "GentleAdaBoostClassifier",
    "IteratedBaggingRegressor",
    "IvoteClassifier",
    "LocalLinearForestRegressor",
    "LogitBoostClassifier",
    "MadaBoostClassifier",
    "ModestAdaBoostClassifier",
    "MultiBoostClassifier",
    "ObliqueRandomForestClassifier",
    "OrderedBaggingClassifier",
    "RandomProjectionEnsembleClassifier",
    "RotBoostClassifier",
    "RotationForestClassifier",
    "RuleFitRegressor",
]
