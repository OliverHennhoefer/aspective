from ._fuzzy_svm import FuzzySVC
from ._kfd import KernelFisherDiscriminant
from ._lssvm import LSSVMClassifier
from ._proximal import ProximalSVC
from ._rvm import RelevanceVectorRegressor
from ._weighted_lssvm import WeightedLSSVMRegressor

__all__ = [
    "FuzzySVC",
    "KernelFisherDiscriminant",
    "LSSVMClassifier",
    "ProximalSVC",
    "RelevanceVectorRegressor",
    "WeightedLSSVMRegressor",
]
