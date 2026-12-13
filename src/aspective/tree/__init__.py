"""Decision and model trees."""

from ._lmt import LogisticModelTreeClassifier
from ._m5 import M5ModelTreeRegressor

__all__ = ["LogisticModelTreeClassifier", "M5ModelTreeRegressor"]
