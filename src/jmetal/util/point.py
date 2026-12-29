from abc import ABC, abstractmethod
from collections.abc import Iterable

"""
.. module:: point
   :platform: Unix, Windows
   :synopsis: implementation of points of n-dimensions (e.g, ideal point, nadir point, etc.

.. moduleauthor:: Antonio J. Nebro <antonio@lcc.uma.es>
"""


class Point(ABC):
    @abstractmethod
    def update(self, vector: Iterable[float]) -> None:
        pass


class IdealPoint(Point):
    def __init__(self, dimension: int):
        self.point = dimension * [float("inf")]

    def update(self, vector: Iterable[float]) -> None:
        """Update coordinate minima without changing the point's dimension.

        Args:
            vector: Objective values with the same dimension as this point.

        Raises:
            ValueError: If the input contains too few or too many values.
        """
        self.point = [y if x > y else x for x, y in zip(self.point, vector, strict=True)]
