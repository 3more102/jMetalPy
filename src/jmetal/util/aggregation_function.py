from abc import ABC, abstractmethod
from collections.abc import Sequence
from math import hypot

from jmetal.util.point import IdealPoint

"""
.. module:: aggregation_function
   :platform: Unix, Windows
   :synopsis: Implementation of aggregative (scalarizing) functions.

.. moduleauthor:: Antonio J. Nebro <antonio@lcc.uma.es>, Antonio Benítez-Hidalgo <antonio.b@uma.es>
"""


class AggregationFunction(ABC):
    @abstractmethod
    def compute(self, vector: [], weight_vector: []) -> float:
        pass

    @abstractmethod
    def update(self, vector: []) -> None:
        pass


class WeightedSum(AggregationFunction):
    def compute(self, vector: [], weight_vector: []) -> float:
        return sum(map(lambda x, y: x * y, vector, weight_vector))

    def update(self, vector: []) -> None:
        pass


class PenaltyBoundaryIntersection(AggregationFunction):
    def __init__(self, dimension: int, theta: float = 5.0):
        self.ideal_point = IdealPoint(dimension)
        self.theta = theta

    def compute(self, vector: Sequence[float], weight_vector: Sequence[float]) -> float:
        """Compute the PBI value without squaring unscaled weights or distances."""
        weights = [weight_vector[i] for i in range(len(vector))]
        scale = max((abs(weight) for weight in weights), default=0.0)
        if scale == 0.0:
            raise ZeroDivisionError("PBI requires a nonzero weight vector")

        # A positive scaling of the weights must not change the direction.
        # Scaling first also works when their unscaled norm exceeds float range.
        scaled_weights = [weight / scale for weight in weights]
        norm = hypot(*scaled_weights)
        unit_weights = [weight / norm for weight in scaled_weights]
        differences = [vector[i] - self.ideal_point.point[i] for i in range(len(vector))]

        d1 = abs(sum(diff * weight for diff, weight in zip(differences, unit_weights)))
        d2 = hypot(*(diff - d1 * weight for diff, weight in zip(differences, unit_weights)))
        return d1 + self.theta * d2

    def update(self, vector: []) -> None:
        self.ideal_point.update(vector)


class Tschebycheff(AggregationFunction):
    def __init__(self, dimension: int):
        self.ideal_point = IdealPoint(dimension)

    def compute(self, vector: [], weight_vector: []) -> float:
        max_fun = -1.0e30

        for i in range(len(vector)):
            diff = abs(vector[i] - self.ideal_point.point[i])

            if weight_vector[i] == 0:
                feval = 0.0001 * diff
            else:
                feval = diff * weight_vector[i]

            if feval > max_fun:
                max_fun = feval

        return max_fun

    def update(self, vector: []) -> None:
        self.ideal_point.update(vector)
