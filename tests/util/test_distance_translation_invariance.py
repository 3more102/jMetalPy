import numpy as np
import pytest

from jmetal.util import distance
from jmetal.util.distance import DistanceCalculator, DistanceMetric


class TestSquaredL2TranslationInvariance:
    @pytest.mark.parametrize("offset", [0.0, 2.0**30, 2.0**40, -(2.0**40)])
    def test_should_preserve_pairwise_squared_distances(self, offset: float) -> None:
        points = np.array([[0.0, 0.0], [1.0, 2.0], [4.0, 6.0], [1.0, 2.0]]) + offset
        expected = np.array([[0, 5, 52, 5], [5, 0, 25, 0], [52, 25, 0, 25], [5, 0, 25, 0]])

        result = DistanceCalculator.calculate_distance_matrix(points, DistanceMetric.L2_SQUARED)

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("offset", [0.0, 2.0**30, 2.0**40, -(2.0**40)])
    def test_should_preserve_minimum_squared_distances_without_numba(
        self, offset: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(distance, "_NUMBA_AVAILABLE", False)
        points = np.array([[0.0, 0.0], [1.0, 2.0], [4.0, 6.0], [1.0, 2.0]]) + offset
        expected = np.array([np.inf, 5, np.inf, 5])

        result = DistanceCalculator.calculate_min_distances_vectorized(
            points, [0, 2], DistanceMetric.L2_SQUARED
        )

        np.testing.assert_array_equal(result, expected)
