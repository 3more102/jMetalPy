from unittest.mock import patch

import numpy as np
import pytest

from jmetal.util.distance import DistanceCalculator, DistanceMetric


class TestSquaredDistanceCancellation:
    @pytest.mark.parametrize("offset", [0.0, 2.0**30, -(2.0**30), 2.0**45])
    def test_should_preserve_distances_after_translation(self, offset: float) -> None:
        points = np.array([[0.0, 0.0], [1.0, 2.0], [4.0, -1.0]]) + offset
        expected = np.array([[0.0, 5.0, 17.0], [5.0, 0.0, 18.0], [17.0, 18.0, 0.0]])

        actual = DistanceCalculator.calculate_distance_matrix(points, DistanceMetric.L2_SQUARED)

        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("offset", [0.0, 2.0**30, -(2.0**30), 2.0**45])
    def test_should_preserve_fallback_minimum_distances(self, offset: float) -> None:
        points = np.array([[0.0, 0.0], [1.0, 2.0], [4.0, -1.0]]) + offset
        expected = np.array([np.inf, 5.0, np.inf])

        with patch("jmetal.util.distance._NUMBA_AVAILABLE", False):
            actual = DistanceCalculator.calculate_min_distances_vectorized(
                points, [0, 2], DistanceMetric.L2_SQUARED
            )

        np.testing.assert_array_equal(actual, expected)
