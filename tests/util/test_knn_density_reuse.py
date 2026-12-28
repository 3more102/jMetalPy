"""Regression tests for density estimator reuse on smaller populations."""

from typing import Any

import pytest

from jmetal.util.density_estimator import KNearestNeighborDensityEstimator


class _Point:
    def __init__(self, value: float):
        self.objectives = [value]
        self.attributes: dict[str, Any] = {"marker": value}


class TestKNearestNeighborDensityEstimatorReuse:
    @pytest.mark.parametrize("k,size", [(1, 1), (2, 1), (2, 2), (3, 3)])
    def test_should_clear_stale_density_when_no_kth_neighbor(self, k: int, size: int):
        estimator = KNearestNeighborDensityEstimator(k=k)
        points = [_Point(float(i**2)) for i in range(k + 3)]
        estimator.compute_density_estimator(points)
        retained = points[:size]
        excluded = points[size:]
        excluded_density = [point.attributes["knn_density"] for point in excluded]

        estimator.compute_density_estimator(retained)

        assert estimator.distance_matrix.shape == (0, 0)
        assert all(point.attributes == {"marker": point.objectives[0]} for point in retained)
        assert [point.attributes["knn_density"] for point in excluded] == excluded_density
        assert estimator.get_comparator().compare(retained[0], retained[-1]) == 0
        original_order = retained[:]
        estimator.sort(retained)
        assert retained == original_order

    def test_should_reset_matrix_for_empty_population(self):
        estimator = KNearestNeighborDensityEstimator(k=1)
        points = [_Point(0.0), _Point(2.0)]
        estimator.compute_density_estimator(points)
        previous_density = [point.attributes["knn_density"] for point in points]

        estimator.compute_density_estimator([])

        assert estimator.distance_matrix.shape == (0, 0)
        assert [point.attributes["knn_density"] for point in points] == previous_density

    def test_should_recompute_density_after_population_grows_again(self):
        estimator = KNearestNeighborDensityEstimator(k=2)
        points = [_Point(0.0), _Point(1.0), _Point(5.0), _Point(10.0)]
        estimator.compute_density_estimator(points)
        estimator.compute_density_estimator(points[:2])
        points[1].objectives = [3.0]

        estimator.compute_density_estimator(points[:3])

        assert estimator.distance_matrix.shape == (3, 3)
        assert [point.attributes["knn_density"] for point in points[:3]] == [5.0, 3.0, 5.0]
