"""Regression tests for the KNN density neighbor rank."""

from math import dist
from types import SimpleNamespace

import numpy as np
import pytest

from jmetal.util.density_estimator import KNearestNeighborDensityEstimator


class TestNeighborRank:
    @pytest.mark.parametrize("k", [-3, -1, 1.5, "1", None])
    def test_should_reject_invalid_rank(self, k: int) -> None:
        """Negative ranks must not select from the end of the distance array."""
        with pytest.raises(ValueError, match="non-negative integer"):
            KNearestNeighborDensityEstimator(k)

    @pytest.mark.parametrize("k", [0, 1, 2, np.int64(3)])
    def test_should_accept_integer_rank(self, k: int) -> None:
        """Valid ranks, including zero (the self distance), remain supported."""
        estimator = KNearestNeighborDensityEstimator(k)
        points = [(0, 0), (0, 1), (3, 0), (4, 2)]
        solutions = [SimpleNamespace(objectives=p, attributes={}) for p in points]
        estimator.compute_density_estimator(solutions)
        assert [s.attributes["knn_density"] for s in solutions] == pytest.approx(
            [sorted(dist(p, q) for q in points)[k] for p in points]
        )
