import unittest

import pytest

from jmetal.util.aggregation_function import PenaltyBoundaryIntersection, WeightedSum


class WeightedSumTestCases(unittest.TestCase):
    def test_should_aggregative_sum_work_properly_with_2D_vectors(self) -> None:
        aggregative_function = WeightedSum()

        self.assertEqual(1.5, aggregative_function.compute([1.5, 2.9], [1.0, 0.0]))
        self.assertEqual(2.9, aggregative_function.compute([1.5, 2.9], [0.0, 1.0]))
        self.assertEqual(
            1.5 / 2.0 + 2.9 / 2.0, aggregative_function.compute([1.5, 2.9], [0.5, 0.5])
        )


if __name__ == "__main__":
    unittest.main()


class TestPenaltyBoundaryIntersection:
    @pytest.mark.parametrize("scale", [1e-300, 1e-200, 1e-100, 1.0, 1e100, 1e200, 1e300])
    @pytest.mark.parametrize("theta", [0.0, 1.0, 5.0])
    def test_should_be_invariant_to_positive_weight_scaling(self, scale: float, theta: float) -> None:
        function = PenaltyBoundaryIntersection(2, theta)
        function.update([2.0, 3.0])

        result = function.compute([5.0, 7.0], [3.0 * scale, 4.0 * scale])

        assert result == pytest.approx(5.0)

    @pytest.mark.parametrize("magnitude", [1e-200, 1.0, 1e200])
    def test_should_preserve_representable_perpendicular_distance(self, magnitude: float) -> None:
        function = PenaltyBoundaryIntersection(2, 1.0)
        function.update([0.0, 0.0])

        result = function.compute([0.0, magnitude], [1.0, 0.0])

        assert result == pytest.approx(magnitude, abs=0.0)

    def test_should_reject_zero_weight_vector(self) -> None:
        function = PenaltyBoundaryIntersection(2)
        function.update([0.0, 0.0])

        with pytest.raises(ZeroDivisionError):
            function.compute([1.0, 2.0], [0.0, 0.0])
