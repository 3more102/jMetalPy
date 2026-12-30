import unittest

import numpy as np
import pytest

from jmetal.util.aggregation_function import WeightedSum


class WeightedSumTestCases(unittest.TestCase):
    def test_should_aggregative_sum_work_properly_with_2D_vectors(self) -> None:
        aggregative_function = WeightedSum()

        self.assertEqual(1.5, aggregative_function.compute([1.5, 2.9], [1.0, 0.0]))
        self.assertEqual(2.9, aggregative_function.compute([1.5, 2.9], [0.0, 1.0]))
        self.assertEqual(
            1.5 / 2.0 + 2.9 / 2.0, aggregative_function.compute([1.5, 2.9], [0.5, 0.5])
        )


    def test_should_reject_unequal_objective_and_weight_dimensions(self) -> None:
        aggregation = WeightedSum()

        for vector, weight in (
            ([1.0, 9.0], [1.0]),
            ([1.0], [1.0, 9.0]),
            ([], [1.0]),
            ([1.0], []),
            (np.array([1.0, 9.0]), np.array([1.0])),
            (np.array([1.0]), np.array([1.0, 9.0])),
        ):
            with self.subTest(vector=vector, weight=weight), pytest.raises(ValueError):
                aggregation.compute(vector, weight)

    def test_should_keep_dot_product_for_equal_dimensions(self) -> None:
        aggregation = WeightedSum()

        self.assertEqual(0.0, aggregation.compute([], []))
        self.assertEqual(-7.0, aggregation.compute((2.0, -3.0), (1.0, 3.0)))
        self.assertEqual(24.0, aggregation.compute(np.array([2.0, 4.0]), np.array([4.0, 4.0])))


if __name__ == "__main__":
    unittest.main()
