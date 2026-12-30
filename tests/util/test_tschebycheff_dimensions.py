import pytest

from jmetal.util.aggregation_function import Tschebycheff


class TestTschebycheff:
    @pytest.mark.parametrize(
        "vector,weights",
        [
            ([2.0], [1.0]),
            ([2.0, 4.0], [1.0, 0.5]),
            ([2.0, 4.0, 6.0], [1.0, 0.5, 0.1, 1.0]),
            ([2.0, 4.0, 6.0], [1.0, 0.5]),
            ([2.0, 4.0, 6.0, 8.0], [1.0, 0.5, 0.1, 1.0]),
            ([], []),
        ],
    )
    def test_should_reject_mismatched_dimensions(
        self, vector: list[float], weights: list[float]
    ) -> None:
        function = Tschebycheff(3)
        function.update([0.0, 1.0, 2.0])

        with pytest.raises(ValueError, match="same dimension"):
            function.compute(vector, weights)

    @pytest.mark.parametrize(
        "weights,expected",
        [
            ([1.0, 0.5, 0.1], 2.0),
            ([0.0, 0.5, 0.1], 1.5),
            ([0.0, 0.0, 0.0], 0.0004),
        ],
    )
    def test_should_preserve_valid_scalarization(
        self, weights: list[float], expected: float
    ) -> None:
        function = Tschebycheff(3)
        function.update([0.0, 1.0, 2.0])

        assert function.compute([2.0, 4.0, 6.0], weights) == pytest.approx(expected)
