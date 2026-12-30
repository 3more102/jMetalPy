"""Regression tests for equality-compatible binary solution hashing."""

import pytest

from jmetal.core.solution import BinarySolution


class TestBinarySolutionHashContract:
    @pytest.mark.parametrize("bits", [[], [False], [True, False, True]])
    def test_should_hash_equal_bit_patterns_identically(self, bits: list[bool]) -> None:
        """Objective metadata does not affect binary solution equality."""
        first = BinarySolution(len(bits), 1)
        second = BinarySolution(len(bits), 2)
        first.variables = bits
        second.variables = bits
        first.objectives = [1.0]
        second.objectives = [8.0, 9.0]

        assert first == second
        assert hash(first) == hash(second)
        assert {first: "stored"}[second] == "stored"

    def test_should_keep_hash_stable_when_only_objectives_change(self) -> None:
        """Updating evaluation results should not invalidate a bit-pattern key."""
        solution = BinarySolution(3, 1)
        solution.variables = [True, True, False]
        stored = {solution}
        previous_hash = hash(solution)

        solution.objectives = [10.0]

        assert hash(solution) == previous_hash
        assert solution in stored

    def test_should_keep_distinct_bit_patterns_distinct_in_sets(self) -> None:
        first, second = BinarySolution(2, 1), BinarySolution(2, 1)
        first.variables = [False, True]
        second.variables = [True, False]

        assert first != second
        assert len({first, second}) == 2
