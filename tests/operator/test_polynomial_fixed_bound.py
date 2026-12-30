"""Regression coverage for fixed decision-variable bounds."""
from unittest.mock import Mock

import pytest

from jmetal.core.solution import FloatSolution
from jmetal.operator.mutation import PolynomialMutation


class TestPolynomialFixedBound:
    @pytest.mark.parametrize("bound", [-8.5, 3.0, 17.25])
    @pytest.mark.parametrize("initial", ["default", "outside", "exact"])
    def test_should_assign_selected_fixed_variable(self, bound, initial):
        solution = FloatSolution([bound, 0.0], [bound, 1.0], 1)
        if initial != "default":
            solution.variables = [bound if initial == "exact" else bound + 1, 0.5]
        rng = Mock()
        rng.random.side_effect = [0.1, 0.9]
        mutation = PolynomialMutation(probability=0.5, rng=rng)

        result = mutation.execute(solution)

        assert result is solution
        assert result.variables == [bound, 0.0 if initial == "default" else 0.5]
        assert rng.random.call_count == 2

    def test_should_preserve_unselected_fixed_variable(self):
        solution = FloatSolution([4.0], [4.0], 1)
        rng = Mock()
        rng.random.return_value = 0.9

        PolynomialMutation(probability=0.5, rng=rng).execute(solution)

        assert solution.variables == [0.0]
        assert rng.random.call_count == 1
