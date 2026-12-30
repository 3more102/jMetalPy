"""Require complete component/operator correspondence before applying operators."""

from unittest.mock import Mock

import pytest

from jmetal.core.solution import CompositeSolution, FloatSolution
from jmetal.operator.crossover import CompositeCrossover, NullCrossover
from jmetal.operator.mutation import CompositeMutation, NullMutation
from jmetal.util.ckecking import InvalidConditionException


def _solution(count: int) -> CompositeSolution:
    components = []
    for _ in range(count):
        item = FloatSolution([0.0], [1.0], 1)
        item.variables = [0.25]
        components.append(item)
    return CompositeSolution(components)


class TestCompositeOperatorComponentCounts:
    @pytest.mark.parametrize("operators,components", [(1, 2), (3, 2)])
    def test_should_reject_mutation_mismatch_before_execution(
        self, operators: int, components: int
    ) -> None:
        """Neither missing nor excess operators may partially mutate the solution."""
        ops = [NullMutation() for _ in range(operators)]
        for op in ops:
            op.execute = Mock(wraps=op.execute)
        mutation = CompositeMutation(ops)

        with pytest.raises(InvalidConditionException):
            mutation.execute(_solution(components))

        assert all(op.execute.call_count == 0 for op in ops)

    @pytest.mark.parametrize("operators,left,right", [(1, 2, 2), (3, 2, 2), (2, 2, 1), (2, 2, 3)])
    def test_should_reject_crossover_mismatch_before_execution(
        self, operators: int, left: int, right: int
    ) -> None:
        """All three component counts must match before any crossover is invoked."""
        ops = [NullCrossover() for _ in range(operators)]
        for op in ops:
            op.execute = Mock(wraps=op.execute)
        crossover = CompositeCrossover(ops)

        with pytest.raises(InvalidConditionException):
            crossover.execute([_solution(left), _solution(right)])

        assert all(op.execute.call_count == 0 for op in ops)

    def test_should_preserve_matching_components(self) -> None:
        """Matching component counts retain native execution behavior."""
        parent = _solution(3)

        result = CompositeMutation([NullMutation() for _ in range(3)]).execute(parent)
        offspring = CompositeCrossover([NullCrossover() for _ in range(3)]).execute(
            [parent, result]
        )

        assert len(result.variables) == 3
        assert len(offspring) == 2
        assert all(len(child.variables) == 3 for child in offspring)
