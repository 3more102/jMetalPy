import pytest

from jmetal.core.solution import Solution
from jmetal.util.evaluator import EvaluatorWithCache, SequentialEvaluator


class GenericSolution(Solution):
    def __init__(self, value: object) -> None:
        super().__init__(1, 1)
        self._variables = [value]

    @property
    def variables(self) -> list:
        return self._variables

    @variables.setter
    def variables(self, values: list) -> None:
        self._variables = values

    def __copy__(self):
        return GenericSolution(self.variables[0])


class ContainerProblem:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, solution: GenericSolution) -> GenericSolution:
        self.calls += 1
        value = solution.variables[0]
        solution.objectives[0] = self.encode(value)
        return solution

    @staticmethod
    def encode(value: object) -> int:
        if isinstance(value, list):
            return 1
        if isinstance(value, tuple):
            return 2
        if isinstance(value, dict):
            return 3
        if isinstance(value, set):
            return 4
        return 5


class TestCacheContainerIdentity:
    @pytest.mark.parametrize(
        "left,right",
        [
            ([1, 2], (1, 2)),
            ({1: 2}, {(1, 2)}),
            ({1, 2}, frozenset({1, 2})),
            ({1: 2}, frozenset({(1, 2)})),
        ],
    )
    def test_should_distinguish_container_types(self, left: object, right: object) -> None:
        problem = ContainerProblem()
        evaluator = EvaluatorWithCache(SequentialEvaluator())
        first, second = GenericSolution(left), GenericSolution(right)
        result = evaluator.evaluate([first, second], problem)

        assert result is not None
        assert [s.objectives[0] for s in result] == [
            problem.encode(left),
            problem.encode(right),
        ]
        assert problem.calls == 2
        evaluator.evaluate([GenericSolution(left), GenericSolution(right)], problem)
        assert problem.calls == 2

    def test_should_reuse_equal_unordered_containers(self) -> None:
        problem = ContainerProblem()
        evaluator = EvaluatorWithCache(SequentialEvaluator())
        evaluator.evaluate([GenericSolution({1: 2, 3: 4}), GenericSolution({3: 4, 1: 2})], problem)

        assert problem.calls == 1
