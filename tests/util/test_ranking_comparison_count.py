from math import comb

import pytest

from jmetal.core.solution import FloatSolution
from jmetal.util.comparator import (
    Comparator,
    DominanceComparator,
    DominanceWithConstraintsComparator,
)
from jmetal.util.ranking import FastNonDominatedRanking


class TestRankingComparisonCount:
    @pytest.mark.parametrize(
        "comparator", [DominanceComparator(), DominanceWithConstraintsComparator()]
    )
    def test_should_report_comparisons_for_current_population(self, comparator: Comparator) -> None:
        # The same ranking object can be reused for a new generation.
        ranking = FastNonDominatedRanking(comparator)
        for size in (5, 3, 0, 1, 2, 6):
            population = [FloatSolution([], [], 2) for _ in range(size)]
            for index, solution in enumerate(population):
                solution.objectives = [index, index]

            fronts = ranking.compute_ranking(population)

            assert [[s.objectives for s in front] for front in fronts] == [
                [[index, index]] for index in range(size)
            ]
            assert ranking.number_of_comparisons == comb(size, 2)

    @pytest.mark.parametrize(
        "comparator", [DominanceComparator(), DominanceWithConstraintsComparator()]
    )
    def test_should_clear_comparison_count_for_empty_population(
        self, comparator: Comparator
    ) -> None:
        ranking = FastNonDominatedRanking(comparator)
        population = [FloatSolution([], [], 2) for _ in range(3)]
        ranking.compute_ranking(population)

        fronts = ranking.compute_ranking([])

        assert fronts == []
        assert ranking.number_of_comparisons == 0
