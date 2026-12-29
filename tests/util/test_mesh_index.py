import pytest

from jmetal.core.solution import FloatSolution
from jmetal.util.ckecking import InvalidConditionException
from jmetal.util.neighborhood import C9, L5, TwoDimensionalMesh


class TestMeshIndex:
    @pytest.mark.parametrize("rows, columns", [(1, 1), (1, 5), (2, 3), (3, 2)])
    @pytest.mark.parametrize("neighborhood_type", [L5, C9])
    def test_should_reject_indexes_outside_mesh(self, rows, columns, neighborhood_type):
        size = rows * columns
        solutions = [FloatSolution([0.0], [1.0], 1) for _ in range(size)]
        mesh = neighborhood_type(rows, columns)
        for index in (-size, -1, size, size + 1, 2 * size):
            with pytest.raises(InvalidConditionException):
                mesh.get_neighbors(index, solutions)

    def test_should_reject_outside_mesh_even_with_oversized_population(self):
        mesh = TwoDimensionalMesh(2, 3, [[0, 0]])
        solutions = [FloatSolution([0.0], [1.0], 1) for _ in range(7)]
        with pytest.raises(InvalidConditionException):
            mesh.get_neighbors(6, solutions)

    @pytest.mark.parametrize("rows, columns", [(1, 1), (1, 5), (2, 3), (3, 2)])
    def test_should_keep_toroidal_neighbor_wrapping_for_valid_nodes(self, rows, columns):
        offsets = [[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]]
        size = rows * columns
        solutions = [FloatSolution([0.0], [1.0], 1) for _ in range(size)]
        mesh = TwoDimensionalMesh(rows, columns, offsets)
        for index in range(size):
            row, column = divmod(index, columns)
            expected = [
                solutions[((row + dr) % rows) * columns + ((column + dc) % columns)]
                for dr, dc in offsets
            ]
            actual = mesh.get_neighbors(index, solutions)
            assert all(left is right for left, right in zip(actual, expected, strict=True))
