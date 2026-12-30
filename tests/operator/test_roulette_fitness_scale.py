"""Verify finite fitness weights are normalized without overflowing."""

from types import SimpleNamespace

import numpy as np
import pytest

from jmetal.operator.selection import RouletteWheelSelection


class RecordingGenerator:
    def __init__(self) -> None:
        self.probabilities = None

    def choice(self, size: int, p: np.ndarray) -> int:
        self.probabilities = p.copy()
        return int(np.argmax(p))


class TestRouletteFitnessScale:
    @pytest.mark.parametrize("weights,expected", [
        ([1e308, 1e308], [0.5, 0.5]),
        ([np.finfo(float).max / 3] * 3, [1 / 3] * 3),
        ([0.0, 1e308, 5e307, 1e308], [0.0, 0.4, 0.2, 0.4]),
        ([2.0, 3.0, 5.0], [0.2, 0.3, 0.5]),
        ([0.0, 0.0, 2.0], [0.0, 0.0, 1.0]),
    ])
    def test_should_normalize_finite_weights(self, weights: list[float], expected: list[float]) -> None:
        rng = RecordingGenerator()
        population = [SimpleNamespace(objectives=[w]) for w in weights]
        selector = RouletteWheelSelection(rng=rng)

        with np.errstate(over="raise", invalid="raise"):
            selected = selector.execute(population)

        assert rng.probabilities == pytest.approx(expected)
        assert selected is population[int(np.argmax(expected))]

    @pytest.mark.parametrize("weights", [[1e308, 1e308], [1e308, 0.0, 1e308]])
    def test_should_select_with_real_random_generator(self, weights: list[float]) -> None:
        population = [SimpleNamespace(objectives=[w]) for w in weights]
        selector = RouletteWheelSelection(rng=np.random.default_rng(713))

        for _ in range(32):
            assert selector.execute(population).objectives[0] > 0
