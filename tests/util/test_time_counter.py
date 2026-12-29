from typing import Any
from unittest.mock import patch

import pytest

from jmetal.core.observer import Observer
from jmetal.util.observable import DefaultObservable, TimeCounter


class RecordingObserver(Observer):
    """Record actual counter notifications."""

    def __init__(self) -> None:
        self.counters: list[int] = []

    def update(self, *args: Any, **kwargs: Any) -> None:
        self.counters.append(kwargs["COUNTER"])


class FalsyObservable(DefaultObservable):
    """Ensure explicit falsy observables are not discarded."""

    def __bool__(self) -> bool:
        return False


class StopAfterOneTick(Exception):
    """Stop a synchronous run after one actual notification."""


def run_one_tick(counter: TimeCounter) -> None:
    """Run the real loop for one notification without a live thread."""
    with (
        patch("jmetal.util.observable.time.sleep", side_effect=[None, StopAfterOneTick]),
        pytest.raises(StopAfterOneTick),
    ):
        counter.run()


class TestTimeCounter:
    def test_should_isolate_default_observer_registrations(self) -> None:
        """Separate counters should not cross-notify by default."""
        first = TimeCounter(1)
        second = TimeCounter(2)
        first_observer = RecordingObserver()
        second_observer = RecordingObserver()

        first.observable.register(first_observer)
        second.observable.register(second_observer)
        try:
            run_one_tick(first)
            assert first_observer.counters == [0]
            assert second_observer.counters == []

            run_one_tick(second)
            assert first_observer.counters == [0]
            assert second_observer.counters == [0]
        finally:
            first.observable.deregister(first_observer)
            second.observable.deregister(second_observer)

    @pytest.mark.parametrize("observable_type", [DefaultObservable, FalsyObservable])
    def test_should_preserve_explicit_shared_observable(
        self, observable_type: type[DefaultObservable]
    ) -> None:
        """Intentionally shared registrations should keep working."""
        observable = observable_type()
        observer = RecordingObserver()
        observable.register(observer)
        first = TimeCounter(1, observable)
        second = TimeCounter(2, observable)

        run_one_tick(first)
        run_one_tick(second)

        assert first.observable is observable
        assert second.observable is observable
        assert observer.counters == [0, 0]
