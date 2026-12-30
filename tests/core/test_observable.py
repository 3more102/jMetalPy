import unittest
from typing import Any

import pytest

from jmetal.core.observer import Observer
from jmetal.util.observable import DefaultObservable


class FakeObserver(Observer):
    """
    Fake class used only for testing purposes.
    """

    def update(self, *args, **kwargs):
        pass


class ObservableTestCases(unittest.TestCase):
    def setUp(self):
        self.observable = DefaultObservable()
        self.observer = FakeObserver()

    def test_should_register_add_one_observer(self):
        self.observable.register(self.observer)

        self.assertEqual(1, len(self.observable.observers))

    def test_should_register_add_two_observers(self):
        observer_two = FakeObserver()

        self.observable.register(self.observer)
        self.observable.register(observer_two)

        self.assertEqual(2, len(self.observable.observers))

    def test_should_deregister_remove_the_observer_if_it_is_registered(self):
        observer_two = FakeObserver()

        self.observable.register(self.observer)
        self.observable.register(observer_two)
        self.observable.deregister(self.observer)

        self.assertEqual(1, len(self.observable.observers))

    def test_should_deregister_not_remove_the_observer_if_it_is_not_registered(self):
        observer_two = FakeObserver()

        self.observable.register(self.observer)
        self.observable.deregister(observer_two)

        self.assertEqual(1, len(self.observable.observers))
        self.assertIn(self.observer, self.observable.observers)
        self.assertNotIn(observer_two, self.observable.observers)

    def test_should_deregister_all_remove_all_the_observers(self):
        self.observable.register(self.observer)
        self.observable.register(self.observer)
        self.observable.register(self.observer)
        self.observable.register(self.observer)
        self.observable.deregister_all()

        self.assertEqual(0, len(self.observable.observers))



class RecordingObserver(Observer):
    def __init__(self, name: str, events: list, action=None) -> None:
        self.name = name
        self.events = events
        self.action = action

    def update(self, *args: Any, **kwargs: Any) -> None:
        self.events.append((self.name, args, kwargs))
        if self.action is not None:
            self.action()


@pytest.mark.parametrize("mutation", ["self-remove", "add", "none"])
def test_should_notify_observers_registered_at_start(mutation: str) -> None:
    observable = DefaultObservable()
    events = []
    first = RecordingObserver("first", events)
    second = RecordingObserver("second", events)
    third = RecordingObserver("third", events)
    if mutation == "self-remove":
        first.action = lambda: observable.deregister(first)
    elif mutation == "add":
        first.action = lambda: observable.register(third)
    observable.register(first)
    observable.register(second)

    observable.notify_all(10, step=1)
    observable.notify_all(20, step=2)

    first_round = ["first", "second"]
    second_round = {
        "self-remove": ["second"],
        "add": ["first", "second", "third"],
        "none": ["first", "second"],
    }[mutation]
    expected = [(name, (10,), {"step": 1}) for name in first_round]
    expected += [(name, (20,), {"step": 2}) for name in second_round]
    assert events == expected


if __name__ == "__main__":
    unittest.main()
