"""The small brain loads as soon as its server first answers, not at the first question."""

from __future__ import annotations

from voxa.query_controller import QueryController


def test_warm_up_once_loads_each_model_a_single_time() -> None:
    query = QueryController.__new__(QueryController)  # only warm_up_once's own state is used
    loaded: list[str] = []
    query.warm_up = loaded.append
    for _ in range(3):  # every live model-list refresh calls it
        query.warm_up_once("spaced:0.8b")
    query.warm_up_once("")
    query.warm_up_once("other:1b")
    assert loaded == ["spaced:0.8b", "other:1b"]
