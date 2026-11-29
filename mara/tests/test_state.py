from __future__ import annotations

from app.state import is_exhausted, new_state, record_failure


def test_new_state_defaults():
    state = new_state("  AI 教育  ")

    assert state["topic"] == "AI 教育"
    assert state["current_step"] == "search"
    assert state["attempts"] == {}
    assert state["errors"] == []
    assert state["search_results"] == ""


def test_record_failure_counts_per_step():
    state = new_state("x")

    record_failure(state, "search", "timeout")

    assert state["attempts"] == {"search": 1}
    assert state["errors"] == ["search: timeout"]

    record_failure(state, "analyst", "boom")
    assert state["attempts"] == {"search": 1, "analyst": 1}


def test_is_exhausted_respects_limit():
    state = new_state("x")
    record_failure(state, "search", "first")

    assert not is_exhausted(state, "search", 2)

    record_failure(state, "search", "second")
    assert is_exhausted(state, "search", 2)


def test_untouched_step_is_not_exhausted():
    state = new_state("x")

    assert not is_exhausted(state, "writer", 1)
