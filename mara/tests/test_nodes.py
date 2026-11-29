from __future__ import annotations

from app.agents.analyst_agent import FAILED as ANALYST_FAILED
from app.agents.analyst_agent import analyst_node
from app.agents.search_agent import NO_RESULT, search_node
from app.agents.writer_agent import FAILED as WRITER_FAILED
from app.agents.writer_agent import writer_node
from app.state import new_state
from app.tools.search import Hit, SearchOutcome
from tests.fakes import FakeModel


def _outcome(hits=(), errors=()):
    return SearchOutcome(hits=list(hits), engines=["fake"] if hits else [], errors=list(errors))


class TestSearchNode:
    def test_stores_results_and_sources(self, settings, monkeypatch):
        monkeypatch.setattr(
            "app.agents.search_agent.search_many",
            lambda queries, cfg: _outcome([Hit("标题", "https://example.com/1", "摘要")]),
        )
        state = new_state("主题")
        state["sub_tasks"] = ["q1"]

        search_node(state, settings)

        assert state["sources"] == ["https://example.com/1"]
        assert "https://example.com/1" in state["search_results"]

    def test_retries_before_writing_placeholder(self, settings, monkeypatch):
        monkeypatch.setattr(
            "app.agents.search_agent.search_many",
            lambda queries, cfg: _outcome(errors=["bing: timeout"]),
        )
        state = new_state("主题")

        search_node(state, settings)
        # 第一次失败不写占位文案，留空让 supervisor 再排一次
        assert state["search_results"] == ""
        assert state["attempts"]["search"] == 1

        search_node(state, settings)
        assert state["search_results"] == NO_RESULT


class TestAnalystNode:
    def test_skips_model_when_no_material(self, settings):
        model = FakeModel("不该被调用")
        state = new_state("主题")

        analyst_node(state, model, settings)

        assert model.calls == 0
        assert state["analysis"] == ""

    def test_degrades_after_attempts_exhausted(self, settings):
        model = FakeModel(RuntimeError("第一次"), RuntimeError("第二次"))
        state = new_state("主题")
        state["search_results"] = "材料"

        analyst_node(state, model, settings)
        assert state["analysis"] == ""

        analyst_node(state, model, settings)
        assert state["analysis"] == ANALYST_FAILED
        assert state["attempts"]["analyst"] == 2


class TestWriterNode:
    def test_writes_report(self, settings):
        model = FakeModel("# 报告正文")
        state = new_state("主题")

        writer_node(state, model, settings)

        assert state["report"] == "# 报告正文"

    def test_degrades_after_attempts_exhausted(self, settings):
        model = FakeModel(RuntimeError("1"), RuntimeError("2"))
        state = new_state("主题")

        writer_node(state, model, settings)
        assert state["report"] == ""

        writer_node(state, model, settings)
        assert state["report"] == WRITER_FAILED
