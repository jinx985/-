from __future__ import annotations

import pytest

from app.agents.writer_agent import FAILED as WRITER_FAILED
from app.main import run_research
from app.tools.search import Hit, SearchOutcome
from tests.fakes import FakeModel

ENOUGH = '{"sufficient": true, "queries": [], "reason": "材料够用"}'
NOT_ENOUGH = '{"sufficient": false, "queries": ["补充检索式"], "reason": "缺少数据"}'


@pytest.fixture
def stub_search(monkeypatch):
    """把检索换成固定结果，测试不碰网络；返回一个记录每轮检索式的列表。"""
    calls: list[list[str]] = []

    def install(hits, later=None):
        """later 用来模拟补搜那轮拿到的新结果；不传则每轮结果相同。"""

        def fake_search(queries, settings, engines=None):
            calls.append(list(queries))
            current = hits if len(calls) == 1 or later is None else later
            if not current:
                return SearchOutcome(errors=["tavily: 未配置", "bing: 空结果"])
            return SearchOutcome(hits=list(current), engines=["bing"])

        monkeypatch.setattr("app.agents.search_agent.search_many", fake_search)
        return calls

    return install


@pytest.fixture
def stub_models(monkeypatch):
    """按 supervisor / analyst / reflect / writer 的创建顺序注入假模型。"""

    def install(*models):
        pending = list(models)

        def factory(settings, temperature=0.2):
            if not pending:
                raise AssertionError("图里创建的模型比预期多")
            return pending.pop(0)

        monkeypatch.setattr("app.graph.create_chat_model", factory)

    return install


def test_full_pipeline(settings, stub_search, stub_models):
    stub_search([Hit("标题", "https://example.com/a", "摘要")])
    stub_models(
        FakeModel("q1\nq2"),
        FakeModel("分析结论"),
        FakeModel(ENOUGH),
        FakeModel("# 报告"),
    )

    visited: list[str] = []
    result = run_research("AI 教育", settings=settings, on_node=lambda node, _: visited.append(node))

    assert result["report"] == "# 报告"
    assert result["current_step"] == "done"
    assert result["sources"] == ["https://example.com/a"]
    assert result["errors"] == []
    # supervisor 每轮都会被走到，worker 各一次
    assert visited[0] == "supervisor"
    assert visited.count("search") == 1
    assert visited.count("analyst") == 1
    assert visited.count("reflect") == 1
    assert visited.count("writer") == 1


def test_followup_triggers_second_search(settings, stub_search, stub_models):
    extra = Hit("补充", "https://example.com/b", "补充摘要")
    calls = stub_search([Hit("标题", "https://example.com/a", "摘要")], later=[extra])
    stub_models(
        FakeModel("q1"),
        FakeModel("第一轮分析", "第二轮分析"),
        FakeModel(NOT_ENOUGH, ENOUGH),
        FakeModel("# 报告"),
    )

    result = run_research("AI 教育", settings=settings)

    assert len(calls) == 2, "反思说材料不够，应该再搜一轮"
    assert calls[1] == ["补充检索式"], "补搜要用 reflect 给出的检索式"
    assert result["sources"] == ["https://example.com/a", "https://example.com/b"]
    assert result["rounds"] == 2
    assert result["report"] == "# 报告"


def test_followup_stops_at_max_rounds(settings, stub_search, stub_models):
    calls = stub_search([Hit("标题", "https://example.com/a", "摘要")])
    stub_models(
        FakeModel("q1"),
        FakeModel("分析一", "分析二"),
        FakeModel(NOT_ENOUGH, NOT_ENOUGH),
        FakeModel("# 报告"),
    )

    result = run_research("AI 教育", settings=settings)

    # 反思一直说不够，但轮数到顶必须收工，否则这个环不收敛
    assert len(calls) == settings.max_rounds
    assert result["report"] == "# 报告"


def test_pipeline_still_produces_report_when_search_fails(settings, stub_search, stub_models):
    stub_search([])
    stub_models(
        FakeModel("q1"),
        FakeModel("只有模型知识"),
        FakeModel(ENOUGH),
        FakeModel("# 降级报告"),
    )

    result = run_research("AI 教育", settings=settings)

    assert result["report"] == "# 降级报告"
    assert result["errors"], "检索失败应该留下错误记录"


def test_pipeline_degrades_when_models_keep_failing(settings, stub_search, stub_models):
    stub_search([Hit("标题", "https://example.com/a", "摘要")])
    stub_models(
        FakeModel("q1"),
        FakeModel(RuntimeError("a1"), RuntimeError("a2")),
        FakeModel(ENOUGH),
        FakeModel(RuntimeError("w1"), RuntimeError("w2")),
    )

    result = run_research("AI 教育", settings=settings)

    # 分析、撰写都到了重试上限，仍然要有一条可展示的结论，而不是抛异常
    assert result["report"] == WRITER_FAILED
    assert len(result["errors"]) >= 4


def test_loop_is_bounded(settings, stub_search, stub_models):
    # 检索永远失败：每个步骤重试到上限后必须前进，不能把 recursion_limit 撞死
    stub_search([])
    stub_models(FakeModel("q1"), FakeModel("分析"), FakeModel(ENOUGH), FakeModel("报告"))

    result = run_research("AI 教育", settings=settings)

    assert result["report"] == "报告"
    assert result["attempts"]["search"] <= settings.max_attempts
