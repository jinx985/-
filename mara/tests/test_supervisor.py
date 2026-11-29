from __future__ import annotations

from app.agents.supervisor import next_step, parse_queries, plan, supervisor_node
from app.state import new_state, record_failure
from tests.fakes import FakeModel


class TestParseQueries:
    def test_numbered_list(self):
        text = "1. 国产大模型 教育\n2. AI 教学 效果评估"
        assert parse_queries(text, "fallback", 3) == ["国产大模型 教育", "AI 教学 效果评估"]

    def test_bullet_list_with_markdown(self):
        text = "- **AI 教育** 行业规模\n* AI 批改 渗透率"
        assert parse_queries(text, "fallback", 3) == ["AI 教育 行业规模", "AI 批改 渗透率"]

    def test_dedupes_and_respects_limit(self):
        text = "AI 教育\nAI 教育\nAI 医疗\nAI 金融"
        assert parse_queries(text, "fallback", 2) == ["AI 教育", "AI 医疗"]

    def test_blank_output_falls_back(self):
        assert parse_queries(" \n\n ", "原主题", 3) == ["原主题"]

    def test_skips_too_short_lines(self):
        assert parse_queries("1.\n2. 有效检索式", "原主题", 3) == ["有效检索式"]


class TestPlan:
    def test_uses_model_output(self, settings):
        model = FakeModel("q1\nq2")
        state = new_state("主题")

        assert plan(state, model, settings) == ["q1", "q2"]

    def test_falls_back_when_model_fails(self, settings):
        model = FakeModel(RuntimeError("模型挂了"))
        state = new_state("主题")

        assert plan(state, model, settings) == ["主题"]
        assert state["attempts"]["supervisor"] == 1
        assert "模型挂了" in state["errors"][0]


class TestNextStep:
    def test_fresh_state_starts_with_search(self, settings):
        assert next_step(new_state("主题"), settings) == "search"

    def test_moves_forward_as_fields_fill(self, settings):
        state = new_state("主题")

        state["search_results"] = "材料"
        assert next_step(state, settings) == "analyst"

        state["analysis"] = "分析"
        assert next_step(state, settings) == "reflect"

        state["reflection"] = "材料充分"
        assert next_step(state, settings) == "writer"

        state["report"] = "报告"
        assert next_step(state, settings) == "done"

    def test_followup_goes_back_to_search(self, settings):
        state = new_state("主题")
        state["search_results"] = "材料"
        state["analysis"] = "分析"
        state["reflection"] = "缺关键数据"
        state["need_followup"] = True
        state["followup_queries"] = ["补充检索式"]
        state["rounds"] = 1

        assert next_step(state, settings) == "search"

    def test_followup_is_capped_by_max_rounds(self, settings):
        state = new_state("主题")
        state["search_results"] = "材料"
        state["analysis"] = "分析"
        state["reflection"] = "还是缺"
        state["need_followup"] = True
        state["followup_queries"] = ["补充检索式"]
        state["rounds"] = settings.max_rounds

        # 轮数已经到顶，即使还想补搜也只能往 writer 走
        assert next_step(state, settings) == "writer"

    def test_skips_step_after_failures(self, settings):
        state = new_state("主题")
        record_failure(state, "search", "timeout")
        record_failure(state, "search", "timeout again")

        # 检索两次都失败，不再排 search，直接进分析（此时没有材料）
        assert next_step(state, settings) == "analyst"


def test_supervisor_plans_only_once(settings):
    model = FakeModel("q1")

    state = new_state("主题")
    supervisor_node(state, model, settings)
    supervisor_node(state, model, settings)

    assert model.calls == 1
    assert state["sub_tasks"] == ["q1"]
