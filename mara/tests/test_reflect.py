from __future__ import annotations

from app.agents.reflect_agent import FAILED, parse_reflection, reflect_node
from app.state import new_state
from tests.fakes import FakeModel

ENOUGH = '{"sufficient": true, "queries": [], "reason": "材料够用"}'
NOT_ENOUGH = '{"sufficient": false, "queries": ["补充一", "补充二"], "reason": "缺数据"}'


def _state(settings, material="材料", analysis="分析"):
    state = new_state("主题")
    state["search_results"] = material
    state["analysis"] = analysis
    state["hits"] = []
    return state


class TestParseReflection:
    def test_plain_json(self):
        sufficient, queries, reason = parse_reflection(ENOUGH, 3)

        assert sufficient is True
        assert queries == []
        assert reason == "材料够用"

    def test_json_inside_code_fence(self):
        text = f"```json\n{NOT_ENOUGH}\n```"

        sufficient, queries, _ = parse_reflection(text, 3)

        assert sufficient is False
        assert queries == ["补充一", "补充二"]

    def test_json_with_surrounding_prose(self):
        text = f"好的，我的判断是：{ENOUGH} 以上。"

        sufficient, _, _ = parse_reflection(text, 3)

        assert sufficient is True

    def test_respects_query_limit(self):
        _, queries, _ = parse_reflection(NOT_ENOUGH, 1)

        assert queries == ["补充一"]

    def test_garbage_falls_back_to_sufficient(self):
        # 解析不出来时按「够用」处理，不能让反思失败卡死整条流水线
        sufficient, queries, reason = parse_reflection("我觉得还行吧", 3)

        assert sufficient is True
        assert queries == []
        assert reason == ""


class TestReflectNode:
    def test_skips_model_without_material(self, settings):
        model = FakeModel("不该被调用")
        state = _state(settings, material="")

        reflect_node(state, model, settings)

        assert model.calls == 0
        assert state["reflection"] == FAILED
        assert state["need_followup"] is False

    def test_sufficient_means_no_followup(self, settings):
        model = FakeModel(ENOUGH)
        state = _state(settings)

        reflect_node(state, model, settings)

        assert state["need_followup"] is False
        assert state["followup_queries"] == []
        assert state["reflection"] == "材料够用"

    def test_insufficient_sets_followup_queries(self, settings):
        model = FakeModel(NOT_ENOUGH)
        state = _state(settings)

        reflect_node(state, model, settings)

        assert state["need_followup"] is True
        assert state["followup_queries"] == ["补充一", "补充二"]

    def test_degrades_after_attempts_exhausted(self, settings):
        model = FakeModel(RuntimeError("1"), RuntimeError("2"))
        state = _state(settings)

        reflect_node(state, model, settings)
        assert state["reflection"] == ""

        reflect_node(state, model, settings)
        assert state["reflection"] == FAILED
        assert state["need_followup"] is False
        assert state["attempts"]["reflect"] == 2
