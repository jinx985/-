from __future__ import annotations

from typing import Any, TypedDict

# 直接运行时导入：LangGraph 会用 get_type_hints 解析 TypedDict 的注解，
# 放在 TYPE_CHECKING 里会让它解析不到 Hit。tools.search 不反向依赖 state，没有循环。
from .tools.search import Hit


class ResearchState(TypedDict, total=False):
    """贯穿整条流水线的共享状态。

    节点只负责往里面填自己那一段输出，不做路由判断；下一步走哪儿统一由
    supervisor.next_step 决定。这样状态机的形状只在一个地方定义，加节点时
    不用四处找 ``current_step = ...``。
    """

    topic: str
    sub_tasks: list[str]
    # 累积的检索结果：补搜时不覆盖，而是并进来再去重，引用编号才不会跳。
    hits: list[Hit]
    search_results: str
    sources: list[str]
    analysis: str
    report: str
    current_step: str
    attempts: dict[str, int]
    errors: list[str]
    # 已经完成几轮检索；supervisor 用它卡住补搜次数，避免无限反思。
    rounds: int
    # 反思节点的产出：是否缺料、缺的话补搜什么。
    reflection: str
    need_followup: bool
    followup_queries: list[str]


def new_state(topic: str) -> ResearchState:
    return {
        "topic": topic.strip(),
        "sub_tasks": [],
        "hits": [],
        "search_results": "",
        "sources": [],
        "analysis": "",
        "report": "",
        "current_step": "search",
        "attempts": {},
        "errors": [],
        "rounds": 0,
        "reflection": "",
        "need_followup": False,
        "followup_queries": [],
    }


def reset_downstream(state: ResearchState) -> None:
    """补搜拿到新材料后，旧的分析和反思作废。"""
    state["analysis"] = ""
    state["reflection"] = ""
    state["need_followup"] = False
    state["followup_queries"] = []


def record_failure(state: ResearchState, step: str, error: Any) -> None:
    """记一次失败，并给这个步骤的尝试次数 +1。

    attempts 同时被路由用：重试次数到顶后 next_step 会跳过该步骤，
    避免节点反复抛异常把 recursion_limit 耗尽。
    """
    attempts = state.setdefault("attempts", {})
    state.setdefault("errors", [])
    attempts[step] = attempts.get(step, 0) + 1
    state["errors"].append(f"{step}: {error}")


def is_exhausted(state: ResearchState, step: str, limit: int) -> bool:
    return state.get("attempts", {}).get(step, 0) >= limit
