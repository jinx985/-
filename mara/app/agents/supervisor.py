from __future__ import annotations

import logging
import re

from ..config import Settings
from ..llm import ChatModel
from ..state import ResearchState, is_exhausted, record_failure

log = logging.getLogger(__name__)

DECOMPOSE_PROMPT = """你在帮一个研究任务做检索规划。

主题：{topic}

把它拆成最多 {limit} 条互相独立的检索式，每条都能直接丢给搜索引擎。
只输出检索式本身，一行一条，不要编号、不要解释、不要加引号。
如果主题本身已经足够具体，就只输出原主题。"""

_BULLET_PREFIX = re.compile(r"^\s*(?:[-*+•]|\d+[.、)）])\s*")
_MARKDOWN_NOISE = re.compile(r"[*_`#>]")


def parse_queries(text: str, fallback: str, limit: int) -> list[str]:
    """从模型输出里抠出检索式。

    模型经常无视「不要编号」的要求，所以这里对 "1. xxx" / "- xxx" / 纯文本三种
    写法都做兼容；实在解析不出来就退回原主题，不能让规划失败拖垮整条流水线。
    """
    queries: list[str] = []

    for line in (text or "").splitlines():
        candidate = _BULLET_PREFIX.sub("", line)
        candidate = _MARKDOWN_NOISE.sub("", candidate).strip(" \t　\"'“”")
        if len(candidate) < 2 or candidate in queries:
            continue
        queries.append(candidate)
        if len(queries) >= limit:
            break

    return queries or [fallback]


def plan(state: ResearchState, llm: ChatModel, settings: Settings) -> list[str]:
    prompt = DECOMPOSE_PROMPT.format(topic=state["topic"], limit=settings.max_sub_tasks)
    try:
        response = llm.invoke(prompt)
        return parse_queries(str(response.content), state["topic"], settings.max_sub_tasks)
    except Exception as exc:
        log.warning("检索规划失败，退化为单条查询：%s", exc)
        record_failure(state, "supervisor", exc)
        return [state["topic"]]


def next_step(state: ResearchState, settings: Settings) -> str:
    """决定下一步。整个状态机只有这一处做路由判断。

    每个步骤都有尝试次数上限：某个节点一直抛异常时，上限定完后直接跳到下一步，
    不然 supervisor 会把它反复排进队列，直到撞上 recursion_limit。

    补搜（reflect → search）额外受 ``max_rounds`` 约束：即使 reflect 一直说
    "材料不够"，检索轮数到顶后也必须往 writer 走，否则这个环永远不会收敛。
    """
    if not state.get("search_results") and not is_exhausted(state, "search", settings.max_attempts):
        return "search"
    if not state.get("analysis") and not is_exhausted(state, "analyst", settings.max_attempts):
        return "analyst"
    if (
        state.get("analysis")
        and not state.get("reflection")
        and not is_exhausted(state, "reflect", settings.max_attempts)
    ):
        return "reflect"
    if (
        state.get("need_followup")
        and state.get("rounds", 0) < settings.max_rounds
        and not is_exhausted(state, "search", settings.max_attempts)
    ):
        return "search"
    if not state.get("report") and not is_exhausted(state, "writer", settings.max_attempts):
        return "writer"
    return "done"


def supervisor_node(state: ResearchState, llm: ChatModel, settings: Settings) -> ResearchState:
    # 规划只做一次：之后每轮都重新调用模型来「决定下一步」纯属浪费 token，
    # 而且这个模型并不能比状态字段判断得更准。
    if not state.get("sub_tasks"):
        state["sub_tasks"] = plan(state, llm, settings)

    state["current_step"] = next_step(state, settings)
    return state


def route(state: ResearchState) -> str:
    return state.get("current_step", "search")
