from __future__ import annotations

import logging

from ..config import Settings
from ..state import ResearchState, is_exhausted, record_failure, reset_downstream
from ..tools.search import Hit, format_hits, normalize_url, search_many

log = logging.getLogger(__name__)

NO_RESULT = "[检索不可用] 所有搜索引擎都没有返回结果，后续分析只能依赖模型自身知识，结论需要谨慎对待。"


def _queries_for_round(state: ResearchState, settings: Settings) -> list[str]:
    """有补充检索式就用它，否则用 supervisor 最开始规划的那几条。"""
    followup = state.get("followup_queries") or []
    if followup:
        return followup[: settings.max_queries]
    planned = state.get("sub_tasks") or [state["topic"]]
    return list(planned)[: settings.max_queries]


def _merge_hits(existing: list[Hit], incoming: list[Hit]) -> list[Hit]:
    """并入新结果并按 URL 去重，保留先出现的顺序。

    不能直接覆盖，否则报告里已经写好的编号会指向别的文章。
    """
    # TODO 只按 URL 去重，同一篇被别的站转载还是会重复进来
    merged: list[Hit] = list(existing)
    seen = {normalize_url(hit.url) for hit in merged}
    seen.discard("")

    for hit in incoming:
        key = normalize_url(hit.url)
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(hit)

    return merged


def search_node(state: ResearchState, settings: Settings) -> ResearchState:
    """检索节点。不调模型，检索式由 supervisor 或 reflect 给。"""
    queries = _queries_for_round(state, settings)
    outcome = search_many(queries, settings)

    if not outcome.hits:
        record_failure(state, "search", outcome.errors[-1] if outcome.errors else "没有返回结果")
        # 最后一次尝试仍然失败才写占位文案，否则把 search_results 留空让 supervisor 重试。
        if is_exhausted(state, "search", settings.max_attempts):
            state["search_results"] = state.get("search_results") or NO_RESULT
            state["need_followup"] = False
        return state

    merged = _merge_hits(state.get("hits") or [], outcome.hits)
    state["hits"] = merged
    state["search_results"] = format_hits(
        merged,
        limit=settings.clip_chars,
        snippet_chars=settings.snippet_chars,
    )
    state["sources"] = [hit.url for hit in merged]
    state["rounds"] = state.get("rounds", 0) + 1
    # 新材料进来，旧的分析/反思已经过期，清掉让下游重跑。
    reset_downstream(state)

    log.info(
        "检索完成（第 %d 轮）：新增 %d 条，累计 %d 条，引擎 %s",
        state["rounds"],
        len(outcome.hits),
        len(merged),
        ",".join(outcome.engines),
    )
    return state
