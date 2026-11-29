from __future__ import annotations

import json
import logging
import re

from ..config import Settings
from ..llm import ChatModel
from ..state import ResearchState, is_exhausted, record_failure
from ..utils import clip

log = logging.getLogger(__name__)

PROMPT = """你在判断一次研究任务的资料是否够用。

主题：{topic}

已有材料（{count} 条）：
{material}

已有分析：
{analysis}

判断：这些材料是否足以支撑一份可信的研究报告？
如果关键事实、数据或反面观点明显缺失，给出最多 {limit} 条能被搜索引擎直接使用的补充检索式。

只输出 JSON，不要解释、不要代码块：
{{"sufficient": true 或 false, "queries": ["补充检索式"], "reason": "一句话理由"}}"""

FAILED = "[反思不可用] 未能评估材料充分性，按材料已足够处理。"

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_reflection(text: str, limit: int) -> tuple[bool, list[str], str]:
    """解析模型返回的 JSON。

    模型经常裹代码块或者前后加话，所以先剥一层围栏，再用首尾大括号兜底。
    解析不出来一律当「够用」，别让格式问题卡住整条流程。
    """
    raw = _FENCE.sub("", (text or "").strip())
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return True, [], ""

    try:
        data = json.loads(raw[start : end + 1])
    except (ValueError, TypeError):
        return True, [], ""

    if not isinstance(data, dict):
        return True, [], ""

    sufficient = bool(data.get("sufficient", True))
    queries = [str(item).strip() for item in (data.get("queries") or []) if str(item).strip()]
    reason = str(data.get("reason") or "").strip()
    return sufficient, queries[:limit], reason


def reflect_node(state: ResearchState, llm: ChatModel, settings: Settings) -> ResearchState:
    """评估材料够不够，不够就产出补充检索式。

    不做路由，只写 need_followup / followup_queries；要不要回 search 由 supervisor 定。
    """
    material = clip(state.get("search_results"), settings.clip_chars)
    analysis = clip(state.get("analysis"), settings.clip_chars)

    if not material or not analysis:
        # 没有材料或没有分析时反思没有意义，直接按够用处理，免得空转。
        state["reflection"] = FAILED
        state["need_followup"] = False
        state["followup_queries"] = []
        return state

    prompt = PROMPT.format(
        topic=state["topic"],
        count=len(state.get("hits") or []),
        material=material,
        analysis=analysis,
        limit=settings.max_sub_tasks,
    )

    try:
        response = llm.invoke(prompt)
        sufficient, queries, reason = parse_reflection(str(response.content), settings.max_sub_tasks)
    except Exception as exc:
        record_failure(state, "reflect", exc)
        log.warning("反思失败（第 %s 次）：%s", state["attempts"]["reflect"], exc)
        if is_exhausted(state, "reflect", settings.max_attempts):
            state["reflection"] = FAILED
            state["need_followup"] = False
            state["followup_queries"] = []
        return state

    state["reflection"] = reason or ("材料充分" if sufficient else "材料不足，需要补搜")
    state["need_followup"] = (not sufficient) and bool(queries)
    state["followup_queries"] = queries if state["need_followup"] else []
    return state
