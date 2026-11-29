from __future__ import annotations

import logging

from ..config import Settings
from ..llm import ChatModel
from ..state import ResearchState, is_exhausted, record_failure
from ..utils import clip

log = logging.getLogger(__name__)

PROMPT = """分析下面这批检索材料，主题是「{topic}」。

{material}

请输出三部分：
1. 关键发现：3 条以内，每条一句话，尽量带上材料编号（如 [2]）和数据。
2. 分歧点：材料之间互相矛盾或口径不一致的地方，没有就写「无明显分歧」。
3. 信息缺口：这批材料没覆盖到的问题。

只依据材料内容，不要补充材料里没有的数字或结论。不要复述原文。"""

FAILED = "[分析不可用] 分析模型多次调用失败，报告将跳过分析部分。"


def analyst_node(state: ResearchState, llm: ChatModel, settings: Settings) -> ResearchState:
    material = clip(state.get("search_results"), settings.clip_chars)

    if not material:
        # 检索还没成功，先不浪费一次模型调用。
        return state

    prompt = PROMPT.format(topic=state["topic"], material=material)

    try:
        response = llm.invoke(prompt)
        state["analysis"] = str(response.content).strip()
        return state
    except Exception as exc:
        record_failure(state, "analyst", exc)
        log.warning("分析失败（第 %s 次）：%s", state["attempts"]["analyst"], exc)
        if is_exhausted(state, "analyst", settings.max_attempts):
            state["analysis"] = FAILED
        return state
