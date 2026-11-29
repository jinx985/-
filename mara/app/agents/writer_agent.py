from __future__ import annotations

import logging

from ..config import Settings
from ..llm import ChatModel
from ..state import ResearchState, is_exhausted, record_failure
from ..utils import clip

log = logging.getLogger(__name__)

PROMPT = """写一份关于「{topic}」的研究报告。

检索材料：
{material}

分析结论：
{analysis}

写作要求：
1. 开头一句话给出结论，再展开背景、关键发现、风险或局限。
2. 只用上面的材料，缺数据就直接说缺，不要编造数字、机构名或年份。
3. Markdown 格式，800 字左右，标题层级不要超过两级。
4. 结尾列出引用到的来源编号即可，不要重复贴 URL。"""

FAILED = "[报告生成失败] 撰写模型多次调用失败，请检查模型连通性后重试。"


def writer_node(state: ResearchState, llm: ChatModel, settings: Settings) -> ResearchState:
    prompt = PROMPT.format(
        topic=state["topic"],
        material=clip(state.get("search_results"), settings.clip_chars),
        analysis=clip(state.get("analysis"), settings.clip_chars) or "（无分析结果，请仅依据检索材料）",
    )

    try:
        response = llm.invoke(prompt)
        state["report"] = str(response.content).strip()
    except Exception as exc:
        record_failure(state, "writer", exc)
        log.warning("撰写失败（第 %s 次）：%s", state["attempts"]["writer"], exc)
        if is_exhausted(state, "writer", settings.max_attempts):
            state["report"] = FAILED

    return state
