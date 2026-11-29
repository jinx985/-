from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from typing import Callable

from .config import Settings
from .graph import build_graph
from .state import ResearchState, new_state

STEP_LABELS = {
    "supervisor": "规划/路由",
    "search": "检索",
    "analyst": "分析",
    "reflect": "反思",
    "writer": "撰写",
}

NodeHook = Callable[[str, ResearchState], None]


def run_research(
    topic: str,
    settings: Settings | None = None,
    on_node: NodeHook | None = None,
    stream: bool = True,
) -> ResearchState:
    """跑一条完整流水线，返回最终状态。

    流式和非流式只走一遍图。之前 stream 之后又 invoke 一次，等于把整条流程
    连同所有模型调用执行两遍，账单翻倍而结果没变。
    """
    settings = settings or Settings.from_env()
    graph = build_graph(settings)
    initial = new_state(topic)
    config = {"recursion_limit": settings.recursion_limit}

    if not stream:
        return {**initial, **graph.invoke(initial, config=config)}

    final: ResearchState = initial
    for chunk in graph.stream(initial, config=config):
        for node, values in chunk.items():
            final = {**final, **values}
            if on_node is not None:
                on_node(node, final)

    return final


def _print_step(node: str, state: ResearchState) -> None:
    label = STEP_LABELS.get(node, node)
    print(f"[{label}] 下一步：{state.get('current_step', '')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="多智能体研究助手")
    parser.add_argument("-t", "--topic", help="研究主题，省略则交互输入")
    parser.add_argument("-m", "--model", help="覆盖 MODEL_NAME")
    parser.add_argument("-q", "--quiet", action="store_true", help="只输出最终报告")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    settings = Settings.from_env()
    if args.model:
        settings = replace(settings, model=args.model)

    topic = (args.topic or input("研究主题：")).strip()
    if len(topic) < 2:
        parser.error("研究主题至少两个字")

    result = run_research(
        topic,
        settings=settings,
        on_node=None if args.quiet else _print_step,
    )

    report = result.get("report") or "（没有生成报告，检查 errors 字段）"
    print("\n" + "=" * 60)
    print(report)

    if result.get("errors"):
        print("\n执行过程中的问题：")
        for item in result["errors"]:
            print(f"  - {item}")

    return 0 if result.get("report") else 1


if __name__ == "__main__":
    raise SystemExit(main())
