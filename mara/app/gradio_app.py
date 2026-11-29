from __future__ import annotations

from dataclasses import replace

import gradio as gr

from .config import Settings
from .main import run_research

MODEL_CHOICES = ["deepseek-v4-pro", "deepseek-flash", "qwen-plus", "glm-4-flash", "gpt-4o-mini"]

# supervisor 每轮都会回到图上，进度按节点名取一个近似值就够了，
# 精确到百分比意义不大，用户要的是「还在动」。
PROGRESS = {"supervisor": 0.15, "search": 0.35, "analyst": 0.55, "reflect": 0.7, "writer": 0.9}
LABELS = {
    "supervisor": "规划检索式",
    "search": "检索中",
    "analyst": "分析中",
    "reflect": "评估材料",
    "writer": "撰写报告",
}


def research_with_ui(topic: str, model: str, progress=gr.Progress()):
    topic = (topic or "").strip()
    if len(topic) < 2:
        return "请输入至少两个字的研究主题。", "", ""

    settings = Settings.from_env()
    if model.strip():
        settings = replace(settings, model=model.strip())

    def on_node(node: str, state: dict) -> None:
        progress(PROGRESS.get(node, 0.95), desc=LABELS.get(node, node))

    try:
        result = run_research(topic, settings=settings, on_node=on_node)
    except Exception as exc:  # 界面上要给一句话，不是堆栈
        return f"执行失败：{exc}", "", ""

    queries = "\n".join(f"- {item}" for item in result.get("sub_tasks", []))
    intermediate = "\n\n".join(
        part
        for part in (
            f"**检索式**\n{queries}" if queries else "",
            f"**检索材料**\n{result.get('search_results') or '（无）'}",
            f"**分析**\n{result.get('analysis') or '（无）'}",
        )
        if part
    )

    errors = result.get("errors") or []
    status = "\n".join(f"- {item}" for item in errors) if errors else "无"

    return intermediate, result.get("report") or "（没有生成报告）", status


with gr.Blocks(title="多智能体研究助手", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 多智能体研究助手\n"
        "输入主题，Supervisor 规划检索式，检索 → 分析 → 撰写依次执行。"
    )

    with gr.Row():
        topic_input = gr.Textbox(label="研究主题", placeholder="例如：国产大模型在教育行业的落地情况", lines=2, scale=3)
        model_input = gr.Dropdown(
            label="模型",
            choices=MODEL_CHOICES,
            value=Settings.from_env().model,
            allow_custom_value=True,
            scale=1,
        )

    run_button = gr.Button("开始研究", variant="primary")

    with gr.Tabs():
        with gr.Tab("中间过程"):
            intermediate_output = gr.Markdown("提交后显示检索式与中间产物")
        with gr.Tab("最终报告"):
            report_output = gr.Markdown("报告会显示在这里")
        with gr.Tab("执行记录"):
            status_output = gr.Markdown("无")

    run_button.click(
        fn=research_with_ui,
        inputs=[topic_input, model_input],
        outputs=[intermediate_output, report_output, status_output],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
