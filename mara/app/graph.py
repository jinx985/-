from __future__ import annotations

from langgraph.graph import END, StateGraph

from .agents import analyst_node, reflect_node, search_node, supervisor_node, writer_node
from .agents.supervisor import route
from .config import Settings
from .llm import ChatModel, create_chat_model
from .state import ResearchState

WORKERS = ("search", "analyst", "reflect", "writer")


def build_graph(
    settings: Settings | None = None,
    supervisor: ChatModel | None = None,
    analyst: ChatModel | None = None,
    reflect: ChatModel | None = None,
    writer: ChatModel | None = None,
):
    """编译状态图。

    模型都能从外面传，测试塞假对象就行，不用 Key 也不用网络。
    """
    settings = settings or Settings.from_env()
    supervisor = supervisor or create_chat_model(settings, temperature=0.2)
    analyst = analyst or create_chat_model(settings, temperature=0.2)
    reflect = reflect or create_chat_model(settings, temperature=0.0)
    writer = writer or create_chat_model(settings, temperature=0.4)

    graph = StateGraph(ResearchState)

    graph.add_node("supervisor", lambda state: supervisor_node(state, supervisor, settings))
    graph.add_node("search", lambda state: search_node(state, settings))
    graph.add_node("analyst", lambda state: analyst_node(state, analyst, settings))
    graph.add_node("reflect", lambda state: reflect_node(state, reflect, settings))
    graph.add_node("writer", lambda state: writer_node(state, writer, settings))

    graph.set_entry_point("supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route,
        {name: name for name in WORKERS} | {"done": END},
    )

    for name in WORKERS:
        graph.add_edge(name, "supervisor")

    return graph.compile()
