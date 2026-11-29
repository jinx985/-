from __future__ import annotations

from typing import Any, Protocol
from langchain_openai import ChatOpenAI
from .config import Settings
class ChatModel(Protocol):
    """节点实际用到的接口只有 invoke。

    不直接依赖 ChatOpenAI 的具体类型，测试里塞一个返回固定文本的假对象就能跑，
    不用起网络、不用真 Key。
    """

    def invoke(self, input: Any, **kwargs: Any) -> Any: ...


def create_chat_model(settings: Settings, temperature: float = 0.2) -> ChatOpenAI:
    """创建 ChatOpenAI。

    所有 OpenAI 兼容服务都能用：base_url 指向 DeepSeek / 智谱 / 千问 / Ollama 即可，
    模型名从 MODEL_NAME 或命令行传进来。
    """
    return ChatOpenAI(
        model=settings.model,
        base_url=settings.base_url,
        api_key=settings.api_key,
        temperature=temperature,
    )
