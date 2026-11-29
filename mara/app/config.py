from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# 读项目根目录的 .env。按文件位置算，不依赖 cwd。
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # python-dotenv 没装时退回「只读系统环境变量」
    pass

DEFAULT_MODEL = "gpt-4o-mini"


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} 应该是整数，拿到的是 {raw!r}") from None


@dataclass(frozen=True)
class Settings:
    """一次运行用到的全部参数。

    做成不可变对象而不是在模块里到处 os.getenv，有两个好处：测试可以直接构造一份
    假的配置，不用 patch 环境变量；命令行加 --model 时只改这一份，不影响进程环境。
    """

    model: str = DEFAULT_MODEL
    base_url: str | None = None
    api_key: str = "EMPTY"

    max_sub_tasks: int = 3
    max_queries: int = 3
    max_results_per_query: int = 4
    max_attempts: int = 2
    # 最多做几轮检索（含首次）。2 表示「首次 + 一次补搜」。
    max_rounds: int = 2
    # 多条检索式并发执行的上限；设成 1 就退回串行。
    max_concurrency: int = 4
    recursion_limit: int = 30

    search_timeout: float = 12.0
    clip_chars: int = 1500
    snippet_chars: int = 240

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model=os.getenv("MODEL_NAME", DEFAULT_MODEL),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            # 本地 Ollama 之类的服务不校验 Key，但 SDK 要求非空，给个占位值。
            api_key=os.getenv("OPENAI_API_KEY") or "EMPTY",
            max_sub_tasks=_int_env("MAX_SUB_TASKS", 3),
            max_queries=_int_env("MAX_QUERIES", 3),
            max_results_per_query=_int_env("RESULTS_PER_QUERY", 4),
            max_attempts=_int_env("MAX_ATTEMPTS", 2),
            max_rounds=_int_env("MAX_ROUNDS", 2),
            max_concurrency=_int_env("MAX_CONCURRENCY", 4),
            recursion_limit=_int_env("RECURSION_LIMIT", 30),
        )
