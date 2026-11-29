"""自检脚本：确认配置、模型连通性、搜索链路是否可用。

用法：
    python scripts/check_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from app.config import Settings  # noqa: E402
from app.llm import create_chat_model  # noqa: E402
from app.tools.search import search_many  # noqa: E402


def mask(secret: str) -> str:
    if not secret or secret == "EMPTY":
        return "(未设置)"
    return secret[:6] + "..." + secret[-4:] if len(secret) > 12 else "***"


def main() -> int:
    settings = Settings.from_env()

    print(f"模型      : {settings.model}")
    print(f"BASE_URL  : {settings.base_url or '(OpenAI 官方)'}")
    print(f"API_KEY   : {mask(settings.api_key)}")
    print()

    failures = 0

    print("1) 模型连通性 ...", end=" ", flush=True)
    try:
        reply = create_chat_model(settings).invoke("只回复两个字：正常")
        print(f"ok（{reply.content.strip()[:20]}）")
    except Exception as exc:
        failures += 1
        print(f"失败：{exc}")

    print("2) 搜索链路 ...", end=" ", flush=True)
    outcome = search_many(["Python 3.15 发布说明"], settings)
    if outcome.hits:
        print(f"ok（{len(outcome.hits)} 条，引擎 {', '.join(outcome.engines)}）")
    else:
        failures += 1
        print("失败：" + "；".join(outcome.errors))

    print()
    print("全部通过" if failures == 0 else f"{failures} 项未通过，按上面的提示检查 .env")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
