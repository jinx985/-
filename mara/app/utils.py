from __future__ import annotations


def clip(text: str | None, limit: int) -> str:
    """截断长文本。

    模型上下文不是免费的，检索结果和中间产物在进 prompt 前都要过一遍这里；
    截断处留一个省略号，方便在日志里看出「这里是被砍掉的」而不是「模型没读到」。
    """
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"
