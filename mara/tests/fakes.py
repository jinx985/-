from __future__ import annotations

from types import SimpleNamespace


class FakeModel:
    """按顺序返回预设内容的假模型，用来替掉 ChatOpenAI。

    reply 传异常实例可以模拟调用失败，行内就能断言「失败一次后是否重试」。
    """

    def __init__(self, *replies):
        self._replies = list(replies)
        self.prompts: list[str] = []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def invoke(self, prompt, **kwargs):
        self.prompts.append(str(prompt))
        if not self._replies:
            raise AssertionError("FakeModel 的预设回复已经用完了")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=reply)
