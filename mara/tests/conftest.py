from __future__ import annotations

import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    """测试用配置：不联网、不读 .env，参数都缩到最小。"""
    return Settings(
        model="fake-model",
        max_sub_tasks=3,
        max_queries=2,
        max_attempts=2,
        clip_chars=400,
        snippet_chars=60,
    )
