from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import replace

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import Settings
from .main import run_research

log = logging.getLogger(__name__)


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    # 默认只放开本地 UI，需要别的来源就配 CORS_ORIGINS=...
    return origins or ["http://localhost:7860", "http://localhost:8000"]


app = FastAPI(
    title="Multi-Agent Research Assistant",
    description="Supervisor + 4 worker 的研究助手 HTTP 接口",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=500, description="研究主题")
    model: str | None = Field(None, description="覆盖 MODEL_NAME，留空用环境变量")


class ResearchResponse(BaseModel):
    topic: str
    status: str
    report: str | None = None
    sources: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": Settings.from_env().model}


@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest) -> ResearchResponse:
    settings = Settings.from_env()
    if request.model:
        settings = replace(settings, model=request.model)

    try:
        # 整条流水线是同步阻塞的（HTTP 搜索 + 同步模型调用），丢到线程里跑，
        # 否则一个请求就能把事件循环卡住几十秒。
        result = await asyncio.to_thread(run_research, request.topic, settings, None, False)
    except Exception as exc:
        log.exception("研究流程异常")
        raise HTTPException(status_code=500, detail=f"研究流程执行失败：{exc}") from exc

    report = result.get("report") or ""
    return ResearchResponse(
        topic=result.get("topic", request.topic),
        status="completed" if report and not report.startswith("[") else "degraded",
        report=report or None,
        sources=result.get("sources", []),
        errors=result.get("errors", []),
    )
