from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Sequence
from urllib.parse import quote_plus, urlsplit, urlunsplit

import requests

from ..config import Settings
from ..utils import clip

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)


@dataclass(frozen=True)
class Hit:
    title: str
    url: str
    snippet: str


@dataclass
class SearchOutcome:
    hits: list[Hit] = field(default_factory=list)
    engines: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


Engine = Callable[[requests.Session, str, int, float], list[Hit]]


# ---------------------------------------------------------------------------
# 三个引擎
# ---------------------------------------------------------------------------

def search_tavily(session: requests.Session, query: str, limit: int, timeout: float) -> list[Hit]:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY 未配置")

    resp = session.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "max_results": limit,
            "search_depth": "basic",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return [
        Hit(
            title=row.get("title", ""),
            url=row.get("url", ""),
            snippet=row.get("content", ""),
        )
        for row in resp.json().get("results", [])
    ]


def search_bing(session: requests.Session, query: str, limit: int, timeout: float) -> list[Hit]:
    """抓 Bing 结果页。

    没有官方免费 API，只能解析 HTML：Bing 改一次前端结构这里就会失效，
    所以它排在 Tavily 之后、DuckDuckGo 之前——能用的概率比 DDG 高，但可靠性最低。
    """
    from bs4 import BeautifulSoup

    resp = session.get(
        f"https://www.bing.com/search?q={quote_plus(query)}&count={limit}",
        timeout=timeout,
    )
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    hits: list[Hit] = []
    for item in soup.select("li.b_algo")[:limit]:
        link = item.select_one("h2 a")
        if link is None or not link.get("href"):
            continue
        snippet = item.select_one(".b_caption p") or item.select_one("p")
        hits.append(
            Hit(
                title=link.get_text(" ", strip=True),
                url=str(link["href"]),
                snippet=snippet.get_text(" ", strip=True) if snippet else "",
            )
        )
    return hits


def search_duckduckgo(session: requests.Session, query: str, limit: int, timeout: float) -> list[Hit]:
    from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        rows = list(ddgs.text(query, max_results=limit))

    return [
        Hit(
            title=row.get("title", ""),
            url=row.get("href", ""),
            snippet=row.get("body", ""),
        )
        for row in rows
    ]


ENGINES: tuple[tuple[str, Engine], ...] = (
    ("tavily", search_tavily),
    ("bing", search_bing),
    ("duckduckgo", search_duckduckgo),
)


# ---------------------------------------------------------------------------
# 调度与格式化
# ---------------------------------------------------------------------------

def normalize_url(url: str) -> str:
    """把 URL 归一化成用于去重的 key；非法 URL 返回空串。"""
    parts = urlsplit(url.strip())
    if not parts.scheme or not parts.netloc:
        return ""
    # 同一篇文章常带不同的 utm_* / #anchor，去掉后再去重。
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def _search_one(
    session: requests.Session,
    query: str,
    settings: Settings,
    engines: Sequence[tuple[str, Engine]],
    outcome: SearchOutcome,
) -> list[Hit]:
    for name, engine in engines:
        try:
            hits = engine(session, query, settings.max_results_per_query, settings.search_timeout)
        except Exception as exc:  # 单个引擎失败不应该影响其它引擎
            outcome.errors.append(f"{name}: {exc}")
            log.debug("搜索引擎 %s 失败：%s", name, exc)
            continue

        if hits:
            if name not in outcome.engines:
                outcome.engines.append(name)
            return hits
        outcome.errors.append(f"{name}: 没有返回结果")

    return []


def _new_session() -> requests.Session:
    """每条查询一个新 session。requests.Session 不是线程安全的。"""
    session = requests.Session()
    session.headers.update(
        {"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"}
    )
    return session


def _run_query(
    query: str,
    settings: Settings,
    engines: Sequence[tuple[str, Engine]],
) -> tuple[list[Hit], SearchOutcome]:
    """跑单条查询，返回（命中的结果、这次查询产生的引擎/错误信息）。"""
    outcome = SearchOutcome()
    hits = _search_one(_new_session(), query, settings, engines, outcome)
    return hits, outcome


def search_many(
    queries: Sequence[str],
    settings: Settings,
    engines: Sequence[tuple[str, Engine]] | None = None,
) -> SearchOutcome:
    """并发检索多条查询，按 URL 去重。

    并发只在查询之间；单个查询内部还是三个引擎串行降级。
    结果按入参顺序合并，同一组查询跑两次编号一致。
    """
    engines = engines or ENGINES
    queries = list(queries)
    if not queries:
        return SearchOutcome()

    workers = max(1, min(settings.max_concurrency, len(queries)))
    if workers == 1:
        results = [_run_query(query, settings, engines) for query in queries]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda query: _run_query(query, settings, engines), queries))

    outcome = SearchOutcome()
    seen: set[str] = set()

    for hits, partial in results:
        outcome.errors.extend(partial.errors)
        for name in partial.engines:
            if name not in outcome.engines:
                outcome.engines.append(name)
        for hit in hits:
            key = normalize_url(hit.url)
            if not key or key in seen:
                continue
            seen.add(key)
            outcome.hits.append(hit)

    return outcome


def format_hits(hits: Sequence[Hit], limit: int, snippet_chars: int = 240) -> str:
    """把结果拼成给模型看的纯文本，总长度不超过 limit。"""
    blocks: list[str] = []
    used = 0

    for index, hit in enumerate(hits, start=1):
        block = f"[{index}] {hit.title}\n{hit.url}\n{clip(hit.snippet, snippet_chars)}"
        if used + len(block) > limit:
            break
        blocks.append(block)
        used += len(block) + 2

    return "\n\n".join(blocks)
