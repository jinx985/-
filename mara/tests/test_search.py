from __future__ import annotations

import time
from dataclasses import replace

from app.tools.search import Hit, format_hits, normalize_url, search_many


def hit(url: str = "https://example.com/a", title: str = "标题", snippet: str = "摘要") -> Hit:
    return Hit(title=title, url=url, snippet=snippet)


def engine(name: str, hits: list[Hit] | None = None, error: Exception | None = None):
    def run(session, query, limit, timeout):
        if error is not None:
            raise error
        return list(hits or [])

    return (name, run)


def test_falls_back_to_next_engine(settings):
    outcome = search_many(
        ["q"],
        settings,
        engines=[
            engine("tavily", error=RuntimeError("TAVILY_API_KEY 未配置")),
            engine("bing", hits=[hit()]),
        ],
    )

    assert [item.url for item in outcome.hits] == ["https://example.com/a"]
    assert outcome.engines == ["bing"]
    assert any("tavily" in item for item in outcome.errors)


def test_all_engines_fail_returns_empty(settings):
    outcome = search_many(
        ["q"],
        settings,
        engines=[engine("a", error=RuntimeError("x")), engine("b", error=RuntimeError("y"))],
    )

    assert outcome.hits == []
    assert len(outcome.errors) == 2


def test_empty_result_is_treated_as_failure(settings):
    outcome = search_many(
        ["q"],
        settings,
        engines=[engine("a", hits=[]), engine("b", hits=[hit()])],
    )

    assert outcome.engines == ["b"]
    assert any("没有返回结果" in item for item in outcome.errors)


def test_dedupes_same_page_across_queries(settings):
    # 同一个 URL 带不同的 utm 参数和锚点，应该只留一条
    outcome = search_many(
        ["q1", "q2"],
        settings,
        engines=[
            engine(
                "a",
                hits=[
                    hit(url="https://example.com/a?utm_source=x#top"),
                    hit(url="https://EXAMPLE.com/a"),
                ],
            )
        ],
    )

    assert len(outcome.hits) == 1


def test_keeps_distinct_urls(settings):
    outcome = search_many(
        ["q"],
        settings,
        engines=[engine("a", hits=[hit(url="https://example.com/a"), hit(url="https://example.com/b")])],
    )

    assert len(outcome.hits) == 2


def test_format_hits_stays_within_budget():
    hits = [hit(url=f"https://example.com/{index}", snippet="x" * 500) for index in range(6)]

    text = format_hits(hits, limit=200, snippet_chars=50)

    assert len(text) <= 200
    assert "…" in text
    assert "https://example.com/0" in text


def test_format_hits_numbers_results():
    text = format_hits([hit(), hit(url="https://example.com/b")], limit=1000)

    assert text.startswith("[1]")
    assert "[2]" in text


# ---------------------------------------------------------------------------
# 并发
# ---------------------------------------------------------------------------

def slow_engine(delay: float, name: str = "slow"):
    """每条查询都 sleep 一小段的假引擎，用来观察是否真的并发了。"""

    def run(session, query, limit, timeout):
        time.sleep(delay)
        return [hit(url=f"https://example.com/{query}")]

    return (name, run)


def echo_engine(name: str = "echo"):
    def run(session, query, limit, timeout):
        return [hit(url=f"https://example.com/{query}")]

    return (name, run)


def test_runs_queries_concurrently(settings):
    queries = ["a", "b", "c", "d"]

    started = time.perf_counter()
    outcome = search_many(queries, replace(settings, max_concurrency=4), engines=[slow_engine(0.2)])
    elapsed = time.perf_counter() - started

    assert len(outcome.hits) == 4
    # 串行跑完要 0.8s 左右；并发应该只有 0.2s 量级
    assert elapsed < 0.55, f"看起来没有并发，耗时 {elapsed:.2f}s"


def test_concurrency_can_be_disabled(settings):
    queries = ["a", "b"]

    started = time.perf_counter()
    outcome = search_many(queries, replace(settings, max_concurrency=1), engines=[slow_engine(0.2)])
    elapsed = time.perf_counter() - started

    assert len(outcome.hits) == 2
    # max_concurrency=1 时退回串行，两条各 0.2s
    assert elapsed >= 0.35


def test_merges_results_in_query_order(settings):
    outcome = search_many(
        ["a", "b", "c"],
        replace(settings, max_concurrency=3),
        engines=[echo_engine()],
    )

    # 编号顺序必须稳定，报告里的 [1][2][3] 才有意义
    assert [item.url for item in outcome.hits] == [
        "https://example.com/a",
        "https://example.com/b",
        "https://example.com/c",
    ]


def test_no_queries_returns_empty(settings):
    assert search_many([], settings).hits == []


def test_normalize_url_strips_tracking():
    assert normalize_url("https://Example.com/A/?utm_source=x#top") == "https://example.com/A"
    assert normalize_url("not a url") == ""
