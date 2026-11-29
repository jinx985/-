from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_short_topic_is_rejected_before_calling_models():
    response = client.post("/research", json={"topic": "a"})

    assert response.status_code == 422


def test_research_is_not_exposed_as_get():
    # GET 触发整条流水线既不符合语义也容易被爬虫误触发，只保留 POST
    response = client.get("/research/AI%20教育")

    assert response.status_code == 404
