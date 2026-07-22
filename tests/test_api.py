"""Tests for the FastAPI backend (api.py)."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

# api.py lives at the repo root, not in the installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import app  # noqa: E402

client = TestClient(app)


def test_info_reports_passage_count():
    resp = client.get("/api/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "Nahjul Balagha"
    assert body["passages"] >= 10


def test_on_topic_query_returns_cited_results():
    resp = client.post("/api/ask", json={"question": "knowledge versus wealth"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["found"] is True
    assert body["results"]
    refs = [r["ref"] for r in body["results"]]
    assert "Saying 131" in refs or "Saying 113" in refs
    for r in body["results"]:
        assert r["ref"] and r["text"] and r["score"] >= 0


def test_off_topic_query_is_declined():
    resp = client.post(
        "/api/ask", json={"question": "how to deploy a docker container to kubernetes"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["found"] is False
    assert body["results"] == []
