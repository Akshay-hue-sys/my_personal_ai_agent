from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import app as app_module
from ai_agent import agent as agent_module
from ai_agent.config import Settings
from ai_agent.tools_arxiv import ArxivPaperItem
from ai_agent.tools_weather import WeatherReport
from ai_agent.tools_youtube import YouTubeTranscriptResult


class _FakeAcquire:
    def __init__(self, conn: object) -> None:
        self._conn = conn

    async def __aenter__(self) -> object:
        return self._conn

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakePool:
    def __init__(self, conn: object) -> None:
        self._conn = conn

    def acquire(self) -> _FakeAcquire:
        return _FakeAcquire(self._conn)


class _FakeConn:
    async def fetchval(self, query: str, *args: object) -> object:
        if "information_schema.tables" in query:
            return False
        return 0

    async def fetchrow(self, query: str, *args: object) -> dict[str, int]:
        return {"calls": 1, "in_tok": 100, "out_tok": 25, "tot_tok": 125}

    async def fetch(self, query: str, *args: object) -> list[dict[str, object]]:
        if "FROM gemini_token_logs" in query:
            return [
                {
                    "source_app": "egm_goldfish",
                    "model_name": "gemini-2.5-flash",
                    "prompt_preview": "Extract points",
                    "input_tokens": 100,
                    "output_tokens": 25,
                    "total_tokens": 125,
                    "latency_ms": 210,
                    "created_at": datetime.now(UTC),
                }
            ]
        return []


class _FakeStore:
    def __init__(self) -> None:
        self.pool = _FakePool(_FakeConn())
        self.close = AsyncMock()
        self.save_session = AsyncMock()
        self.log_agent_run = AsyncMock()
        self.log_api_request = AsyncMock()
        self.log_system_error = AsyncMock()
        self.log_security_event = AsyncMock()
        self.log_youtube_search = AsyncMock()
        self.log_gemini_tokens = AsyncMock()
        self.get_cached_ste100 = AsyncMock(return_value=None)
        self.upsert_ste100_cache = AsyncMock()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    fake_store = _FakeStore()
    fake_settings = Settings(
        DATABASE_URL="postgresql://user:pass@localhost:5432/test",
        GEMINI_API_KEY="test-key",
        GEMINI_MODEL="gemini-2.5-flash",
        ARXIV_STORAGE_DIR=tmp_path / "arxiv_papers",
    )

    monkeypatch.setattr(app_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(app_module, "configure_local_logfire", lambda fastapi_app: None)
    monkeypatch.setattr(app_module, "LOCAL_TRACES_FILE", tmp_path / "logfire_traces.jsonl")
    monkeypatch.setattr(app_module, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(agent_module, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(app_module, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(
        app_module.PostgresStore,
        "connect",
        AsyncMock(return_value=fake_store),
    )

    with TestClient(app_module.app) as test_client:
        yield test_client


def test_ui_and_health_and_exclusions(client: TestClient) -> None:
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    html = ui_resp.text
    for tab_label in (
        "arXiv Unlimited Stream",
        "YouTube + STE100",
        "Live Weather",
        "Logs & Tokens",
    ):
        assert tab_label in html
    assert "AI Studio Chat" not in html
    assert "Saved to /artifacts" not in html

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"


def test_dashboard_and_retired_routes(client: TestClient) -> None:
    dash = client.get("/api/logs/dashboard?limit=5")
    assert dash.status_code == 200
    body = dash.json()
    assert body["coding_agent"] == []
    assert body["gemini_tokens"]["total_tokens"] == 125

    for retired in ("/api/chat", "/api/arxiv/search", "/api/logs/summary"):
        method = client.get if retired.startswith("/api/logs") else client.post
        assert method(retired).status_code == 404


def test_weather_and_arxiv_routes(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        app_module,
        "get_current_weather",
        AsyncMock(
            return_value=WeatherReport(
                city="Kolkata",
                country="India",
                latitude=22.57,
                longitude=88.36,
                temperature_c=30.0,
                apparent_temperature_c=32.0,
                humidity_percent=60,
                wind_speed_kmh=10.0,
                weather_summary="Clear sky",
            )
        ),
    )
    weather_resp = client.post("/api/weather", json={"city": "Kolkata"})
    assert weather_resp.status_code == 200
    assert "Clear sky" in weather_resp.json()["answer"]

    async def fake_stream(**kwargs: object):
        yield {"type": "meta", "topic": "attention", "total_available": 1, "target_limit": None}
        yield {
            "type": "paper",
            "paper": ArxivPaperItem(
                index=1,
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani"],
                published="2017-06-12",
                abstract="Transformer architecture.",
                pdf_url="https://arxiv.org/pdf/1706.03762.pdf",
            ).model_dump(),
        }
        yield {"type": "done", "count": 1, "total_available": 1}

    monkeypatch.setattr(app_module, "stream_arxiv_topic", fake_stream)
    stream_resp = client.post("/api/arxiv/search/stream", json={"topic": "attention"})
    assert stream_resp.status_code == 200
    assert "1706.03762" in stream_resp.text

    # Real traversal check runs before any download/network call
    bad_diag = client.post("/api/arxiv/diagrams", json={"arxiv_id": "../secret"})
    assert bad_diag.status_code == 400

    monkeypatch.setattr(
        app_module,
        "inspect_paper_diagrams",
        AsyncMock(
            return_value={"arxiv_id": "1706.03762", "has_diagrams": True, "diagram_pages": [3]}
        ),
    )
    diag_resp = client.post("/api/arxiv/diagrams", json={"arxiv_id": "1706.03762"})
    assert diag_resp.status_code == 200
    assert diag_resp.json()["has_diagrams"] is True

    monkeypatch.setattr(
        app_module,
        "extract_paper_viewer_payload",
        AsyncMock(
            return_value={
                "arxiv_id": "1706.03762",
                "total_pages": 15,
                "full_text": "Page 1",
                "diagrams": [],
            }
        ),
    )
    view_resp = client.post("/api/arxiv/view", json={"arxiv_id": "1706.03762"})
    assert view_resp.status_code == 200
    assert view_resp.json()["total_pages"] == 15


def test_youtube_and_artifact_routes(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    yt_payload = YouTubeTranscriptResult(
        video_id="dQw4w9WgXcQ",
        video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        language="en",
        source_backend="youtube-transcript-api",
        segment_count=2,
        formatted_transcript="[00:00] Intro line.\n\n[00:10] Main point.",
    )
    monkeypatch.setattr(
        app_module,
        "fetch_youtube_transcript_payload",
        AsyncMock(return_value=yt_payload),
    )
    monkeypatch.setattr(
        app_module,
        "run_goldfish_ste100_summary",
        AsyncMock(return_value="- [00:00] The video introduces the topic."),
    )

    tr_resp = client.post("/api/youtube/transcript", json={"url": "dQw4w9WgXcQ"})
    assert tr_resp.status_code == 200
    assert tr_resp.json()["video_id"] == "dQw4w9WgXcQ"

    ste_resp = client.post("/api/youtube/ste100", json={"url": "dQw4w9WgXcQ"})
    assert ste_resp.status_code == 200
    ste_data = ste_resp.json()
    assert ste_data["ste100_summary"] == "- [00:00] The video introduces the topic."

    dl_resp = client.get(ste_data["artifact_url"])
    assert dl_resp.status_code == 200
    assert "The video introduces the topic." in dl_resp.text

    monkeypatch.setattr(
        app_module,
        "fetch_youtube_transcript_payload",
        AsyncMock(side_effect=ValueError("Could not extract a valid YouTube video ID")),
    )
    bad_ste = client.post("/api/youtube/ste100", json={"url": "https://example.com/bad"})
    assert bad_ste.status_code == 400
