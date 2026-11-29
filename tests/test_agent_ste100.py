from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import logfire
import pytest
from google import genai

from ai_agent import agent
from ai_agent.agent import (
    Ste100Bullet,
    Ste100Summary,
    run_goldfish_ste100_summary,
    validate_and_render_ste100,
    write_markdown_artifact,
)
from ai_agent.config import Settings


def test_validate_and_render_ste100_enforces_rules() -> None:
    long_sentence = (
        "This model processes incoming user queries in real time and produces clean "
        "structured responses with reliable accuracy across every task."
    )
    summary = Ste100Summary(
        bullets=[
            Ste100Bullet(
                timestamp="1:05",
                sentences=[
                    "Gemini 2.5 runs fast; latency is 1.2 seconds.",
                    long_sentence,
                ],
            )
        ]
    )
    rendered = validate_and_render_ste100(summary)
    assert rendered.startswith("- [01:05] ")
    assert ";" not in rendered
    assert "Gemini 2.5 runs fast." in rendered
    assert "latency is 1.2 seconds." in rendered

    body = rendered.removeprefix("- [01:05] ")
    for sentence in re.split(r"(?<!\d)\.(?=\s|$)", body):
        cleaned = sentence.strip()
        if cleaned:
            assert len(cleaned.split()) <= 20


def test_validate_and_render_ste100_rejects_bad_timestamp() -> None:
    summary = Ste100Summary(
        bullets=[Ste100Bullet(timestamp="soon", sentences=["Valid short sentence."])]
    )
    with pytest.raises(ValueError, match="Invalid STE100 timestamp"):
        validate_and_render_ste100(summary)


def test_write_markdown_artifact_writes_to_artifacts_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent, "ARTIFACTS_DIR", tmp_path)
    filename = write_markdown_artifact("youtube_ste100_abc123", "# Summary\n\n- [00:10] Works.")
    saved = tmp_path / filename
    assert saved.is_file()
    assert "Works." in saved.read_text(encoding="utf-8")


def test_run_goldfish_ste100_summary_uses_google_genai_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeModels:
        async def generate_content(self, *, model: str, contents: str, config: object) -> object:
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                parsed=Ste100Summary(
                    bullets=[
                        Ste100Bullet(
                            timestamp="[00:12]",
                            sentences=["The speaker explains attention layers."],
                        )
                    ]
                ),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=42,
                    candidates_token_count=11,
                    total_token_count=53,
                ),
            )

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            captured["client_kwargs"] = kwargs
            self.aio = SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(genai, "Client", FakeClient)
    logfire.configure(send_to_logfire=False, console=False)

    cfg = Settings(
        DATABASE_URL="postgresql://user:pass@localhost:5432/test",
        GEMINI_API_KEY="test-key",
        GEMINI_MODEL="gemini-2.5-flash",
    )
    mock_db = AsyncMock()
    session_id = uuid.uuid4()

    out = asyncio.run(
        run_goldfish_ste100_summary(
            raw_text="[00:12] Attention layers connect input tokens directly.",
            video_id="dQw4w9WgXcQ",
            settings=cfg,
            db=mock_db,
            session_id=session_id,
        )
    )

    assert out == "- [00:12] The speaker explains attention layers."
    assert captured["model"] == "gemini-2.5-flash"
    cfg_obj = captured["config"]
    assert cfg_obj.response_mime_type == "application/json"  # type: ignore[attr-defined]
    assert cfg_obj.response_schema is Ste100Summary  # type: ignore[attr-defined]
    assert cfg_obj.thinking_config.thinking_budget == 0  # type: ignore[attr-defined]
    mock_db.log_gemini_tokens.assert_awaited_once()
