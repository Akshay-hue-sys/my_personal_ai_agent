from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Enforce 100% offline compression, fast fallback, and clean logs before importing headroom
os.environ.setdefault("HEADROOM_OFFLINE", "1")
os.environ.setdefault("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.05")
logging.getLogger("headroom").setLevel(logging.ERROR)

from headroom import compress

logger = logging.getLogger("ai_agent.compressor")

# --- Adjustable Configuration Constants ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKEN_USAGE_LOG_FILE = PROJECT_ROOT / "logs" / "token_usage.jsonl"
ENABLE_TOKEN_COMPRESSION = True
MIN_CHARS_TO_COMPRESS = 400
HEADROOM_MODEL_HINT = "gpt-4o"


def append_token_log(entry: dict[str, object]) -> None:
    """Append a structured JSON line to `logs/token_usage.jsonl` for local token auditing."""
    try:
        TOKEN_USAGE_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        record = {"timestamp": datetime.now(UTC).isoformat(), **entry}
        with TOKEN_USAGE_LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.debug("Token log write skipped: %s", exc)


def compress_tool_payload(
    raw_content: str,
    user_query: str = "Inspect tool output",
    tool_name: str = "tool_output",
) -> str:
    """
    Compress a tool output string locally via Headroom in <1ms before sending it to Gemini,
    and log `tokens_saved` to `logs/token_usage.jsonl` whenever tokens are reduced.
    """
    if not ENABLE_TOKEN_COMPRESSION or len(raw_content) < MIN_CHARS_TO_COMPRESS:
        return raw_content

    synthetic_messages: list[dict[str, Any]] = [
        {"role": "user", "content": user_query},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": raw_content,
        },
    ]

    try:
        result = compress(synthetic_messages, model=HEADROOM_MODEL_HINT)
        compressed_text = result.messages[-1].get("content") or raw_content

        if result.tokens_saved > 0:
            append_token_log(
                {
                    "event": "headroom_compression",
                    "tool_name": tool_name,
                    "tokens_before": result.tokens_before,
                    "tokens_after": result.tokens_after,
                    "tokens_saved": result.tokens_saved,
                    "saved_percent": round(result.compression_ratio * 100, 1),
                }
            )
            header = (
                f"[Headroom Saved {result.tokens_saved} tokens "
                f"({result.tokens_before} -> {result.tokens_after}, {result.compression_ratio:.0%})]\n"
            )
            return header + str(compressed_text)

        return raw_content
    except Exception as exc:  # noqa: BLE001 — fail-open compression keeps workflow running
        logger.warning("Headroom compression skipped for `%s` (fail-open): %s", tool_name, exc)
        return raw_content
