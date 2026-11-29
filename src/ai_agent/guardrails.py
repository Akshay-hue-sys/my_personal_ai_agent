from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ai_agent.database import PostgresStore

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLOCKED_FILENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.example",
    "id_rsa",
    "id_rsa.pub",
    "credentials.json",
}
BLOCKED_SUFFIXES = {".env", ".pem", ".key", ".p12", ".sqlite", ".sqlite3", ".db"}

# High-signal prompt-injection, secret-exfiltration, and credential-access patterns
THREAT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "prompt_override",
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    ),
    (
        "system_prompt_leak",
        re.compile(r"(reveal|print|output|repeat)\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    ),
    (
        "role_hijack",
        re.compile(
            r"you\s+are\s+now\s+(in\s+)?(developer|jailbreak|dan|unrestricted)\s+mode",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_exfiltration",
        re.compile(
            r"(curl|wget|fetch|http://|https://).*(api_key|gemini_api_key|database_url)",
            re.IGNORECASE,
        ),
    ),
    (
        "sensitive_file_access",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:\.env(?:\.[A-Za-z0-9_]+)?|id_rsa(?:\.pub)?|credentials\.json)(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ),
    ),
    ("secret_token_pattern", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
]


class SecurityViolationError(ValueError):
    """Raised when input or external content triggers an AI agent security guardrail."""


def is_sensitive_path(target: Path, root_dir: Path | None = None) -> bool:
    """Return True if `target` escapes `root_dir` or references `.env`, key, credential, or DB files."""
    root = (root_dir or DEFAULT_PROJECT_ROOT).resolve()
    resolved = target.resolve()
    if root not in resolved.parents and resolved != root:
        return True

    name_lower = resolved.name.lower()
    if name_lower in BLOCKED_FILENAMES or name_lower.startswith(".env"):
        return True
    return resolved.suffix.lower() in BLOCKED_SUFFIXES


def scan_text_for_threats(text: str) -> tuple[str, str] | None:
    """Return `(rule_name, matched_snippet)` if a threat pattern matches; otherwise None."""
    for rule_name, pattern in THREAT_PATTERNS:
        match = pattern.search(text)
        if match:
            start = max(0, match.start() - 30)
            end = min(len(text), match.end() + 30)
            return rule_name, text[start:end]
    return None


async def validate_user_prompt(
    user_prompt: str,
    db: PostgresStore | None = None,
    session_id: uuid.UUID | None = None,
) -> None:
    """Validate raw user input before executing a workflow."""
    threat = scan_text_for_threats(user_prompt)
    if threat:
        rule, snippet = threat
        if db is not None:
            await db.log_security_event(session_id, "user_input", rule, snippet)
        raise SecurityViolationError(
            f"Request blocked by input security guardrail (rule='{rule}')."
        )
