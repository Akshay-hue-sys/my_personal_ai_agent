from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from ai_agent.config import get_settings
from ai_agent.database import PostgresStore
from ai_agent.guardrails import is_sensitive_path

# --- Adjustable Verification Parameters ---
PROJECT_ROOT = Path(__file__).resolve().parent
EXPECTED_VENV_SUFFIX = ".venv/bin/python"
LOCAL_TRACE_PATH = PROJECT_ROOT / "logs" / "logfire_traces.jsonl"
REQUIRED_PG_TABLES = [
    "agent_runs",
    "api_requests_log",
    "weather_searches",
    "arxiv_searches",
    "youtube_searches",
    "gemini_token_logs",
    "security_audit_logs",
    "system_error_logs",
    "ste100_summary_cache",
]


def check_interpreter() -> None:
    """Verify the script is running inside the project's `.venv` virtual environment."""
    exe = sys.executable
    assert exe.endswith(EXPECTED_VENV_SUFFIX), f"Wrong interpreter active: {exe}"
    print(f"[PASS] Python Interpreter: {exe}")


def check_env_security_guards() -> None:
    """Verify that `ai_agent.guardrails` strictly blocks `.env` and outside paths."""
    blocked_targets = [
        PROJECT_ROOT / ".env",
        PROJECT_ROOT / ".env.production",
        PROJECT_ROOT / "secret.pem",
        PROJECT_ROOT.parent / "outside.py",
    ]
    allowed_targets = [
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "src" / "ai_agent" / "agent.py",
    ]

    for path in blocked_targets:
        assert is_sensitive_path(path, PROJECT_ROOT) is True, (
            f"Security check failed to block: {path}"
        )

    for path in allowed_targets:
        assert is_sensitive_path(path, PROJECT_ROOT) is False, (
            f"Security check blocked safe file: {path}"
        )

    print("[PASS] Security Guardrails: `.env` and key files are strictly blocked.")


async def check_settings_and_postgres() -> None:
    """Verify `.env` settings (local Logfire mode) and PostgreSQL audit tables."""
    settings = get_settings()
    assert settings.logfire_send is False, "LOGFIRE_SEND should be False for local-only mode."
    print("[PASS] Configuration: Local-only Logfire mode confirmed (LOGFIRE_SEND=False).")

    db = await PostgresStore.connect(settings.database_url)
    try:
        async with db.pool.acquire() as conn:
            for table in REQUIRED_PG_TABLES:
                count = await conn.fetchval(f"SELECT COUNT(*) FROM {table};")
                print(f"       - PostgreSQL table `{table}` ready ({count} rows)")
        print("[PASS] PostgreSQL Database: All audit tables verified.")
    finally:
        await db.close()


def check_local_trace_directory() -> None:
    """Ensure the `logs/` directory exists for `logs/logfire_traces.jsonl`."""
    LOCAL_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[PASS] Local Logfire Path Ready: {LOCAL_TRACE_PATH}")


async def main() -> None:
    print("=== Running `ai_agent` Environment & Security Verification ===\n")
    check_interpreter()
    check_env_security_guards()
    check_local_trace_directory()
    await check_settings_and_postgres()
    print("\nAll checks passed! Your `ai_agent` workspace is ready.")


if __name__ == "__main__":
    asyncio.run(main())
