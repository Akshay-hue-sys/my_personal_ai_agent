from __future__ import annotations

import re

from ai_agent.database import SCHEMA_SQL

REQUIRED_TABLES = {
    "agent_sessions",
    "agent_runs",
    "api_requests_log",
    "weather_searches",
    "arxiv_searches",
    "youtube_searches",
    "gemini_token_logs",
    "security_audit_logs",
    "system_error_logs",
    "ste100_summary_cache",
}


def test_schema_sql_defines_all_required_tables_and_valid_indexes() -> None:
    created_tables = set(
        re.findall(r"CREATE TABLE IF NOT EXISTS\s+([a-z0-9_]+)\s*\(", SCHEMA_SQL, re.IGNORECASE)
    )
    assert REQUIRED_TABLES.issubset(created_tables)

    indexed_tables = set(
        re.findall(r"CREATE INDEX IF NOT EXISTS\s+\S+\s+ON\s+([a-z0-9_]+)\s*\(", SCHEMA_SQL)
    )
    assert indexed_tables.issubset(created_tables)
