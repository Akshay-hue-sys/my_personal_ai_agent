from __future__ import annotations

import json
import uuid
from typing import Any

import asyncpg

# --- Adjustable Configuration Constants ---
DEFAULT_POOL_MIN_SIZE = 1
DEFAULT_POOL_MAX_SIZE = 5

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agent_sessions (
    session_id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    messages_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_runs (
    run_id UUID PRIMARY KEY,
    session_id UUID NOT NULL,
    run_type TEXT NOT NULL,
    user_prompt TEXT NOT NULL,
    output_preview TEXT,
    status TEXT NOT NULL CHECK (status IN ('success', 'deferred_hitl', 'failed')),
    latency_ms INTEGER NOT NULL,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS api_requests_log (
    request_id UUID PRIMARY KEY,
    endpoint TEXT NOT NULL,
    method TEXT NOT NULL,
    request_payload JSONB,
    status_code INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    error_detail TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS weather_searches (
    search_id UUID PRIMARY KEY,
    session_id UUID,
    city_query TEXT NOT NULL,
    resolved_location TEXT,
    temperature_c DOUBLE PRECISION,
    weather_summary TEXT,
    raw_response JSONB,
    status TEXT NOT NULL CHECK (status IN ('success', 'failed')),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS arxiv_searches (
    search_id UUID PRIMARY KEY,
    session_id UUID,
    topic_query TEXT NOT NULL,
    results_count INTEGER NOT NULL DEFAULT 0,
    papers_json JSONB,
    status TEXT NOT NULL CHECK (status IN ('success', 'cancelled', 'failed')),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS youtube_searches (
    search_id UUID PRIMARY KEY,
    session_id UUID,
    video_url TEXT NOT NULL,
    video_id TEXT NOT NULL,
    language TEXT,
    source_backend TEXT,
    segment_count INTEGER NOT NULL DEFAULT 0,
    transcript_preview TEXT,
    status TEXT NOT NULL CHECK (status IN ('success', 'failed')),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS gemini_token_logs (
    log_id UUID PRIMARY KEY,
    session_id UUID,
    source_app TEXT NOT NULL,
    run_type TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_preview TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS security_audit_logs (
    log_id UUID PRIMARY KEY,
    session_id UUID,
    stage TEXT NOT NULL,
    pattern_matched TEXT NOT NULL,
    snippet TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS system_error_logs (
    error_id UUID PRIMARY KEY,
    component TEXT NOT NULL,
    error_type TEXT NOT NULL,
    error_message TEXT NOT NULL,
    traceback_text TEXT NOT NULL,
    context_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ste100_summary_cache (
    cache_key TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model_name TEXT NOT NULL,
    summary_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_api_requests_created_at ON api_requests_log (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_weather_searches_created_at ON weather_searches (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_arxiv_searches_created_at ON arxiv_searches (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_youtube_searches_created_at ON youtube_searches (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_youtube_searches_video_id ON youtube_searches (video_id);
CREATE INDEX IF NOT EXISTS idx_gemini_token_logs_created_at ON gemini_token_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ste100_cache_prompt_version ON ste100_summary_cache (prompt_version, created_at DESC);
"""


class PostgresStore:
    """Async PostgreSQL repository storing runs, API requests, searches, tokens, security audits, and errors."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    @classmethod
    async def connect(cls, database_url: str) -> PostgresStore:
        pool = await asyncpg.create_pool(
            dsn=database_url,
            min_size=DEFAULT_POOL_MIN_SIZE,
            max_size=DEFAULT_POOL_MAX_SIZE,
            ssl=False,
        )
        store = cls(pool)
        await store.init_schema()
        return store

    async def close(self) -> None:
        await self.pool.close()

    async def init_schema(self) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(SCHEMA_SQL)

    async def save_session(self, session_id: uuid.UUID, messages_json: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO agent_sessions (session_id, messages_json, updated_at)
                VALUES ($1, $2, NOW())
                ON CONFLICT (session_id)
                DO UPDATE SET messages_json = EXCLUDED.messages_json, updated_at = NOW();
                """,
                session_id,
                messages_json,
            )

    async def log_agent_run(
        self,
        session_id: uuid.UUID,
        run_type: str,
        user_prompt: str,
        status: str,
        latency_ms: int,
        output_preview: str | None = None,
        error_message: str | None = None,
    ) -> uuid.UUID:
        run_id = uuid.uuid4()
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO agent_runs (
                    run_id, session_id, run_type, user_prompt, output_preview, status, latency_ms, error_message
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8);
                """,
                run_id,
                session_id,
                run_type,
                user_prompt,
                (output_preview or "")[:1000],
                status,
                latency_ms,
                error_message,
            )
        return run_id

    async def log_api_request(
        self,
        endpoint: str,
        method: str,
        request_payload: dict[str, Any] | None,
        status_code: int,
        duration_ms: int,
        error_detail: str | None = None,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO api_requests_log (
                    request_id, endpoint, method, request_payload, status_code, duration_ms, error_detail
                )
                VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7);
                """,
                uuid.uuid4(),
                endpoint,
                method,
                json.dumps(request_payload) if request_payload is not None else None,
                status_code,
                duration_ms,
                error_detail,
            )

    async def log_weather_search(
        self,
        session_id: uuid.UUID | None,
        city_query: str,
        status: str,
        resolved_location: str | None = None,
        temperature_c: float | None = None,
        weather_summary: str | None = None,
        raw_response: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO weather_searches (
                    search_id, session_id, city_query, resolved_location, temperature_c,
                    weather_summary, raw_response, status, error_message
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9);
                """,
                uuid.uuid4(),
                session_id,
                city_query,
                resolved_location,
                temperature_c,
                weather_summary,
                json.dumps(raw_response) if raw_response is not None else None,
                status,
                error_message,
            )

    async def log_arxiv_search(
        self,
        session_id: uuid.UUID | None,
        topic_query: str,
        status: str,
        results_count: int = 0,
        papers_list: list[dict[str, Any]] | None = None,
        error_message: str | None = None,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO arxiv_searches (
                    search_id, session_id, topic_query, results_count, papers_json, status, error_message
                )
                VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7);
                """,
                uuid.uuid4(),
                session_id,
                topic_query,
                results_count,
                json.dumps(papers_list) if papers_list is not None else None,
                status,
                error_message,
            )

    async def log_youtube_search(
        self,
        session_id: uuid.UUID | None,
        video_url: str,
        video_id: str,
        status: str,
        language: str | None = None,
        source_backend: str | None = None,
        segment_count: int = 0,
        transcript_preview: str | None = None,
        error_message: str | None = None,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO youtube_searches (
                    search_id, session_id, video_url, video_id, language, source_backend,
                    segment_count, transcript_preview, status, error_message
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10);
                """,
                uuid.uuid4(),
                session_id,
                video_url,
                video_id,
                language,
                source_backend,
                segment_count,
                (transcript_preview or "")[:1000],
                status,
                error_message,
            )

    async def log_gemini_tokens(
        self,
        session_id: uuid.UUID | None,
        source_app: str,
        run_type: str,
        model_name: str,
        prompt_preview: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        latency_ms: int,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO gemini_token_logs (
                    log_id, session_id, source_app, run_type, model_name, prompt_preview,
                    input_tokens, output_tokens, total_tokens, latency_ms
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10);
                """,
                uuid.uuid4(),
                session_id,
                source_app,
                run_type,
                model_name,
                prompt_preview[:300],
                input_tokens,
                output_tokens,
                total_tokens,
                latency_ms,
            )

    async def log_system_error(
        self,
        component: str,
        error_type: str,
        error_message: str,
        traceback_text: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO system_error_logs (
                    error_id, component, error_type, error_message, traceback_text, context_json
                )
                VALUES ($1, $2, $3, $4, $5, $6::jsonb);
                """,
                uuid.uuid4(),
                component,
                error_type,
                error_message,
                traceback_text[:4000],
                json.dumps(context) if context is not None else None,
            )

    async def log_security_event(
        self,
        session_id: uuid.UUID | None,
        stage: str,
        pattern_matched: str,
        snippet: str,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO security_audit_logs (log_id, session_id, stage, pattern_matched, snippet)
                VALUES ($1, $2, $3, $4, $5);
                """,
                uuid.uuid4(),
                session_id,
                stage,
                pattern_matched,
                snippet[:500],
            )

    async def get_cached_ste100(self, cache_key: str) -> dict[str, Any] | None:
        """Fetch a cached `Ste100Summary` JSONB payload by `cache_key`, or return `None`."""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT summary_json FROM ste100_summary_cache WHERE cache_key = $1;",
                cache_key,
            )
        if not row:
            return None
        raw_summary = row["summary_json"]
        if isinstance(raw_summary, str):
            try:
                decoded = json.loads(raw_summary)
            except json.JSONDecodeError:
                return None
            return decoded if isinstance(decoded, dict) else None
        return dict(raw_summary) if isinstance(raw_summary, dict) else None

    async def upsert_ste100_cache(
        self,
        *,
        cache_key: str,
        video_id: str,
        prompt_version: str,
        model_name: str,
        summary_dict: dict[str, Any],
    ) -> None:
        """Persist or refresh a validated `Ste100Summary` JSONB entry in PostgreSQL."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO ste100_summary_cache (
                    cache_key, video_id, prompt_version, model_name, summary_json, created_at
                )
                VALUES ($1, $2, $3, $4, $5::jsonb, NOW())
                ON CONFLICT (cache_key) DO UPDATE SET
                    video_id = EXCLUDED.video_id,
                    prompt_version = EXCLUDED.prompt_version,
                    model_name = EXCLUDED.model_name,
                    summary_json = EXCLUDED.summary_json,
                    created_at = NOW();
                """,
                cache_key,
                video_id,
                prompt_version,
                model_name,
                json.dumps(summary_dict),
            )
