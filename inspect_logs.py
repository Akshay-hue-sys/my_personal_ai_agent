from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from ai_agent.config import get_settings
from ai_agent.database import PostgresStore

# --- Adjustable Configuration Constants ---
PROJECT_ROOT = Path(__file__).resolve().parent
LOGFIRE_TRACES_FILE = PROJECT_ROOT / "logs" / "logfire_traces.jsonl"
TOKEN_USAGE_FILE = PROJECT_ROOT / "logs" / "token_usage.jsonl"
DEFAULT_ROW_LIMIT = 10


def _print_banner(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")


def inspect_headroom_and_cli_tokens(limit: int = DEFAULT_ROW_LIMIT) -> None:
    """Read `logs/token_usage.jsonl` to show Headroom compression savings and CLI LLM turns."""
    _print_banner("1. LOCAL TOKEN SAVINGS & CLI USAGE (`logs/token_usage.jsonl`)")
    if not TOKEN_USAGE_FILE.exists():
        print("No entries in `logs/token_usage.jsonl` yet.")
        return

    saved_total = 0
    before_total = 0
    after_total = 0
    compressions = 0
    llm_input_tokens = 0
    llm_output_tokens = 0
    turns: list[dict[str, Any]] = []
    recent_compressions: list[dict[str, Any]] = []

    for line in TOKEN_USAGE_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue

        ev = rec.get("event")
        if ev == "headroom_compression":
            compressions += 1
            before_total += int(rec.get("tokens_before", 0))
            after_total += int(rec.get("tokens_after", 0))
            saved_total += int(rec.get("tokens_saved", 0))
            recent_compressions.append(rec)
        elif ev in {"llm_turn", "fastapi_gemini_turn"}:
            llm_input_tokens += int(rec.get("input_tokens", 0))
            llm_output_tokens += int(rec.get("output_tokens", 0))
            turns.append(rec)

    pct = (saved_total / before_total * 100) if before_total > 0 else 0.0
    print(
        f"Headroom Compressions : {compressions} runs | {before_total:,} -> {after_total:,} "
        f"(saved {saved_total:,} tokens / {pct:.1f}% reduction)"
    )
    print(
        f"Logged CLI LLM Turns  : {len(turns)} total "
        f"(in={llm_input_tokens:,} out={llm_output_tokens:,}, showing last {min(limit, len(turns))})\n"
    )
    if recent_compressions:
        print("Recent Headroom Compressions:")
        for item in recent_compressions[-min(5, len(recent_compressions)) :]:
            print(
                f"  • {item.get('tool_name')}: "
                f"{item.get('tokens_before')} -> {item.get('tokens_after')} "
                f"(saved {item.get('tokens_saved')} tokens / {item.get('saved_percent')}%)"
            )
        print()

    for t in turns[-limit:]:
        print(
            f"  • [{t.get('timestamp', '')[:19]}] ({t.get('event')}) "
            f"model={t.get('model_name', 'cli')} | "
            f"in={t.get('input_tokens', 0):,} out={t.get('output_tokens', 0):,} "
            f"total={t.get('total_tokens', 0):,} | prompt={t.get('prompt_preview', '')!r}"
        )


def inspect_local_logfire_spans(limit: int = DEFAULT_ROW_LIMIT) -> None:
    """Inspect OpenTelemetry spans recorded locally in `logs/logfire_traces.jsonl`."""
    _print_banner("2. LOCAL LOGFIRE TRACES (`logs/logfire_traces.jsonl`)")
    if not LOGFIRE_TRACES_FILE.exists():
        print("No local Logfire trace file found yet at `logs/logfire_traces.jsonl`.")
        return

    lines = [
        ln
        for ln in LOGFIRE_TRACES_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    print(
        f"Total spans recorded on disk: {len(lines)} (showing most recent {min(limit, len(lines))})\n"
    )

    for raw in reversed(lines[-limit:]):
        try:
            span = json.loads(raw)
        except json.JSONDecodeError:
            continue

        ts = str(span.get("timestamp", ""))[:19]
        name = span.get("name", "unknown_span")
        dur = span.get("duration_ms", 0.0)
        status = span.get("status", "UNSET")
        attrs = span.get("attributes") or {}

        # Highlight useful attributes (HTTP route, Gemini tokens, city, video URL, arXiv topic)
        interesting_keys = (
            "http.method",
            "http.target",
            "http.status_code",
            "gemini.model",
            "gemini.input_tokens",
            "gemini.output_tokens",
            "gemini.total_tokens",
            "city",
            "topic",
            "arxiv_id",
            "url",
        )
        highlights = {k: attrs[k] for k in interesting_keys if k in attrs}
        attr_str = f" | attrs={highlights}" if highlights else ""
        print(f"  • [{ts}] {name} | {dur} ms | status={status}{attr_str}")


async def inspect_postgres_logs(
    limit: int,
    show_tokens: bool,
    show_youtube: bool,
    show_arxiv: bool,
    show_weather: bool,
    show_api: bool,
    show_errors: bool,
) -> None:
    """Query PostgreSQL audit tables using indexed `ORDER BY created_at DESC LIMIT $1`."""
    settings = get_settings()
    db = await PostgresStore.connect(settings.database_url)

    try:
        async with db.pool.acquire() as conn:
            _print_banner("3. POSTGRESQL TABLE OVERVIEW")
            tables = [
                "gemini_token_logs",
                "youtube_searches",
                "arxiv_searches",
                "weather_searches",
                "api_requests_log",
                "agent_runs",
                "security_audit_logs",
                "system_error_logs",
            ]
            for tbl in tables:
                count = await conn.fetchval(f"SELECT COUNT(*) FROM {tbl};")
                print(f"  • {tbl:<22}: {int(count or 0)} rows")

            if show_tokens:
                _print_banner("4. POSTGRESQL: GEMINI TOKENS PER API CALL (`gemini_token_logs`)")
                totals = await conn.fetchrow(
                    """
                    SELECT COUNT(*) AS calls,
                           COALESCE(SUM(input_tokens), 0) AS in_tok,
                           COALESCE(SUM(output_tokens), 0) AS out_tok,
                           COALESCE(SUM(total_tokens), 0) AS tot_tok
                    FROM gemini_token_logs;
                    """
                )
                print(
                    f"Cumulative: {totals['calls']} calls | "
                    f"in={totals['in_tok']:,} | out={totals['out_tok']:,} | total={totals['tot_tok']:,}\n"
                )
                rows = await conn.fetch(
                    """
                    SELECT created_at, model_name, input_tokens, output_tokens, total_tokens, latency_ms, prompt_preview
                    FROM gemini_token_logs
                    ORDER BY created_at DESC
                    LIMIT $1;
                    """,
                    limit,
                )
                for r in rows:
                    print(
                        f"  • [{r['created_at']:%Y-%m-%d %H:%M:%S}] {r['model_name']} | "
                        f"in={r['input_tokens']:,} out={r['output_tokens']:,} total={r['total_tokens']:,} "
                        f"({r['latency_ms']} ms) | {r['prompt_preview']!r}"
                    )

            if show_youtube:
                _print_banner("5. POSTGRESQL: YOUTUBE TRANSCRIPT LOGS (`youtube_searches`)")
                rows = await conn.fetch(
                    """
                    SELECT created_at, video_id, language, source_backend, segment_count, status, error_message
                    FROM youtube_searches
                    ORDER BY created_at DESC
                    LIMIT $1;
                    """,
                    limit,
                )
                for r in rows:
                    err = f" | err={r['error_message']}" if r["error_message"] else ""
                    print(
                        f"  • [{r['created_at']:%Y-%m-%d %H:%M:%S}] video={r['video_id']} | "
                        f"backend={r['source_backend']} | lang={r['language']} | "
                        f"segments={r['segment_count']} | status={r['status']}{err}"
                    )

            if show_arxiv:
                _print_banner("6. POSTGRESQL: ARXIV SEARCH LOGS (`arxiv_searches`)")
                rows = await conn.fetch(
                    """
                    SELECT created_at, topic_query, results_count, status, error_message
                    FROM arxiv_searches
                    ORDER BY created_at DESC
                    LIMIT $1;
                    """,
                    limit,
                )
                for r in rows:
                    err = f" | err={r['error_message']}" if r["error_message"] else ""
                    print(
                        f"  • [{r['created_at']:%Y-%m-%d %H:%M:%S}] topic={r['topic_query']!r} | "
                        f"papers={r['results_count']} | status={r['status']}{err}"
                    )

            if show_weather:
                _print_banner("7. POSTGRESQL: WEATHER CHECK LOGS (`weather_searches`)")
                rows = await conn.fetch(
                    """
                    SELECT created_at, city_query, resolved_location, temperature_c, weather_summary, status
                    FROM weather_searches
                    ORDER BY created_at DESC
                    LIMIT $1;
                    """,
                    limit,
                )
                for r in rows:
                    print(
                        f"  • [{r['created_at']:%Y-%m-%d %H:%M:%S}] query={r['city_query']!r} -> "
                        f"{r['resolved_location']} | {r['temperature_c']}°C ({r['weather_summary']}) | "
                        f"status={r['status']}"
                    )

            if show_api:
                _print_banner("8. POSTGRESQL: EVERY HTTP API REQUEST (`api_requests_log`)")
                rows = await conn.fetch(
                    """
                    SELECT created_at, method, endpoint, status_code, duration_ms, error_detail
                    FROM api_requests_log
                    ORDER BY created_at DESC
                    LIMIT $1;
                    """,
                    limit,
                )
                for r in rows:
                    err = f" | {r['error_detail']}" if r["error_detail"] else ""
                    print(
                        f"  • [{r['created_at']:%Y-%m-%d %H:%M:%S}] {r['method']} {r['endpoint']} -> "
                        f"HTTP {r['status_code']} ({r['duration_ms']} ms){err}"
                    )

            if show_errors:
                _print_banner("9. POSTGRESQL: SECURITY & SYSTEM ERRORS")
                sec_rows = await conn.fetch(
                    """
                    SELECT created_at, stage, pattern_matched, snippet
                    FROM security_audit_logs
                    ORDER BY created_at DESC
                    LIMIT $1;
                    """,
                    limit,
                )
                err_rows = await conn.fetch(
                    """
                    SELECT created_at, component, error_type, error_message
                    FROM system_error_logs
                    ORDER BY created_at DESC
                    LIMIT $1;
                    """,
                    limit,
                )
                print(f"Security blocks: {len(sec_rows)} | System errors: {len(err_rows)}")
                for r in sec_rows:
                    print(
                        f"  • [SECURITY {r['created_at']:%Y-%m-%d %H:%M:%S}] {r['stage']} ({r['pattern_matched']})"
                    )
                for r in err_rows:
                    print(
                        f"  • [ERROR {r['created_at']:%Y-%m-%d %H:%M:%S}] {r['component']} -> "
                        f"{r['error_type']}: {r['error_message'][:140]}"
                    )
    finally:
        await db.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect PostgreSQL, Logfire JSONL, and Token logs."
    )
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_ROW_LIMIT, help="Rows/spans per section"
    )
    parser.add_argument("--tokens", action="store_true", help="Show Gemini & Headroom token logs")
    parser.add_argument("--logfire", action="store_true", help="Show local Logfire JSONL spans")
    parser.add_argument("--youtube", action="store_true", help="Show YouTube transcript logs")
    parser.add_argument("--arxiv", action="store_true", help="Show arXiv search logs")
    parser.add_argument("--weather", action="store_true", help="Show weather lookup logs")
    parser.add_argument("--api", action="store_true", help="Show HTTP API request logs")
    parser.add_argument("--errors", action="store_true", help="Show security and system error logs")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    specific_selected = any(
        [args.tokens, args.logfire, args.youtube, args.arxiv, args.weather, args.api, args.errors]
    )
    show_all = not specific_selected

    if show_all or args.tokens:
        inspect_headroom_and_cli_tokens(limit=args.limit)
    if show_all or args.logfire:
        inspect_local_logfire_spans(limit=args.limit)

    await inspect_postgres_logs(
        limit=args.limit,
        show_tokens=show_all or args.tokens,
        show_youtube=show_all or args.youtube,
        show_arxiv=show_all or args.arxiv,
        show_weather=show_all or args.weather,
        show_api=show_all or args.api,
        show_errors=show_all or args.errors,
    )
    print()


if __name__ == "__main__":
    asyncio.run(main())
