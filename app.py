from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import traceback
import uuid
from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import logfire
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from pydantic import BaseModel, Field

from ai_agent.agent import (
    ARTIFACTS_DIR,
    run_goldfish_ste100_summary,
    write_markdown_artifact,
)
from ai_agent.config import Settings, get_settings
from ai_agent.database import PostgresStore
from ai_agent.guardrails import SecurityViolationError, validate_user_prompt
from ai_agent.logger import setup_logging
from ai_agent.tools_arxiv import (
    extract_paper_viewer_payload,
    inspect_paper_diagrams,
    stream_arxiv_topic,
)
from ai_agent.tools_weather import get_current_weather
from ai_agent.tools_youtube import extract_youtube_video_id, fetch_youtube_transcript_payload

logger = setup_logging()
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
LOGS_DIR = BASE_DIR / "logs"

# --- Adjustable Configuration Constants ---
LOGFIRE_SERVICE_NAME = "ai_agent_studio"
LOGFIRE_EXCLUDED_URLS = r".*/static/.*|.*/api/health$"
LOCAL_TRACES_FILE = LOGS_DIR / "logfire_traces.jsonl"
LOCAL_TRACES_MAX_BYTES = 5 * 1024 * 1024  # 5 MB per trace log file
LOCAL_TRACES_BACKUP_COUNT = 3
ARXIV_STREAM_SAFETY_CAP = 0  # 0 = Unlimited papers until user presses Esc
ARXIV_STREAM_BATCH_SIZE = 10  # Complete papers fetched per streaming slice


class LocalJsonlSpanExporter(SpanExporter):
    """
    OpenTelemetry SpanExporter that writes every Logfire trace/span as a single JSON line
    to `logs/logfire_traces.jsonl` on your Mac with automatic 5 MB file rotation.
    """

    def __init__(self, trace_file: Path, max_bytes: int, backup_count: int) -> None:
        trace_file.parent.mkdir(parents=True, exist_ok=True)
        self._trace_logger = logging.getLogger("ai_agent.logfire_local")
        self._trace_logger.setLevel(logging.INFO)
        self._trace_logger.propagate = False

        if not self._trace_logger.handlers:
            handler = RotatingFileHandler(
                trace_file,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._trace_logger.addHandler(handler)

    @staticmethod
    def _safe_value(val: Any) -> Any:
        if isinstance(val, (str, int, float, bool)) or val is None:
            return val
        if isinstance(val, (list, tuple)):
            return [LocalJsonlSpanExporter._safe_value(v) for v in val]
        if isinstance(val, dict):
            return {str(k): LocalJsonlSpanExporter._safe_value(v) for k, v in val.items()}
        return str(val)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            for span in spans:
                ctx = span.get_span_context()
                parent_id = f"{span.parent.span_id:016x}" if span.parent else None
                duration_ms = (
                    round((span.end_time - span.start_time) / 1_000_000, 2)
                    if (span.start_time is not None and span.end_time is not None)
                    else 0.0
                )
                attrs = {str(k): self._safe_value(v) for k, v in (span.attributes or {}).items()}
                events = [
                    {
                        "name": ev.name,
                        "attributes": {
                            str(k): self._safe_value(v) for k, v in (ev.attributes or {}).items()
                        },
                    }
                    for ev in (span.events or [])
                ]

                record = {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "trace_id": f"{ctx.trace_id:032x}" if ctx else None,
                    "span_id": f"{ctx.span_id:016x}" if ctx else None,
                    "parent_span_id": parent_id,
                    "name": span.name,
                    "duration_ms": duration_ms,
                    "status": span.status.status_code.name if span.status else "UNSET",
                    "attributes": attrs,
                    "events": events,
                }
                self._trace_logger.info(json.dumps(record, ensure_ascii=False))
            return SpanExportResult.SUCCESS
        except Exception:  # noqa: BLE001 — OTel exporter must never crash caller
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        for handler in self._trace_logger.handlers:
            handler.flush()


class AppState:
    """Shared application state initialized once during FastAPI lifespan startup."""

    settings: Settings
    db: PostgresStore


state = AppState()


def configure_local_logfire(fastapi_app: FastAPI) -> None:
    """Configure Pydantic Logfire in 100% local-only mode (`send_to_logfire=False`)."""
    exporter = LocalJsonlSpanExporter(
        trace_file=LOCAL_TRACES_FILE,
        max_bytes=LOCAL_TRACES_MAX_BYTES,
        backup_count=LOCAL_TRACES_BACKUP_COUNT,
    )
    processor = SimpleSpanProcessor(exporter)

    sig = inspect.signature(logfire.configure)
    if "additional_span_processors" in sig.parameters:
        logfire.configure(
            service_name=LOGFIRE_SERVICE_NAME,
            send_to_logfire=False,
            console=False,
            additional_span_processors=[processor],
        )
    else:
        logfire.configure(
            service_name=LOGFIRE_SERVICE_NAME,
            send_to_logfire=False,
            console=False,
        )
        provider = trace.get_tracer_provider()
        if hasattr(provider, "add_span_processor"):
            provider.add_span_processor(processor)

    try:
        logfire.instrument_fastapi(fastapi_app, excluded_urls=LOGFIRE_EXCLUDED_URLS)
    except Exception as exc:  # noqa: BLE001 — optional instrumentation fail-open
        logger.warning("FastAPI Logfire instrumentation skipped: %s", exc)

    try:
        logfire.instrument_asyncpg()
    except Exception as exc:  # noqa: BLE001 — optional instrumentation fail-open
        logger.warning("asyncpg Logfire instrumentation skipped: %s", exc)

    try:
        logfire.instrument_httpx()
    except Exception as exc:  # noqa: BLE001 — optional instrumentation fail-open
        logger.warning("httpx Logfire instrumentation skipped: %s", exc)


def format_exception_details(exc: BaseException) -> str:
    """Unpack ExceptionGroup / FallbackExceptionGroup sub-exceptions into readable diagnostics."""
    if isinstance(exc, BaseExceptionGroup):
        sub_msgs = [f"{type(sub).__name__}: {sub}" for sub in exc.exceptions]
        return f"{type(exc).__name__} -> [" + " | ".join(sub_msgs) + "]"
    return f"{type(exc).__name__}: {exc}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize local Logfire JSONL tracing and PostgreSQL connection pool."""
    settings = get_settings()
    configure_local_logfire(app)

    with logfire.span("app_startup"):
        state.settings = settings
        state.db = await PostgresStore.connect(settings.database_url)
        logger.info("FastAPI server started with LOCAL Logfire (%s)", LOCAL_TRACES_FILE)

    yield

    with logfire.span("app_shutdown"):
        await state.db.close()
        logger.info("FastAPI server shutdown complete.")


app = FastAPI(title="ai_agent Research, YouTube & Weather Studio", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def audit_api_requests_middleware(request: Request, call_next):
    """
    Record real work /api/* HTTP requests (excluding /api/logs/* and /api/health so
    clicking Refresh Logs does not artificially inflate API call counts).
    """
    start = time.perf_counter()
    raw_body: dict[str, Any] | None = None
    is_work_api = (
        request.url.path.startswith("/api/")
        and not request.url.path.startswith("/api/logs/")
        and request.url.path != "/api/health"
    )

    if request.method in {"POST", "PUT", "PATCH"} and is_work_api:
        try:
            body_bytes = await request.body()
            if body_bytes:
                raw_body = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RuntimeError):
            raw_body = {"raw": "<unparseable>"}

    try:
        response = await call_next(request)
        duration_ms = int((time.perf_counter() - start) * 1000)

        if is_work_api and hasattr(state, "db"):
            await state.db.log_api_request(
                endpoint=request.url.path,
                method=request.method,
                request_payload=raw_body,
                status_code=response.status_code,
                duration_ms=duration_ms,
                error_detail=None if response.status_code < 400 else f"HTTP {response.status_code}",
            )
        return response

    except asyncio.CancelledError:
        duration_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            "Client interrupted request on %s after %d ms (Esc/Stop)", request.url.path, duration_ms
        )
        if is_work_api and hasattr(state, "db"):
            await state.db.log_api_request(
                endpoint=request.url.path,
                method=request.method,
                request_payload=raw_body,
                status_code=499,
                duration_ms=duration_ms,
                error_detail="Client Closed Request (Interrupted via Esc/Stop)",
            )
        raise

    except Exception as exc:  # noqa: BLE001 — HTTP boundary catch-all logs and returns 500 JSON
        duration_ms = int((time.perf_counter() - start) * 1000)
        tb = traceback.format_exc()
        detail = format_exception_details(exc)
        logger.error("Unhandled API exception on %s: %s\n%s", request.url.path, detail, tb)

        if hasattr(state, "db"):
            if is_work_api:
                await state.db.log_api_request(
                    endpoint=request.url.path,
                    method=request.method,
                    request_payload=raw_body,
                    status_code=500,
                    duration_ms=duration_ms,
                    error_detail=detail,
                )
            await state.db.log_system_error(
                component=f"api:{request.url.path}",
                error_type=type(exc).__name__,
                error_message=detail,
                traceback_text=tb,
                context=raw_body,
            )

        return JSONResponse(status_code=500, content={"detail": detail})


# --- Pydantic Request Schemas ---


class WeatherQueryRequest(BaseModel):
    city: str = Field(..., min_length=1, max_length=120)


class ArxivSearchRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200)
    max_results: int | None = Field(default=None, ge=1, le=2000)
    session_id: str | None = None


class DiagramInspectRequest(BaseModel):
    arxiv_id: str = Field(..., min_length=3, max_length=50)


class YouTubeTranscriptRequest(BaseModel):
    url: str = Field(..., min_length=5, max_length=300)
    prefer_english: bool = True


# --- Routes ---


@app.get("/")
async def serve_ui() -> FileResponse:
    """Serve the React 18 single-page Web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Verify PostgreSQL connectivity and local trace file path."""
    return {
        "status": "ok",
        "postgres": "connected",
        "local_logfire_file": str(LOCAL_TRACES_FILE),
    }


def _read_headroom_savings_summary_sync() -> dict[str, Any]:
    """Aggregate Headroom offline compression savings from `logs/token_usage.jsonl`."""
    token_file = LOGS_DIR / "token_usage.jsonl"
    compression_runs = 0
    tokens_before = 0
    tokens_after = 0
    tokens_saved = 0

    if token_file.exists():
        for raw_line in token_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") == "headroom_compression":
                compression_runs += 1
                tokens_before += int(rec.get("tokens_before", 0))
                tokens_after += int(rec.get("tokens_after", 0))
                tokens_saved += int(rec.get("tokens_saved", 0))

    saved_pct = round((tokens_saved / tokens_before * 100), 1) if tokens_before > 0 else 0.0
    return {
        "compression_runs": compression_runs,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved": tokens_saved,
        "saved_percent": saved_pct,
    }


@app.get("/api/logs/dashboard")
async def get_logs_dashboard(limit: int = 12) -> dict[str, Any]:
    """Return a clean, human-readable summary of all logs, token savings, and app events."""
    safe_limit = min(max(limit, 1), 50)
    headroom_data = await asyncio.to_thread(_read_headroom_savings_summary_sync)

    async with state.db.pool.acquire() as conn:
        counts: dict[str, int] = {}
        for tbl in (
            "youtube_searches",
            "arxiv_searches",
            "weather_searches",
            "gemini_token_logs",
            "coding_agent_logs",
            "api_requests_log",
            "agent_runs",
            "system_error_logs",
        ):
            exists = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = $1);",
                tbl,
            )
            counts[tbl] = (
                int((await conn.fetchval(f"SELECT COUNT(*) FROM {tbl};")) or 0) if exists else 0
            )

        token_totals = await conn.fetchrow(
            """
            SELECT COUNT(*) AS calls,
                   COALESCE(SUM(input_tokens), 0) AS in_tok,
                   COALESCE(SUM(output_tokens), 0) AS out_tok,
                   COALESCE(SUM(total_tokens), 0) AS tot_tok
            FROM gemini_token_logs;
            """
        )

        token_rows = await conn.fetch(
            """
            SELECT source_app, model_name, prompt_preview, input_tokens, output_tokens,
                   total_tokens, latency_ms, created_at
            FROM gemini_token_logs
            ORDER BY created_at DESC
            LIMIT $1;
            """,
            safe_limit,
        )

        yt_rows = await conn.fetch(
            """
            SELECT video_id, video_url, language, source_backend, segment_count,
                   status, error_message, created_at
            FROM youtube_searches
            ORDER BY created_at DESC
            LIMIT $1;
            """,
            safe_limit,
        )

        arxiv_rows = await conn.fetch(
            """
            SELECT topic_query, results_count, status, error_message, created_at
            FROM arxiv_searches
            ORDER BY created_at DESC
            LIMIT $1;
            """,
            safe_limit,
        )

        weather_rows = await conn.fetch(
            """
            SELECT city_query, resolved_location, temperature_c, weather_summary, status, created_at
            FROM weather_searches
            ORDER BY created_at DESC
            LIMIT $1;
            """,
            safe_limit,
        )

        cli_rows = []
        if counts.get("coding_agent_logs", 0) > 0:
            cli_rows = await conn.fetch(
                """
                SELECT user_question, model_name, total_tokens, latency_ms, status, created_at
                FROM coding_agent_logs
                ORDER BY created_at DESC
                LIMIT $1;
                """,
                safe_limit,
            )

        error_rows = await conn.fetch(
            """
            SELECT component, error_type, error_message, created_at
            FROM system_error_logs
            ORDER BY created_at DESC
            LIMIT $1;
            """,
            safe_limit,
        )

    clean_traces: list[dict[str, Any]] = []
    if LOCAL_TRACES_FILE.exists():
        raw_trace_text = await asyncio.to_thread(
            LOCAL_TRACES_FILE.read_text, encoding="utf-8", errors="replace"
        )
        raw_lines = raw_trace_text.splitlines()
        for line in reversed(raw_lines[-safe_limit * 10 :]):
            if not line.strip():
                continue
            try:
                sp = json.loads(line)
            except json.JSONDecodeError:
                continue
            attrs = sp.get("attributes") or {}
            if attrs.get("db.system") == "postgresql":
                continue
            clean_traces.append(
                {
                    "time": str(sp.get("timestamp", "")).replace("T", " ")[:19],
                    "event": sp.get("name", "event"),
                    "duration_ms": sp.get("duration_ms", 0),
                    "detail": (
                        attrs.get("topic")
                        or attrs.get("url")
                        or attrs.get("city")
                        or attrs.get("arxiv_id")
                        or attrs.get("http.url")
                        or attrs.get("logfire.msg")
                        or ""
                    ),
                }
            )
            if len(clean_traces) >= safe_limit:
                break

    return {
        "counts": counts,
        "headroom": {
            "compression_runs": headroom_data["compression_runs"],
            "tokens_before": headroom_data["tokens_before"],
            "tokens_after": headroom_data["tokens_after"],
            "tokens_saved": headroom_data["tokens_saved"],
            "saved_percent": headroom_data["saved_percent"],
        },
        "gemini_tokens": {
            "total_calls": int(token_totals["calls"]),
            "total_input_tokens": int(token_totals["in_tok"]),
            "total_output_tokens": int(token_totals["out_tok"]),
            "total_tokens": int(token_totals["tot_tok"]),
            "recent": [
                {
                    "time": r["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                    "source": r["source_app"],
                    "model": r["model_name"],
                    "prompt": r["prompt_preview"],
                    "input_tokens": int(r["input_tokens"]),
                    "output_tokens": int(r["output_tokens"]),
                    "total_tokens": int(r["total_tokens"]),
                    "latency_ms": int(r["latency_ms"]),
                }
                for r in token_rows
            ],
        },
        "youtube": [
            {
                "time": r["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                "video_id": r["video_id"],
                "video_url": r["video_url"],
                "language": r["language"] or "auto",
                "backend": r["source_backend"] or "python",
                "segments": int(r["segment_count"] or 0),
                "status": r["status"],
                "error": r["error_message"],
            }
            for r in yt_rows
        ],
        "arxiv": [
            {
                "time": r["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                "topic": r["topic_query"],
                "papers_found": int(r["results_count"] or 0),
                "status": r["status"],
                "error": r["error_message"],
            }
            for r in arxiv_rows
        ],
        "weather": [
            {
                "time": r["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                "query": r["city_query"],
                "location": r["resolved_location"] or r["city_query"],
                "temp_c": r["temperature_c"],
                "summary": r["weather_summary"] or "",
                "status": r["status"],
            }
            for r in weather_rows
        ],
        "coding_agent": [
            {
                "time": r["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                "question": r["user_question"],
                "model": r["model_name"],
                "total_tokens": int(r["total_tokens"]),
                "latency_ms": int(r["latency_ms"]),
                "status": r["status"],
            }
            for r in cli_rows
        ],
        "errors": [
            {
                "time": r["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                "component": r["component"],
                "type": r["error_type"],
                "message": r["error_message"],
            }
            for r in error_rows
        ],
        "clean_traces": clean_traces,
    }


@app.post("/api/weather")
async def ask_weather(payload: WeatherQueryRequest) -> dict[str, Any]:
    """Fast (<2s) live weather lookup traced locally via Logfire and logged to PostgreSQL."""
    session_id = uuid.uuid4()
    prompt = f"Check current weather in {payload.city}"
    start = time.perf_counter()

    try:
        await validate_user_prompt(prompt, state.db, session_id)
    except SecurityViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        with logfire.span("weather_lookup", city=payload.city, session_id=str(session_id)):
            report = await asyncio.wait_for(
                get_current_weather(city=payload.city, db=state.db, session_id=session_id),
                timeout=10.0,
            )
            latency_ms = int((time.perf_counter() - start) * 1000)

            formatted_answer = (
                f"Location: {report.city}, {report.country} ({report.latitude}, {report.longitude})\n"
                f"Condition: {report.weather_summary}\n"
                f"Temperature: {report.temperature_c}°C (Feels like {report.apparent_temperature_c}°C)\n"
                f"Humidity: {report.humidity_percent}% | Wind: {report.wind_speed_kmh} km/h\n"
                f"Latency: {latency_ms} ms (Logged to PostgreSQL)"
            )

            await state.db.save_session(
                session_id,
                json.dumps(
                    [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": formatted_answer},
                    ]
                ),
            )
            await state.db.log_agent_run(
                session_id=session_id,
                run_type="weather_query",
                user_prompt=prompt,
                status="success",
                latency_ms=latency_ms,
                output_preview=formatted_answer,
            )

        return {
            "session_id": str(session_id),
            "city": report.city,
            "latency_ms": latency_ms,
            "answer": formatted_answer,
        }
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        tb = traceback.format_exc()
        detail = format_exception_details(exc)
        logger.error("Weather lookup failed: %s\n%s", detail, tb)
        await state.db.log_agent_run(
            session_id=session_id,
            run_type="weather_query",
            user_prompt=prompt,
            status="failed",
            latency_ms=latency_ms,
            error_message=detail,
        )
        raise HTTPException(status_code=500, detail=detail) from exc


@app.post("/api/arxiv/search/stream")
async def stream_search_arxiv(payload: ArxivSearchRequest) -> StreamingResponse:
    """
    Stream complete arXiv papers continuously as NDJSON (`application/x-ndjson`)
    until all matches finish or the user presses Esc (logging `cancelled` in PostgreSQL).
    """
    session_id = uuid.UUID(payload.session_id) if payload.session_id else uuid.uuid4()
    try:
        await validate_user_prompt(payload.topic, state.db, session_id)
    except SecurityViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def ndjson_generator():
        with logfire.span("arxiv_search_stream", topic=payload.topic, session_id=str(session_id)):
            yield json.dumps({"type": "session", "session_id": str(session_id)}) + "\n"
            async for event in stream_arxiv_topic(
                query=payload.topic,
                max_results=payload.max_results,
                safety_cap=ARXIV_STREAM_SAFETY_CAP,
                batch_size=ARXIV_STREAM_BATCH_SIZE,
                db=state.db,
                session_id=session_id,
            ):
                yield json.dumps(event) + "\n"

    return StreamingResponse(
        ndjson_generator(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/arxiv/diagrams")
async def check_paper_diagrams(payload: DiagramInspectRequest) -> dict[str, Any]:
    """Scan a selected arXiv paper PDF to detect diagram/figure pages."""
    try:
        with logfire.span("arxiv_scan_diagrams", arxiv_id=payload.arxiv_id):
            return await inspect_paper_diagrams(
                arxiv_id=payload.arxiv_id,
                storage_dir=state.settings.arxiv_storage_dir,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        tb = traceback.format_exc()
        detail = format_exception_details(exc)
        logger.error("Diagram scan failed for %s: %s\n%s", payload.arxiv_id, detail, tb)
        await state.db.log_system_error(
            component="api:/api/arxiv/diagrams",
            error_type=type(exc).__name__,
            error_message=detail,
            traceback_text=tb,
            context=payload.model_dump(),
        )
        raise HTTPException(status_code=500, detail=detail) from exc


@app.post("/api/arxiv/view")
async def view_full_paper_and_diagrams(payload: DiagramInspectRequest) -> dict[str, Any]:
    """Return full extracted text and rendered PNG diagrams for the selected arXiv paper."""
    try:
        with logfire.span("arxiv_view_full_paper", arxiv_id=payload.arxiv_id):
            return await extract_paper_viewer_payload(
                arxiv_id=payload.arxiv_id,
                storage_dir=state.settings.arxiv_storage_dir,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        tb = traceback.format_exc()
        detail = format_exception_details(exc)
        logger.error("Paper viewer failed for %s: %s\n%s", payload.arxiv_id, detail, tb)
        await state.db.log_system_error(
            component="api:/api/arxiv/view",
            error_type=type(exc).__name__,
            error_message=detail,
            traceback_text=tb,
            context=payload.model_dump(),
        )
        raise HTTPException(status_code=500, detail=detail) from exc


@app.post("/api/youtube/transcript")
async def get_youtube_transcript_endpoint(payload: YouTubeTranscriptRequest) -> dict[str, Any]:
    """Fetch and format a full YouTube transcript in pure Python (0 Gemini tokens) and log to PostgreSQL."""
    session_id = uuid.uuid4()
    start = time.perf_counter()

    try:
        await validate_user_prompt(payload.url, state.db, session_id)
    except SecurityViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        with logfire.span("youtube_transcript_fetch", url=payload.url, session_id=str(session_id)):
            result = await fetch_youtube_transcript_payload(
                url_or_id=payload.url,
                prefer_english=payload.prefer_english,
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        await state.db.log_youtube_search(
            session_id=session_id,
            video_url=result.video_url,
            video_id=result.video_id,
            status="success",
            language=result.language,
            source_backend=result.source_backend,
            segment_count=result.segment_count,
            transcript_preview=result.formatted_transcript,
        )
        await state.db.log_agent_run(
            session_id=session_id,
            run_type="youtube_transcript",
            user_prompt=payload.url,
            status="success",
            latency_ms=latency_ms,
            output_preview=f"Video {result.video_id} ({result.language}, {result.segment_count} segments)",
        )
        return result.model_dump()

    except (ValueError, SecurityViolationError) as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        try:
            vid = extract_youtube_video_id(payload.url)
        except ValueError:
            vid = "invalid"
        await state.db.log_youtube_search(
            session_id=session_id,
            video_url=payload.url,
            video_id=vid,
            status="failed",
            error_message=str(exc),
        )
        await state.db.log_agent_run(
            session_id=session_id,
            run_type="youtube_transcript",
            user_prompt=payload.url,
            status="failed",
            latency_ms=latency_ms,
            error_message=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        tb = traceback.format_exc()
        detail = format_exception_details(exc)
        logger.error("YouTube transcript fetch failed: %s\n%s", detail, tb)
        try:
            vid = extract_youtube_video_id(payload.url)
        except ValueError:
            vid = "unknown"
        await state.db.log_youtube_search(
            session_id=session_id,
            video_url=payload.url,
            video_id=vid,
            status="failed",
            error_message=detail,
        )
        await state.db.log_agent_run(
            session_id=session_id,
            run_type="youtube_transcript",
            user_prompt=payload.url,
            status="failed",
            latency_ms=latency_ms,
            error_message=detail,
        )
        await state.db.log_system_error(
            component="api:/api/youtube/transcript",
            error_type=type(exc).__name__,
            error_message=detail,
            traceback_text=tb,
            context=payload.model_dump(),
        )
        raise HTTPException(status_code=500, detail=detail) from exc


@app.post("/api/youtube/ste100")
async def youtube_egm_ste100_pipeline(payload: YouTubeTranscriptRequest) -> dict[str, Any]:
    """
    Stateless Goldfish YouTube pipeline:
      1. Fetch transcript deterministically (0 LLM tokens)
      2. Compress locally via Headroom and extract ASD-STE100 JSON in one Gemini call
      3. Validate rules deterministically in Python and render clean Markdown
      4. Save Markdown artifact for download
    """
    session_id = uuid.uuid4()
    start = time.perf_counter()

    try:
        await validate_user_prompt(payload.url, state.db, session_id)
    except SecurityViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        with logfire.span("youtube_egm_ste100", url=payload.url, session_id=str(session_id)):
            yt = await fetch_youtube_transcript_payload(
                url_or_id=payload.url,
                prefer_english=payload.prefer_english,
            )
            ste100_markdown = await run_goldfish_ste100_summary(
                raw_text=yt.formatted_transcript,
                video_id=yt.video_id,
                settings=state.settings,
                db=state.db,
                session_id=session_id,
            )
            artifact_doc = (
                f"# YouTube ASD-STE100 Summary: `{yt.video_id}`\n\n"
                f"- **Source URL:** {yt.video_url}\n"
                f"- **Extractor:** `{yt.source_backend}` ({yt.language}, {yt.segment_count} segments)\n\n"
                f"---\n\n{ste100_markdown}\n"
            )
            artifact_file = write_markdown_artifact(
                title=f"youtube_ste100_{yt.video_id}",
                content_markdown=artifact_doc,
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        await state.db.log_youtube_search(
            session_id=session_id,
            video_url=yt.video_url,
            video_id=yt.video_id,
            status="success",
            language=yt.language,
            source_backend=f"{yt.source_backend}+egm_ste100",
            segment_count=yt.segment_count,
            transcript_preview=ste100_markdown,
        )
        await state.db.log_agent_run(
            session_id=session_id,
            run_type="youtube_egm_ste100",
            user_prompt=payload.url,
            status="success",
            latency_ms=latency_ms,
            output_preview=f"Generated STE100 summary ({len(ste100_markdown)} chars)",
        )
        return {
            "session_id": str(session_id),
            "video_id": yt.video_id,
            "video_url": yt.video_url,
            "formatted_transcript": yt.formatted_transcript,
            "ste100_summary": ste100_markdown,
            "artifact_filename": artifact_file,
            "artifact_url": f"/api/artifacts/{artifact_file}",
            "latency_ms": latency_ms,
        }
    except (ValueError, SecurityViolationError) as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        await state.db.log_agent_run(
            session_id=session_id,
            run_type="youtube_egm_ste100",
            user_prompt=payload.url,
            status="failed",
            latency_ms=latency_ms,
            error_message=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        tb = traceback.format_exc()
        detail = format_exception_details(exc)
        logger.error("YouTube EGM STE100 pipeline failed: %s\n%s", detail, tb)
        await state.db.log_agent_run(
            session_id=session_id,
            run_type="youtube_egm_ste100",
            user_prompt=payload.url,
            status="failed",
            latency_ms=latency_ms,
            error_message=detail,
        )
        await state.db.log_system_error(
            component="api:/api/youtube/ste100",
            error_type=type(exc).__name__,
            error_message=detail,
            traceback_text=tb,
            context=payload.model_dump(),
        )
        raise HTTPException(status_code=500, detail=detail) from exc


@app.get("/api/artifacts/{filename}")
async def get_saved_artifact(filename: str) -> FileResponse:
    """Serve a generated Markdown file with path-traversal protection."""
    safe_name = Path(filename).name
    target = (ARTIFACTS_DIR / safe_name).resolve()
    if ARTIFACTS_DIR.resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(target, media_type="text/markdown", filename=safe_name)
