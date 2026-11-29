from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, Field
from youtube_transcript_api import YouTubeTranscriptApi

try:
    from youtube_transcript_api.proxies import GenericProxyConfig

    HAS_PROXY_CONFIG = True
except ImportError:
    HAS_PROXY_CONFIG = False

try:
    from yt_dlp import YoutubeDL

    HAS_YTDLP = True
except ImportError:
    HAS_YTDLP = False

from ai_agent.guardrails import SecurityViolationError, scan_text_for_threats

logger = logging.getLogger("ai_agent.youtube")

# --- Adjustable Configuration Constants ---
ENABLE_YTDLP_FALLBACK = True  # Automatically use yt-dlp when youtube-transcript-api fails/blocks
YTDLP_COOKIES_FROM_BROWSER = os.environ.get("YOUTUBE_COOKIES_BROWSER", "").strip()
PARAGRAPH_GROUP_LINES = 6  # Caption segments grouped per [MM:SS] paragraph
PREFERRED_LANGUAGES: tuple[str, ...] = ("en", "en-US", "en-GB", "en-orig")

VIDEO_ID_PATTERN = re.compile(r"^[0-9A-Za-z_-]{11}$")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class YouTubeTranscriptResult(BaseModel):
    """Structured YouTube transcript payload returned by the deterministic fetcher."""

    video_id: str = Field(description="11-character YouTube video ID")
    video_url: str = Field(description="Canonical YouTube watch URL")
    language: str = Field(description="Language code of the fetched caption track")
    source_backend: str = Field(description="Extractor used (`youtube-transcript-api` or `yt-dlp`)")
    segment_count: int = Field(description="Number of caption segments fetched")
    formatted_transcript: str = Field(
        description="Clean transcript formatted with [MM:SS] timestamps"
    )


def _clean_error_text(text: str) -> str:
    """Remove terminal ANSI color escape sequences so error messages stay readable."""
    return ANSI_ESCAPE_RE.sub("", text).strip()


def extract_youtube_video_id(url_or_id: str) -> str:
    """
    Extract a valid 11-character YouTube video ID from any supported URL format
    or directly from a raw 11-character video ID string.
    """
    raw = url_or_id.strip()
    if not raw:
        raise ValueError("Please provide a YouTube video URL or 11-character video ID.")

    if VIDEO_ID_PATTERN.match(raw):
        return raw

    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    path_parts = [p for p in parsed.path.split("/") if p]

    candidate = ""
    if host == "youtu.be" and path_parts:
        candidate = path_parts[0]
    elif host in {"youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "embed", "live", "v"}:
            candidate = path_parts[1]

    if not VIDEO_ID_PATTERN.match(candidate):
        raise ValueError(f"Could not extract a valid YouTube video ID from: '{url_or_id}'")

    return candidate


def _format_seconds_timestamp(seconds: float) -> str:
    """Convert floating-point seconds into `[MM:SS]` or `[HH:MM:SS]`."""
    total_sec = max(0, int(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def _build_transcript_api_client() -> YouTubeTranscriptApi:
    """Create a YouTubeTranscriptApi instance, applying optional proxy settings from env."""
    proxy_url = os.environ.get("YOUTUBE_PROXY_URL", "").strip()
    if proxy_url and HAS_PROXY_CONFIG:
        return YouTubeTranscriptApi(
            proxy_config=GenericProxyConfig(http_url=proxy_url, https_url=proxy_url)
        )
    return YouTubeTranscriptApi()


def _fetch_via_transcript_api_sync(
    video_id: str,
    prefer_english: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Tier 1 extractor using `youtube-transcript-api`."""
    lang_priority = list(PREFERRED_LANGUAGES) if prefer_english else []
    api = _build_transcript_api_client()

    try:
        if lang_priority:
            fetched = api.fetch(video_id, languages=lang_priority)
        else:
            fetched = api.fetch(video_id)
        lang_code = getattr(fetched, "language_code", "en")
        segments = [
            {
                "start": float(getattr(item, "start", 0.0)),
                "text": str(getattr(item, "text", "")),
            }
            for item in fetched
        ]
        return segments, lang_code
    except Exception as primary_exc:
        err_name = type(primary_exc).__name__
        if err_name in {"IpBlocked", "RequestBlocked", "YouTubeRequestFailed"}:
            raise

        transcript_list = api.list(video_id)
        first_track = next(iter(transcript_list))
        fetched = first_track.fetch()
        lang_code = getattr(first_track, "language_code", "auto")
        segments = [
            {
                "start": float(getattr(item, "start", 0.0)),
                "text": str(getattr(item, "text", "")),
            }
            for item in fetched
        ]
        return segments, lang_code


def _pick_caption_track(
    subtitles: dict[str, list[dict[str, Any]]],
    auto_captions: dict[str, list[dict[str, Any]]],
    prefer_english: bool,
) -> tuple[str, list[dict[str, Any]]]:
    """Choose the best caption language track (manual captions first, then auto-captions)."""
    for source in (subtitles, auto_captions):
        if not source:
            continue
        if prefer_english:
            for lang in PREFERRED_LANGUAGES:
                if source.get(lang):
                    return lang, source[lang]
            for lang, formats in source.items():
                if lang.lower().startswith("en") and formats:
                    return lang, formats
        for lang, formats in source.items():
            if formats:
                return lang, formats

    raise ValueError("No manual or automatic captions are available for this YouTube video.")


def _extract_captions_with_ydl_opts(
    watch_url: str,
    ydl_opts: dict[str, Any],
    prefer_english: bool,
) -> tuple[list[dict[str, Any]], str]:
    """Run a single `yt-dlp` metadata + `json3` caption fetch with given options."""
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(watch_url, download=False)
        if not info:
            raise RuntimeError("yt-dlp returned empty video metadata.")

        subtitles = info.get("subtitles") or {}
        auto_captions = info.get("automatic_captions") or {}
        lang_code, format_list = _pick_caption_track(subtitles, auto_captions, prefer_english)

        json3_entry = next(
            (f for f in format_list if f.get("ext") == "json3" and f.get("url")), None
        )
        if json3_entry is None:
            raise RuntimeError(f"No `json3` caption stream found for language '{lang_code}'.")

        raw_bytes = ydl.urlopen(json3_entry["url"]).read()

    payload = json.loads(raw_bytes.decode("utf-8"))
    segments: list[dict[str, Any]] = []
    for event in payload.get("events", []):
        segs = event.get("segs")
        if not segs:
            continue
        text = "".join(str(seg.get("utf8", "")) for seg in segs).replace("\n", " ").strip()
        if text:
            start_sec = float(event.get("tStartMs", 0)) / 1000.0
            segments.append({"start": start_sec, "text": text})

    if not segments:
        raise ValueError("Caption track downloaded, but no spoken text segments were found.")

    return segments, lang_code


def _fetch_via_ytdlp_sync(
    video_id: str,
    prefer_english: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """
    Tier 2 fallback extractor using `yt-dlp` (`skip_download=True`) and YouTube's `json3`
    caption feed. Automatically retries with browser cookies if `YOUTUBE_COOKIES_BROWSER` is set
    and YouTube requests bot verification.
    """
    if not HAS_YTDLP:
        raise RuntimeError("`yt-dlp` is not installed. Run `uv add yt-dlp` to enable fallback.")

    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    base_opts: dict[str, Any] = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "extract_flat": False,
        "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
    }

    try:
        return _extract_captions_with_ydl_opts(watch_url, base_opts, prefer_english)
    except Exception as first_exc:
        clean_msg = _clean_error_text(str(first_exc))
        bot_blocked = (
            "confirm you’re not a bot" in clean_msg or "confirm you're not a bot" in clean_msg
        )

        if bot_blocked and YTDLP_COOKIES_FROM_BROWSER:
            cookie_opts = {
                **base_opts,
                "cookiesfrombrowser": (YTDLP_COOKIES_FROM_BROWSER,),
            }
            try:
                return _extract_captions_with_ydl_opts(watch_url, cookie_opts, prefer_english)
            except Exception as cookie_exc:
                raise RuntimeError(
                    f"YouTube bot check persisted even with browser cookies ({YTDLP_COOKIES_FROM_BROWSER}): "
                    f"{_clean_error_text(str(cookie_exc))}"
                ) from cookie_exc

        if bot_blocked:
            raise RuntimeError(
                f"YouTube blocked video '{video_id}' with bot verification ('Sign in to confirm you’re not a bot'). "
                "To retry using your local browser session, set YOUTUBE_COOKIES_BROWSER=chrome (or safari) "
                "in your environment before starting Uvicorn."
            ) from first_exc

        raise RuntimeError(clean_msg) from first_exc


def _format_segments_into_paragraphs(segments: list[dict[str, Any]]) -> str:
    """Group caption snippets into readable timestamped paragraphs."""
    cleaned_items: list[tuple[str, str]] = []
    for seg in segments:
        text = " ".join(str(seg.get("text", "")).replace("\n", " ").split())
        if text:
            ts = _format_seconds_timestamp(float(seg.get("start", 0.0)))
            cleaned_items.append((ts, text))

    if not cleaned_items:
        return "No spoken text found in this video's captions."

    paragraphs: list[str] = []
    for idx in range(0, len(cleaned_items), PARAGRAPH_GROUP_LINES):
        group = cleaned_items[idx : idx + PARAGRAPH_GROUP_LINES]
        start_ts = group[0][0]
        combined_text = " ".join(text for _, text in group)
        paragraphs.append(f"{start_ts} {combined_text}")

    return "\n\n".join(paragraphs)


async def fetch_youtube_transcript_payload(
    url_or_id: str,
    prefer_english: bool = True,
) -> YouTubeTranscriptResult:
    """
    Fetch and format a full YouTube video transcript in pure Python (0 Gemini tokens),
    automatically falling back from `youtube-transcript-api` to `yt-dlp` when needed,
    and scan the text with `scan_text_for_threats` to block hidden prompt injections.
    """
    video_id = extract_youtube_video_id(url_or_id)
    backend_used = "youtube-transcript-api"

    try:
        segments, lang_code = await asyncio.to_thread(
            _fetch_via_transcript_api_sync,
            video_id,
            prefer_english,
        )
    except Exception as primary_exc:
        if not ENABLE_YTDLP_FALLBACK:
            raise RuntimeError(_clean_error_text(str(primary_exc))) from primary_exc
        logger.warning(
            "Primary transcript fetch failed for '%s' (%s: %s) — falling back to yt-dlp",
            video_id,
            type(primary_exc).__name__,
            _clean_error_text(str(primary_exc)),
        )
        segments, lang_code = await asyncio.to_thread(
            _fetch_via_ytdlp_sync,
            video_id,
            prefer_english,
        )
        backend_used = "yt-dlp"

    formatted = _format_segments_into_paragraphs(segments)

    threat = scan_text_for_threats(formatted)
    if threat:
        rule, _ = threat
        raise SecurityViolationError(
            f"YouTube transcript blocked by security guardrail (rule='{rule}')."
        )

    logger.info(
        "Fetched YouTube transcript for '%s' via %s (%s): %d segments, %d chars",
        video_id,
        backend_used,
        lang_code,
        len(segments),
        len(formatted),
    )
    return YouTubeTranscriptResult(
        video_id=video_id,
        video_url=f"https://www.youtube.com/watch?v={video_id}",
        language=lang_code,
        source_backend=backend_used,
        segment_count=len(segments),
        formatted_transcript=formatted,
    )
