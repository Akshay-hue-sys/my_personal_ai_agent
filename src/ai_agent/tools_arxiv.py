from __future__ import annotations

import asyncio
import base64
import logging
import re
import ssl
import traceback
import uuid
import xml.etree.ElementTree as ET
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import certifi
import httpx
import pymupdf
from pydantic import BaseModel, Field

from ai_agent.database import PostgresStore

logger = logging.getLogger("ai_agent.arxiv")

# --- Adjustable Configuration Constants ---
DEFAULT_STREAM_SAFETY_CAP = 0  # 0 = Unlimited papers until user presses Esc
DEFAULT_STREAM_BATCH_SIZE = 10  # Papers fetched per HTTP slice (fast arrival + low overhead)
ARXIV_POLITE_DELAY_SECONDS = 3.0  # Mandatory 3s pause between slices per arXiv Terms of Use
ARXIV_API_HARD_CEILING = 30_000  # Official arXiv API maximum offset ceiling
ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Za-z-]+)?/\d{7})$")

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
ARXIV_HEADERS = {
    "User-Agent": "ai_agent_research_studio/0.1.0 (mailto:research-studio@localhost)",
    "Accept": "application/atom+xml,application/xml,text/xml",
}
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=45.0, write=15.0, pool=10.0)


class ArxivPaperItem(BaseModel):
    """Complete, validated metadata for a single arXiv paper."""

    index: int = Field(description="1-based list number for paper selection")
    arxiv_id: str = Field(min_length=3, description="Clean arXiv ID, e.g., 1706.03762")
    title: str = Field(min_length=1)
    authors: list[str]
    published: str
    abstract: str = Field(min_length=1)
    pdf_url: str


def _build_arxiv_search_expr(query: str) -> str:
    """
    Build a reliable arXiv search expression targeting title and abstract first
    so both single keywords (e.g., 'attention') and phrases return accurate papers.
    """
    clean_q = " ".join(query.strip().replace('"', "").split())
    if not clean_q:
        return "all:machine+learning"
    if " " in clean_q:
        return f'ti:"{clean_q}" OR abs:"{clean_q}" OR all:{clean_q}'
    return f"ti:{clean_q} OR abs:{clean_q} OR all:{clean_q}"


def _parse_atom_entries(xml_text: str, start_index: int) -> tuple[list[ArxivPaperItem], int]:
    """
    Parse a complete arXiv Atom XML slice into validated `ArxivPaperItem` objects.
    Incomplete or malformed entries are never emitted.
    """
    root = ET.fromstring(xml_text)
    total_text = root.findtext("opensearch:totalResults", default="0", namespaces=ATOM_NS)
    total_available = int(total_text) if total_text.isdigit() else 0

    items: list[ArxivPaperItem] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        title = " ".join(
            (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split()
        )
        abstract = " ".join(
            (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split()
        )

        if "arxiv.org/api/errors" in raw_id or title.lower() == "error":
            raise RuntimeError(f"arXiv API returned an error: {abstract or title}")

        arxiv_id = raw_id.split("/abs/")[-1].split("v")[0]
        published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "")[:10]
        authors = [
            (author.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip()
            for author in entry.findall("atom:author", ATOM_NS)
        ]
        if arxiv_id and title and abstract:
            items.append(
                ArxivPaperItem(
                    index=start_index + len(items),
                    arxiv_id=arxiv_id,
                    title=title,
                    authors=authors or ["Unknown Author"],
                    published=published or "Unknown Date",
                    abstract=abstract,
                    pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                )
            )
    return items, total_available


async def _fetch_arxiv_xml_slice(
    client: httpx.AsyncClient,
    search_expr: str,
    start_offset: int,
    slice_len: int,
    sort_by: str = "relevance",
) -> str:
    """Fetch a complete Atom XML slice from arXiv with retry backoff."""
    params = {
        "search_query": search_expr,
        "start": start_offset,
        "max_results": slice_len,
        "sortBy": sort_by,
        "sortOrder": "descending",
    }
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = await client.get(ARXIV_API_URL, params=params)
            resp.raise_for_status()
            return resp.text
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as req_exc:
            last_err = req_exc
            await asyncio.sleep(1.0 * (attempt + 1))
    raise last_err or RuntimeError("Empty response from arXiv API.")


async def stream_arxiv_topic(
    query: str,
    max_results: int | None = None,
    safety_cap: int = DEFAULT_STREAM_SAFETY_CAP,
    batch_size: int = DEFAULT_STREAM_BATCH_SIZE,
    db: PostgresStore | None = None,
    session_id: uuid.UUID | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """
    Async generator that retrieves any number of complete arXiv papers continuously
    until either all available papers are retrieved or the user presses Esc (`CancelledError`).
    """
    search_expr = _build_arxiv_search_expr(query)

    target_limit: int | None = None
    if max_results is not None and max_results > 0:
        target_limit = max_results
    if safety_cap > 0:
        target_limit = min(target_limit, safety_cap) if target_limit is not None else safety_cap

    collected: list[ArxivPaperItem] = []
    start_offset = 0
    total_available: int | None = None
    active_sort_by = "relevance"

    try:
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            follow_redirects=True,
            headers=ARXIV_HEADERS,
            verify=SSL_CONTEXT,
        ) as client:
            while start_offset < ARXIV_API_HARD_CEILING:
                if target_limit is not None and len(collected) >= target_limit:
                    break

                remaining = (
                    (target_limit - len(collected)) if target_limit is not None else batch_size
                )
                slice_len = min(batch_size, remaining, ARXIV_API_HARD_CEILING - start_offset)
                if slice_len <= 0:
                    break

                xml_text = await _fetch_arxiv_xml_slice(
                    client=client,
                    search_expr=search_expr,
                    start_offset=start_offset,
                    slice_len=slice_len,
                    sort_by=active_sort_by,
                )

                batch_items, reported_total = _parse_atom_entries(
                    xml_text, start_index=len(collected) + 1
                )

                if start_offset == 0 and not batch_items and active_sort_by == "relevance":
                    logger.info(
                        "arXiv relevance returned 0 items for '%s'; retrying with sortBy=submittedDate",
                        query,
                    )
                    active_sort_by = "submittedDate"
                    await asyncio.sleep(1.0)
                    xml_text = await _fetch_arxiv_xml_slice(
                        client=client,
                        search_expr=search_expr,
                        start_offset=0,
                        slice_len=slice_len,
                        sort_by=active_sort_by,
                    )
                    batch_items, reported_total = _parse_atom_entries(xml_text, start_index=1)

                if total_available is None:
                    total_available = reported_total
                    yield {
                        "type": "meta",
                        "topic": query,
                        "total_available": total_available,
                        "target_limit": target_limit,
                    }

                if not batch_items:
                    break

                # Emit each complete, validated paper atomically one by one
                for paper in batch_items:
                    collected.append(paper)
                    yield {
                        "type": "paper",
                        "paper": paper.model_dump(),
                    }
                    await asyncio.sleep(0)

                start_offset += len(batch_items)
                if total_available is not None and start_offset >= total_available:
                    break
                if target_limit is not None and len(collected) >= target_limit:
                    break

                await asyncio.sleep(ARXIV_POLITE_DELAY_SECONDS)

        logger.info(
            "Streamed %d complete papers for topic='%s' (total available on arXiv: %s)",
            len(collected),
            query,
            total_available,
        )
        if db is not None:
            await db.log_arxiv_search(
                session_id=session_id,
                topic_query=query,
                status="success",
                results_count=len(collected),
                papers_list=[p.model_dump() for p in collected],
            )
        yield {"type": "done", "count": len(collected), "total_available": total_available}

    except asyncio.CancelledError:
        logger.info(
            "arXiv stream stopped by user (Esc) for topic='%s' with %d complete papers",
            query,
            len(collected),
        )
        if db is not None:
            await db.log_arxiv_search(
                session_id=session_id,
                topic_query=query,
                status="cancelled",
                results_count=len(collected),
                papers_list=[p.model_dump() for p in collected],
                error_message=f"Stopped by user (Esc) after {len(collected)} complete papers",
            )
        raise

    except Exception as exc:  # noqa: BLE001 — emit NDJSON error event rather than breaking stream
        tb = traceback.format_exc()
        detail = f"{type(exc).__name__}: {exc}"
        logger.error("arXiv stream failed for topic='%s': %s\n%s", query, detail, tb)
        if db is not None:
            await db.log_arxiv_search(
                session_id=session_id,
                topic_query=query,
                status="failed",
                results_count=len(collected),
                papers_list=[p.model_dump() for p in collected],
                error_message=detail,
            )
            await db.log_system_error(
                component="tools_arxiv.stream_arxiv_topic",
                error_type=type(exc).__name__,
                error_message=detail,
                traceback_text=tb,
                context={"topic": query},
            )
        yield {"type": "error", "detail": detail}


def _normalize_arxiv_id(arxiv_id: str) -> str:
    """Validate and normalize an arXiv identifier to prevent path traversal."""
    cleaned = arxiv_id.strip().removeprefix("arXiv:").removeprefix("arxiv:")
    cleaned = re.sub(r"v\d+$", "", cleaned)
    if not ARXIV_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid arXiv identifier: {arxiv_id!r}")
    return cleaned


async def _ensure_pdf_downloaded(clean_id: str, storage_dir: Path) -> Path:
    """Download the arXiv PDF to local disk cache if not already present."""
    validated_id = _normalize_arxiv_id(clean_id)
    storage_root = storage_dir.resolve()
    storage_root.mkdir(parents=True, exist_ok=True)
    pdf_path = (storage_root / f"{validated_id}.pdf").resolve()
    if storage_root not in pdf_path.parents:
        raise ValueError(f"Unsafe arXiv PDF path resolved for ID: {clean_id!r}")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if not pdf_path.exists():
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            follow_redirects=True,
            headers=ARXIV_HEADERS,
            verify=SSL_CONTEXT,
        ) as client:
            resp = await client.get(f"https://arxiv.org/pdf/{validated_id}.pdf")
            resp.raise_for_status()
            pdf_path.write_bytes(resp.content)
    return pdf_path


def _page_has_visual_diagram(page: pymupdf.Page, page_text_lower: str) -> bool:
    """Detect whether a PDF page contains embedded raster figures or vector architecture plots."""
    has_raster_images = len(page.get_images(full=False)) > 0
    has_vector_diagrams = len(page.get_drawings()) > 20
    mentions_figure = any(
        kw in page_text_lower for kw in ("figure ", "fig.", "architecture", "overview", "diagram")
    )
    return has_raster_images or (has_vector_diagrams and mentions_figure)


def _scan_pdf_diagrams_sync(pdf_path: Path, clean_id: str) -> dict[str, Any]:
    """Synchronous PyMuPDF page scanner executed safely in a background thread."""
    diagram_pages: list[int] = []
    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        for idx, page in enumerate(doc):
            page_text_lower = (page.get_text("text") or "").lower()
            if _page_has_visual_diagram(page, page_text_lower):
                diagram_pages.append(idx + 1)
    return {
        "arxiv_id": clean_id,
        "total_pages": total_pages,
        "has_diagrams": len(diagram_pages) > 0,
        "diagram_count": len(diagram_pages),
        "diagram_pages": diagram_pages,
    }


async def inspect_paper_diagrams(
    arxiv_id: str,
    storage_dir: Path = Path("./arxiv_papers"),
) -> dict[str, Any]:
    """Download the arXiv PDF if not cached and scan every page for embedded figures/diagrams."""
    clean_id = _normalize_arxiv_id(arxiv_id)
    pdf_path = await _ensure_pdf_downloaded(clean_id, storage_dir)
    return await asyncio.to_thread(_scan_pdf_diagrams_sync, pdf_path, clean_id)


async def extract_paper_viewer_payload(
    arxiv_id: str,
    storage_dir: Path = Path("./arxiv_papers"),
    max_text_chars: int = 35000,
    max_diagram_pages: int = 8,
    render_dpi: int = 130,
) -> dict[str, Any]:
    """Extract full text AND base64-encoded PNG images of every diagram/figure page."""
    clean_id = _normalize_arxiv_id(arxiv_id)
    pdf_path = await _ensure_pdf_downloaded(clean_id, storage_dir)

    def _build_viewer_sync() -> dict[str, Any]:
        pages_text: list[str] = []
        diagrams: list[dict[str, Any]] = []
        total_chars = 0

        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
            for idx, page in enumerate(doc):
                page_num = idx + 1
                raw_txt = page.get_text("text") or ""

                if total_chars < max_text_chars and raw_txt.strip():
                    chunk = f"\n=== Page {page_num} ===\n{raw_txt}"
                    trimmed = chunk[: max_text_chars - total_chars]
                    pages_text.append(trimmed)
                    total_chars += len(trimmed)

                if len(diagrams) < max_diagram_pages and _page_has_visual_diagram(
                    page, raw_txt.lower()
                ):
                    pix = page.get_pixmap(dpi=render_dpi, alpha=False)
                    b64_png = base64.b64encode(pix.tobytes("png")).decode("ascii")
                    diagrams.append(
                        {
                            "page": page_num,
                            "image_data_url": f"data:image/png;base64,{b64_png}",
                        }
                    )

        return {
            "arxiv_id": clean_id,
            "total_pages": total_pages,
            "full_text": "".join(pages_text),
            "diagrams": diagrams,
        }

    return await asyncio.to_thread(_build_viewer_sync)
