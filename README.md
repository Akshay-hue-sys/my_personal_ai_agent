ai_agent Studio — Research, YouTube & Weather WorkspaceA deterministic-first FastAPI + React 18 Studio built with Python 3.12+ and uv. It executes live arXiv streaming, PDF diagram extraction, YouTube transcript fetching, and weather lookups in pure Python (0 LLM tokens) while isolating LLM usage to a single stateless google-genai structured-output call (gemini-2.5-flash) with deterministic ASD-STE100 validation, offline token compression, and 100% local observability.
Architecture & Data Flow flowchart TD
    UI["static/index.html (4-Tab React 18 UI + Esc AbortController)"] -->|"HTTP / NDJSON"| MW["app.py (Audit Middleware + 10 FastAPI Routes)"]
    MW -->|"validate_user_prompt"| GR["src/ai_agent/guardrails.py (Regex Threat & Path Guards)"]

    MW -->|"POST /api/arxiv/*"| ARX["src/ai_agent/tools_arxiv.py (NDJSON Stream & PyMuPDF)"]
    MW -->|"POST /api/weather"| WTH["src/ai_agent/tools_weather.py (Open-Meteo Client)"]
    MW -->|"POST /api/youtube/*"| YT["src/ai_agent/tools_youtube.py (transcript-api -> yt-dlp)"]
    YT -->|"formatted_transcript"| AGT["src/ai_agent/agent.py (Stateless Goldfish STE100)"]
    AGT -->|"compress_tool_payload"| COMP["src/ai_agent/token_compressor.py (HEADROOM_OFFLINE=1)"]
    AGT -->|"validate_and_render_ste100"| ART["artifacts/*.md (GET /api/artifacts/{filename})"]

    ARX --> EXT_ARX["export.arxiv.org & arxiv.org/pdf"]
    WTH --> EXT_OM["Open-Meteo Geocoding & Forecast APIs"]
    YT --> EXT_YT["YouTube / yt-dlp"]
    AGT -->|"generate_content (Ste100Summary)"| EXT_GEM["Google GenAI API (gemini-2.5-flash)"]

    MW & GR & ARX & WTH & AGT -->|"asyncpg pool"| DB["src/ai_agent/database.py (PostgreSQL - 9 Audit Tables)"]
    MW -->|"LocalJsonlSpanExporter"| TRACES["logs/logfire_traces.jsonl (LOGFIRE_SEND=False)"]
    COMP -->|"append_token_log"| TOKLOG["logs/token_usage.jsonl"]
Key Engineering DecisionsDeterministic-First Execution: Weather lookups, arXiv Atom XML streaming, PyMuPDF diagram extraction, and YouTube caption parsing run without LLM loops (0 tokens).Single-Pass Structured Generation: YouTube ASD-STE100 summaries use one stateless client.aio.models.generate_content() call (response_schema=Ste100Summary, thinking_budget=0) followed by deterministic Python validation ([MM:SS]/[HH:MM:SS] timestamps, $\le 20$ words per sentence, zero semicolons).Local-First Privacy & Observability: Logfire exports spans strictly to rotating local JSONL (LOGFIRE_SEND=False), Headroom compresses payloads offline (HEADROOM_OFFLINE=1), and PostgreSQL records structured audit logs locally.Universal Cancellation: Every frontend request passes an AbortController signal bound to the Esc key and Stop buttons; cancelled server streams map cleanly to HTTP 499.Quickstart1. PrerequisitesPython 3.12+ and uvRunning local PostgreSQL instanceGoogle Gemini API key2. Install Dependenciesuv sync
3. Configure Environment VariablesCreate a .env file in the project root (never commit .env to Git):DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ai_agent
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
LOGFIRE_SEND=false
ARXIV_STORAGE_DIR=./arxiv_papers
(Optional YouTube environment variables: YOUTUBE_PROXY_URL and YOUTUBE_COOKIES_BROWSER.)4. Verify Setup & Start the Server# Verify .venv, path guardrails, local trace directory, and PostgreSQL tables
uv run verify_setup.py

# Start the FastAPI Studio server
uv run uvicorn app:app --reload
Open http://127.0.0.1:8000 in your browser to use the 4-tab Studio (arXiv Unlimited Stream, YouTube + STE100, Live Weather, and Logs & Tokens).API EndpointsMethodEndpointDescriptionGET/Serves the single-file 4-tab React Studio (static/index.html).GET/api/healthVerifies PostgreSQL connectivity and local Logfire trace path.GET/api/logs/dashboardAggregates PostgreSQL audit rows, Headroom token savings, and local traces (?limit=12).POST/api/weatherFetches current weather for {"city": "..."} via Open-Meteo (0 LLM tokens).POST/api/arxiv/search/streamStreams matching arXiv papers as NDJSON ({"topic": "...", "max_results": 50}).POST/api/arxiv/diagramsDownloads/caches a paper PDF and detects pages containing visual diagrams ({"arxiv_id": "..."}).POST/api/arxiv/viewExtracts bounded paper text and base64 PNG diagram previews ({"arxiv_id": "..."}).POST/api/youtube/transcriptFetches [MM:SS] timestamped captions ({"url": "...", "prefer_english": true}).POST/api/youtube/ste100Fetches captions, generates a validated ASD-STE100 summary, and saves a .md artifact.GET/api/artifacts/{filename}Downloads a generated .md summary from artifacts/.CLI Inspection, Testing & Linting# Inspect local Headroom savings, Logfire JSONL spans, and PostgreSQL audit tables
uv run inspect_logs.py --limit 10

# Run the offline mocked unit and FastAPI contract test suite
uv run pytest -v

# Run linter and formatter checks
uv run ruff check .
uv run ruff format --check .