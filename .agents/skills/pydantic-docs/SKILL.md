---
name: pydantic-docs
description: Fetch and verify official Pydantic and Pydantic AI documentation from https://pydantic.dev/docs/ before writing or modifying agent code in this project.
---
# Pydantic & Pydantic AI Official Documentation Skill

When writing, debugging, or refactoring any code using `pydantic`, `pydantic-ai`, `pydantic-ai-harness`, or `logfire`:
1. First fetch `https://pydantic.dev/docs/llms.txt` or `https://ai.pydantic.dev/llms.txt` to locate the exact current documentation page URL.
2. Fetch the specific target page under `https://pydantic.dev/docs/` (for example `https://pydantic.dev/docs/ai/harness/` or `https://pydantic.dev/docs/ai/capabilities/overview/`).
3. Verify exact import paths, class signatures, and parameters against the fetched docs before editing files in `src/ai_agent/` or `app.py`.
