# Strict Security & Privacy Rules
1. NEVER read, open, search, cat, grep, or print `.env`, `.env.*`, `*.pem`, `*.key`, or any secret/credential file.
2. Always reference environment variables by name (e.g., `settings.gemini_api_key`, `settings.database_url`) via `src/ai_agent/config.py`.
3. Never echo environment variables in shell commands.
