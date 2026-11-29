# Antigravity UI & Backend Guardrails

1. **4-Tab Studio Layout:** Keep `static/index.html` strictly limited to four tabs:
   - `arXiv Unlimited Stream`
   - `YouTube + STE100`
   - `Live Weather`
   - `Logs & Tokens`
2. **Header Cleanliness:** Never render Gemini model counts or online status pills inside `<header className="topbar">`. Keep only the brand title, active task timer, `Stop Task (Esc)` button, and theme switcher.
3. **Clean Copy Without Storage Paths:** Never expose internal folder names like `/artifacts` or `./artifacts/*.md` in UI labels, subtitles, or status banners.
4. **Universal `Esc` Cancellation:** Every `fetch` request in `static/index.html` must pass `signal` from `beginCancellableTask()` so pressing `Esc` or clicking any `Stop` button aborts immediately[cite: 1].