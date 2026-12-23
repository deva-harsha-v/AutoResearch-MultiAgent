# ⬡ AutoResearch — Multi-Agent Research System

A multi-agent AI pipeline that autonomously researches any topic using four specialized agents — **SearchAgent**, **SummaryAgent**, **CitationAgent**, and **FactCheckAgent** — orchestrated by a central pipeline controller.

Built with Python, Google Gemini API (`google-genai`), DuckDuckGo Search, Flask, and Server-Sent Events (SSE).

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│   Orchestrator  │  ← pipeline/orchestrator.py
└────────┬────────┘
         │
    ┌────▼────┐       DuckDuckGo + Page Extraction
    │ Search  │ ──────────────────────────────────► 5 ranked sources
    │  Agent  │
    └────┬────┘
         │
    ┌────▼────┐       Gemini API (Structured JSON)
    │ Summary │ ──────────────────────────────────► Grounded Summary + Key Facts
    │  Agent  │
    └────┬────┘
         │
    ┌────▼────┐       Domain, Recency & Depth Scoring
    │Citation │ ──────────────────────────────────► Per-Source Credibility Scores
    │  Agent  │
    └────┬────┘
         │
    ┌────▼────┐       Gemini API (Concurrent Verification)
    │  Fact   │ ──────────────────────────────────► Verified Claims + Confidence
    │  Check  │
    └────┬────┘
         │
    ┌────▼────────────┐
    │  Research Report│
    └─────────────────┘
```

---

## Project Structure

```
AutoResearch-MultiAgent/
├── agents/
│   ├── __init__.py
│   ├── search_agent.py      # DuckDuckGo retrieval, TF-IDF ranking & page excerpt extraction
│   ├── summary_agent.py     # Gemini structured synthesis + key fact extraction
│   ├── citation_agent.py    # Domain authority, recency & credibility scoring
│   └── factcheck_agent.py   # Concurrent claim verification + confidence scoring
├── pipeline/
│   ├── __init__.py
│   └── orchestrator.py      # Pipeline controller + SSE event emitter
├── tests/
│   └── test_pipeline.py     # Unit & Flask API tests
├── ui/
│   └── dashboard.html       # Interactive SSE-powered web dashboard
├── app.py                   # Flask API + SSE streaming server
├── main.py                  # CLI entry point
├── Procfile                 # Gunicorn production entrypoint
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/deva-harsha-v/AutoResearch-MultiAgent.git
cd AutoResearch-MultiAgent
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Set your Gemini API key**
```bash
# Linux / macOS
export GEMINI_API_KEY="your_api_key_here"

# Windows (PowerShell)
$env:GEMINI_API_KEY = "your_api_key_here"
```
Optional environment variables:
- `GEMINI_MODEL` (default: `gemini-2.0-flash`)
- `ALLOWED_ORIGINS` (comma-separated CORS origins, default: `*`)
- `PORT` (default: `5000`)

---

## Usage

**Web Dashboard + API Server**
```bash
python app.py
```
Then open `http://localhost:5000` in your browser.

API endpoints:
- `GET /` — Serves `ui/dashboard.html`
- `GET /health` — Health check (`{"status": "ok"}`)
- `POST /run` — Runs the pipeline synchronously (`{"query": "..."}`)
- `GET /run/stream?query=...` — Streams real-time agent progress via Server-Sent Events (SSE)

**CLI**
```bash
python main.py "Quantum computing advancements"
python main.py "Impact of AI on healthcare"
```

**Run Tests**
```bash
pytest -v
```

---

## Agents

| Agent | Role | Tech |
|---|---|---|
| `SearchAgent` | Retrieves, ranks & extracts page excerpts | DuckDuckGo, TF-IDF, `requests` |
| `SummaryAgent` | Synthesizes grounded summary & key facts | Gemini API (`google-genai`) |
| `CitationAgent` | Scores domain authority, recency & credibility | Python heuristics |
| `FactCheckAgent` | Verifies claims concurrently against raw sources | Gemini API (`ThreadPoolExecutor`) |
| `Orchestrator` | Coordinates pipeline & emits SSE events | Python |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
