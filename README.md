# 🤖 Autonomous AI Research Agent

> An autonomous, goal-driven AI agent built entirely from scratch in Python that perceives its environment, plans strategic sub-questions, executes dynamic search and web scraping actions, reflects on its own coverage, and synthesizes a fully cited markdown report without human intervention.

---

## 📌 Overview

This project was built for an **AI Agentic Engineer** take-home assessment. Given any high-level research goal—such as *"Compare Chroma, Qdrant and Pinecone for a small startup"*—the agent autonomously plans its investigation, gathers facts from the web via DuckDuckGo and HTML scraping, stores cited findings in persistent memory, submits its progress to an internal reflection critic, and produces an executive-ready Markdown report.

**Core Agentic Principles Upheld:**
- **Zero Hardcoded Paths or Static Responses**: Every decision (planning questions, tool invocations, queries, note summaries, and completion signaling) is generated on-the-fly through LLM reasoning.
- **Fail-Safe Autonomy**: Tool errors, timeouts, and network hiccups are returned directly to the model as observations so it self-corrects without crashing.
- **Strict Citation Grounding**: The final report synthesizer is constrained strictly to the facts gathered in agent memory, preventing hallucinated benchmarks or pricing.

---

## 🏛 Architecture Diagram

![Architecture](docs/architecture_diagram_clear.png)

---

## 🔬 How Core Requirements Are Met

| Requirement | Implementation Detail | Source File |
| :--- | :--- | :--- |
| **Perceive** | At each turn, the agent receives an environmental state snapshot comprising the decomposed plan questions, summary of accumulated research notes (or Chroma top-k semantic matches), and the last 3 tool actions and observations. | `agent/agent.py` |
| **Reason** | The LLM analyzes the delta between required plan answers and saved facts. It produces a structured JSON output with a chain-of-thought explanation (`thought`), target tool (`tool`), and arguments (`args`). | `agent/llm.py` |
| **Act** | Dispatches to safe tools: live DuckDuckGo web searches via `ddgs`, HTML cleaning and truncation via `requests` + `BeautifulSoup`, local file reading, memory note saves, and completion signaling. | `agent/tools.py` |
| **Minimal Supervision** | Runs autonomously from a single goal string through planning, iterative search/extraction, self-critique, and report generation with no human prompts required mid-run. | `agent/agent.py`, `main.py` |
| **No Hardcoded Logic** | All sub-question planning, search queries, tool choices, note extraction, coverage approval, and stopping decisions are generated dynamically by the LLM (`finish()` + Reviewer LLM gate). | `agent/agent.py` |
| **Remember** | Dual memory system: short-term memory summarizes collected notes during reasoning; long-term memory logs all thoughts, actions, and observations to `runs/<timestamp>/trace.jsonl`. Supports an optional **Chroma vector-store memory** (`--vector-memory`) for semantic top-k note retrieval. | `agent/memory.py` |
| **Reflect** | An independent Reviewer LLM call inspects whether the collected notes answer all original sub-questions. If gaps are identified, actionable critique is routed back to the agent loop (up to 2 rejections). | `agent/agent.py` |
| **Guardrails** | Enforces a maximum step limit (`--max-steps`), consecutive duplicate-action detection, 12s HTTP request timeouts, observation truncation, tool exception catching, 429/503 exponential backoff, and automatic retry on malformed JSON. | `agent/llm.py`, `agent/tools.py` |

---

## 📁 Project Structure

```
├── agent/
│   ├── __init__.py      # Package metadata
│   ├── llm.py           # Multi-provider LLM abstraction (Gemini, OpenAI, Anthropic, Mock)
│   ├── tools.py         # Tool registry (web_search, fetch_page, read_file, save_note, finish)
│   ├── memory.py        # Structured note store, optional Chroma vector memory, JSONL trace logger
│   └── agent.py         # Autonomous orchestrator (Planner, Reason-Act Loop, Reviewer, Synthesizer)
├── docs/
│   └── architecture_diagram_clear.png  # System architecture diagram
├── examples/            # Verified end-to-end mission output
│   ├── report.md        # Real synthesized comparative report
│   └── trace.jsonl      # Step-by-step execution log
├── tests/
│   └── test_agent.py    # Offline unit & integration tests (JSON, duplicate guardrail, tool errors)
├── main.py              # Rich CLI interface with argument parsing and terminal dashboards
├── pytest.ini           # Pytest discovery configuration
├── requirements.txt     # Python project dependencies
├── .env.example         # Template for API keys and model configurations
├── .gitignore           # Ignores .venv, .env, runs/, chroma_db/, logs, and OS junk
└── README.md            # Comprehensive project documentation
```

---

## 🚀 Installation & Quickstart

### Prerequisites
- Python **3.10+** (tested on Python 3.10 – 3.13)
- An active internet connection for web searches
- An API key for Google Gemini (default), OpenAI, or Anthropic

### 1. Clone & Setup Virtual Environment

```bash
# Clone the repository
git clone <your-repo-url>
cd <repo-folder>

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure API Credentials

Copy `.env.example` to `.env`:

```bash
# macOS / Linux / Git Bash:
cp .env.example .env
# Windows (PowerShell):
Copy-Item .env.example .env
```

Get a free Gemini API key from **Google AI Studio** (`https://aistudio.google.com/app/apikey`), then open `.env` and add your key to `GEMINI_API_KEY`:
```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your_gemini_api_key_here
```

*(Optional: Set `LLM_PROVIDER=openai` with `OPENAI_API_KEY` or `LLM_PROVIDER=anthropic` with `ANTHROPIC_API_KEY`.)*

---

## 💻 Usage Examples

### Default Mission
Runs the flagship research goal comparing vector databases for a startup:
```bash
python main.py
```

### Custom Research Goal
Investigate any technical or strategic domain:
```bash
python main.py "Compare Serverless ClickHouse vs MotherDuck for embedded analytics"
```

### Custom Limits & Destination Output
Configure maximum autonomous steps and specify an explicit output folder:
```bash
python main.py "Evaluate Redis vs Memcached for high-throughput session caches" --max-steps 12 --out runs/session_cache_analysis
```

### Enable Optional Chroma Vector-Store Memory
Retrieve only the top-k semantically relevant notes per turn instead of passing every note in the prompt:
```bash
python main.py "Compare Chroma, Qdrant and Pinecone for a small startup" --vector-memory --max-steps 10
```

### Test Mode (Offline / Verification)
Validate all agent loop mechanics, tool calls, and reflection logic without consuming external API credits:
```bash
python main.py --provider mock --max-steps 3 --out runs/test_run
```

---

### Running Unit & Integration Tests

The test suite validates JSON extraction, duplicate action suppression, error containment, and the end-to-end agent loop using a deterministic fake LLM with zero API calls:

```bash
pytest -v
```

---

## ⚙️ Configuration Reference

All settings can be provided via `.env` or overridden with CLI flags:

| Variable / Flag | Default Value | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` / `--provider` | `gemini` | LLM provider: `gemini`, `openai`, `anthropic`, or `mock`. |
| `LLM_MODEL` / `--model` | `gemini-3.5-flash-lite` | Model identifier (e.g., `gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gpt-4o-mini`, `claude-3-5-sonnet-20241022`). |
| `GEMINI_API_KEY` | None | API Key from Google AI Studio (required if provider is `gemini`). |
| `OPENAI_API_KEY` | None | API Key from OpenAI (required if provider is `openai`). |
| `ANTHROPIC_API_KEY` | None | API Key from Anthropic (required if provider is `anthropic`). |
| `--max-steps` | `15` | Upper bound on perception-reasoning-action loops. |
| `--vector-memory` / `USE_VECTOR_MEMORY` | `False` | Enable Chroma vector-store for semantic note retrieval (retrieves top-k relevant notes rather than sending all notes). |
| `--out` | `runs/run_<timestamp>` | Path to save `report.md` and `trace.jsonl`. |

---

## 📊 Sample Output & Trace Artifacts

Every run generates two persistent artifacts in `runs/<timestamp>/` (or your `--out` path):
1. **`report.md`**: Executive markdown report complete with architecture comparisons, pricing calculations, operational recommendations, and citation links.
2. **`trace.jsonl`**: Complete observability log with timestamped entries for:
   - Initial goal and plan decomposition
   - Every agent step (`step`, `thought`, `tool`, `args`, `observation`)
   - Quality Reviewer critiques and decisions (`ACCEPT` / `REJECT`)
   - Final report generation metrics

See the [examples/](examples/) directory for a full end-to-end sample run:
- [examples/report.md](examples/report.md)
- [examples/trace.jsonl](examples/trace.jsonl)

---

## 🛡 Guardrails & Resilience Mechanisms

1. **Duplicate Action Suppression**: Prevents tool loops if the agent repeatedly requests the same search query or URL.
2. **Tool Failure Containment**: Exceptions during network requests or web scraping are caught and returned as readable strings, enabling the LLM to formulate alternative queries.
3. **Structured JSON Validation & Auto-Recovery**: If an LLM returns malformed JSON or markdown-fenced text, the client extracts the JSON substring or re-prompts the model with specific parse diagnostics up to 3 times.
4. **Context Window Protection**: Web scraping responses are stripped of HTML boilerplate (`<nav>`, `<script>`, `<style>`) and truncated to a configurable character ceiling.
5. **Sandboxed File Access**: The `read_file` tool verifies paths against the workspace boundary to prevent directory traversal.

---

## 🛠 Troubleshooting

- **`429 RESOURCE_EXHAUSTED` / Rate Limits**: Gemini Free Tier accounts enforce strict requests-per-minute (RPM) limits. The agent automatically sleeps 12 seconds between Gemini turns and applies exponential backoff (up to 5 retries) when a `429` occurs. If you still hit daily quota limits, wait a minute, switch to `gemini-3.5-flash-lite`, or test offline with `--provider mock`.
- **`503 UNAVAILABLE` (High Demand)**: Google's preview/flagship models occasionally return `503` during traffic spikes. `LLMClient` automatically retries `500`/`502`/`503`/`504` responses with exponential backoff. Setting `LLM_MODEL=gemini-3.5-flash-lite` in `.env` provides the highest free-tier availability.
- **`GEMINI_API_KEY is not set`**: Ensure you copied `.env.example` to `.env` (without `.example`) and replaced `your_gemini_api_key_here` with your key from Google AI Studio.

---

## 🔮 Limitations & Future Work

- **Dynamic Search Filtering**: Currently queries DuckDuckGo; adding specialized technical search filters (e.g. GitHub API, ArXiv, StackOverflow) would enrich specialized code retrieval.
- **Parallel Subagent Branching**: The agent loop currently executes sequentially. Future versions could fan out sub-questions to parallel subagents and aggregate their findings.
- **Multimodal Page Parsing**: Pure HTML text extraction can overlook information presented in diagrams or benchmark charts. Adding vision-based page analysis would enhance report fidelity.

---

## 🤝 AI-Assisted Development Disclosure

In accordance with transparent engineering practices, AI-assisted development tools were utilized during the architecture planning, code drafting, and documentation phases of this project. All modules were custom-crafted and independently verified.
