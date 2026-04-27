# 🤖 Multi-Agent Research Assistant

A multi-agent research pipeline built with **LangGraph**. Given a query, specialized agents collaborate to search the web, verify facts, and produce a structured report.

---

## Architecture

```
User Query
    │
    ▼
[Supervisor]  ←──────────────────────┐
    │                                 │
    ├──► [Search Agent]               │
    │    Uses Tavily to search web    │
    │                                 │
    ├──► [Fact-Check Agent]           │
    │    Validates & extracts facts   │
    │                                 │
    └──► [Writer Agent] ──────────────┘
         Composes final report
```

**Key LangGraph concepts used:**
- `StateGraph` with a shared typed state
- Conditional routing via `add_conditional_edges`
- Supervisor pattern for agent orchestration
- `MemorySaver` for checkpointing / conversation memory
- Tool use (Tavily web search)

---

## Project Structure

```
research-agent/
├── graph/
│   ├── state.py       # Shared state TypedDict
│   ├── tools.py       # Search and other tools
│   ├── agents.py      # All agent node functions
│   └── graph.py       # Graph assembly and routing
├── api/
│   └── main.py        # FastAPI REST endpoint
├── run.py             # CLI for quick testing
├── requirements.txt
└── .env.example
```

---

## Setup

```bash
# 1. Clone and install
git clone https://github.com/yourusername/research-agent.git
cd research-agent
pip install -r requirements.txt

# 2. Set up API keys
cp .env.example .env
# Edit .env with your OPENAI_API_KEY and TAVILY_API_KEY

# 3. Run via CLI
python run.py "How does CRISPR gene editing work?"

# 4. Or run via API
uvicorn api.main:app --reload
# Then POST to http://localhost:8000/research
```

---

## API Usage

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "Latest developments in fusion energy"}'
```

Response:
```json
{
  "thread_id": "abc-123",
  "query": "Latest developments in fusion energy",
  "report": "## Fusion Energy Research\n...",
  "verified_facts": ["NIF achieved ignition in 2022", "..."],
  "errors": []
}
```

---

## API Keys

- **OpenAI**: https://platform.openai.com/api-keys
- **Tavily** (free tier available): https://app.tavily.com
