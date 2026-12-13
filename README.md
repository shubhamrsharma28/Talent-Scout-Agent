# Talent Market Scout Agent

A human-in-the-loop (HITL) AI Agent built with **LangGraph**, **LangChain**, **Google Gemini**, and the **Adzuna Jobs API**. It converts a hiring request into an evidence-backed talent market brief containing demand volume, compensation benchmarks, deduplicated skill demand, hiring outlook, and actionable job description recommendations.

---

## Key Features

- **Explicit LangGraph `StateGraph`:** Typed state (`AgentState`) passing structured context across 7 nodes and 2 conditional routing edges.
- **Human-in-the-Loop Clarification (`interrupt` / `Command(resume=...)`):** Detects ambiguous role or location inputs (e.g., `"Engineer, Texas"`), pauses execution via `MemorySaver` checkpointing, asks 1–3 targeted questions, and resumes on the same thread.
- **Model-Driven Tool Calling:** Exposes the Adzuna Jobs API as a LangChain `@tool` (`search_adzuna_jobs`) bound to Gemini via `bind_tools()`, with local JSON caching (`data/cache/`) to conserve API quota.
- **Bounded Search Broadening:** Automatically retries up to 2 times (expanding title variants, date range up to 90 days, or geographic scope) when fewer than 10 deduplicated postings are returned.
- **Hallucination-Free Compensation Math:** Computes median annual salary, middle 50% (IQR), disclosure rate, and top hiring employers deterministically in Python while normalizing hourly rates (`< 500`) to annual equivalents (`× 2,080`).
- **Batched Analysis & Structured Briefs:** Processes large result sets (>200 postings) in batches of 100 and outputs Pydantic-validated JSON alongside client-ready Markdown.

---

## Architecture Flow

```text
[START]
   │
   ▼
[intake_and_clarify] ──(is_clear=False)──► [human_clarification] (interrupt -> Command(resume=...))
   │                                              │
   └──────────────(is_clear=True)◄────────────────┘
                         │
                         ▼
                  [plan_search]
                         │
                         ▼
                 [fetch_postings] ◄────────────────────┐
                         │                             │
             (<10 postings & retries < 2)              │
                         ├─── Yes ───► [broaden_search]┘
                         │
                        No (or retries exhausted)
                         ▼
                 [analyze_market] (Python stats + batched LLM synthesis)
                         │
                         ▼
                   [write_brief] (Pydantic MarketBrief -> JSON + Markdown)
                         │
                         ▼
                       [END]
```
                    
## Project Structure

```text
Talent-Scout-Agent/
├── main.py                 # CLI entrypoint with HITL interrupt/resume loop
├── src/
│   ├── state.py            # TypedDict AgentState & Pydantic structured schemas
│   ├── tools.py            # Adzuna @tool API integration with caching & error handling
│   ├── nodes.py            # LangGraph nodes for intake, HITL, search, analysis & brief
│   └── graph.py            # StateGraph assembly, conditional edges & MemorySaver
├── samples/                # Sample JSON and Markdown briefs from real runs
│   ├── data_analyst_bangalore.json
│   ├── data_analyst_bangalore.md
│   ├── engineer_texas.json
│   └── engineer_texas.md
├── .env.example            # Required environment variable template
├── requirements.txt        # Python dependencies
├── WRITEUP.md              # One-page architecture and design write-up
└── README.md               # Setup and architecture documentation
```

## Setup & Installation
**Clone the repository:**
```bash
git clone https://github.com/shubhamrsharma28/Talent-Scout-Agent.git
cd Talent-Scout-Agent
```

**Create and activate a virtual environment:**
```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Configure environment variables:**
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```

```env
GOOGLE_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
```

## How to Run

Execute the interactive CLI runner:
```bash
python main.py
```

- **Clear request example:** `Data Analyst, Bangalore` (skips clarification and generates `samples/data_analyst_bangalore.json` and `.md`).
- **Ambiguous request example:** `Engineer, Texas` (pauses to ask clarifying questions, resumes upon input, and generates `samples/engineer_texas.json` and `.md`).

## Known Limitations

- **Snippet-Length Descriptions:** Adzuna's search endpoint returns truncated job description snippets (~450–500 characters) rather than full job pages, which can undercount niche secondary skills mentioned lower in postings.
- **Salary Disclosure Variance:** Pay disclosure varies sharply by region (e.g., 10% in Bangalore vs. 100% in Austin). Low-disclosure markets yield lower-confidence compensation ranges.
- **Single-Page Fetch Cap:** Each search variant fetches up to 50 results (`results_per_page=50`) to balance latency and free-tier API quota limits rather than paginating across thousands of listings.
- **In-Memory Checkpointing:** `MemorySaver` stores thread state in RAM; production deployments should swap in `SqliteSaver` or `PostgresSaver` for persistent multi-session recovery.