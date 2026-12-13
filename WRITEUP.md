# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture: Graph & Typed State Design

The agent is implemented as an explicit 7-node LangGraph `StateGraph` backed by a `TypedDict` state schema (`AgentState` in `src/state.py`) and Pydantic structured output models (`ClarificationCheck`, `SearchPlan`, `MarketBrief`).

- **Why `TypedDict` + Pydantic together?** `AgentState` acts as a transparent shared blackboard across nodes—tracking intake fields (`role`, `location`, `seniority`, `work_mode`, `currency`, `country_code`), HITL state (`is_clear`, `clarifying_questions`, `user_clarifications`), search execution (`search_plan`, `deduped_postings`, `retry_count`, `search_notes`), and final artifacts (`market_brief_json`, `market_brief_markdown`). Pydantic models enforce strict schema validation at LLM boundaries so downstream nodes never fail on malformed JSON or invalid enum values.
- **Hybrid Deterministic + LLM Execution:** Rather than letting the LLM compute compensation statistics, `_compute_compensation_and_employers()` calculates exact medians, interquartile ranges (middle 50%), salary disclosure rates, and top employers in Python. Gemini handles semantic tasks: ambiguity detection, tool invocation via `bind_tools([search_adzuna_jobs])`, batched skill deduplication (merging variants such as `SQL / PL-SQL`), and narrative synthesis.
- **Two Explicit Conditional Edges:** `route_after_intake` decides whether to pause for human clarification or proceed directly to planning; `route_after_fetch` triggers `broaden_search` up to a hard cap of `MAX_SEARCH_RETRIES = 2` whenever fewer than 10 deduplicated postings are found.

## 2. Human-in-the-Loop (HITL) Pause & Resume

When `intake_and_clarify_node` detects an underspecified role or broad geography (such as `"Engineer, Texas"`), it sets `is_clear = False` and generates 1–3 targeted questions. The conditional edge routes execution into `human_clarification_node`, which invokes LangGraph's native `interrupt()` primitive.

- **How State Persists & Resumes:** Compiling the graph with `MemorySaver` checkpoints the entire `AgentState` at the exact interruption point under a unique `thread_id`. In `main.py`, the CLI detects `__interrupt__`, displays the clarifying questions to the Customer Success Manager, and resumes execution via `graph.invoke(Command(resume=user_answer), config=thread_config)`. The node merges the user's reply into `normalized_role` and `normalized_location` (falling back to sensible industry defaults if the user's answer remains vague) and logs the Q&A pair in `run_notes` for auditability.

## 3. Failure Modes & Honest Limitations

1. **Adzuna Description Truncation:** Adzuna's search API returns truncated description snippets rather than full job descriptions. Technical skills listed near the bottom of lengthy postings may be missed, slightly understating true skill prevalence.
2. **Regional Salary Disclosure Skew:** In markets like India (`Data Analyst, Bangalore`), only ~10% of listings disclose salary, whereas US markets (`Austin, Texas`) often disclose 80–100%. Although confidence tags (`High` / `Medium` / `Low`) and disclosure percentages warn the user, small disclosed samples can still be skewed by outlier senior roles.
3. **Keyword-Based Broadening:** On retries, `broaden_search_node` relaxes date windows (`30 → 90` days) and drops city-level filters to search country-wide. For very niche titles, simple token truncation can occasionally pull adjacent roles that require careful review.
4. **In-Memory Checkpointer Volatility:** `MemorySaver` loses paused thread states if the Python process exits before `Command(resume=...)` is called.

## 4. What's Next (With More Time)

- **Minimal Web UI (`Streamlit`):** Wrap `build_talent_scout_graph()` in a clean Streamlit interface that renders `interrupt()` questions as interactive form inputs and displays the Market Brief with downloadable JSON/Markdown buttons.
- **Parallel Batch Map-Reduce (`Send` API):** Replace sequential batch loops in `analyze_market_node` with LangGraph's `Send` API to analyze batches concurrently when >200 postings are fetched.
- **Persistent Checkpointing & User Preferences:** Upgrade `MemorySaver` to `SqliteSaver` and add a `LangGraph Store` to remember CSM preferences (default currency, preferred confidence thresholds) across runs.