import os
import statistics
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt

from src.state import (
    AgentState,
    ClarificationCheck,
    MarketBrief,
    SearchPlan,
)
from src.tools import search_adzuna_jobs

load_dotenv()

MIN_POSTINGS_THRESHOLD = 10
MAX_SEARCH_RETRIES = 2
BATCH_SIZE = 100


def _get_llm(temperature: float = 0.1) -> ChatGoogleGenerativeAI:
    """Initialize Gemini model with free-tier friendly defaults."""
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
    )


# =====================================================================
# NODE 1: INTAKE & AMBIGUITY DETECTION
# =====================================================================

def intake_and_clarify_node(state: AgentState) -> Dict[str, Any]:
    """Parse the raw hiring request and decide if clarification is needed."""
    llm = _get_llm(temperature=0.0)
    structured_checker = llm.with_structured_output(ClarificationCheck).with_retry(stop_after_attempt=2)

    raw_request = state.get("raw_request", "")
    user_clarifications = state.get("user_clarifications")

    prompt = f"""
    Analyze this hiring request for a Talent Market Scout Agent:
    Raw Request: "{raw_request}"
    Existing Role: "{state.get('role', '')}"
    Existing Location: "{state.get('location', '')}"
    Seniority: "{state.get('seniority') or 'Not specified'}"
    Work Mode: "{state.get('work_mode') or 'Not specified'}"
    User Clarifications Already Provided: "{user_clarifications or 'None'}"

    Rules:
    1. If User Clarifications Already Provided is NOT 'None', set is_clear=True and incorporate the user's answers into normalized_role and normalized_location.
    2. Otherwise, check if the role OR location is overly broad/ambiguous:
       - Example ambiguous: "Engineer, Texas" -> "Engineer" could be Software, Mechanical, Civil, or Electrical; "Texas" is a huge state vs a specific city like Austin/Dallas. Set is_clear=False and ask 1 to 3 concise, targeted questions.
       - Example clear: "Data Analyst, Bangalore" or "Senior Python Developer, London" -> Set is_clear=True and leave questions empty.
    3. Extract optional `seniority` (e.g., Junior, Mid-level, Senior) and `work_mode` (Remote, Hybrid, On-site) if stated in the request.
    4. Infer the 2-letter Adzuna country_code ('in', 'us', 'gb', 'ca', 'au', 'de', 'sg') and 3-letter currency ('INR', 'USD', 'GBP', etc.).
    """

    result: ClarificationCheck = structured_checker.invoke(prompt)

    return {
        "role": result.normalized_role,
        "location": result.normalized_location,
        "seniority": result.seniority or state.get("seniority"),
        "work_mode": result.work_mode or state.get("work_mode"),
        "country_code": result.country_code.lower(),
        "currency": state.get("currency") or result.currency.upper(),
        "is_clear": result.is_clear,
        "clarifying_questions": result.questions[:3],
    }


# =====================================================================
# NODE 2: HUMAN-IN-THE-LOOP INTERRUPT
# =====================================================================

def human_clarification_node(state: AgentState) -> Dict[str, Any]:
    """Pause graph execution using interrupt() and wait for user answers."""
    questions = state.get("clarifying_questions", [])
    user_reply = interrupt(
        {
            "message": "Your hiring request needs brief clarification before searching.",
            "questions": questions,
        }
    )

    llm = _get_llm(temperature=0.0)
    structured_checker = llm.with_structured_output(ClarificationCheck).with_retry(stop_after_attempt=2)

    resolution_prompt = f"""
    Original Request: "{state.get('raw_request', '')}"
    Questions Asked: {questions}
    User's Answers: "{user_reply}"

    Combine the original request with the user's answers into a clean normalized_role, normalized_location, seniority, work_mode, country_code, and currency.
    If the user's answer is still vague or non-committal, choose the most standard industry default (for example, 'Software Engineer' for generic 'Engineer', or the largest tech hub in the stated region) so the search can proceed cleanly. Always set is_clear=True.
    """
    resolved: ClarificationCheck = structured_checker.invoke(resolution_prompt)

    notes = list(state.get("search_notes", []))
    notes.append(f"Clarification Q&A -> Questions: {questions} | Answers: {user_reply}")

    return {
        "role": resolved.normalized_role,
        "location": resolved.normalized_location,
        "seniority": resolved.seniority or state.get("seniority"),
        "work_mode": resolved.work_mode or state.get("work_mode"),
        "country_code": resolved.country_code.lower(),
        "currency": state.get("currency") or resolved.currency.upper(),
        "user_clarifications": str(user_reply),
        "is_clear": True,
        "search_notes": notes,
    }


# =====================================================================
# NODE 3: PLAN THE SEARCH
# =====================================================================

def plan_search_node(state: AgentState) -> Dict[str, Any]:
    """Generate a structured search plan with title variants and date window."""
    llm = _get_llm(temperature=0.1)
    planner = llm.with_structured_output(SearchPlan)

    retry_count = state.get("retry_count", 0)
    seniority = state.get("seniority") or ""
    work_mode = state.get("work_mode") or ""

    prompt = f"""
    Create a job search plan for Adzuna API:
    - Role: {state['role']}
    - Location: {state['location']}
    - Country Code: {state['country_code']}
    - Seniority: {seniority}
    - Work Mode: {work_mode}
    - Retry Attempt: {retry_count} (0 = initial narrow search, 1+ = broader search)

    Guidelines:
    - Provide 2 closely related job title variants (keep them clean and realistic for job boards).
    - Set max_days_old to 30 on retry 0, or 60-90 if retry_count > 0.
    - Set target_postings to 30.
    """
    plan: SearchPlan = planner.invoke(prompt)

    return {
        "search_plan": plan.model_dump(),
        "retry_count": retry_count,
    }


# =====================================================================
# NODE 4: FETCH & DEDUPLICATE POSTINGS (WITH MODEL TOOL CALLING)
# =====================================================================

def fetch_postings_node(state: AgentState) -> Dict[str, Any]:
    """Bind search_adzuna_jobs tool to Gemini so the model executes tool calls."""
    llm = _get_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools([search_adzuna_jobs])

    plan = state.get("search_plan") or {}
    variants: List[str] = plan.get("title_variants") or [state["role"]]
    location = plan.get("location") or state["location"]
    country_code = plan.get("country_code") or state["country_code"]
    max_days_old = plan.get("max_days_old", 30)

    # Cap at 2 title variants per pass to conserve Adzuna API quota
    selected_variants = variants[:2]

    tool_prompt = f"""
    Call the `search_adzuna_jobs` tool to gather job postings for this search plan:
    - Title variants to search: {selected_variants}
    - Location: "{location}"
    - Country code: "{country_code}"
    - Max days old: {max_days_old}
    - Results per page: 50

    Invoke `search_adzuna_jobs` once for each title variant in the list.
    """

    ai_message = llm_with_tools.invoke([HumanMessage(content=tool_prompt)])

    existing_postings = list(state.get("deduped_postings", []))
    seen_keys = {
        (p.get("job_id") or f"{p.get('title', '').lower()}|{p.get('company', '').lower()}")
        for p in existing_postings
    }

    notes = list(state.get("search_notes", []))
    newly_added = 0

    tool_calls = getattr(ai_message, "tool_calls", []) or []

    # Fallback direct invocation if the model emits no tool call on a rare turn
    if not tool_calls:
        tool_calls = [
            {
                "name": "search_adzuna_jobs",
                "args": {
                    "role_query": variant,
                    "location": location,
                    "country_code": country_code,
                    "max_days_old": max_days_old,
                    "results_per_page": 50,
                },
            }
            for variant in selected_variants
        ]

    for call in tool_calls:
        if call["name"] == "search_adzuna_jobs":
            tool_output = search_adzuna_jobs.invoke(call["args"])
            status = tool_output.get("status")
            query_used = call["args"].get("role_query", "")

            if status != "success":
                notes.append(
                    f"API warning for '{query_used}' in '{location}': {tool_output.get('error_message')}"
                )
                continue

            postings = tool_output.get("postings", [])
            source_tag = tool_output.get("source", "api")
            notes.append(
                f"Fetched {len(postings)} postings for '{query_used}' in '{location}' ({source_tag})."
            )

            for job in postings:
                dedupe_key = job.get("job_id") or f"{job.get('title', '').lower()}|{job.get('company', '').lower()}"
                if dedupe_key not in seen_keys:
                    seen_keys.add(dedupe_key)
                    existing_postings.append(job)
                    newly_added += 1

    notes.append(f"Deduplicated total postings after pass: {len(existing_postings)} (+{newly_added} unique).")

    return {
        "deduped_postings": existing_postings,
        "search_notes": notes,
    }


# =====================================================================
# NODE 5: BROADEN SEARCH (AT MOST 2 RETRIES)
# =====================================================================

def broaden_search_node(state: AgentState) -> Dict[str, Any]:
    """Relax title/location/date constraints when too few postings are found."""
    next_retry = state.get("retry_count", 0) + 1
    current_plan = dict(state.get("search_plan") or {})
    notes = list(state.get("search_notes", []))

    # Broaden date range and generalize role/location on retries
    current_plan["max_days_old"] = 90
    base_role = state["role"].split()[-1] if len(state["role"].split()) > 2 else state["role"]

    if next_retry == 1:
        current_plan["title_variants"] = [state["role"], base_role]
        notes.append(f"Retry {next_retry}: Broadened title variants to {current_plan['title_variants']} and date window to 90 days.")
    else:
        # On second retry, broaden location to country/wider region if city was too narrow
        current_plan["title_variants"] = [base_role]
        current_plan["location"] = ""
        notes.append(f"Retry {next_retry}: Broadened search across wider region ('{state['country_code'].upper()}') for '{base_role}'.")

    return {
        "retry_count": next_retry,
        "search_plan": current_plan,
        "search_notes": notes,
    }


# =====================================================================
# NODE 6: MARKET ANALYSIS (PYTHON MATH + BATCHED LLM SYNTHESIS)
# =====================================================================

def _compute_compensation_and_employers(postings: List[Dict[str, Any]], currency: str) -> Dict[str, Any]:
    """Compute accurate, hallucination-free stats on compensation and employers."""
    total = len(postings)
    employer_counts: Dict[str, int] = {}
    annual_salaries: List[float] = []
    disclosed_count = 0

    for job in postings:
        company = job.get("company") or "Unknown Employer"
        if company.lower() != "unknown employer":
            employer_counts[company] = employer_counts.get(company, 0) + 1

        s_min = job.get("salary_min")
        s_max = job.get("salary_max")
        numeric_vals = [float(v) for v in (s_min, s_max) if v is not None and float(v) > 0]

        if numeric_vals:
            disclosed_count += 1
            midpoint = sum(numeric_vals) / len(numeric_vals)
            # Normalize obvious hourly rates (< 500) to annual (2,080 hours/year)
            if midpoint < 500:
                midpoint *= 2080
            annual_salaries.append(midpoint)

    top_employers = sorted(employer_counts.items(), key=lambda x: x[1], reverse=True)[:8]
    disclosure_pct = round((disclosed_count / total) * 100, 1) if total > 0 else 0.0

    salary_stats: Dict[str, Any] = {
        "currency": currency,
        "period": "annual",
        "disclosed_postings": disclosed_count,
        "disclosure_percentage": disclosure_pct,
    }

    if annual_salaries:
        annual_salaries.sort()
        n = len(annual_salaries)
        median_val = statistics.median(annual_salaries)
        q1_val = annual_salaries[n // 4]
        q3_val = annual_salaries[(3 * n) // 4]
        salary_stats.update(
            {
                "min_annual": round(annual_salaries[0], 2),
                "max_annual": round(annual_salaries[-1], 2),
                "median_annual": round(median_val, 2),
                "middle_50_low": round(q1_val, 2),
                "middle_50_high": round(q3_val, 2),
            }
        )
    else:
        salary_stats["note"] = "No numeric salary data disclosed in collected postings."

    return {
        "total_postings_analyzed": total,
        "top_employers": [{"company": c, "openings": cnt} for c, cnt in top_employers],
        "compensation": salary_stats,
    }


def analyze_market_node(state: AgentState) -> Dict[str, Any]:
    """Analyze postings across Demand, Compensation, and Skills (batched if >200)."""
    postings = state.get("deduped_postings", [])
    currency = state.get("currency", "INR")
    quant_metrics = _compute_compensation_and_employers(postings, currency)

    if not postings:
        return {
            "batch_summaries": [],
            "market_analysis": {
                **quant_metrics,
                "skills_analysis": "No postings available to extract skills.",
                "recency_summary": "0 recent postings found.",
            },
        }

    llm = _get_llm(temperature=0.1)
    batches = [postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]
    batch_summaries: List[Dict[str, Any]] = []

    for idx, batch in enumerate(batches, start=1):
        compact_records = [
            {
                "title": j.get("title"),
                "company": j.get("company"),
                "created_at": j.get("created_at"),
                "description_snippet": (j.get("description") or "")[:450],
            }
            for j in batch
        ]

        batch_prompt = f"""
        Analyze batch {idx}/{len(batches)} ({len(batch)} job postings) for "{state['role']}" in "{state['location']}".
        Extract:
        1. Top technical and domain skills requested (count each skill AT MOST ONCE per posting; merge spelling variants like Postgres/PostgreSQL, JS/JavaScript, ML/Machine Learning). Give approximate counts in this batch.
        2. Recency observation based on `created_at` timestamps.
        3. Seniority or domain patterns visible in titles/descriptions.

        Postings JSON:
        {compact_records}
        """
        response = llm.invoke([SystemMessage(content="You are a precise labour-market analyst."), HumanMessage(content=batch_prompt)])
        batch_summaries.append({"batch_number": idx, "count": len(batch), "analysis": response.content})

    # Merge batch summaries if multiple batches were processed
    if len(batch_summaries) == 1:
        merged_qualitative = batch_summaries[0]["analysis"]
    else:
        merge_prompt = f"""
        Merge these {len(batch_summaries)} batch analyses into one unified summary of:
        1. Top skills across all {len(postings)} postings (merged counts, canonical skill names).
        2. Overall posting recency and hiring momentum.
        Batch outputs:
        {batch_summaries}
        """
        merged_qualitative = llm.invoke([HumanMessage(content=merge_prompt)]).content

    return {
        "batch_summaries": batch_summaries,
        "market_analysis": {
            **quant_metrics,
            "qualitative_skills_and_recency": merged_qualitative,
        },
    }


# =====================================================================
# NODE 7: GENERATE STRUCTURED MARKET BRIEF (JSON + MARKDOWN)
# =====================================================================

def _render_markdown(brief: MarketBrief, role: str, location: str) -> str:
    """Format the validated Pydantic MarketBrief into clean, client-ready Markdown."""
    lines = [
        f"# Talent Market Brief: {role} ({location})",
        "",
        "## 1. Executive Summary",
        brief.summary,
        "",
        "## 2. Hiring Outlook",
        f"**Status:** `{brief.hiring_outlook}` — {brief.hiring_outlook_reason}",
        "",
        "## 3. Key Market Insights",
    ]

    for item in brief.insights:
        lines.append(
            f"- **[{item.confidence} Confidence | {item.supporting_postings_count} postings]** {item.finding}"
        )

    rec = brief.recommendations
    skills_str = ", ".join(rec.top_skills_to_lead_with) if rec.top_skills_to_lead_with else "N/A"
    lines.extend(
        [
            "",
            "## 4. Recommendations for Job Description",
            f"- **Suggested Job Title:** {rec.suggested_job_title}",
            f"- **Recommended Salary Band:** {rec.salary_band}",
            f"- **Top Skills to Lead With:** {skills_str}",
            "",
            "## 5. Run Notes & Methodology",
        ]
    )

    for note in brief.run_notes:
        lines.append(f"- {note}")

    return "\n".join(lines)


def write_brief_node(state: AgentState) -> Dict[str, Any]:
    """Produce final Pydantic-validated JSON brief and readable Markdown report."""
    llm = _get_llm(temperature=0.1)
    brief_generator = llm.with_structured_output(MarketBrief)

    analysis = state.get("market_analysis") or {}
    search_notes = state.get("search_notes") or []
    total_postings = len(state.get("deduped_postings", []))

    prompt = f"""
    Generate an evidence-backed Talent Market Brief for a Customer Success Manager advising a client.

    Role: {state['role']}
    Location: {state['location']}
    Currency: {state['currency']}
    Total Deduplicated Postings Collected: {total_postings}
    Search Retries Used: {state.get('retry_count', 0)} of {MAX_SEARCH_RETRIES}

    Computed Quantitative & Qualitative Analysis:
    {analysis}

    Execution & Search Log:
    {search_notes}

    Strict Rules:
    1. Every number in Summary, Insights, and Recommendations MUST trace back to the analysis data above. Never invent salary numbers if disclosed_postings == 0.
    2. Confidence tags on Insights:
       - 'High': >= 15 supporting postings with consistent evidence.
       - 'Medium': 5 to 14 supporting postings or partial salary disclosure.
       - 'Low': < 5 postings or thin evidence.
    3. Hiring outlook MUST be exactly one of: 'Favourable', 'Competitive', or 'Hard to fill', accompanied by a crisp one-line reason.
    4. In `run_notes`, explicitly document: any clarifying questions asked & user answers received, total postings analysed, whether search broadening retries occurred, and any salary/currency assumptions.
    """

    brief_obj: MarketBrief = brief_generator.invoke(prompt)
    brief_dict = brief_obj.model_dump()
    brief_md = _render_markdown(brief_obj, state["role"], state["location"])

    return {
        "market_brief_json": brief_dict,
        "market_brief_markdown": brief_md,
    }