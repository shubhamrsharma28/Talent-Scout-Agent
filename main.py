import json
import uuid
from pathlib import Path
from typing import Any, Dict

from langgraph.types import Command

from src.graph import build_talent_scout_graph

SAMPLES_DIR = Path("samples")
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def _save_outputs(prefix: str, state_result: Dict[str, Any]) -> None:
    """Save structured JSON (with clarifying Q&A metadata) and Markdown brief to samples/."""
    json_path = SAMPLES_DIR / f"{prefix}.json"
    md_path = SAMPLES_DIR / f"{prefix}.md"

    brief_json = state_result.get("market_brief_json") or {}
    brief_markdown = state_result.get("market_brief_markdown") or ""

    export_payload = {
        "request_metadata": {
            "raw_request": state_result.get("raw_request"),
            "resolved_role": state_result.get("role"),
            "resolved_location": state_result.get("location"),
            "seniority": state_result.get("seniority"),
            "work_mode": state_result.get("work_mode"),
            "currency": state_result.get("currency"),
            "clarifying_questions_asked": state_result.get("clarifying_questions", []),
            "user_clarification_answer": state_result.get("user_clarifications"),
            "total_postings_analyzed": len(state_result.get("deduped_postings", [])),
            "retries_used": state_result.get("retry_count", 0),
        },
        "market_brief": brief_json,
    }

    with open(json_path, "w", encoding="utf-8") as json_file:
        json.dump(export_payload, json_file, indent=2, ensure_ascii=False)

    with open(md_path, "w", encoding="utf-8") as md_file:
        md_file.write(brief_markdown)

    print(f"\n[Saved] JSON Brief     -> {json_path}")
    print(f"[Saved] Markdown Brief -> {md_path}")


def run_scout(raw_request: str, output_prefix: str = "latest_market_brief") -> Dict[str, Any]:
    """Execute the Talent Market Scout workflow, handling any HITL interrupts."""
    graph = build_talent_scout_graph()
    thread_config = {"configurable": {"thread_id": f"scout-{uuid.uuid4().hex[:8]}"}}

    initial_state: Dict[str, Any] = {
        "raw_request": raw_request,
        "role": "",
        "location": "",
        "seniority": None,
        "work_mode": None,
        "currency": "",
        "country_code": "in",
        "is_clear": False,
        "clarifying_questions": [],
        "user_clarifications": None,
        "search_plan": None,
        "raw_postings": [],
        "deduped_postings": [],
        "retry_count": 0,
        "search_notes": [],
        "batch_summaries": [],
        "market_analysis": None,
        "market_brief_json": None,
        "market_brief_markdown": None,
    }

    print(f"\n=== Starting Talent Market Scout for: '{raw_request}' ===")
    result = graph.invoke(initial_state, config=thread_config)

    # Pause loop: resume from checkpointer whenever interrupt() triggers
    while "__interrupt__" in result and result["__interrupt__"]:
        interrupt_payload = result["__interrupt__"][0].value
        print(f"\n[Clarification Needed] {interrupt_payload.get('message', '')}")
        questions = interrupt_payload.get("questions", [])
        for idx, question in enumerate(questions, start=1):
            print(f"  {idx}. {question}")

        user_answer = input("\nYour clarification answer: ").strip()
        if not user_answer:
            user_answer = "Mid-level Software Engineer in Austin, Texas, full-time."

        result = graph.invoke(Command(resume=user_answer), config=thread_config)

    brief_md = result.get("market_brief_markdown") or ""

    print("\n" + "=" * 60)
    print(brief_md)
    print("=" * 60)

    _save_outputs(output_prefix, result)
    return result


if __name__ == "__main__":
    print("Talent Market Scout Agent (CLI)")
    print("Examples:")
    print("  1) Clear request     -> Data Analyst, Bangalore")
    print("  2) Ambiguous request -> Engineer, Texas\n")

    user_query = input("Enter hiring request (role, location, optional details): ").strip()
    if not user_query:
        user_query = "Data Analyst, Bangalore"

    slug = (
        user_query.lower()
        .replace(",", "")
        .replace(" ", "_")[:35]
        .strip("_")
    )
    run_scout(user_query, output_prefix=slug or "market_brief")