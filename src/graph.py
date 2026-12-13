from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (
    MAX_SEARCH_RETRIES,
    MIN_POSTINGS_THRESHOLD,
    analyze_market_node,
    broaden_search_node,
    fetch_postings_node,
    human_clarification_node,
    intake_and_clarify_node,
    plan_search_node,
    write_brief_node,
)
from src.state import AgentState


def route_after_intake(state: AgentState) -> Literal["human_clarification", "plan_search"]:
    """Route to HITL interrupt if ambiguous, otherwise proceed straight to search planning."""
    if not state.get("is_clear", False):
        return "human_clarification"
    return "plan_search"


def route_after_fetch(state: AgentState) -> Literal["broaden_search", "analyze_market"]:
    """Retry with broadened query up to MAX_SEARCH_RETRIES if postings are below threshold."""
    collected_count = len(state.get("deduped_postings", []))
    current_retries = state.get("retry_count", 0)

    if collected_count < MIN_POSTINGS_THRESHOLD and current_retries < MAX_SEARCH_RETRIES:
        return "broaden_search"
    return "analyze_market"


def build_talent_scout_graph():
    """Compile the Talent Market Scout StateGraph with in-memory checkpointing."""
    workflow = StateGraph(AgentState)

    # Register all workflow nodes
    workflow.add_node("intake_and_clarify", intake_and_clarify_node)
    workflow.add_node("human_clarification", human_clarification_node)
    workflow.add_node("plan_search", plan_search_node)
    workflow.add_node("fetch_postings", fetch_postings_node)
    workflow.add_node("broaden_search", broaden_search_node)
    workflow.add_node("analyze_market", analyze_market_node)
    workflow.add_node("write_brief", write_brief_node)

    # Define graph edges and conditional routing
    workflow.add_edge(START, "intake_and_clarify")
    workflow.add_conditional_edges(
        "intake_and_clarify",
        route_after_intake,
        {
            "human_clarification": "human_clarification",
            "plan_search": "plan_search",
        },
    )
    workflow.add_edge("human_clarification", "plan_search")
    workflow.add_edge("plan_search", "fetch_postings")
    workflow.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "analyze_market": "analyze_market",
        },
    )
    workflow.add_edge("broaden_search", "fetch_postings")
    workflow.add_edge("analyze_market", "write_brief")
    workflow.add_edge("write_brief", END)

    memory_saver = MemorySaver()
    return workflow.compile(checkpointer=memory_saver)