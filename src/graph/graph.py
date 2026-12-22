"""
Builds the compiled LangGraph investigation graph.

Topology:
  initialize → analyze_metrics → analyze_notes → detect_conflicts
                    ↑                                     │
                    └──── continue_investigation ─────────┤ (bounded loop)
                                                          ├─→ human_review → synthesize_dossier
                                                          └─→ synthesize ──→ synthesize_dossier → END

The loop terminates when:
  - no new metric leads remain (new_leads exhausted), OR
  - investigation_round >= max_rounds

Human review uses langgraph.types.interrupt() inside human_review_node.
In demo mode, simulated_human_responses bypasses the interrupt so the graph
runs to completion in a single graph.invoke() call.
"""
from __future__ import annotations
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.graph.state import InvestigationState
from src.graph.nodes import (
    initialize_node,
    analyze_metrics_node,
    analyze_notes_node,
    detect_conflicts_node,
    human_review_node,
    synthesize_dossier_node,
)
from src.graph.edges import route_after_conflicts


def build_graph():
    """
    Returns a compiled InvestigationState graph with MemorySaver checkpointer.
    The checkpointer is required for interrupt() to persist state across
    the pause/resume boundary.
    """
    workflow = StateGraph(InvestigationState)

    workflow.add_node("initialize", initialize_node)
    workflow.add_node("analyze_metrics", analyze_metrics_node)
    workflow.add_node("analyze_notes", analyze_notes_node)
    workflow.add_node("detect_conflicts", detect_conflicts_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("synthesize_dossier", synthesize_dossier_node)

    workflow.set_entry_point("initialize")
    workflow.add_edge("initialize", "analyze_metrics")
    workflow.add_edge("analyze_metrics", "analyze_notes")
    workflow.add_edge("analyze_notes", "detect_conflicts")
    workflow.add_conditional_edges(
        "detect_conflicts",
        route_after_conflicts,
        {
            "human_review": "human_review",
            "continue_investigation": "analyze_metrics",
            "synthesize": "synthesize_dossier",
        },
    )
    workflow.add_edge("human_review", "synthesize_dossier")
    workflow.add_edge("synthesize_dossier", END)

    return workflow.compile(checkpointer=MemorySaver())
