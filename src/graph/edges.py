"""
Routing logic for the investigation graph.

After detect_conflicts, the graph decides:
  1. human_review       — uncertain claims exist and haven't been reviewed yet
  2. continue_investigation — new metric leads exist and rounds remain
  3. synthesize         — nothing more to investigate, or max rounds reached
"""
from __future__ import annotations


def route_after_conflicts(state: dict) -> str:
    queue = state.get("human_review_queue", [])
    decisions = state.get("human_decisions", {})
    new_leads = state.get("new_leads", [])
    targets = state.get("investigation_targets", [])
    current_round = state.get("investigation_round", 0)
    max_rounds = state.get("max_rounds", 2)

    # Gather all available evidence before triggering review.
    # Continue investigating if unexplored leads exist within round budget.
    unexplored = [lead for lead in new_leads if lead not in targets]
    if unexplored and current_round < max_rounds:
        return "continue_investigation"

    # All evidence gathered — now route to human review if needed.
    unreviewed = [c for c in queue if c["claim_id"] not in decisions]
    if unreviewed:
        return "human_review"

    return "synthesize"
