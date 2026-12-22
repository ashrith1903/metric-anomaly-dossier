"""
LangGraph state definition for the investigation graph.

Annotated fields with operator.add accumulate across all nodes/rounds.
Plain fields are replaced by the last node that sets them.

Design note: claims and new_leads use accumulating reducers so each round's
findings append to — rather than overwrite — the investigation history.
human_review_queue and human_decisions are plain (replaced) because they
represent the current cycle's review state, not a history.
"""
from __future__ import annotations
from typing import TypedDict, Annotated, Literal
import operator


class AnomalyAlert(TypedDict):
    metric: str
    period: str        # e.g. "2024-03"
    period_idx: int    # index into dataset lists
    observed_value: float
    description: str


class InvestigationState(TypedDict):
    # ── Inputs ──────────────────────────────────────────────────────────────
    alert: AnomalyAlert
    dataset: dict[str, list[float]]
    analyst_notes: list[dict]
    max_rounds: int
    simulated_human_responses: dict[str, str] | None  # None = real interrupt(); {} = bypass with empty decisions

    # ── Investigation tracking ───────────────────────────────────────────────
    investigation_round: int
    investigation_targets: list[str]            # metrics being analyzed this round

    # ── Accumulated across all rounds (reducer prevents overwrites) ──────────
    claims: Annotated[list[dict], operator.add]
    new_leads: Annotated[list[str], operator.add]
    conflicts: Annotated[list[dict], operator.add]

    # ── Human review (current cycle only, replaced each time) ───────────────
    human_review_queue: list[dict]
    human_decisions: dict[str, str]            # claim_id -> decision

    # ── Output ──────────────────────────────────────────────────────────────
    dossier: dict | None
    status: Literal["initializing", "investigating", "human_review", "complete"]
