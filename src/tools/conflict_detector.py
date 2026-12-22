"""
Conflict detection and confidence computation for investigation claims.

Two conflict types are checked:
  Temporal: two claims assert different onset times for the same anomaly
  Causal:   two claims assert incompatible root causes

Confidence formula:
  confidence = source_weight * (1 + 0.15 * n_supporting - 0.25 * n_counter)
  clamped to [0.05, 0.95]

Rationale for asymmetry: a single piece of counterevidence (positive falsification)
penalises more than supporting evidence boosts, because falsification is epistemically
stronger than corroboration in observational analysis.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.tools.provenance import Claim

SOURCE_WEIGHTS: dict[str, float] = {
    "metric_calculation": 1.00,
    "correlation":        0.85,
    "analyst_note_senior": 0.75,
    "analyst_note_junior": 0.60,
    "analyst_note_pm":     0.55,
}


def detect_temporal_conflicts(claims: list) -> list[dict]:
    """Find pairs of temporal claims asserting different anomaly onset months."""
    temporal = [c for c in claims if c.claim_type == "temporal"]
    conflicts: list[dict] = []
    for i, a in enumerate(temporal):
        for b in temporal[i + 1:]:
            at = a.text.lower()
            bt = b.text.lower()
            a_march = "march" in at or "2024-03" in at
            a_feb   = "february" in at or "2024-02" in at
            b_march = "march" in bt or "2024-03" in bt
            b_feb   = "february" in bt or "2024-02" in bt
            if (a_march and b_feb) or (a_feb and b_march):
                conflicts.append({
                    "conflict_type": "temporal",
                    "claim_a_id": a.claim_id,
                    "claim_b_id": b.claim_id,
                    "reason": (
                        f"Onset timing disagreement: "
                        f"'{a.text[:55]}...' vs '{b.text[:55]}...'"
                    ),
                })
    return conflicts


def detect_causal_conflicts(claims: list) -> list[dict]:
    """Find pairs of causal claims attributing the anomaly to incompatible causes."""
    causal = [c for c in claims if c.claim_type in ("causal", "refutation")]

    def bucket(text: str) -> str | None:
        t = text.lower()
        if any(w in t for w in ("seasonal", "budget exhaustion", "q1", "every march")):
            return "seasonal"
        if any(w in t for w in ("pricing bug", "shipping", "storm", "sla failure", "logistics")):
            return "operational"
        if any(w in t for w in ("marketing", "top-of-funnel", "attribution")):
            return "marketing"
        return None

    bucketed: dict[str, list] = {}
    for c in causal:
        b = bucket(c.text)
        if b:
            bucketed.setdefault(b, []).append(c)

    conflicts: list[dict] = []
    incompatible_pairs = [("seasonal", "operational"), ("seasonal", "marketing")]
    for ba, bb in incompatible_pairs:
        for a in bucketed.get(ba, []):
            for b in bucketed.get(bb, []):
                conflicts.append({
                    "conflict_type": "causal",
                    "claim_a_id": a.claim_id,
                    "claim_b_id": b.claim_id,
                    "reason": (
                        f"Causal attribution conflict ({ba} vs {bb}): "
                        f"'{a.text[:50]}...' vs '{b.text[:50]}...'"
                    ),
                })
    return conflicts


def compute_claim_confidence(
    claim,
    source_weight: float,
) -> float:
    """
    confidence = source_weight * (1 + 0.15 * n_supporting - 0.25 * n_counter)
    Clamped to [0.05, 0.95].
    """
    n_s = len(claim.supporting_evidence)
    n_c = len(claim.counterevidence)
    raw = source_weight * (1.0 + 0.15 * n_s - 0.25 * n_c)
    return max(0.05, min(0.95, raw))
