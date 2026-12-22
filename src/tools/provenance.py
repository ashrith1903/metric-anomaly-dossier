"""
Claim and evidence provenance model.
Every assertion the graph makes is a Claim with:
  - a source node and source type
  - supporting evidence references (data points that back it up)
  - counterevidence references (data points that oppose it)
  - a computed confidence score
  - a flag and decision if human review was needed

ProvenanceTracker accumulates claims and finds conflicts between them.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvidenceRef:
    source_type: str   # "metric_calculation" | "analyst_note" | "correlation"
    source_id: str     # e.g. "stats:revenue:z_score" or "N1:N1-C1"
    value: Any
    description: str


@dataclass
class Claim:
    claim_id: str
    text: str
    claim_type: str    # "anomaly_detected"|"causal"|"temporal"|"correlational"|"refutation"
    source_node: str
    confidence: float  # 0.0–1.0, computed by conflict_detector
    supporting_evidence: list[EvidenceRef] = field(default_factory=list)
    counterevidence: list[EvidenceRef] = field(default_factory=list)
    requires_human_review: bool = False
    human_decision: str | None = None   # "confirmed"|"rejected"|"needs_more_data"
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "claim_type": self.claim_type,
            "source_node": self.source_node,
            "confidence": round(self.confidence, 3),
            "n_supporting": len(self.supporting_evidence),
            "n_counter": len(self.counterevidence),
            "requires_human_review": self.requires_human_review,
            "human_decision": self.human_decision,
            "tags": self.tags,
            "supporting_evidence": [
                {"source_id": e.source_id, "description": e.description}
                for e in self.supporting_evidence
            ],
            "counterevidence": [
                {"source_id": e.source_id, "description": e.description}
                for e in self.counterevidence
            ],
        }


class ProvenanceTracker:
    """Accumulates claims and surfaces logical conflicts."""

    def __init__(self) -> None:
        self._claims: dict[str, Claim] = {}

    def add_claim(self, claim: Claim) -> None:
        self._claims[claim.claim_id] = claim

    def get_claim(self, claim_id: str) -> Claim | None:
        return self._claims.get(claim_id)

    def add_counterevidence(self, claim_id: str, evidence: EvidenceRef) -> None:
        if claim_id in self._claims:
            self._claims[claim_id].counterevidence.append(evidence)

    def get_conflicts(self) -> list[tuple[Claim, Claim, str]]:
        """Find (claim_a, claim_b, reason) pairs that logically conflict."""
        from src.tools.conflict_detector import detect_temporal_conflicts, detect_causal_conflicts

        all_claims = list(self._claims.values())
        result: list[tuple[Claim, Claim, str]] = []

        for entry in detect_temporal_conflicts(all_claims) + detect_causal_conflicts(all_claims):
            a = self._claims.get(entry["claim_a_id"])
            b = self._claims.get(entry["claim_b_id"])
            if a and b:
                result.append((a, b, entry["reason"]))
        return result

    def get_unresolved(self) -> list[Claim]:
        return [c for c in self._claims.values()
                if c.requires_human_review and c.human_decision is None]

    def all_claims(self) -> list[Claim]:
        return list(self._claims.values())
