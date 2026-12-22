"""
LangGraph node functions for the investigation graph.
Each function takes the full state dict and returns a partial update dict.
No LLM calls — all reasoning is algorithmic, using the tools in src/tools/.
"""
from __future__ import annotations
import statistics as _stats

from src.tools.statistics import (
    compute_z_score,
    compute_period_delta,
    find_correlated_metrics,
    compute_anomaly_onset,
    detect_seasonal_pattern,
)
from src.tools.provenance import Claim, EvidenceRef
from src.tools.conflict_detector import (
    compute_claim_confidence,
    detect_temporal_conflicts,
    detect_causal_conflicts,
    SOURCE_WEIGHTS,
)


def _claim_id(prefix: str, existing: list[dict]) -> str:
    n = sum(1 for c in existing if c.get("claim_id", "").startswith(prefix))
    return f"{prefix}-{n:03d}"


# ─── initialize ───────────────────────────────────────────────────────────────

def initialize_node(state: dict) -> dict:
    return {
        "investigation_round": 0,
        "investigation_targets": [state["alert"]["metric"]],
        "claims": [],
        "new_leads": [],
        "conflicts": [],
        "human_review_queue": [],
        "human_decisions": {},
        "dossier": None,
        "status": "investigating",
    }


# ─── analyze_metrics ──────────────────────────────────────────────────────────

def analyze_metrics_node(state: dict) -> dict:
    """
    Round 0: analyze only the alerted metric (z-score, delta, onset).
    Round 1+: also analyze correlated metrics found in prior rounds,
              and check for a seasonal pattern.

    New correlated metrics with anomalous z-scores become 'new_leads'
    for the next round.
    """
    dataset = state["dataset"]
    alert = state["alert"]
    period_idx = alert["period_idx"]
    round_num = state.get("investigation_round", 0)

    # Round 0: analyze the alerted metric only.
    # Round 1+: analyze only the NEW leads (metrics not yet analyzed).
    accumulated_leads = state.get("new_leads", [])
    already_analyzed = state.get("investigation_targets", [alert["metric"]])
    if round_num == 0:
        effective_targets = already_analyzed
    else:
        effective_targets = [m for m in accumulated_leads if m not in already_analyzed]
        if not effective_targets:
            effective_targets = already_analyzed  # fallback: nothing new to explore

    existing = state.get("claims", [])
    new_claims: list[dict] = []
    new_leads: list[str] = []

    for metric in effective_targets:
        series = dataset.get(metric)
        if series is None:
            continue

        z = compute_z_score(series, period_idx)
        delta = compute_period_delta(series, period_idx)
        onset = compute_anomaly_onset(series, period_idx)
        is_anomaly = abs(z) > 2.5

        c = Claim(
            claim_id=_claim_id("MC", existing + new_claims),
            text=(
                f"{'Anomaly detected' if is_anomaly else 'No anomaly'} in {metric} "
                f"at {alert['period']}: z={z:.2f}, Δ={delta:+.1%}"
            ),
            claim_type="anomaly_detected",
            source_node="analyze_metrics",
            confidence=0.0,
            supporting_evidence=[
                EvidenceRef("metric_calculation", f"stats:{metric}:z_score", round(z, 3), f"z-score={z:.2f}"),
                EvidenceRef("metric_calculation", f"stats:{metric}:delta", round(delta, 4), f"Δ={delta:+.1%}"),
            ],
            tags=[metric, "anomaly" if is_anomaly else "normal"],
        )
        c.confidence = compute_claim_confidence(c, SOURCE_WEIGHTS["metric_calculation"])
        new_claims.append(c.to_dict())

        # If onset shifted, record as a separate temporal claim
        if onset["onset_shifted"]:
            sc = Claim(
                claim_id=_claim_id("MC", existing + new_claims),
                text=(
                    f"Anomaly onset for {metric} appears as early as "
                    f"index {onset['earliest_anomaly_idx']} "
                    f"(before alert period {period_idx})"
                ),
                claim_type="temporal",
                source_node="analyze_metrics",
                confidence=0.0,
                supporting_evidence=[
                    EvidenceRef("metric_calculation", f"stats:{metric}:onset", onset, "onset analysis"),
                ],
                tags=[metric, "timing"],
            )
            sc.confidence = compute_claim_confidence(sc, 0.75)
            new_claims.append(sc.to_dict())

    # Always scan for correlated metrics to populate new_leads.
    # The correlation claim is only added to the dossier in round 1+ (when we've
    # already analyzed the alerted metric and need to broaden the investigation).
    corr_results = find_correlated_metrics(dataset, alert["metric"], threshold=0.6)
    for corr_metric, r in corr_results:
        series = dataset[corr_metric]
        cz = compute_z_score(series, period_idx)
        cd = compute_period_delta(series, period_idx)

        # Add a correlation claim on round 1+ (when we're actually analyzing it)
        if round_num >= 1:
            cc = Claim(
                claim_id=_claim_id("MC", existing + new_claims),
                text=(
                    f"{corr_metric} (r={r:+.2f} with {alert['metric']}) shows "
                    f"z={cz:.2f} at anomaly period (Δ={cd:+.1%})"
                ),
                claim_type="correlational",
                source_node="analyze_metrics",
                confidence=0.0,
                supporting_evidence=[
                    EvidenceRef("correlation", f"corr:{alert['metric']}:{corr_metric}", r, f"r={r:.3f}"),
                    EvidenceRef("metric_calculation", f"stats:{corr_metric}:z_score", round(cz, 3), f"z={cz:.2f}"),
                ],
                tags=[corr_metric, "correlation"],
            )
            cc.confidence = compute_claim_confidence(cc, SOURCE_WEIGHTS["correlation"])
            new_claims.append(cc.to_dict())

        # Populate new_leads in every round so the loop fires on round 0→1
        already_explored = corr_metric in effective_targets
        if abs(cz) > 2.5 and not already_explored:
            new_leads.append(corr_metric)

    # Seasonal check only on the second pass (more context available)
    if round_num >= 1:
        seasonal = detect_seasonal_pattern(dataset[alert["metric"]])
        sc = Claim(
            claim_id=_claim_id("MC", existing + new_claims),
            text=(
                f"Seasonal pattern for {alert['metric']}: "
                f"{'detected' if seasonal['has_pattern'] else 'not detected'} "
                f"(strength={seasonal['strength']:.2f}). "
                f"{seasonal.get('note', '')}"
            ),
            claim_type="correlational",
            source_node="analyze_metrics",
            confidence=0.0,
            supporting_evidence=[
                EvidenceRef("metric_calculation", f"stats:{alert['metric']}:seasonal", seasonal, "autocorrelation"),
            ],
            tags=[alert["metric"], "seasonal"],
        )
        sc.confidence = compute_claim_confidence(sc, SOURCE_WEIGHTS["metric_calculation"])
        new_claims.append(sc.to_dict())

    # Cumulative analyzed set: everything analyzed so far
    all_analyzed = list(dict.fromkeys(already_analyzed + effective_targets))

    return {
        "claims": new_claims,
        "new_leads": new_leads,
        "investigation_targets": all_analyzed,
        "investigation_round": round_num + 1,
    }


# ─── analyze_notes ────────────────────────────────────────────────────────────

def analyze_notes_node(state: dict) -> dict:
    """
    Extract claims from analyst notes and cross-reference against metric-derived claims.
    Supporting/counterevidence is determined by keyword matching between note claims
    and existing metric claims.

    Limitation: keyword matching, not NLP — analyst notes with unusual phrasing
    may not be cross-referenced correctly.
    """
    metric_claims = state.get("claims", [])
    alert_period = state["alert"]["period"]
    new_claims: list[dict] = []

    role_weights = {
        "senior": SOURCE_WEIGHTS["analyst_note_senior"],
        "ml": SOURCE_WEIGHTS["analyst_note_senior"],
        "vp": SOURCE_WEIGHTS["analyst_note_pm"],
        "product manager": SOURCE_WEIGHTS["analyst_note_pm"],
    }

    for note in state["analyst_notes"]:
        role = note.get("role", "").lower()
        sw = SOURCE_WEIGHTS["analyst_note_junior"]
        for key, weight in role_weights.items():
            if key in role:
                sw = weight
                break

        for raw in note.get("claims", []):
            supporting: list[EvidenceRef] = []
            counter: list[EvidenceRef] = []
            rt = raw["claim_text"].lower()

            for mc in metric_claims:
                mt = mc["text"].lower()
                # Temporal cross-reference
                if raw["claim_type"] == "temporal":
                    if alert_period in rt and alert_period in mt and "anomaly" in mt:
                        supporting.append(EvidenceRef(
                            "metric_calculation", mc["claim_id"], None,
                            f"Metric confirms {alert_period} anomaly: {mc['text'][:55]}"
                        ))
                    if "february" in rt and "2024-02" not in rt and alert_period in mt:
                        counter.append(EvidenceRef(
                            "metric_calculation", mc["claim_id"], None,
                            f"Metric shows anomaly at {alert_period}, not February"
                        ))
                # Revenue/causal corroboration
                if raw["claim_type"] in ("causal", "correlational"):
                    if "marketing" in rt and "marketing" in mt and "anomaly" not in mt:
                        supporting.append(EvidenceRef(
                            "metric_calculation", mc["claim_id"], None,
                            f"Marketing metric data: {mc['text'][:55]}"
                        ))

            c = Claim(
                claim_id=raw["claim_id"],
                text=raw["claim_text"],
                claim_type=raw["claim_type"],
                source_node="analyze_notes",
                confidence=0.0,
                supporting_evidence=supporting,
                counterevidence=counter,
                tags=["analyst_note", note["note_id"]],
            )
            c.confidence = compute_claim_confidence(c, sw)
            new_claims.append(c.to_dict())

    return {"claims": new_claims}


# ─── detect_conflicts ─────────────────────────────────────────────────────────

def detect_conflicts_node(state: dict) -> dict:
    """
    Find logical conflicts across all accumulated claims.
    Claims involved in conflicts receive a 25% confidence penalty.
    Claims below 0.45 confidence are queued for human review.
    """
    all_claims = state.get("claims", [])

    class _LC:
        def __init__(self, d: dict):
            self.claim_id = d["claim_id"]
            self.text = d["text"]
            self.claim_type = d["claim_type"]
            self.supporting_evidence: list = d.get("supporting_evidence", [])
            self.counterevidence: list = d.get("counterevidence", [])

    light = [_LC(d) for d in all_claims]
    found_conflicts = detect_temporal_conflicts(light) + detect_causal_conflicts(light)

    conflicted_ids: set[str] = set()
    for cf in found_conflicts:
        conflicted_ids.add(cf["claim_a_id"])
        conflicted_ids.add(cf["claim_b_id"])

    human_review_queue: list[dict] = []
    for cd in all_claims:
        conf = cd.get("confidence", 0.5)
        if cd["claim_id"] in conflicted_ids:
            conf = max(0.05, conf * 0.75)
        if conf < 0.45:
            updated = {**cd, "confidence": round(conf, 3), "requires_human_review": True}
            human_review_queue.append(updated)

    return {
        "conflicts": found_conflicts,
        "human_review_queue": human_review_queue,
    }


# ─── human_review ─────────────────────────────────────────────────────────────

def human_review_node(state: dict) -> dict:
    """
    Pauses the graph for human review of uncertain/conflicted claims.

    Demo mode: uses state['simulated_human_responses'] (predetermined, no pause).
    Production mode: calls langgraph.types.interrupt() — execution pauses and
    returns to the caller. Resume by calling graph.invoke(Command(resume=decisions)).

    The interrupt payload is structured so the human reviewer sees exactly which
    claims need review and what conflicts they're involved in.
    """
    queue = state.get("human_review_queue", [])
    simulated = state.get("simulated_human_responses", {})

    if simulated is not None:
        # Demo/test mode: use provided dict; unmapped claim_ids default to "needs_more_data"
        decisions = {
            c["claim_id"]: simulated.get(c["claim_id"], "needs_more_data")
            for c in queue
        }
    else:
        from langgraph.types import interrupt
        decisions = interrupt({
            "type": "human_review_required",
            "claims_for_review": [
                {
                    "id": c["claim_id"],
                    "text": c["text"],
                    "confidence": c["confidence"],
                    "claim_type": c["claim_type"],
                }
                for c in queue
            ],
            "active_conflicts": state.get("conflicts", []),
            "instruction": (
                "For each claim_id, return a decision: "
                "'confirmed', 'rejected', or 'needs_more_data'."
            ),
        })

    return {"human_decisions": decisions}


# ─── synthesize_dossier ───────────────────────────────────────────────────────

def synthesize_dossier_node(state: dict) -> dict:
    """
    Builds the final investigation dossier by:
      1. Applying human decisions to adjust claim confidence
      2. Applying conflict penalties to conflicted claims
      3. Deduplicating by claim_id (keeping highest-confidence version)
      4. Computing overall confidence and verdict
    """
    all_claims = state.get("claims", [])
    human_decisions = state.get("human_decisions", {})
    # Deduplicate conflicts accumulated across rounds (same pair detected twice
    # because detect_conflicts runs after each round and conflicts use operator.add).
    seen_conflict_pairs: set[frozenset] = set()
    unique_conflicts: list[dict] = []
    for cf in state.get("conflicts", []):
        pair = frozenset({cf["claim_a_id"], cf["claim_b_id"]})
        if pair not in seen_conflict_pairs:
            seen_conflict_pairs.add(pair)
            unique_conflicts.append(cf)

    conflicted_ids: set[str] = {
        cid
        for cf in unique_conflicts
        for cid in (cf["claim_a_id"], cf["claim_b_id"])
    }

    final_claims: list[dict] = []
    for cd in all_claims:
        updated = dict(cd)
        conf = cd.get("confidence", 0.5)

        if cd["claim_id"] in conflicted_ids:
            conf = max(0.05, conf * 0.75)

        decision = human_decisions.get(cd["claim_id"])
        if decision == "confirmed":
            conf = min(0.95, conf + 0.20)
            updated["human_decision"] = "confirmed"
        elif decision == "rejected":
            conf = max(0.05, conf - 0.40)
            updated["human_decision"] = "rejected"
        elif decision == "needs_more_data":
            updated["human_decision"] = "needs_more_data"

        updated["confidence"] = round(conf, 3)
        final_claims.append(updated)

    # Deduplicate: keep highest-confidence version of each claim_id
    seen: dict[str, dict] = {}
    for c in final_claims:
        cid = c["claim_id"]
        if cid not in seen or c["confidence"] > seen[cid]["confidence"]:
            seen[cid] = c
    unique = sorted(seen.values(), key=lambda c: c["confidence"], reverse=True)

    top5 = [c["confidence"] for c in unique[:5]]
    overall = _stats.mean(top5) if top5 else 0.0
    n_conflicts = len(state.get("conflicts", []))

    if overall >= 0.75 and n_conflicts == 0:
        verdict = "HIGH_CONFIDENCE"
    elif overall >= 0.55:
        verdict = "MEDIUM_CONFIDENCE"
    elif n_conflicts > 2:
        verdict = "CONFLICTED"
    else:
        verdict = "INCONCLUSIVE"

    recommended: dict[str, list[str]] = {
        "HIGH_CONFIDENCE": [
            "File incident report with identified root cause.",
            "Trigger runbook for pricing/ops fix.",
            "Schedule post-mortem within 48 h.",
        ],
        "MEDIUM_CONFIDENCE": [
            "Escalate to engineering for raw-log review.",
            "Request event-level data to validate causal chain.",
            "Monitor key metrics for 48 h before closing alert.",
        ],
        "CONFLICTED": [
            "Convene cross-team review (data eng + analytics + ops).",
            "Resolve analyst note discrepancies before action.",
            "Do not close alert until at least one temporal conflict is resolved.",
        ],
        "INCONCLUSIVE": [
            "Request additional data sources (event logs, CDN logs).",
            "Extend investigation window by one more round.",
            "Flag for manual review at next standup.",
        ],
    }

    dossier = {
        "alert": state["alert"],
        "investigation_rounds": state.get("investigation_round", 0),
        "verdict": verdict,
        "overall_confidence": round(overall, 3),
        "claims_by_confidence": unique,
        "conflicts": unique_conflicts,
        "human_reviewed_claims": [c for c in unique if c.get("human_decision")],
        "recommended_actions": recommended[verdict],
        "limitations": [
            "Synthetic dataset — ground truth is planted, not observed.",
            "Confidence formula is heuristic (not a Bayesian posterior).",
            "Conflict detection uses keyword matching, not NLP.",
            "Seasonal pattern estimate is unreliable with only 18 months of data.",
        ],
    }

    return {"dossier": dossier, "status": "complete"}
