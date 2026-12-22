"""
Deterministic offline demo — Metric Anomaly Investigation Dossier
[SYNTHETIC DATA — not real business results]

Domain:    SaaS product operations
Stakeholder: Analytics engineer on-call responding to a revenue drop alert
Decision:  Incident response (pricing/ops fix) vs monitor vs data correction

The graph runs two investigation rounds:
  Round 1: analyze the alerted revenue metric
  Round 2: analyze correlated metrics (orders, support_tickets) found in Round 1

A human review step is simulated with predetermined decisions:
  N3-C0 (Carol's Feb-onset claim) → rejected  (data shows March onset)
  N4-C0 (Dave's seasonal claim)   → needs_more_data  (plausible but unverifiable)

Run: PYTHONPATH=. python src/demo.py
"""
from __future__ import annotations
import sys
import os

# Allow running from project root without installation
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.synthetic_dataset import generate_dataset, MONTHS, ANOMALY_MONTH_IDX
from src.data.analyst_notes import ANALYST_NOTES
from src.graph.graph import build_graph

SIMULATED_HUMAN_RESPONSES: dict[str, str] = {
    "N3-C0": "rejected",        # February onset contradicted by metric data
    "N4-C0": "needs_more_data", # Seasonal claim — only 1 year of history available
}


def run_investigation() -> dict:
    dataset = generate_dataset()
    alert = {
        "metric": "revenue",
        "period": MONTHS[ANOMALY_MONTH_IDX],
        "period_idx": ANOMALY_MONTH_IDX,
        "observed_value": dataset["revenue"][ANOMALY_MONTH_IDX],
        "description": (
            "Revenue dropped >30% vs prior 3-month mean. "
            "Auto-alert fired at 09:14 UTC on 2024-04-01."
        ),
    }

    graph = build_graph()
    config = {"configurable": {"thread_id": "demo-2024-03"}}

    initial_state = {
        "alert": alert,
        "dataset": dataset,
        "analyst_notes": ANALYST_NOTES,
        "max_rounds": 2,
        "simulated_human_responses": SIMULATED_HUMAN_RESPONSES,
    }

    result = graph.invoke(initial_state, config=config)
    return result["dossier"]


def print_dossier(dossier: dict) -> None:
    SEP = "═" * 68
    sep = "─" * 68

    print(f"\n{SEP}")
    print("  METRIC ANOMALY INVESTIGATION DOSSIER  [⚠ SYNTHETIC DATA]")
    print(SEP)

    alert = dossier["alert"]
    print(f"\n  Alert     {alert['metric'].upper()} · {alert['period']}")
    print(f"  Observed  {alert['observed_value']:>12,.0f}")
    print(f"  {alert['description']}")
    print(f"\n  Rounds run : {dossier['investigation_rounds']}")
    print(f"  Verdict    : {dossier['verdict']}")
    print(f"  Confidence : {dossier['overall_confidence']:.1%}")

    print(f"\n{sep}")
    print("  CLAIMS (sorted by confidence, top 10)")
    print(sep)
    for c in dossier["claims_by_confidence"][:10]:
        flag = "⚑ " if c.get("requires_human_review") else "  "
        hd = f"  [{c['human_decision']}]" if c.get("human_decision") else ""
        bar = "█" * int(c["confidence"] * 10)
        print(f"  {flag}[{c['confidence']:.0%}] {bar:<10}  {c['text'][:60]}{hd}")

    if dossier["conflicts"]:
        print(f"\n{sep}")
        print(f"  DETECTED CONFLICTS ({len(dossier['conflicts'])})")
        print(sep)
        for cf in dossier["conflicts"]:
            print(f"  [{cf['conflict_type'].upper()}]")
            print(f"    {cf['reason'][:78]}")

    if dossier["human_reviewed_claims"]:
        print(f"\n{sep}")
        print(f"  HUMAN REVIEW ({len(dossier['human_reviewed_claims'])} claims)")
        print(sep)
        for c in dossier["human_reviewed_claims"]:
            print(f"  {c['claim_id']:8s}  [{c['human_decision']:14s}]  {c['text'][:55]}")

    print(f"\n{sep}")
    print("  RECOMMENDED ACTIONS")
    print(sep)
    for action in dossier["recommended_actions"]:
        print(f"  → {action}")

    print(f"\n{sep}")
    print("  LIMITATIONS")
    print(sep)
    for lim in dossier["limitations"]:
        print(f"  • {lim}")

    print(f"\n{SEP}\n")


if __name__ == "__main__":
    dossier = run_investigation()
    print_dossier(dossier)
