"""
Synthetic analyst notes for the March 2024 revenue anomaly.

Conflicts planted deliberately:
  N1 vs N3: temporal conflict (March onset vs February onset)
  N1 vs N4: causal conflict (pricing bug vs seasonal Q1 budget exhaustion)
  N2 vs N4: scope conflict (operational cause vs entirely seasonal)
  N5 vs N1: causal conflict (marketing lag vs direct ops bug)

These reflect realistic disagreements between teams with different observability
into the same incident (support ops, ML, product, data eng, analytics).
"""
from __future__ import annotations

ANALYST_NOTES: list[dict] = [
    {
        "note_id": "N1",
        "author": "Alice Chen",
        "role": "Senior Analytics Engineer",
        "date": "2024-04-02",
        "content": (
            "Revenue and order volume both dropped sharply in March 2024. "
            "The timing aligns with the pricing-service deployment on 2024-03-03 "
            "that caused approximately 15% of catalog SKUs to be priced at 10x their "
            "intended values. Customer complaints about overpricing spiked in Zendesk "
            "starting March 4th. I expect recovery in April once the hotfix was applied."
        ),
        "claims": [
            {
                "claim_id": "N1-C0",
                "claim_text": "Revenue anomaly onset is March 2024",
                "claim_type": "temporal",
            },
            {
                "claim_id": "N1-C1",
                "claim_text": "Revenue drop caused by pricing bug deployed 2024-03-03",
                "claim_type": "causal",
            },
        ],
    },
    {
        "note_id": "N2",
        "author": "Bob Kim",
        "role": "Support Operations Analyst",
        "date": "2024-04-03",
        "content": (
            "The support ticket spike in March is primarily from shipping complaints, "
            "not pricing. Winter Storm Zara disrupted our logistics partner's Northeast "
            "operations from March 8-18. Ticket categories: 62% shipping delays, "
            "23% order status, 15% pricing/returns. The shipping disruption is "
            "operationally independent of any pricing issue."
        ),
        "claims": [
            {
                "claim_id": "N2-C0",
                "claim_text": "Support ticket spike caused by Winter Storm Zara shipping disruption",
                "claim_type": "causal",
            },
            {
                "claim_id": "N2-C1",
                "claim_text": "Ticket spike is operationally independent of the pricing bug",
                "claim_type": "refutation",
            },
        ],
    },
    {
        "note_id": "N3",
        "author": "Carol Wu",
        "role": "ML Platform Engineer",
        "date": "2024-04-05",
        "content": (
            "My anomaly detection model flagged a revenue decline starting in February 2024, "
            "not March. The February signal is weak but statistically significant at p=0.03. "
            "One hypothesis: our data pipeline has a known 2-4 week reporting lag for "
            "enterprise accounts, which may have shifted the apparent anomaly onset. "
            "This needs manual verification against raw event data."
        ),
        "claims": [
            {
                "claim_id": "N3-C0",
                "claim_text": "Anomaly onset is February 2024, not March 2024",
                "claim_type": "temporal",
            },
            {
                "claim_id": "N3-C1",
                "claim_text": "Data pipeline reporting lag may have distorted anomaly timing",
                "claim_type": "causal",
            },
        ],
    },
    {
        "note_id": "N4",
        "author": "Dave Park",
        "role": "VP Product",
        "date": "2024-04-04",
        "content": (
            "Worth noting: we see a similar revenue dip every March. Q1 budget exhaustion "
            "by mid-market customers is a known seasonal pattern. March 2022 had a -12% dip, "
            "March 2023 had a -9% dip. This year's -35% is larger, but we should not "
            "over-attribute to operational issues before checking seasonal baselines. "
            "I want a year-over-year comparison before calling this an incident."
        ),
        "claims": [
            {
                "claim_id": "N4-C0",
                "claim_text": "Revenue drop in March is a seasonal pattern from Q1 budget exhaustion",
                "claim_type": "causal",
            },
            {
                "claim_id": "N4-C1",
                "claim_text": "Similar March revenue dips occurred in 2022 and 2023",
                "claim_type": "correlational",
            },
        ],
    },
    {
        "note_id": "N5",
        "author": "Eve Santos",
        "role": "Data Engineer",
        "date": "2024-04-01",
        "content": (
            "Quick observation: marketing spend decreased 15.3% in February 2024 vs January "
            "due to a planned budget reallocation. Given typical 3-5 week attribution windows, "
            "this could explain part of the March revenue softness — reduced top-of-funnel "
            "in February would flow through to March conversions. This is separate from "
            "whatever the support ticket spike indicates."
        ),
        "claims": [
            {
                "claim_id": "N5-C0",
                "claim_text": "Marketing spend decreased 15.3% in February 2024",
                "claim_type": "correlational",
            },
            {
                "claim_id": "N5-C1",
                "claim_text": "Reduced February marketing caused delayed revenue impact in March",
                "claim_type": "causal",
            },
        ],
    },
]
