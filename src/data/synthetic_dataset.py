"""
Synthetic SaaS monthly metrics — 18 months (2023-01 to 2024-06).
Seed: 42. Ground truth is documented here but NOT exposed to the investigation graph.

Stakeholder context: analytics engineer on-call responding to a revenue drop alert
on a mid-size SaaS product. The graph investigates which of several competing
explanations (pricing bug, shipping disruption, seasonality, marketing lag) is best
supported by the data.
"""
from __future__ import annotations
import random

SEED = 42

MONTHS = [
    "2023-01", "2023-02", "2023-03", "2023-04", "2023-05", "2023-06",
    "2023-07", "2023-08", "2023-09", "2023-10", "2023-11", "2023-12",
    "2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06",
]
ANOMALY_MONTH_IDX = 14  # March 2024

GROUND_TRUTH = {
    "anomaly_period": "2024-03",
    "anomaly_month_idx": ANOMALY_MONTH_IDX,
    "causes": ["pricing_bug_2024-03-03", "shipping_partner_sla_failure_march"],
    "multi_causal": True,
    "revenue_drop_pct": -35.2,
    "orders_drop_pct": -20.3,
    "tickets_spike_pct": 78.3,
    "note": "Pricing bug caused ~15% SKUs to be listed at 10x price (order drop); "
            "shipping partner SLA failure spiked support tickets. Both hit revenue independently.",
}


def generate_dataset() -> dict[str, list[float]]:
    """
    Returns dict of metric_name -> list of 18 monthly floats (index 0 = Jan 2023).

    Anomaly multipliers at index 14 (March 2024):
      revenue:          0.648  → approximately -35.2% from 3-month prior mean
      orders:           0.797  → approximately -20.3% from 3-month prior mean
      support_tickets:  1.783  → approximately +78.3% from 3-month prior mean
      all other metrics: 1.0 (normal variation only)
    """
    rng = random.Random(SEED)

    def noisy_series(
        baseline: float,
        monthly_drift: float,
        noise_pct: float,
        anomaly_multiplier: float = 1.0,
    ) -> list[float]:
        series: list[float] = []
        for i in range(len(MONTHS)):
            trend = baseline * ((1.0 + monthly_drift) ** i)
            noise = 1.0 + rng.gauss(0.0, noise_pct)
            val = trend * noise
            if i == ANOMALY_MONTH_IDX:
                val *= anomaly_multiplier
            series.append(round(val, 2))
        return series

    return {
        "revenue":         noisy_series(500_000, 0.008, 0.05, anomaly_multiplier=0.648),
        "orders":          noisy_series(4_200,   0.006, 0.04, anomaly_multiplier=0.797),
        "conversion_rate": noisy_series(0.034,   0.000, 0.05),
        "support_tickets": noisy_series(320,     0.002, 0.08, anomaly_multiplier=1.783),
        "marketing_spend": noisy_series(85_000,  0.003, 0.06),
        "return_rate":     noisy_series(0.082,   0.000, 0.06),
    }
