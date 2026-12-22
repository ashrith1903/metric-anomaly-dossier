"""
Edge-case and boundary tests.
Run: python -m unittest tests/test_edge_cases.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest
from src.tools.statistics import compute_z_score, compute_period_delta, find_correlated_metrics
from src.tools.provenance import Claim, ProvenanceTracker
from src.tools.conflict_detector import compute_claim_confidence


class TestStatisticsEdgeCases(unittest.TestCase):
    def test_flat_series_z_score_zero(self):
        series = [100.0] * 15
        self.assertEqual(compute_z_score(series, 7), 0.0)

    def test_period_delta_exact_doubling(self):
        series = [10.0, 10.0, 10.0, 20.0]
        delta = compute_period_delta(series, 3, baseline_window=3)
        self.assertAlmostEqual(delta, 1.0, places=5)  # +100%

    def test_correlation_with_perfectly_correlated_series(self):
        import random
        rng = random.Random(7)
        base = [rng.gauss(100, 10) for _ in range(20)]
        dataset = {"a": base, "b": [v * 2.0 for v in base]}
        results = find_correlated_metrics(dataset, "a", threshold=0.99)
        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(abs(results[0][1]), 1.0, places=4)

    def test_correlation_with_negatively_correlated_series(self):
        import random
        rng = random.Random(8)
        base = [rng.gauss(100, 10) for _ in range(20)]
        dataset = {"a": base, "b": [-v for v in base]}
        results = find_correlated_metrics(dataset, "a", threshold=0.9)
        self.assertEqual(len(results), 1)
        self.assertLess(results[0][1], -0.9)


class TestProvenanceEdgeCases(unittest.TestCase):
    def test_empty_tracker_no_unresolved(self):
        tracker = ProvenanceTracker()
        self.assertEqual(tracker.get_unresolved(), [])

    def test_single_temporal_claim_no_conflict(self):
        tracker = ProvenanceTracker()
        c = Claim("C001", "Anomaly onset is March 2024", "temporal", "test", 0.8)
        tracker.add_claim(c)
        self.assertEqual(tracker.get_conflicts(), [])

    def test_requires_human_review_flag(self):
        tracker = ProvenanceTracker()
        c = Claim("C001", "low confidence claim", "causal", "test", 0.3,
                  requires_human_review=True)
        tracker.add_claim(c)
        unresolved = tracker.get_unresolved()
        self.assertEqual(len(unresolved), 1)

    def test_human_decision_resolves_claim(self):
        tracker = ProvenanceTracker()
        c = Claim("C001", "low confidence claim", "causal", "test", 0.3,
                  requires_human_review=True, human_decision="confirmed")
        tracker.add_claim(c)
        unresolved = tracker.get_unresolved()
        self.assertEqual(len(unresolved), 0)

    def test_all_claims_returns_all(self):
        tracker = ProvenanceTracker()
        for i in range(5):
            tracker.add_claim(Claim(f"C{i:03d}", f"claim {i}", "causal", "test", 0.5))
        self.assertEqual(len(tracker.all_claims()), 5)


class TestConfidenceEdgeCases(unittest.TestCase):
    def test_very_high_support_clamped(self):
        c = Claim("C001", "test", "causal", "test", 0.0)
        for i in range(50):
            from src.tools.provenance import EvidenceRef
            c.supporting_evidence.append(EvidenceRef("metric_calculation", f"e{i}", i, ""))
        self.assertEqual(compute_claim_confidence(c, 1.0), 0.95)

    def test_counterevidence_heavier_penalty_than_support(self):
        from src.tools.provenance import EvidenceRef
        # Use weight 0.8 so baseline (0.8) is not clamped at 0.95
        c_support = Claim("C1", "test", "causal", "test", 0.0)
        c_counter = Claim("C2", "test", "causal", "test", 0.0)
        ref = EvidenceRef("metric_calculation", "e0", 0, "")
        c_support.supporting_evidence.append(ref)
        c_counter.counterevidence.append(ref)
        weight = 0.8
        conf_s = compute_claim_confidence(c_support, weight)   # 0.8 * 1.15 = 0.92
        conf_c = compute_claim_confidence(c_counter, weight)   # 0.8 * 0.75 = 0.60
        baseline = compute_claim_confidence(Claim("C0", "test", "causal", "test", 0.0), weight)  # 0.80
        # penalty from 1 counter (-0.25) > boost from 1 support (+0.15)
        self.assertGreater(baseline - conf_c, conf_s - baseline,
            "Counterevidence penalty should exceed supporting-evidence boost")


if __name__ == "__main__":
    unittest.main(verbosity=2)
