"""
Tests for src/tools/provenance.py and src/tools/conflict_detector.py
Run: python -m unittest tests/test_provenance.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest
from src.tools.provenance import Claim, EvidenceRef, ProvenanceTracker
from src.tools.conflict_detector import (
    compute_claim_confidence,
    detect_temporal_conflicts,
    detect_causal_conflicts,
)


def _make_claim(cid="C001", text="Revenue dropped in March 2024",
                claim_type="anomaly_detected", n_support=0, n_counter=0):
    c = Claim(claim_id=cid, text=text, claim_type=claim_type,
              source_node="test", confidence=0.0)
    for i in range(n_support):
        c.supporting_evidence.append(EvidenceRef("metric_calculation", f"src:{i}", i, f"ev{i}"))
    for i in range(n_counter):
        c.counterevidence.append(EvidenceRef("analyst_note_junior", f"cnt:{i}", i, f"counter{i}"))
    return c


class TestClaimConfidence(unittest.TestCase):
    def test_confidence_increases_with_supporting_evidence(self):
        c0 = _make_claim(n_support=0)
        c3 = _make_claim(n_support=3)
        c0.confidence = compute_claim_confidence(c0, 0.8)
        c3.confidence = compute_claim_confidence(c3, 0.8)
        self.assertGreater(c3.confidence, c0.confidence)

    def test_confidence_decreases_with_counterevidence(self):
        c0 = _make_claim(n_counter=0)
        c2 = _make_claim(n_counter=2)
        c0.confidence = compute_claim_confidence(c0, 0.8)
        c2.confidence = compute_claim_confidence(c2, 0.8)
        self.assertLess(c2.confidence, c0.confidence)

    def test_confidence_clamped_at_095(self):
        c = _make_claim(n_support=100)
        self.assertLessEqual(compute_claim_confidence(c, 1.0), 0.95)

    def test_confidence_clamped_at_005(self):
        c = _make_claim(n_counter=100)
        self.assertGreaterEqual(compute_claim_confidence(c, 1.0), 0.05)

    def test_zero_source_weight_gives_minimum(self):
        c = _make_claim()
        self.assertEqual(compute_claim_confidence(c, 0.0), 0.05)


class TestTemporalConflicts(unittest.TestCase):
    def test_march_vs_february_onset_detected(self):
        a = _make_claim("N1-C0", "Revenue anomaly onset is March 2024", "temporal")
        b = _make_claim("N3-C0", "Anomaly onset is February 2024, not March 2024", "temporal")
        conflicts = detect_temporal_conflicts([a, b])
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["conflict_type"], "temporal")

    def test_same_month_no_conflict(self):
        a = _make_claim("C1", "Anomaly onset is March 2024", "temporal")
        b = _make_claim("C2", "Issue began in March 2024", "temporal")
        conflicts = detect_temporal_conflicts([a, b])
        self.assertEqual(len(conflicts), 0)

    def test_no_temporal_claims_no_conflicts(self):
        a = _make_claim("C1", "Pricing bug caused the drop", "causal")
        conflicts = detect_temporal_conflicts([a])
        self.assertEqual(len(conflicts), 0)


class TestCausalConflicts(unittest.TestCase):
    def test_seasonal_vs_operational_detected(self):
        a = _make_claim("N4-C0", "Revenue drop is seasonal Q1 budget exhaustion every march", "causal")
        b = _make_claim("N1-C1", "Revenue drop caused by pricing bug deployed 2024-03-03", "causal")
        conflicts = detect_causal_conflicts([a, b])
        self.assertGreater(len(conflicts), 0)
        self.assertEqual(conflicts[0]["conflict_type"], "causal")

    def test_non_conflicting_causal_claims(self):
        a = _make_claim("C1", "Pricing bug caused the drop", "causal")
        b = _make_claim("C2", "Shipping disruption caused the ticket spike", "causal")
        # Both are operational — not incompatible
        conflicts = detect_causal_conflicts([a, b])
        self.assertEqual(len(conflicts), 0)


class TestProvenanceTracker(unittest.TestCase):
    def test_add_and_retrieve(self):
        tracker = ProvenanceTracker()
        c = _make_claim("C001")
        tracker.add_claim(c)
        self.assertIs(tracker.get_claim("C001"), c)

    def test_missing_claim_returns_none(self):
        tracker = ProvenanceTracker()
        self.assertIsNone(tracker.get_claim("MISSING"))

    def test_empty_tracker_no_conflicts(self):
        tracker = ProvenanceTracker()
        self.assertEqual(tracker.get_conflicts(), [])

    def test_full_note_claims_produce_conflicts(self):
        from src.data.analyst_notes import ANALYST_NOTES
        tracker = ProvenanceTracker()
        for note in ANALYST_NOTES:
            for rc in note["claims"]:
                c = Claim(rc["claim_id"], rc["claim_text"], rc["claim_type"], "test", 0.7)
                tracker.add_claim(c)
        conflicts = tracker.get_conflicts()
        # N1-C0 (March) vs N3-C0 (February) + N4-C0 (seasonal) vs N1-C1 (operational)
        self.assertGreater(len(conflicts), 0,
            f"Expected temporal/causal conflicts in analyst notes, got none")

    def test_claim_to_dict_has_required_keys(self):
        c = _make_claim("C001", n_support=1, n_counter=1)
        d = c.to_dict()
        for key in ("claim_id", "text", "confidence", "n_supporting", "n_counter",
                    "requires_human_review", "human_decision", "supporting_evidence"):
            self.assertIn(key, d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
