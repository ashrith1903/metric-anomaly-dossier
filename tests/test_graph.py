"""
Tests for the routing logic (no LangGraph import needed) and
integration tests for the full graph (skipped if langgraph unavailable).

Run: python -m unittest tests/test_graph.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest

try:
    import langgraph  # noqa: F401
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False

from src.graph.edges import route_after_conflicts
from src.data.synthetic_dataset import generate_dataset, ANOMALY_MONTH_IDX, MONTHS
from src.data.analyst_notes import ANALYST_NOTES


# ─── Routing tests (no langgraph dep) ─────────────────────────────────────────

class TestRouting(unittest.TestCase):
    def _state(self, queue=None, decisions=None, leads=None, targets=None,
               current_round=1, max_rounds=2):
        return {
            "human_review_queue": queue or [],
            "human_decisions": decisions or {},
            "new_leads": leads or [],
            "investigation_targets": targets or ["revenue"],
            "investigation_round": current_round,
            "max_rounds": max_rounds,
        }

    def test_routes_to_human_review_when_unreviewed_queue(self):
        s = self._state(queue=[{"claim_id": "N3-C0", "text": "foo", "confidence": 0.3}])
        self.assertEqual(route_after_conflicts(s), "human_review")

    def test_no_human_review_when_all_decided(self):
        s = self._state(
            queue=[{"claim_id": "N3-C0", "text": "foo", "confidence": 0.3}],
            decisions={"N3-C0": "confirmed"},
            leads=["support_tickets"],
        )
        self.assertNotEqual(route_after_conflicts(s), "human_review")

    def test_routes_to_continue_when_unexplored_leads_and_rounds_remain(self):
        s = self._state(leads=["support_tickets"], current_round=1, max_rounds=2)
        self.assertEqual(route_after_conflicts(s), "continue_investigation")

    def test_routes_to_synthesize_when_max_rounds_reached(self):
        s = self._state(leads=["support_tickets"], current_round=2, max_rounds=2)
        self.assertEqual(route_after_conflicts(s), "synthesize")

    def test_routes_to_synthesize_when_no_leads(self):
        s = self._state(leads=[], current_round=1, max_rounds=2)
        self.assertEqual(route_after_conflicts(s), "synthesize")

    def test_already_explored_leads_do_not_trigger_continue(self):
        s = self._state(leads=["revenue"], targets=["revenue"],
                        current_round=1, max_rounds=2)
        self.assertEqual(route_after_conflicts(s), "synthesize")

    def test_max_rounds_1_stops_after_one_round(self):
        s = self._state(leads=["support_tickets"], current_round=1, max_rounds=1)
        self.assertEqual(route_after_conflicts(s), "synthesize")


# ─── Full graph integration tests ─────────────────────────────────────────────

@unittest.skipUnless(LANGGRAPH_AVAILABLE, "langgraph not installed")
class TestGraphIntegration(unittest.TestCase):
    def setUp(self):
        self.dataset = generate_dataset()
        self.alert = {
            "metric": "revenue",
            "period": MONTHS[ANOMALY_MONTH_IDX],
            "period_idx": ANOMALY_MONTH_IDX,
            "observed_value": self.dataset["revenue"][ANOMALY_MONTH_IDX],
            "description": "Test alert",
        }
        self.simulated = {"N3-C0": "rejected", "N4-C0": "needs_more_data"}

    def _run(self, max_rounds=2, simulated=None, notes=None):
        from src.graph.graph import build_graph
        graph = build_graph()
        tid = f"test-{id(self)}-{max_rounds}"
        config = {"configurable": {"thread_id": tid}}
        result = graph.invoke({
            "alert": self.alert,
            "dataset": self.dataset,
            "analyst_notes": notes if notes is not None else ANALYST_NOTES,
            "max_rounds": max_rounds,
            "simulated_human_responses": simulated if simulated is not None else self.simulated,
        }, config=config)
        return result

    def test_status_complete(self):
        self.assertEqual(self._run()["status"], "complete")

    def test_dossier_not_none(self):
        self.assertIsNotNone(self._run()["dossier"])

    def test_verdict_is_valid(self):
        verdict = self._run()["dossier"]["verdict"]
        self.assertIn(verdict, {"HIGH_CONFIDENCE", "MEDIUM_CONFIDENCE", "CONFLICTED", "INCONCLUSIVE"})

    def test_conflicts_detected_across_analyst_notes(self):
        result = self._run()
        self.assertGreater(len(result.get("conflicts", [])), 0,
            "Expected temporal and causal conflicts from analyst notes")

    def test_human_reviewed_claims_in_dossier(self):
        result = self._run()
        reviewed = result["dossier"]["human_reviewed_claims"]
        self.assertGreater(len(reviewed), 0, "Expected N3-C0 and N4-C0 to be reviewed")

    def test_human_rejection_lowers_confidence(self):
        result = self._run(simulated={"N3-C0": "rejected", "N4-C0": "rejected"})
        dossier = result["dossier"]
        for c in dossier["claims_by_confidence"]:
            if c["claim_id"] in ("N3-C0", "N4-C0"):
                self.assertLess(c["confidence"], 0.5,
                    f"Rejected claim {c['claim_id']} should have low confidence")

    def test_max_rounds_1_completes(self):
        result = self._run(max_rounds=1, simulated={})
        self.assertEqual(result["status"], "complete")

    def test_empty_analyst_notes_completes(self):
        result = self._run(notes=[], simulated={})
        self.assertEqual(result["status"], "complete")
        self.assertIsNotNone(result["dossier"])

    def test_dossier_has_limitations(self):
        dossier = self._run()["dossier"]
        self.assertIn("limitations", dossier)
        self.assertGreater(len(dossier["limitations"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
