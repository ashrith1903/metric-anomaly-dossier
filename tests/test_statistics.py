"""
Tests for src/tools/statistics.py
Run: python -m unittest tests/test_statistics.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest
from src.data.synthetic_dataset import generate_dataset, ANOMALY_MONTH_IDX
from src.tools.statistics import (
    compute_z_score,
    compute_period_delta,
    find_correlated_metrics,
    compute_anomaly_onset,
    detect_seasonal_pattern,
)


class TestZScore(unittest.TestCase):
    def setUp(self):
        self.ds = generate_dataset()

    def test_revenue_anomaly_month_z_below_minus_2_5(self):
        z = compute_z_score(self.ds["revenue"], ANOMALY_MONTH_IDX)
        self.assertLess(z, -2.5, f"Expected z < -2.5, got {z:.3f}")

    def test_support_tickets_anomaly_month_z_above_2_5(self):
        z = compute_z_score(self.ds["support_tickets"], ANOMALY_MONTH_IDX)
        self.assertGreater(z, 2.5, f"Expected z > 2.5, got {z:.3f}")

    def test_normal_months_z_within_2_sigma(self):
        for idx in [1, 4, 7, 10]:
            z = compute_z_score(self.ds["revenue"], idx)
            self.assertLess(abs(z), 2.5, f"Normal month idx={idx} should have |z| < 2.5, got {z:.3f}")

    def test_constant_series_returns_zero(self):
        series = [42.0] * 12
        self.assertEqual(compute_z_score(series, 5), 0.0)

    def test_too_short_series_raises(self):
        with self.assertRaises(ValueError):
            compute_z_score([1.0, 2.0], 0)


class TestPeriodDelta(unittest.TestCase):
    def setUp(self):
        self.ds = generate_dataset()

    def test_revenue_anomaly_delta_less_than_minus_25pct(self):
        delta = compute_period_delta(self.ds["revenue"], ANOMALY_MONTH_IDX)
        self.assertLess(delta, -0.25, f"Expected Δ < -25%, got {delta:.1%}")

    def test_orders_anomaly_delta_less_than_minus_10pct(self):
        delta = compute_period_delta(self.ds["orders"], ANOMALY_MONTH_IDX)
        self.assertLess(delta, -0.10)

    def test_support_tickets_anomaly_delta_positive(self):
        delta = compute_period_delta(self.ds["support_tickets"], ANOMALY_MONTH_IDX)
        self.assertGreater(delta, 0.5, f"Expected Δ > 50%, got {delta:.1%}")

    def test_zero_baseline_returns_zero(self):
        series = [0.0, 0.0, 0.0, 10.0]
        self.assertEqual(compute_period_delta(series, 3, baseline_window=3), 0.0)

    def test_insufficient_window_raises(self):
        with self.assertRaises(ValueError):
            compute_period_delta([1.0, 2.0, 3.0], target_idx=1, baseline_window=3)


class TestCorrelation(unittest.TestCase):
    def setUp(self):
        self.ds = generate_dataset()

    def test_revenue_orders_correlation_above_0_6(self):
        results = find_correlated_metrics(self.ds, "revenue", threshold=0.6)
        names = [r[0] for r in results]
        self.assertIn("orders", names, "revenue and orders should be highly correlated")

    def test_no_self_correlation(self):
        results = find_correlated_metrics(self.ds, "revenue", threshold=0.0)
        self.assertNotIn("revenue", [r[0] for r in results])

    def test_threshold_1_returns_empty(self):
        results = find_correlated_metrics(self.ds, "revenue", threshold=1.0)
        self.assertEqual(results, [])

    def test_results_sorted_by_abs_r_descending(self):
        results = find_correlated_metrics(self.ds, "revenue", threshold=0.0)
        abs_rs = [abs(r) for _, r in results]
        self.assertEqual(abs_rs, sorted(abs_rs, reverse=True))


class TestOnset(unittest.TestCase):
    def setUp(self):
        self.ds = generate_dataset()

    def test_revenue_onset_at_anomaly_month_not_shifted(self):
        result = compute_anomaly_onset(self.ds["revenue"], ANOMALY_MONTH_IDX)
        self.assertEqual(result["earliest_anomaly_idx"], ANOMALY_MONTH_IDX,
            "Revenue anomaly onset should be at the planted month, not February")
        self.assertFalse(result["onset_shifted"])

    def test_february_z_score_below_threshold(self):
        feb_idx = ANOMALY_MONTH_IDX - 1
        z = compute_z_score(self.ds["revenue"], feb_idx)
        self.assertLess(abs(z), 2.5,
            f"February (idx={feb_idx}) should not be anomalous, z={z:.3f}")

    def test_onset_dict_has_required_keys(self):
        result = compute_anomaly_onset(self.ds["revenue"], ANOMALY_MONTH_IDX)
        for key in ("earliest_anomaly_idx", "target_idx", "onset_shifted", "z_scores_by_idx"):
            self.assertIn(key, result)


class TestSeasonal(unittest.TestCase):
    def setUp(self):
        self.ds = generate_dataset()

    def test_18_months_marked_as_insufficient_for_period_12(self):
        result = detect_seasonal_pattern(self.ds["revenue"], period=12)
        # 18 < 12*2 = 24 → insufficient
        self.assertFalse(result["has_pattern"])
        self.assertIn("note", result)

    def test_constant_series_returns_no_pattern(self):
        result = detect_seasonal_pattern([5.0] * 24, period=12)
        self.assertFalse(result["has_pattern"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
