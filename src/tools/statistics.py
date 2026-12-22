"""
Statistical tools for metric anomaly investigation.
Stdlib only: statistics + math. No numpy dependency.
"""
from __future__ import annotations
import math
import statistics as _stats


def compute_z_score(series: list[float], idx: int) -> float:
    """
    Z-score of series[idx] against the mean and stdev of all OTHER points.
    Leave-one-out approach avoids contaminating the reference distribution
    with the anomalous value itself.
    """
    if len(series) < 3:
        raise ValueError(f"Series must have >= 3 points; got {len(series)}")
    reference = [v for i, v in enumerate(series) if i != idx]
    mu = _stats.mean(reference)
    sigma = _stats.pstdev(reference)
    if sigma == 0.0:
        return 0.0
    return (series[idx] - mu) / sigma


def compute_period_delta(
    series: list[float], target_idx: int, baseline_window: int = 3
) -> float:
    """
    Percent change of series[target_idx] relative to the mean of the
    preceding baseline_window values.
    """
    if target_idx < baseline_window:
        raise ValueError(
            f"target_idx ({target_idx}) must be >= baseline_window ({baseline_window})"
        )
    baseline = _stats.mean(series[target_idx - baseline_window : target_idx])
    if baseline == 0.0:
        return 0.0
    return (series[target_idx] - baseline) / baseline


def find_correlated_metrics(
    dataset: dict[str, list[float]],
    target_metric: str,
    threshold: float = 0.6,
) -> list[tuple[str, float]]:
    """
    Return (metric_name, pearson_r) pairs where |r| >= threshold, excluding target_metric.
    Requires Python 3.10+ for statistics.correlation.
    """
    target = dataset[target_metric]
    results: list[tuple[str, float]] = []
    for name, series in dataset.items():
        if name == target_metric or len(series) != len(target):
            continue
        try:
            r = _stats.correlation(target, series)
        except (_stats.StatisticsError, TypeError):
            continue
        if abs(r) >= threshold:
            results.append((name, round(r, 4)))
    results.sort(key=lambda x: abs(x[1]), reverse=True)
    return results


def compute_anomaly_onset(
    series: list[float],
    target_idx: int,
    z_threshold: float = 2.5,
    lookback: int = 2,
) -> dict:
    """
    Check whether the anomaly appears before target_idx (shifted onset).
    Looks back up to lookback periods to find the earliest anomalous index.

    Returns:
        earliest_anomaly_idx: first index with |z| > z_threshold in lookback window
        onset_shifted: True if anomaly starts before target_idx
        z_scores_by_idx: mapping of checked index -> z-score
    """
    earliest = target_idx
    z_scores: dict[int, float] = {}

    for offset in range(lookback, -1, -1):
        idx = target_idx - offset
        if idx < 0:
            continue
        try:
            z = compute_z_score(series, idx)
        except ValueError:
            continue
        z_scores[idx] = round(z, 3)
        if abs(z) > z_threshold and idx < earliest:
            earliest = idx

    return {
        "earliest_anomaly_idx": earliest,
        "target_idx": target_idx,
        "onset_shifted": earliest < target_idx,
        "z_scores_by_idx": z_scores,
    }


def detect_seasonal_pattern(series: list[float], period: int = 12) -> dict:
    """
    Checks for periodicity via lag-period autocorrelation vs nearby-lag baseline.
    Strength > 0.4 is considered evidence for a seasonal pattern.

    With only 18 months of data, the 12-month estimate is unreliable; this is
    documented as a limitation in the dossier.
    """
    n = len(series)
    if n < period * 2:
        return {
            "has_pattern": False,
            "period": period,
            "strength": 0.0,
            "note": f"Insufficient data: need >= {period * 2} points, have {n}",
        }

    mu = _stats.mean(series)
    var = sum((v - mu) ** 2 for v in series)
    if var == 0.0:
        return {"has_pattern": False, "period": period, "strength": 0.0, "note": "constant series"}

    def autocorr(lag: int) -> float:
        num = sum((series[i] - mu) * (series[i + lag] - mu) for i in range(n - lag))
        return num / var

    target_ac = autocorr(period)
    nearby_lags = [lag for lag in range(max(1, period - 2), period + 3) if lag != period and lag < n]
    baseline_ac = _stats.mean([autocorr(lag) for lag in nearby_lags]) if nearby_lags else 0.0

    denom = abs(baseline_ac) + 1e-9
    strength = max(0.0, min(1.0, (target_ac - baseline_ac) / denom))

    return {
        "has_pattern": strength > 0.4,
        "period": period,
        "autocorr_at_period": round(target_ac, 4),
        "baseline_autocorr": round(baseline_ac, 4),
        "strength": round(strength, 4),
    }
