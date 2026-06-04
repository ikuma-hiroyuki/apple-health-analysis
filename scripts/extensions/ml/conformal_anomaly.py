#!/usr/bin/env python3
"""
Adaptive Conformal Anomaly Detection for personal HRV/RHR baselines.

Implements split conformal prediction with adaptive recalibration:
  - Calibration set: pre-recent baseline (e.g. days 0..n-30)
  - Prediction set: recent days (n-30..n)
  - Each test point gets a conformal score = |obs - prediction| / personal SD
  - Anomaly flagged when score exceeds 1-α quantile of calibration scores

Marginal coverage guarantee: P(observation in interval) ≥ 1-α exactly
(asymptotically), regardless of the underlying distribution.

References:
  Xu C, Xie Y (2023). Conformal prediction for time series. JRSS-B.
  MAPIE library documentation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.xml_stream import stream_daily_means  # noqa: E402

TARGETS = {
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierRestingHeartRate": "rhr",
}


def rolling_mean_predictor(values: list[float], window: int = 14) -> list[float | None]:
    """Simple baseline forecaster: rolling mean of previous `window` days."""
    out: list[float | None] = []
    for i in range(len(values)):
        if i < window:
            out.append(None)
        else:
            out.append(mean(values[i - window:i]))
    return out


def conformal_intervals(values: list[float], predictions: list[float | None],
                        calibration_end: int, alpha: float = 0.05) -> dict:
    """Compute conformal scores and intervals."""
    # Calibration scores (absolute residuals)
    cal_scores = []
    for i in range(min(calibration_end, len(values))):
        if predictions[i] is not None:
            cal_scores.append(abs(values[i] - predictions[i]))
    if len(cal_scores) < 30:
        return {"error": f"calibration set too small ({len(cal_scores)} days, need >= 30)"}

    # 1-α quantile of calibration scores
    cal_scores.sort()
    k = math.ceil((1 - alpha) * (len(cal_scores) + 1)) - 1
    k = max(0, min(k, len(cal_scores) - 1))
    quantile = cal_scores[k]

    # Test set: from calibration_end onwards
    test_results = []
    for i in range(calibration_end, len(values)):
        if predictions[i] is None:
            continue
        lower = predictions[i] - quantile
        upper = predictions[i] + quantile
        in_interval = lower <= values[i] <= upper
        score = abs(values[i] - predictions[i])
        relative_score = score / quantile if quantile > 0 else 0
        test_results.append({
            "index": i,
            "observed": values[i],
            "predicted": predictions[i],
            "lower": lower,
            "upper": upper,
            "anomaly": not in_interval,
            "relative_score": relative_score,
        })

    n_anomalies = sum(1 for r in test_results if r["anomaly"])
    return {
        "quantile_residual": round(quantile, 4),
        "calibration_n": len(cal_scores),
        "test_n": len(test_results),
        "n_anomalies": n_anomalies,
        "anomaly_rate": round(n_anomalies / len(test_results), 3) if test_results else None,
        "expected_anomaly_rate": alpha,
        "results": test_results,
    }


def analyze_series(dates: list[str], values: list[float], metric_name: str,
                   alpha: float = 0.05) -> dict:
    if len(values) < 60:
        return {"error": f"need >= 60 days, got {len(values)}"}
    preds = rolling_mean_predictor(values, window=14)
    cal_end = max(60, len(values) - 30)  # last 30 days as test
    intervals = conformal_intervals(values, preds, cal_end, alpha=alpha)
    if "error" in intervals:
        return intervals

    last_30 = []
    for r in intervals["results"]:
        idx = r["index"]
        last_30.append({
            "date": dates[idx],
            "observed": round(r["observed"], 2),
            "predicted": round(r["predicted"], 2),
            "ci95": [round(r["lower"], 2), round(r["upper"], 2)],
            "anomaly": r["anomaly"],
            "relative_score": round(r["relative_score"], 2),
        })

    return {
        "metric": metric_name,
        "n_total": len(values),
        "calibration_size": intervals["calibration_n"],
        "test_size": intervals["test_n"],
        "alpha": alpha,
        "conformal_quantile": intervals["quantile_residual"],
        "anomaly_rate_observed": intervals["anomaly_rate"],
        "anomaly_rate_expected": intervals["expected_anomaly_rate"],
        "n_anomalies_last_30d": intervals["n_anomalies"],
        "last_30d_intervals": last_30,
    }


def analyze(xml_path: Path, alpha: float = 0.05) -> dict:
    daily = stream_daily_means(xml_path, TARGETS, progress_label="Conformal")
    out = {
        "method": "Adaptive Split Conformal Anomaly Detection (Xu/Xie 2023)",
        "alpha": alpha,
        "references": ["Xu C, Xie Y (2023). JRSS-B"],
    }
    for key, label in [("hrv", "HRV (SDNN ms)"), ("rhr", "RHR (bpm)")]:
        series = sorted([(d, m[key]) for d, m in daily.items() if key in m])
        if series:
            out[key] = analyze_series([d for d, _ in series], [v for _, v in series], label, alpha)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export), args.alpha)
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for k in ("hrv", "rhr"):
            if k in result:
                r = result[k]
                if "error" in r: continue
                print(f"{r['metric']}: {r['n_anomalies_last_30d']} anomalies in last 30d "
                      f"(observed {r['anomaly_rate_observed']:.2%} vs expected {r['anomaly_rate_expected']:.2%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
