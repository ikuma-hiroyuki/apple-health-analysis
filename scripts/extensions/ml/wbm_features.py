#!/usr/bin/env python3
"""
Apple WBM-inspired behavioral feature taxonomy.

Reproduces (hand-crafted) the family of features Apple's Wearable Behavior
Model was shown to learn — without requiring the proprietary FM weights:
  - Sample entropy of daily steps
  - Interdaily Stability (IS) and Intradaily Variability (IV) of activity
  - Goncalves-style rest-activity rhythm (RA) metrics (L5 / M10)
  - Behavioral regularity index (BRI) = standard deviation of intraday
    activity profiles across days

References:
  Apple ML Research (2025). Beyond Sensor Data: Foundation Models of
    Behavioral Data from Wearables. arXiv:2507.00191 (ICML 2025).
  Goncalves BSB et al. (2014). A fresh look at the use of nonparametric
    analysis in actimetry. Sleep Med Rev 20:84-91.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.xml_stream import stream_daily_means, stream_hourly_means  # noqa: E402

DAILY_TARGET = {"HKQuantityTypeIdentifierStepCount": "steps"}
HOURLY_TARGET = "HKQuantityTypeIdentifierStepCount"


def sample_entropy(values: list[float], m: int = 2, r_factor: float = 0.2) -> float:
    if len(values) < m + 2:
        return 0
    sd = stdev(values) if len(values) > 1 else 1
    r = r_factor * sd
    if r == 0:
        return 0

    def _count(m_val):
        count = 0
        for i in range(len(values) - m_val):
            for j in range(i + 1, len(values) - m_val):
                if all(abs(values[i + k] - values[j + k]) <= r for k in range(m_val)):
                    count += 1
        return count

    A = _count(m + 1)
    B = _count(m)
    if A == 0 or B == 0:
        return 0
    return -math.log(A / B)


def compute_is_iv(hourly_means: list[float]) -> tuple[float, float]:
    """IS/IV from Witting 1990 formulation, hourly bins."""
    n = len(hourly_means)
    if n < 48 or n % 24 != 0:
        n = (n // 24) * 24
        hourly_means = hourly_means[:n]
        if n < 48:
            return 0, 0
    mean_all = mean(hourly_means)
    days = n // 24
    # Hourly mean across days
    hour_means = [mean(hourly_means[h::24]) for h in range(24)]
    # IS = variance of hour profile / total variance
    var_total = sum((v - mean_all) ** 2 for v in hourly_means) / n
    var_hour = sum((h - mean_all) ** 2 for h in hour_means) / 24
    is_val = var_hour / var_total if var_total > 0 else 0

    # IV = mean squared first difference / total variance
    diffs = [(hourly_means[i] - hourly_means[i - 1]) ** 2 for i in range(1, n)]
    iv_val = sum(diffs) / ((n - 1) * var_total) if var_total > 0 else 0
    return is_val, iv_val


def goncalves_ra(hourly_means: list[float]) -> dict:
    """L5 (least active 5h) and M10 (most active 10h) + RA."""
    n = len(hourly_means)
    if n < 24:
        return {"L5": None, "M10": None, "RA": None}
    days = n // 24
    avg_profile = [mean(hourly_means[h::24]) for h in range(24)]
    # L5: minimum of 5-hour rolling mean
    l5 = min(mean(avg_profile[i:i + 5] if i + 5 <= 24
                  else avg_profile[i:] + avg_profile[:i + 5 - 24])
             for i in range(24))
    m10 = max(mean(avg_profile[i:i + 10] if i + 10 <= 24
                   else avg_profile[i:] + avg_profile[:i + 10 - 24])
              for i in range(24))
    ra = (m10 - l5) / (m10 + l5) if (m10 + l5) > 0 else 0
    return {"L5": round(l5, 1), "M10": round(m10, 1), "RA": round(ra, 3)}


def analyze(xml_path: Path) -> dict:
    daily = stream_daily_means(xml_path, DAILY_TARGET, progress_label="WBM features")
    series = sorted([(d, m["steps"]) for d, m in daily.items() if "steps" in m])
    if len(series) < 30:
        return {"method": "Apple WBM-inspired features",
                "error": f"need >= 30 days, got {len(series)}"}

    step_values = [v for _, v in series]
    sample_ent = sample_entropy(step_values, m=2, r_factor=0.2)

    # Hourly aggregation
    hourly_dict = stream_hourly_means(xml_path, HOURLY_TARGET, progress_label="WBM hourly")
    # Build hourly time series for last 14 days
    if hourly_dict:
        keys = sorted(hourly_dict.keys())[-336:]  # 14 days × 24 h
        hourly_values = [sum(hourly_dict[k]) for k in keys]
    else:
        hourly_values = []

    is_val, iv_val = compute_is_iv(hourly_values) if hourly_values else (0, 0)
    ra_metrics = goncalves_ra(hourly_values)

    # Behavioral regularity index: SD of daily profile shape
    if len(hourly_values) >= 24:
        days = len(hourly_values) // 24
        profile_sds = []
        for h in range(24):
            day_vals = hourly_values[h::24]
            if len(day_vals) > 1:
                profile_sds.append(stdev(day_vals))
        bri = mean(profile_sds) if profile_sds else None
    else:
        bri = None

    return {
        "method": "Apple WBM-inspired features (Apple ML 2025)",
        "n_days_examined": len(series),
        "n_hours_examined": len(hourly_values),
        "step_sample_entropy": round(sample_ent, 3),
        "interdaily_stability_IS": round(is_val, 3),
        "intradaily_variability_IV": round(iv_val, 3),
        "goncalves": ra_metrics,
        "behavioral_regularity_index_sd_steps_per_hour": round(bri, 1) if bri is not None else None,
        "interpretation": _interpret(sample_ent, is_val, iv_val, ra_metrics),
        "references": [
            "Apple ML Research (2025). arXiv:2507.00191 ICML 2025",
            "Goncalves BSB et al. (2014). Sleep Med Rev 20:84-91",
        ],
    }


def _interpret(se: float, is_v: float, iv_v: float, ra: dict) -> str:
    parts = []
    if se < 1:
        parts.append(f"Step entropy {se:.2f} (low complexity / routine activity)")
    elif se < 2:
        parts.append(f"Step entropy {se:.2f} (moderate complexity)")
    else:
        parts.append(f"Step entropy {se:.2f} (high complexity)")
    if ra.get("RA") is not None:
        parts.append(f"Rhythm amplitude RA={ra['RA']:.3f}")
    return ". ".join(parts) + "."


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True)
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export))
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "error" in result:
            print(f"error: {result['error']}"); return 1
        print(f"WBM features: SE={result['step_sample_entropy']}, IS={result['interdaily_stability_IS']}, IV={result['intradaily_variability_IV']}")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
