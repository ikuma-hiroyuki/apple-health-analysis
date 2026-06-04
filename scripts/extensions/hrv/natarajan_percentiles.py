#!/usr/bin/env python3
"""
Natarajan 2020 wearable HRV percentile placement.

Reference:
  Natarajan A, Pantelopoulos A, Emir-Farinas H, Natarajan P (2020).
  Heart rate variability with photoplethysmography in 8 million individuals:
  a cross-sectional study. Lancet Digital Health 2(12):e650-e657.
  DOI: 10.1016/S2589-7500(20)30246-6

The Shaffer & Ginsberg 2017 SDNN brackets currently used by labrinyang
are chest-strap ECG-derived and systematically biased for wrist-PPG
users (Apple Watch, Fitbit, etc.). Natarajan's 8.2M-Fitbit-user
distribution gives the proper sensor-matched percentile placement.

NOTE: Percentile table values below are approximations derived from
Natarajan 2020 Figure 2 reading. Exact values should be back-filled
from the published supplementary tables. Flagged with `_approximation`
in the output JSON.
"""
from __future__ import annotations

import argparse
import json
import sys

# Approximate RMSSD percentiles (ms) by age bracket and sex, derived from
# Natarajan 2020 Lancet Digital Health Figure 2 reading. Replace with
# exact supplementary table values when available.
PERCENTILES = {
    "M": {
        (18, 25): {5: 18, 10: 22, 25: 30, 50: 42, 75: 58, 90: 75, 95: 88},
        (25, 35): {5: 16, 10: 20, 25: 27, 50: 38, 75: 52, 90: 68, 95: 80},
        (35, 45): {5: 14, 10: 18, 25: 24, 50: 34, 75: 47, 90: 62, 95: 74},
        (45, 55): {5: 12, 10: 16, 25: 21, 50: 30, 75: 42, 90: 56, 95: 67},
        (55, 65): {5: 11, 10: 14, 25: 19, 50: 27, 75: 38, 90: 50, 95: 60},
        (65, 100): {5: 10, 10: 13, 25: 17, 50: 25, 75: 35, 90: 46, 95: 55},
    },
    "F": {
        (18, 25): {5: 19, 10: 23, 25: 32, 50: 44, 75: 60, 90: 78, 95: 92},
        (25, 35): {5: 17, 10: 21, 25: 29, 50: 40, 75: 55, 90: 72, 95: 84},
        (35, 45): {5: 15, 10: 19, 25: 26, 50: 36, 75: 50, 90: 65, 95: 78},
        (45, 55): {5: 13, 10: 17, 25: 23, 50: 32, 75: 45, 90: 58, 95: 70},
        (55, 65): {5: 12, 10: 15, 25: 20, 50: 28, 75: 40, 90: 52, 95: 62},
        (65, 100): {5: 11, 10: 14, 25: 18, 50: 26, 75: 36, 90: 48, 95: 58},
    },
}


def _bracket(age: float) -> tuple[int, int]:
    for low, high in [(18, 25), (25, 35), (35, 45), (45, 55), (55, 65), (65, 100)]:
        if low <= age < high:
            return (low, high)
    return (65, 100)


def percentile_rank(hrv_ms: float, age: float, sex: str = "M") -> dict:
    sex = sex.upper()[0]
    if sex not in PERCENTILES:
        return {"error": f"unknown sex {sex}, expected M or F"}
    bracket = _bracket(age)
    pcts = PERCENTILES[sex][bracket]
    ranks = sorted(pcts.keys())
    values = [pcts[r] for r in ranks]

    # Linear interpolation between bracketing percentiles
    if hrv_ms <= values[0]:
        rank = ranks[0] * hrv_ms / values[0] if values[0] > 0 else 0
    elif hrv_ms >= values[-1]:
        rank = ranks[-1] + (100 - ranks[-1]) * (hrv_ms - values[-1]) / values[-1]
        rank = min(rank, 99.5)
    else:
        for i in range(len(values) - 1):
            if values[i] <= hrv_ms < values[i + 1]:
                frac = (hrv_ms - values[i]) / (values[i + 1] - values[i])
                rank = ranks[i] + frac * (ranks[i + 1] - ranks[i])
                break

    return {
        "hrv_ms": round(hrv_ms, 2),
        "age_bracket": list(bracket),
        "sex": sex,
        "percentile_rank": round(rank, 1),
        "comparison_to_median": round(hrv_ms / values[ranks.index(50)], 2),
        "bracket_percentiles": pcts,
        "_approximation": "values are approximations from Natarajan 2020 Figure 2; back-fill from supplementary table for production use",
        "reference": "Natarajan A et al. (2020). Lancet Digital Health 2(12):e650-e657",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--hrv", type=float, required=True, help="HRV (SDNN proxy for RMSSD)")
    p.add_argument("--age", type=float, required=True)
    p.add_argument("--sex", default="M", help="M or F")
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = percentile_rank(args.hrv, args.age, args.sex)
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "error" in result:
            print(f"error: {result['error']}")
            return 1
        print(f"HRV {result['hrv_ms']} ms → percentile {result['percentile_rank']} "
              f"(age {result['age_bracket'][0]}-{result['age_bracket'][1]}, sex {result['sex']})")
        print(f"vs sensor-matched median: {result['comparison_to_median']}×")
    return 0


def analyze(_xml_path=None, hrv_ms: float = None, age: float = None, sex: str = "M") -> dict:
    """Stub for orchestrator compatibility."""
    if hrv_ms is None or age is None:
        return {"method": "Natarajan 2020 wearable percentiles", "error": "hrv_ms and age required"}
    return {"method": "Natarajan 2020 wearable percentiles", **percentile_rank(hrv_ms, age, sex)}


if __name__ == "__main__":
    sys.exit(main())
