#!/usr/bin/env python3
"""
Norwegian 4×4 HIIT Protocol detector.

Identifies whether the user has performed the Helgerud 4×4 protocol:
  4 × (4 min @ ≥85% HRmax) interspersed with 3 min @ ~60-70% HRmax.

Detection rule (per workout):
  Number of contiguous ≥4-min windows where HR ≥ 0.85 * Tanaka max-HR ≥ 4.

Reports: per-week count of qualifying sessions over the last 4 weeks.

References:
  Helgerud J et al. (2007). Aerobic high-intensity intervals improve VO2max
    more than moderate training. MSSE 39(4):665-671.
  Milanović Z et al. (2015). Effectiveness of HIIT vs MICT in adults.
    Sports Med 45(10):1469-1481.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, date as date_cls, timedelta
from pathlib import Path


HIIT_THRESHOLD = 0.85
HIIT_WINDOW_SECONDS = 4 * 60
REQUIRED_HIGH_BLOCKS = 4


def analyze(xml_path: Path, age: float) -> dict:
    max_hr = 208 - 0.7 * age
    threshold_bpm = max_hr * HIIT_THRESHOLD

    workouts = []
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    print(f"# Norwegian 4x4 detector", file=sys.stderr)
    n = 0
    for event, elem in context:
        if event != "end":
            continue
        if elem.tag == "Workout":
            try:
                s = datetime.strptime(elem.get("startDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
                e = datetime.strptime(elem.get("endDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                elem.clear(); continue
            workouts.append({"start": s, "end": e, "date": elem.get("startDate", "")[:10],
                             "samples": []})
            elem.clear()
        elif elem.tag == "Record" and elem.get("type") == "HKQuantityTypeIdentifierHeartRate":
            n += 1
            try:
                ts = datetime.strptime(elem.get("startDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
                hr = float(elem.get("value", ""))
            except (ValueError, TypeError):
                elem.clear(); continue
            for w in workouts:
                if w["start"] <= ts <= w["end"]:
                    w["samples"].append((ts, hr))
                    break
            elem.clear()
            if n % 200_000 == 0:
                root.clear()
        else:
            elem.clear()
    root.clear()

    # Detect 4x4 within each workout
    qualifying = []
    for w in workouts:
        if not w["samples"]:
            continue
        w["samples"].sort()
        # Find contiguous high-HR blocks ≥ 4 min
        blocks = 0
        block_start = None
        last_ts = None
        for ts, hr in w["samples"]:
            if hr >= threshold_bpm:
                if block_start is None:
                    block_start = ts
                last_ts = ts
            else:
                if block_start is not None and last_ts - block_start >= HIIT_WINDOW_SECONDS:
                    blocks += 1
                block_start = None
        if block_start is not None and last_ts - block_start >= HIIT_WINDOW_SECONDS:
            blocks += 1
        if blocks >= REQUIRED_HIGH_BLOCKS:
            qualifying.append({"date": w["date"], "high_intensity_blocks": blocks})

    # Group by week (ISO calendar)
    by_week = defaultdict(int)
    for q in qualifying:
        d = date_cls.fromisoformat(q["date"])
        iso = d.isocalendar()
        by_week[f"{iso[0]}-W{iso[1]:02d}"] += 1

    sorted_weeks = sorted(by_week.keys())
    last_4_weeks = sorted_weeks[-4:] if sorted_weeks else []
    sessions_last_4w = sum(by_week[w] for w in last_4_weeks)

    return {
        "method": "Norwegian 4×4 HIIT detector (Helgerud 2007)",
        "max_hr_tanaka": round(max_hr, 1),
        "high_intensity_threshold_bpm": round(threshold_bpm, 1),
        "total_workouts_examined": len(workouts),
        "n_qualifying_sessions": len(qualifying),
        "sessions_per_week": dict(by_week),
        "sessions_last_4_weeks": sessions_last_4w,
        "meets_recommendation_2x_per_week": sessions_last_4w >= 8,
        "qualifying_recent": qualifying[-10:],
        "interpretation": _interpret(sessions_last_4w),
        "references": [
            "Helgerud J et al. (2007). MSSE 39(4):665-671",
            "Milanović Z et al. (2015). Sports Med 45(10):1469-1481",
        ],
    }


def _interpret(n: int) -> str:
    if n >= 8:
        return f"{n} qualifying Norwegian 4×4 sessions in last 4 weeks (≥2/week recommended). VO2 Max gains expected within 8 weeks per Helgerud 2007."
    if n >= 4:
        return f"{n} qualifying sessions in last 4 weeks. Below the 2×/week recommendation but a foundation is forming."
    if n > 0:
        return f"{n} qualifying session(s) in last 4 weeks. Insufficient HIT stimulus for VO2 Max gains."
    return "0 qualifying Norwegian 4×4 sessions detected. To break a VO2 Max plateau, add 2× per week of 4×4-min @ ≥85% HRmax."


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True)
    p.add_argument("--age", type=float, required=True)
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export), args.age)
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Norwegian 4×4 detector — {result['n_qualifying_sessions']} qualifying / "
              f"{result['total_workouts_examined']} workouts")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
