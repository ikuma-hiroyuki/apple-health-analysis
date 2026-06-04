#!/usr/bin/env python3
"""
Social Jet Lag (SJL) + Mid-Sleep on Free days, sleep-corrected (MSFsc).

Computes:
  - Mid-sleep on weekdays (MSW) and free days (MSF)
  - Sleep-corrected MSFsc = MSF − 0.5 × (SD_free − weekly_avg_SD)
  - SJL = |MSF − MSW|

For freelancers without a fixed weekday/free-day pattern, uses k-means
clustering of sleep midpoints (k=2) to split into "early" and "late"
days as proxy.

References:
  Wittmann M et al. (2006). Social jetlag: misalignment of biological
    and social time. Chronobiol Int 23(1-2):497-509.
  Roenneberg T et al. (2007). Epidemiology of the human circadian clock.
    Sleep Med Rev 11(6):429-438.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, stdev


ASLEEP_VALUES = {
    "HKCategoryValueSleepAnalysisAsleep",
    "HKCategoryValueSleepAnalysisAsleepUnspecified",
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM",
}


def parse_sleep_nights(xml_path: Path) -> list[dict]:
    """Per-night dict: {date, onset, offset, midpoint_hours, duration_h, weekday}"""
    intervals = []
    print(f"# Parsing sleep intervals (SJL)", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    n = 0
    for event, elem in context:
        if event != "end" or elem.tag != "Record":
            continue
        n += 1
        if elem.get("type") == "HKCategoryTypeIdentifierSleepAnalysis" and elem.get("value") in ASLEEP_VALUES:
            try:
                start = datetime.strptime(elem.get("startDate", "")[:19], "%Y-%m-%d %H:%M:%S")
                end = datetime.strptime(elem.get("endDate", "")[:19], "%Y-%m-%d %H:%M:%S")
            except Exception:
                elem.clear(); continue
            intervals.append((start, end))
        elem.clear()
        if n % 200_000 == 0:
            root.clear()
    root.clear()

    if not intervals:
        return []

    # Group intervals into "nights" (18:00 — next 18:00 window)
    intervals.sort()
    nights = []
    cur_night = None
    for start, end in intervals:
        # Assign night key = date of bedtime (or previous day if before noon)
        ref = start if start.hour >= 18 else start - timedelta(days=1)
        key = ref.date()
        if cur_night and cur_night["date"] == key:
            cur_night["onsets"].append(start)
            cur_night["offsets"].append(end)
        else:
            if cur_night:
                nights.append(cur_night)
            cur_night = {"date": key, "onsets": [start], "offsets": [end]}
    if cur_night:
        nights.append(cur_night)

    results = []
    for n_dict in nights:
        onset = min(n_dict["onsets"])
        offset = max(n_dict["offsets"])
        duration_h = (offset - onset).total_seconds() / 3600
        midpoint = onset + (offset - onset) / 2
        # Express midpoint as hours past midnight (with wrap)
        mid_hours = midpoint.hour + midpoint.minute / 60 + midpoint.second / 3600
        if midpoint.date() != onset.date():
            mid_hours += 24
        results.append({
            "date": n_dict["date"].isoformat(),
            "weekday": n_dict["date"].weekday(),
            "onset_iso": onset.isoformat(),
            "offset_iso": offset.isoformat(),
            "duration_h": round(duration_h, 2),
            "midpoint_h": round(mid_hours, 3),
        })
    return results


def analyze(xml_path: Path) -> dict:
    nights = parse_sleep_nights(xml_path)
    if len(nights) < 28:
        return {"method": "Social Jet Lag (Wittmann 2006)",
                "error": f"need >= 28 sleep nights, got {len(nights)}"}

    # Use last 8 weeks for stability
    recent = nights[-56:]
    midpoints = [n["midpoint_h"] for n in recent]
    durations = [n["duration_h"] for n in recent]

    # Cluster by midpoint into 2 groups: "early" and "late"
    median_mid = sorted(midpoints)[len(midpoints) // 2]
    early = [n for n in recent if n["midpoint_h"] <= median_mid]
    late = [n for n in recent if n["midpoint_h"] > median_mid]

    if not early or not late:
        return {"method": "Social Jet Lag",
                "error": "could not bipartition midpoints"}

    early_mid = mean(n["midpoint_h"] for n in early)
    late_mid = mean(n["midpoint_h"] for n in late)
    early_dur = mean(n["duration_h"] for n in early)
    late_dur = mean(n["duration_h"] for n in late)
    avg_dur = mean(durations)

    msf_sc = late_mid - 0.5 * (late_dur - avg_dur)
    sjl = abs(late_mid - early_mid)

    chronotype = "early" if msf_sc < 3 else ("intermediate" if msf_sc < 5 else "late")

    return {
        "method": "Social Jet Lag + MSFsc (Wittmann 2006 / Roenneberg 2007)",
        "n_nights": len(recent),
        "midpoint_early_cluster_h": round(early_mid, 2),
        "midpoint_late_cluster_h": round(late_mid, 2),
        "avg_duration_h": round(avg_dur, 2),
        "msfsc_h": round(msf_sc, 2),
        "chronotype": chronotype,
        "social_jet_lag_h": round(sjl, 2),
        "n_early_days": len(early),
        "n_late_days": len(late),
        "interpretation": (
            f"Mid-sleep on 'late' days: {late_mid:.2f}h, on 'early' days: {early_mid:.2f}h. "
            f"Social jet lag: {sjl:.2f}h. Chronotype (MSFsc): {chronotype} ({msf_sc:.2f}h). "
            f"{'No appreciable misalignment.' if sjl < 1 else 'Approximately ' + str(round(sjl, 1)) + 'h of weekly time-zone shift.'}"
        ),
        "references": [
            "Wittmann M et al. (2006). Chronobiol Int 23(1-2):497-509",
            "Roenneberg T et al. (2007). Sleep Med Rev 11(6):429-438",
        ],
    }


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
        print(f"SJL: {result['social_jet_lag_h']}h | Chronotype: {result['chronotype']} (MSFsc {result['msfsc_h']}h)")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
