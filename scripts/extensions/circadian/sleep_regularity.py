#!/usr/bin/env python3
"""
Sleep Regularity Index (SRI) — Phillips et al. 2017.

SRI quantifies the probability that an individual is in the same sleep/wake
state at two timepoints 24 hours apart, computed minute-by-minute and
averaged. Range: 0 (completely random) to 100 (perfectly regular).

Windred et al. 2024 (SLEEP) showed SRI predicts all-cause mortality
*independently of and more strongly than* total sleep duration in the UK
Biobank actigraphy cohort (HR for the lowest SRI quintile: 1.53 [1.41–1.66]).

Algorithm (Phillips 2017):
    For each minute m of the day across N study days:
        For each pair of consecutive days (d, d+1):
            agree(d, m) = 1 if state(d, m) == state(d+1, m) else 0
    SRI = (2 / (N_pairs * 1440)) * sum(agree(d, m)) - 100
    (rescaled so completely random = 0, perfect = 100)

States considered for SRI:
    1 = asleep (Apple's Asleep* / Core / Deep / REM)
    0 = awake or out-of-bed
    NaN = no data (excluded from agreement calc)

References:
  Phillips AJK et al. (2017). Irregular sleep/wake patterns are associated
    with poorer academic performance and delayed circadian and sleep/wake
    timing. Scientific Reports 7:3216.
  Windred DP et al. (2024). Sleep regularity is a stronger predictor of
    mortality risk than sleep duration. SLEEP 47(1):zsad253.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ASLEEP_VALUES = {
    "HKCategoryValueSleepAnalysisAsleep",
    "HKCategoryValueSleepAnalysisAsleepUnspecified",
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM",
}


def parse_sleep_intervals(xml_path: Path) -> list[tuple[datetime, datetime, int]]:
    """Yield (start, end, is_asleep) intervals from Apple Health sleep records."""
    intervals: list[tuple[datetime, datetime, int]] = []
    print(f"# Parsing sleep intervals from {xml_path}", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    n = 0
    for event, elem in context:
        if event != "end" or elem.tag != "Record":
            continue
        n += 1
        if elem.get("type") == "HKCategoryTypeIdentifierSleepAnalysis":
            try:
                # Apple format: "2026-05-16 22:30:00 +0900" -> need timezone-aware parsing
                start_raw = elem.get("startDate", "")
                end_raw = elem.get("endDate", "")
                start = _parse_apple_dt(start_raw)
                end = _parse_apple_dt(end_raw)
            except Exception:
                elem.clear()
                continue
            value = elem.get("value", "")
            is_asleep = 1 if value in ASLEEP_VALUES else 0
            intervals.append((start, end, is_asleep))
        elem.clear()
        if n % 200_000 == 0:
            root.clear()
    root.clear()
    print(f"# Done: {n:,} records, {len(intervals):,} sleep intervals", file=sys.stderr)
    return intervals


def _parse_apple_dt(s: str) -> datetime:
    """Parse Apple Health datetime strings like '2026-05-16 22:30:00 +0900'."""
    # Strip timezone for simplicity; SRI is local-time-of-day based.
    return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")


def build_per_minute_grid(intervals: list[tuple[datetime, datetime, int]]) -> dict[tuple[int, int, int, int, int], int]:
    """Map (year, month, day, hour, minute) -> state (0/1).

    A minute that has any "asleep" interval overlap is asleep. Otherwise if any
    other sleep record overlaps (e.g. InBed), state is 0 (awake/in-bed). If no
    overlap at all, the minute is absent from the dict (NaN).

    To avoid scaling pathologies, we only mark minutes belonging to overlapping
    intervals. The minute resolution is 1, so each interval contributes
    (end - start) // 60 + 1 minutes.
    """
    grid: dict[tuple[int, int, int, int, int], int] = {}
    for start, end, is_asleep in intervals:
        cur = start.replace(second=0, microsecond=0)
        while cur < end:
            key = (cur.year, cur.month, cur.day, cur.hour, cur.minute)
            if is_asleep:
                grid[key] = 1
            else:
                grid.setdefault(key, 0)
            cur += timedelta(minutes=1)
    return grid


def compute_sri(grid: dict, window_start: datetime, window_end: datetime) -> dict:
    """Compute SRI over the [window_start, window_end] (inclusive of start, exclusive of end_day+1)."""
    total_pairs = 0
    agreements = 0
    by_day_pairs = defaultdict(lambda: [0, 0])  # date -> [agreements, total]
    cur = window_start.replace(hour=0, minute=0, second=0, microsecond=0)
    while cur < window_end:
        next_day = cur + timedelta(days=1)
        for minute in range(1440):
            t = cur + timedelta(minutes=minute)
            t2 = next_day + timedelta(minutes=minute)
            k1 = (t.year, t.month, t.day, t.hour, t.minute)
            k2 = (t2.year, t2.month, t2.day, t2.hour, t2.minute)
            if k1 in grid and k2 in grid:
                total_pairs += 1
                if grid[k1] == grid[k2]:
                    agreements += 1
                    by_day_pairs[cur.strftime("%Y-%m-%d")][0] += 1
                by_day_pairs[cur.strftime("%Y-%m-%d")][1] += 1
        cur = next_day

    if total_pairs == 0:
        return {"error": "no aligned minute-pairs"}
    sri = 200 * agreements / total_pairs - 100
    daily = []
    for d, (agree, tot) in sorted(by_day_pairs.items()):
        if tot:
            daily.append({"date": d, "sri": round(200 * agree / tot - 100, 2),
                          "n_minutes": tot})

    return {
        "sri": round(sri, 2),
        "n_minute_pairs": total_pairs,
        "n_days_evaluated": len(by_day_pairs),
        "daily_sri_last_30": daily[-30:],
    }


def categorize_sri(sri: float) -> str:
    """Windred 2024 categorization (UK Biobank quintile cutoffs ~ 60/70/77/82)."""
    if sri >= 82:
        return "very_regular"
    if sri >= 77:
        return "regular"
    if sri >= 70:
        return "moderate"
    if sri >= 60:
        return "irregular"
    return "very_irregular"


def analyze(xml_path: Path, days_window: int = 90) -> dict:
    intervals = parse_sleep_intervals(xml_path)
    if not intervals:
        return {"method": "Sleep Regularity Index (Phillips 2017)",
                "error": "no sleep records found"}

    # Sort by start time
    intervals.sort(key=lambda x: x[0])
    grid = build_per_minute_grid(intervals)
    if not grid:
        return {"method": "Sleep Regularity Index (Phillips 2017)",
                "error": "minute grid empty"}

    # Use the last `days_window` days
    last_date = intervals[-1][1]
    window_start = last_date - timedelta(days=days_window)
    sri_result = compute_sri(grid, window_start, last_date)

    if "error" in sri_result:
        return {"method": "Sleep Regularity Index (Phillips 2017)", **sri_result}

    sri = sri_result["sri"]
    category = categorize_sri(sri)
    mortality_quintile = {
        "very_regular": "Q5 (most regular) — reference category",
        "regular": "Q4 — slightly elevated mortality risk vs Q5",
        "moderate": "Q3 — moderately elevated risk",
        "irregular": "Q2 — substantially elevated risk",
        "very_irregular": "Q1 (least regular) — HR 1.53 (95% CI 1.41-1.66) vs Q5 (Windred 2024)",
    }[category]

    return {
        "method": "Sleep Regularity Index (Phillips 2017)",
        "window_days": days_window,
        "window_dates": [window_start.strftime("%Y-%m-%d"), last_date.strftime("%Y-%m-%d")],
        "sri": sri,
        "category": category,
        "windred_2024_mortality_quintile": mortality_quintile,
        "n_minute_pairs_evaluated": sri_result["n_minute_pairs"],
        "n_days_in_window": sri_result["n_days_evaluated"],
        "daily_sri_last_30": sri_result["daily_sri_last_30"],
        "interpretation": _interpret(sri, category),
        "references": [
            "Phillips AJK et al. (2017). Sci Rep 7:3216",
            "Windred DP et al. (2024). SLEEP 47(1):zsad253",
        ],
    }


def _interpret(sri: float, cat: str) -> str:
    if cat == "very_regular":
        return f"SRI={sri:.1f} → Very regular sleep schedule. Lowest mortality risk per Windred 2024 (UK Biobank)."
    if cat == "regular":
        return f"SRI={sri:.1f} → Regular schedule. Within healthy range."
    if cat == "moderate":
        return f"SRI={sri:.1f} → Moderately regular. Hardening sleep onset / offset times within ±60 min would move you to the more-protective quintile."
    if cat == "irregular":
        return f"SRI={sri:.1f} → Irregular schedule. Sleep onset/offset variability is substantial. Aim to anchor wake time first; sleep time will follow."
    return f"SRI={sri:.1f} → Very irregular schedule. Hazard ratio 1.53 (95% CI 1.41-1.66) for all-cause mortality vs. most regular quintile (Windred 2024). Highest-leverage intervention: fixed wake time."


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True, help="Path to Apple Health export.xml")
    p.add_argument("--days", type=int, default=90, help="Window of recent days to evaluate (default: 90)")
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export), days_window=args.days)
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "error" in result:
            print(f"error: {result['error']}")
            return 1
        print(f"Sleep Regularity Index (Phillips 2017)")
        print(f"Window: {result['window_dates'][0]} → {result['window_dates'][1]} ({result['window_days']} days)")
        print(f"SRI: {result['sri']:.1f} ({result['category']})")
        print(f"Mortality quintile: {result['windred_2024_mortality_quintile']}")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
