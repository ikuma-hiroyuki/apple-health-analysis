#!/usr/bin/env python3
"""
Polarized vs. Pyramidal vs. Threshold Training Intensity Distribution.

Computes the 3-zone time-in-zone classification (LIT/MIT/HIT) from Apple
Watch workout heart-rate samples, then classifies the user's overall
training distribution per Seiler 80/20 and Stöggl/Sperlich 2014:

  - Polarized    : LIT >= 75%, HIT >= 15%, MIT < 10%
  - Pyramidal    : LIT > MIT > HIT, MIT > 10%
  - Threshold    : MIT >= 35%
  - HIT-dominant : HIT > 35%
  - Sedentary    : insufficient HIT or MIT

Three-zone boundaries (LT1 / LT2 proxies via %HRmax, since lactate
thresholds aren't measured by Apple Watch):
  LIT  : HR <  75% HRmax  (Below LT1, fat-oxidation dominant)
  MIT  : 75-87.5% HRmax   (Between LT1 and LT2, tempo/threshold)
  HIT  : HR >= 87.5% HRmax (Above LT2, VO2 Max stimulus)

References:
  Stöggl T, Sperlich B (2014). Polarized training has greater impact on
    key endurance variables than threshold, high intensity, or high
    volume training. Front Physiol 5:33.
  Rosenblat MA et al. (2024). The Effect of Endurance Training
    Periodisation on V̇O2max and Endurance Performance. Sports Med
    54(10):2559-2576.
  Seiler S (2010). What is best practice for training intensity and
    duration distribution in endurance athletes? Int J Sports Physiol
    Perform 5(3):276-291.
  Tanaka H et al. (2001). Age-predicted maximal heart rate revisited.
    JACC 37(1):153-156.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterator


# %HRmax cutoffs for 3-zone classification
LIT_UPPER = 0.75   # below this = Low Intensity
MIT_UPPER = 0.875  # below this = Moderate; above this = High Intensity

POLARIZED_RULES = {
    "polarized": {"min_lit": 0.75, "min_hit": 0.15, "max_mit": 0.10},
    "threshold": {"min_mit": 0.35},
    "hit_dominant": {"min_hit": 0.35},
}


def tanaka_max_hr(age_years: float) -> float:
    """Tanaka et al. 2001 max-HR estimate; valid for adults 18-75."""
    return 208 - 0.7 * age_years


def iter_workout_hr(xml_path: Path) -> Iterator[tuple[str, float, float]]:
    """Yield (workout_uuid, start_unix_ts, hr_value) tuples.

    Apple Health emits HR samples linked to Workout records via
    <MetadataEntry key="HKAssociatedWorkoutDuration"> or via the
    InstantaneousBeatsPerMinute sub-elements of Workout. The reliable
    cross-version path is to keep a Workout time-window stack and tag
    HKQuantityTypeIdentifierHeartRate records that fall inside any
    open workout window.
    """
    # Build workout windows in a first pass (lightweight: only Workout tags).
    windows: list[tuple[float, float, str]] = []
    print(f"# Phase 1/2: scanning workouts in {xml_path}", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    for event, elem in context:
        if event == "end" and elem.tag == "Workout":
            try:
                start = datetime.fromisoformat(elem.get("startDate", "").replace(" +", "+").rsplit(" ", 1)[0]).timestamp()
                end = datetime.fromisoformat(elem.get("endDate", "").replace(" +", "+").rsplit(" ", 1)[0]).timestamp()
            except ValueError:
                elem.clear()
                continue
            uuid = elem.get("startDate", "") + "|" + elem.get("workoutActivityType", "")
            windows.append((start, end, uuid))
            elem.clear()
        elif event == "end" and elem.tag == "Record":
            elem.clear()
    root.clear()
    print(f"#   found {len(windows):,} workouts", file=sys.stderr)
    windows.sort()

    # Second pass: HR samples; tag those falling inside any workout window.
    # Use a sliding pointer into the sorted window list for O(n log m).
    print(f"# Phase 2/2: matching HR samples to workouts", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    n_hr = 0
    for event, elem in context:
        if event != "end" or elem.tag != "Record":
            continue
        if elem.get("type") == "HKQuantityTypeIdentifierHeartRate":
            try:
                ts = datetime.fromisoformat(elem.get("startDate", "").replace(" +", "+").rsplit(" ", 1)[0]).timestamp()
                hr = float(elem.get("value", ""))
            except (ValueError, TypeError):
                elem.clear()
                continue
            # Binary search would be cleaner; linear scan is fine for 1M samples.
            for ws, we, uuid in windows:
                if ws <= ts <= we:
                    yield uuid, ts, hr
                    break
                if ws > ts:
                    break
            n_hr += 1
            if n_hr % 100_000 == 0:
                root.clear()
                print(f"#   processed {n_hr:,} HR samples", file=sys.stderr)
        elem.clear()
    root.clear()


def classify_distribution(lit_pct: float, mit_pct: float, hit_pct: float) -> str:
    if (
        lit_pct >= POLARIZED_RULES["polarized"]["min_lit"]
        and hit_pct >= POLARIZED_RULES["polarized"]["min_hit"]
        and mit_pct <= POLARIZED_RULES["polarized"]["max_mit"]
    ):
        return "polarized"
    if hit_pct >= POLARIZED_RULES["hit_dominant"]["min_hit"]:
        return "hit_dominant"
    if mit_pct >= POLARIZED_RULES["threshold"]["min_mit"]:
        return "threshold"
    if hit_pct < 0.05 and mit_pct < 0.10:
        return "low_intensity_dominant"
    return "pyramidal"


def analyze(xml_path: Path, age_years: float) -> dict:
    max_hr = tanaka_max_hr(age_years)
    lit_cut = max_hr * LIT_UPPER
    mit_cut = max_hr * MIT_UPPER

    counts = {"LIT": 0, "MIT": 0, "HIT": 0}
    by_workout: dict[str, dict[str, int]] = defaultdict(lambda: {"LIT": 0, "MIT": 0, "HIT": 0})

    for uuid, _ts, hr in iter_workout_hr(xml_path):
        if hr < lit_cut:
            zone = "LIT"
        elif hr < mit_cut:
            zone = "MIT"
        else:
            zone = "HIT"
        counts[zone] += 1
        by_workout[uuid][zone] += 1

    total = sum(counts.values()) or 1
    lit_pct = counts["LIT"] / total
    mit_pct = counts["MIT"] / total
    hit_pct = counts["HIT"] / total
    classification = classify_distribution(lit_pct, mit_pct, hit_pct)

    # Workout-level histogram
    workout_classes: dict[str, int] = defaultdict(int)
    for uuid, zc in by_workout.items():
        wt = sum(zc.values()) or 1
        wcls = classify_distribution(zc["LIT"] / wt, zc["MIT"] / wt, zc["HIT"] / wt)
        workout_classes[wcls] += 1

    return {
        "method": "Polarized Intensity Distribution (Seiler / Stöggl 2014)",
        "tanaka_max_hr_bpm": round(max_hr, 1),
        "zone_thresholds_bpm": {
            "LIT_upper": round(lit_cut, 1),
            "MIT_upper": round(mit_cut, 1),
        },
        "total_hr_samples_in_workouts": total,
        "time_in_zone_pct": {
            "LIT_pct": round(lit_pct * 100, 2),
            "MIT_pct": round(mit_pct * 100, 2),
            "HIT_pct": round(hit_pct * 100, 2),
        },
        "classification": classification,
        "vs_polarized_target": {
            "LIT_target": "≥75%",
            "MIT_target": "<10%",
            "HIT_target": "≥15%",
            "LIT_gap_pct": round((lit_pct - 0.75) * 100, 1),
            "MIT_gap_pct": round((mit_pct - 0.10) * 100, 1),
            "HIT_gap_pct": round((hit_pct - 0.15) * 100, 1),
        },
        "workout_class_histogram": dict(workout_classes),
        "n_workouts_with_hr": len(by_workout),
        "interpretation": _interpret(classification, lit_pct, mit_pct, hit_pct),
        "references": [
            "Stöggl T, Sperlich B (2014). Front Physiol 5:33",
            "Seiler S (2010). IJSPP 5(3):276-291",
            "Rosenblat MA et al. (2024). Sports Med 54(10):2559-2576",
        ],
    }


def _interpret(cls: str, lit: float, mit: float, hit: float) -> str:
    if cls == "polarized":
        return f"Polarized distribution (LIT {lit*100:.0f}% / MIT {mit*100:.0f}% / HIT {hit*100:.0f}%). Matches Seiler 80/20 target for endurance VO2 Max gains."
    if cls == "hit_dominant":
        return f"HIT-dominant distribution. High overtraining risk; consider increasing LIT volume."
    if cls == "threshold":
        return f"Threshold distribution (MIT {mit*100:.0f}%). 2024 meta (Rosenblat) shows threshold yields smaller VO2 Max gains than polarized in trained endurance athletes."
    if cls == "low_intensity_dominant":
        return f"Low-intensity-dominant distribution (LIT {lit*100:.0f}%, HIT only {hit*100:.0f}%). Stöggl 2014 'high-volume LIT' group showed smallest VO2 Max gains. Adding HIT (Norwegian 4×4 etc.) likely breaks the plateau."
    return f"Pyramidal distribution (LIT {lit*100:.0f}% / MIT {mit*100:.0f}% / HIT {hit*100:.0f}%). Acceptable but polarized superior for VO2 Max gains in trained endurance athletes."


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True, help="Path to Apple Health export.xml")
    p.add_argument("--age", type=float, required=True, help="User age in years (for Tanaka max-HR estimate)")
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export), args.age)
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Tanaka max HR: {result['tanaka_max_hr_bpm']:.0f} bpm")
        print(f"Zone thresholds: LIT < {result['zone_thresholds_bpm']['LIT_upper']:.0f} | MIT < {result['zone_thresholds_bpm']['MIT_upper']:.0f} | HIT ≥")
        tiz = result["time_in_zone_pct"]
        print(f"Time in zone: LIT {tiz['LIT_pct']:.1f}% | MIT {tiz['MIT_pct']:.1f}% | HIT {tiz['HIT_pct']:.1f}%")
        print(f"Classification: {result['classification']}")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
