#!/usr/bin/env python3
"""
EWMA Acute:Chronic Workload Ratio (ACWR).

Computes daily TRIMP from workout HR samples, then derives ACWR =
acute_EWMA(7d) / chronic_EWMA(28d). Williams 2017 EWMA formulation
detects load spikes more sensitively than rolling-average.

Injury-risk zones (Gabbett 2016 / IOC consensus 2016):
  ACWR < 0.8  : undertrained / underloaded
  0.8 - 1.3   : sweet spot
  1.3 - 1.5   : caution
  > 1.5       : elevated injury risk

TRIMP calculation (Banister 1991, Edwards method):
  TRIMP = sum(minutes_in_zone_i * zone_weight_i) where zone_weight is
  1..5 for zones 1..5.

References:
  Williams S et al. (2017). BJSM 51(3):209-210.
  Gabbett TJ (2016). BJSM 50(5):273-280.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.ewma import ewma  # noqa: E402

ACUTE_DAYS = 7
CHRONIC_DAYS = 28


def tanaka_max_hr(age: float) -> float:
    return 208 - 0.7 * age


def trimp_zone_weight(hr: float, max_hr: float) -> int:
    """Edwards 5-zone weighting (zone 1=1, ..., zone 5=5)."""
    pct = hr / max_hr
    if pct < 0.6: return 1
    if pct < 0.7: return 2
    if pct < 0.8: return 3
    if pct < 0.9: return 4
    return 5


def parse_workout_trimp(xml_path: Path, max_hr: float) -> dict[str, float]:
    """Per-day TRIMP sum."""
    daily_trimp: dict[str, float] = defaultdict(float)
    n = 0
    print(f"# Parsing workouts + HR samples", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    workout_windows = []
    for event, elem in context:
        if event != "end":
            continue
        if elem.tag == "Workout":
            try:
                s = datetime.strptime(elem.get("startDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
                e = datetime.strptime(elem.get("endDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                elem.clear(); continue
            workout_windows.append((s, e, elem.get("startDate", "")[:10]))
            elem.clear()
        elif elem.tag == "Record" and elem.get("type") == "HKQuantityTypeIdentifierHeartRate":
            n += 1
            try:
                ts = datetime.strptime(elem.get("startDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
                hr = float(elem.get("value", ""))
            except (ValueError, TypeError):
                elem.clear(); continue
            for ws, we, wd in workout_windows:
                if ws <= ts <= we:
                    # Assume 1-minute sample interval; for finer granularity sum minutes_per_sample
                    daily_trimp[wd] += trimp_zone_weight(hr, max_hr) / 60  # convert seconds→minutes approx
                    break
            elem.clear()
            if n % 200_000 == 0:
                root.clear()
        else:
            elem.clear()
    root.clear()
    return dict(daily_trimp)


def analyze(xml_path: Path, age: float) -> dict:
    max_hr = tanaka_max_hr(age)
    trimp = parse_workout_trimp(xml_path, max_hr)
    if len(trimp) < CHRONIC_DAYS:
        return {"method": "EWMA ACWR (Williams 2017)",
                "error": f"need >= {CHRONIC_DAYS} workout days, got {len(trimp)}"}

    # Fill missing days with 0
    dates = sorted(trimp.keys())
    from datetime import date as date_cls, timedelta
    first, last = date_cls.fromisoformat(dates[0]), date_cls.fromisoformat(dates[-1])
    cur = first
    full_dates = []
    full_values = []
    while cur <= last:
        d = cur.isoformat()
        full_dates.append(d)
        full_values.append(trimp.get(d, 0.0))
        cur += timedelta(days=1)

    acute = ewma(full_values, halflife_days=ACUTE_DAYS / 2)
    chronic = ewma(full_values, halflife_days=CHRONIC_DAYS / 2)
    acwr = [a / c if c > 0 else 0 for a, c in zip(acute, chronic)]

    latest_idx = len(full_values) - 1
    latest_acwr = acwr[latest_idx]

    def zone(r):
        if r < 0.8: return "undertrained"
        if r <= 1.3: return "sweet_spot"
        if r <= 1.5: return "caution"
        return "elevated_injury_risk"

    history = [
        {"date": full_dates[i], "trimp": round(full_values[i], 2),
         "acute_ewma": round(acute[i], 2), "chronic_ewma": round(chronic[i], 2),
         "acwr": round(acwr[i], 3), "zone": zone(acwr[i])}
        for i in range(max(0, latest_idx - 29), latest_idx + 1)
    ]

    return {
        "method": "EWMA Acute:Chronic Workload Ratio (Williams 2017)",
        "n_days": len(full_values),
        "max_hr_tanaka": round(max_hr, 1),
        "config": {"acute_halflife_days": ACUTE_DAYS / 2,
                   "chronic_halflife_days": CHRONIC_DAYS / 2},
        "latest": {
            "date": full_dates[latest_idx],
            "trimp": round(full_values[latest_idx], 2),
            "acute_ewma": round(acute[latest_idx], 2),
            "chronic_ewma": round(chronic[latest_idx], 2),
            "acwr": round(latest_acwr, 3),
            "zone": zone(latest_acwr),
            "interpretation": _interpret(latest_acwr),
        },
        "history_last_30d": history,
        "references": [
            "Williams S et al. (2017). BJSM 51(3):209-210",
            "Gabbett TJ (2016). BJSM 50(5):273-280",
        ],
    }


def _interpret(r: float) -> str:
    if r < 0.8:
        return f"ACWR={r:.2f}: undertrained. Load is below maintenance — gradual rebuild advised."
    if r <= 1.3:
        return f"ACWR={r:.2f}: sweet spot. Load is well-matched to chronic fitness."
    if r <= 1.5:
        return f"ACWR={r:.2f}: caution zone. Monitor for overuse symptoms."
    return f"ACWR={r:.2f}: ELEVATED injury risk (Gabbett 2016). Reduce acute load by 15-20%."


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
        if "error" in result:
            print(f"error: {result['error']}"); return 1
        l = result["latest"]
        print(f"EWMA ACWR — latest {l['date']}: TRIMP={l['trimp']:.1f}, ACWR={l['acwr']:.3f} ({l['zone']})")
        print(l["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
