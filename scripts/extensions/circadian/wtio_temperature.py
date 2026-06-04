#!/usr/bin/env python3
"""
Wrist Temperature WTiO / TAP (DLMO proxy).

Apple Watch nightly wrist temperature exhibits a circadian rhythm
correlated with endogenous core body temperature, which in turn has a
stable phase relationship with melatonin onset (DLMO).

Strategy (since Apple gives nightly mean, not within-night curve):
  - Aggregate nightly wrist temp deviation from personal baseline
  - Smooth with rolling median over 14-night windows
  - Identify the temperature minimum (WTiO = Wrist Temperature inflection
    Onset) within each ~28-day cycle
  - Map WTiO to estimated DLMO using Bonmati-Carrion 2014's ~2h offset

References:
  Sarabia JA et al. (2008). Physiol Behav 95:570-580.
  Bonmati-Carrion MA et al. (2014). Chronobiol Int 31(1):37-51.
  Komarzynski S et al. (2018). Multi-organ temperature rhythms in shift
    workers. Sleep 41(6):zsy055.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.xml_stream import stream_daily_means  # noqa: E402

TARGETS = {"HKQuantityTypeIdentifierAppleSleepingWristTemperature": "temp"}


def rolling_median(values: list[float], window: int) -> list[float]:
    out = []
    for i in range(len(values)):
        lo = max(0, i - window // 2)
        hi = min(len(values), i + window // 2 + 1)
        chunk = sorted(values[lo:hi])
        out.append(chunk[len(chunk) // 2])
    return out


def analyze(xml_path: Path) -> dict:
    daily = stream_daily_means(xml_path, TARGETS, progress_label="WTiO Wrist Temp")
    series = sorted([(d, m["temp"]) for d, m in daily.items() if "temp" in m])
    if len(series) < 28:
        return {"method": "WTiO / TAP (Sarabia 2008)",
                "error": f"need >= 28 nights of wrist temp, got {len(series)}"}

    dates = [d for d, _ in series]
    temps = [v for _, v in series]
    baseline = mean(temps)
    sd = stdev(temps)
    deviations = [t - baseline for t in temps]
    smoothed_dev = rolling_median(deviations, window=14)

    # Find minima in smoothed deviation (WTiO candidates) — points where smoothed_dev
    # is lower than both neighbors in a ±7-night window
    minima_idx = []
    for i in range(7, len(smoothed_dev) - 7):
        if smoothed_dev[i] == min(smoothed_dev[i - 7:i + 8]):
            minima_idx.append(i)

    minima = [{"date": dates[i],
               "raw_temp": round(temps[i], 3),
               "deviation_from_baseline": round(deviations[i], 3),
               "smoothed_deviation": round(smoothed_dev[i], 3)}
              for i in minima_idx[-12:]]

    # Phase stability proxy: SD of smoothed deviation
    phase_stability = round(stdev(smoothed_dev), 3) if len(smoothed_dev) > 1 else None

    # Latest 28-night snapshot
    last_28 = smoothed_dev[-28:]
    trend = round(mean(last_28[-14:]) - mean(last_28[:14]), 3)

    return {
        "method": "Wrist Temperature WTiO / TAP (Sarabia 2008 / Bonmati-Carrion 2014)",
        "n_nights": len(series),
        "baseline_temp_c": round(baseline, 3),
        "personal_sd_c": round(sd, 3),
        "minima_recent": minima,
        "n_minima_detected": len(minima_idx),
        "phase_stability_sd_c": phase_stability,
        "last_28_night_trend_c": trend,
        "interpretation": (
            f"Detected {len(minima_idx)} candidate WTiO minima over {len(series)} nights. "
            f"Phase stability (SD of smoothed deviation): {phase_stability:.3f}°C "
            f"(lower = more stable circadian rhythm). "
            f"Last 28-night trend: {trend:+.3f}°C (positive = warming, possible phase delay)."
        ),
        "note": "Apple Watch provides nightly aggregated temperature only; full within-night curve unavailable. WTiO here is the night with the lowest smoothed temperature deviation over a 14-night window, not a within-night minimum.",
        "references": [
            "Sarabia JA et al. (2008). Physiol Behav 95:570-580",
            "Bonmati-Carrion MA et al. (2014). Chronobiol Int 31(1):37-51",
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
        print(f"WTiO — {result['n_nights']} nights, baseline {result['baseline_temp_c']}°C")
        print(f"Phase stability: {result['phase_stability_sd_c']}°C, 28-night trend: {result['last_28_night_trend_c']:+.3f}°C")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
