#!/usr/bin/env python3
"""
HRV Parasympathetic-Saturation Correction (Plews/Buchheit 2013).

The Plews-Buchheit paradox: well-trained endurance athletes with elevated
vagal tone (low RHR, high HRV at baseline) can show *paradoxical HRV
decreases* with continued training. Naïvely flagging this as fatigue or
overtraining is a common false positive. The fix is to cross-check HRV
direction against RHR direction:

    Recent vs baseline:
      HRV ↓ + RHR ↓  → parasympathetic SATURATION (functional adaptation, OK)
      HRV ↓ + RHR ↑  → NFOR / overtraining risk (TRUE warning)
      HRV ↑ + RHR ↓  → super-adaptation (excellent recovery)
      HRV ↑ + RHR ↑  → anomaly (acute stress / illness onset)

Uses EWMA-smoothed 7-day acute and 60-day chronic baselines.

References:
  Plews DJ, Laursen PB, Stanley J, Kilding AE, Buchheit M (2013). Training
    adaptation and heart rate variability in elite endurance athletes:
    Opening the door to effective monitoring. Sports Med 43(9):773-781.
  Buchheit M (2014). Monitoring training status with HR measures: do all
    roads lead to Rome? Front Physiol 5:73.
  Kellmann M et al. (2018). Recovery and performance in sport: consensus
    statement. Int J Sports Physiol Perform 13(2):240-245.
  Williams S et al. (2017). Better way to determine the acute:chronic
    workload ratio. Br J Sports Med 51(3):209-210.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import mean

ACUTE_DAYS = 7
CHRONIC_DAYS = 60


def parse_daily(xml_path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Return (daily_hrv_mean, daily_rhr_mean) keyed by YYYY-MM-DD."""
    hrv: dict[str, list[float]] = defaultdict(list)
    rhr: dict[str, list[float]] = defaultdict(list)
    n = 0
    print(f"# Parsing {xml_path}", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    for event, elem in context:
        if event != "end":
            continue
        if elem.tag == "Record":
            n += 1
            t = elem.get("type", "")
            if t in ("HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
                     "HKQuantityTypeIdentifierRestingHeartRate"):
                d = elem.get("startDate", "")[:10]
                try:
                    v = float(elem.get("value", ""))
                except (TypeError, ValueError):
                    elem.clear()
                    continue
                if t.endswith("SDNN"):
                    hrv[d].append(v)
                else:
                    rhr[d].append(v)
            elem.clear()
            if n % 200_000 == 0:
                root.clear()
    root.clear()
    print(f"# Done: {n:,} records, {len(hrv):,} HRV-days, {len(rhr):,} RHR-days", file=sys.stderr)
    return {d: mean(v) for d, v in hrv.items()}, {d: mean(v) for d, v in rhr.items()}


def ewma(series: list[tuple[str, float]], lambda_: float) -> list[tuple[str, float]]:
    """EWMA with smoothing factor lambda_ (decay = 1 - lambda_)."""
    out: list[tuple[str, float]] = []
    s = None
    for d, v in series:
        s = v if s is None else lambda_ * v + (1 - lambda_) * s
        out.append((d, s))
    return out


def aligned_series(hrv: dict[str, float], rhr: dict[str, float]) -> list[tuple[str, float, float]]:
    """Return [(date, hrv, rhr), ...] sorted by date for days with both."""
    days = sorted(set(hrv) & set(rhr))
    return [(d, hrv[d], rhr[d]) for d in days]


def classify_state(hrv_delta: float, rhr_delta: float, hrv_swc: float, rhr_swc: float) -> tuple[str, str]:
    """Return (state, explanation) given changes vs chronic baseline."""
    hrv_dir = "↓" if hrv_delta < -hrv_swc else ("↑" if hrv_delta > hrv_swc else "→")
    rhr_dir = "↓" if rhr_delta < -rhr_swc else ("↑" if rhr_delta > rhr_swc else "→")

    if hrv_dir == "↓" and rhr_dir == "↓":
        return "saturation", "Parasympathetic saturation: both HRV and RHR decreased. Likely a functional adaptation in a well-trained athlete (Plews paradox). Not a fatigue signal."
    if hrv_dir == "↓" and rhr_dir == "↑":
        return "fatigue_or_nfor", "True fatigue / non-functional overreaching pattern: HRV decreased AND RHR increased. Reduce load, monitor for 7-14 days."
    if hrv_dir == "↑" and rhr_dir == "↓":
        return "super_adaptation", "Super-adaptation: HRV increased AND RHR decreased. Excellent recovery; current training stimulus is well-tolerated."
    if hrv_dir == "↑" and rhr_dir == "↑":
        return "acute_stress_or_illness", "Atypical: both HRV and RHR increased relative to baseline. Often acute psychological stress, dehydration, or early illness onset. Recheck in 2-3 days."
    return "stable", f"HRV {hrv_dir} RHR {rhr_dir} — both within personal Smallest Worthwhile Change (SWC) band. No actionable signal."


def analyze(xml_path: Path) -> dict:
    hrv_daily, rhr_daily = parse_daily(xml_path)
    series = aligned_series(hrv_daily, rhr_daily)
    if len(series) < CHRONIC_DAYS:
        return {
            "method": "HRV-RHR Saturation Correction (Plews/Buchheit 2013)",
            "error": f"insufficient aligned days: need >= {CHRONIC_DAYS}, got {len(series)}",
        }

    dates = [d for d, _, _ in series]
    hrv_vals = [h for _, h, _ in series]
    rhr_vals = [r for _, _, r in series]

    # EWMA smoothing factors (Williams 2017 convention)
    lambda_acute = 2 / (ACUTE_DAYS + 1)
    lambda_chronic = 2 / (CHRONIC_DAYS + 1)

    hrv_acute = ewma(list(zip(dates, hrv_vals)), lambda_acute)
    hrv_chronic = ewma(list(zip(dates, hrv_vals)), lambda_chronic)
    rhr_acute = ewma(list(zip(dates, rhr_vals)), lambda_acute)
    rhr_chronic = ewma(list(zip(dates, rhr_vals)), lambda_chronic)

    # SWC (Smallest Worthwhile Change) = 0.5 * personal SD over chronic window
    def chronic_sd(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        m = mean(vals)
        return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))

    hrv_swc = 0.5 * chronic_sd(hrv_vals[-CHRONIC_DAYS:])
    rhr_swc = 0.5 * chronic_sd(rhr_vals[-CHRONIC_DAYS:])

    # Latest comparison
    latest_idx = len(series) - 1
    hrv_delta = hrv_acute[latest_idx][1] - hrv_chronic[latest_idx][1]
    rhr_delta = rhr_acute[latest_idx][1] - rhr_chronic[latest_idx][1]
    state, explanation = classify_state(hrv_delta, rhr_delta, hrv_swc, rhr_swc)

    # Rolling history of states (last 30 days)
    state_history = []
    start_window = max(CHRONIC_DAYS, latest_idx - 30)
    for i in range(start_window, latest_idx + 1):
        dh = hrv_acute[i][1] - hrv_chronic[i][1]
        dr = rhr_acute[i][1] - rhr_chronic[i][1]
        s, _ = classify_state(dh, dr, hrv_swc, rhr_swc)
        state_history.append({"date": dates[i], "state": s,
                              "hrv_delta": round(dh, 2), "rhr_delta": round(dr, 2)})

    return {
        "method": "HRV-RHR Saturation Correction (Plews/Buchheit 2013)",
        "config": {
            "acute_window_days": ACUTE_DAYS,
            "chronic_window_days": CHRONIC_DAYS,
            "ewma_lambda_acute": round(lambda_acute, 4),
            "ewma_lambda_chronic": round(lambda_chronic, 4),
        },
        "n_aligned_days": len(series),
        "data_span": [dates[0], dates[-1]],
        "swc": {
            "hrv_ms": round(hrv_swc, 2),
            "rhr_bpm": round(rhr_swc, 2),
            "method": "0.5 × personal SD over chronic window",
        },
        "latest": {
            "date": dates[latest_idx],
            "hrv_acute_ewma": round(hrv_acute[latest_idx][1], 2),
            "hrv_chronic_ewma": round(hrv_chronic[latest_idx][1], 2),
            "rhr_acute_ewma": round(rhr_acute[latest_idx][1], 2),
            "rhr_chronic_ewma": round(rhr_chronic[latest_idx][1], 2),
            "hrv_delta": round(hrv_delta, 2),
            "rhr_delta": round(rhr_delta, 2),
            "state": state,
            "explanation": explanation,
        },
        "state_history_last_30d": state_history,
        "references": [
            "Plews DJ et al. (2013). Sports Med 43(9):773-781",
            "Buchheit M (2014). Front Physiol 5:73",
            "Kellmann M et al. (2018). IJSPP 13(2):240-245",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True, help="Path to Apple Health export.xml")
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export))
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "error" in result:
            print(f"error: {result['error']}")
            return 1
        latest = result["latest"]
        print(f"Saturation correction (Plews/Buchheit 2013)")
        print(f"Aligned days: {result['n_aligned_days']:,}")
        print(f"SWC: HRV ±{result['swc']['hrv_ms']:.2f} ms / RHR ±{result['swc']['rhr_bpm']:.2f} bpm")
        print(f"Latest ({latest['date']}): HRV Δ={latest['hrv_delta']:+.2f} / RHR Δ={latest['rhr_delta']:+.2f}")
        print(f"State: {latest['state']}")
        print(latest["explanation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
