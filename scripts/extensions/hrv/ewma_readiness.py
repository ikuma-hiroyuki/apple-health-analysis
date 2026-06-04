#!/usr/bin/env python3
"""
Plews-Laursen EWMA HRV Readiness Score.

Daily readiness recommendation based on:
  - 7-day rolling ln(HRV) acute baseline
  - 60-day chronic baseline (EWMA)
  - Smallest Worthwhile Change (SWC) = 0.5 × personal SD over chronic window
  - Today's value vs (chronic_baseline ± SWC) band

Readiness categories:
  HIIT_ready   : today ≥ chronic + SWC (well-recovered, high-stimulus OK)
  steady       : within ±SWC band (normal training day)
  recovery     : today ≤ chronic - SWC (suggest reduced load)
  rest         : 2+ consecutive days below chronic - 2×SWC

References:
  Plews DJ et al. (2012). Variation in variability in elite triathletes.
    Eur J Appl Physiol 112(11):3729-41.
  Williams S et al. (2017). Better way to determine ACWR. BJSM 51:209-210.
  Vesterinen V et al. (2016). RCT showing HRV-guided training improves
    VO2max gains.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.ewma import ewma, smallest_worthwhile_change  # noqa: E402
from _common.xml_stream import stream_daily_means  # noqa: E402


TARGETS = {"HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv"}

ACUTE_DAYS = 7
CHRONIC_DAYS = 60


def categorize(today: float, chronic: float, swc: float, yesterday_recovery: bool = False) -> tuple[str, str]:
    delta = today - chronic
    if delta >= 2 * swc:
        return "super_compensation", f"HRV {delta:+.2f} ms above chronic — exceptional recovery, polarized HIT recommended."
    if delta >= swc:
        return "hiit_ready", f"HRV {delta:+.2f} ms above chronic + SWC ({swc:.2f}). Well-recovered; high-stimulus session safe."
    if delta <= -2 * swc:
        if yesterday_recovery:
            return "rest", f"HRV {delta:+.2f} ms (≥ 2 consecutive days below chronic - 2×SWC). Full rest recommended."
        return "recovery", f"HRV {delta:+.2f} ms below chronic - SWC. Reduce load (zone 1 or active rest)."
    if delta <= -swc:
        return "recovery", f"HRV {delta:+.2f} ms below chronic - SWC. Reduce intensity."
    return "steady", f"HRV {delta:+.2f} ms within ±SWC band. Normal training day."


def analyze(xml_path: Path) -> dict:
    daily = stream_daily_means(xml_path, TARGETS, progress_label="EWMA Readiness")
    series = sorted([(d, m["hrv"]) for d, m in daily.items() if "hrv" in m])
    if len(series) < CHRONIC_DAYS:
        return {"method": "Plews-Laursen EWMA Readiness",
                "error": f"need >= {CHRONIC_DAYS} HRV days, got {len(series)}"}

    dates = [d for d, _ in series]
    values = [v for _, v in series]
    ln_values = [math.log(v) if v > 0 else 0 for v in values]

    acute = ewma(ln_values, halflife_days=ACUTE_DAYS / 2)
    chronic = ewma(ln_values, halflife_days=CHRONIC_DAYS / 2)
    swc_ln = smallest_worthwhile_change(ln_values, window=CHRONIC_DAYS)

    # Last 30 days history of state
    history = []
    yesterday_rec = False
    for i in range(max(CHRONIC_DAYS, len(series) - 30), len(series)):
        state, _ = categorize(acute[i], chronic[i], swc_ln, yesterday_rec)
        yesterday_rec = state in ("recovery", "rest")
        history.append({"date": dates[i], "state": state,
                        "ln_hrv_acute": round(acute[i], 4),
                        "ln_hrv_chronic": round(chronic[i], 4),
                        "delta_swc_units": round((acute[i] - chronic[i]) / swc_ln, 2) if swc_ln > 0 else None})

    latest_idx = len(series) - 1
    latest_state, latest_explanation = categorize(acute[latest_idx], chronic[latest_idx], swc_ln, yesterday_rec)

    from collections import Counter
    state_counts = dict(Counter(h["state"] for h in history))

    return {
        "method": "Plews-Laursen EWMA HRV Readiness (Williams 2017)",
        "n_days": len(series),
        "config": {
            "acute_halflife_days": ACUTE_DAYS / 2,
            "chronic_halflife_days": CHRONIC_DAYS / 2,
            "swc_ln_units": round(swc_ln, 4),
            "swc_hrv_ms_at_median": round(math.exp(chronic[latest_idx]) * (math.exp(swc_ln) - 1), 2),
        },
        "latest": {
            "date": dates[latest_idx],
            "hrv_today_ms": round(values[latest_idx], 2),
            "ln_hrv_acute": round(acute[latest_idx], 4),
            "ln_hrv_chronic": round(chronic[latest_idx], 4),
            "delta_swc_units": round((acute[latest_idx] - chronic[latest_idx]) / swc_ln, 2) if swc_ln > 0 else None,
            "state": latest_state,
            "recommendation": latest_explanation,
        },
        "state_distribution_last_30d": state_counts,
        "history_last_30d": history,
        "references": [
            "Plews DJ et al. (2012). Eur J Appl Physiol 112(11):3729-41",
            "Williams S et al. (2017). BJSM 51(3):209-210",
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
            print(f"error: {result['error']}")
            return 1
        l = result["latest"]
        print(f"EWMA Readiness (Plews/Williams)")
        print(f"Latest {l['date']}: HRV {l['hrv_today_ms']} ms, Δ={l['delta_swc_units']:+.2f} SWC units")
        print(f"State: {l['state']}")
        print(l["recommendation"])
        print(f"Last 30d distribution: {result['state_distribution_last_30d']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
