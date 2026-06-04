#!/usr/bin/env python3
"""
Banister Fitness-Fatigue Impulse-Response Model.

Estimates daily "fitness" and "fatigue" from training impulses (TRIMP)
via dual exponential decay convolution. Performance is modeled as
performance(t) = k1 * fitness(t) - k2 * fatigue(t).

Defaults from literature:
  fitness halflife (τ1) ≈ 45 days
  fatigue halflife (τ2) ≈ 15 days
  k1, k2 typically scaled so peak fitness ≈ 2× fatigue at training start

References:
  Banister EW (1991). Modeling elite athletic performance. In:
    MacDougall JD et al. (eds), Physiological Testing of the High-
    Performance Athlete. Human Kinetics.
  Busso T (2003). Variable dose-response relationship between exercise
    training and performance. Med Sci Sports Exerc 35(7):1188-1195.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date as date_cls, datetime, timedelta
from pathlib import Path
from statistics import mean


def parse_daily_trimp(xml_path: Path, max_hr: float) -> dict[str, float]:
    daily: dict[str, float] = defaultdict(float)
    print(f"# Parsing TRIMP", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    workouts = []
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
            workouts.append((s, e, elem.get("startDate", "")[:10]))
            elem.clear()
        elif elem.tag == "Record" and elem.get("type") == "HKQuantityTypeIdentifierHeartRate":
            n += 1
            try:
                ts = datetime.strptime(elem.get("startDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
                hr = float(elem.get("value", ""))
            except (ValueError, TypeError):
                elem.clear(); continue
            for ws, we, wd in workouts:
                if ws <= ts <= we:
                    # Edwards 5-zone weight
                    pct = hr / max_hr
                    if pct < 0.6: zw = 1
                    elif pct < 0.7: zw = 2
                    elif pct < 0.8: zw = 3
                    elif pct < 0.9: zw = 4
                    else: zw = 5
                    daily[wd] += zw / 60
                    break
            elem.clear()
            if n % 200_000 == 0:
                root.clear()
        else:
            elem.clear()
    root.clear()
    return dict(daily)


def fitness_fatigue_convolution(trimp: list[float], tau_fitness: float = 45.0,
                                tau_fatigue: float = 15.0,
                                k1: float = 1.0, k2: float = 2.0) -> dict:
    """Convolve TRIMP impulses with dual exponential decay kernels."""
    n = len(trimp)
    fitness = [0.0] * n
    fatigue = [0.0] * n
    lambda_fit = math.exp(-1 / tau_fitness)
    lambda_fat = math.exp(-1 / tau_fatigue)
    for t in range(n):
        if t == 0:
            fitness[t] = trimp[t]
            fatigue[t] = trimp[t]
        else:
            fitness[t] = trimp[t] + lambda_fit * fitness[t - 1]
            fatigue[t] = trimp[t] + lambda_fat * fatigue[t - 1]
    performance = [k1 * f - k2 * g for f, g in zip(fitness, fatigue)]
    return {"fitness": fitness, "fatigue": fatigue, "performance": performance}


def analyze(xml_path: Path, age: float) -> dict:
    max_hr = 208 - 0.7 * age
    trimp_dict = parse_daily_trimp(xml_path, max_hr)
    if len(trimp_dict) < 60:
        return {"method": "Banister Fitness-Fatigue",
                "error": f"need >= 60 workout days, got {len(trimp_dict)}"}

    dates = sorted(trimp_dict.keys())
    first, last = date_cls.fromisoformat(dates[0]), date_cls.fromisoformat(dates[-1])
    cur = first
    full_dates = []
    trimp_seq = []
    while cur <= last:
        d = cur.isoformat()
        full_dates.append(d)
        trimp_seq.append(trimp_dict.get(d, 0.0))
        cur += timedelta(days=1)

    ff = fitness_fatigue_convolution(trimp_seq)

    # Recent (last 30 days) snapshot
    latest_idx = len(trimp_seq) - 1
    fitness_now = ff["fitness"][latest_idx]
    fatigue_now = ff["fatigue"][latest_idx]
    perf_now = ff["performance"][latest_idx]
    ratio = fitness_now / fatigue_now if fatigue_now > 0 else 0

    def form_state(fit, fat, perf, ratio):
        if perf > fit * 0.4:
            return "peaked", f"Performance ratio strong (fit/fat={ratio:.2f}). Race-ready window."
        if perf < 0:
            return "fatigued", f"Negative performance balance (fit/fat={ratio:.2f}). Recovery week recommended."
        if 0 < perf < fit * 0.2:
            return "building", f"Accumulating fitness with manageable fatigue (fit/fat={ratio:.2f})."
        return "balanced", f"Balanced state (fit/fat={ratio:.2f})."

    state, msg = form_state(fitness_now, fatigue_now, perf_now, ratio)

    history = [
        {"date": full_dates[i],
         "trimp": round(trimp_seq[i], 2),
         "fitness": round(ff["fitness"][i], 2),
         "fatigue": round(ff["fatigue"][i], 2),
         "performance": round(ff["performance"][i], 2)}
        for i in range(max(0, latest_idx - 29), latest_idx + 1)
    ]

    return {
        "method": "Banister Fitness-Fatigue Impulse-Response (1991/Busso 2003)",
        "config": {"tau_fitness_days": 45, "tau_fatigue_days": 15, "k1": 1.0, "k2": 2.0},
        "n_days": len(trimp_seq),
        "latest": {
            "date": full_dates[latest_idx],
            "fitness": round(fitness_now, 2),
            "fatigue": round(fatigue_now, 2),
            "performance": round(perf_now, 2),
            "fit_fat_ratio": round(ratio, 3),
            "state": state,
            "interpretation": msg,
        },
        "history_last_30d": history,
        "references": [
            "Banister EW (1991). Physiological Testing of the High-Performance Athlete",
            "Busso T (2003). MSSE 35(7):1188-1195",
        ],
    }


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
        print(f"Banister F-F — latest {l['date']}: fit={l['fitness']}, fat={l['fatigue']}, perf={l['performance']}")
        print(l["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
