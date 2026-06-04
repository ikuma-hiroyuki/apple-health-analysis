"""Shared XML streaming helpers — avoid re-implementing iterparse in every module."""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Iterable


def stream_daily_means(xml_path: Path, target_types: dict[str, str],
                       progress_label: str = "parsing") -> dict[str, dict[str, float]]:
    """Stream-parse export.xml, aggregate to per-day means.

    target_types: {HKQuantityTypeIdentifier...: short_key}
    Returns: {YYYY-MM-DD: {short_key: mean_value}}
    """
    daily: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    n = 0
    print(f"# {progress_label}: {xml_path}", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    for event, elem in context:
        if event != "end":
            continue
        if elem.tag == "Record":
            n += 1
            t = elem.get("type", "")
            if t in target_types:
                d = elem.get("startDate", "")[:10]
                try:
                    v = float(elem.get("value", ""))
                except (TypeError, ValueError):
                    elem.clear()
                    continue
                if d:
                    daily[d][target_types[t]].append(v)
            elem.clear()
            if n % 200_000 == 0:
                root.clear()
    root.clear()
    return {d: {k: mean(vs) for k, vs in m.items()} for d, m in daily.items()}


def stream_hourly_means(xml_path: Path, target_type: str,
                        progress_label: str = "parsing") -> dict[str, list[float]]:
    """Per-hour aggregation. Returns {YYYY-MM-DD-HH: [values]}."""
    bucket: dict[str, list[float]] = defaultdict(list)
    n = 0
    print(f"# {progress_label}: {xml_path}", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    for event, elem in context:
        if event != "end":
            continue
        if elem.tag == "Record":
            n += 1
            if elem.get("type") == target_type:
                start = elem.get("startDate", "")
                if len(start) >= 13:
                    key = start[:13]
                    try:
                        bucket[key].append(float(elem.get("value", "")))
                    except (TypeError, ValueError):
                        pass
            elem.clear()
            if n % 200_000 == 0:
                root.clear()
    root.clear()
    return dict(bucket)


def stream_workout_daily_trimp(xml_path, max_hr: float, progress_label: str = "TRIMP"):
    """Two-pass workout TRIMP aggregation by date.

    Pass 1: collect all Workout windows.
    Pass 2: scan HR records and bin into matching workout windows by date.
    Uses Edwards 5-zone weighting (zones 1..5 weight = 1..5).
    """
    from collections import defaultdict
    from datetime import datetime
    import sys
    import xml.etree.ElementTree as ET

    # Pass 1: workouts
    workouts = []
    print(f"# {progress_label} pass 1/2: workouts", file=sys.stderr)
    ctx = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(ctx)
    for event, elem in ctx:
        if event != "end":
            continue
        if elem.tag == "Workout":
            try:
                s = datetime.strptime(elem.get("startDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
                e = datetime.strptime(elem.get("endDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                elem.clear()
                continue
            workouts.append((s, e, elem.get("startDate", "")[:10]))
        elem.clear()
    root.clear()
    workouts.sort()
    print(f"#   found {len(workouts):,} workouts", file=sys.stderr)

    # Pass 2: HR samples
    daily_trimp: dict = defaultdict(float)
    print(f"# {progress_label} pass 2/2: HR samples", file=sys.stderr)
    ctx = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(ctx)
    n = 0
    for event, elem in ctx:
        if event != "end" or elem.tag != "Record":
            if event == "end":
                elem.clear()
            continue
        n += 1
        if elem.get("type") == "HKQuantityTypeIdentifierHeartRate":
            try:
                ts = datetime.strptime(elem.get("startDate", "")[:19], "%Y-%m-%d %H:%M:%S").timestamp()
                hr = float(elem.get("value", ""))
            except (ValueError, TypeError):
                elem.clear()
                continue
            for ws, we, wd in workouts:
                if ws <= ts <= we:
                    pct = hr / max_hr
                    zw = (1 if pct < 0.6 else 2 if pct < 0.7 else 3 if pct < 0.8 else 4 if pct < 0.9 else 5)
                    daily_trimp[wd] += zw / 60
                    break
                if ws > ts:
                    break
        elem.clear()
        if n % 200_000 == 0:
            root.clear()
    root.clear()
    return dict(daily_trimp)
