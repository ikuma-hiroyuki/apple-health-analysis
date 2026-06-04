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
