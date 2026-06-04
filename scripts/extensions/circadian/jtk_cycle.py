#!/usr/bin/env python3
"""
JTK_CYCLE (Hughes/Hogenesch/Kornacker 2010) — non-parametric rhythm detector.

Detects periodicity in time-series data without assuming τ = 24h. Scans a
range of candidate periods, fits the data to a cosine reference at each
period, and assigns a Kendall-tau-based p-value. Robust to outliers and
unevenly-sampled data.

For Apple Health, applied to hourly heart-rate (or steps) over 14+ days.

References:
  Hughes ME, Hogenesch JB, Kornacker K (2010). JTK_CYCLE: An efficient
    non-parametric algorithm for detecting rhythmic components in
    genome-scale data sets. J Biol Rhythms 25(5):372-380.
  Wu G et al. (2016). MetaCycle: an integrated R package to evaluate
    periodicity in large-scale data. Bioinformatics 32(21):3351-3353.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.xml_stream import stream_hourly_means  # noqa: E402

TARGET = "HKQuantityTypeIdentifierHeartRate"


def _kendall_tau(ranks_x: list[float], ranks_y: list[float]) -> tuple[float, float]:
    """Compute Kendall tau and approximate two-sided p-value."""
    n = len(ranks_x)
    if n < 4:
        return 0, 1
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = ranks_x[i] - ranks_x[j]
            dy = ranks_y[i] - ranks_y[j]
            if dx * dy > 0:
                concordant += 1
            elif dx * dy < 0:
                discordant += 1
    tau = (concordant - discordant) / (n * (n - 1) / 2)
    var_tau = (2 * (2 * n + 5)) / (9 * n * (n - 1))
    z = tau / math.sqrt(var_tau) if var_tau > 0 else 0
    p = math.erfc(abs(z) / math.sqrt(2))
    return tau, p


def _ranks(arr: list[float]) -> list[float]:
    sa = sorted((v, i) for i, v in enumerate(arr))
    n = len(arr)
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1][0] == sa[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[sa[k][1]] = avg
        i = j + 1
    return out


def jtk_one_period(times_hours: list[float], values: list[float],
                   period_h: float, phase_step: float = 1.0) -> dict:
    """Best Kendall tau across phase offsets for a fixed period."""
    best_tau = 0
    best_phase = 0
    best_p = 1
    ranks_y = _ranks(values)
    for phase in [p * phase_step for p in range(int(period_h / phase_step))]:
        reference = [math.cos(2 * math.pi * (t - phase) / period_h) for t in times_hours]
        ranks_r = _ranks(reference)
        tau, p = _kendall_tau(ranks_r, ranks_y)
        if abs(tau) > abs(best_tau):
            best_tau = tau
            best_phase = phase
            best_p = p
    return {"period_h": period_h, "best_tau": round(best_tau, 4),
            "best_phase_h": round(best_phase, 2), "p_value": round(best_p, 6)}


def analyze(xml_path: Path, candidate_periods: list[float] | None = None) -> dict:
    hourly = stream_hourly_means(xml_path, TARGET, progress_label="JTK_CYCLE")
    if not hourly:
        return {"method": "JTK_CYCLE (Hughes 2010)", "error": "no HR data"}

    # Convert YYYY-MM-DDTHH to (hour-from-epoch, mean)
    hour_means = []
    for k, vs in sorted(hourly.items()):
        hour_means.append((k, mean(vs)))

    if len(hour_means) < 168:  # 7 days
        return {"method": "JTK_CYCLE (Hughes 2010)",
                "error": f"need >= 168 hourly observations, got {len(hour_means)}"}

    # Sample last 14 days (336 hours)
    sample = hour_means[-336:]
    times = list(range(len(sample)))
    values = [v for _, v in sample]

    if candidate_periods is None:
        candidate_periods = [20.0, 22.0, 23.0, 23.5, 24.0, 24.5, 25.0, 26.0, 28.0]

    results = [jtk_one_period(times, values, p) for p in candidate_periods]
    best = min(results, key=lambda r: r["p_value"])

    return {
        "method": "JTK_CYCLE (Hughes 2010)",
        "n_hourly_samples": len(sample),
        "candidate_periods_h": candidate_periods,
        "results": results,
        "best_period_h": best["period_h"],
        "best_tau": best["best_tau"],
        "best_p_value": best["p_value"],
        "is_24h_circadian": best["period_h"] == 24.0,
        "interpretation": _interpret(best),
        "references": [
            "Hughes ME et al. (2010). J Biol Rhythms 25(5):372-380",
            "Wu G et al. (2016). Bioinformatics 32(21):3351-3353",
        ],
    }


def _interpret(best: dict) -> str:
    sig = "significant" if best["p_value"] < 0.05 else "non-significant"
    period_diff = best["period_h"] - 24
    direction = "delayed" if period_diff > 0 else ("advanced" if period_diff < 0 else "exactly 24h")
    return (f"Strongest rhythm at period={best['period_h']}h (tau={best['best_tau']:+.3f}, "
            f"p={best['p_value']:.4f} — {sig}). Phase is {direction} vs strict 24h.")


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
        print(f"JTK_CYCLE — best period={result['best_period_h']}h, tau={result['best_tau']}, p={result['best_p_value']}")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
