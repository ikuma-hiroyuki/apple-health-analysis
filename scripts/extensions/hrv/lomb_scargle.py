#!/usr/bin/env python3
"""
Lomb-Scargle periodogram for non-uniformly-sampled HRV data.

Applies the Lomb-Scargle algorithm to compute spectral power at arbitrary
frequencies without requiring uniform sampling. Standard Welch/FFT
methods require interpolation that fabricates spectral content.

For Apple Watch SDNN (session-level, irregular intervals), Lomb-Scargle
gives mathematically correct VLF (0.003-0.04 Hz), LF (0.04-0.15 Hz), and
HF (0.15-0.4 Hz) band power.

For daily-aggregated HRV (most common Apple Watch output), this exposes
circadian and multi-day periodicities rather than respiratory-coupled HRV.

References:
  Laguna P, Moody GB, Mark RG (1998). Power spectral density of unevenly
    sampled data by least-square analysis: performance and application to
    heart rate signals. IEEE TBME 45(6):698-715.
  Scargle JD (1982). Studies in astronomical time series analysis II:
    Statistical aspects of spectral analysis of unevenly spaced data.
    Astrophys J 263:835.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date as date_cls
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.xml_stream import stream_daily_means  # noqa: E402

TARGETS = {"HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv"}


def lomb_scargle(t: list[float], y: list[float], freqs: list[float]) -> list[float]:
    """Classic Lomb-Scargle periodogram.

    P(f) = (1/2σ²) * { [Σ(y-ȳ)cos(2πf(t-τ))]² / Σcos²(2πf(t-τ))
                    + [Σ(y-ȳ)sin(2πf(t-τ))]² / Σsin²(2πf(t-τ)) }
    where τ = (1/4πf) arctan(Σsin(4πft) / Σcos(4πft))
    """
    n = len(t)
    if n < 4 or len(y) != n:
        return [0.0] * len(freqs)
    ymean = sum(y) / n
    yvar = sum((yi - ymean) ** 2 for yi in y) / n
    if yvar < 1e-12:
        return [0.0] * len(freqs)
    powers = []
    for f in freqs:
        w = 2 * math.pi * f
        ssin = sum(math.sin(2 * w * ti) for ti in t)
        scos = sum(math.cos(2 * w * ti) for ti in t)
        tau = math.atan2(ssin, scos) / (2 * w) if w > 0 else 0
        num_c = sum((yi - ymean) * math.cos(w * (ti - tau)) for ti, yi in zip(t, y))
        num_s = sum((yi - ymean) * math.sin(w * (ti - tau)) for ti, yi in zip(t, y))
        den_c = sum(math.cos(w * (ti - tau)) ** 2 for ti in t)
        den_s = sum(math.sin(w * (ti - tau)) ** 2 for ti in t)
        if den_c < 1e-12 or den_s < 1e-12:
            powers.append(0)
            continue
        p = (num_c ** 2 / den_c + num_s ** 2 / den_s) / (2 * yvar)
        powers.append(p)
    return powers


def integrate_band(freqs: list[float], powers: list[float],
                   lo: float, hi: float) -> float:
    total = 0.0
    for i in range(len(freqs) - 1):
        if freqs[i] >= lo and freqs[i + 1] <= hi:
            total += 0.5 * (powers[i] + powers[i + 1]) * (freqs[i + 1] - freqs[i])
    return total


def analyze(xml_path: Path) -> dict:
    daily = stream_daily_means(xml_path, TARGETS, progress_label="Lomb-Scargle")
    series = sorted([(d, m["hrv"]) for d, m in daily.items() if "hrv" in m])
    if len(series) < 256:
        return {"method": "Lomb-Scargle Periodogram",
                "error": f"need >= 256 daily HRV samples, got {len(series)}"}

    # Convert dates to day-of-epoch numerics
    epoch = date_cls(2000, 1, 1)
    t = [(date_cls.fromisoformat(d) - epoch).days for d, _ in series]
    y = [v for _, v in series]

    # Frequencies in cycles/day; useful bands for daily HRV:
    #   - Weekly:    1/7 day ≈ 0.143 cycles/day
    #   - Monthly:   1/28 day ≈ 0.036 cycles/day
    #   - Quarterly: 1/90 day ≈ 0.011 cycles/day
    freqs = [0.005 + i * 0.005 for i in range(120)]  # 0.005 to 0.6 cycles/day
    powers = lomb_scargle(t, y, freqs)

    # Find peak
    peak_idx = max(range(len(powers)), key=lambda i: powers[i])
    peak_freq = freqs[peak_idx]
    peak_period_days = 1 / peak_freq if peak_freq > 0 else None

    # Band powers
    weekly = integrate_band(freqs, powers, 1 / 8, 1 / 6)
    monthly = integrate_band(freqs, powers, 1 / 32, 1 / 24)
    quarterly = integrate_band(freqs, powers, 1 / 100, 1 / 80)
    total = integrate_band(freqs, powers, freqs[0], freqs[-1])

    return {
        "method": "Lomb-Scargle Periodogram (Laguna 1998)",
        "n_samples": len(series),
        "frequency_range_cycles_per_day": [freqs[0], freqs[-1]],
        "peak_frequency_cycles_per_day": round(peak_freq, 4),
        "peak_period_days": round(peak_period_days, 2) if peak_period_days else None,
        "peak_power": round(powers[peak_idx], 3),
        "band_power": {
            "weekly_cycle": round(weekly, 3),
            "monthly_cycle": round(monthly, 3),
            "quarterly_cycle": round(quarterly, 3),
            "total": round(total, 3),
        },
        "relative_band_power": {
            "weekly_pct": round(100 * weekly / total, 1) if total > 0 else 0,
            "monthly_pct": round(100 * monthly / total, 1) if total > 0 else 0,
            "quarterly_pct": round(100 * quarterly / total, 1) if total > 0 else 0,
        },
        "interpretation": _interpret(peak_period_days, weekly, monthly, quarterly, total),
        "note": "Daily-aggregated HRV exposes multi-day rhythms (weekly training cycles, monthly cycles, seasonal trends). Within-day frequency analysis (LF/HF) requires beat-to-beat data not available in Apple Watch exports.",
        "references": [
            "Laguna P et al. (1998). IEEE TBME 45(6):698-715",
            "Scargle JD (1982). Astrophys J 263:835",
        ],
    }


def _interpret(peak_period: float, w: float, m: float, q: float, total: float) -> str:
    if not peak_period or total == 0:
        return "Insufficient spectral structure to interpret."
    rel = {"weekly": w / total, "monthly": m / total, "quarterly": q / total}
    dominant = max(rel, key=rel.get)
    return (f"Peak rhythm at period={peak_period:.1f} days. Dominant band: {dominant} "
            f"({100 * rel[dominant]:.1f}% of spectral power). "
            f"Weekly cycle likely reflects training/lifestyle, monthly reflects seasonal/hormonal, "
            f"quarterly reflects long-term adaptation.")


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
        print(f"Lomb-Scargle peak: {result['peak_period_days']}d (power {result['peak_power']})")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
