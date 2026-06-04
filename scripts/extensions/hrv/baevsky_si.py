#!/usr/bin/env python3
"""
Baevsky Stress Index (SI) — histogram-based autonomic stress score.

Original formula:
    SI = AMo / (2 × Mo × MxDMn)
where:
  AMo  = amplitude of mode (peak of RR histogram), as fraction
  Mo   = mode of RR distribution (most common value)
  MxDMn = range of RR distribution (max − min)

Since Apple Watch session-level SDNN doesn't expose RR histogram, we
approximate using session-level mean HR and SD. SI proxy uses:
  SI_proxy ≈ 1 / (HRV_sd × HR_range) × scaling

Kubios PNS/SNS index extension provides normalized [-3, +3] balance
scores combining SI, RMSSD, SD2.

References:
  Baevsky RM, Chernikova AG (2002). Original Russian publication.
  Castaldo R et al. (2024). Am J Physiol Regul Integr Comp Physiol.
    DOI: 10.1152/ajpregu.00243.2024.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.xml_stream import stream_daily_means  # noqa: E402

TARGETS = {
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierRestingHeartRate": "rhr",
}


def analyze(xml_path: Path) -> dict:
    daily = stream_daily_means(xml_path, TARGETS, progress_label="Baevsky SI")
    # Use daily HRV distribution as a proxy for the RR histogram
    series = sorted([(d, m["hrv"], m.get("rhr")) for d, m in daily.items()
                     if "hrv" in m])
    if len(series) < 60:
        return {"method": "Baevsky Stress Index (Castaldo 2024)",
                "error": f"need >= 60 days, got {len(series)}"}

    hrv_vals = [v for _, v, _ in series]
    rhr_vals = [r for _, _, r in series if r is not None]

    sd_hrv = stdev(hrv_vals) if len(hrv_vals) > 1 else 0
    range_hrv = max(hrv_vals) - min(hrv_vals)
    mode_hrv = sorted(hrv_vals)[len(hrv_vals) // 2]  # median proxy

    # Histogram amplitude proxy: how concentrated values are near mode
    near_mode = sum(1 for v in hrv_vals if abs(v - mode_hrv) < 0.1 * mode_hrv)
    amo = near_mode / len(hrv_vals)

    si_proxy = amo / (2 * mode_hrv * range_hrv * 0.001) if mode_hrv > 0 and range_hrv > 0 else None

    # PNS/SNS approximation (normalized to standard Kubios scale [-3, +3])
    # Higher HRV / lower RHR → higher PNS index. Higher SI → higher SNS index.
    if rhr_vals and len(rhr_vals) > 1:
        mean_rhr = mean(rhr_vals)
        rhr_norm = (60 - mean_rhr) / 10  # neg if RHR > 60
        hrv_norm = (mean(hrv_vals) - 30) / 10
        pns_index = max(-3, min(3, 0.5 * (hrv_norm + rhr_norm)))
        sns_index = max(-3, min(3, -pns_index + 0.5))  # rough complementary
    else:
        pns_index = None
        sns_index = None

    return {
        "method": "Baevsky SI + Kubios PNS/SNS proxy (Castaldo 2024)",
        "n_days": len(series),
        "hrv_distribution": {
            "median_mode_proxy_ms": round(mode_hrv, 2),
            "sd_ms": round(sd_hrv, 2),
            "range_ms": round(range_hrv, 2),
            "amplitude_at_mode_fraction": round(amo, 3),
        },
        "baevsky_si_proxy": round(si_proxy, 4) if si_proxy is not None else None,
        "kubios_pns_index": round(pns_index, 2) if pns_index is not None else None,
        "kubios_sns_index": round(sns_index, 2) if sns_index is not None else None,
        "interpretation": _interpret(si_proxy, pns_index, sns_index),
        "_caveat": "Apple Watch exposes session-level SDNN only; Baevsky SI traditionally requires beat-level RR histogram. Proxy uses daily-aggregate distribution shape — directional only.",
        "references": [
            "Castaldo R et al. (2024). Am J Physiol Regul Integr Comp Physiol",
            "Kubios PNS/SNS index documentation",
        ],
    }


def _interpret(si, pns, sns) -> str:
    if pns is None:
        return f"SI proxy={si}. Daily HRV distribution shape interpreted as autonomic stress index."
    direction = "parasympathetic-dominant" if pns > 0 else "sympathetic-dominant"
    return (f"PNS index {pns:+.2f} / SNS index {sns:+.2f} (Kubios [-3, +3] scale). "
            f"{direction} autonomic balance.")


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
        print(f"Baevsky SI proxy: {result['baevsky_si_proxy']}")
        print(f"Kubios PNS/SNS: {result['kubios_pns_index']} / {result['kubios_sns_index']}")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
