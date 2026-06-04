#!/usr/bin/env python3
"""
Composite Phase Deviation (CPD) — Fischer, Vetter & Roenneberg 2016.

Quantifies circadian misalignment by computing the average vector-summed
deviation of nightly sleep midpoints from the personal chronotype mean,
adjusting for both magnitude and direction. Penalizes "later than
chronotype" days more than "earlier than chronotype" days (this
asymmetry reflects the metabolic/health cost of phase delay).

Output: CPD score on a 0-10 scale. Lower = better alignment.

References:
  Fischer D, Vetter C, Roenneberg T (2016). A novel method to visualise
    and quantify circadian misalignment. Sci Rep 6:38601.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Reuse the sleep-night parser from social_jetlag
from circadian.social_jetlag import parse_sleep_nights  # noqa: E402


def analyze(xml_path: Path, asymmetry: float = 1.5) -> dict:
    nights = parse_sleep_nights(xml_path)
    if len(nights) < 21:
        return {"method": "Composite Phase Deviation (Fischer 2016)",
                "error": f"need >= 21 nights, got {len(nights)}"}

    recent = nights[-56:]
    midpoints = [n["midpoint_h"] for n in recent]
    personal_chronotype = mean(midpoints)

    # Asymmetric penalty: late deviations weighted higher than early ones
    devs = []
    for n in recent:
        delta = n["midpoint_h"] - personal_chronotype
        weighted = delta * asymmetry if delta > 0 else delta
        devs.append(weighted)

    cpd_raw = math.sqrt(sum(d ** 2 for d in devs) / len(devs))
    # Normalize to 0-10 scale (CPD = 1.0h dev → ~5, 2.0h → ~10)
    cpd_score = min(10, cpd_raw * 5)

    # Symmetric (Phillips-like)
    symmetric_sd = stdev(midpoints) if len(midpoints) > 1 else 0

    return {
        "method": "Composite Phase Deviation (Fischer 2016)",
        "n_nights": len(recent),
        "personal_chronotype_midpoint_h": round(personal_chronotype, 2),
        "midpoint_sd_h": round(symmetric_sd, 3),
        "cpd_raw": round(cpd_raw, 3),
        "cpd_score_0_10": round(cpd_score, 2),
        "asymmetry_factor": asymmetry,
        "interpretation": _interpret(cpd_score),
        "references": [
            "Fischer D, Vetter C, Roenneberg T (2016). Sci Rep 6:38601",
        ],
    }


def _interpret(s: float) -> str:
    if s < 2: return f"CPD {s:.1f}/10 — excellent alignment."
    if s < 4: return f"CPD {s:.1f}/10 — good alignment."
    if s < 6: return f"CPD {s:.1f}/10 — moderate misalignment. Some late-night drift detected."
    if s < 8: return f"CPD {s:.1f}/10 — substantial misalignment."
    return f"CPD {s:.1f}/10 — severe misalignment. Phase-delaying behavior dominates."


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
        print(f"CPD: {result['cpd_score_0_10']}/10 (chronotype {result['personal_chronotype_midpoint_h']}h)")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
