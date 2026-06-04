#!/usr/bin/env python3
"""
Tier-S Extended Analysis — runs all four Tier-S methods in one pass.

Tier-S = the four highest-value additions identified by deep-research
(2026-06-04) for an Apple Watch user with >=3 yrs of data:

  S1. Polarized Intensity Distribution    (Stöggl 2014)
  S2. HRV-RHR Saturation Correction       (Plews/Buchheit 2013)
  S3. Sleep Regularity Index              (Phillips 2017)
  S4. RSA Gain                            (Chen/Schäfer 2008-2009)

Each method's full output is included under its key. The orchestrator only
adds a top-level methods_applied list + run metadata so the combined JSON
is easy to merge with labrinyang's existing advanced.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make sibling extension modules importable when this file is run directly.
sys.path.insert(0, str(Path(__file__).parent))

from training.polarized_distribution import analyze as run_polarized  # noqa: E402
from hrv.saturation_correction import analyze as run_saturation  # noqa: E402
from circadian.sleep_regularity import analyze as run_sri  # noqa: E402
from hrv.rsa_gain import analyze as run_rsa  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True, help="Path to Apple Health export.xml")
    p.add_argument("--age", type=float, required=True, help="User age in years (for Polarized / Tanaka max HR)")
    p.add_argument("--sri-days", type=int, default=90, help="SRI evaluation window (default: 90 days)")
    args = p.parse_args()

    xml = Path(args.export)
    if not xml.exists():
        print(f"error: {xml} not found", file=sys.stderr)
        return 1

    print(f"# Tier-S analysis on {xml}", file=sys.stderr)
    print(f"# Each method does its own streaming parse (~5-6 min each)", file=sys.stderr)

    result = {
        "methods_applied": [
            "Polarized Intensity Distribution (Stöggl 2014)",
            "HRV-RHR Saturation Correction (Plews/Buchheit 2013)",
            "Sleep Regularity Index (Phillips 2017)",
            "RSA Gain (Chen 2009 / Schäfer 2008)",
        ],
        "polarized_distribution": run_polarized(xml, args.age),
        "saturation_correction": run_saturation(xml),
        "sleep_regularity_index": run_sri(xml, days_window=args.sri_days),
        "rsa_gain": run_rsa(xml),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
