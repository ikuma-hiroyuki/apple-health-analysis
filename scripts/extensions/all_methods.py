#!/usr/bin/env python3
"""
Run all 20 extended-analysis methods (Tier S + A + B + C).

Each method emits its own JSON-serializable dict; this script aggregates
them under method codes (S1..C5) into one combined object.

Methods that need extra parameters beyond --export:
  --age      : S1, B1, B5, B6, C1
  --sex      : B6
  --bmi      : B6
  --intervention-date : A3 (CausalImpact)

If --tier is specified, runs only that tier (S/A/B/C).
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

EXT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXT))

# Import all method modules
from training.polarized_distribution import analyze as s1_polarized
from hrv.saturation_correction import analyze as s2_saturation
from circadian.sleep_regularity import analyze as s3_sri
from hrv.rsa_gain import analyze as s4_rsa

from hrv.natarajan_percentiles import analyze as a1_natarajan
from hrv.ewma_readiness import analyze as a2_ewma_readiness
from ml.causal_impact import analyze as a3_causal_impact
from ml.bayesian_baseline import analyze as a4_bhm

from training.acwr import analyze as b1_acwr
from circadian.wtio_temperature import analyze as b2_wtio
from circadian.jtk_cycle import analyze as b3_jtk
from hrv.lomb_scargle import analyze as b4_lomb
from training.banister import analyze as b5_banister
from ml.oxwearables_cox import analyze as b6_cox
from ml.conformal_anomaly import analyze as b7_conformal

from training.norwegian_4x4 import analyze as c1_norwegian
from circadian.social_jetlag import analyze as c2_sjl
from circadian.composite_phase_deviation import analyze as c3_cpd
from hrv.baevsky_si import analyze as c4_baevsky
from ml.wbm_features import analyze as c5_wbm


METHODS = {
    "S": [
        ("S1", "Polarized Distribution", lambda xml, **kw: s1_polarized(xml, kw["age"])),
        ("S2", "HRV-RHR Saturation Correction", lambda xml, **kw: s2_saturation(xml)),
        ("S3", "Sleep Regularity Index", lambda xml, **kw: s3_sri(xml)),
        ("S4", "RSA Gain", lambda xml, **kw: s4_rsa(xml)),
    ],
    "A": [
        ("A1", "Natarajan 2020 percentiles",
         lambda xml, **kw: a1_natarajan(xml, hrv_ms=kw.get("hrv_estimate", 41.0),
                                        age=kw["age"], sex=kw["sex"])),
        ("A2", "EWMA HRV Readiness", lambda xml, **kw: a2_ewma_readiness(xml)),
        ("A3", "CausalImpact", lambda xml, **kw: a3_causal_impact(xml, kw.get("intervention_date", ""))),
        ("A4", "Bayesian Hierarchical Baseline", lambda xml, **kw: a4_bhm(xml)),
    ],
    "B": [
        ("B1", "EWMA ACWR", lambda xml, **kw: b1_acwr(xml, kw["age"])),
        ("B2", "WTiO Wrist Temperature", lambda xml, **kw: b2_wtio(xml)),
        ("B3", "JTK_CYCLE", lambda xml, **kw: b3_jtk(xml)),
        ("B4", "Lomb-Scargle", lambda xml, **kw: b4_lomb(xml)),
        ("B5", "Banister Fitness-Fatigue", lambda xml, **kw: b5_banister(xml, kw["age"])),
        ("B6", "OxWearables Cox", lambda xml, **kw: b6_cox(xml, kw["age"], kw["sex"], kw.get("bmi"))),
        ("B7", "Conformal Anomaly", lambda xml, **kw: b7_conformal(xml)),
    ],
    "C": [
        ("C1", "Norwegian 4×4 detector", lambda xml, **kw: c1_norwegian(xml, kw["age"])),
        ("C2", "Social Jet Lag", lambda xml, **kw: c2_sjl(xml)),
        ("C3", "Composite Phase Deviation", lambda xml, **kw: c3_cpd(xml)),
        ("C4", "Baevsky SI", lambda xml, **kw: c4_baevsky(xml)),
        ("C5", "WBM-inspired features", lambda xml, **kw: c5_wbm(xml)),
    ],
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True)
    p.add_argument("--age", type=float, required=True)
    p.add_argument("--sex", default="M")
    p.add_argument("--bmi", type=float, default=None)
    p.add_argument("--hrv-estimate", type=float, default=41.0,
                   help="Long-term HRV mean for A1 percentile lookup")
    p.add_argument("--intervention-date", default="",
                   help="YYYY-MM-DD for A3 CausalImpact; if empty A3 is skipped")
    p.add_argument("--tier", choices=["S", "A", "B", "C"], default=None)
    p.add_argument("--skip", nargs="+", default=[],
                   help="Method codes to skip (e.g. A3 B6 C5)")
    args = p.parse_args()

    xml = Path(args.export)
    tiers = [args.tier] if args.tier else ["S", "A", "B", "C"]

    combined = {"methods": {}}
    for tier in tiers:
        for code, label, runner in METHODS[tier]:
            if code in args.skip:
                continue
            if code == "A3" and not args.intervention_date:
                combined["methods"][code] = {"label": label, "skipped": "no intervention date provided"}
                continue
            print(f"# Running {code} {label}...", file=sys.stderr)
            try:
                result = runner(xml, age=args.age, sex=args.sex, bmi=args.bmi,
                                hrv_estimate=args.hrv_estimate,
                                intervention_date=args.intervention_date)
                combined["methods"][code] = {"label": label, "result": result}
            except Exception as e:
                combined["methods"][code] = {
                    "label": label,
                    "error": str(e),
                    "traceback": traceback.format_exc().splitlines()[-3:],
                }
                print(f"# {code} ERROR: {e}", file=sys.stderr)

    print(json.dumps(combined, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
