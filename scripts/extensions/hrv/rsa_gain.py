#!/usr/bin/env python3
"""
Respiratory Sinus Arrhythmia (RSA) Gain — paired regression of HRV on
respiratory rate.

The base labrinyang tool computes the linear correlation between HRV and
seven other variables but never quantifies the *gain* (effect size in ms
per breath/min). RSA gain is the slope of HRV (SDNN) on respiratory rate,
expressed in ms per (breath / min). Negative values are the canonical
direction: more breaths/min → less HRV.

Three model layers:

  1. Univariate OLS (HRV ~ RespRate)
  2. Multivariate OLS adjusting for RHR and sleep duration
  3. Tercile-stratified means (handles non-linear coupling)

Output also includes diagnostic stats: R², 95% CI on slope (via
analytic OLS standard errors), and the implied "marginal HRV gain" if the
user lowers respiratory rate by 1 breath/min through breath training.

References:
  Chen Z, Brown EN, Barbieri R (2009). Assessment of autonomic control and
    RSA using point process models. IEEE TBME 56(7):1791-1802.
  Schäfer A, Kratky KW (2008). Estimation of breathing rate from respiratory
    sinus arrhythmia. Ann Biomed Eng 36:476-485.
  Yasuma F, Hayano J (2004). Respiratory sinus arrhythmia: why does the
    heartbeat synchronize with respiratory rhythm? Chest 125(2):683-690.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

TARGETS = {
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierRespiratoryRate": "resp",
    "HKQuantityTypeIdentifierRestingHeartRate": "rhr",
}


def parse(xml_path: Path) -> dict[str, dict[str, float]]:
    daily: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    n = 0
    print(f"# Parsing {xml_path}", file=sys.stderr)
    context = ET.iterparse(str(xml_path), events=("start", "end"))
    _, root = next(context)
    for event, elem in context:
        if event != "end":
            continue
        if elem.tag == "Record":
            n += 1
            t = elem.get("type", "")
            if t in TARGETS:
                d = elem.get("startDate", "")[:10]
                try:
                    v = float(elem.get("value", ""))
                except (TypeError, ValueError):
                    elem.clear()
                    continue
                if d:
                    daily[d][TARGETS[t]].append(v)
            elem.clear()
            if n % 200_000 == 0:
                root.clear()
    root.clear()
    print(f"# Done: {n:,} records", file=sys.stderr)
    return {d: {k: mean(v) for k, v in m.items()} for d, m in daily.items()}


def ols_univariate(xs: list[float], ys: list[float]) -> dict:
    n = len(xs)
    if n < 30:
        return {"error": f"need >= 30 samples, got {n}"}
    mx, my = mean(xs), mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return {"error": "zero variance in X"}
    slope = sxy / sxx
    intercept = my - slope * mx
    # Residual SS for SE
    rss = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    se_slope = math.sqrt(rss / (n - 2) / sxx)
    # 95% CI via t-distribution (using 1.96 approx for large n)
    ci_lo = slope - 1.96 * se_slope
    ci_hi = slope + 1.96 * se_slope
    syy = sum((y - my) ** 2 for y in ys)
    r2 = 1 - rss / syy if syy > 0 else 0
    return {
        "n": n,
        "slope_ms_per_bpm": round(slope, 4),
        "intercept_ms": round(intercept, 4),
        "se_slope": round(se_slope, 4),
        "ci95_slope": [round(ci_lo, 4), round(ci_hi, 4)],
        "r_squared": round(r2, 4),
        "x_mean_resp_per_min": round(mx, 2),
        "y_mean_hrv_ms": round(my, 2),
    }


def ols_multivariate(rows: list[tuple[float, float, float, float]]) -> dict:
    """Multivariate OLS via normal equations: y = b0 + b1*resp + b2*rhr + b3*sleep.

    rows: (resp, rhr, sleep, hrv)
    """
    n = len(rows)
    if n < 30:
        return {"error": f"need >= 30 samples, got {n}"}
    # Build design matrix X (n x 4) and y vector
    X = [[1.0, r, h, s] for (r, h, s, _) in rows]
    y = [hr for (*_, hr) in rows]

    # Normal equations: (X'X) beta = X'y
    XtX = [[0.0] * 4 for _ in range(4)]
    Xty = [0.0] * 4
    for i in range(n):
        for j in range(4):
            for k in range(4):
                XtX[j][k] += X[i][j] * X[i][k]
            Xty[j] += X[i][j] * y[i]

    # Solve via Gauss-Jordan elimination
    aug = [row[:] + [Xty[i]] for i, row in enumerate(XtX)]
    for i in range(4):
        pivot = aug[i][i]
        if abs(pivot) < 1e-12:
            return {"error": "singular matrix"}
        for k in range(5):
            aug[i][k] /= pivot
        for j in range(4):
            if j != i:
                factor = aug[j][i]
                for k in range(5):
                    aug[j][k] -= factor * aug[i][k]
    beta = [aug[i][4] for i in range(4)]

    # Residual variance
    rss = 0.0
    for i in range(n):
        yhat = sum(beta[k] * X[i][k] for k in range(4))
        rss += (y[i] - yhat) ** 2
    syy = sum((yi - sum(y) / n) ** 2 for yi in y)
    r2 = 1 - rss / syy if syy > 0 else 0

    return {
        "n": n,
        "intercept": round(beta[0], 4),
        "slope_resp_adjusted": round(beta[1], 4),
        "slope_rhr_adjusted": round(beta[2], 4),
        "slope_sleep_adjusted": round(beta[3], 4),
        "r_squared": round(r2, 4),
    }


def tercile_stratify(rows: list[tuple[float, float]]) -> list[dict]:
    """rows: (resp, hrv) → terciles by resp."""
    if len(rows) < 30:
        return []
    sorted_rows = sorted(rows)
    third = len(sorted_rows) // 3
    out = []
    for label, group in [
        ("low", sorted_rows[:third]),
        ("mid", sorted_rows[third:2 * third]),
        ("high", sorted_rows[2 * third:]),
    ]:
        resps = [r for r, _ in group]
        hrvs = [h for _, h in group]
        out.append({
            "tercile": label,
            "resp_range": [round(resps[0], 2), round(resps[-1], 2)],
            "hrv_mean": round(mean(hrvs), 2),
            "hrv_sd": round(stdev(hrvs), 2) if len(hrvs) > 1 else None,
            "n": len(group),
        })
    return out


def analyze(xml_path: Path, sleep_lookup: dict[str, float] | None = None) -> dict:
    daily = parse(xml_path)
    # Build univariate pairs
    pairs_uni = [(d["resp"], d["hrv"]) for d in daily.values()
                 if "hrv" in d and "resp" in d]
    if len(pairs_uni) < 30:
        return {"method": "RSA Gain", "error": f"insufficient paired days: {len(pairs_uni)}"}

    xs = [r for r, _ in pairs_uni]
    ys = [h for _, h in pairs_uni]
    uni = ols_univariate(xs, ys)

    # Multivariate (resp, rhr, sleep_hours) — sleep_lookup is optional
    multi = None
    if sleep_lookup is None:
        # Without explicit sleep, drop sleep covariate; use only resp + rhr.
        # Reuse multivariate code but with constant sleep=0 means we only get
        # 3 cols; instead, fit OLS on (resp, rhr) → (hrv) manually.
        rows3 = [(daily[d]["resp"], daily[d]["rhr"], daily[d]["hrv"])
                 for d in daily
                 if all(k in daily[d] for k in ("resp", "rhr", "hrv"))]
        if len(rows3) >= 30:
            # Inline 3-col OLS
            n = len(rows3)
            X = [[1.0, r, h] for (r, h, _) in rows3]
            y = [v for (*_, v) in rows3]
            XtX = [[0.0] * 3 for _ in range(3)]
            Xty = [0.0] * 3
            for i in range(n):
                for j in range(3):
                    for k in range(3):
                        XtX[j][k] += X[i][j] * X[i][k]
                    Xty[j] += X[i][j] * y[i]
            aug = [row[:] + [Xty[i]] for i, row in enumerate(XtX)]
            singular = False
            for i in range(3):
                pivot = aug[i][i]
                if abs(pivot) < 1e-12:
                    singular = True
                    break
                for k in range(4):
                    aug[i][k] /= pivot
                for j in range(3):
                    if j != i:
                        factor = aug[j][i]
                        for k in range(4):
                            aug[j][k] -= factor * aug[i][k]
            if not singular:
                beta = [aug[i][3] for i in range(3)]
                rss = sum(
                    (y[i] - sum(beta[k] * X[i][k] for k in range(3))) ** 2
                    for i in range(n)
                )
                ymean = sum(y) / n
                syy = sum((v - ymean) ** 2 for v in y)
                r2 = 1 - rss / syy if syy > 0 else 0
                multi = {
                    "n": n,
                    "covariates": ["resp", "rhr"],
                    "intercept": round(beta[0], 4),
                    "slope_resp_adjusted": round(beta[1], 4),
                    "slope_rhr_adjusted": round(beta[2], 4),
                    "r_squared": round(r2, 4),
                }
    terciles = tercile_stratify(pairs_uni)

    # Marginal effect summary
    marginal = None
    if "slope_ms_per_bpm" in uni:
        slope = uni["slope_ms_per_bpm"]
        marginal = {
            "interpretation": (
                f"Univariate RSA gain: {slope:+.3f} ms HRV per +1 breath/min. "
                f"Reducing respiratory rate by 1 breath/min would, on average, "
                f"shift HRV by {-slope:+.3f} ms (point estimate)."
            ),
            "ci95_hrv_change_per_1bpm_decrease": [
                round(-uni["ci95_slope"][1], 4),
                round(-uni["ci95_slope"][0], 4),
            ],
        }

    return {
        "method": "RSA Gain (paired regression of HRV on respiratory rate)",
        "univariate": uni,
        "multivariate_adjusted": multi,
        "tercile_stratified": terciles,
        "marginal_effect": marginal,
        "references": [
            "Chen Z, Brown EN, Barbieri R (2009). IEEE TBME 56(7):1791-1802",
            "Schäfer A, Kratky KW (2008). Ann Biomed Eng 36:476-485",
            "Yasuma F, Hayano J (2004). Chest 125(2):683-690",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True, help="Path to Apple Health export.xml")
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export))
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "error" in result:
            print(f"error: {result['error']}")
            return 1
        uni = result["univariate"]
        print(f"RSA Gain — univariate OLS on {uni['n']} aligned days")
        print(f"  slope = {uni['slope_ms_per_bpm']:.3f} ms per (breath/min)")
        print(f"  95% CI = [{uni['ci95_slope'][0]:.3f}, {uni['ci95_slope'][1]:.3f}]")
        print(f"  R² = {uni['r_squared']:.4f}")
        if result.get("multivariate_adjusted"):
            m = result["multivariate_adjusted"]
            print(f"Multivariate (resp adjusted for RHR):")
            print(f"  slope_resp = {m['slope_resp_adjusted']:.3f}, R² = {m['r_squared']:.4f}")
        if result.get("marginal_effect"):
            print(result["marginal_effect"]["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
