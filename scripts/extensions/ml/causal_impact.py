#!/usr/bin/env python3
"""
CausalImpact-style intervention effect estimation.

A lightweight, zero-dependency port of the Brodersen et al. (2015) BSTS-based
CausalImpact approach. Given:
  - a target time series (e.g. daily HRV)
  - one or more contemporaneous covariate series (e.g. RHR, steps, sleep)
  - an intervention date

It fits a linear regression of target ~ covariates on the PRE-intervention
period, then projects a counterfactual forward over the post-intervention
period. The intervention effect is (observed - counterfactual). A
bootstrap on residuals yields a 95% credible interval.

For a fully Bayesian BSTS implementation, install `tfp-causalimpact` or
`causalimpact` (Fuks port).

References:
  Brodersen KH, Gallusser F, Koehler J, Remy N, Scott SL (2015). Inferring
    causal impact using Bayesian structural time-series models. Ann Appl
    Stat 9(1):247-274. DOI: 10.1214/14-AOAS788.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import date as date_cls
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common.xml_stream import stream_daily_means  # noqa: E402

TARGETS = {
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierRestingHeartRate": "rhr",
    "HKQuantityTypeIdentifierRespiratoryRate": "resp",
}


def ols_fit(X: list[list[float]], y: list[float]) -> list[float] | None:
    n = len(X)
    if n < 2:
        return None
    k = len(X[0])
    XtX = [[0.0] * k for _ in range(k)]
    Xty = [0.0] * k
    for i in range(n):
        for a in range(k):
            for b in range(k):
                XtX[a][b] += X[i][a] * X[i][b]
            Xty[a] += X[i][a] * y[i]
    # Gauss-Jordan
    aug = [row[:] + [Xty[i]] for i, row in enumerate(XtX)]
    for i in range(k):
        piv = aug[i][i]
        if abs(piv) < 1e-12:
            return None
        for j in range(k + 1):
            aug[i][j] /= piv
        for r in range(k):
            if r != i:
                f = aug[r][i]
                for j in range(k + 1):
                    aug[r][j] -= f * aug[i][j]
    return [aug[i][k] for i in range(k)]


def predict(X: list[list[float]], beta: list[float]) -> list[float]:
    return [sum(b * x for b, x in zip(beta, row)) for row in X]


def analyze_intervention(target: dict[str, float],
                         covariates: dict[str, dict[str, float]],
                         intervention_date: str,
                         post_period_days: int = 60,
                         n_bootstrap: int = 500) -> dict:
    """target: {date: value}; covariates: {covar_name: {date: value}}."""
    rng = random.Random(42)

    # Align everything on common dates
    days = sorted(set(target) & set.intersection(*(set(c) for c in covariates.values())))
    if not days:
        return {"error": "no aligned dates"}

    iv_date = intervention_date
    pre = [d for d in days if d < iv_date]
    post = [d for d in days if d >= iv_date][:post_period_days]
    if len(pre) < 30:
        return {"error": f"pre-period too short ({len(pre)} days, need >=30)"}
    if len(post) < 7:
        return {"error": f"post-period too short ({len(post)} days, need >=7)"}

    covar_names = sorted(covariates.keys())

    def design(date_list):
        return [[1.0] + [covariates[c][d] for c in covar_names] for d in date_list]

    X_pre = design(pre)
    y_pre = [target[d] for d in pre]
    beta = ols_fit(X_pre, y_pre)
    if beta is None:
        return {"error": "OLS fit failed (singular)"}

    # Pre-period residuals for bootstrap
    yhat_pre = predict(X_pre, beta)
    residuals = [y - yh for y, yh in zip(y_pre, yhat_pre)]
    residual_sd = math.sqrt(sum(r ** 2 for r in residuals) / max(len(residuals) - len(beta), 1))

    # Counterfactual on post-period
    X_post = design(post)
    y_post_obs = [target[d] for d in post]
    y_post_cf = predict(X_post, beta)
    effects = [obs - cf for obs, cf in zip(y_post_obs, y_post_cf)]

    avg_effect = mean(effects)
    cumulative_effect = sum(effects)

    # Bootstrap CI on average effect: resample residuals, recompute
    boot_effects = []
    for _ in range(n_bootstrap):
        resampled = [rng.choice(residuals) for _ in range(len(post))]
        cf_b = [cf + r for cf, r in zip(y_post_cf, resampled)]
        boot_effects.append(mean(obs - cb for obs, cb in zip(y_post_obs, cf_b)))
    boot_effects.sort()
    ci_lo = boot_effects[int(0.025 * n_bootstrap)]
    ci_hi = boot_effects[int(0.975 * n_bootstrap)]

    # Pre-period R²
    y_pre_mean = mean(y_pre)
    rss = sum((y - yh) ** 2 for y, yh in zip(y_pre, yhat_pre))
    tss = sum((y - y_pre_mean) ** 2 for y in y_pre)
    r2 = 1 - rss / tss if tss > 0 else 0

    significant = (ci_lo > 0) or (ci_hi < 0)

    return {
        "method": "CausalImpact (Brodersen 2015) — simplified OLS implementation",
        "intervention_date": intervention_date,
        "covariates": covar_names,
        "n_pre_days": len(pre),
        "n_post_days": len(post),
        "pre_period_r_squared": round(r2, 4),
        "residual_sd": round(residual_sd, 3),
        "average_effect": round(avg_effect, 3),
        "average_effect_ci95": [round(ci_lo, 3), round(ci_hi, 3)],
        "cumulative_effect": round(cumulative_effect, 3),
        "significant_at_alpha_0.05": significant,
        "interpretation": _interpret(avg_effect, ci_lo, ci_hi, significant, "target"),
        "coefficients": {
            "intercept": round(beta[0], 4),
            **{name: round(beta[i + 1], 4) for i, name in enumerate(covar_names)},
        },
        "references": [
            "Brodersen KH et al. (2015). Ann Appl Stat 9(1):247-274",
        ],
    }


def _interpret(avg: float, lo: float, hi: float, sig: bool, target_name: str) -> str:
    direction = "increased" if avg > 0 else "decreased"
    if sig:
        return (f"Intervention effect: target {direction} by {abs(avg):.2f} units on average "
                f"(95% CI [{lo:.2f}, {hi:.2f}]) — statistically significant at α=0.05.")
    return (f"Intervention effect: target {direction} by {abs(avg):.2f} units on average "
            f"(95% CI [{lo:.2f}, {hi:.2f}]) — NOT significant (CI crosses zero).")


def analyze(xml_path: Path, intervention_date: str, target_key: str = "hrv",
            covariate_keys: list[str] | None = None,
            post_period_days: int = 60) -> dict:
    daily = stream_daily_means(xml_path, TARGETS, progress_label="CausalImpact")
    if covariate_keys is None:
        covariate_keys = [k for k in ("rhr", "resp") if k != target_key]
    target = {d: m[target_key] for d, m in daily.items() if target_key in m}
    covs = {}
    for ck in covariate_keys:
        covs[ck] = {d: m[ck] for d, m in daily.items() if ck in m}
        if not covs[ck]:
            return {"method": "CausalImpact",
                    "error": f"no data for covariate {ck}"}
    return analyze_intervention(target, covs, intervention_date, post_period_days=post_period_days)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True)
    p.add_argument("--intervention-date", required=True,
                   help="YYYY-MM-DD: first day of intervention")
    p.add_argument("--target", default="hrv", choices=["hrv", "rhr", "resp"])
    p.add_argument("--covariates", nargs="+", default=None,
                   help="defaults to all non-target keys")
    p.add_argument("--post-days", type=int, default=60)
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export), args.intervention_date,
                     target_key=args.target,
                     covariate_keys=args.covariates,
                     post_period_days=args.post_days)
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "error" in result:
            print(f"error: {result['error']}")
            return 1
        print(f"CausalImpact (simplified BSTS)")
        print(f"Intervention: {result['intervention_date']}")
        print(f"Pre R²: {result['pre_period_r_squared']:.3f}")
        print(f"Average effect: {result['average_effect']:.3f} (95% CI [{result['average_effect_ci95'][0]:.3f}, {result['average_effect_ci95'][1]:.3f}])")
        print(f"Significant: {result['significant_at_alpha_0.05']}")
        print(result["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
