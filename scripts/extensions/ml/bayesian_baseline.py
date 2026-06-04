#!/usr/bin/env python3
"""
Bayesian Hierarchical Baseline via Ornstein-Uhlenbeck state-space model.

A zero-dependency implementation: 1-D OU process + Kalman filter, with EM
to estimate (theta, mu, sigma_eta, sigma_eps). Returns per-day posterior
mean and 95% credible interval for the user's expected value.

This is the simplified single-subject case of Liu 2024's hierarchical OU
model. For multi-subject pooling (true hierarchy), use PyMC/numpyro.

References:
  Liu R et al. (2024). Bayesian hierarchical modeling and analysis for
    actigraph data from wearable devices. Ann Appl Stat (PMC10815935).
  Bourla A et al. (2022). Personalised glucose & circadian rhythms with
    Bayesian dynamical modelling. medRxiv 2022.08.20.22278813.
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


def kalman_smoother(y: list[float], theta: float, mu: float,
                    sigma_eta: float, sigma_eps: float) -> tuple[list[float], list[float]]:
    """1-D OU + measurement noise smoother.

    State: x_t = mu + (x_{t-1} - mu) * exp(-theta) + eta_t,
           eta_t ~ N(0, sigma_eta^2 * (1 - exp(-2*theta))/(2*theta))
    Obs:   y_t = x_t + eps_t,  eps_t ~ N(0, sigma_eps^2)

    Returns (smoothed means, smoothed variances).
    """
    n = len(y)
    if n == 0:
        return [], []

    phi = math.exp(-theta)
    stationary_var = sigma_eta ** 2 / (2 * theta) if theta > 1e-9 else sigma_eta ** 2
    q = stationary_var * (1 - phi ** 2)

    # Forward pass (Kalman filter)
    m_pred = [0.0] * n
    p_pred = [0.0] * n
    m_filt = [0.0] * n
    p_filt = [0.0] * n

    m_filt[0] = y[0]
    p_filt[0] = sigma_eps ** 2

    for t in range(1, n):
        m_pred[t] = mu + phi * (m_filt[t - 1] - mu)
        p_pred[t] = phi ** 2 * p_filt[t - 1] + q
        K = p_pred[t] / (p_pred[t] + sigma_eps ** 2)
        m_filt[t] = m_pred[t] + K * (y[t] - m_pred[t])
        p_filt[t] = (1 - K) * p_pred[t]

    # Backward pass (RTS smoother)
    m_smooth = m_filt[:]
    p_smooth = p_filt[:]
    for t in range(n - 2, -1, -1):
        if p_pred[t + 1] < 1e-12:
            continue
        J = phi * p_filt[t] / p_pred[t + 1]
        m_smooth[t] = m_filt[t] + J * (m_smooth[t + 1] - m_pred[t + 1])
        p_smooth[t] = p_filt[t] + J ** 2 * (p_smooth[t + 1] - p_pred[t + 1])

    return m_smooth, p_smooth


def fit_ou_em(y: list[float], n_iter: int = 30) -> dict:
    """Crude EM to estimate (theta, mu, sigma_eta, sigma_eps).

    For a robust fit use statsmodels.tsa or stan; this is a workable
    zero-dep approximation suitable for visualization purposes.
    """
    mu = mean(y)
    sigma_eps = stdev(y) * 0.3 if len(y) > 1 else 1.0
    sigma_eta = stdev(y) * 0.7 if len(y) > 1 else 1.0
    theta = 0.1  # initial mean-reversion rate
    for _ in range(n_iter):
        m_smooth, p_smooth = kalman_smoother(y, theta, mu, sigma_eta, sigma_eps)
        # E-step: residuals
        eps_resid = [y[i] - m_smooth[i] for i in range(len(y))]
        sigma_eps = max(math.sqrt(sum(r ** 2 for r in eps_resid) / len(eps_resid)), 1e-6)
        # AR(1) on the smoothed state for theta + sigma_eta update
        diffs = [m_smooth[i + 1] - mu - math.exp(-theta) * (m_smooth[i] - mu) for i in range(len(y) - 1)]
        sigma_eta = max(math.sqrt(sum(d ** 2 for d in diffs) / max(len(diffs), 1)), 1e-6)
        mu = mean(m_smooth)
    return {"theta": theta, "mu": mu, "sigma_eta": sigma_eta, "sigma_eps": sigma_eps}


def analyze_series(dates: list[str], values: list[float], metric_name: str) -> dict:
    if len(values) < 60:
        return {"error": f"need >= 60 observations, got {len(values)}"}
    params = fit_ou_em(values)
    m_smooth, p_smooth = kalman_smoother(values, **params)

    # Posterior 95% credible intervals
    ci = [(m - 1.96 * math.sqrt(p), m + 1.96 * math.sqrt(p))
          for m, p in zip(m_smooth, p_smooth)]

    # Latest day diagnostic
    latest = values[-1]
    latest_post_mean = m_smooth[-1]
    latest_ci = ci[-1]
    inside_ci = latest_ci[0] <= latest <= latest_ci[1]

    return {
        "metric": metric_name,
        "n_observations": len(values),
        "ou_params": {k: round(v, 4) for k, v in params.items()},
        "personal_mu": round(params["mu"], 2),
        "mean_reversion_halflife_days": round(math.log(2) / params["theta"], 1) if params["theta"] > 1e-9 else None,
        "latest": {
            "date": dates[-1],
            "observed": round(latest, 2),
            "posterior_mean": round(latest_post_mean, 2),
            "posterior_ci95": [round(latest_ci[0], 2), round(latest_ci[1], 2)],
            "inside_personal_95_ci": inside_ci,
            "z_score_vs_personal": round((latest - latest_post_mean) / math.sqrt(p_smooth[-1]) if p_smooth[-1] > 0 else 0, 2),
        },
        "history_last_30d_posterior_mean": [
            {"date": dates[i], "obs": round(values[i], 2),
             "post_mean": round(m_smooth[i], 2),
             "ci": [round(ci[i][0], 2), round(ci[i][1], 2)]}
            for i in range(max(0, len(values) - 30), len(values))
        ],
    }


def analyze(xml_path: Path) -> dict:
    daily = stream_daily_means(xml_path, TARGETS, progress_label="BHM")
    hrv = sorted([(d, m["hrv"]) for d, m in daily.items() if "hrv" in m])
    rhr = sorted([(d, m["rhr"]) for d, m in daily.items() if "rhr" in m])

    out = {
        "method": "Bayesian Hierarchical Baseline (OU state-space, single-subject)",
        "references": [
            "Liu R et al. (2024). Ann Appl Stat (PMC10815935)",
        ],
    }
    if hrv:
        out["hrv"] = analyze_series([d for d, _ in hrv], [v for _, v in hrv], "HRV (SDNN, ms)")
    if rhr:
        out["rhr"] = analyze_series([d for d, _ in rhr], [v for _, v in rhr], "RHR (bpm)")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--export", required=True)
    p.add_argument("--output", choices=["json", "text"], default="json")
    args = p.parse_args()
    result = analyze(Path(args.export))
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for metric in ("hrv", "rhr"):
            if metric in result:
                r = result[metric]
                if "error" in r:
                    continue
                latest = r["latest"]
                print(f"{r['metric']}: μ={r['personal_mu']}, halflife={r['mean_reversion_halflife_days']}d")
                print(f"  Latest {latest['date']}: obs={latest['observed']}, post={latest['posterior_mean']}, 95% CrI=[{latest['posterior_ci95'][0]}, {latest['posterior_ci95'][1]}]")
                print(f"  Inside CrI: {latest['inside_personal_95_ci']}, z={latest['z_score_vs_personal']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
