"""Shared EWMA and rolling-statistic helpers used by A2, B1, etc."""
from __future__ import annotations

import math
from statistics import mean
from typing import Iterable


def ewma(values: Iterable[float], halflife_days: float | None = None,
         lambda_: float | None = None) -> list[float]:
    """Exponentially-weighted moving average.

    Either pass `lambda_` directly (= 2/(N+1) convention) or pass `halflife_days`.
    """
    if lambda_ is None:
        if halflife_days is None:
            raise ValueError("specify either lambda_ or halflife_days")
        lambda_ = 1 - math.exp(-math.log(2) / halflife_days)
    s = None
    out = []
    for v in values:
        s = v if s is None else lambda_ * v + (1 - lambda_) * s
        out.append(s)
    return out


def rolling_mean(values: list[float], window: int) -> list[float | None]:
    out: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < window:
            out.append(None)
        else:
            out.append(mean(values[i + 1 - window:i + 1]))
    return out


def chronic_sd(values: list[float], window: int) -> list[float | None]:
    out: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < window:
            out.append(None)
            continue
        chunk = values[i + 1 - window:i + 1]
        m = mean(chunk)
        out.append(math.sqrt(sum((v - m) ** 2 for v in chunk) / (len(chunk) - 1)))
    return out


def smallest_worthwhile_change(values: list[float], window: int = 60) -> float:
    """SWC = 0.5 * personal SD over chronic window (Williams 2017)."""
    if len(values) < 2:
        return 0.0
    chunk = values[-window:] if len(values) >= window else values
    m = mean(chunk)
    sd = math.sqrt(sum((v - m) ** 2 for v in chunk) / (len(chunk) - 1))
    return 0.5 * sd
