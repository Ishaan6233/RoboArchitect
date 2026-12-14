"""Paired comparison of a revision with the harness it revises, on the same episodes.

An episode the revision plays exactly as recorded has the recorded outcome for both harnesses: a difference of zero,
with no noise. An episode it plays differently continues live from the first difference, for both harnesses, a few
times each; its difference is the revision's mean success there less the reference's. A sign-flip test on these
differences says whether the revision is better or worse beyond run-to-run noise.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


MAX_CONTINUATIONS = 5
ALPHA_BETTER = 0.1  # evidence needed to call a revision better
ALPHA_WORSE = 0.2  # weaker evidence suffices to call it worse
EXACT_LIMIT = 20
DRAWS = 20000


def differences(paired: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """Per episode that left the recording: mean revision success less mean reference success."""
    return {
        prefix + name: float(np.mean(item["revision"]) - np.mean(item["reference"]))
        for name, item in paired["episodes"].items()
        if item["branch_step"] is not None
    }


def sign_flip(values: Iterable[float]) -> tuple[float, float]:
    """One-sided p-values that the mean difference is above zero and below zero. Under no difference, each episode's
    difference is as likely negative as positive; exact up to EXACT_LIMIT nonzero differences, sampled above."""
    values = np.array([value for value in values if value != 0.0], dtype=np.float64)
    if not values.size:
        return 1.0, 1.0
    observed = values.sum()
    if values.size <= EXACT_LIMIT:
        bits = (np.arange(2 ** values.size)[:, None] >> np.arange(values.size)) & 1
        totals = (np.where(bits == 1, 1.0, -1.0) * np.abs(values)).sum(axis=1)
        return float(np.mean(totals >= observed - 1e-9)), float(np.mean(totals <= observed + 1e-9))
    signs = np.random.default_rng(0).choice((-1.0, 1.0), size=(DRAWS, values.size))
    totals = (signs * np.abs(values)).sum(axis=1)
    return float((np.sum(totals >= observed - 1e-9) + 1) / (DRAWS + 1)), float((np.sum(totals <= observed + 1e-9) + 1) / (DRAWS + 1))


def compare(diffs: Mapping[str, float], episodes: int) -> dict[str, Any]:
    p_better, p_worse = sign_flip(diffs.values())
    change = float(sum(diffs.values()) / max(episodes, 1))
    return {
        "episodes": episodes,
        "played_differently": len(diffs),
        "better_on": sum(value > 0 for value in diffs.values()),
        "worse_on": sum(value < 0 for value in diffs.values()),
        "change": change,
        "p_better": p_better,
        "p_worse": p_worse,
        "better": change > 0 and p_better <= ALPHA_BETTER,
        "worse": change < 0 and p_worse <= ALPHA_WORSE,
    }


def summed(*parts: Mapping[str, float]) -> dict[str, float]:
    """Per-episode differences added over successive revisions: the change since the first of them."""
    total: dict[str, float] = {}
    for part in parts:
        for name, value in part.items():
            total[name] = total.get(name, 0.0) + value
    return total
