# HANDOVER-NOTE: Candidate ranking and diversity selection using configured feasibility, nonlinear residual, and merit criteria.
# Reading entry points: candidate_quality_key, normalized_candidate_distance, select_ranked_diverse_candidates.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Shared feasibility-aware ranking and diversity helpers for OPF beam search."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from math import floor, isfinite

import numpy as np


def candidate_quality_key(
    item: dict,
    *,
    feasibility_tol: float,
    residual_band_width: float,
    merit_penalty: float,
    ranking_mode: str = "banded_merit",
    feasibility_first_threshold: float = 1e-2,
    feasibility_objective_weight: float = 1e-3,
) -> tuple[float, ...]:
    """Return a candidate ranking key while preserving the legacy default."""
    # HANDOVER-CORE: Selection is part of the scientific protocol. Changing residual bands, merit, or tie-breaking changes trajectories and requires matched comparisons.
    residual = float(item["norm_h"])
    objective = float(item["objective"])
    if not isfinite(residual) or not isfinite(objective):
        return (float("inf"),) * 5
    if ranking_mode == "residual_only":
        return (residual,)
    feasible = bool(item.get("check_flag", False)) or residual <= feasibility_tol
    band_width = max(float(residual_band_width), float(feasibility_tol), 1e-12)
    residual_band = 0 if feasible else 1 + floor(residual / band_width)
    if ranking_mode == "feasibility_first":
        threshold = max(float(feasibility_first_threshold), float(feasibility_tol))
        if feasible or residual <= threshold:
            merit = objective + float(merit_penalty) * residual * residual
            return (0.0, merit, residual, objective)
        score = residual * residual + float(feasibility_objective_weight) * objective
        return (1.0, score, residual, objective)
    if ranking_mode != "banded_merit":
        raise ValueError(f"Unsupported candidate ranking mode: {ranking_mode!r}")

    merit = objective + float(merit_penalty) * residual * residual
    return (0.0 if feasible else 1.0, float(residual_band), merit, residual, objective)


def normalized_candidate_distance(
    x_a: Sequence[float],
    x_b: Sequence[float],
    bounds: Sequence[Sequence[float]],
    ignored_indices: Iterable[int] = (),
) -> float:
    """RMS distance after normalizing each non-fixed variable by its full range."""
    a = np.asarray(x_a, dtype=float).reshape(-1)
    b = np.asarray(x_b, dtype=float).reshape(-1)
    widths = np.asarray([float(hi) - float(lo) for lo, hi in bounds], dtype=float)
    if a.shape != b.shape or a.size != widths.size:
        raise ValueError("Candidate vectors and bounds must have matching dimensions.")
    mask = np.ones(a.size, dtype=bool)
    ignored = list(ignored_indices)
    if ignored:
        mask[ignored] = False
    mask &= widths > 1e-12
    if not np.any(mask):
        return 0.0
    scaled_delta = (a[mask] - b[mask]) / widths[mask]
    return float(np.sqrt(np.mean(scaled_delta * scaled_delta)))


def select_ranked_diverse_candidates(
    candidates: Sequence[dict],
    *,
    limit: int,
    key: Callable[[dict], tuple],
    bounds: Sequence[Sequence[float]],
    min_distance: float,
    ignored_indices: Iterable[int] = (),
) -> list[dict]:
    """Greedily keep high-quality separated candidates, then backfill by quality."""
    # HANDOVER-CORE: Retain sufficiently separated candidates after ranking. Wider beams increase exploration and subsequent sampling/refinement cost.
    ordered = sorted(candidates, key=key)
    selected: list[dict] = []
    deferred: list[dict] = []
    for item in ordered:
        sufficiently_distant = all(
            normalized_candidate_distance(
                item["x"], kept["x"], bounds, ignored_indices
            ) >= min_distance
            for kept in selected
        )
        if sufficiently_distant:
            selected.append(item)
            if len(selected) >= limit:
                return selected
        else:
            deferred.append(item)

    # Preserve requested beam width when the QHD pool itself lacks diversity.
    for item in deferred:
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected
