"""
Orbit Dynamics Interpreter (PRD v2).

Sits between TLE feature extraction and behavioral inference.
Models: "What portion of orbital change is explainable by physics vs operator action?"

Performs:
- Drag modeling (B* correlation)
- Noise estimation (fit error sigma)
- Persistence analysis (credible change must persist)
- Statistical credibility scoring

Nothing downstream may classify behavior without this module.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Z-score threshold for candidate maneuver (PRD §4.2)
MANEUVER_Z_SCORE_MIN = 6.0
# Persistence requirement: new orbit must remain for ≥ N consecutive TLEs
PERSISTENCE_MIN_TLES = 3
# Sliding window for expected evolution fit (days)
FIT_WINDOW_DAYS = 14.0


@dataclass
class ExpectedEvolutionModel:
    """Expected orbital evolution from physics (drag)."""

    expected_mean_motion: list[float] = field(default_factory=list)
    drag_rate_rev_per_day_per_day: float = 0.0
    fit_error_sigma: float = 0.0
    fit_quality: str = "unknown"  # high | medium | low
    bstar_correlation: float = 0.0
    drag_dominated: bool = False


@dataclass
class CredibilityResult:
    """TLE credibility and interpretation reliability."""

    tracking_quality: str  # high | medium | low
    interpretation_reliability: float  # 0-1
    evidence: list[str] = field(default_factory=list)
    alternative_explanations: list[str] = field(default_factory=list)


def _epoch_to_days(epoch_utc: str, ref_epoch: str) -> float:
    """Convert epoch ISO to days since reference."""
    from datetime import datetime, timezone

    try:
        t = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00"))
        ref = datetime.fromisoformat(ref_epoch.replace("Z", "+00:00"))
        return (t - ref).total_seconds() / 86400.0
    except Exception:
        return 0.0


def _robust_linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """
    Robust linear regression: y = a + b*x.
    Uses RANSAC-like approach: fit on inliers (median residual < 2*MAD).
    Returns (slope, intercept, residual_sigma).
    """
    if len(x) < 3:
        return 0.0, float(np.median(y)) if len(y) else 0.0, 1e-6

    # Initial OLS fit
    A = np.column_stack([np.ones_like(x), x])
    coeffs, residuals, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    if rank < 2:
        return 0.0, float(y[0]), 1e-6

    slope, intercept = float(coeffs[1]), float(coeffs[0])
    pred = intercept + slope * x
    res = y - pred

    # Robust sigma: MAD of residuals
    mad = np.median(np.abs(res - np.median(res)))
    mad = max(mad, 1e-12)
    sigma = 1.4826 * mad  # MAD to sigma conversion

    # Iterative: downweight outliers and refit
    for _ in range(2):
        inliers = np.abs(res) < 3 * sigma
        if np.sum(inliers) < 3:
            break
        A2 = A[inliers]
        y2 = y[inliers]
        coeffs2, _, rank2, _ = np.linalg.lstsq(A2, y2, rcond=None)
        if rank2 >= 2:
            slope, intercept = float(coeffs2[1]), float(coeffs2[0])
            pred = intercept + slope * x
            res = y - pred
            mad = np.median(np.abs(res[inliers] - np.median(res[inliers])))
            mad = max(mad, 1e-12)
            sigma = 1.4826 * mad

    return slope, intercept, sigma


def fit_expected_orbit_evolution(
    snapshots: list[dict[str, Any]],
    window_days: float = FIT_WINDOW_DAYS,
) -> ExpectedEvolutionModel:
    """
    Build expected orbit evolution model for mean motion.

    n(t) = linear_decay * t + intercept
    Linear decay models atmospheric drag. Uses robust regression.
    """
    if len(snapshots) < 3:
        return ExpectedEvolutionModel(fit_quality="low")

    n_vals = np.array([s["mean_motion_rev_per_day"] for s in snapshots])
    bstar_vals = np.array([s.get("bstar", 0.0) for s in snapshots])
    epochs = [s["epoch_utc"] for s in snapshots]
    ref = epochs[0]
    days = np.array([_epoch_to_days(e, ref) for e in epochs])

    # Limit to window
    mask = days <= window_days
    if np.sum(mask) < 3:
        mask = np.ones(len(days), dtype=bool)
    x = days[mask]
    y = n_vals[mask]

    slope, intercept, sigma = _robust_linear_fit(x, y)
    expected_n = intercept + slope * days

    # B* vs mean motion change correlation
    delta_n = np.diff(n_vals)
    delta_bstar = np.diff(bstar_vals)
    if len(delta_n) > 2 and np.std(delta_bstar) > 1e-12:
        corr = np.corrcoef(delta_n, delta_bstar)[0, 1]
        corr = 0.0 if np.isnan(corr) else float(corr)
    else:
        corr = 0.0

    drag_dominated = abs(corr) > 0.6
    fit_quality = "high" if sigma < 1e-5 else ("medium" if sigma < 5e-5 else "low")

    return ExpectedEvolutionModel(
        expected_mean_motion=list(expected_n),
        drag_rate_rev_per_day_per_day=slope,
        fit_error_sigma=max(sigma, 1e-8),
        fit_quality=fit_quality,
        bstar_correlation=corr,
        drag_dominated=drag_dominated,
    )


def compute_tle_credibility(
    snapshots: list[dict[str, Any]],
    evolution_model: ExpectedEvolutionModel | None = None,
) -> CredibilityResult:
    """
    Evaluate TLE credibility: update cadence, element noise, residual fit error.

    Returns tracking_quality (high/medium/low) and interpretation_reliability (0-1).
    """
    if len(snapshots) < 2:
        return CredibilityResult(
            tracking_quality="low",
            interpretation_reliability=0.0,
            evidence=["Insufficient TLE history"],
        )

    evidence: list[str] = []
    alternatives: list[str] = []

    # Update cadence
    epochs = [s["epoch_utc"] for s in snapshots]
    from datetime import datetime, timezone

    gaps = []
    for i in range(1, len(epochs)):
        try:
            t0 = datetime.fromisoformat(epochs[i - 1].replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(epochs[i].replace("Z", "+00:00"))
            gaps.append((t1 - t0).total_seconds() / 3600)
        except Exception:
            pass
    mean_gap_h = np.mean(gaps) if gaps else 24
    max_gap_h = np.max(gaps) if gaps else 24

    if mean_gap_h < 12:
        evidence.append("High update cadence (<12h mean)")
    elif mean_gap_h < 48:
        evidence.append("Medium update cadence")
    else:
        evidence.append("Low update cadence")
        alternatives.append("Sparse updates may cause false maneuver detections")

    if max_gap_h > 168:
        alternatives.append("Gaps >7 days reduce interpretability")

    # Element noise (MAD of consecutive deltas)
    n_vals = [s["mean_motion_rev_per_day"] for s in snapshots]
    deltas = [n_vals[i] - n_vals[i - 1] for i in range(1, len(n_vals))]
    mad_delta = np.median(np.abs(np.array(deltas) - np.median(deltas))) if deltas else 1e-6
    mad_delta = max(mad_delta, 1e-12)

    if evolution_model:
        sigma = evolution_model.fit_error_sigma
        evidence.append(f"Fit error sigma: {sigma:.2e} rev/day")
        if evolution_model.drag_dominated:
            evidence.append("Drag-dominated evolution (high B* correlation)")
            alternatives.append("Maneuver confidence reduced during drag-dominated periods")
    else:
        sigma = mad_delta * 1.5
        evolution_model = ExpectedEvolutionModel(fit_error_sigma=sigma)

    # Interpretation reliability score
    cadence_score = 1.0 - min(1.0, mean_gap_h / 72) * 0.5
    noise_score = max(0, 1 - mad_delta / 1e-4)
    fit_score = 1.0 if evolution_model.fit_quality == "high" else (0.7 if evolution_model.fit_quality == "medium" else 0.4)
    reliability = (cadence_score + noise_score + fit_score) / 3.0

    if reliability >= 0.7:
        tracking_quality = "high"
    elif reliability >= 0.4:
        tracking_quality = "medium"
    else:
        tracking_quality = "low"

    return CredibilityResult(
        tracking_quality=tracking_quality,
        interpretation_reliability=round(reliability, 3),
        evidence=evidence,
        alternative_explanations=alternatives,
    )
