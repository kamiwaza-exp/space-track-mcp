"""
Statistical maneuver detection (PRD v2).

Replaces delta-between-consecutive-TLEs with:
1. Hypothesis testing against expected orbital evolution
2. Z-score >= 6 for candidate
3. Persistence >= 3 consecutive TLEs
4. Classification (reboost, deboost, plane change, phasing, etc.)
5. Confidence reduced when B* correlation high (drag-dominated)
"""

from typing import Any

from .orbit_dynamics_interpreter import (
    MANEUVER_Z_SCORE_MIN,
    PERSISTENCE_MIN_TLES,
    fit_expected_orbit_evolution,
)


def _classify_maneuver(
    delta_a_km: float,
    delta_inc_deg: float,
    delta_raan_deg: float,
    delta_e: float,
) -> tuple[str, float, list[str]]:
    """
    Classify maneuver type from dominant element change.
    Returns (type, confidence_delta, evidence).
    """
    abs_a = abs(delta_a_km)
    abs_inc = abs(delta_inc_deg)
    abs_raan = abs(delta_raan_deg)
    abs_e = abs(delta_e)

    evidence = []
    conf_delta = 0.0
    maneuver_type = "unknown"

    if abs_a > 0.5 and abs_a >= max(abs_inc * 50, abs_e * 500):
        if delta_a_km > 0:
            maneuver_type = "reboost"
            evidence.append(f"semi-major axis increase Δa={delta_a_km:.2f} km")
        else:
            maneuver_type = "deboost"
            evidence.append(f"semi-major axis decrease Δa={delta_a_km:.2f} km")
        conf_delta = min(0.3, abs_a / 20)
    elif abs_inc > 0.05 and abs_inc >= max(abs_raan * 0.5, abs_e * 50):
        maneuver_type = "plane_change"
        evidence.append(f"inclination change Δi={delta_inc_deg:.4f}°")
        conf_delta = min(0.3, abs_inc)
    elif abs_raan > 0.5 and abs_raan >= max(abs_inc, abs_e * 50):
        maneuver_type = "phasing_maneuver"
        evidence.append(f"RAAN step change ΔΩ={delta_raan_deg:.4f}°")
        conf_delta = min(0.2, abs_raan / 5)
    elif abs_e > 0.001 and abs_e >= max(abs_a / 500, abs_inc / 50):
        maneuver_type = "impulse_burn"
        evidence.append(f"eccentricity spike Δe={delta_e:.6f}")
        conf_delta = min(0.2, abs_e * 50)

    return maneuver_type, conf_delta, evidence


def detect_maneuvers_v2(
    snapshots: list[dict[str, Any]],
    window_days: float = 14.0,
) -> dict[str, Any]:
    """
    Statistical maneuver detection using expected orbit evolution.

    Requirements:
    - |z_score| >= 6 for candidate
    - Persistence: new orbit must remain for >= 3 consecutive TLEs
    - Confidence reduced when drag-dominated (high B* correlation)
    """
    if len(snapshots) < PERSISTENCE_MIN_TLES + 2:
        return {
            "events": [],
            "total_count": 0,
            "method": "statistical_v2",
            "evidence": ["Insufficient TLEs for persistence check"],
            "alternative_explanations": ["Need ≥5 TLEs for credible detection"],
        }

    # Step 1: Build expected evolution model
    evolution = fit_expected_orbit_evolution(snapshots, window_days=window_days)
    sigma = evolution.fit_error_sigma
    if sigma < 1e-12:
        sigma = 1e-8

    n_vals = [s["mean_motion_rev_per_day"] for s in snapshots]
    a_vals = [s["semimajor_axis_km"] for s in snapshots]
    inc_vals = [s["inclination_deg"] for s in snapshots]
    ecc_vals = [s["eccentricity"] for s in snapshots]
    raan_vals = [s["raan_deg"] for s in snapshots]

    # Step 2: Residual analysis
    expected_n = evolution.expected_mean_motion
    if len(expected_n) != len(n_vals):
        return {"events": [], "total_count": 0, "method": "statistical_v2", "evidence": [], "alternative_explanations": []}

    residuals = [n_vals[i] - expected_n[i] for i in range(len(n_vals))]
    z_scores = [r / sigma if sigma > 0 else 0 for r in residuals]

    # Step 3: Find candidate epochs (|z| >= 6)
    candidates: list[int] = []
    for i in range(1, len(z_scores)):
        if abs(z_scores[i]) >= MANEUVER_Z_SCORE_MIN:
            candidates.append(i)

    # Step 4: Persistence requirement
    events: list[dict] = []
    used = set()

    for idx in candidates:
        if idx in used:
            continue
        # Check: do we have ≥ PERSISTENCE_MIN_TLES consecutive TLEs after idx with same-sign offset?
        sign = 1 if residuals[idx] > 0 else -1
        persist_count = 1
        for j in range(idx + 1, min(idx + PERSISTENCE_MIN_TLES + 1, len(residuals))):
            if sign * residuals[j] > sigma:  # Same direction, above noise
                persist_count += 1
                used.add(j)
            else:
                break

        if persist_count < PERSISTENCE_MIN_TLES:
            continue  # Not persistent → catalog noise

        used.add(idx)

        # Compute deltas vs pre-maneuver baseline
        pre_idx = max(0, idx - 2)
        delta_n = n_vals[idx] - n_vals[pre_idx]
        delta_a = a_vals[idx] - a_vals[pre_idx]
        delta_inc = inc_vals[idx] - inc_vals[pre_idx]
        delta_e = ecc_vals[idx] - ecc_vals[pre_idx]
        delta_raan = raan_vals[idx] - raan_vals[pre_idx]
        if delta_raan > 180:
            delta_raan -= 360
        elif delta_raan < -180:
            delta_raan += 360

        # Classify
        mtype, conf_delta, mtype_evidence = _classify_maneuver(delta_a, delta_inc, delta_raan, delta_e)

        # Base confidence from z-score
        z = abs(z_scores[idx])
        base_conf = min(0.95, 0.5 + 0.05 * (z - MANEUVER_Z_SCORE_MIN))
        confidence = base_conf + conf_delta

        # Reduce if drag-dominated
        if evolution.drag_dominated:
            confidence *= 0.7

        evidence_list = [
            f"persistent mean motion shift (z={z:.1f})",
            f"persistence: {persist_count} consecutive TLEs",
        ] + mtype_evidence

        alternatives = []
        if evolution.drag_dominated:
            alternatives.append("High B* correlation; drag modeling uncertainty")
        alternatives.append("Catalog refit (unlikely given persistence)")

        events.append({
            "epoch_utc": snapshots[idx]["epoch_utc"],
            "maneuver_type": mtype,
            "delta_mean_motion": round(delta_n, 8),
            "delta_semimajor_axis_km": round(delta_a, 4),
            "delta_inclination_deg": round(delta_inc, 4),
            "delta_eccentricity": round(delta_e, 8),
            "delta_raan_deg": round(delta_raan, 4),
            "z_score": round(z, 2),
            "confidence": round(min(0.95, confidence), 3),
            "evidence": evidence_list,
            "alternative_explanations": alternatives,
        })

    return {
        "events": events,
        "total_count": len(events),
        "method": "statistical_v2",
        "evidence": [
            f"Expected evolution fit (σ={sigma:.2e} rev/day)",
            f"Persistence requirement: ≥{PERSISTENCE_MIN_TLES} TLEs",
            f"Z-score threshold: ≥{MANEUVER_Z_SCORE_MIN}",
            f"Drag dominated: {evolution.drag_dominated}",
        ],
        "alternative_explanations": ["Catalog noise" if not events else "None"],
    }
