"""Detect orbital maneuvers from TLE history: delta n, a, inc, e, RAAN with outlier handling."""

import math
from typing import Any

# Thresholds for maneuver detection (tune for robustness)
# Delta mean motion (rev/day): typical LEO stationkeeping ~1e-4; debris/maneuver ~1e-3+
DELTA_N_THRESHOLD = 5e-4
# Delta a (km): LEO ~0.1–1 km for small maneuvers
DELTA_A_THRESHOLD_KM = 0.5
# Delta inclination (deg)
DELTA_INC_THRESHOLD_DEG = 0.05
# Delta eccentricity
DELTA_E_THRESHOLD = 0.001
# Delta RAAN (deg)
DELTA_RAAN_THRESHOLD_DEG = 0.5


def _mad(x: list[float]) -> float:
    """Median absolute deviation."""
    if len(x) < 2:
        return 0.0
    sorted_x = sorted(x)
    n = len(sorted_x)
    median = sorted_x[n // 2] if n % 2 else (sorted_x[n // 2 - 1] + sorted_x[n // 2]) / 2
    devs = [abs(v - median) for v in x]
    devs_sorted = sorted(devs)
    mad_val = devs_sorted[n // 2] if n % 2 else (devs_sorted[n // 2 - 1] + devs_sorted[n // 2]) / 2
    return mad_val if mad_val > 0 else 1e-12


def _is_outlier(value: float, values: list[float], k: float = 3.0) -> bool:
    """MAD-based outlier: value is outlier if |value - median| > k * MAD."""
    if len(values) < 3:
        return False
    mad_val = _mad(values)
    median = sorted(values)[len(values) // 2]
    return abs(value - median) > k * mad_val


def detect_maneuvers(snapshots: list[dict[str, Any]]) -> dict:
    """
    Detect maneuvers from TLE snapshots.
    Compute deltas between consecutive TLEs; robust outlier detection; return events with confidence.
    """
    events: list[dict] = []
    if len(snapshots) < 2:
        return {"events": [], "total_count": 0}

    n_vals = [s["mean_motion_rev_per_day"] for s in snapshots]
    a_vals = [s["semimajor_axis_km"] for s in snapshots]
    inc_vals = [s["inclination_deg"] for s in snapshots]
    ecc_vals = [s["eccentricity"] for s in snapshots]
    raan_vals = [s["raan_deg"] for s in snapshots]

    for i in range(1, len(snapshots)):
        prev = snapshots[i - 1]
        curr = snapshots[i]

        delta_n = curr["mean_motion_rev_per_day"] - prev["mean_motion_rev_per_day"]
        delta_a = curr["semimajor_axis_km"] - prev["semimajor_axis_km"]
        delta_inc = curr["inclination_deg"] - prev["inclination_deg"]
        delta_e = curr["eccentricity"] - prev["eccentricity"]
        delta_raan = (curr["raan_deg"] - prev["raan_deg"]) % 360
        if delta_raan > 180:
            delta_raan -= 360

        # Reject if any delta is an extreme outlier (likely bad TLE)
        deltas_n = [snapshots[j]["mean_motion_rev_per_day"] - snapshots[j - 1]["mean_motion_rev_per_day"] for j in range(1, len(snapshots))]
        if deltas_n and _is_outlier(delta_n, deltas_n, k=5.0):
            continue

        evidence: list[str] = []
        confidence = 0.0

        is_maneuver = False

        if abs(delta_n) > DELTA_N_THRESHOLD:
            is_maneuver = True
            evidence.append(f"Δn={delta_n:.6f} rev/day")
            confidence = max(confidence, min(1.0, abs(delta_n) / (10 * DELTA_N_THRESHOLD)))

        if abs(delta_a) > DELTA_A_THRESHOLD_KM:
            is_maneuver = True
            evidence.append(f"Δa={delta_a:.3f} km")
            confidence = max(confidence, min(1.0, abs(delta_a) / (5 * DELTA_A_THRESHOLD_KM)))

        if abs(delta_inc) > DELTA_INC_THRESHOLD_DEG:
            is_maneuver = True
            evidence.append(f"Δi={delta_inc:.4f}°")
            confidence = max(confidence, min(1.0, abs(delta_inc) / (2 * DELTA_INC_THRESHOLD_DEG)))

        if abs(delta_e) > DELTA_E_THRESHOLD:
            is_maneuver = True
            evidence.append(f"Δe={delta_e:.6f}")
            confidence = max(confidence, min(1.0, abs(delta_e) / (5 * DELTA_E_THRESHOLD)))

        if abs(delta_raan) > DELTA_RAAN_THRESHOLD_DEG:
            is_maneuver = True
            evidence.append(f"ΔΩ={delta_raan:.4f}°")
            confidence = max(confidence, min(1.0, abs(delta_raan) / (5 * DELTA_RAAN_THRESHOLD_DEG)))

        if is_maneuver and evidence:
            # Confidence at least 0.3 when we have clear evidence
            confidence = max(0.3, min(1.0, confidence + 0.2))
            events.append({
                "epoch_utc": curr["epoch_utc"],
                "delta_mean_motion": round(delta_n, 8),
                "delta_semimajor_axis_km": round(delta_a, 4),
                "delta_inclination_deg": round(delta_inc, 4),
                "delta_eccentricity": round(delta_e, 8),
                "delta_raan_deg": round(delta_raan, 4),
                "confidence": round(confidence, 3),
                "evidence": evidence,
            })

    return {"events": events, "total_count": len(events)}
