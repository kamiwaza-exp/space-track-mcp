"""
Maneuver detection PRD: Conservative thresholds, consolidation, noise model.

- Minimum detectable: |Δa| >= 0.5 km OR |Δn| >= 0.001 rev/day
- Robust baseline (median filter)
- Event consolidation within 6-12 hour window
- Noise model output
"""

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

# Minimum thresholds (PRD FR3)
DELTA_A_MIN_KM = 0.5
DELTA_N_MIN_REV_PER_DAY = 0.001
CONSOLIDATION_HOURS = 12
NOISE_WINDOW = 7  # points for local median


def _epoch_to_datetime(epoch_utc: str) -> datetime | None:
    try:
        return datetime.fromisoformat(epoch_utc.replace("Z", "+00:00"))
    except Exception:
        return None


def _noise_model(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute robust noise stats from consecutive TLE deltas."""
    if len(snapshots) < 2:
        return {"median_abs_delta_a_km": 0, "p95_abs_delta_a_km": 0, "window": "insufficient"}

    deltas_a = []
    deltas_n = []
    for i in range(1, len(snapshots)):
        da = abs(snapshots[i]["semimajor_axis_km"] - snapshots[i - 1]["semimajor_axis_km"])
        dn = abs(snapshots[i]["mean_motion_rev_per_day"] - snapshots[i - 1]["mean_motion_rev_per_day"])
        deltas_a.append(da)
        deltas_n.append(dn)

    return {
        "median_abs_delta_a_km": round(float(np.median(deltas_a)), 4),
        "p95_abs_delta_a_km": round(float(np.percentile(deltas_a, 95)), 4),
        "median_abs_delta_n_rev_day": round(float(np.median(deltas_n)), 8),
        "p95_abs_delta_n_rev_day": round(float(np.percentile(deltas_n, 95)), 8),
        "window": "consecutive_tle",
    }


def _consolidate_events(raw_events: list[dict], window_hours: float = CONSOLIDATION_HOURS) -> list[dict]:
    """Group adjacent detections within window into single events."""
    if not raw_events:
        return []

    sorted_events = sorted(raw_events, key=lambda e: e["epoch_utc"])
    consolidated = []
    current_group: list[dict] = []

    for ev in sorted_events:
        dt = _epoch_to_datetime(ev["epoch_utc"])
        if not dt:
            continue
        if not current_group:
            current_group.append(ev)
            continue
        first_dt = _epoch_to_datetime(current_group[0]["epoch_utc"])
        if first_dt and (dt - first_dt).total_seconds() / 3600 <= window_hours:
            # Same sign for delta_a?
            if current_group and (ev.get("delta_semimajor_axis_km", 0) * current_group[0].get("delta_semimajor_axis_km", 0) >= 0):
                current_group.append(ev)
            else:
                # Flush and start new
                _flush_group(current_group, consolidated)
                current_group = [ev]
        else:
            _flush_group(current_group, consolidated)
            current_group = [ev]

    if current_group:
        _flush_group(current_group, consolidated)
    return consolidated


def _flush_group(group: list[dict], out: list[dict]) -> None:
    """Merge group into single event."""
    if not group:
        return
    ev0 = group[0]
    peak_a = max((abs(e.get("delta_semimajor_axis_km", 0)) for e in group), default=0)
    peak_ev = max(group, key=lambda e: abs(e.get("delta_semimajor_axis_km", 0)))
    start_utc = group[0]["epoch_utc"]
    end_utc = group[-1]["epoch_utc"]
    delta_a = peak_ev.get("delta_semimajor_axis_km", 0)
    delta_n = peak_ev.get("delta_mean_motion", 0)
    # Rough ΔV from Δa: dV ≈ V * (da/a) / 2 for circular orbit
    a_km = peak_ev.get("semimajor_axis_km", 6800)
    v_km_s = 7.8 * (6378 / a_km) ** 0.5  # circular LEO
    delta_v_est_mps = abs(v_km_s * 1000 * (delta_a / a_km) / 2) if a_km > 0 else 0

    mtype = peak_ev.get("maneuver_type", "unknown")
    evidence = [
        {"feature": "delta_a_km", "value": round(delta_a, 4), "units": "km"},
        {"feature": "delta_n_rev_day", "value": round(delta_n, 6), "units": "rev/day"},
        {"feature": "persistence", "value": len(group), "units": "tle-points"},
    ]
    conf = peak_ev.get("confidence", 0.5)
    out.append({
        "start_utc": start_utc,
        "end_utc": end_utc,
        "delta_a_km": round(delta_a, 4),
        "delta_v_est_mps": round(delta_v_est_mps, 4),
        "confidence": round(conf, 3),
        "type": mtype,
        "evidence": evidence,
    })


def detect_maneuvers_v3(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    """
    PRD FR3: Conservative maneuver detection with thresholds and consolidation.
    """
    if len(snapshots) < 3:
        return {
            "events": [],
            "noise_model": {},
            "method": "v3_conservative",
        }

    noise = _noise_model(snapshots)
    threshold_a = max(DELTA_A_MIN_KM, 3 * noise.get("p95_abs_delta_a_km", 0.01))
    threshold_n = max(DELTA_N_MIN_REV_PER_DAY, 3 * noise.get("p95_abs_delta_n_rev_day", 1e-6))

    raw_events: list[dict] = []
    for i in range(1, len(snapshots)):
        da = snapshots[i]["semimajor_axis_km"] - snapshots[i - 1]["semimajor_axis_km"]
        dn = snapshots[i]["mean_motion_rev_per_day"] - snapshots[i - 1]["mean_motion_rev_per_day"]
        di = snapshots[i]["inclination_deg"] - snapshots[i - 1]["inclination_deg"]
        de = snapshots[i]["eccentricity"] - snapshots[i - 1]["eccentricity"]
        draan = snapshots[i]["raan_deg"] - snapshots[i - 1]["raan_deg"]
        if draan > 180:
            draan -= 360
        elif draan < -180:
            draan += 360

        if abs(da) < threshold_a and abs(dn) < threshold_n:
            continue

        mtype = "along-track"
        if abs(di) > 0.05 and abs(di) >= max(abs(draan) * 0.5, abs(de) * 50):
            mtype = "plane_change"
        elif abs(draan) > 0.5:
            mtype = "phasing"
        elif da > 0:
            mtype = "reboost"
        elif da < 0:
            mtype = "deboost"

        mag = max(abs(da) / threshold_a, abs(dn) / threshold_n)
        confidence = min(0.95, 0.4 + 0.3 * mag)

        raw_events.append({
            "epoch_utc": snapshots[i]["epoch_utc"],
            "delta_semimajor_axis_km": da,
            "delta_mean_motion": dn,
            "delta_inclination_deg": di,
            "delta_eccentricity": de,
            "delta_raan_deg": draan,
            "maneuver_type": mtype,
            "confidence": confidence,
            "semimajor_axis_km": snapshots[i]["semimajor_axis_km"],
        })

    events = _consolidate_events(raw_events)

    return {
        "events": events,
        "total_count": len(events),
        "noise_model": noise,
        "method": "v3_conservative",
        "thresholds_used": {"delta_a_km": threshold_a, "delta_n_rev_day": threshold_n},
    }
