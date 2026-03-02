"""Generate summary from computed evidence. PRD FR7: only include valid sections."""

from typing import Any


def generate_summary(
    norad_cat_id: int,
    object_name: str | None,
    orbital_features: dict | None,
    maneuvers: dict | None,
    sso: dict | None,
    geo: dict | None,
    revisit: dict | None,
    proximity: dict | None,
    mission_scoring: dict | None,
    section_status: dict[str, dict[str, Any]] | None = None,
    min_confidence_for_bullet: float = 0.5,
) -> dict[str, Any]:
    """
    PRD FR7: Summary includes only sections with valid=true and confidence >= min_confidence_for_bullet.
    """
    bullets: list[str] = []
    caveats: list[str] = []
    ss = section_status or {}

    def _valid(section: str) -> bool:
        st = ss.get(section, {})
        return st.get("valid", True) and st.get("confidence", 0) >= min_confidence_for_bullet

    if orbital_features and _valid("orbit_regime"):
        regime = orbital_features.get("regime", "unknown")
        mean_alt = orbital_features.get("mean_altitude_km", 0)
        mean_inc = orbital_features.get("mean_inclination_deg", 0)
        bullets.append(f"Regime: {regime} (~{mean_alt:.0f} km), i={mean_inc:.1f}°")

    if sso and _valid("sun_synchronous"):
        if sso.get("is_sso"):
            bullets.append("Sun-synchronous orbit (SSO)")
            ltan_h = sso.get("ltan_hours")
            if ltan_h is not None:
                bullets.append(f"LTAN ~{ltan_h:.1f} h")
        else:
            raan_prec = sso.get("raan_precession_deg_day")
            if raan_prec is not None:
                bullets.append(f"Sun-synchronous: No (RAAN precession {raan_prec:.2f}°/day)")

    if geo and geo.get("is_geo") and _valid("geo_behavior"):
        lon = geo.get("mean_longitude_deg")
        if lon is not None:
            bullets.append(f"GEO at ~{lon:.1f}° longitude")
        drift = geo.get("drift_rate_deg_per_day")
        if drift is not None:
            bullets.append(f"Drift rate: {drift:.4f} deg/day")

    if maneuvers and _valid("maneuvers"):
        n = maneuvers.get("total_count", 0)
        if n > 0:
            events = maneuvers.get("events", [])
            high_conf = sum(1 for e in events if (e.get("confidence") or 0) >= 0.6)
            largest = max((abs(e.get("delta_a_km") or e.get("delta_semimajor_axis_km") or 0) for e in events)) if events else 0
            bullets.append(f"Maneuvers: {n} events (high confidence: {high_conf}), largest Δa {largest:.2f} km")

    if revisit and _valid("revisit"):
        cycle = revisit.get("repeat_cycle_days")
        roi_count = revisit.get("total_roi_passes", 0)
        status = revisit.get("ground_track_repeat_status", "")
        if status == "computed" and cycle is not None:
            bullets.append(f"Repeat cycle: {cycle:.0f} days")
        elif status and status != "computed":
            bullets.append("Revisit: not computed (ground-track model)")
        if roi_count > 0:
            bullets.append(f"ROI passes: {roi_count}")

    if proximity and _valid("proximity_ops"):
        status = proximity.get("status", "performed")
        if status == "performed" and proximity.get("approaches"):
            n = len(proximity["approaches"])
            bullets.append(f"Proximity: {n} close approach(es) detected")
        elif status == "skipped":
            bullets.append(f"Proximity: skipped ({proximity.get('reason', '')[:60]}...)")
        # Do NOT mention proximity if status != performed or no signals

    if mission_scoring and mission_scoring.get("primary") and _valid("mission_inference"):
        prim = mission_scoring["primary"]
        mission_type = prim.get("mission_type", "").replace("_", " ").title()
        conf = prim.get("confidence", prim.get("score", 0))
        bullets.append(f"Likely mission: {mission_type} (confidence {conf:.2f})")

    caveats.append("Analysis based on TLE history only; no supplemental data.")
    if maneuvers and maneuvers.get("total_count", 0) > 0:
        caveats.append("Conservative maneuver thresholds; small burns may be missed.")
    if orbital_features and orbital_features.get("regime") in ("LEO", "VLEO"):
        caveats.append("SSO detection assumes circular orbit.")

    parts = []
    if bullets:
        parts.append(" ".join(bullets[:3]))
    one_paragraph = " ".join(parts) if parts else "Insufficient TLE data for summary."
    if not parts and orbital_features:
        one_paragraph = f"Object in {orbital_features.get('regime','unknown')} at ~{orbital_features.get('mean_altitude_km',0):.0f} km."

    return {
        "one_paragraph": one_paragraph,
        "bullets": bullets,
        "caveats": caveats,
    }
