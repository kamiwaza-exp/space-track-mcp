"""Sun-synchronous orbit detection: J2 precession vs sun-sync rate; LTAN estimate."""

import math
from typing import Any

from .frames import EARTH_R_EQ_KM

# J2, sun-sync rate
J2 = 1.08262668e-3
SUN_SYNC_RATE_DEG_PER_DAY = 360.0 / 365.25  # ~0.9856 deg/day
# Tolerance for SSO: precession within this fraction of sun-sync rate
SSO_TOLERANCE = 0.03  # 3%


def j2_precession_rate_deg_per_day(
    semimajor_axis_km: float,
    inclination_deg: float,
    eccentricity: float = 0.0,
) -> float:
    """
    J2 nodal precession rate in deg/day.
    dΩ/dt = -1.5 * J2 * (Re/a)^2 * n * cos(i)
    n in rad/day, result in deg/day.
    """
    from .frames import EARTH_GM_KM3_S2

    if semimajor_axis_km <= 0:
        return 0.0
    a = semimajor_axis_km
    e = eccentricity
    p = a * (1 - e * e)  # semi-latus rectum
    if p <= 0:
        return 0.0
    n_rad_s = (EARTH_GM_KM3_S2 / (a**3)) ** 0.5
    n_rad_day = n_rad_s * 86400
    incl_rad = math.radians(inclination_deg)
    # dΩ/dt in rad/day
    omega_dot_rad = -1.5 * J2 * (EARTH_R_EQ_KM / p) ** 2 * n_rad_day * math.cos(incl_rad)
    return math.degrees(omega_dot_rad)


def ltan_from_raan_and_epoch(raan_deg: float, epoch_utc: str) -> float | None:
    """
    Estimate LTAN (Local Time of Ascending Node) in degrees (0-360).
    LTAN ≈ (RAAN + GMST) mod 360, scaled to 24h = 360 deg.
    Simplified: use day-of-year fraction to approximate Sun position.
    """
    try:
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        # GMST approximation: 0h UT = 0°, 24h UT = 360°
        # At vernal equinox, Sun at 0°. Day-of-year gives rough solar longitude.
        doy = dt.timetuple().tm_yday
        frac = (dt.hour + dt.minute / 60 + dt.second / 3600) / 24
        # Solar longitude advances ~1 deg/day
        sun_lon_deg = (doy - 1 + frac) * (360 / 365.25)
        # LTAN: when sat crosses equator northbound, local solar time
        # RAAN + GMST gives LST at ascending node (simplified)
        # LST ≈ GMST + lon, so LTAN_deg ≈ (raan_deg + some_offset) mod 360
        # Crude: LTAN = (raan_deg + sun_lon_deg) % 360 for dawn/dusk reference
        gst_deg = (frac * 360 + (doy - 1) * 360 / 365.25) % 360
        ltan = (raan_deg - gst_deg + 180) % 360  # Account for Earth rotation
        return round(ltan, 2)
    except Exception:
        return None


def detect_sso(
    snapshots: list[dict[str, Any]],
) -> dict:
    """
    SSO detection: compare J2 precession to sun-sync rate (~0.9856 deg/day).
    Returns is_sso, confidence, LTAN estimate, evidence.
    """
    if not snapshots:
        return {
            "is_sso": False,
            "confidence": 0.0,
            "ltan_deg": None,
            "j2_precession_rate_deg_per_day": None,
            "sun_sync_rate_deg_per_day": SUN_SYNC_RATE_DEG_PER_DAY,
            "evidence": ["No TLE snapshots available"],
        }

    # Use mean orbit for regime check
    mean_a = sum(s["semimajor_axis_km"] for s in snapshots) / len(snapshots)
    mean_i = sum(s["inclination_deg"] for s in snapshots) / len(snapshots)
    mean_e = sum(s["eccentricity"] for s in snapshots) / len(snapshots)

    # SSO only makes sense for LEO
    alt_km = mean_a - EARTH_R_EQ_KM
    if alt_km < 200 or alt_km > 1500:
        return {
            "is_sso": False,
            "confidence": 0.0,
            "ltan_deg": None,
            "j2_precession_rate_deg_per_day": None,
            "sun_sync_rate_deg_per_day": SUN_SYNC_RATE_DEG_PER_DAY,
            "evidence": [f"Altitude {alt_km:.0f} km outside typical SSO range (600-800 km)"],
        }

    omega_dot = j2_precession_rate_deg_per_day(mean_a, mean_i, mean_e)
    rate_match = abs(abs(omega_dot) - SUN_SYNC_RATE_DEG_PER_DAY) / SUN_SYNC_RATE_DEG_PER_DAY
    is_sso = rate_match < SSO_TOLERANCE

    evidence: list[str] = []
    evidence.append(f"J2 precession: {omega_dot:.4f} deg/day")
    evidence.append(f"Sun-sync rate: {SUN_SYNC_RATE_DEG_PER_DAY:.4f} deg/day")
    evidence.append(f"Inclination: {mean_i:.2f}°")
    evidence.append(f"Altitude: {alt_km:.0f} km")

    # PRD FR4: confidence non-zero when we have data (unless truly not computed)
    confidence = max(0.3, 1.0 - rate_match / SSO_TOLERANCE) if is_sso else max(0.3, 0.5 - rate_match)
    confidence = min(0.95, round(confidence, 3))

    # LTAN in hours (0-24), PRD FR4: never output LTAN in degrees
    latest = snapshots[-1]
    ltan_deg_raw = ltan_from_raan_and_epoch(latest["raan_deg"], latest["epoch_utc"])
    ltan_hours: float | None = None
    if ltan_deg_raw is not None:
        ltan_hours = round(ltan_deg_raw / 15.0, 2)  # 360° = 24h

    # SSO requires |omega_dot| ≈ 0.9856; omega_dot is typically negative (retrograde precession)
    delta_deg_day = omega_dot + SUN_SYNC_RATE_DEG_PER_DAY  # how far from sun-sync
    structured_evidence = [
        {"feature": "inclination_deg", "value": round(mean_i, 2), "units": "deg"},
        {"feature": "mean_altitude_km", "value": round(alt_km, 1), "units": "km"},
        {"feature": "raan_precession_deg_day", "value": round(omega_dot, 4), "units": "deg/day"},
        {"feature": "expected_sso_deg_day", "value": SUN_SYNC_RATE_DEG_PER_DAY, "units": "deg/day"},
        {"feature": "delta_deg_day", "value": round(delta_deg_day, 4), "units": "deg/day"},
    ]
    if ltan_hours is not None:
        structured_evidence.append({"feature": "ltan_hours", "value": ltan_hours, "units": "hours"})

    return {
        "is_sso": is_sso,
        "confidence": confidence,
        "ltan_hours": ltan_hours,
        "ltan_method": "approx_from_raan_epoch_and_sun_vector",
        "raan_precession_deg_day": round(omega_dot, 4),
        "expected_sso_deg_day": SUN_SYNC_RATE_DEG_PER_DAY,
        "delta_deg_day": round(delta_deg_day, 4),
        "j2_precession_rate_deg_per_day": round(omega_dot, 6),
        "sun_sync_rate_deg_per_day": SUN_SYNC_RATE_DEG_PER_DAY,
        "evidence": structured_evidence,
    }
