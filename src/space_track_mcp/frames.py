"""Coordinate frame conversions: TEME (ECI) <-> ECEF (ITRF) <-> LLA (WGS84)."""

from datetime import datetime, timezone
from typing import Any

import numpy as np

# WGS84
EARTH_GM_KM3_S2 = 398600.4418
EARTH_R_EQ_KM = 6378.137
EARTH_FLATTENING = 1 / 298.257223563
EARTH_E2 = 2 * EARTH_FLATTENING - EARTH_FLATTENING ** 2


def _jd_from_datetime(dt: datetime) -> float:
    """Julian date (UTC) from datetime."""
    a = (14 - dt.month) // 12
    y = dt.year + 4800 - a
    m = dt.month + 12 * a - 3
    jdn = dt.day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    jd = jdn + (dt.hour - 12) / 24 + dt.minute / 1440 + (dt.second + dt.microsecond / 1e6) / 86400
    return jd


def _gmst_rad(jd_utc: float) -> float:
    """Greenwich Mean Sidereal Time in radians (IAU 1982 style). JD in UTC."""
    t = (jd_utc - 2451545.0) / 36525.0
    # GMST at 0h UT1, then add fraction of day
    gmst_sec = (
        67310.54841
        + (876600 * 3600 + 8640184.812866) * t
        + 0.093104 * t * t
        - 6.2e-6 * t * t * t
    )
    day_frac = (jd_utc + 0.5) % 1.0
    gmst_sec += day_frac * 86400 * 1.002737909350795  # UT1 to GMST rate
    theta = (gmst_sec / 86400.0) * 2 * np.pi
    return theta % (2 * np.pi)


def _R3(angle_rad: float) -> np.ndarray:
    """Rotation matrix about z-axis by angle (radians)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=float)


def teme_to_ecef(
    dt: datetime,
    r_teme: np.ndarray | list[float],
    v_teme: np.ndarray | list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    TEME (ECI) to ECEF (ITRF-like). Position in km, velocity in km/s.
    Returns (r_ecef, v_ecef). v_ecef is None if v_teme not provided.
    """
    r = np.asarray(r_teme, dtype=float).reshape(3)
    jd = _jd_from_datetime(dt)
    theta = _gmst_rad(jd)
    R = _R3(-theta)
    r_ecef = R @ r
    if v_teme is None:
        return r_ecef, None
    v = np.asarray(v_teme, dtype=float).reshape(3)
    # Earth rotation rate rad/s
    omega = 7.2921159e-5
    v_ecef = R @ v - np.array([-omega * r_ecef[1], omega * r_ecef[0], 0.0])
    return r_ecef, v_ecef


def ecef_to_lla(r_ecef_km: np.ndarray | list[float]) -> tuple[float, float, float]:
    """
    ECEF (km) to geodetic lat (deg), lon (deg), alt (km). WGS84.
    """
    r = np.asarray(r_ecef_km, dtype=float).reshape(3)
    x, y, z = r[0], r[1], r[2]
    lon_rad = np.arctan2(y, x)
    p = np.sqrt(x * x + y * y)
    # Iterative lat/alt (Bowring-style)
    lat_rad = np.arctan2(z, p * (1 - EARTH_E2))
    for _ in range(4):
        N = EARTH_R_EQ_KM / np.sqrt(1 - EARTH_E2 * np.sin(lat_rad) ** 2)
        alt_km = p / np.cos(lat_rad) - N
        lat_rad = np.arctan2(z, p * (1 - EARTH_E2 * N / (N + alt_km)))
    lat_deg = np.degrees(lat_rad)
    lon_deg = np.degrees(lon_rad)
    return float(lat_deg), float(lon_deg), float(alt_km)


def transform_ephemeris_to_frames(
    times: list[datetime],
    positions_km: list[list[float]],
    velocities_km_s: list[list[float]] | None,
    frames_out: list[str],
) -> list[dict[str, Any]]:
    """
    Convert ephemeris (ECI/TEME) to requested frames.
    positions_km, velocities_km_s are lists of [x,y,z] in TEME.
    frames_out: ["ECI","ECEF","LLA"] (ECI is pass-through with label).
    Returns list of dicts per timestep with keys per frame.
    """
    want_ecef = "ECEF" in frames_out
    want_lla = "LLA" in frames_out
    result = []
    for i, dt in enumerate(times):
        r_teme = np.array(positions_km[i])
        v_teme = np.array(velocities_km_s[i]) if velocities_km_s else None
        row: dict[str, Any] = {"time": dt.isoformat().replace("+00:00", "Z")}
        if "ECI" in frames_out:
            row["position_km_ECI"] = [round(float(x), 6) for x in r_teme]
            if v_teme is not None:
                row["velocity_km_s_ECI"] = [round(float(x), 6) for x in v_teme]
        if want_ecef or want_lla:
            r_ecef, v_ecef = teme_to_ecef(dt, r_teme, v_teme)
            if want_ecef:
                row["position_km_ECEF"] = [round(float(x), 6) for x in r_ecef]
                if v_ecef is not None:
                    row["velocity_km_s_ECEF"] = [round(float(x), 6) for x in v_ecef]
            if want_lla:
                lat_deg, lon_deg, alt_km = ecef_to_lla(r_ecef)
                row["lat_deg"] = round(lat_deg, 6)
                row["lon_deg"] = round(lon_deg, 6)
                row["alt_km"] = round(alt_km, 6)
        result.append(row)
    return result
