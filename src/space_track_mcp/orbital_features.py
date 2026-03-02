"""Extract orbital features from TLE history: regime, elements, coverage band."""

import math
from datetime import datetime, timedelta, timezone

from sgp4.api import Satrec

from .frames import EARTH_GM_KM3_S2, EARTH_R_EQ_KM

# Regime altitude thresholds (km)
VLEO_MAX = 300
LEO_MAX = 2000
MEO_MAX = 35786 * 0.5  # ~17893 km (below GEO)
GEO_ALT_MIN = 35786 * 0.95  # ~34000
GEO_ALT_MAX = 35786 * 1.05  # ~37575


def _tle_epoch_iso(line1: str) -> str | None:
    """Parse TLE epoch from line1 and return ISO8601 string."""
    if len(line1) < 33:
        return None
    try:
        s = line1[17:32].strip()
        parts = s.split(".")
        yy = int(parts[0][:2])
        doy = int(parts[0][2:5])
        frac = float("0." + parts[1]) if len(parts) > 1 else 0.0
        year = 2000 + yy if yy < 57 else 1900 + yy
        base = datetime(year, 1, 1, tzinfo=timezone.utc)
        dt = base + timedelta(days=doy - 1, seconds=frac * 86400)
        return dt.isoformat().replace("+00:00", "Z")
    except (ValueError, IndexError):
        return None


def _elements_from_satrec(sat: Satrec) -> dict[str, float]:
    """Extract orbital elements from Satrec (sgp4)."""
    # no_kozai: rad/min; inclo, nodeo, argpo, mo: radians; ecco: dimensionless
    n_rad_min = sat.no_kozai
    n_rev_per_day = n_rad_min * 1440 / (2 * math.pi)
    period_min = 1440 / n_rev_per_day if n_rev_per_day > 0 else 0

    # a = (mu / omega^2)^(1/3), omega = n (rad/s) = n_rev_per_day * 2*pi / 86400
    omega_rad_s = n_rev_per_day * 2 * math.pi / 86400
    a_km = (EARTH_GM_KM3_S2 / (omega_rad_s**2)) ** (1 / 3) if omega_rad_s > 0 else 0
    alt_km = a_km - EARTH_R_EQ_KM if a_km > 0 else 0

    incl_deg = math.degrees(sat.inclo)
    ecc = sat.ecco
    raan_deg = math.degrees(sat.nodeo)
    argp_deg = math.degrees(sat.argpo)
    ma_deg = math.degrees(sat.mo)

    bstar = getattr(sat, "bstar", 0.0)
    return {
        "mean_motion_rev_per_day": n_rev_per_day,
        "period_minutes": period_min,
        "semimajor_axis_km": a_km,
        "altitude_km": alt_km,
        "inclination_deg": incl_deg,
        "eccentricity": ecc,
        "raan_deg": raan_deg,
        "arg_perigee_deg": argp_deg,
        "mean_anomaly_deg": ma_deg,
        "bstar": bstar,
    }


def _classify_regime(alt_km: float) -> str:
    """Classify orbital regime from altitude."""
    if alt_km < VLEO_MAX:
        return "VLEO"
    if alt_km < LEO_MAX:
        return "LEO"
    if alt_km < MEO_MAX:
        return "MEO"
    if GEO_ALT_MIN <= alt_km <= GEO_ALT_MAX:
        return "GEO"
    return "HEO"


def _coverage_band_from_inclination(incl_deg: float) -> tuple[float, float]:
    """Coverage latitude band from inclination (symmetric about equator)."""
    incl_rad = math.radians(incl_deg)
    # Max latitude = inclination for circular orbit
    max_lat = min(90.0, abs(incl_deg))
    return (-max_lat, max_lat)


def extract_orbital_features(
    blocks: list[tuple[str, str, str]],
) -> dict:
    """
    From TLE history blocks, extract mean motion -> a, period; altitude; inc, e, RAAN;
    regime (VLEO/LEO/MEO/GEO/HEO); coverage latitude band.

    Returns dict compatible with OrbitalFeatures schema.
    """
    if not blocks:
        return {
            "regime": "unknown",
            "mean_altitude_km": 0.0,
            "mean_inclination_deg": 0.0,
            "mean_eccentricity": 0.0,
            "coverage_latitude_band_deg": (0.0, 0.0),
            "snapshots": [],
        }

    snapshots = []
    alts = []
    incs = []
    eccs = []

    for line0, line1, line2 in blocks:
        epoch_iso = _tle_epoch_iso(line1)
        if not epoch_iso:
            continue

        try:
            sat = Satrec.twoline2rv(line1, line2)
        except Exception:
            continue

        el = _elements_from_satrec(sat)
        snapshots.append({
            "epoch_utc": epoch_iso,
            "mean_motion_rev_per_day": round(el["mean_motion_rev_per_day"], 8),
            "semimajor_axis_km": round(el["semimajor_axis_km"], 4),
            "period_minutes": round(el["period_minutes"], 4),
            "altitude_km": round(el["altitude_km"], 4),
            "inclination_deg": round(el["inclination_deg"], 4),
            "eccentricity": round(el["eccentricity"], 8),
            "raan_deg": round(el["raan_deg"], 4),
            "arg_perigee_deg": round(el["arg_perigee_deg"], 4),
            "mean_anomaly_deg": round(el["mean_anomaly_deg"], 4),
            "bstar": el.get("bstar", 0.0),
        })
        alts.append(el["altitude_km"])
        incs.append(el["inclination_deg"])
        eccs.append(el["eccentricity"])

    mean_alt = sum(alts) / len(alts) if alts else 0.0
    mean_inc = sum(incs) / len(incs) if incs else 0.0
    mean_ecc = sum(eccs) / len(eccs) if eccs else 0.0

    regime = _classify_regime(mean_alt)
    coverage_band = _coverage_band_from_inclination(mean_inc)

    return {
        "regime": regime,
        "mean_altitude_km": round(mean_alt, 4),
        "mean_inclination_deg": round(mean_inc, 4),
        "mean_eccentricity": round(mean_ecc, 8),
        "coverage_latitude_band_deg": tuple(round(x, 2) for x in coverage_band),
        "snapshots": snapshots,
    }
