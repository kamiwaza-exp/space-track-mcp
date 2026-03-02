"""GEO behavior: longitude time series, drift rate, stationkeeping box."""

from datetime import datetime, timedelta, timezone
from typing import Any

from .frames import EARTH_R_EQ_KM, teme_to_ecef, ecef_to_lla
from .orbit_engine import _sgp4_ephemeris

# GEO altitude band (km)
GEO_ALT_MIN = 35000
GEO_ALT_MAX = 37000


def _is_geo(alt_km: float) -> bool:
    return GEO_ALT_MIN <= alt_km <= GEO_ALT_MAX


def compute_geo_behavior(
    blocks: list[tuple[str, str, str]],
    norad_cat_id: int,
) -> dict:
    """
    For GEO satellites: propagate each TLE to its epoch, get sub-satellite longitude.
    Compute drift rate from longitude vs time; estimate stationkeeping box.
    """
    if not blocks:
        return {
            "is_geo": False,
            "mean_longitude_deg": None,
            "drift_rate_deg_per_day": None,
            "stationkeeping_box_deg": None,
            "longitude_time_series": [],
            "evidence": [],
        }

    lons: list[dict[str, Any]] = []
    lon_values: list[float] = []

    for line0, line1, line2 in blocks:
        # Parse epoch from line1
        try:
            s = line1[17:32].strip()
            parts = s.split(".")
            yy = int(parts[0][:2])
            doy = int(parts[0][2:5])
            frac = float("0." + parts[1]) if len(parts) > 1 else 0.0
            year = 2000 + yy if yy < 57 else 1900 + yy
            base = datetime(year, 1, 1, tzinfo=timezone.utc)
            epoch = base + timedelta(days=doy - 1, seconds=frac * 86400)
        except (ValueError, IndexError):
            continue

        try:
            positions, _ = _sgp4_ephemeris(line1, line2, [epoch])
            r_teme = positions[0]
        except Exception:
            continue

        r_ecef, _ = teme_to_ecef(epoch, r_teme, None)
        lat_deg, lon_deg, alt_km = ecef_to_lla(r_ecef)

        if not _is_geo(alt_km):
            return {
                "is_geo": False,
                "mean_longitude_deg": None,
                "drift_rate_deg_per_day": None,
                "stationkeeping_box_deg": None,
                "longitude_time_series": [],
                "evidence": [f"Altitude {alt_km:.0f} km is not GEO"],
            }

        lons.append({
            "epoch_utc": epoch.isoformat().replace("+00:00", "Z"),
            "longitude_deg": round(lon_deg, 4),
            "latitude_deg": round(lat_deg, 4),
            "altitude_km": round(alt_km, 2),
        })
        lon_values.append(lon_deg)

    if not lons:
        return {
            "is_geo": False,
            "mean_longitude_deg": None,
            "drift_rate_deg_per_day": None,
            "stationkeeping_box_deg": None,
            "longitude_time_series": [],
            "evidence": ["Could not compute longitudes from TLEs"],
        }

    mean_lon = sum(lon_values) / len(lon_values)
    min_lon = min(lon_values)
    max_lon = max(lon_values)
    box = (round(min_lon, 2), round(max_lon, 2))

    # Drift rate: linear fit of lon vs days since first epoch
    drift_rate = None
    if len(lons) >= 2:
        first_epoch = datetime.fromisoformat(lons[0]["epoch_utc"].replace("Z", "+00:00"))
        days_list = [
            (datetime.fromisoformat(p["epoch_utc"].replace("Z", "+00:00")) - first_epoch
        ).total_seconds() / 86400
            for p in lons
        ]
        lon_list = [p["longitude_deg"] for p in lons]
        # Simple linear regression: lon = a + b * days
        n = len(days_list)
        sum_d = sum(days_list)
        sum_l = sum(lon_list)
        sum_d2 = sum(d * d for d in days_list)
        sum_dl = sum(d * l for d, l in zip(days_list, lon_list))
        denom = n * sum_d2 - sum_d * sum_d
        if abs(denom) > 1e-10:
            b = (n * sum_dl - sum_d * sum_l) / denom
            drift_rate = round(b, 6)

    evidence = [
        f"Mean longitude: {mean_lon:.2f}°",
        f"Lon range: [{min_lon:.2f}°, {max_lon:.2f}°]",
    ]
    if drift_rate is not None:
        evidence.append(f"Drift rate: {drift_rate:.4f} deg/day")

    return {
        "is_geo": True,
        "mean_longitude_deg": round(mean_lon, 4),
        "drift_rate_deg_per_day": drift_rate,
        "stationkeeping_box_deg": box,
        "longitude_time_series": lons,
        "evidence": evidence,
    }
