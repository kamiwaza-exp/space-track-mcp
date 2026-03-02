"""Event investigation: breakup, decay, track gap."""

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .client import SpaceTrackClient


def _epoch_from_line1(line1: str) -> datetime | None:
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
        return base + timedelta(days=doy - 1, seconds=frac * 86400)
    except (ValueError, IndexError):
        return None


def event_breakup_suspect(
    client: "SpaceTrackClient",
    norad_id: int,
    inc_tol_deg: float = 0.5,
    mm_tol: float = 0.05,
) -> dict[str, Any]:
    """
    Detect likely fragmentation events: multiple objects with very similar orbit
    emerging in short time window. Uses catalog neighbors + epoch clustering.
    """
    from .catalog_analysis import _get_catalog_elements, catalog_neighbors

    catalog = _get_catalog_elements(client)
    target = next((c for c in catalog if c["norad_cat_id"] == norad_id), None)
    if not target:
        return {"norad_id": norad_id, "suspect": False, "reason": "Object not in catalog"}

    family = catalog_neighbors(client, norad_id, inc_tol_deg=inc_tol_deg, mm_tol=mm_tol, max_results=100)
    if len(family) < 3:
        return {"norad_id": norad_id, "suspect": False, "family_size": len(family), "reason": "Few similar objects"}

    # Check if family members have similar epochs (would need gp_history - simplified)
    return {
        "norad_id": norad_id,
        "suspect": True,
        "family_size": len(family),
        "confidence": min(0.8, 0.3 + 0.1 * len(family)),
        "reason": f"{len(family)} objects with similar orbit (inc±{inc_tol_deg}°, MM±{mm_tol}); possible fragmentation family",
        "caveat": "Epoch clustering not performed; use TLE history for temporal correlation",
    }


def event_decay_analysis(
    blocks: list[tuple[str, str, str]],
    norad_id: int,
) -> dict[str, Any]:
    """
    Assess atmospheric drag decay and predict reentry trend from B* and altitude.
    """
    if len(blocks) < 2:
        return {"norad_id": norad_id, "ok": False, "reason": "Insufficient TLE history"}

    import math

    from sgp4.api import Satrec

    alts = []
    bstars = []
    epochs = []
    for _, line1, line2 in blocks:
        ep = _epoch_from_line1(line1)
        if ep:
            try:
                sat = Satrec.twoline2rv(line1, line2)
                n_rev = sat.no_kozai * 1440 / (2 * math.pi)
                a_km = (398600.4418 / (n_rev * 2 * math.pi / 86400) ** 2) ** (1 / 3) - 6378.137
                alts.append(a_km)
                bstars.append(sat.bstar)
                epochs.append(ep.isoformat())
            except Exception:
                pass

    if len(alts) < 2:
        return {"norad_id": norad_id, "ok": False, "reason": "Could not parse elements"}

    # Simple trend: altitude decreasing?
    alt_trend = (alts[-1] - alts[0]) / len(alts) if alts else 0
    mean_bstar = sum(bstars) / len(bstars) if bstars else 0
    decay_likely = alt_trend < -0.5 or mean_bstar > 1e-4

    return {
        "norad_id": norad_id,
        "ok": True,
        "altitude_trend_km_per_tle": round(alt_trend, 4),
        "mean_bstar": round(mean_bstar, 8),
        "decay_likely": decay_likely,
        "first_alt_km": round(alts[0], 2),
        "last_alt_km": round(alts[-1], 2),
        "tle_count": len(blocks),
        "evidence": [
            f"Altitude change: {alts[0]:.1f} -> {alts[-1]:.1f} km",
            f"B* mean: {mean_bstar:.6f}",
        ],
    }


def event_track_gap(
    blocks: list[tuple[str, str, str]],
    norad_id: int,
    current_time: datetime | None = None,
) -> dict[str, Any]:
    """
    Explain tracking disappearance: gap between last TLE and now.
    Hypotheses: orbit too low (decay), object maneuvered out of track, sensor gap.
    """
    if not blocks:
        return {"norad_id": norad_id, "ok": False, "reason": "No TLE history"}

    now = current_time or datetime.now(timezone.utc)
    _, line1, line2 = blocks[-1]
    last_epoch = _epoch_from_line1(line1)
    if not last_epoch:
        return {"norad_id": norad_id, "ok": False, "reason": "Could not parse last TLE epoch"}

    gap_hours = (now - last_epoch).total_seconds() / 3600
    gap_days = gap_hours / 24

    import math

    from sgp4.api import Satrec

    try:
        sat = Satrec.twoline2rv(line1, line2)
        n_rev = sat.no_kozai * 1440 / (2 * math.pi)
        a_km = (398600.4418 / (n_rev * 2 * math.pi / 86400) ** 2) ** (1 / 3) - 6378.137
        bstar = sat.bstar
    except Exception:
        a_km = 0
        bstar = 0

    hypotheses = []
    if gap_days > 7:
        hypotheses.append({"hypothesis": "extended_tracking_gap", "confidence": 0.6, "reason": f"Gap {gap_days:.1f} days; possible sensor/priority change"})
        if a_km < 400 and bstar > 1e-5:
            hypotheses.append({"hypothesis": "decay_reentry", "confidence": 0.5, "reason": f"Low altitude {a_km:.0f} km, high B*; may have reentered"})
    if gap_days < 2:
        hypotheses.append({"hypothesis": "normal_cadence", "confidence": 0.8, "reason": "Gap within typical update interval"})

    return {
        "norad_id": norad_id,
        "ok": True,
        "last_tle_epoch": last_epoch.isoformat().replace("+00:00", "Z"),
        "gap_hours": round(gap_hours, 2),
        "gap_days": round(gap_days, 2),
        "last_altitude_km": round(a_km, 2),
        "hypotheses": hypotheses,
    }
