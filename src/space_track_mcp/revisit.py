"""Revisit analysis: repeat cycle (from orbit geometry), ROI passes with count and first_pass_utc."""

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from .frames import teme_to_ecef, ecef_to_lla
from .orbit_engine import _sgp4_ephemeris


def _haversine_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in degrees."""
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(min(1, a)))
    return math.degrees(c)


def repeat_cycle_days(mean_motion_rev_per_day: float) -> float:
    """
    Repeat cycle in days (legacy). Prefer repeat_cycle_rational for integer p,q.
    """
    if mean_motion_rev_per_day <= 0:
        return 0.0
    diff = abs(1.0 - mean_motion_rev_per_day)
    if diff < 1e-6:  # GEO
        return float("inf")
    return 1.0 / diff


def compute_repeat_cycle_rational(mean_motion_rev_per_day: float) -> dict:
    """PRD v2: Integer orbit/day relationship via continued fraction."""
    from .repeat_cycle import solve_repeat_cycle_rational

    return solve_repeat_cycle_rational(mean_motion_rev_per_day, max_q=200)


def compute_revisit(
    blocks: list[tuple[str, str, str]],
    roi_lat: float | None,
    roi_lon: float | None,
    roi_radius_deg: float,
) -> dict:
    """
    Revisit: repeat cycle from orbit geometry; ROI passes by propagating
    and counting when sub-satellite point is within ROI.
    """
    evidence: list[str] = []
    repeat_cycle: float | None = None

    if not blocks:
        return {
            "repeat_cycle_days": None,
            "roi_passes": [],
            "total_roi_passes": 0,
            "evidence": ["No TLE data"],
        }

    # PRD FR2: Ground-track repeat only when >= 0.5 days (never output orbit period as repeat)
    line0, line1, line2 = blocks[-1]
    repeat_cycle: float | None = None
    repeat_rational: dict | None = None
    ground_track_status: str = "not_computed"
    try:
        from sgp4.api import Satrec

        sat = Satrec.twoline2rv(line1, line2)
        n_rev_day = sat.no_kozai * 1440 / (2 * math.pi)
        rational = compute_repeat_cycle_rational(n_rev_day)
        repeat_days_val = rational.get("repeat_days")
        if repeat_days_val is not None and repeat_days_val >= 0.5:
            repeat_cycle = float(repeat_days_val)
            repeat_rational = rational
            ground_track_status = "computed"
            evidence.append(
                f"Repeat every {rational['repeat_days']} days after {rational['orbits']} orbits "
                f"(rational {rational.get('rational_approx', '')})"
            )
        else:
            ground_track_status = "orbital_period_proxy_rejected"
            evidence.append(
                "Ground-track repeat not reported: rational repeat < 0.5 days "
                "(would be orbit period proxy, not true ground-track repeat)"
            )
    except Exception:
        ground_track_status = "computation_failed"

    roi_passes: list[dict] = []
    if roi_lat is not None and roi_lon is not None and roi_radius_deg > 0:
        # Propagate over 2 repeat cycles (or 14 days max) to count ROI passes
        try:
            s = line1[17:32].strip()
            parts = s.split(".")
            yy = int(parts[0][:2])
            doy = int(parts[0][2:5])
            frac = float("0." + parts[1]) if len(parts) > 1 else 0.0
            year = 2000 + yy if yy < 57 else 1900 + yy
            base = datetime(year, 1, 1, tzinfo=timezone.utc)
            start = base + timedelta(days=doy - 1, seconds=frac * 86400)
        except (ValueError, IndexError):
            start = datetime.now(timezone.utc)

        duration_days = min(14.0, 2 * repeat_cycle) if repeat_cycle and repeat_cycle < 100 else 7.0
        step_sec = 60  # 1 min steps
        n_steps = int(duration_days * 86400 / step_sec)
        if n_steps > 20000:
            n_steps = 20000
        times = [start + timedelta(seconds=step_sec * i) for i in range(n_steps)]

        try:
            positions, _ = _sgp4_ephemeris(line1, line2, times)
        except Exception:
            evidence.append("Propagation failed for ROI pass count")
            return {
                "repeat_cycle_days": repeat_cycle,
                "roi_passes": [],
                "total_roi_passes": 0,
                "evidence": evidence,
            }

        in_roi = False
        pass_start: datetime | None = None
        pass_count = 0
        first_pass_utc: str | None = None

        for i, dt in enumerate(times):
            r_ecef, _ = teme_to_ecef(dt, positions[i], None)
            lat_deg, lon_deg, _ = ecef_to_lla(r_ecef)
            dist = _haversine_deg(roi_lat, roi_lon, lat_deg, lon_deg)
            now_in = dist <= roi_radius_deg

            if now_in and not in_roi:
                in_roi = True
                pass_start = dt
                pass_count += 1
                if first_pass_utc is None:
                    first_pass_utc = dt.isoformat().replace("+00:00", "Z")
                roi_passes.append({
                    "pass_index": pass_count,
                    "first_pass_utc": dt.isoformat().replace("+00:00", "Z"),
                    "count": 1,
                })
            elif not now_in:
                in_roi = False

        evidence.append(f"ROI ({roi_lat:.2f}°, {roi_lon:.2f}°) r={roi_radius_deg}°: {pass_count} passes in {duration_days:.1f} days")
        if first_pass_utc:
            evidence.append(f"First pass: {first_pass_utc}")
    else:
        evidence.append("No ROI specified; skipping pass count")

    out: dict[str, Any] = {
        "repeat_cycle_days": repeat_cycle,
        "ground_track_repeat_status": ground_track_status,
        "roi_passes": roi_passes,
        "total_roi_passes": len(roi_passes),
        "evidence": evidence,
    }
    if repeat_rational:
        out["repeat_rational"] = repeat_rational
    return out
