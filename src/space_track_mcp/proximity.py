"""Proximity analysis: banded candidate selection (similar inc/MM), propagate, min range, repeated approaches."""

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .client import SpaceTrackClient

# Band tolerances for candidate selection
INC_TOLERANCE_DEG = 3.0
MM_TOLERANCE_REV_PER_DAY = 0.5


def _get_catalog_tle_summaries(client: "SpaceTrackClient") -> list[dict]:
    """
    Get minimal orbital elements for catalog (for banded selection).
    Uses gp with format=tle, limit 500 to keep payload small.
    """
    from sgp4.api import Satrec

    from .propagation import parse_tle_blocks

    try:
        status_code, _, body, _ = client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates={"decay_date": "null-val", "epoch": ">now-30"},
            format="tle",
            limit=500,
            stream=False,
        )
    except Exception:
        return []

    if status_code != 200:
        return []

    blocks = parse_tle_blocks(body)
    results = []
    for line0, line1, line2 in blocks:
        try:
            norad = int(line1[2:7])
            if not norad:
                continue
            sat = Satrec.twoline2rv(line1, line2)
            n_rev = sat.no_kozai * 1440 / (2 * 3.14159265359)
            inc_deg = sat.inclo * 180 / 3.14159265359
            results.append({
                "norad_cat_id": norad,
                "mean_motion_rev_per_day": n_rev,
                "inclination_deg": inc_deg,
                "tle_line1": line1,
                "tle_line2": line2,
            })
        except Exception:
            continue
    return results


def _select_banded_candidates(
    catalog: list[dict],
    target_inc_deg: float,
    target_mm: float,
) -> list[dict]:
    """Select satellites with similar inclination and mean motion."""
    candidates = []
    for rec in catalog:
        inc = rec["inclination_deg"]
        mm = rec["mean_motion_rev_per_day"]
        if abs(inc - target_inc_deg) <= INC_TOLERANCE_DEG and abs(mm - target_mm) <= MM_TOLERANCE_REV_PER_DAY:
            candidates.append(rec)
    return candidates


def compute_proximity(
    client: "SpaceTrackClient",
    blocks: list[tuple[str, str, str]],
    norad_cat_id: int,
    range_threshold_km: float = 100.0,
) -> dict:
    """
    Optional proximity: banded candidate selection, propagate both,
    find min range and repeated approaches.
    """
    import math

    from .orbit_engine import _sgp4_ephemeris

    if not blocks:
        return {
            "status": "failed",
            "reason": "No TLE data for primary",
            "approaches": [],
            "candidates_considered": 0,
            "range_threshold_km": range_threshold_km,
            "evidence": ["No TLE data for primary"],
        }

    line0, line1, line2 = blocks[-1]
    try:
        from sgp4.api import Satrec

        sat = Satrec.twoline2rv(line1, line2)
        target_mm = sat.no_kozai * 1440 / (2 * 3.14159265359)
        target_inc = math.degrees(sat.inclo)
    except Exception:
        return {
            "status": "failed",
            "reason": "Could not parse primary TLE",
            "approaches": [],
            "candidates_considered": 0,
            "range_threshold_km": range_threshold_km,
            "evidence": ["Could not parse primary TLE"],
        }

    catalog = _get_catalog_tle_summaries(client)
    candidates = _select_banded_candidates(catalog, target_inc, target_mm)
    # Exclude self
    candidates = [c for c in candidates if c["norad_cat_id"] != norad_cat_id][:20]

    if not candidates:
        return {
            "status": "skipped",
            "reason": f"No banded candidates in catalog (inc≈{target_inc:.1f}°, MM≈{target_mm:.2f} rev/day)",
            "approaches": [],
            "candidates_considered": 0,
            "range_threshold_km": range_threshold_km,
            "evidence": [
                f"No banded candidates (inc≈{target_inc:.1f}°, MM≈{target_mm:.2f} rev/day)",
            ],
        }

    # Time window: 7 days from TLE epoch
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

    duration_hours = 24 * 7
    step_sec = 300  # 5 min
    n_steps = int(duration_hours * 3600 / step_sec)
    if n_steps > 2000:
        n_steps = 2000
    times = [start + timedelta(seconds=step_sec * i) for i in range(n_steps)]

    approaches: list[dict] = []

    for cand in candidates:
        try:
            pos_primary, _ = _sgp4_ephemeris(line1, line2, times)
            pos_other, _ = _sgp4_ephemeris(
                cand["tle_line1"],
                cand["tle_line2"],
                times,
            )
        except Exception:
            continue

        min_range = float("inf")
        min_time: str | None = None
        close_count = 0

        for i, t in enumerate(times):
            dx = pos_primary[i][0] - pos_other[i][0]
            dy = pos_primary[i][1] - pos_other[i][1]
            dz = pos_primary[i][2] - pos_other[i][2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < min_range:
                min_range = d
                min_time = t.isoformat().replace("+00:00", "Z")
            if d <= range_threshold_km:
                close_count += 1

        # PRD v2 §8: Reject if both objects are same constellation plane (RPO false positive prevention)
        try:
            from .constellation import are_constellation_neighbors

            if are_constellation_neighbors(client, norad_cat_id, cand["norad_cat_id"]):
                continue  # Skip: co-orbital constellation neighbor, not RPO
        except Exception:
            pass

        if min_range <= range_threshold_km * 2:  # Report if within 2x threshold
            approaches.append({
                "other_norad": cand["norad_cat_id"],
                "min_range_km": round(min_range, 2),
                "time_utc": min_time or "",
                "repeated_approaches": close_count,
            })

    # Sort by min_range ascending
    approaches.sort(key=lambda x: x["min_range_km"])

    evidence = [
        f"Banded selection: inc ±{INC_TOLERANCE_DEG}°, MM ±{MM_TOLERANCE_REV_PER_DAY} rev/day",
        f"Checked {len(candidates)} candidates over 7 days",
        f"Threshold: {range_threshold_km} km",
    ]

    return {
        "status": "performed",
        "reason": None,
        "approaches": approaches[:10],
        "candidates_considered": len(candidates),
        "range_threshold_km": range_threshold_km,
        "evidence": evidence,
    }
