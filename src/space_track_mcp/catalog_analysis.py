"""Catalog relationship analysis: neighbors, clusters, fragmentation families."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .client import SpaceTrackClient

INC_TOL_DEG = 2.0
MM_TOL_REV_PER_DAY = 0.3
ALT_TOL_KM = 50.0


def _get_catalog_elements(client: "SpaceTrackClient", limit: int = 2000) -> list[dict]:
    """Fetch gp catalog with orbital elements."""
    from math import pi

    from sgp4.api import Satrec

    from .propagation import parse_tle_blocks

    try:
        status_code, _, body, _ = client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates={"decay_date": "null-val", "epoch": ">now-30"},
            format="tle",
            limit=limit,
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
            n_rev = sat.no_kozai * 1440 / (2 * pi)
            inc_deg = sat.inclo * 180 / pi
            a_km = (398600.4418 / (n_rev * 2 * pi / 86400) ** 2) ** (1 / 3) - 6378.137
            results.append({
                "norad_cat_id": norad,
                "object_name": (line0[:24].strip() if line0 else f"NORAD {norad}"),
                "mean_motion_rev_per_day": n_rev,
                "inclination_deg": inc_deg,
                "altitude_km": a_km,
                "tle_line1": line1,
                "tle_line2": line2,
            })
        except Exception:
            continue
    return results


def catalog_neighbors(
    client: "SpaceTrackClient",
    norad_id: int,
    inc_tol_deg: float = INC_TOL_DEG,
    mm_tol: float = MM_TOL_REV_PER_DAY,
    max_results: int = 50,
) -> list[dict]:
    """Find objects with similar orbital parameters (neighbors in orbital regime)."""
    catalog = _get_catalog_elements(client)
    target = next((c for c in catalog if c["norad_cat_id"] == norad_id), None)
    if not target:
        return []

    neighbors = []
    for rec in catalog:
        if rec["norad_cat_id"] == norad_id:
            continue
        if (abs(rec["inclination_deg"] - target["inclination_deg"]) <= inc_tol_deg
            and abs(rec["mean_motion_rev_per_day"] - target["mean_motion_rev_per_day"]) <= mm_tol):
            neighbors.append({
                "norad_cat_id": rec["norad_cat_id"],
                "object_name": rec.get("object_name"),
                "inclination_deg": rec["inclination_deg"],
                "mean_motion_rev_per_day": rec["mean_motion_rev_per_day"],
                "altitude_km": round(rec.get("altitude_km", 0), 1),
            })
    return neighbors[:max_results]


def catalog_cluster(
    client: "SpaceTrackClient",
    regime: str = "LEO",
    inc_bin_deg: float = 2.0,
    mm_bin: float = 0.2,
) -> list[dict]:
    """Cluster satellites into planes or constellation-like groups by inclination/mean motion bins."""
    catalog = _get_catalog_elements(client)

    # Filter by regime
    if regime == "LEO":
        catalog = [c for c in catalog if 200 <= c.get("altitude_km", 0) <= 2000]
    elif regime == "GEO":
        catalog = [c for c in catalog if 35000 <= c.get("altitude_km", 0) <= 37000]
    elif regime == "MEO":
        catalog = [c for c in catalog if 2000 < c.get("altitude_km", 0) < 35000]

    # Bin by (inc_bin, mm_bin)
    bins: dict[tuple[float, float], list] = {}
    for c in catalog:
        inc_b = round(c["inclination_deg"] / inc_bin_deg) * inc_bin_deg
        mm_b = round(c["mean_motion_rev_per_day"] / mm_bin) * mm_bin
        key = (inc_b, mm_b)
        if key not in bins:
            bins[key] = []
        bins[key].append(c["norad_cat_id"])

    clusters = []
    for (inc, mm), norads in sorted(bins.items(), key=lambda x: -len(x[1])):
        if len(norads) >= 2:
            clusters.append({
                "plane_inc_deg": inc,
                "plane_mm_rev_per_day": mm,
                "member_count": len(norads),
                "norad_ids": norads[:20],
            })
    return clusters[:30]


def catalog_family(
    client: "SpaceTrackClient",
    norad_id: int,
    inc_tol_deg: float = 1.0,
    mm_tol: float = 0.1,
) -> list[dict]:
    """
    Identify possible fragmentation family: objects with very similar orbit (same parent).
    Heuristic: very tight inc/MM match suggests common origin.
    """
    catalog = _get_catalog_elements(client)
    target = next((c for c in catalog if c["norad_cat_id"] == norad_id), None)
    if not target:
        return []

    # Tight criteria for family
    family = []
    for c in catalog:
        if c["norad_cat_id"] == norad_id:
            continue
        if (abs(c["inclination_deg"] - target["inclination_deg"]) <= inc_tol_deg * 0.5
            and abs(c["mean_motion_rev_per_day"] - target["mean_motion_rev_per_day"]) <= mm_tol * 0.5):
            family.append({
                "norad_cat_id": c["norad_cat_id"],
                "object_name": c.get("object_name"),
                "similarity": "high",
            })
    return family[:20]
