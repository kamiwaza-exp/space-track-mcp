"""
Constellation detection (PRD v2 §7).

1. Candidate selection: |Δinc| < 0.2°, |Δa| < 10 km, |Δe| < 0.001
2. Orbital plane clustering by RAAN using DBSCAN (eps=2.5°, min_samples=3)
3. Constellation confidence from: member count, even MA spacing, similar altitude, stable planes
"""

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .client import SpaceTrackClient

# Candidate selection (PRD §7.1)
INC_TOL_DEG = 0.2
SEMI_MAJOR_AXIS_TOL_KM = 10.0
ECC_TOL = 0.001

# DBSCAN (PRD §7.2)
RAAN_EPS_DEG = 2.5
MIN_SAMPLES = 3


def _get_catalog_with_elements(client: "SpaceTrackClient", limit: int = 3000) -> list[dict]:
    """Fetch gp catalog with orbital elements including a, e, RAAN, MA."""
    import math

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
            n_rev = sat.no_kozai * 1440 / (2 * math.pi)
            inc_deg = math.degrees(sat.inclo)
            raan_deg = math.degrees(sat.nodeo)
            ma_deg = math.degrees(sat.mo)
            ecc = sat.ecco
            a_km = (398600.4418 / (n_rev * 2 * math.pi / 86400) ** 2) ** (1 / 3)
            results.append({
                "norad_cat_id": norad,
                "object_name": (line0[:24].strip() if line0 else f"NORAD {norad}"),
                "mean_motion_rev_per_day": n_rev,
                "inclination_deg": inc_deg,
                "raan_deg": raan_deg,
                "mean_anomaly_deg": ma_deg,
                "eccentricity": ecc,
                "semimajor_axis_km": a_km,
                "tle_line1": line1,
                "tle_line2": line2,
            })
        except Exception:
            continue
    return results


def _select_constellation_candidates(
    catalog: list[dict],
    target_inc: float,
    target_a: float,
    target_e: float,
) -> list[dict]:
    """PRD §7.1: |Δinc| < 0.2°, |Δa| < 10 km, |Δe| < 0.001."""
    candidates = []
    for c in catalog:
        if (abs(c["inclination_deg"] - target_inc) <= INC_TOL_DEG
            and abs(c["semimajor_axis_km"] - target_a) <= SEMI_MAJOR_AXIS_TOL_KM
            and abs(c["eccentricity"] - target_e) <= ECC_TOL):
            candidates.append(c)
    return candidates


def detect_constellation(
    client: "SpaceTrackClient",
    norad_id: int,
) -> dict[str, Any]:
    """
    Detect if object is part of a constellation.
    Returns constellation_detected, confidence, member_ids.
    """
    from sklearn.cluster import DBSCAN

    catalog = _get_catalog_with_elements(client)
    target = next((c for c in catalog if c["norad_cat_id"] == norad_id), None)
    if not target:
        return {
            "norad_id": norad_id,
            "constellation_detected": False,
            "confidence": 0.0,
            "member_ids": [],
            "evidence": ["Object not in catalog"],
        }

    candidates = _select_constellation_candidates(
        catalog,
        target["inclination_deg"],
        target["semimajor_axis_km"],
        target["eccentricity"],
    )
    candidates = [c for c in candidates if c["norad_cat_id"] != norad_id]
    if len(candidates) < MIN_SAMPLES:
        return {
            "norad_id": norad_id,
            "constellation_detected": False,
            "confidence": 0.0,
            "member_ids": [],
            "candidate_count": len(candidates) + 1,
            "evidence": [f"Only {len(candidates) + 1} candidates (need ≥{MIN_SAMPLES})"],
        }

    # Add target to candidates for clustering
    all_members = [target] + candidates
    raan_rad = np.array([m["raan_deg"] * np.pi / 180 for m in all_members]).reshape(-1, 1)
    clustering = DBSCAN(eps=RAAN_EPS_DEG * np.pi / 180, min_samples=MIN_SAMPLES).fit(raan_rad)
    labels = clustering.labels_

    # Find cluster containing target (index 0)
    target_label = labels[0]
    if target_label < 0:
        return {
            "norad_id": norad_id,
            "constellation_detected": False,
            "confidence": 0.0,
            "member_ids": [],
            "evidence": ["Target not in any plane cluster"],
        }

    member_indices = [i for i, l in enumerate(labels) if l == target_label]
    members = [all_members[i] for i in member_indices]
    member_ids = [m["norad_cat_id"] for m in members]

    # Constellation confidence (§7.3)
    n = len(members)
    conf = 0.0
    evidence = [f"Plane cluster: {n} members with RAAN within {RAAN_EPS_DEG}°"]

    # Even mean anomaly spacing?
    mas = sorted([m["mean_anomaly_deg"] for m in members])
    if n >= 3:
        spacings = [(mas[(i + 1) % n] - mas[i] + 360) % 360 for i in range(n)]
        ideal_spacing = 360.0 / n
        spacing_std = np.std(spacings)
        if spacing_std < 15:
            conf += 0.3
            evidence.append(f"Even MA spacing (std={spacing_std:.1f}°)")
    conf += min(0.3, 0.1 * n)
    alt_std = np.std([m["semimajor_axis_km"] for m in members])
    if alt_std < 5:
        conf += 0.2
        evidence.append("Similar altitude")
    conf = min(0.95, conf + 0.2)

    return {
        "norad_id": norad_id,
        "constellation_detected": True,
        "confidence": round(conf, 3),
        "member_ids": member_ids,
        "member_count": n,
        "evidence": evidence,
    }


def are_constellation_neighbors(
    client: "SpaceTrackClient",
    norad_a: int,
    norad_b: int,
) -> bool:
    """Check if two objects are in the same constellation plane (for RPO false positive prevention)."""
    result = detect_constellation(client, norad_a)
    if not result.get("constellation_detected"):
        return False
    return norad_b in result.get("member_ids", [])
