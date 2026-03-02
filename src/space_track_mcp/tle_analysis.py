"""TLE quality and residual analysis for distinguishing maneuvers from catalog noise."""

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from .propagation import parse_tle_blocks


def _epoch_from_line1(line1: str) -> datetime | None:
    """Parse TLE epoch from line1."""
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


def _elements_from_tle(line1: str, line2: str) -> dict[str, float] | None:
    """Extract orbital elements from TLE lines."""
    try:
        from sgp4.api import Satrec

        sat = Satrec.twoline2rv(line1, line2)
        n_rev_day = sat.no_kozai * 1440 / (2 * math.pi)
        incl_deg = math.degrees(sat.inclo)
        ecc = sat.ecco
        raan_deg = math.degrees(sat.nodeo)
        return {
            "mean_motion_rev_per_day": n_rev_day,
            "inclination_deg": incl_deg,
            "eccentricity": ecc,
            "raan_deg": raan_deg,
        }
    except Exception:
        return None


def compute_tle_quality(blocks: list[tuple[str, str, str]]) -> dict[str, Any]:
    """
    Analyze catalog quality and tracking reliability.

    Returns: epoch_gaps_hours, fit_stability (variance of deltas), element_noise (MAD),
    update_cadence_hours, gaps_count, ok (overall quality ok).
    """
    if len(blocks) < 2:
        return {
            "ok": False,
            "epoch_gaps_hours": [],
            "mean_gap_hours": None,
            "max_gap_hours": None,
            "fit_stability": None,
            "element_noise": None,
            "update_cadence_hours": None,
            "gaps_count": 0,
            "tle_count": len(blocks),
        }

    epochs = []
    for _, line1, _ in blocks:
        ep = _epoch_from_line1(line1)
        if ep:
            epochs.append(ep)
    epochs.sort()

    gaps = []
    for i in range(1, len(epochs)):
        delta = (epochs[i] - epochs[i - 1]).total_seconds() / 3600
        gaps.append(delta)

    mean_gap = sum(gaps) / len(gaps) if gaps else None
    max_gap = max(gaps) if gaps else None

    # Element deltas between consecutive TLEs (stability)
    deltas_n = []
    deltas_inc = []
    deltas_ecc = []
    for i in range(1, len(blocks)):
        e0 = _elements_from_tle(blocks[i - 1][1], blocks[i - 1][2])
        e1 = _elements_from_tle(blocks[i][1], blocks[i][2])
        if e0 and e1:
            deltas_n.append(abs(e1["mean_motion_rev_per_day"] - e0["mean_motion_rev_per_day"]))
            deltas_inc.append(abs(e1["inclination_deg"] - e0["inclination_deg"]))
            deltas_ecc.append(abs(e1["eccentricity"] - e0["eccentricity"]))

    def _mad(x: list[float]) -> float:
        if len(x) < 2:
            return 0.0
        sorted_x = sorted(x)
        n = len(sorted_x)
        median = sorted_x[n // 2] if n % 2 else (sorted_x[n // 2 - 1] + sorted_x[n // 2]) / 2
        devs = sorted([abs(v - median) for v in x])
        return devs[n // 2] if n % 2 else (devs[n // 2 - 1] + devs[n // 2]) / 2

    mad_n = _mad(deltas_n) if deltas_n else 0.0
    mad_inc = _mad(deltas_inc) if deltas_inc else 0.0
    mad_ecc = _mad(deltas_ecc) if deltas_ecc else 0.0

    # Fit stability: low variance = stable catalog
    var_n = (sum((x - sum(deltas_n) / len(deltas_n)) ** 2 for x in deltas_n) / len(deltas_n)) if deltas_n else 0.0

    ok = True
    if mean_gap and mean_gap > 48:
        ok = False
    if max_gap and max_gap > 168:  # > 7 days
        ok = False

    return {
        "ok": ok,
        "epoch_gaps_hours": [round(g, 2) for g in gaps[:20]],
        "mean_gap_hours": round(mean_gap, 2) if mean_gap else None,
        "max_gap_hours": round(max_gap, 2) if max_gap else None,
        "fit_stability": {"variance_n": round(var_n, 10), "mad_n": round(mad_n, 8)} if deltas_n else None,
        "element_noise": {
            "mad_mean_motion_rev_per_day": round(mad_n, 8),
            "mad_inclination_deg": round(mad_inc, 6),
            "mad_eccentricity": round(mad_ecc, 8),
        },
        "update_cadence_hours": round(mean_gap, 2) if mean_gap else None,
        "gaps_count": len(gaps),
        "tle_count": len(blocks),
    }


def compute_tle_residuals(blocks: list[tuple[str, str, str]]) -> dict[str, Any]:
    """
    Compute element change residuals and stability metrics.

    Helps distinguish real maneuvers from catalog noise. Returns per-element deltas,
    residuals vs smoothed trend, and stability metrics.
    """
    if len(blocks) < 2:
        return {
            "ok": False,
            "deltas": [],
            "residuals": [],
            "stability_metrics": {},
            "tle_count": len(blocks),
        }

    deltas_list = []
    for i in range(1, len(blocks)):
        e0 = _elements_from_tle(blocks[i - 1][1], blocks[i - 1][2])
        e1 = _elements_from_tle(blocks[i][1], blocks[i][2])
        ep = _epoch_from_line1(blocks[i][1])
        if e0 and e1 and ep:
            deltas_list.append({
                "epoch_utc": ep.isoformat().replace("+00:00", "Z"),
                "delta_n_rev_per_day": e1["mean_motion_rev_per_day"] - e0["mean_motion_rev_per_day"],
                "delta_inclination_deg": e1["inclination_deg"] - e0["inclination_deg"],
                "delta_eccentricity": e1["eccentricity"] - e0["eccentricity"],
                "delta_raan_deg": (e1["raan_deg"] - e0["raan_deg"] + 180) % 360 - 180,
            })

    # Simple residual: delta - median (outlier = possible maneuver)
    if not deltas_list:
        return {"ok": False, "deltas": [], "residuals": [], "stability_metrics": {}, "tle_count": len(blocks)}

    dn_vals = [d["delta_n_rev_per_day"] for d in deltas_list]
    di_vals = [d["delta_inclination_deg"] for d in deltas_list]
    median_n = sorted(dn_vals)[len(dn_vals) // 2]
    median_i = sorted(di_vals)[len(di_vals) // 2]

    residuals = []
    for d in deltas_list:
        res_n = d["delta_n_rev_per_day"] - median_n
        res_i = d["delta_inclination_deg"] - median_i
        residuals.append({
            "epoch_utc": d["epoch_utc"],
            "residual_n": round(res_n, 8),
            "residual_inclination_deg": round(res_i, 6),
            "is_outlier_n": abs(res_n) > 5e-4,
            "is_outlier_inc": abs(res_i) > 0.05,
        })

    def _mad(x: list[float]) -> float:
        if len(x) < 2:
            return 0.0
        sorted_x = sorted(x)
        n = len(sorted_x)
        median = sorted_x[n // 2] if n % 2 else (sorted_x[n // 2 - 1] + sorted_x[n // 2]) / 2
        devs = sorted([abs(v - median) for v in x])
        return devs[n // 2] if n % 2 else (devs[n // 2 - 1] + devs[n // 2]) / 2

    return {
        "ok": True,
        "deltas": deltas_list[:30],
        "residuals": residuals[:30],
        "stability_metrics": {
            "mad_delta_n": round(_mad(dn_vals), 8),
            "mad_delta_inclination_deg": round(_mad(di_vals), 6),
            "outlier_count_n": sum(1 for r in residuals if r["is_outlier_n"]),
            "outlier_count_inc": sum(1 for r in residuals if r["is_outlier_inc"]),
        },
        "tle_count": len(blocks),
    }
