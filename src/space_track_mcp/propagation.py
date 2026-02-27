"""Parse TLE text and propagate to positions over time using SGP4."""

from datetime import datetime, timedelta, timezone
from typing import Any

from sgp4.api import Satrec, jday


def parse_tle_blocks(text: str) -> list[tuple[str, str, str]]:
    """Parse TLE (3LE or 2LE) into blocks of (line0_name, line1, line2)."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    blocks = []
    # TLE lines are 69 chars; allow 68 in case trailing space is missing
    min_len = 68
    i = 0
    while i + 3 <= len(lines):
        line0, line1, line2 = lines[i], lines[i + 1], lines[i + 2]
        if line1.startswith("1 ") and line2.startswith("2 ") and len(line1) >= min_len and len(line2) >= min_len:
            blocks.append((line0, line1, line2))
            i += 3
        else:
            i += 1
    if not blocks and len(lines) >= 2:
        i = 0
        while i + 2 <= len(lines):
            line1, line2 = lines[i], lines[i + 1]
            if line1.startswith("1 ") and line2.startswith("2 ") and len(line1) >= min_len and len(line2) >= min_len:
                blocks.append(("", line1, line2))
                i += 2
            else:
                i += 1
    return blocks


def propagate_tle(
    line1: str,
    line2: str,
    times: list[datetime],
) -> list[dict[str, Any]]:
    """
    Propagate TLE to each time. Returns list of
    {"time": iso_str, "position_km": [x,y,z], "velocity_km_s": [vx,vy,vz]}
    or {"time": iso_str, "error": "..."} on propagation failure.
    """
    sat = Satrec.twoline2rv(line1, line2)
    results = []
    for dt in times:
        jd, fr = jday(
            dt.year,
            dt.month,
            dt.day,
            dt.hour,
            dt.minute,
            dt.second + dt.microsecond / 1e6,
        )
        err, r, v = sat.sgp4(jd, fr)
        t_iso = dt.isoformat().replace("+00:00", "Z")
        if err:
            results.append({"time": t_iso, "error": f"sgp4 err {err}"})
        else:
            results.append({
                "time": t_iso,
                "position_km": [round(r[0], 6), round(r[1], 6), round(r[2], 6)],
                "velocity_km_s": [round(v[0], 6), round(v[1], 6), round(v[2], 6)],
            })
    return results


def positions_over_time_from_tle(
    tle_text: str,
    num_points: int = 3,
    step_minutes: int = 60,
    start_time: datetime | None = None,
) -> list[dict[str, Any]]:
    """
    Parse TLE text and propagate each satellite at num_points times (step_minutes apart).
    Returns list of {
      "object_name": str,
      "norad_cat_id": int (parsed from line1),
      "positions": [ {"time", "position_km", "velocity_km_s"} or {"time", "error"} ... ]
    }.
    """
    if start_time is None:
        start_time = datetime.now(timezone.utc)
    times = [
        start_time + timedelta(minutes=step_minutes * i)
        for i in range(num_points)
    ]
    blocks = parse_tle_blocks(tle_text)
    satellites = []
    for line0, line1, line2 in blocks:
        # NORAD from line1: columns 3-7 (1-based)
        try:
            norad = int(line1[2:7])
        except (ValueError, IndexError):
            norad = 0
        name = line0[:24].strip()
        positions = propagate_tle(line1, line2, times)
        satellites.append({
            "object_name": name,
            "norad_cat_id": norad,
            "positions": positions,
        })
    return satellites
