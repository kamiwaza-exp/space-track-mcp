#!/usr/bin/env python3
"""
Get coordinates for two satellites over time.

1. Fetches latest GP (TLE) data from Space-Track for two NORAD IDs.
2. Propagates with SGP4 to get position (ECI, km) at several times.

Run from project root with .env set. Requires: pip install sgp4

  python examples/two_satellites_coordinates.py
  python examples/two_satellites_coordinates.py 25544 48274   # NORAD IDs
"""

import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sgp4.api import Satrec, jday

from space_track_mcp.config import Settings
from space_track_mcp.client import SpaceTrackClient
from space_track_mcp.rate_limiter import RateLimiter


def fetch_gp_tle(norad_ids: list[int]) -> str:
    """Fetch GP data in TLE (3LE) format for given NORAD catalog IDs."""
    settings = Settings()
    limiter = RateLimiter()
    client = SpaceTrackClient(settings, limiter)
    try:
        _, _, body, _ = client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates={"norad_cat_id": norad_ids, "decay_date": "null-val", "epoch": ">now-10"},
            format="tle",
            stream=False,
        )
        return body
    finally:
        client.close()


def parse_tle_blocks(text: str) -> list[tuple[str, str, str]]:
    """Parse TLE (3LE) text into blocks of (line0_name, line1, line2)."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    blocks = []
    i = 0
    while i + 2 <= len(lines):
        line0, line1, line2 = lines[i], lines[i + 1], lines[i + 2]
        if line1.startswith("1 ") and line2.startswith("2 "):
            blocks.append((line0, line1, line2))
            i += 3
        else:
            i += 1
    return blocks


def propagate_tle(line1: str, line2: str, times: list[datetime]) -> list[tuple]:
    """Propagate TLE to each time; return list of (time, position_km, velocity_km_s)."""
    sat = Satrec.twoline2rv(line1, line2)
    results = []
    for dt in times:
        jd, fr = jday(
            dt.year, dt.month, dt.day,
            dt.hour, dt.minute, dt.second + dt.microsecond / 1e6,
        )
        err, r, v = sat.sgp4(jd, fr)
        if err:
            results.append((dt, None, None))
        else:
            results.append((dt, r, v))
    return results


def main() -> None:
    norad_ids = [25544, 48274]  # ISS, Starlink example
    if len(sys.argv) >= 3:
        norad_ids = [int(sys.argv[1]), int(sys.argv[2])]

    print("Fetching GP (TLE) from Space-Track for NORAD IDs:", norad_ids)
    tle_text = fetch_gp_tle(norad_ids)
    blocks = parse_tle_blocks(tle_text)
    if not blocks:
        print("No TLE data returned. Check credentials and NORAD IDs.")
        sys.exit(1)

    now = datetime.now(timezone.utc)
    times = [now, now + timedelta(hours=1), now + timedelta(hours=2)]

    print("\nCoordinates (ECI, km) over time:\n")
    for line0, line1, line2 in blocks:
        name = line0[:24].strip()
        try:
            positions = propagate_tle(line1, line2, times)
        except Exception as e:
            print(f"  {name}: propagation error - {e}\n")
            continue
        print(f"  {name}")
        for t, r, v in positions:
            if r is not None:
                print(f"    {t.isoformat()}  pos_km = ({r[0]:.3f}, {r[1]:.3f}, {r[2]:.3f})")
            else:
                print(f"    {t.isoformat()}  (propagation failed)")
        print()

    print("To use other satellites: python examples/two_satellites_coordinates.py <NORAD1> <NORAD2>")


if __name__ == "__main__":
    main()
