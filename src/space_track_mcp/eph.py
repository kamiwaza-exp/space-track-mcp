"""
Parser for .eph (Special Perturbations ephemeris) files.

Format: header line + 4-line records (state vector + 3 lines of polynomial coefficients).
See examples/readme_eph.md for full specification.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class EphHeader:
    """Parsed .eph file header."""

    norad_id: int
    bstar: float
    ref_radius_km: float
    epoch_ms: float
    inclination_deg: float
    sp_type: str


@dataclass
class EphRecord:
    """Single ephemeris record (state vector only; coefficients omitted for now)."""

    time_ms: float
    position_km: tuple[float, float, float]
    velocity_km_s: tuple[float, float, float]


def parse_eph_header(line: str) -> EphHeader:
    """Parse the header line of an .eph file."""
    # Format: "25537 7.48326768599549E-02 6.3766333000000E+03 2026051327025.501    18.948                                  SP"
    parts = line.split()
    if len(parts) < 6:
        raise ValueError(f"Invalid .eph header: expected at least 6 fields, got {len(parts)}")

    norad_id = int(parts[0])
    bstar = float(parts[1])
    ref_radius = float(parts[2])
    epoch_ms = float(parts[3])
    inclination = float(parts[4])
    sp_type = parts[5] if len(parts) > 5 else "SP"

    return EphHeader(
        norad_id=norad_id,
        bstar=bstar,
        ref_radius_km=ref_radius,
        epoch_ms=epoch_ms,
        inclination_deg=inclination,
        sp_type=sp_type,
    )


def parse_eph_record_state_line(line: str) -> EphRecord:
    """Parse line 1 of a record (state vector). Lines 2-4 (coefficients) are skipped by caller."""
    # "2016057932065.991    -3804.372921    -1702.317965     6943.690492     5.846020692    -7.691216926     1.200464004"
    parts = line.split()
    if len(parts) != 7:
        raise ValueError(f"Invalid state line: expected 7 fields, got {len(parts)}")

    time_ms = float(parts[0])
    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
    vx, vy, vz = float(parts[4]), float(parts[5]), float(parts[6])

    return EphRecord(
        time_ms=time_ms,
        position_km=(x, y, z),
        velocity_km_s=(vx, vy, vz),
    )


def parse_eph_file(path: str | Path) -> tuple[EphHeader, list[EphRecord]]:
    """
    Parse an .eph file and return (header, records).

    Records contain state vectors only; polynomial coefficients are read but not stored.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f".eph file not found: {path}")

    with open(path) as f:
        lines = [l.rstrip("\n") for l in f]

    if not lines:
        raise ValueError("Empty .eph file")

    header = parse_eph_header(lines[0])
    records: list[EphRecord] = []

    i = 1
    while i < len(lines):
        if i + 4 > len(lines):
            break
        state_line = lines[i]
        # Skip coefficient lines (i+1, i+2, i+3)
        rec = parse_eph_record_state_line(state_line)
        records.append(rec)
        i += 4

    return header, records


def time_ms_to_iso8601(time_ms: float, assume_unix: bool = True) -> str:
    """
    Convert time_ms from .eph to ISO8601 string.

    If assume_unix=True (default), interprets time_ms as milliseconds since Unix epoch.
    If False, returns a placeholder; caller should convert based on their time base.
    """
    if not assume_unix:
        return f"<time_ms={time_ms}>"
    dt = datetime.fromtimestamp(time_ms / 1000.0, tz=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def eph_to_orbit_propagate_state(
    record: EphRecord,
    frame: str = "ECI",
    time_base_unix: bool = True,
) -> dict:
    """
    Convert an EphRecord to the state dict format expected by orbit_propagate.

    orbit_propagate expects: state: {epoch, position_km, velocity_km_s, frame}
    """
    epoch = time_ms_to_iso8601(record.time_ms, assume_unix=time_base_unix)
    return {
        "epoch": epoch,
        "position_km": list(record.position_km),
        "velocity_km_s": list(record.velocity_km_s),
        "frame": frame,
    }
