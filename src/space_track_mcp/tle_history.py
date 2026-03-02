"""Fetch historical TLEs from Space-Track gp_history with time-window and optional caching."""

import hashlib
import logging
import os
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .propagation import parse_tle_blocks

if TYPE_CHECKING:
    from .client import SpaceTrackClient

logger = logging.getLogger(__name__)

# Default cache directory (user cache)
_CACHE_DIR = Path(os.environ.get("SPACE_TRACK_TLE_CACHE_DIR", "")) or Path.home() / ".cache" / "space-track-mcp" / "tle_history"
_CACHE_TTL_SECONDS = int(os.environ.get("SPACE_TRACK_TLE_CACHE_TTL", 86400))  # 24h default


def _cache_key(norad: int, epoch_pred: str) -> str:
    """Generate cache key for TLE history request."""
    h = hashlib.sha256(f"{norad}:{epoch_pred}".encode()).hexdigest()[:16]
    return f"gp_history_{norad}_{h}"


def _epoch_predicate_from_window(
    epoch_start: str | None,
    epoch_end: str | None,
) -> str:
    """
    Build Space-Track epoch predicate. Supports:
    - >now-N (days)
    - <now-N
    - ISO8601-like if needed
    """
    if epoch_start and epoch_start.startswith(">now-"):
        return epoch_start
    if epoch_end and epoch_end.startswith("<now"):
        return epoch_end
    # Default: last 90 days
    return ">now-90"


def fetch_tle_history(
    client: "SpaceTrackClient",
    norad_cat_id: int,
    epoch_start: str | None = None,
    epoch_end: str | None = None,
    use_cache: bool = True,
    ack_heavy_query: bool = False,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """
    Fetch historical TLEs from gp_history for a single NORAD ID.

    Returns (blocks, warnings) where blocks are (line0, line1, line2) tuples.
    Uses narrow filters (single NORAD + epoch) to satisfy guardrails.
    """
    warnings: list[str] = []

    # Build epoch predicate: default last 90 days
    if not epoch_start and not epoch_end:
        epoch_pred = ">now-90"
    elif epoch_start:
        epoch_pred = epoch_start
    else:
        epoch_pred = ">now-90"

    # Optional cache lookup
    cache_path: Path | None = None
    if use_cache and _CACHE_DIR:
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            key = _cache_key(norad_cat_id, epoch_pred)
            cache_path = _CACHE_DIR / f"{key}.pkl"
            if cache_path.exists():
                mtime = cache_path.stat().st_mtime
                if (datetime.now(timezone.utc).timestamp() - mtime) < _CACHE_TTL_SECONDS:
                    with open(cache_path, "rb") as f:
                        cached = pickle.load(f)
                    if isinstance(cached, list) and cached:
                        return cached, warnings
        except Exception as e:
            logger.debug("TLE cache read failed: %s", e)

    # Query Space-Track gp_history
    predicates = {
        "norad_cat_id": norad_cat_id,
        "decay_date": "null-val",
        "epoch": epoch_pred,
    }

    # Add ack_heavy_query to bypass guardrail if caller requests it
    from .guardrails import GuardrailsError, check_gp_history

    from .config import Settings

    settings = Settings()
    try:
        check_gp_history(predicates, ack_heavy_query, settings)
    except GuardrailsError as e:
        return [], [str(e)]

    try:
        status_code, content_type, body, _ = client.query(
            controller="basicspacedata",
            class_name="gp_history",
            predicates=predicates,
            format="tle",
            orderby="epoch desc",
            limit=5000,  # Reasonable cap per NORAD
            stream=False,
        )
    except Exception as e:
        return [], [f"gp_history query failed: {e}"]

    if status_code != 200:
        return [], [f"Space-Track gp_history returned {status_code}"]

    blocks = parse_tle_blocks(body)

    # Filter to requested NORAD (parse_tle_blocks may return multiple sats in 3LE)
    norad_blocks: list[tuple[str, str, str]] = []
    for line0, line1, line2 in blocks:
        try:
            norad = int(line1[2:7])
        except (ValueError, IndexError):
            continue
        if norad == norad_cat_id:
            norad_blocks.append((line0, line1, line2))

    # Sort by epoch ascending (oldest first) for time-series analysis
    def epoch_from_line1(block: tuple[str, str, str]) -> datetime:
        line1 = block[1]
        if len(line1) < 33:
            return datetime.min.replace(tzinfo=timezone.utc)
        try:
            s = line1[17:32].strip()
            parts = s.split(".")
            yy = int(parts[0][:2])
            doy = int(parts[0][2:5])
            frac = float("0." + parts[1]) if len(parts) > 1 else 0.0
            year = 2000 + yy if yy < 57 else 1900 + yy
            base = datetime(year, 1, 1, tzinfo=timezone.utc)
            dt = base + timedelta(days=doy - 1, seconds=frac * 86400)
            return dt
        except (ValueError, IndexError):
            return datetime.min.replace(tzinfo=timezone.utc)

    norad_blocks.sort(key=epoch_from_line1)

    # Cache on success
    if use_cache and cache_path and norad_blocks:
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(norad_blocks, f)
        except Exception as e:
            logger.debug("TLE cache write failed: %s", e)

    if not norad_blocks:
        warnings.append(f"No TLE history returned for NORAD {norad_cat_id} (epoch={epoch_pred})")

    return norad_blocks, warnings
