"""FastMCP server with Streamable HTTP and Space-Track tools."""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any

from fastmcp import FastMCP

from .client import (
    REQUEST_CONTROLLERS,
    SpaceTrackAuthError,
    SpaceTrackClient,
    SpaceTrackRateLimitError,
)
from .config import Settings
from .guardrails import (
    GuardrailsError,
    check_gp_frequency,
    check_gp_history,
    check_satcat_debut_frequency,
    check_satcat_frequency,
)
from .modeldef_cache import ModeldefCache
from .orbit_engine import (
    fit_state_from_points,
    orbit_propagate as _orbit_propagate,
    orbit_propagate_monte_carlo as _orbit_propagate_monte_carlo,
)
from .case_store import get_case_store
from .eph import parse_eph_file, eph_to_orbit_propagate_state, time_ms_to_iso8601
from .propagation import parse_tle_blocks, positions_over_time_from_tle
from .rate_limiter import RateLimiter
from .tle_analysis import compute_tle_quality, compute_tle_residuals
from .catalog_analysis import (
    catalog_cluster,
    catalog_family,
    catalog_neighbors as _catalog_neighbors,
)
from .event_analysis import event_breakup_suspect, event_decay_analysis, event_track_gap
from .schemas import (
    CredibilityResultSchema,
    GeoResult,
    ManeuverEvent,
    ManeuversResult,
    MissionScore,
    MissionScoringResult,
    OrbitalFeatures,
    ProximityApproach,
    ProximityResult,
    RevisitResult,
    RoiPass,
    SatelliteAnalyzeOutput,
    SsoResult,
    TleSnapshot,
)

# Module-level state set in main() before run
_settings: Settings | None = None
_client: SpaceTrackClient | None = None
_cache: ModeldefCache | None = None
_limiter: RateLimiter | None = None
_last_gp_call: float | None = None
_last_satcat_call: float | None = None
_last_satcat_debut_call: float | None = None

logger = logging.getLogger(__name__)


def _get_settings() -> Settings:
    if _settings is None:
        raise RuntimeError("Space-Track MCP not initialized")
    return _settings


def _get_client() -> SpaceTrackClient:
    if _client is None:
        raise RuntimeError(
            "Space-Track credentials not configured. Set SPACE_TRACK_IDENTITY and SPACE_TRACK_PASSWORD to use tools."
        )
    return _client


def _get_cache() -> ModeldefCache:
    if _cache is None:
        raise RuntimeError(
            "Space-Track credentials not configured. Set SPACE_TRACK_IDENTITY and SPACE_TRACK_PASSWORD to use tools."
        )
    return _cache


def _get_limiter() -> RateLimiter:
    if _limiter is None:
        raise RuntimeError("Space-Track MCP not initialized")
    return _limiter


def _structured_log(
    tool: str,
    controller: str | None = None,
    class_name: str | None = None,
    status_code: int | None = None,
    latency_ms: float | None = None,
    bytes_count: int | None = None,
) -> None:
    log_obj = {"tool": tool}
    if controller:
        log_obj["controller"] = controller
    if class_name:
        log_obj["class"] = class_name
    if status_code is not None:
        log_obj["status_code"] = status_code
    if latency_ms is not None:
        log_obj["latency_ms"] = round(latency_ms, 2)
    if bytes_count is not None:
        log_obj["bytes"] = bytes_count
    request_id = os.environ.get("X-Request-ID") or os.environ.get("HTTP_X_REQUEST_ID")
    if request_id:
        log_obj["request_id"] = request_id
    logger.info(json.dumps(log_obj))


mcp = FastMCP(name="space-track-mcp", version="1.0.0")


@mcp.tool()
def spacetrack_query(
    class_name: str,
    controller: str = "basicspacedata",
    predicates: dict[str, Any] | None = None,
    format: str | None = None,
    orderby: str | None = None,
    limit: int | None = None,
    offset: int | None = None,
    distinct: bool | None = None,
    metadata: bool | None = None,
    emptyresult: str | None = None,
    download: bool | None = None,
    stream: bool = True,
    ack_heavy_query: bool = False,
) -> str:
    """
    Execute a Space-Track REST query (query-builder style).
    Supports all controllers and request classes (e.g. gp, satcat, cdm_public).
    Predicates: dict of predicate name -> value (string, number, or list for comma-delimited).
    Use format 'tle', '3le', 'json', 'csv', 'xml', 'kvn', 'html' as needed.
    Returns content_type, status_code, data (text or JSON), and source_url.
    """
    start = time.monotonic()
    settings = _get_settings()
    client = _get_client()
    predicates = predicates or {}

    # Validate controller/class
    if controller not in REQUEST_CONTROLLERS:
        return json.dumps({"error": f"Unknown controller: {controller}"})
    if class_name not in REQUEST_CONTROLLERS[controller]:
        return json.dumps({"error": f"Unknown class: {class_name} for controller: {controller}"})

    # Guardrails for gp_history
    if controller == "basicspacedata" and class_name == "gp_history":
        try:
            check_gp_history(predicates, ack_heavy_query, settings)
        except GuardrailsError as e:
            return json.dumps({"error": str(e), "suggestion": getattr(e, "suggestion", "")})

    try:
        status_code, content_type, body, source_url = client.query(
            controller=controller,
            class_name=class_name,
            predicates=predicates,
            format=format,
            orderby=orderby,
            limit=limit,
            offset=offset,
            distinct=distinct,
            metadata=metadata,
            emptyresult=emptyresult,
            stream=stream,
        )
    except SpaceTrackAuthError as e:
        _structured_log("spacetrack_query", controller, class_name, status_code=401)
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({
            "error": str(e),
            "retry_after_seconds": e.retry_after_seconds,
            "message": f"Hit rate limiter; retry after {e.retry_after_seconds:.0f} seconds.",
        })

    latency_ms = (time.monotonic() - start) * 1000
    _structured_log("spacetrack_query", controller, class_name, status_code=status_code, latency_ms=latency_ms, bytes_count=len(body))

    # Small JSON response: return parsed
    if format == "json" and status_code == 200 and len(body) < settings.max_bytes_per_response:
        try:
            data = json.loads(body)
            return json.dumps({
                "content_type": content_type,
                "status_code": status_code,
                "data": data,
                "source_url": source_url,
            })
        except json.JSONDecodeError:
            pass

    return json.dumps({
        "content_type": content_type,
        "status_code": status_code,
        "data": body,
        "source_url": source_url,
    })


@mcp.tool()
def spacetrack_get_predicates(
    class_name: str,
    controller: str = "basicspacedata",
) -> str:
    """
    Discover available predicates (modeldef) for a request class.
    Returns list of predicates with name, type, nullable, default; cached when available.
    """
    cache = _get_cache()
    client = _get_client()

    if controller not in REQUEST_CONTROLLERS or class_name not in REQUEST_CONTROLLERS[controller]:
        return json.dumps({"error": f"Unknown controller/class: {controller}/{class_name}"})

    predicates, cached = cache.get(controller, class_name)
    if cached:
        note = "modeldef not available for this class" if predicates == [] else None
        out = {"predicates": predicates or [], "cached": True}
        if note:
            out["note"] = note
        return json.dumps(out)

    try:
        raw = client.modeldef(controller, class_name)
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "modeldef request failed", "detail": str(e)})
    except Exception as e:
        cache.set_unavailable(controller, class_name)
        return json.dumps({"predicates": [], "cached": False, "note": f"modeldef not available: {e}"})

    parsed = cache.set(controller, class_name, raw)
    return json.dumps({"predicates": parsed, "cached": False})


@mcp.tool()
def spacetrack_gp_latest(
    norad_cat_id: int | list[int],
    format: str = "tle",
    decay_date: str = "null-val",
    epoch: str = ">now-10",
) -> str:
    """
    Fetch latest GP (element sets) for given NORAD catalog ID(s). Prefer this over legacy TLE classes.
    Formats: tle, json, csv, kvn, xml. Use comma-delimited NORAD IDs to batch.
    """
    settings = _get_settings()
    client = _get_client()
    global _last_gp_call
    now = time.monotonic()
    warning = check_gp_frequency(_last_gp_call, now)
    _last_gp_call = now

    if isinstance(norad_cat_id, (int, str)):
        ids = [int(norad_cat_id)]
    else:
        ids = [int(x) for x in norad_cat_id]
    predicates = {"norad_cat_id": ids, "decay_date": decay_date, "epoch": epoch}

    try:
        status_code, content_type, body, source_url = client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates=predicates,
            format=format,
            stream=True,
        )
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})

    out = {
        "content_type": content_type,
        "status_code": status_code,
        "data": body,
        "source_url": source_url,
    }
    if warning:
        out["warning"] = warning
    return json.dumps(out)


@mcp.tool()
def spacetrack_satcat_daily(
    predicates: dict[str, Any] | None = None,
    format: str = "json",
) -> str:
    """
    Retrieve SATCAT snapshot. Best practice: ~1/day after 1700 UTC.
    """
    global _last_satcat_call
    now = time.monotonic()
    warning = check_satcat_frequency(_last_satcat_call, now)
    _last_satcat_call = now

    result = spacetrack_query(
        class_name="satcat",
        controller="basicspacedata",
        predicates=predicates or {},
        format=format,
        stream=True,
    )
    if warning:
        data = json.loads(result)
        if "error" not in data:
            data["warning"] = warning
            return json.dumps(data)
    return result


@mcp.tool()
def spacetrack_satcat_debut_since(
    since_days: int = 1,
    format: str = "json",
) -> str:
    """
    SATCAT_DEBUT changes since N days ago. Uses predicate DEBUT/>now-{since_days}/.
    Recommended ~1/day after 1700 UTC.
    """
    global _last_satcat_debut_call
    now = time.monotonic()
    warning = check_satcat_debut_frequency(_last_satcat_debut_call, now)
    _last_satcat_debut_call = now

    predicates = {"DEBUT": f">now-{since_days}"}
    result = spacetrack_query(
        class_name="satcat_debut",
        controller="basicspacedata",
        predicates=predicates,
        format=format,
        stream=True,
    )
    if warning:
        data = json.loads(result)
        if "error" not in data:
            data["warning"] = warning
            return json.dumps(data)
    return result


@mcp.tool()
def spacetrack_cdm_public_recent(
    since_hours: int = 8,
    format: str = "json",
) -> str:
    """
    Pull public CDMs. Aligned with ~3/day guidance (e.g. since_hours=8).
    """
    predicates = {"CREATION_DATE": f">now-{since_hours}"}
    return spacetrack_query(
        class_name="cdm_public",
        controller="basicspacedata",
        predicates=predicates,
        format=format,
        stream=True,
    )


@mcp.tool()
def spacetrack_rate_limit_status() -> str:
    """Return current rate limiter state: tokens remaining, next reset (for planning)."""
    limiter = _get_limiter()
    state = limiter.state()
    return json.dumps({
        "minute_remaining": state.minute_remaining,
        "minute_reset_in_seconds": max(0, state.minute_reset_at - time.monotonic()) if state.minute_reset_at else 0,
        "hour_remaining": state.hour_remaining,
        "hour_reset_in_seconds": max(0, state.hour_reset_at - time.monotonic()) if state.hour_reset_at else 0,
        "limits": {"per_minute": 30, "per_hour": 300},
    })


@mcp.tool()
def spacetrack_positions_over_time(
    norad_cat_ids: list[int],
    num_points: int = 3,
    step_minutes: int = 60,
) -> str:
    """
    Fetch latest GP (TLE) for the given NORAD catalog IDs, propagate with SGP4,
    and return positions (and velocities) over time as JSON.

    Flow: (1) Fetch TLE from Space-Track for each NORAD ID. (2) Propagate each TLE
    at num_points times (step_minutes apart, starting now). (3) Return one object
    per satellite with object_name, norad_cat_id, and a list of positions (each
    with time, position_km [x,y,z], velocity_km_s [vx,vy,vz]). Coordinates are ECI (km).

    Example: norad_cat_ids=[25544, 48274], num_points=3, step_minutes=60 returns
    positions at now, +1h, +2h for ISS and one Starlink.
    """
    start = time.monotonic()
    client = _get_client()
    settings = _get_settings()

    if isinstance(norad_cat_ids, (int, str)):
        ids = [int(norad_cat_ids)]
    else:
        ids = [int(x) for x in norad_cat_ids]
    if not ids:
        return json.dumps({"error": "norad_cat_ids must contain at least one NORAD catalog ID"})

    try:
        status_code, content_type, body, source_url = client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates={
                "norad_cat_id": ids,
                "decay_date": "null-val",
                "epoch": ">now-10",
            },
            format="tle",
            stream=False,
        )
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({
            "error": str(e),
            "retry_after_seconds": e.retry_after_seconds,
        })

    if status_code != 200:
        return json.dumps({
            "error": f"Space-Track returned {status_code}",
            "status_code": status_code,
            "source_url": source_url,
        })

    try:
        satellites = positions_over_time_from_tle(
            body,
            num_points=num_points,
            step_minutes=step_minutes,
        )
    except Exception as e:
        logger.exception("Propagation failed")
        return json.dumps({"error": "Propagation failed", "detail": str(e)})

    latency_ms = (time.monotonic() - start) * 1000
    _structured_log(
        "spacetrack_positions_over_time",
        controller="basicspacedata",
        class_name="gp",
        status_code=status_code,
        latency_ms=latency_ms,
    )

    return json.dumps({
        "satellites": satellites,
        "num_points": num_points,
        "step_minutes": step_minutes,
        "source_url": source_url,
    })


@mcp.tool()
def orbit_propagate(
    satellites: list[dict[str, Any]],
    start_time: str | None = None,
    end_time: str | None = None,
    duration_seconds: float | None = None,
    step_seconds: float = 60.0,
    frames_out: list[str] | None = None,
    propagator: str = "sgp4",
    numerical_model: dict[str, Any] | None = None,
) -> str:
    """
    Deterministically propagate satellites. Each satellite must have either
    (tle_line1, tle_line2) or state: {epoch (ISO8601), position_km[3], velocity_km_s[3], frame}.
    Specify either end_time (ISO8601) or duration_seconds. step_seconds defaults 60.
    frames_out: e.g. ["ECI", "ECEF", "LLA"] (default ["ECI"]). propagator: "sgp4" (TLE) or "numerical" (state or TLE).
    numerical_model: {gravity: "two_body"|"j2", drag: {enabled, cd, area_m2, mass_kg}}.
    Returns satellites[].ephemeris with requested frames; metadata includes propagator_used and warnings.
    """
    settings = _get_settings()
    frames_out = frames_out or ["ECI"]
    start_dt = datetime.fromisoformat(start_time.replace("Z", "+00:00")) if start_time else None
    end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00")) if end_time else None
    if end_dt is None and duration_seconds is None:
        return json.dumps({"error": "Specify either end_time or duration_seconds"})
    try:
        results, warnings = _orbit_propagate(
            satellites=satellites,
            start_time=start_dt,
            end_time=end_dt,
            duration_seconds=duration_seconds,
            step_seconds=step_seconds,
            frames_out=frames_out,
            propagator=propagator,
            numerical_model=numerical_model,
            settings=settings,
        )
    except ValueError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({"satellites": results, "warnings": warnings})


@mcp.tool()
def orbit_propagate_monte_carlo(
    satellites: list[dict[str, Any]],
    start_time: str | None = None,
    end_time: str | None = None,
    duration_seconds: float | None = None,
    step_seconds: float = 120.0,
    frames_out: list[str] | None = None,
    propagator: str = "sgp4",
    numerical_model: dict[str, Any] | None = None,
    samples: int = 100,
    seed: int | None = None,
    uncertainty: dict[str, Any] | None = None,
    outputs: str = "summary",
) -> str:
    """
    Run Monte Carlo propagation: N samples with perturbed initial conditions, return
    mean + percentile radii (p50/p90/p95/p99) per timestep. Default: 10 min, 2 min step, 100 samples.
    uncertainty: state_sigma:
    {pos_km: [sx,sy,sz], vel_km_s: [svx,svy,svz]} or state_covariance: 6x6 matrix.
    outputs: "summary" (default) or "samples" (include up to 50 sample trajectories).
    """
    settings = _get_settings()
    frames_out = frames_out or ["ECI"]
    start_dt = datetime.fromisoformat(start_time.replace("Z", "+00:00")) if start_time else None
    end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00")) if end_time else None
    if end_dt is None and duration_seconds is None:
        duration_seconds = 600.0  # default: 10 min
    try:
        results, warnings = _orbit_propagate_monte_carlo(
            satellites=satellites,
            start_time=start_dt,
            end_time=end_dt,
            duration_seconds=duration_seconds,
            step_seconds=step_seconds,
            frames_out=frames_out,
            propagator=propagator,
            numerical_model=numerical_model,
            samples=samples,
            seed=seed,
            uncertainty=uncertainty or {},
            outputs=outputs,
            settings=settings,
        )
    except ValueError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({"satellites": results, "warnings": warnings})


@mcp.tool()
def orbit_propagate_monte_carlo_by_norad(
    norad_cat_ids: int | str | list[int] | list[str],
    start_time: str | None = None,
    end_time: str | None = None,
    duration_seconds: float | None = None,
    step_seconds: float = 120.0,
    frames_out: list[str] | None = None,
    samples: int = 100,
    seed: int | None = None,
    uncertainty: dict[str, Any] | None = None,
    outputs: str = "summary",
) -> str:
    """
    Monte Carlo propagation by NORAD IDs only. Fetches latest TLEs from Space-Track.

    Defaults (when end_time and duration_seconds omitted): 10 min forward, 2 min step (~6 points), 100 samples.
    Keeps output under ~500KB. Pass norad_cat_ids, e.g. [25544, 43013, 48274].
    If uncertainty is omitted, uses a small default state_sigma (pos ±0.2 km, vel ±0.0002 km/s) so p50/p90/p95/p99
    radii are non-zero.
    """
    settings = _get_settings()
    client = _get_client()
    if isinstance(norad_cat_ids, (int, str)):
        ids = [int(norad_cat_ids)]
    else:
        ids = [int(x) for x in norad_cat_ids]
    if not ids:
        return json.dumps({"error": "norad_cat_ids must contain at least one NORAD catalog ID"})

    try:
        _, _, body, _ = client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates={"norad_cat_id": ids, "decay_date": "null-val", "epoch": ">now-10"},
            format="tle",
            stream=False,
        )
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": getattr(e, "retry_after_seconds", 0)})

    blocks = parse_tle_blocks(body)
    satellites_in: list[dict[str, Any]] = []
    for line0, line1, line2 in blocks:
        norad = int(line1[2:7]) if len(line1) >= 7 else 0
        if norad in ids:
            satellites_in.append(
                {
                    "object_name": line0[:24].strip() if line0 else f"NORAD {norad}",
                    "norad_cat_id": norad,
                    "tle_line1": line1,
                    "tle_line2": line2,
                }
            )
    if not satellites_in:
        return json.dumps({
            "error": "No TLE data returned from Space-Track for the requested NORAD IDs",
            "norad_cat_ids_requested": ids,
            "tle_response_raw": body[:5000] if body else "(empty)",
        })

    start_dt = datetime.fromisoformat(start_time.replace("Z", "+00:00")) if start_time else None
    end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00")) if end_time else None
    if end_dt is None and duration_seconds is None:
        duration_seconds = 600.0  # default: 10 min forward

    # Default uncertainty so MC produces real dispersion (otherwise p50=p90=p95=p99=0)
    uncertainty_resolved = uncertainty or {
        "state_sigma": {"pos_km": [0.2, 0.2, 0.2], "vel_km_s": [0.0002, 0.0002, 0.0002]},
    }

    frames_out = frames_out or ["ECI", "ECEF", "LLA"]
    try:
        results, warnings = _orbit_propagate_monte_carlo(
            satellites=satellites_in,
            start_time=start_dt,
            end_time=end_dt,
            duration_seconds=duration_seconds,
            step_seconds=step_seconds,
            frames_out=frames_out,
            propagator="sgp4",
            numerical_model=None,
            samples=samples,
            seed=seed,
            uncertainty=uncertainty_resolved,
            outputs=outputs,
            settings=settings,
        )
    except ValueError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({"satellites": results, "warnings": warnings})


@mcp.tool()
def spacetrack_project_positions(
    norad_cat_id: int | list[int],
    duration_seconds: float | None = None,
    end_time: str | None = None,
    step_seconds: float = 1200.0,
    frames_out: list[str] | None = None,
    monte_carlo: dict[str, Any] | None = None,
) -> str:
    """
    Project satellite position(s) forward from latest TLE. Only NORAD ID is required.

    Defaults (used when you don't specify anything else):
    - Monte Carlo: 200 samples, small state uncertainty → each position has mean + probability envelope.
    - 6 hours forward (~19 points) at 20 minute step.
    - Output: mean_position_km, mean_velocity_km_s, lat_deg/lon_deg/alt_km, and per-position probabilities:
      p50_radius_km, p90_radius_km, p95_radius_km, p99_radius_km (fraction of samples within that distance of the mean).

    Set monte_carlo.enabled=false for a single deterministic trajectory (no uncertainty).
    Optional: duration_seconds, end_time, step_seconds, frames_out, monte_carlo={samples, uncertainty, ...}.
    """
    settings = _get_settings()
    client = _get_client()
    # Normalize: accept int, str, or list of int/str (MCP often sends "25544" as string)
    if isinstance(norad_cat_id, (int, str)):
        ids = [int(norad_cat_id)]
    else:
        ids = [int(x) for x in norad_cat_id]
    if not ids:
        return json.dumps({"error": "norad_cat_id must be one or more NORAD catalog IDs"})

    # Smart defaults: ~6h forward, 20m step, ~19 samples, ECI + ECEF + LLA
    if duration_seconds is None and end_time is None:
        # Override step_seconds to 20 minutes for default usage
        step_seconds = 1200.0
        # 6 hours total horizon: 6 * 3600 seconds
        duration_seconds = 6 * 3600.0
    try:
        _, _, body, _ = client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates={"norad_cat_id": ids, "decay_date": "null-val", "epoch": ">now-10"},
            format="tle",
            stream=False,
        )
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": getattr(e, "retry_after_seconds", 0)})
    blocks = parse_tle_blocks(body)
    satellites_in = []
    for line0, line1, line2 in blocks:
        norad = int(line1[2:7]) if len(line1) >= 7 else 0
        satellites_in.append({
            "object_name": line0[:24].strip() if line0 else f"NORAD {norad}",
            "norad_cat_id": norad,
            "tle_line1": line1,
            "tle_line2": line2,
        })
    if not satellites_in:
        # Help debug: check for API error or return snippet
        err_msg = "No TLE data returned from Space-Track."
        try:
            data = json.loads(body)
            if isinstance(data, dict) and data.get("Login") == "Failed":
                return json.dumps({"error": "Space-Track login failed. Check SPACE_TRACK_IDENTITY and SPACE_TRACK_PASSWORD."})
            if isinstance(data, dict) and "error" in data:
                return json.dumps({"error": err_msg, "space_track_response": data})
        except json.JSONDecodeError:
            pass
        snippet = (body[:400] + "…") if len(body) > 400 else body
        if snippet.strip():
            return json.dumps({"error": err_msg, "response_preview": snippet.strip()})
        return json.dumps({"error": err_msg})
    end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00")) if end_time else None
    # Default frames: TEME (ECI) + ECEF + LLA (lat/lon/alt WGS84)
    frames_out = frames_out or ["ECI", "ECEF", "LLA"]
    # If caller requests LLA but omits ECEF, implicitly add ECEF since it is produced
    if "LLA" in frames_out and "ECEF" not in frames_out:
        frames_out = frames_out + ["ECEF"]
    # Monte Carlo by default; deterministic only when explicitly disabled
    use_mc = monte_carlo is None or monte_carlo.get("enabled", True)
    if use_mc:
        default_uncertainty = {
            "state_sigma": {
                "pos_km": [0.2, 0.2, 0.2],
                "vel_km_s": [0.0002, 0.0002, 0.0002],
            }
        }
        mc_opts = monte_carlo or {}
        try:
            results, warnings = _orbit_propagate_monte_carlo(
                satellites=satellites_in,
                start_time=None,
                end_time=end_dt,
                duration_seconds=duration_seconds,
                step_seconds=step_seconds,
                frames_out=frames_out,
                propagator="sgp4",
                numerical_model=None,
                samples=mc_opts.get("samples", 200),
                seed=mc_opts.get("seed"),
                uncertainty=mc_opts.get("uncertainty") or default_uncertainty,
                outputs=mc_opts.get("outputs", "summary"),
                settings=settings,
            )
        except ValueError as e:
            return json.dumps({"error": str(e)})
        payload = {
            "satellites": results,
            "warnings": warnings,
            "probability_interpretation": (
                "Each position has mean_position_km (and mean_velocity_km_s, lat_deg, lon_deg, alt_km). "
                "p50_radius_km = median distance of samples from mean; p90/p95/p99 = 90%/95%/99% of samples "
                "fall within that radius (km) of the mean at that time."
            ),
        }
        return json.dumps(payload)
    try:
        results, warnings = _orbit_propagate(
            satellites=satellites_in,
            start_time=None,
            end_time=end_dt,
            duration_seconds=duration_seconds,
            step_seconds=step_seconds,
            frames_out=frames_out,
            propagator="sgp4",
            numerical_model=None,
            settings=settings,
        )
    except ValueError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({"satellites": results, "warnings": warnings})


@mcp.tool()
def orbit_propagate_monte_carlo_proximity(
    norad_cat_ids: int | str | list[int] | list[str],
    duration_seconds: float | None = None,
    end_time: str | None = None,
    step_seconds: float = 1200.0,
    samples: int = 200,
    uncertainty: dict[str, Any] | None = None,
    include_satellite_ephemeris: bool = False,
    epoch: str = ">now-10",
) -> str:
    """
    Run Monte Carlo propagation for multiple satellites and compute pairwise distances.

    Inputs:
      - norad_cat_ids: list of NORAD catalog IDs (>= 2).
      - duration_seconds or end_time: horizon (defaults to 6h if both omitted).
      - step_seconds: timestep (default 20 minutes).
      - samples: Monte Carlo samples (subject to global MC caps).
      - uncertainty: optional MC uncertainty model (same shape as orbit_propagate_monte_carlo).
      - include_satellite_ephemeris: if false (default), omit full ephemeris per satellite to keep response small.
      - epoch: Space-Track epoch filter (default ">now-10" = last 10 days). Use ">now-30" if some objects lack recent TLEs.

    Output:
      {
        "satellites": [minimal: norad_cat_id, object_name; or full summary if include_satellite_ephemeris],
        "pairs": [
          {
            "pair": [norad_i, norad_j],
            "distance_summary": [
              {
                "time": ISO8601,
                "mean_distance_km": ...,
                "p50_distance_km": ...,
                "p90_distance_km": ...,
                "p95_distance_km": ...,
                "p99_distance_km": ...
              },
              ...
            ]
          },
          ...
        ],
        "warnings": [...],
      }
    """
    settings = _get_settings()
    client = _get_client()

    # Normalize: accept int, str, or list (Inspector may send single value)
    if isinstance(norad_cat_ids, (int, str)):
        ids = [int(norad_cat_ids)]
    else:
        ids = [int(x) for x in norad_cat_ids]
    if len(ids) < 2:
        return json.dumps({"error": "norad_cat_ids must contain at least two NORAD catalog IDs"})

    # Default horizon: 6h at 20m steps, matching spacetrack_project_positions
    if duration_seconds is None and end_time is None:
        duration_seconds = 6 * 3600.0

    # Fetch TLE text for all satellites
    try:
        _, _, body, _ = client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates={"norad_cat_id": ids, "decay_date": "null-val", "epoch": epoch},
            format="tle",
            stream=False,
        )
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": getattr(e, "retry_after_seconds", 0)})

    blocks = parse_tle_blocks(body)
    # Deduplicate by NORAD: keep first occurrence only (prevents duplicate trajectories)
    satellites_in: list[dict[str, Any]] = []
    seen_norads: set[int] = set()
    for line0, line1, line2 in blocks:
        norad = int(line1[2:7]) if len(line1) >= 7 else 0
        if norad in ids and norad not in seen_norads:
            seen_norads.add(norad)
            satellites_in.append(
                {
                    "object_name": line0[:24].strip() if line0 else f"NORAD {norad}",
                    "norad_cat_id": norad,
                    "tle_line1": line1,
                    "tle_line2": line2,
                }
            )

    # Warn when Space-Track didn't return TLEs for all requested IDs (e.g. strict epoch excludes stale objects)
    missing_ids = sorted(set(ids) - {s["norad_cat_id"] for s in satellites_in})
    if missing_ids:
        warnings_pre: list[str] = [
            f"Space-Track returned no TLE for NORAD ID(s) {missing_ids} (epoch={epoch}). "
            "Try epoch=\">now-30\" for objects with less frequent TLE updates."
        ]
    else:
        warnings_pre = []

    if len(satellites_in) < 2:
        return json.dumps({
            "error": "No TLE data returned from Space-Track for at least two of the requested NORAD IDs",
            "norad_cat_ids_requested": ids,
            "parsed_tle_count": len(satellites_in),
            "tle_response_raw": body[:5000] if body else "(empty)",
        })

    end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00")) if end_time else None

    # Use default uncertainty so MC produces real dispersion (otherwise p50=p90=p95=p99)
    uncertainty_resolved = uncertainty or {
        "state_sigma": {"pos_km": [0.2, 0.2, 0.2], "vel_km_s": [0.0002, 0.0002, 0.0002]},
    }
    try:
        results, warnings = _orbit_propagate_monte_carlo(
            satellites=satellites_in,
            start_time=None,
            end_time=end_dt,
            duration_seconds=duration_seconds,
            step_seconds=step_seconds,
            frames_out=["ECI"],
            propagator="sgp4",
            numerical_model=None,
            samples=samples,
            seed=None,
            uncertainty=uncertainty_resolved,
            outputs="samples",
            settings=settings,
        )
    except ValueError as e:
        return json.dumps({"error": str(e)})

    # Build pairwise distance statistics from sample_ephemerides
    if not results:
        return json.dumps({"error": "No Monte Carlo results returned"})

    # Use dict keyed by NORAD to prevent any index mix-up between ephemerides
    sat_by_norad: dict[int, list[list[dict]]] = {}
    for sat in results:
        norad = sat.get("norad_cat_id")
        sample_ephem = sat.get("sample_ephemerides")
        if not sample_ephem:
            return json.dumps(
                {
                    "error": "sample_ephemerides not available; ensure outputs='samples' is supported for this call",
                }
            )
        if norad in sat_by_norad:
            warnings_pre.append(f"Duplicate NORAD {norad} in results; using first occurrence")
            continue
        sat_by_norad[norad] = sample_ephem

    first_sat = results[0]
    summary = first_sat.get("summary_ephemeris") or []
    times = [row["time"] for row in summary]
    norads_with_ephem = sorted(sat_by_norad.keys())

    import math
    import numpy as np

    pairs_output: list[dict[str, Any]] = []
    n_sats = len(norads_with_ephem)
    for i in range(n_sats):
        norad_i = norads_with_ephem[i]
        samples_i = sat_by_norad[norad_i]
        for j in range(i + 1, n_sats):
            norad_j = norads_with_ephem[j]
            samples_j = sat_by_norad[norad_j]
            pair_entry: dict[str, Any] = {
                "pair": [norad_i, norad_j],
                "distance_summary": [],
            }
            n_times = len(times)
            n_samples = min(len(samples_i), len(samples_j))
            # Collect all distances [sample][timestep] for min and interpolation
            dist_grid: list[list[float]] = []
            for t_idx in range(n_times):
                dists: list[float] = []
                for s_idx in range(n_samples):
                    pos_i = samples_i[s_idx][t_idx]["position_km"]
                    pos_j = samples_j[s_idx][t_idx]["position_km"]
                    dx = pos_i[0] - pos_j[0]
                    dy = pos_i[1] - pos_j[1]
                    dz = pos_i[2] - pos_j[2]
                    d = math.sqrt(dx * dx + dy * dy + dz * dz)
                    dists.append(d)
                dist_grid.append(dists)
                if not dists:
                    continue
                arr = np.array(dists)
                mean_d = float(arr.mean())
                p50 = float(np.percentile(arr, 50))
                p90 = float(np.percentile(arr, 90))
                p95 = float(np.percentile(arr, 95))
                p99 = float(np.percentile(arr, 99))
                pair_entry["distance_summary"].append(
                    {
                        "time": times[t_idx],
                        "mean_distance_km": round(mean_d, 6),
                        "p50_distance_km": round(p50, 6),
                        "p90_distance_km": round(p90, 6),
                        "p95_distance_km": round(p95, 6),
                        "p99_distance_km": round(p99, 6),
                    }
                )

            # Min sampled distance and its time
            min_d = float("inf")
            min_s_idx = min_t_idx = -1
            for t_idx, row in enumerate(dist_grid):
                for s_idx, d in enumerate(row):
                    if d < min_d:
                        min_d, min_s_idx, min_t_idx = d, s_idx, t_idx
            if min_t_idx >= 0 and min_s_idx >= 0:
                pair_entry["min_sampled_distance_km"] = round(min_d, 6)
                pair_entry["min_sampled_distance_time"] = times[min_t_idx]
                # Parabolic interpolation around min for estimated tighter minimum
                if min_t_idx > 0 and min_t_idx < n_times - 1:
                    d_prev = dist_grid[min_t_idx - 1][min_s_idx]
                    d_curr = dist_grid[min_t_idx][min_s_idx]
                    d_next = dist_grid[min_t_idx + 1][min_s_idx]
                    # y = a*t^2 + b*t + c through (-1,d_prev), (0,d_curr), (1,d_next)
                    # c = d_curr, a+b = d_next-d_curr, a-b = d_prev-d_curr
                    a = 0.5 * (d_prev + d_next - 2 * d_curr)
                    b = 0.5 * (d_next - d_prev)
                    if abs(a) > 1e-12:
                        t_vert = -b / (2 * a)
                        t_vert = max(-1.0, min(1.0, t_vert))
                        d_est = d_curr + a * (t_vert**2) + b * t_vert
                        pair_entry["min_estimated_km"] = round(float(d_est), 6)
                        pair_entry["min_estimated_note"] = "parabolic fit around min timestep"
                    else:
                        pair_entry["min_estimated_km"] = round(min_d, 6)
                        pair_entry["min_estimated_note"] = "linear; using sampled min"
                else:
                    pair_entry["min_estimated_km"] = round(min_d, 6)
                    pair_entry["min_estimated_note"] = "boundary; no interpolation"
            pairs_output.append(pair_entry)

    warnings_final = warnings_pre + (warnings or [])

    # By default omit full ephemeris to keep response small; always include per-sat metadata for debuggability
    if include_satellite_ephemeris:
        satellites_out = results
    else:
        satellites_out = []
        for s in results:
            meta = s.get("metadata") or {}
            mc = meta.get("mc_model") or {}
            satellites_out.append({
                "norad_cat_id": s.get("norad_cat_id"),
                "object_name": s.get("object_name", ""),
                "samples": s.get("samples"),
                "tle_epoch": s.get("tle_epoch"),
                "propagation_frame": meta.get("propagation_frame"),
                "perturbation_sigmas_used": meta.get("perturbation_sigmas_used"),
                "sgp4_version": mc.get("sgp4_version"),
            })

    return json.dumps(
        {
            "satellites": satellites_out,
            "pairs": pairs_output,
            "warnings": warnings_final,
        }
    )


@mcp.tool()
def orbit_fit_state_from_points(
    positions: list[dict[str, Any]],
    fit_model: str = "two_body",
    output_epoch: str | None = None,
    estimate_covariance: bool = False,
) -> str:
    """
    Phase 2: From 3+ state vectors (time, position_km, velocity_km_s, frame), estimate
    a single state and optional covariance. output_epoch: ISO8601 (default: last time).
    """
    out_epoch = datetime.fromisoformat(output_epoch.replace("Z", "+00:00")) if output_epoch else None
    try:
        out = fit_state_from_points(
            positions=positions,
            fit_model=fit_model,
            output_epoch=out_epoch,
            estimate_covariance=estimate_covariance,
        )
    except ValueError as e:
        return json.dumps({"error": str(e)})
    return json.dumps(out)


@mcp.tool()
def eph_read(
    file_path: str,
    max_records: int = 500,
    stride: int = 1,
    assume_unix_time: bool = True,
) -> str:
    """
    Read a .eph (Special Perturbations ephemeris) file and return header plus state vectors.

    Use for local .eph files (e.g. from generate_eph.py or STK exports). Returns:
    header (norad_id, inclination, epoch_ms, etc.), records (time_ms, time_iso, position_km, velocity_km_s).
    Coordinates are ECI (km). Polynomial coefficients are parsed but not returned.
    max_records limits output size; stride=N returns every Nth record. assume_unix_time: if True,
    time_iso assumes time_ms is milliseconds since Unix epoch.
    """
    try:
        header, records = parse_eph_file(file_path)
    except FileNotFoundError as e:
        return json.dumps({"error": str(e)})
    except ValueError as e:
        return json.dumps({"error": str(e)})

    total_records = len(records)
    # Subsample if needed
    if stride > 1:
        records = records[::stride]
    if len(records) > max_records:
        step = max(1, len(records) // max_records)
        records = records[::step][:max_records]

    out_records = []
    for r in records:
        out_records.append({
            "time_ms": r.time_ms,
            "time_iso": time_ms_to_iso8601(r.time_ms, assume_unix=assume_unix_time),
            "position_km": list(r.position_km),
            "velocity_km_s": list(r.velocity_km_s),
        })

    return json.dumps({
        "header": {
            "norad_id": header.norad_id,
            "bstar": header.bstar,
            "ref_radius_km": header.ref_radius_km,
            "epoch_ms": header.epoch_ms,
            "inclination_deg": header.inclination_deg,
            "sp_type": header.sp_type,
        },
        "records": out_records,
        "total_records_parsed": total_records,
    })


@mcp.tool()
def eph_to_orbit_state(
    file_path: str,
    record_index: int = 0,
    frame: str = "ECI",
    assume_unix_time: bool = True,
) -> str:
    """
    Extract one state from a .eph file for use with orbit_propagate.

    Returns a satellite dict with state: {epoch, position_km, velocity_km_s, frame}
    ready to pass to orbit_propagate(satellites=[...], ...). Use record_index to pick
    which record (0 = first). Frame is typically ECI for .eph data.
    """
    try:
        header, records = parse_eph_file(file_path)
    except FileNotFoundError as e:
        return json.dumps({"error": str(e)})
    except ValueError as e:
        return json.dumps({"error": str(e)})

    if not records:
        return json.dumps({"error": ".eph file has no records"})
    idx = min(max(0, record_index), len(records) - 1)
    rec = records[idx]
    state = eph_to_orbit_propagate_state(rec, frame=frame, time_base_unix=assume_unix_time)

    return json.dumps({
        "satellite": {
            "norad_cat_id": header.norad_id,
            "object_name": f"NORAD {header.norad_id} (from .eph)",
            "state": state,
        },
        "record_index": idx,
        "note": "Pass satellite to orbit_propagate to propagate from this state.",
    })


def _to_prd_output(
    out: SatelliteAnalyzeOutput,
    include_evidence: bool,
    include_timeseries_summary: bool,
    include_raw_tles: bool,
) -> dict[str, Any]:
    """Convert internal output to PRD schema."""
    of = out.orbital_features
    snap = of.snapshots[0] if of and of.snapshots else None
    alt = {"mean": of.mean_altitude_km, "min": of.mean_altitude_km - 10, "max": of.mean_altitude_km + 10} if of else {}
    ecc = {"mean": of.mean_eccentricity, "max": of.mean_eccentricity * 1.2} if of else {}
    period = {"mean": snap.period_minutes} if snap else {}
    orbit_regime = {
        "regime": of.regime if of else "UNKNOWN",
        "altitude_km": alt,
        "inclination_deg": of.mean_inclination_deg if of else None,
        "eccentricity": ecc,
        "period_min": period,
    } if of else {}

    maneuvers_list = []
    if out.maneuvers and include_evidence:
        for m in out.maneuvers.events:
            ev = m.evidence if isinstance(m.evidence, list) and m.evidence else []
            if not ev and (m.delta_semimajor_axis_km is not None or m.delta_a_km is not None):
                ev = [{"feature": "delta_a_km", "value": m.delta_a_km or m.delta_semimajor_axis_km, "units": "km"}]
            maneuvers_list.append({
                "start_utc": m.start_utc or m.epoch_utc,
                "end_utc": m.end_utc,
                "type": m.maneuver_type or "along-track",
                "delta_a_km": m.delta_a_km or m.delta_semimajor_axis_km,
                "delta_v_est_mps": getattr(m, "delta_v_est_mps", None),
                "confidence": m.confidence,
                "evidence": ev,
            })

    sso_out = {}
    if out.sso and include_evidence:
        sso_out = {
            "is_sso": out.sso.is_sso,
            "ltan_hours": out.sso.ltan_hours if hasattr(out.sso, "ltan_hours") and out.sso.ltan_hours is not None else (out.sso.ltan_deg / 15.0 if out.sso.ltan_deg is not None else None),
            "raan_precession_deg_day": getattr(out.sso, "raan_precession_deg_day", None),
            "expected_sso_deg_day": getattr(out.sso, "expected_sso_deg_day", None),
            "delta_deg_day": getattr(out.sso, "delta_deg_day", None),
            "confidence": out.sso.confidence,
            "evidence": out.sso.evidence,
        }

    geo_out = {}
    if out.geo and include_evidence:
        geo_out = {
            "is_geo_like": out.geo.is_geo,
            "longitude_deg": out.geo.mean_longitude_deg,
            "drift_rate_deg_per_day": out.geo.drift_rate_deg_per_day,
            "stationkeeping_box_deg": list(out.geo.stationkeeping_box_deg) if out.geo.stationkeeping_box_deg else None,
            "confidence": 0.8 if out.geo.is_geo else 0.0,
            "evidence": out.geo.evidence,
        }

    revisit_out = {}
    if out.revisit and include_evidence:
        roi_passes = []
        for r in out.revisit.roi_passes:
            roi_passes.append({"roi": "ROI", "passes": r.count, "first_pass_utc": r.first_pass_utc})
        cov_band = {}
        if of and of.coverage_latitude_band_deg:
            cov_band = {"min": of.coverage_latitude_band_deg[0], "max": of.coverage_latitude_band_deg[1]}
        repeat_days = out.revisit.repeat_cycle_days
        revisit_out = {
            "ground_track_repeat_days": repeat_days if repeat_days and repeat_days >= 0.5 else None,
            "repeat_cycle_days_deprecated": repeat_days,
            "coverage_latitude_band": cov_band,
            "roi_passes": roi_passes,
            "confidence": 0.6 if repeat_days and repeat_days >= 0.5 else 0.0,
            "evidence": out.revisit.evidence,
        }

    prox_out = {}
    if out.proximity and include_evidence:
        signals = []
        for a in out.proximity.approaches:
            signals.append({
                "target_norad_id": a.other_norad,
                "min_range_km": a.min_range_km,
                "tca_utc": a.time_utc,
                "repeated_close_approaches": a.repeated_approaches,
                "confidence": 0.6,
                "evidence": [{"feature": "min_range_km", "value": a.min_range_km}],
            })
        prox_out = {
            "status": out.proximity.status,
            "reason": out.proximity.reason,
            "candidates_considered": out.proximity.candidates_considered,
            "signals": signals,
        }

    mission_prim = None
    mission_alts = []
    mission_ev = []
    mission_caveats = []
    if out.mission_scoring and out.mission_scoring.primary and include_evidence:
        p = out.mission_scoring.primary
        conf = p.confidence
        mission_prim = {"label": p.mission_type.replace("_", " ").title(), "confidence": conf}
        for a in (out.mission_scoring.alternatives or [])[:3]:
            mission_alts.append({"label": a.mission_type.replace("_", " ").title(), "confidence": a.confidence})
        mission_ev = [{"name": e, "value": None, "weight": 0.2} for e in p.evidence[:5]]
        mission_caveats = ["Inferences based on public orbital elements (TLE)."]

    summary_para = out.summary.get("one_paragraph", "") if out.summary else ""
    summary_bullets = out.summary.get("bullets", []) if out.summary else []
    summary_caveats = out.summary.get("caveats", []) if out.summary else []
    if mission_caveats:
        summary_caveats = mission_caveats + summary_caveats

    dq_score = 0.0
    if out.section_status:
        confs = [s.get("confidence", 0) for s in out.section_status.values() if s.get("valid")]
        dq_score = sum(confs) / len(confs) if confs else 0.0

    result: dict[str, Any] = {
        "norad_id": out.norad_cat_id,
        "metadata": {
            "name": out.object_name or f"NORAD {out.norad_cat_id}",
            "object_type": "UNKNOWN",
            "country": "UNKNOWN",
            "launch_date": None,
            "source": "space-track",
            "analysis_version": "v2",
        },
        "analysis_window": {
            "start_utc": out.epoch_window[0] if out.epoch_window else None,
            "end_utc": out.epoch_window[1] if out.epoch_window else None,
            "tle_count": out.tle_count,
        },
        "data_quality": {
            "score": round(dq_score, 3),
            "ok": len(out.warnings) == 0,
            "warnings": out.warnings,
            "notes": [],
            "section_status": out.section_status,
            "tracking_quality": out.credibility.tracking_quality if out.credibility else None,
            "interpretation_reliability": out.credibility.interpretation_reliability if out.credibility else None,
            "credibility_evidence": out.credibility.evidence if out.credibility else [],
            "credibility_alternatives": out.credibility.alternative_explanations if out.credibility else [],
        },
        "orbit_regime": orbit_regime,
        "derived_signals": {
            "sun_synchronous": sso_out,
            "maneuvers": {
                "events": maneuvers_list,
                "noise_model": out.maneuvers.noise_model if out.maneuvers else {},
            },
            "geo_behavior": geo_out,
            "revisit": revisit_out,
            "proximity_ops": prox_out,
            "constellation": {"cluster_id": None, "confidence": 0, "evidence": []},
        },
        "mission_inference": {
            "primary": mission_prim,
            "alternatives": mission_alts,
            "evidence": mission_ev,
            "caveats": summary_caveats,
        },
        "summary": {
            "one_paragraph": summary_para,
            "bullets": summary_bullets,
        },
    }
    if include_raw_tles and out.tle_count:
        result["raw_tles"] = []  # Would need to pass blocks; omit for now
    return result


def _run_satellite_analysis(
    norad_cat_id: int,
    epoch_start: str | None = None,
    epoch_end: str | None = None,
    use_cache: bool = True,
    include_proximity: bool = False,
    range_threshold_km: float | None = None,
    roi_lat: float | None = None,
    roi_lon: float | None = None,
    roi_radius_deg: float = 5.0,
) -> SatelliteAnalyzeOutput:
    """Run full satellite analysis pipeline."""
    from .geo import compute_geo_behavior
    from .mission_scoring import compute_mission_scoring
    from .orbital_features import extract_orbital_features
    from .proximity import compute_proximity
    from .revisit import compute_revisit
    from .sso import detect_sso
    from .summary_gen import generate_summary
    from .tle_history import fetch_tle_history

    client = _get_client()
    range_km = range_threshold_km if range_threshold_km is not None else 100.0

    blocks, warnings = fetch_tle_history(
        client,
        norad_cat_id,
        epoch_start=epoch_start,
        epoch_end=epoch_end,
        use_cache=use_cache,
        ack_heavy_query=True,
    )

    object_name: str | None = None
    if blocks:
        object_name = (blocks[0][0][:24].strip() or f"NORAD {norad_cat_id}")

    epoch_window: tuple[str, str] | None = None
    if blocks:
        from .orbit_engine import _tle_epoch_iso as _parse_tle_epoch

        first_epoch = _parse_tle_epoch(blocks[0][1])
        last_epoch = _parse_tle_epoch(blocks[-1][1])
        if first_epoch and last_epoch:
            epoch_window = (first_epoch, last_epoch)

    orbital_features_dict = None
    maneuvers_dict = None
    sso_dict = None
    geo_dict = None
    revisit_dict = None
    proximity_dict = None
    mission_scoring_dict = None
    credibility_result = None

    if blocks:
        orbital_features_dict = extract_orbital_features(blocks)
        snapshots = orbital_features_dict.get("snapshots", [])
        from .maneuvers_v3 import detect_maneuvers_v3
        from .orbit_dynamics_interpreter import compute_tle_credibility, fit_expected_orbit_evolution

        evolution = fit_expected_orbit_evolution(snapshots)
        credibility_result = compute_tle_credibility(snapshots, evolution)
        maneuvers_dict = detect_maneuvers_v3(snapshots)
        sso_dict = detect_sso(snapshots)
        geo_dict = (
            compute_geo_behavior(blocks, norad_cat_id)
            if orbital_features_dict.get("regime") == "GEO"
            else None
        )
        revisit_dict = compute_revisit(
            blocks,
            roi_lat=roi_lat,
            roi_lon=roi_lon,
            roi_radius_deg=roi_radius_deg,
        )
        mission_scoring_dict = compute_mission_scoring(
            orbital_features_dict,
            sso_dict,
            geo_dict,
            interpretation_reliability=credibility_result.interpretation_reliability if credibility_result else 1.0,
        )

        if include_proximity:
            proximity_dict = compute_proximity(
                client,
                blocks,
                norad_cat_id,
                range_threshold_km=range_km,
            )

    # PRD FR1: Build section_status for each derived signal
    section_status: dict[str, dict[str, Any]] = {
        "orbit_regime": {"valid": False, "confidence": 0, "warnings": []},
        "sun_synchronous": {"valid": False, "confidence": 0, "warnings": []},
        "maneuvers": {"valid": False, "confidence": 0, "warnings": []},
        "revisit": {"valid": False, "confidence": 0, "warnings": []},
        "proximity_ops": {"valid": False, "confidence": 0, "warnings": []},
        "constellation": {"valid": False, "confidence": 0, "warnings": []},
        "mission_inference": {"valid": False, "confidence": 0, "warnings": []},
    }
    if blocks:
        section_status["orbit_regime"] = {
            "valid": bool(orbital_features_dict),
            "confidence": 0.9 if orbital_features_dict else 0.0,
            "warnings": [],
        }
        section_status["sun_synchronous"] = {
            "valid": bool(sso_dict),
            "confidence": (sso_dict.get("confidence", 0) or 0.5) if sso_dict else 0.0,
            "warnings": ["LTAN estimated from TLE; sensitive to epoch/window"] if sso_dict else [],
        }
        section_status["maneuvers"] = {
            "valid": True,
            "confidence": 0.6,
            "warnings": ["Conservative thresholding applied; small burns may be missed"],
        }
        revisit_status = revisit_dict.get("ground_track_repeat_status", "") if revisit_dict else ""
        section_status["revisit"] = {
            "valid": revisit_status == "computed",
            "confidence": 0.6 if revisit_status == "computed" else 0.0,
            "warnings": ["Ground-track repeat not computed" if revisit_status != "computed" else ""] if revisit_status else ["No TLE data"],
        }
        prox_status = (proximity_dict or {}).get("status", "skipped")
        section_status["proximity_ops"] = {
            "valid": prox_status == "performed" and len((proximity_dict or {}).get("approaches", [])) > 0,
            "confidence": 0.5 if prox_status == "performed" else 0.0,
            "warnings": [(proximity_dict or {}).get("reason", "No candidates")] if prox_status != "performed" else [],
        }
        section_status["constellation"] = {
            "valid": False,
            "confidence": 0.0,
            "warnings": ["No clustering model configured"],
        }
        section_status["mission_inference"] = {
            "valid": bool(mission_scoring_dict and mission_scoring_dict.get("primary")),
            "confidence": (mission_scoring_dict or {}).get("primary", {}).get("confidence", 0) if mission_scoring_dict else 0.0,
            "warnings": [],
        }

    summary_dict = generate_summary(
        norad_cat_id,
        object_name,
        orbital_features_dict,
        maneuvers_dict,
        sso_dict,
        geo_dict,
        revisit_dict,
        proximity_dict,
        mission_scoring_dict,
        section_status=section_status,
    )

    def _to_orbital_features(d: dict | None) -> OrbitalFeatures | None:
        if not d:
            return None
        return OrbitalFeatures(
            regime=d["regime"],
            mean_altitude_km=d["mean_altitude_km"],
            mean_inclination_deg=d["mean_inclination_deg"],
            mean_eccentricity=d["mean_eccentricity"],
            coverage_latitude_band_deg=tuple(d["coverage_latitude_band_deg"]),
            snapshots=[TleSnapshot(**s) for s in d.get("snapshots", [])],
        )

    def _to_maneuvers_result(d: dict | None) -> ManeuversResult | None:
        if not d:
            return None
        events_raw = d.get("events", [])
        events = []
        for e in events_raw:
            ev = dict(e)
            ev.setdefault("epoch_utc", ev.get("start_utc"))
            ev.setdefault("delta_semimajor_axis_km", ev.get("delta_a_km"))
            events.append(ManeuverEvent(**ev))
        return ManeuversResult(
            events=events,
            total_count=len(events),
            noise_model=d.get("noise_model", {}),
        )

    def _to_sso_result(d: dict | None) -> SsoResult | None:
        if not d:
            return None
        ltan_h = d.get("ltan_hours")
        ltan_d = d.get("ltan_deg") or (ltan_h * 15.0 if ltan_h is not None else None)
        return SsoResult(
            is_sso=d["is_sso"],
            confidence=d["confidence"],
            ltan_deg=ltan_d,
            ltan_hours=ltan_h,
            ltan_method=d.get("ltan_method"),
            raan_precession_deg_day=d.get("raan_precession_deg_day"),
            expected_sso_deg_day=d.get("expected_sso_deg_day"),
            delta_deg_day=d.get("delta_deg_day"),
            j2_precession_rate_deg_per_day=d.get("j2_precession_rate_deg_per_day"),
            sun_sync_rate_deg_per_day=d["sun_sync_rate_deg_per_day"],
            evidence=d.get("evidence", []),
        )

    def _to_geo_result(d: dict | None) -> GeoResult | None:
        if not d:
            return None
        return GeoResult(
            is_geo=d["is_geo"],
            mean_longitude_deg=d.get("mean_longitude_deg"),
            drift_rate_deg_per_day=d.get("drift_rate_deg_per_day"),
            stationkeeping_box_deg=tuple(d["stationkeeping_box_deg"]) if d.get("stationkeeping_box_deg") else None,
            longitude_time_series=d.get("longitude_time_series", []),
            evidence=d.get("evidence", []),
        )

    def _to_revisit_result(d: dict | None) -> RevisitResult | None:
        if not d:
            return None
        return RevisitResult(
            repeat_cycle_days=d.get("repeat_cycle_days"),
            ground_track_repeat_status=d.get("ground_track_repeat_status"),
            roi_passes=[RoiPass(**p) for p in d.get("roi_passes", [])],
            total_roi_passes=d.get("total_roi_passes", 0),
            evidence=d.get("evidence", []),
        )

    def _to_proximity_result(d: dict | None) -> ProximityResult | None:
        if not d:
            return None
        return ProximityResult(
            status=d.get("status", "performed"),
            reason=d.get("reason"),
            approaches=[ProximityApproach(**a) for a in d.get("approaches", [])],
            candidates_considered=d.get("candidates_considered", 0),
            range_threshold_km=d.get("range_threshold_km", 100),
            evidence=d.get("evidence", []),
        )

    def _to_mission_scoring_result(d: dict | None) -> MissionScoringResult | None:
        if not d:
            return None
        prim = d.get("primary")
        return MissionScoringResult(
            primary=MissionScore(**prim) if prim else None,
            alternatives=[MissionScore(**a) for a in d.get("alternatives", [])],
            all_scores=[MissionScore(**s) for s in d.get("all_scores", [])],
        )

    credibility_schema = CredibilityResultSchema(
        tracking_quality=credibility_result.tracking_quality,
        interpretation_reliability=credibility_result.interpretation_reliability,
        evidence=credibility_result.evidence,
        alternative_explanations=credibility_result.alternative_explanations,
    ) if credibility_result else None

    return SatelliteAnalyzeOutput(
        norad_cat_id=norad_cat_id,
        object_name=object_name,
        tle_count=len(blocks),
        epoch_window=epoch_window,
        orbital_features=_to_orbital_features(orbital_features_dict),
        maneuvers=_to_maneuvers_result(maneuvers_dict),
        sso=_to_sso_result(sso_dict),
        geo=_to_geo_result(geo_dict),
        revisit=_to_revisit_result(revisit_dict),
        proximity=_to_proximity_result(proximity_dict),
        mission_scoring=_to_mission_scoring_result(mission_scoring_dict),
        credibility=credibility_schema,
        section_status=section_status,
        summary=summary_dict,
        warnings=warnings,
    )


@mcp.tool()
def satellite_analyze(
    norad_id: int | list[int],
    time_window_days: int = 90,
    propagation_step_minutes: int = 10,
    include_proximity_analysis: bool = True,
    proximity_max_candidates: int = 200,
    proximity_analysis_days: int = 14,
    proximity_step_minutes: int = 5,
    proximity_range_threshold_km: float = 50.0,
    regions_of_interest: list[dict[str, Any]] | None = None,
    include_evidence: bool = True,
    include_timeseries_summary: bool = True,
    include_raw_tles: bool = False,
    norad_cat_id: int | list[int] | None = None,
) -> str:
    """
    Analyze one or more satellites from their TLE history. Returns evidence-based assessment of orbit regime,
    behavioral signals (maneuvers, drift, stationkeeping, revisit), mission classification with
    confidence, and grounded natural-language summary.

    Inputs (PRD-aligned):
      - norad_id: NORAD catalog ID(s) — single int or list of ints (required)
      - time_window_days: TLE history window (default 90)
      - propagation_step_minutes: step for propagation (default 10)
      - include_proximity_analysis: run proximity heuristic (default true)
      - proximity_max_candidates: max neighbors to check (default 200)
      - proximity_analysis_days: days to propagate for proximity (default 14)
      - proximity_step_minutes: propagation step for proximity (default 5)
      - proximity_range_threshold_km: close-approach threshold km (default 50)
      - regions_of_interest: [{"name": str, "lat": float, "lon": float, "radius_km": float}]
      - include_evidence: include evidence lists (default true)
      - include_timeseries_summary: include timeseries summaries (default true)
      - include_raw_tles: include raw TLE strings (default false)

    Returns JSON: metadata, analysis_window, data_quality, orbit_regime, derived_signals
    (maneuvers, sun_synchronous, geo_behavior, revisit, proximity_ops), mission_inference,
    summary (one_paragraph, bullets). Single ID returns one object; multiple IDs return an array.
    """
    raw = norad_id if norad_cat_id is None else norad_cat_id
    if isinstance(raw, (int, str)):
        ids = [int(raw)]
    else:
        ids = [int(x) for x in raw]
    ids = list(dict.fromkeys(ids))
    if not ids:
        return json.dumps({"error": "norad_id must be one or more NORAD catalog IDs"})

    epoch_start = f">now-{time_window_days}"
    rois = regions_of_interest if isinstance(regions_of_interest, list) and regions_of_interest else []
    roi = rois[0] if rois and isinstance(rois[0], dict) else {}
    roi_lat = roi.get("lat") if isinstance(roi.get("lat"), (int, float)) else None
    roi_lon = roi.get("lon") if isinstance(roi.get("lon"), (int, float)) else None
    radius_km = roi.get("radius_km", 300)
    roi_radius_deg = (float(radius_km) / 111.0) if isinstance(radius_km, (int, float)) else 5.0

    results = []
    errors = []
    start = time.monotonic()
    for norad in ids:
        try:
            out = _run_satellite_analysis(
                norad_cat_id=norad,
                epoch_start=epoch_start,
                epoch_end=None,
                use_cache=True,
                include_proximity=include_proximity_analysis,
                range_threshold_km=proximity_range_threshold_km,
                roi_lat=roi_lat,
                roi_lon=roi_lon,
                roi_radius_deg=roi_radius_deg,
            )
            prd_out = _to_prd_output(out, include_evidence, include_timeseries_summary, include_raw_tles)
            results.append(prd_out)
        except SpaceTrackAuthError as e:
            return json.dumps({"error": "Authentication failed", "detail": str(e)})
        except SpaceTrackRateLimitError as e:
            return json.dumps({
                "error": str(e),
                "retry_after_seconds": getattr(e, "retry_after_seconds", 0),
            })
        except Exception as e:
            logger.exception("satellite_analyze failed for NORAD %s", norad)
            errors.append({"norad_id": norad, "error": str(e)})

    latency_ms = (time.monotonic() - start) * 1000
    _structured_log("satellite_analyze", latency_ms=latency_ms)

    if not results:
        return json.dumps({"error": "All analyses failed", "details": errors})

    if errors:
        return json.dumps(
            {"results": results, "errors": errors},
            indent=2,
            default=str,
        )
    return json.dumps(
        results[0] if len(results) == 1 else results,
        indent=2,
        default=str,
    )


# ----- TLE Analysis (PRD §5.2) -----


@mcp.tool()
def tle_history(norad_id: int, time_window_days: int = 90) -> str:
    """
    Return normalized historical TLE data for a satellite. Fetches from Space-Track gp_history with caching.
    """
    client = _get_client()
    blocks, warnings = fetch_tle_history(
        client, norad_id, epoch_start=f">now-{time_window_days}", use_cache=True, ack_heavy_query=True
    )
    out = []
    for line0, line1, line2 in blocks:
        out.append({"line0": line0.strip(), "line1": line1, "line2": line2})
    return json.dumps({"norad_id": norad_id, "tles": out, "count": len(out), "warnings": warnings})


@mcp.tool()
def tle_quality(norad_id: int, time_window_days: int = 90) -> str:
    """
    Analyze catalog quality and tracking reliability: epoch gaps, fit stability,
    element noise, update cadence. Helps distinguish maneuvers from catalog artifacts.
    """
    client = _get_client()
    blocks, warnings = fetch_tle_history(
        client, norad_id, epoch_start=f">now-{time_window_days}", use_cache=True, ack_heavy_query=True
    )
    if not blocks:
        return json.dumps({"norad_id": norad_id, "error": "No TLE history", "warnings": warnings})
    q = compute_tle_quality(blocks)
    q["norad_id"] = norad_id
    return json.dumps(q)


@mcp.tool()
def tle_residuals(norad_id: int, time_window_days: int = 90) -> str:
    """
    Compute element change residuals and stability metrics. Distinguish real maneuvers from catalog noise.
    Returns deltas, residuals vs median, and outlier counts.
    """
    client = _get_client()
    blocks, warnings = fetch_tle_history(
        client, norad_id, epoch_start=f">now-{time_window_days}", use_cache=True, ack_heavy_query=True
    )
    if not blocks:
        return json.dumps({"norad_id": norad_id, "error": "No TLE history", "warnings": warnings})
    r = compute_tle_residuals(blocks)
    r["norad_id"] = norad_id
    return json.dumps(r)


@mcp.tool()
def tle_credibility(norad_id: int, time_window_days: int = 90) -> str:
    """
    PRD v2: Evaluate TLE credibility. Returns tracking_quality (high/medium/low),
    interpretation_reliability (0-1), evidence, alternative explanations.
    Mission inference must weight by this.
    """
    try:
        client = _get_client()
        blocks, warnings = fetch_tle_history(
            client, norad_id, epoch_start=f">now-{time_window_days}", use_cache=True, ack_heavy_query=True
        )
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})
    except RuntimeError:
        return json.dumps({"error": "Space-Track credentials not configured"})

    if not blocks:
        return json.dumps({"norad_id": norad_id, "error": "No TLE history", "warnings": warnings})

    from .orbit_dynamics_interpreter import compute_tle_credibility, fit_expected_orbit_evolution
    from .orbital_features import extract_orbital_features

    of = extract_orbital_features(blocks)
    snapshots = of.get("snapshots", [])
    evolution = fit_expected_orbit_evolution(snapshots)
    cred = compute_tle_credibility(snapshots, evolution)
    return json.dumps({
        "norad_id": norad_id,
        "tracking_quality": cred.tracking_quality,
        "interpretation_reliability": cred.interpretation_reliability,
        "evidence": cred.evidence,
        "alternative_explanations": cred.alternative_explanations,
        "warnings": warnings,
    })


# ----- Maneuver Detection (PRD §5.3) -----


@mcp.tool()
def maneuver_detect(norad_id: int, time_window_days: int = 90) -> str:
    """
    Detect candidate maneuvers from orbital element changes (Δn, Δa, Δi, Δe, ΔΩ).
    Returns time, magnitude estimate, type classification, confidence, alternative explanations.
    """
    client = _get_client()
    blocks, warnings = fetch_tle_history(
        client, norad_id, epoch_start=f">now-{time_window_days}", use_cache=True, ack_heavy_query=True
    )
    if not blocks:
        return json.dumps({"norad_id": norad_id, "error": "No TLE history", "warnings": warnings})
    from .orbital_features import extract_orbital_features
    from .maneuvers_v3 import detect_maneuvers_v3

    of = extract_orbital_features(blocks)
    man = detect_maneuvers_v3(of.get("snapshots", []))
    out = {"norad_id": norad_id, "maneuvers": man, "warnings": warnings}
    return json.dumps(out, default=str)


@mcp.tool()
def maneuver_classify(
    delta_n_rev_per_day: float,
    delta_semimajor_axis_km: float,
    delta_inclination_deg: float,
    delta_eccentricity: float,
) -> str:
    """
    Characterize maneuver type from element changes: impulsive burn, drag change,
    stationkeeping, reboost, phasing, orbit transfer.
    """
    types_found = []
    if abs(delta_n_rev_per_day) > 1e-3 and abs(delta_semimajor_axis_km) > 1:
        if abs(delta_inclination_deg) < 0.1:
            types_found.append({"type": "reboost_or_phasing", "confidence": 0.7, "explanation": "Δn/Δa dominant, Δi small"})
        else:
            types_found.append({"type": "orbit_transfer", "confidence": 0.6, "explanation": "Both Δn and Δi significant"})
    if abs(delta_inclination_deg) > 0.5 and abs(delta_n_rev_per_day) < 1e-4:
        types_found.append({"type": "plane_change", "confidence": 0.8, "explanation": "Δi dominant, minimal Δn"})
    if abs(delta_eccentricity) > 0.01:
        types_found.append({"type": "eccentricity_trim", "confidence": 0.5, "explanation": "Δe significant"})
    if abs(delta_n_rev_per_day) < 5e-5 and abs(delta_semimajor_axis_km) < 0.2:
        types_found.append({"type": "catalog_noise", "confidence": 0.6, "explanation": "Changes within typical noise"})
    if not types_found:
        types_found.append({"type": "unknown", "confidence": 0.3, "explanation": "Insufficient signal"})
    return json.dumps({"classification": types_found})


# ----- RPO / Proximity (PRD §5.4) -----


@mcp.tool()
def rpo_scan(norad_id: int, range_threshold_km: float = 50.0) -> str:
    """
    Search for nearby objects in similar orbital regime. Returns candidates with min range.
    """
    out = _run_satellite_analysis(
        norad_cat_id=norad_id,
        epoch_start=">now-14",
        use_cache=True,
        include_proximity=True,
        range_threshold_km=range_threshold_km,
    )
    if out.proximity:
        approaches = [{"other_norad": a.other_norad, "min_range_km": a.min_range_km, "tca_utc": a.time_utc, "repeated": a.repeated_approaches} for a in out.proximity.approaches]
        return json.dumps({"norad_id": norad_id, "approaches": approaches})
    return json.dumps({"norad_id": norad_id, "approaches": []})


@mcp.tool()
def rpo_timeline(
    norad_id_a: int,
    norad_id_b: int,
    duration_hours: float = 168,
    step_minutes: int = 5,
) -> str:
    """
    For two objects: compute minimum distances over time, closing vs separating behavior, repeated encounters.
    """
    result = orbit_propagate_monte_carlo_proximity(
        norad_cat_ids=[norad_id_a, norad_id_b],
        duration_seconds=duration_hours * 3600,
        step_seconds=step_minutes * 60,
    )
    data = json.loads(result)
    if "error" in data:
        return result
    pairs = data.get("pairs", [])
    pair = pairs[0] if pairs else {}
    return json.dumps({
        "norad_a": norad_id_a,
        "norad_b": norad_id_b,
        "distance_summary": pair.get("distance_summary", []),
        "min_sampled_distance_km": pair.get("min_sampled_distance_km"),
        "min_sampled_distance_time": pair.get("min_sampled_distance_time"),
    })


@mcp.tool()
def rpo_assessment(
    norad_id_a: int,
    norad_id_b: int,
    min_range_km: float,
) -> str:
    """
    Return competing hypotheses for close approach: coincidence, constellation neighbor,
    inspection behavior, rendezvous.
    """
    hypotheses = []
    if min_range_km > 10:
        hypotheses.append({"hypothesis": "coincidence", "confidence": 0.5, "reason": "Distance > 10 km; likely incidental"})
    elif min_range_km > 1:
        hypotheses.append({"hypothesis": "constellation_neighbor", "confidence": 0.4, "reason": "1–10 km typical for LEO constellations"})
        hypotheses.append({"hypothesis": "inspection", "confidence": 0.3, "reason": "Close approach; could be inspection"})
    else:
        hypotheses.append({"hypothesis": "rendezvous_or_docking", "confidence": 0.5, "reason": "Sub-kilometer range"})
        hypotheses.append({"hypothesis": "inspection", "confidence": 0.4, "reason": "Very close approach"})
    return json.dumps({"norad_a": norad_id_a, "norad_b": norad_id_b, "min_range_km": min_range_km, "hypotheses": hypotheses})


# ----- Orbit Behavior (PRD §5.5) -----


@mcp.tool()
def orbit_regime(norad_id: int, time_window_days: int = 90) -> str:
    """Classify orbit regime: VLEO, LEO, MEO, GEO, HEO, Molniya, SSO."""
    client = _get_client()
    blocks, _ = fetch_tle_history(client, norad_id, epoch_start=f">now-{time_window_days}", use_cache=True, ack_heavy_query=True)
    if not blocks:
        return json.dumps({"norad_id": norad_id, "error": "No TLE history"})
    from .orbital_features import extract_orbital_features
    from .sso import detect_sso

    of = extract_orbital_features(blocks)
    sso = detect_sso(of.get("snapshots", []))
    regime = of.get("regime", "unknown")
    if sso.get("is_sso"):
        regime = f"{regime}+SSO"
    return json.dumps({"norad_id": norad_id, "regime": regime, "mean_altitude_km": of.get("mean_altitude_km"), "mean_inclination_deg": of.get("mean_inclination_deg")})


@mcp.tool()
def orbit_revisit(
    norad_id: int,
    roi_lat: float | None = None,
    roi_lon: float | None = None,
    roi_radius_km: float = 300,
) -> str:
    """Compute ground track repeat cycle, coverage latitude band, region pass frequency."""
    roi_radius_deg = roi_radius_km / 111.0
    out = _run_satellite_analysis(
        norad_cat_id=norad_id,
        epoch_start=">now-30",
        use_cache=True,
        include_proximity=False,
        roi_lat=roi_lat,
        roi_lon=roi_lon,
        roi_radius_deg=roi_radius_deg,
    )
    if out.revisit:
        r = out.revisit
        return json.dumps({
            "norad_id": norad_id,
            "repeat_cycle_days": r.repeat_cycle_days,
            "roi_passes": [{"count": p.count, "first_pass_utc": p.first_pass_utc} for p in r.roi_passes],
            "evidence": r.evidence,
        })
    return json.dumps({"norad_id": norad_id, "repeat_cycle_days": None})


@mcp.tool()
def orbit_geo_behavior(norad_id: int, time_window_days: int = 90) -> str:
    """For GEO satellites: longitude, drift rate, stationkeeping box, relocation detection."""
    out = _run_satellite_analysis(
        norad_cat_id=norad_id,
        epoch_start=f">now-{time_window_days}",
        use_cache=True,
        include_proximity=False,
    )
    if out.geo:
        g = out.geo
        return json.dumps({
            "norad_id": norad_id,
            "is_geo": g.is_geo,
            "mean_longitude_deg": g.mean_longitude_deg,
            "drift_rate_deg_per_day": g.drift_rate_deg_per_day,
            "stationkeeping_box_deg": list(g.stationkeeping_box_deg) if g.stationkeeping_box_deg else None,
            "evidence": g.evidence,
        })
    return json.dumps({"norad_id": norad_id, "is_geo": False})


# ----- Geographic Behavior (PRD §5.8) -----


@mcp.tool()
def geo_groundtrack(
    norad_id: int,
    duration_hours: float = 24,
    step_minutes: int = 5,
) -> str:
    """Generate ground track path (lat/lon over time)."""
    client = _get_client()
    _, _, body, _ = client.query(
        controller="basicspacedata",
        class_name="gp",
        predicates={"norad_cat_id": norad_id, "decay_date": "null-val", "epoch": ">now-10"},
        format="tle",
        stream=False,
    )
    blocks = parse_tle_blocks(body)
    if not blocks:
        return json.dumps({"norad_id": norad_id, "error": "No TLE"})
    line0, line1, line2 = blocks[0]
    from datetime import timedelta
    from .frames import teme_to_ecef, ecef_to_lla
    from .orbit_engine import _sgp4_ephemeris

    try:
        s = line1[17:32].strip()
        parts = s.split(".")
        yy, doy = int(parts[0][:2]), int(parts[0][2:5])
        frac = float("0." + parts[1]) if len(parts) > 1 else 0.0
        year = 2000 + yy if yy < 57 else 1900 + yy
        base = datetime(year, 1, 1, tzinfo=timezone.utc)
        start = base + timedelta(days=doy - 1, seconds=frac * 86400)
    except (ValueError, IndexError):
        start = datetime.now(timezone.utc)

    n_steps = int(duration_hours * 60 / step_minutes)
    times = [start + timedelta(minutes=step_minutes * i) for i in range(n_steps)]
    positions, _ = _sgp4_ephemeris(line1, line2, times)
    track = []
    for i, t in enumerate(times):
        r_ecef, _ = teme_to_ecef(t, positions[i], None)
        lat, lon, alt = ecef_to_lla(r_ecef)
        track.append({"time": t.isoformat().replace("+00:00", "Z"), "lat_deg": round(lat, 5), "lon_deg": round(lon, 5), "alt_km": round(alt, 2)})
    return json.dumps({"norad_id": norad_id, "ground_track": track})


@mcp.tool()
def geo_overflight(
    norad_id: int,
    lat_deg: float,
    lon_deg: float,
    radius_deg: float = 2.0,
    duration_hours: float = 168,
    step_minutes: int = 2,
) -> str:
    """Return passes over a geographic region (lat, lon, radius_deg)."""
    from .revisit import compute_revisit

    blocks, _ = fetch_tle_history(_get_client(), norad_id, epoch_start=">now-14", use_cache=True, ack_heavy_query=True)
    if not blocks:
        return json.dumps({"norad_id": norad_id, "passes": [], "error": "No TLE"})
    rev = compute_revisit(blocks, roi_lat=lat_deg, roi_lon=lon_deg, roi_radius_deg=radius_deg)
    passes = [{"count": p.get("count", 1), "first_pass_utc": p.get("first_pass_utc")} for p in rev.get("roi_passes", [])]
    return json.dumps({"norad_id": norad_id, "roi": {"lat": lat_deg, "lon": lon_deg, "radius_deg": radius_deg}, "passes": passes})


@mcp.tool()
def geo_localtime(norad_id: int, duration_revs: int = 5, step_per_rev: int = 36) -> str:
    """Compute local solar time behavior (LTAN-like for SSO)."""
    blocks, _ = fetch_tle_history(_get_client(), norad_id, epoch_start=">now-14", use_cache=True, ack_heavy_query=True)
    if not blocks:
        return json.dumps({"norad_id": norad_id, "error": "No TLE"})
    from .sso import detect_sso
    from .orbital_features import extract_orbital_features

    of = extract_orbital_features(blocks)
    sso = detect_sso(of.get("snapshots", []))
    ltan = sso.get("ltan_deg")
    if ltan is not None:
        ltan_hours = ltan / 15.0
        return json.dumps({"norad_id": norad_id, "ltan_deg": ltan, "ltan_hours": round(ltan_hours, 2), "is_sso": sso.get("is_sso", False), "evidence": sso.get("evidence", [])})
    return json.dumps({"norad_id": norad_id, "ltan_deg": None, "is_sso": False})


# ----- Relationship Analysis (PRD §5.6) -----


@mcp.tool()
def catalog_neighbors(norad_id: int, inc_tol_deg: float = 2.0, mm_tol: float = 0.3) -> str:
    """Find objects with similar orbital parameters (inclination, mean motion)."""
    try:
        neighbors = _catalog_neighbors(_get_client(), norad_id, inc_tol_deg=inc_tol_deg, mm_tol=mm_tol)
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})
    except RuntimeError:
        return json.dumps({"error": "Space-Track credentials not configured"})
    return json.dumps({"norad_id": norad_id, "neighbors": neighbors})


@mcp.tool()
def catalog_cluster_tool(regime: str = "LEO", inc_bin_deg: float = 2.0, mm_bin: float = 0.2) -> str:
    """Cluster satellites into planes or constellations by inclination/mean motion bins."""
    try:
        clusters = catalog_cluster(_get_client(), regime=regime, inc_bin_deg=inc_bin_deg, mm_bin=mm_bin)
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})
    except RuntimeError:
        return json.dumps({"error": "Space-Track credentials not configured"})
    return json.dumps({"regime": regime, "clusters": clusters})


@mcp.tool()
def constellation_detect(norad_id: int) -> str:
    """
    PRD v2: Detect if object is part of a constellation. Uses DBSCAN on RAAN;
    candidate selection |Δinc|<0.2°, |Δa|<10 km, |Δe|<0.001.
    """
    try:
        from .constellation import detect_constellation

        out = detect_constellation(_get_client(), norad_id)
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})
    except RuntimeError:
        return json.dumps({"error": "Space-Track credentials not configured"})
    return json.dumps(out)


@mcp.tool()
def catalog_family_tool(norad_id: int, inc_tol_deg: float = 1.0, mm_tol: float = 0.1) -> str:
    """Identify possible fragmentation family: objects with very similar orbit."""
    try:
        family = catalog_family(_get_client(), norad_id, inc_tol_deg=inc_tol_deg, mm_tol=mm_tol)
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})
    except RuntimeError:
        return json.dumps({"error": "Space-Track credentials not configured"})
    return json.dumps({"norad_id": norad_id, "family": family})


# ----- Event Investigation (PRD §5.7) -----


@mcp.tool()
def event_breakup_suspect_tool(norad_id: int, inc_tol_deg: float = 0.5, mm_tol: float = 0.05) -> str:
    """Detect likely fragmentation events: multiple objects with similar orbit."""
    try:
        out = event_breakup_suspect(_get_client(), norad_id, inc_tol_deg=inc_tol_deg, mm_tol=mm_tol)
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})
    except RuntimeError:
        return json.dumps({"error": "Space-Track credentials not configured"})
    return json.dumps(out)


@mcp.tool()
def event_decay_analysis_tool(norad_id: int, time_window_days: int = 90) -> str:
    """Assess atmospheric drag decay and predict reentry trend from B* and altitude."""
    try:
        blocks, _ = fetch_tle_history(_get_client(), norad_id, epoch_start=f">now-{time_window_days}", use_cache=True, ack_heavy_query=True)
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})
    except RuntimeError:
        return json.dumps({"error": "Space-Track credentials not configured"})
    out = event_decay_analysis(blocks, norad_id)
    return json.dumps(out)


@mcp.tool()
def event_track_gap_tool(norad_id: int, time_window_days: int = 90) -> str:
    """Explain tracking disappearance: gap between last TLE and now."""
    try:
        blocks, _ = fetch_tle_history(_get_client(), norad_id, epoch_start=f">now-{time_window_days}", use_cache=True, ack_heavy_query=True)
    except SpaceTrackAuthError as e:
        return json.dumps({"error": "Authentication failed", "detail": str(e)})
    except SpaceTrackRateLimitError as e:
        return json.dumps({"error": str(e), "retry_after_seconds": e.retry_after_seconds})
    except RuntimeError:
        return json.dumps({"error": "Space-Track credentials not configured"})
    out = event_track_gap(blocks, norad_id)
    return json.dumps(out)


# ----- Case Management (PRD §5.9) -----


@mcp.tool()
def case_create(title: str, description: str = "") -> str:
    """
    Create a new investigation case. Returns case_id for use with case_add_object, case_add_note, etc.

    Cases support persistent investigations: objects, notes, hypotheses, timeline, and evidence artifacts.
    """
    store = get_case_store()
    case_id = store.create_case(title=title, description=description)
    return json.dumps({"case_id": case_id, "title": title, "message": "Case created"})


@mcp.tool()
def case_list() -> str:
    """List all investigation cases (id, title, description, created_at, updated_at)."""
    store = get_case_store()
    cases = store.list_cases()
    return json.dumps({"cases": cases})


@mcp.tool()
def case_add_object(case_id: str, norad_cat_id: int, object_name: str | None = None) -> str:
    """Add a satellite (by NORAD ID) to an investigation case."""
    store = get_case_store()
    ok = store.add_object(case_id, norad_cat_id, object_name)
    if not ok:
        return json.dumps({"error": f"Case {case_id} not found"})
    return json.dumps({"case_id": case_id, "norad_cat_id": norad_cat_id, "message": "Object added"})


@mcp.tool()
def case_add_note(case_id: str, content: str, source: str = "agent") -> str:
    """Add an analyst or agent note to a case. source: 'agent' | 'analyst'."""
    store = get_case_store()
    ok = store.add_note(case_id, content, source)
    if not ok:
        return json.dumps({"error": f"Case {case_id} not found"})
    return json.dumps({"case_id": case_id, "message": "Note added"})


@mcp.tool()
def case_hypothesis(
    case_id: str,
    hypothesis: str,
    expected_observables: list[str] | None = None,
    confidence: float = 0.0,
) -> str:
    """Add a hypothesis and expected observable behaviors to a case."""
    store = get_case_store()
    ok = store.add_hypothesis(case_id, hypothesis, expected_observables or [], confidence)
    if not ok:
        return json.dumps({"error": f"Case {case_id} not found"})
    return json.dumps({"case_id": case_id, "message": "Hypothesis added"})


@mcp.tool()
def case_timeline(case_id: str, merge_analysis: bool = True) -> str:
    """
    Return merged timeline for a case: TLE updates, maneuvers, proximity events, analyst notes.

    If merge_analysis=True (default), fetches TLE history and maneuver detection for case objects
    and merges with stored events and notes. Requires Space-Track credentials.
    """
    store = get_case_store()
    case = store.get_case(case_id)
    if not case:
        return json.dumps({"error": f"Case {case_id} not found"})

    events: list[dict[str, Any]] = []

    _now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    # Stored notes as events
    for n in case.notes:
        events.append({
            "event_type": "note",
            "time_utc": n.created_at or _now,
            "summary": n.content[:200] + ("..." if len(n.content) > 200 else ""),
            "source": n.source,
        })

    # Stored hypotheses
    for h in case.hypotheses:
        events.append({
            "event_type": "hypothesis",
            "time_utc": h.created_at or _now,
            "summary": h.hypothesis[:200] + ("..." if len(h.hypothesis) > 200 else ""),
            "confidence": h.confidence,
        })

    if merge_analysis and case.objects:
        try:
            client = _get_client()
            from .tle_history import fetch_tle_history
            from .orbital_features import extract_orbital_features
            from .maneuvers_v3 import detect_maneuvers_v3

            for obj in case.objects:
                blocks, _ = fetch_tle_history(client, obj.norad_cat_id, use_cache=True, ack_heavy_query=True)
                if blocks:
                    of = extract_orbital_features(blocks)
                    snapshots = of.get("snapshots", [])
                    for s in snapshots:
                        events.append({
                            "event_type": "tle_update",
                            "time_utc": s.get("epoch_utc", ""),
                            "summary": f"TLE update NORAD {obj.norad_cat_id}: a={s.get('semimajor_axis_km', 0):.1f} km",
                            "norad_cat_id": obj.norad_cat_id,
                        })
                    man = detect_maneuvers_v3(snapshots)
                    for m in man.get("events", []):
                        ev_list = m.get("evidence", [])
                        ev_str = ", ".join(
                            f"{x.get('feature','')}={x.get('value','')}" if isinstance(x, dict) else str(x)
                            for x in ev_list
                        ) if ev_list else str(m.get("type", "unknown"))
                        events.append({
                            "event_type": "maneuver",
                            "time_utc": m.get("start_utc") or m.get("epoch_utc", ""),
                            "summary": f"Maneuver NORAD {obj.norad_cat_id}: {ev_str}",
                            "norad_cat_id": obj.norad_cat_id,
                            "confidence": m.get("confidence"),
                        })
        except RuntimeError:
            pass  # No client; skip merge

    # Sort by time
    def sort_key(e: dict) -> str:
        return e.get("time_utc", "")

    events.sort(key=sort_key)

    return json.dumps({
        "case_id": case_id,
        "title": case.title,
        "events": events,
        "object_count": len(case.objects),
        "note_count": len(case.notes),
        "hypothesis_count": len(case.hypotheses),
    })


@mcp.tool()
def case_export(case_id: str, format: str = "markdown") -> str:
    """
    Export investigation report. format: 'markdown' | 'json'.

    Markdown: human-readable report with metadata, objects, notes, hypotheses, timeline.
    JSON: full structured export.
    """
    store = get_case_store()
    case = store.get_case(case_id)
    if not case:
        return json.dumps({"error": f"Case {case_id} not found"})

    if format == "json":
        out = {
            "case_id": case.case_id,
            "title": case.title,
            "description": case.description,
            "created_at": case.created_at,
            "updated_at": case.updated_at,
            "objects": [{"norad_cat_id": o.norad_cat_id, "object_name": o.object_name, "added_at": o.added_at} for o in case.objects],
            "notes": [{"content": n.content, "source": n.source, "created_at": n.created_at} for n in case.notes],
            "hypotheses": [
                {"hypothesis": h.hypothesis, "expected_observables": h.expected_observables, "confidence": h.confidence, "created_at": h.created_at}
                for h in case.hypotheses
            ],
            "evidence_artifacts": case.evidence_artifacts,
        }
        return json.dumps(out, indent=2, default=str)

    # Markdown
    lines = [
        f"# Investigation Case: {case.title}",
        f"**ID:** {case.case_id}",
        f"**Created:** {case.created_at}",
        f"**Updated:** {case.updated_at}",
        "",
        case.description or "",
        "",
        "## Objects",
    ]
    for o in case.objects:
        lines.append(f"- NORAD {o.norad_cat_id}" + (f" ({o.object_name})" if o.object_name else ""))
    lines.extend(["", "## Notes"])
    for n in case.notes:
        lines.append(f"- [{n.source}] {n.created_at or 'N/A'}")
        lines.append(f"  {n.content}")
    lines.extend(["", "## Hypotheses"])
    for h in case.hypotheses:
        lines.append(f"- **{h.hypothesis}** (confidence: {h.confidence})")
        for obs in h.expected_observables:
            lines.append(f"  - Expected: {obs}")
    if case.evidence_artifacts:
        lines.extend(["", "## Evidence Artifacts"])
        for a in case.evidence_artifacts:
            lines.append(f"- {a.get('artifact_type', 'unknown')}")
    return "\n".join(lines)


def main() -> None:
    global _settings, _client, _cache, _limiter
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )
    _settings = Settings()
    _limiter = RateLimiter()
    if _settings.identity and _settings.password:
        _client = SpaceTrackClient(_settings, _limiter)
        _cache = ModeldefCache(_settings)
    else:
        _client = None
        _cache = None
        logger.warning("SPACE_TRACK_IDENTITY and SPACE_TRACK_PASSWORD not set; tool calls will return an error until configured")

    host = os.environ.get("MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("MCP_PORT", "8000"))
    path = os.environ.get("MCP_PATH", "/mcp")

    mcp.run(
        transport="streamable-http",
        host=host,
        port=port,
        path=path,
    )


if __name__ == "__main__":
    main()
