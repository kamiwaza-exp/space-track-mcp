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
from .propagation import parse_tle_blocks, positions_over_time_from_tle
from .rate_limiter import RateLimiter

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
    step_seconds: float = 60.0,
    frames_out: list[str] | None = None,
    propagator: str = "sgp4",
    numerical_model: dict[str, Any] | None = None,
    samples: int = 200,
    seed: int | None = None,
    uncertainty: dict[str, Any] | None = None,
    outputs: str = "summary",
) -> str:
    """
    Run Monte Carlo propagation: N samples with perturbed initial conditions, return
    mean + percentile radii (p50/p90/p95/p99) per timestep. uncertainty: state_sigma:
    {pos_km: [sx,sy,sz], vel_km_s: [svx,svy,svz]} or state_covariance: 6x6 matrix.
    outputs: "summary" (default) or "samples" (include up to 50 sample trajectories).
    """
    settings = _get_settings()
    frames_out = frames_out or ["ECI"]
    start_dt = datetime.fromisoformat(start_time.replace("Z", "+00:00")) if start_time else None
    end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00")) if end_time else None
    if end_dt is None and duration_seconds is None:
        return json.dumps({"error": "Specify either end_time or duration_seconds"})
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
    norad_cat_ids: list[int] | list[str],
    duration_seconds: float | None = None,
    end_time: str | None = None,
    step_seconds: float = 1200.0,
    samples: int = 200,
    uncertainty: dict[str, Any] | None = None,
) -> str:
    """
    Run Monte Carlo propagation for multiple satellites and compute pairwise distances.

    Inputs:
      - norad_cat_ids: list of NORAD catalog IDs (>= 2).
      - duration_seconds or end_time: horizon (defaults to 6h if both omitted).
      - step_seconds: timestep (default 20 minutes).
      - samples: Monte Carlo samples (subject to global MC caps).
      - uncertainty: optional MC uncertainty model (same shape as orbit_propagate_monte_carlo).

    Output:
      {
        "satellites": [Monte Carlo summary per satellite],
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

    # Normalize NORAD IDs to ints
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
    if len(satellites_in) < 2:
        return json.dumps(
            {"error": "No TLE data returned from Space-Track for at least two of the requested NORAD IDs"}
        )

    end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00")) if end_time else None

    # Use only TEME (ECI) frame for distance computations to keep payload small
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
            uncertainty=uncertainty or {},
            outputs="samples",
            settings=settings,
        )
    except ValueError as e:
        return json.dumps({"error": str(e)})

    # Build pairwise distance statistics from sample_ephemerides
    if not results:
        return json.dumps({"error": "No Monte Carlo results returned"})

    # Assume all satellites share the same time grid
    first_sat = results[0]
    summary = first_sat.get("summary_ephemeris") or []
    times = [row["time"] for row in summary]

    sat_samples: list[tuple[int, list[list[dict]]]] = []
    for sat in results:
        norad = sat.get("norad_cat_id")
        sample_ephem = sat.get("sample_ephemerides")
        if not sample_ephem:
            return json.dumps(
                {
                    "error": "sample_ephemerides not available; ensure outputs='samples' is supported for this call",
                }
            )
        sat_samples.append((norad, sample_ephem))

    import math
    import numpy as np

    pairs_output: list[dict[str, Any]] = []
    n_sats = len(sat_samples)
    for i in range(n_sats):
        norad_i, samples_i = sat_samples[i]
        for j in range(i + 1, n_sats):
            norad_j, samples_j = sat_samples[j]
            pair_entry: dict[str, Any] = {
                "pair": [norad_i, norad_j],
                "distance_summary": [],
            }
            n_times = len(times)
            # Use min # of stored samples across both sats (sample_ephemerides is capped internally)
            n_samples = min(len(samples_i), len(samples_j))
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
            pairs_output.append(pair_entry)

    return json.dumps(
        {
            "satellites": results,
            "pairs": pairs_output,
            "warnings": warnings,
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
