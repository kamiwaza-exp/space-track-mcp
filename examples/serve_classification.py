#!/usr/bin/env python3
"""
Serve the satellite classification visualization dashboard.

Runs a local HTTP server that:
  - Serves satellite-classification-viz.html at /
  - Exposes /api/analyze/<norad_id> to run satellite_analyze (requires Space-Track credentials)

Usage:
  cd examples && python serve_classification.py
  # or: uv run python serve_classification.py (from repo root)
  
Then open http://127.0.0.1:8765 in a browser.
"""

import json
import logging
import os
import sys
from pathlib import Path

# Add project root so we can import space_track_mcp
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

EXAMPLES_DIR = Path(__file__).resolve().parent
HTML_FILE = EXAMPLES_DIR / "satellite-classification-viz.html"
PORT = int(os.environ.get("CLASSIFICATION_PORT", "8765"))


def run_analysis(norad_id: int) -> dict:
    """Run satellite_analyze and return PRD output. Initializes server state if needed."""
    from space_track_mcp.config import Settings
    from space_track_mcp.client import SpaceTrackClient, SpaceTrackAuthError, SpaceTrackRateLimitError
    from space_track_mcp.modeldef_cache import ModeldefCache
    from space_track_mcp.rate_limiter import RateLimiter
    import space_track_mcp.server as server_module

    # Initialize server globals if not already done
    if server_module._settings is None:
        server_module._settings = Settings()
        server_module._limiter = RateLimiter()
        if server_module._settings.identity and server_module._settings.password:
            server_module._client = SpaceTrackClient(
                server_module._settings, server_module._limiter
            )
            server_module._cache = ModeldefCache(server_module._settings)
        else:
            server_module._client = None
            server_module._cache = None

    if server_module._client is None:
        return {"error": "Space-Track credentials not configured. Set SPACE_TRACK_IDENTITY and SPACE_TRACK_PASSWORD."}

    try:
        out = server_module._run_satellite_analysis(
            norad_cat_id=norad_id,
            epoch_start=">now-90",
            epoch_end=None,
            use_cache=True,
            include_proximity=True,
            range_threshold_km=50.0,
            roi_lat=None,
            roi_lon=None,
            roi_radius_deg=5.0,
        )
        return server_module._to_prd_output(out, include_evidence=True, include_timeseries_summary=True, include_raw_tles=False)
    except SpaceTrackAuthError as e:
        return {"error": f"Authentication failed: {e}"}
    except SpaceTrackRateLimitError as e:
        return {"error": str(e), "retry_after_seconds": getattr(e, "retry_after_seconds", 0)}
    except Exception as e:
        logger.exception("Analysis failed")
        return {"error": str(e)}


def run_projection(
    norad_ids: list[int],
    duration_hours: float = 6.0,
    step_minutes: int = 20,
    samples: int = 200,
) -> dict:
    """Run Monte Carlo position projection for one or more satellites."""
    from space_track_mcp.config import Settings
    from space_track_mcp.client import SpaceTrackClient, SpaceTrackAuthError, SpaceTrackRateLimitError
    from space_track_mcp.modeldef_cache import ModeldefCache
    from space_track_mcp.rate_limiter import RateLimiter
    from space_track_mcp.propagation import parse_tle_blocks
    from space_track_mcp.orbit_engine import orbit_propagate_monte_carlo as _orbit_propagate_monte_carlo

    import space_track_mcp.server as server_module

    if server_module._settings is None:
        server_module._settings = Settings()
        server_module._limiter = RateLimiter()
        if server_module._settings.identity and server_module._settings.password:
            server_module._client = SpaceTrackClient(
                server_module._settings, server_module._limiter
            )
            server_module._cache = ModeldefCache(server_module._settings)
        else:
            server_module._client = None
            server_module._cache = None

    if server_module._client is None:
        return {"error": "Space-Track credentials not configured."}

    norad_ids = list(dict.fromkeys(norad_ids))  # dedupe, preserve order
    if not norad_ids:
        return {"error": "At least one NORAD ID required."}

    duration_seconds = duration_hours * 3600.0
    step_seconds = step_minutes * 60.0

    try:
        _, _, body, _ = server_module._client.query(
            controller="basicspacedata",
            class_name="gp",
            predicates={"norad_cat_id": norad_ids, "decay_date": "null-val", "epoch": ">now-10"},
            format="tle",
            stream=False,
        )
    except SpaceTrackAuthError as e:
        return {"error": f"Authentication failed: {e}"}
    except SpaceTrackRateLimitError as e:
        return {"error": str(e), "retry_after_seconds": getattr(e, "retry_after_seconds", 0)}

    blocks = parse_tle_blocks(body)
    norad_set = set(norad_ids)
    satellites_in = []
    for line0, line1, line2 in blocks:
        norad = int(line1[2:7]) if len(line1) >= 7 else 0
        if norad in norad_set:
            satellites_in.append({
                "object_name": (line0[:24].strip() if line0 else f"NORAD {norad}"),
                "norad_cat_id": norad,
                "tle_line1": line1,
                "tle_line2": line2,
            })
            norad_set.discard(norad)
            if not norad_set:
                break

    missing = sorted(norad_set)
    if missing:
        return {"error": f"No TLE data for NORAD(s): {', '.join(map(str, missing))}"}

    uncertainty = {
        "state_sigma": {
            "pos_km": [0.2, 0.2, 0.2],
            "vel_km_s": [0.0002, 0.0002, 0.0002],
        }
    }
    try:
        results, warnings = _orbit_propagate_monte_carlo(
            satellites=satellites_in,
            start_time=None,
            end_time=None,
            duration_seconds=duration_seconds,
            step_seconds=step_seconds,
            frames_out=["ECI", "ECEF", "LLA"],
            propagator="sgp4",
            numerical_model=None,
            samples=samples,
            seed=None,
            uncertainty=uncertainty,
            outputs="summary",
            settings=server_module._settings,
        )
    except ValueError as e:
        return {"error": str(e)}

    return {
        "norad_ids": norad_ids,
        "satellites": results,
        "warnings": warnings or [],
        "duration_hours": duration_hours,
        "step_minutes": step_minutes,
        "samples": samples,
    }


CORS_HEADERS = [
    [b"access-control-allow-origin", b"*"],
    [b"access-control-allow-methods", b"GET, OPTIONS"],
    [b"access-control-allow-headers", b"*"],
]


async def app(scope, receive, send):
    """ASGI app for Starlette."""
    path = scope.get("path", "")
    method = scope.get("method", "GET")

    if method == "OPTIONS":
        await send({"type": "http.response.start", "status": 204, "headers": CORS_HEADERS})
        await send({"type": "http.response.body", "body": b""})
        return

    def json_headers():
        return CORS_HEADERS + [[b"content-type", b"application/json"]]

    def text_headers(ct: str = "text/plain"):
        return CORS_HEADERS + [[b"content-type", ct.encode()]]

    if path.rstrip("/") in ("/api", "/api/health"):
        body = json.dumps({"ok": True, "service": "satellite-classification"}).encode()
        await send({"type": "http.response.start", "status": 200, "headers": json_headers()})
        await send({"type": "http.response.body", "body": body})
        return

    if path == "/" or path == "/index.html":
        if not HTML_FILE.exists():
            await send({"type": "http.response.start", "status": 404, "headers": text_headers()})
            await send({"type": "http.response.body", "body": b"satellite-classification-viz.html not found"})
            return
        html = HTML_FILE.read_text()
        await send({"type": "http.response.start", "status": 200, "headers": text_headers("text/html; charset=utf-8")})
        await send({"type": "http.response.body", "body": html.encode()})
        return

    if path.startswith("/api/analyze/") and method == "GET":
        try:
            norad_id = int(path.split("/")[-1])
        except (ValueError, IndexError):
            await send({"type": "http.response.start", "status": 400, "headers": json_headers()})
            await send({"type": "http.response.body", "body": json.dumps({"error": "Invalid NORAD ID"}).encode()})
            return
        result = run_analysis(norad_id)
        body = json.dumps(result, indent=2, default=str).encode()
        await send({"type": "http.response.start", "status": 200, "headers": json_headers()})
        await send({"type": "http.response.body", "body": body})
        return

    if path in ("/api/project", "/api/project/") and method == "GET":
        from urllib.parse import parse_qs
        qs = parse_qs(scope.get("query_string", b"").decode())
        ids_param = qs.get("norad_ids", qs.get("norad_id", [""]))[0]
        try:
            norad_ids = [int(x.strip()) for x in ids_param.split(",") if x.strip()]
        except ValueError:
            norad_ids = []
        if not norad_ids:
            await send({"type": "http.response.start", "status": 400, "headers": json_headers()})
            await send({"type": "http.response.body", "body": json.dumps({"error": "Provide norad_ids query param (e.g. ?norad_ids=25544,48274)"}).encode()})
            return
        result = run_projection(norad_ids)
        body = json.dumps(result, indent=2, default=str).encode()
        await send({"type": "http.response.start", "status": 200, "headers": json_headers()})
        await send({"type": "http.response.body", "body": body})
        return

    if path.startswith("/api/project/") and method == "GET":
        try:
            norad_id = int(path.split("/")[-1])
        except (ValueError, IndexError):
            norad_id = None
        if norad_id is None:
            await send({"type": "http.response.start", "status": 400, "headers": json_headers()})
            await send({"type": "http.response.body", "body": json.dumps({"error": "Invalid NORAD ID"}).encode()})
            return
        result = run_projection([norad_id])
        body = json.dumps(result, indent=2, default=str).encode()
        await send({"type": "http.response.start", "status": 200, "headers": json_headers()})
        await send({"type": "http.response.body", "body": body})
        return

    await send({"type": "http.response.start", "status": 404, "headers": text_headers()})
    await send({"type": "http.response.body", "body": b"Not found"})


def main():
    import uvicorn
    logger.info("Serving satellite classification dashboard at http://127.0.0.1:%d", PORT)
    logger.info("Open that URL in your browser. If viewing from elsewhere, add ?api=http://127.0.0.1:%d", PORT)
    logger.info("API: GET /api/analyze/<norad_id>  GET /api/project?norad_ids=25544,48274")
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=PORT,
        log_level="warning",
        reload=True,
    )


if __name__ == "__main__":
    main()
