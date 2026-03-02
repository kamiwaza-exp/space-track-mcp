# Space-Track MCP Server

MCP server that wraps the [Space-Track.org](https://www.space-track.org/) REST API. Built with **FastMCP** and **Streamable HTTP** transport. Provides a generic query tool, predicate discovery (modeldef), convenience tools for GP/TLE, SATCAT, and CDM public, with built-in authentication, session handling, and rate limiting per Space-Track guidelines.

## Requirements

- Python 3.10+
- Space-Track account (request at [space-track.org](https://www.space-track.org/auth/create_user))

## Install

```bash
pip install -e .
```

Or with [uv](https://github.com/astral-sh/uv):

```bash
uv pip install -e .
```

## Configuration (environment)

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `SPACE_TRACK_IDENTITY` | Yes* | — | Space-Track username |
| `SPACE_TRACK_PASSWORD` | Yes* | — | Space-Track password |
| `SPACETRACK_USER` | Yes* | — | Alias for identity (PRD) |
| `SPACETRACK_PASS` | Yes* | — | Alias for password (PRD) |

\* Use either `SPACE_TRACK_IDENTITY`/`SPACE_TRACK_PASSWORD` or `SPACETRACK_USER`/`SPACETRACK_PASS`.
| `SPACE_TRACK_BASE_URL` | No | `https://www.space-track.org/` | API base URL |
| `SPACE_TRACK_TIMEOUT_SECONDS` | No | `60` | Request timeout |
| `SPACE_TRACK_USER_AGENT` | No | `space-track-mcp/1.0` | User-Agent header |
| `SPACE_TRACK_ENABLE_CLASS_GUARDRAILS` | No | `true` | Soft guardrails for gp_history, etc. |
| `SPACE_TRACK_MAX_BYTES_PER_RESPONSE` | No | `26214400` (25MB) | Threshold for streaming |
| `SPACE_TRACK_CACHE_TTL_SECONDS` | No | `21600` (6h) | Modeldef cache TTL |
| `SPACE_TRACK_MAX_SATS` | No | `50` | Max satellites per propagation call |
| `SPACE_TRACK_MAX_TIMESTEPS_PER_CALL` | No | `200000` | Max timesteps (e.g. 24h @ 1s = 86400) |
| `SPACE_TRACK_MAX_MC_SAMPLES` | No | `2000` | Max Monte Carlo samples |
| `SPACE_TRACK_MAX_MC_TOTAL_STEPS` | No | `10000000` | Max samples×timesteps×sats |
| `SPACE_TRACK_MAX_TLE_HORIZON_DAYS_WARN` | No | `7` | Warn when TLE propagated beyond this many days |
| `MCP_HOST` | No | `127.0.0.1` | Bind host |
| `MCP_PORT` | No | `8000` | Bind port |
| `MCP_PATH` | No | `/mcp` | Streamable HTTP path |

Credentials and cookies are never logged.

## Run

```bash
export SPACE_TRACK_IDENTITY=your_username
export SPACE_TRACK_PASSWORD=your_password
space-track-mcp
```

Or:

```bash
python -m space_track_mcp.server
```

Server listens at `http://127.0.0.1:8000/mcp` (Streamable HTTP). Use an MCP client that supports Streamable HTTP to connect.

## Rate limiting

- **Hard limits:** 30 requests/minute, 300 requests/hour (token-bucket style).
- **Class guidance:** GP ~1/hour; SATCAT / SATCAT_DEBUT ~1/day after 1700 UTC; gp_history requires narrow filters or explicit `ack_heavy_query=true`.

On limit exceeded the server returns a clear error with `retry_after_seconds`. Use `spacetrack_rate_limit_status` to inspect current state.

## Tools

| Tool | Description |
|------|-------------|
| `spacetrack_query` | Generic query: any controller/class, predicates dict, format (json/tle/csv/...), optional limit/orderby/stream. |
| `spacetrack_get_predicates` | Modeldef for a class: list of predicates (name, type, nullable, default); cached. |
| `spacetrack_gp_latest` | Latest GP elements for NORAD ID(s); format tle/json/csv/kvn/xml. Prefer over legacy TLE classes. |
| `spacetrack_positions_over_time` | **Fetch TLE for given NORAD IDs, propagate with SGP4, return JSON of positions (and velocities) over time.** Input: `norad_cat_ids`, optional `num_points` (default 3), `step_minutes` (default 60). Output: `satellites[]` with `object_name`, `norad_cat_id`, `positions[]` each `{time, position_km, velocity_km_s}` (ECI, km). |
| `spacetrack_satcat_daily` | SATCAT snapshot (best practice: ~1/day). |
| `spacetrack_satcat_debut_since` | SATCAT_DEBUT changes since N days (e.g. DEBUT/>now-1/). |
| `spacetrack_cdm_public_recent` | Public CDMs (e.g. since last 8 hours). |
| `spacetrack_rate_limit_status` | Current limiter state (tokens remaining, next reset). |
| **Orbit projection** | |
| `orbit_propagate` | Deterministic propagation from TLE or state. Inputs: satellites[], end_time or duration_seconds, step_seconds, frames_out (ECI/ECEF/LLA), propagator (sgp4/numerical), numerical_model (gravity, drag). |
| `orbit_propagate_monte_carlo` | N samples with state_sigma or state_covariance; returns mean + p50/p90/p95/p99 radius envelope per timestep. Input: satellites[] with TLE or state. |
| `orbit_propagate_monte_carlo_by_norad` | **Simpler:** pass `norad_cat_ids` (e.g. [25544, 43013]); fetches TLEs, runs MC. Same options as orbit_propagate_monte_carlo. |
| `orbit_propagate_monte_carlo_proximity` | MC for multiple satellites + pairwise distance statistics. Input: norad_cat_ids (≥2). Set `include_satellite_ephemeris=true` for full ephemeris (default: pairs only, smaller output). |
| `spacetrack_project_positions` | One-call: fetch GP/TLE for NORAD ID(s), then propagate (or run MC if monte_carlo.enabled). |
| `orbit_fit_state_from_points` | From 3+ state vectors, estimate state and optional 6×6 covariance (Phase 2). |
| `eph_read` | Parse .eph (Special Perturbations) ephemeris file; header + state vectors. |
| `eph_to_orbit_state` | Extract one state from .eph for `orbit_propagate`. |
| `satellite_analyze` | **NORAD mission & activity inference:** fetches TLE history, derives orbit regime, maneuvers, SSO/GEO behavior, revisit, optional proximity, mission scoring, and grounded summary. |
| **TLE Analysis** | |
| `tle_history` | Normalized historical TLE data for a NORAD ID. |
| `tle_quality` | Catalog quality: epoch gaps, fit stability, element noise, update cadence. |
| `tle_residuals` | Element change residuals; distinguish maneuvers from catalog noise. |
| `tle_credibility` | **PRD v2:** TLE credibility (tracking_quality, interpretation_reliability). |
| **Maneuver** | |
| `maneuver_detect` | Detect candidate maneuvers from orbital element changes. |
| `maneuver_classify` | Classify maneuver type from Δn, Δa, Δi, Δe. |
| **RPO / Proximity** | |
| `rpo_scan` | Search for nearby objects in similar orbital regime. |
| `rpo_timeline` | Pairwise distance over time for two objects. |
| `rpo_assessment` | Hypotheses for close approach (coincidence, constellation, inspection, rendezvous). |
| **Orbit Behavior** | |
| `orbit_regime` | Classify regime: VLEO/LEO/MEO/GEO/HEO+SSO. |
| `orbit_revisit` | Repeat cycle, coverage band, ROI pass frequency. |
| `orbit_geo_behavior` | GEO longitude, drift rate, stationkeeping box. |
| **Geographic** | |
| `geo_groundtrack` | Ground track path (lat/lon over time). |
| `geo_overflight` | Passes over a geographic region. |
| `geo_localtime` | Local solar time (LTAN) for SSO. |
| **Catalog / Relationship** | |
| `catalog_neighbors` | Objects with similar orbital parameters. |
| `catalog_cluster_tool` | Cluster satellites into planes. |
| `catalog_family_tool` | Possible fragmentation family. |
| `constellation_detect` | DBSCAN on RAAN; detect constellation membership. |
| **Event Investigation** | |
| `event_breakup_suspect_tool` | Detect likely fragmentation events. |
| `event_decay_analysis_tool` | Atmospheric drag decay, reentry trend. |
| `event_track_gap_tool` | Explain tracking disappearance. |
| **Case Management** | |
| `case_create` | Create investigation case. |
| `case_list` | List all cases. |
| `case_add_object` | Add satellite to case. |
| `case_add_note` | Add analyst/agent note. |
| `case_hypothesis` | Add hypothesis and expected observables. |
| `case_timeline` | Merged timeline (TLE, maneuvers, notes). |
| `case_export` | Export report (markdown or JSON). |

## Example (GP TLE for ISS)

Equivalent to:

`/basicspacedata/query/class/gp/norad_cat_id/25544/format/tle`

Use the tool:

- **spacetrack_query:** `class_name="gp"`, `predicates={"norad_cat_id": 25544}`, `format="tle"`.
- **spacetrack_gp_latest:** `norad_cat_id=25544`, `format="tle"`.

## Getting coordinates for two satellites over time

Space-Track returns **orbital elements** (TLE/GP), not precomputed positions. To get **coordinates over time** you:

1. **Get two satellites**  
   - Either pick two NORAD IDs (e.g. ISS = `25544`, another = `48274`), or  
   - Use **spacetrack_query**: `class_name="satcat"`, `format="json"`, `limit=2` to get two catalog entries and read their `NORAD_CAT_ID`.

2. **Get their elements**  
   - **spacetrack_gp_latest**: `norad_cat_id=[25544, 48274]`, `format="tle"`  
   - Or **spacetrack_query**: `class_name="gp"`, `predicates={"norad_cat_id": [25544, 48274], "decay_date": "null-val", "epoch": ">now-10"}`, `format="tle"`.

3. **Turn elements into coordinates**  
   Propagate the TLE to the times you care about with **SGP4** (e.g. Python `sgp4`). The MCP does not run propagation; you do that locally or in a script.

**Example script** (uses the same credentials as the MCP, no MCP client needed):

```bash
pip install sgp4
python examples/two_satellites_coordinates.py
# Or with two NORAD IDs:
python examples/two_satellites_coordinates.py 25544 48274
```

The script fetches TLEs from Space-Track and prints ECI position (km) at now, +1 h, +2 h. For lat/lon/alt you’d convert ECI → ECEF → geodetic (e.g. with `sgp4.conveniences` or `pymap3d`).

**Using only the MCP (e.g. in Cursor):**  
Ask the AI to call **spacetrack_gp_latest** with two NORAD IDs and `format="tle"`. You’ll get the TLE text. To get coordinates at specific times, use a local SGP4 step (or the script above) with that TLE.

## Orbit propagation, frames, and Monte Carlo uncertainty

### Frames and conventions

- **TLE/SGP4 frame**: All SGP4 propagation is done in the **TEME** frame (True Equator, Mean Equinox). Anywhere you see:
  - `mean_position_km` / `position_km_ECI` and `mean_velocity_km_s` / `velocity_km_s_ECI`, these are **TEME ECI** vectors in km and km/s.
- **ECEF**:
  - `position_km_ECEF` / `mean_position_km_ECEF` are converted using a **GMST-based Earth rotation**:
    - `earth_rotation_model = "GMST (IAU 1982-style)"`
    - `ecef_frame = "ITRF-like"` (approximate Earth-fixed frame).
- **LLA**:
  - `lat_deg`, `lon_deg`, `alt_km` are geodetic coordinates on **WGS84** (`lla_datum = "WGS84"`).

These conventions are exposed in `metadata` for both deterministic (`orbit_propagate`) and Monte Carlo (`orbit_propagate_monte_carlo`) outputs.

### `spacetrack_project_positions`: defaults and Monte Carlo

`spacetrack_project_positions` is a one-call tool to:

1. Fetch latest GP/TLE from Space-Track for the given `norad_cat_id`(s).
2. Propagate forward using SGP4 + local frame conversions.
3. Return either:
   - A **Monte Carlo summary** (default), or
   - A **deterministic trajectory** (when requested).

**Defaults (when you only pass `norad_cat_id`):**

- Propagation horizon: 6 hours (~19 points, 20-minute step).
- Frames: `frames_out = ["ECI", "ECEF", "LLA"]` (ECEF added when LLA requested).
- **Monte Carlo enabled by default**:
  - `samples = 200`
  - `uncertainty = { state_sigma: { pos_km: [0.2, 0.2, 0.2], vel_km_s: [0.0002, 0.0002, 0.0002] } }`

To **turn off Monte Carlo** and get a single deterministic path, pass:

```json
{
  "norad_cat_id": 25544,
  "monte_carlo": { "enabled": false }
}
```

### How Monte Carlo uncertainty is represented

For each satellite and each time step, `orbit_propagate_monte_carlo` produces a **summary_ephemeris** entry with:

- **Mean state**:
  - `mean_position_km` (TEME ECI, km)
  - `mean_velocity_km_s` (TEME ECI, km/s)
  - Optional `mean_position_km_ECEF` and `lat_deg`, `lon_deg`, `alt_km`.
- **Scalar uncertainty (distance from the mean)**:
  - `p50_radius_km`: 50% of samples lie within this radius of the mean.
  - `p90_radius_km`: 90% of samples lie within this radius.
  - `p95_radius_km`: 95% of samples lie within this radius.
  - `p99_radius_km`: 99% of samples lie within this radius.

These radii give you a **probability envelope** around the mean trajectory: smaller radii = higher confidence; larger radii = more dispersion.

### RTN (radial / along-track / cross-track) decomposition

To make error bars visually meaningful, the Monte Carlo engine also decomposes dispersion in the **RTN** frame at each time:

- `p95_radial_km`:
  - 95th percentile of the absolute **radial** deviation (in/out along the radius from Earth’s center).
- `p95_along_track_km`:
  - 95th percentile of the absolute **along-track** deviation (forward/back along the orbit).
- `p95_cross_track_km`:
  - 95th percentile of the absolute **cross-track** deviation (out of the orbit plane).
- `pos_cov_rtn_km2`:
  - 3×3 covariance matrix of RTN position offsets in km².

## Examples

| Example | Description |
|---------|-------------|
| `examples/satellite-classification-viz.html` | SDA dashboard: NORAD dropdown, Analyze, Monte Carlo Projection. Run `python examples/serve_classification.py`, open http://127.0.0.1:8765 |
| `examples/tri-sat-distances-heatmap.html` | Distance time series chart for multi-satellite Monte Carlo proximity. Load JSON from `orbit_propagate_monte_carlo_proximity`. |
| `examples/readme_eph.md` | .eph file format and MCP tools `eph_read`, `eph_to_orbit_state`. |
| `examples/generate_eph.py` | Generate synthetic .eph files for testing. |

## License

See repository license.
