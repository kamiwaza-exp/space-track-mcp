# Satellite Classification Dashboard

Space Domain Awareness (SDA) visualization for satellite analysis results. Displays orbit regime, maneuvers, SSO/GEO behavior, revisit, proximity ops, and mission inference in an analyst-friendly layout.

## Usage

### Option 1: Run with local server (recommended)

Requires Space-Track credentials. The server runs `satellite_analyze` on demand.

```bash
cd examples
python serve_classification.py
# or from repo root: uv run python examples/serve_classification.py
```

Open http://127.0.0.1:8765 in a browser.

- **Dropdown:** Select a satellite by NORAD ID (ISS, Starlink, Hubble, etc.)
- **Or enter NORAD ID:** Type any NORAD catalog ID in the input field
- **Analyze:** Fetches TLE history, runs analysis, displays results
- **Project (Monte Carlo):** Runs 6h forward propagation with 200 samples; displays altitude vs time with p95 uncertainty band
- **Load analysis:** Load pre-saved `satellite_analyze` output (e.g. from MCP/Cursor)
- **Load projection:** Load projection JSON from `spacetrack_project_positions` or `orbit_propagate_monte_carlo_by_norad`

### Option 2: Load JSON without server

If you run `satellite_analyze` via the MCP (e.g. in Cursor), save the JSON output and use **Load analysis** in the dashboard. For projection data, use **Load projection** with output from `spacetrack_project_positions`. Works without the server or credentials after the data is obtained.

## API

| Endpoint | Description |
|----------|-------------|
| `GET /` | Serves the HTML dashboard |
| `GET /api/analyze/<norad_id>` | Runs `satellite_analyze` for the given NORAD ID |
| `GET /api/project/<norad_id>` | Runs Monte Carlo position projection (6h, 20min step, 200 samples) |

## Environment

- `CLASSIFICATION_PORT` — Port for the dashboard (default: 8765)
- `SPACE_TRACK_IDENTITY` / `SPACE_TRACK_PASSWORD` — Required for live analysis
