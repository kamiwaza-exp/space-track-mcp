# PRD Gap Analysis: Orbital Intelligence MCP

Comparison of current implementation vs. Product Requirements Document (Orbital Intelligence MCP / Space Domain Awareness Investigation System).

## Summary

| Category | Status | Notes |
|----------|--------|-------|
| **Core Architecture** | ✅ Complete | MCP server, Space-Track client, propagation, schemas |
| **satellite.analyze** | ✅ Complete | Full behavioral analysis, PRD-aligned output |
| **TLE Persistence** | ✅ Complete | `tle_history.py` with pickle cache, 24h TTL |
| **Case Management** | ✅ Complete | case_create, add_object, add_note, timeline, hypothesis, export |
| **Granular MCP Tools** | ✅ Complete | tle_history/quality/residuals, maneuver_detect/classify, rpo_scan/timeline/assessment, orbit_*, geo_* |
| **Event Investigation** | ✅ Complete | event_breakup_suspect, event_decay_analysis, event_track_gap |
| **Geographic Tools** | ✅ Complete | geo_groundtrack, geo_overflight, geo_localtime |
| **Relationship Analysis** | ✅ Complete | catalog_neighbors, catalog_cluster_tool, catalog_family_tool |

---

## 1. External Data Source (Space-Track) ✅

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| tle_latest, tle_history | ✅ | `spacetrack_gp_latest`, gp_history via `spacetrack_query`, `fetch_tle_history` |
| satcat, decay, boxscore | ✅ | `spacetrack_query` supports all classes |
| gp / general perturbations | ✅ | `spacetrack_gp_latest`, gp_history |
| SPACETRACK_USER / SPACETRACK_PASS | ✅ | Config accepts as aliases when SPACE_TRACK_* unset |
| Request throttling | ✅ | `RateLimiter` (30/min, 300/hr) |
| Response caching | ✅ | modeldef cache, TLE history pickle cache |
| Automatic retry | ⚠️ | Re-login on 401/403 only; no general retry |
| Local TLE persistence | ✅ | `~/.cache/space-track-mcp/tle_history/*.pkl` |

---

## 2. MCP Tools – Detailed Gap

### 2.1 Satellite Investigation ✅

| Tool | PRD Name | Status | Notes |
|------|----------|--------|-------|
| satellite.analyze | `satellite_analyze` | ✅ | Full output: regime, maneuvers, SSO, GEO, revisit, proximity, mission scoring, summary |

### 2.2 TLE Analysis ✅

| Tool | PRD | Status | Notes |
|------|-----|--------|-------|
| tle.history | `tle_history` | ✅ | Returns normalized TLE data from gp_history |
| tle.quality | `tle_quality` | ✅ | Epoch gaps, fit stability, element noise, update cadence |
| tle.residuals | `tle_residuals` | ✅ | Element change residuals, stability metrics |

### 2.3 Maneuver Detection ✅

| Tool | PRD | Status | Notes |
|------|-----|--------|-------|
| maneuver.detect | `maneuver_detect` | ✅ | Detects from Δn, Δa, Δi, Δe, ΔΩ |
| maneuver.classify | `maneuver_classify` | ✅ | Type classification (reboost, plane_change, eccentricity_trim, catalog_noise) |

### 2.4 Proximity & RPO ✅

| Tool | PRD | Status | Notes |
|------|-----|--------|-------|
| rpo.scan | `rpo_scan` | ✅ | Banded candidate selection, min range |
| rpo.timeline | `rpo_timeline` | ✅ | Pairwise distance over time via Monte Carlo proximity |
| rpo.assessment | `rpo_assessment` | ✅ | Hypotheses: coincidence, constellation neighbor, inspection, rendezvous |

### 2.5 Orbit Behavior ✅

| Tool | PRD | Status | Notes |
|------|-----|--------|-------|
| orbit.regime | `orbit_regime` | ✅ | VLEO/LEO/MEO/GEO/HEO + SSO |
| orbit.revisit | `orbit_revisit` | ✅ | Repeat cycle, ROI passes |
| orbit.geo_behavior | `orbit_geo_behavior` | ✅ | Longitude, drift, stationkeeping box |

### 2.6 Relationship Analysis ✅

| Tool | PRD | Status |
|------|-----|--------|
| catalog.neighbors | `catalog_neighbors` | ✅ |
| catalog.cluster | `catalog_cluster_tool` | ✅ |
| catalog.family | `catalog_family_tool` | ✅ |
| constellation.detect | `constellation_detect` | ✅ |

### 2.7 Event Investigation ✅

| Tool | PRD | Status |
|------|-----|--------|
| event.breakup_suspect | `event_breakup_suspect_tool` | ✅ |
| event.decay_analysis | `event_decay_analysis_tool` | ✅ |
| event.track_gap | `event_track_gap_tool` | ✅ |

### 2.8 Geographic Behavior ✅

| Tool | PRD | Status | Notes |
|------|-----|--------|-------|
| geo.groundtrack | `geo_groundtrack` | ✅ | Lat/lon path over time |
| geo.overflight | `geo_overflight` | ✅ | Passes over ROI |
| geo.localtime | `geo_localtime` | ✅ | LTAN for SSO |

### 2.9 Case Management ✅ (Critical)

| Tool | PRD | Status |
|------|-----|--------|
| case.create | `case_create` | ✅ |
| case.add_object | `case_add_object` | ✅ |
| case.add_note | `case_add_note` | ✅ |
| case.timeline | `case_timeline` | ✅ |
| case.hypothesis | `case_hypothesis` | ✅ |
| case.export | `case_export` | ✅ |
| case.list | — | ✅ |

**Case model:** SQLite-backed (`~/.cache/space-track-mcp/cases.db`). Objects, notes, hypotheses, timeline merge with TLE/maneuver data.

---

## 3. Orbital Feature Extraction ✅

`orbital_features.py`: altitude, inclination, eccentricity, period, RAAN, semi-major axis, B*, coverage band. Used in `satellite_analyze`.

---

## 4. Mission Inference Engine ✅

`mission_scoring.py`: Transparent weighted scoring, labels (Earth observation, GEO comms, LEO constellation, GNSS, etc.), confidence, evidence, alternatives.

---

## 5. Non-Functional

| Requirement | Status |
|--------------|--------|
| Single satellite analysis < 10 sec | ✅ Typical |
| Partial data → still produce output | ✅ |
| Determinism | ✅ |
| Explainability | ✅ Evidence lists throughout |

---

## Implementation Status (Completed)

All PRD tools implemented:

- **Case Management** – SQLite case store, create/list/add_object/add_note/hypothesis/timeline/export
- **TLE tools** – tle_history, tle_quality, tle_residuals
- **Maneuver** – maneuver_detect, maneuver_classify
- **RPO** – rpo_scan, rpo_timeline, rpo_assessment
- **Orbit** – orbit_regime, orbit_revisit, orbit_geo_behavior
- **Geographic** – geo_groundtrack, geo_overflight, geo_localtime
- **Catalog** – catalog_neighbors, catalog_cluster_tool, catalog_family_tool
- **Events** – event_breakup_suspect_tool, event_decay_analysis_tool, event_track_gap_tool
- **Credentials** – SPACETRACK_USER/PASS aliases in config
