"""Pydantic models for satellite.analyze MCP tool input/output contract."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ----- Input -----


class SatelliteAnalyzeInput(BaseModel):
    """Input for satellite.analyze tool."""

    norad_cat_id: int = Field(..., description="NORAD catalog ID of the satellite")
    epoch_start: str | None = Field(
        None,
        description="ISO8601 start of TLE history window (e.g. >now-90). Default: >now-90",
    )
    epoch_end: str | None = Field(
        None,
        description="ISO8601 end of TLE history window. Default: now",
    )
    use_cache: bool = Field(
        True,
        description="Use optional TLE history cache if available",
    )
    include_proximity: bool = Field(
        False,
        description="Include proximity/conjunction band analysis (slower)",
    )
    range_threshold_km: float | None = Field(
        None,
        description="For proximity: min range threshold in km (default: 100)",
    )
    roi_lat: float | None = Field(
        None,
        description="ROI center latitude (deg) for revisit analysis",
    )
    roi_lon: float | None = Field(
        None,
        description="ROI center longitude (deg) for revisit analysis",
    )
    roi_radius_deg: float = Field(
        5.0,
        description="ROI radius in degrees for pass counting",
    )


# ----- Orbital features -----


class TleSnapshot(BaseModel):
    """Orbital elements extracted from a single TLE."""

    epoch_utc: str
    mean_motion_rev_per_day: float
    semimajor_axis_km: float
    period_minutes: float
    altitude_km: float
    inclination_deg: float
    eccentricity: float
    raan_deg: float
    arg_perigee_deg: float
    mean_anomaly_deg: float


class OrbitalFeatures(BaseModel):
    """Orbital regime and coverage from TLE history."""

    regime: str = Field(..., description="VLEO|LEO|MEO|GEO|HEO")
    mean_altitude_km: float
    mean_inclination_deg: float
    mean_eccentricity: float
    coverage_latitude_band_deg: tuple[float, float] = Field(
        ...,
        description="(min_lat, max_lat) coverage band from inclination",
    )
    snapshots: list[TleSnapshot] = Field(default_factory=list)


# ----- Maneuvers -----


class ManeuverEvent(BaseModel):
    """Detected orbital maneuver. PRD: v3 conservative with start/end, noise model."""

    epoch_utc: str | None = None  # legacy single epoch
    start_utc: str | None = None
    end_utc: str | None = None
    maneuver_type: str | None = None
    delta_mean_motion: float | None = None
    delta_semimajor_axis_km: float | None = None
    delta_a_km: float | None = None  # v3 alias
    delta_v_est_mps: float | None = None
    delta_inclination_deg: float | None = None
    delta_eccentricity: float | None = None
    delta_raan_deg: float | None = None
    z_score: float | None = None
    confidence: float = Field(..., ge=0, le=1)
    evidence: list[Any] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(default_factory=list)


class ManeuversResult(BaseModel):
    """Maneuver detection result. PRD: noise_model for v3."""

    events: list[ManeuverEvent] = Field(default_factory=list)
    total_count: int = 0
    noise_model: dict[str, Any] = Field(default_factory=dict)


# ----- SSO -----


class SsoResult(BaseModel):
    """Sun-synchronous orbit analysis. PRD FR4: ltan_hours 0-24, structured evidence."""

    is_sso: bool
    confidence: float = Field(..., ge=0, le=1)
    ltan_deg: float | None = Field(None, description="Deprecated; use ltan_hours")
    ltan_hours: float | None = Field(None, description="LTAN in hours 0-24")
    ltan_method: str | None = None
    raan_precession_deg_day: float | None = None
    expected_sso_deg_day: float | None = None
    delta_deg_day: float | None = None
    j2_precession_rate_deg_per_day: float | None = None
    sun_sync_rate_deg_per_day: float = Field(..., description="~0.9856 deg/day")
    evidence: list[Any] = Field(default_factory=list)


# ----- GEO -----


class GeoResult(BaseModel):
    """GEO behavior analysis."""

    is_geo: bool
    mean_longitude_deg: float | None = None
    drift_rate_deg_per_day: float | None = None
    stationkeeping_box_deg: tuple[float, float] | None = Field(
        None,
        description="(min_lon, max_lon) if box detected",
    )
    longitude_time_series: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


# ----- Revisit -----


class RoiPass(BaseModel):
    """Single pass over an ROI."""

    pass_index: int
    first_pass_utc: str
    count: int = 1


class RevisitResult(BaseModel):
    """Revisit cycle and ROI pass analysis. PRD FR2: ground_track_repeat_status."""

    repeat_cycle_days: float | None = Field(None, description="Repeat cycle (null if < 0.5 day)")
    ground_track_repeat_status: str | None = None
    roi_passes: list[RoiPass] = Field(default_factory=list)
    total_roi_passes: int = 0
    evidence: list[str] = Field(default_factory=list)


# ----- Proximity -----


class ProximityApproach(BaseModel):
    """Close approach between satellites."""

    other_norad: int
    min_range_km: float
    time_utc: str
    repeated_approaches: int = 1


class ProximityResult(BaseModel):
    """Proximity/conjunction analysis. PRD FR5: status performed|skipped|failed."""

    status: str = "performed"  # performed | skipped | failed
    reason: str | None = None
    approaches: list[ProximityApproach] = Field(default_factory=list)
    candidates_considered: int = 0
    range_threshold_km: float = 100.0
    evidence: list[str] = Field(default_factory=list)


# ----- Mission scoring -----


class MissionScore(BaseModel):
    """Single mission type score."""

    mission_type: str
    score: float = Field(..., ge=0, le=1)
    confidence: float = Field(..., ge=0, le=1)
    evidence: list[str] = Field(default_factory=list)


class MissionScoringResult(BaseModel):
    """Weighted mission scoring."""

    primary: MissionScore | None = None
    alternatives: list[MissionScore] = Field(default_factory=list)
    all_scores: list[MissionScore] = Field(default_factory=list)


# ----- Summary -----


class CredibilityResultSchema(BaseModel):
    """TLE credibility (PRD v2)."""

    tracking_quality: str
    interpretation_reliability: float
    evidence: list[str] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(default_factory=list)


class SatelliteAnalyzeOutput(BaseModel):
    """Full output of satellite.analyze tool."""

    norad_cat_id: int
    object_name: str | None = None
    tle_count: int = 0
    epoch_window: tuple[str, str] | None = None
    orbital_features: OrbitalFeatures | None = None
    maneuvers: ManeuversResult | None = None
    sso: SsoResult | None = None
    geo: GeoResult | None = None
    revisit: RevisitResult | None = None
    proximity: ProximityResult | None = None
    mission_scoring: MissionScoringResult | None = None
    credibility: CredibilityResultSchema | None = None
    section_status: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(
        default_factory=dict,
        description="one_paragraph, bullets, caveats",
    )
    warnings: list[str] = Field(default_factory=list)
