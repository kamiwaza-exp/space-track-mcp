"""
Orbit propagation engine: time grid, SGP4 vs numerical, frame conversion, guardrails.
"""

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sgp4.api import Satrec, jday

from .config import Settings
from .frames import transform_ephemeris_to_frames
from .numerical_propagator import propagate_numerical
from .propagation import parse_tle_blocks, propagate_tle


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _tle_epoch_iso(line1: str) -> str | None:
    """Parse TLE epoch from line1 (columns 18-32) and return ISO8601 string."""
    if len(line1) < 33:
        return None
    try:
        s = line1[17:32].strip()  # "26058.25169714"
        parts = s.split(".")
        yy = int(parts[0][:2])
        doy = int(parts[0][2:5])
        frac = float("0." + parts[1]) if len(parts) > 1 else 0.0
        year = 2000 + yy if yy < 57 else 1900 + yy
        base = datetime(year, 1, 1, tzinfo=timezone.utc)
        dt = base + timedelta(days=doy - 1, seconds=frac * 86400)
        return dt.isoformat().replace("+00:00", "Z")
    except (ValueError, IndexError):
        return None


def build_time_grid(
    start_time: datetime | None,
    end_time: datetime | None,
    duration_seconds: float | None,
    step_seconds: float,
    settings: Settings,
) -> tuple[list[datetime], list[str]]:
    """
    Build list of output times. Exactly one of end_time or duration_seconds must be set.
    Returns (times, warnings).
    """
    warnings: list[str] = []
    if start_time is None:
        start_time = datetime.now(timezone.utc)
    start_time = _ensure_utc(start_time)
    if end_time is not None:
        end_time = _ensure_utc(end_time)
        duration_sec = (end_time - start_time).total_seconds()
    elif duration_seconds is not None:
        duration_sec = duration_seconds
        end_time = start_time + timedelta(seconds=duration_sec)
    else:
        raise ValueError("Specify either end_time or duration_seconds")

    if duration_sec <= 0:
        raise ValueError("end_time must be after start_time (or duration_seconds > 0)")
    if step_seconds <= 0:
        raise ValueError("step_seconds must be positive")

    n_steps = int(round(duration_sec / step_seconds))
    if n_steps > settings.max_timesteps_per_call:
        raise ValueError(
            f"Requested {n_steps} timesteps exceeds MAX_TIMESTEPS_PER_CALL ({settings.max_timesteps_per_call}). "
            "Reduce duration_seconds, increase step_seconds, or request fewer satellites."
        )
    times = [start_time + timedelta(seconds=step_seconds * i) for i in range(n_steps + 1)]
    if step_seconds > 300:  # 5 min
        warnings.append("Step size >5 minutes may reduce accuracy for LEO ground track.")
    return times, warnings


def _sgp4_ephemeris(
    line1: str,
    line2: str,
    times: list[datetime],
) -> tuple[list[list[float]], list[list[float]]]:
    """Return (positions_km, velocities_km_s) in TEME."""
    sat = Satrec.twoline2rv(line1, line2)
    positions, velocities = [], []
    for dt in times:
        jd, fr = jday(
            dt.year, dt.month, dt.day,
            dt.hour, dt.minute, dt.second + dt.microsecond / 1e6,
        )
        err, r, v = sat.sgp4(jd, fr)
        if err:
            raise RuntimeError(f"SGP4 error {err} at {dt}")
        positions.append([float(r[0]), float(r[1]), float(r[2])])
        velocities.append([float(v[0]), float(v[1]), float(v[2])])
    return positions, velocities


def orbit_propagate(
    satellites: list[dict[str, Any]],
    start_time: datetime | None,
    end_time: datetime | None,
    duration_seconds: float | None,
    step_seconds: float,
    frames_out: list[str],
    propagator: str,
    numerical_model: dict[str, Any] | None,
    settings: Settings,
) -> tuple[list[dict], list[str]]:
    """
    Deterministic propagation. satellites: list of {norad_cat_id?, object_name?, tle_line1, tle_line2}
    OR {state: {epoch, position_km, velocity_km_s, frame}}.
    Returns (satellites_result, warnings). Each satellite result: {norad_cat_id?, object_name?, ephemeris[], metadata}.
    """
    times, warnings = build_time_grid(
        start_time, end_time, duration_seconds, step_seconds, settings
    )
    if len(satellites) > settings.max_sats:
        raise ValueError(
            f"Requested {len(satellites)} satellites exceeds MAX_SATS ({settings.max_sats})."
        )

    numerical_model = numerical_model or {}
    gravity = numerical_model.get("gravity", "j2")
    drag = numerical_model.get("drag")

    results = []
    for sat_in in satellites:
        norad = sat_in.get("norad_cat_id")
        name = sat_in.get("object_name") or (f"NORAD {norad}" if norad else "Satellite")
        tle1, tle2 = sat_in.get("tle_line1"), sat_in.get("tle_line2")
        state = sat_in.get("state")

        if tle1 and tle2:
            if propagator == "numerical":
                positions, velocities = _sgp4_ephemeris(tle1, tle2, [times[0]])
                epoch = times[0]
                pos0, vel0 = positions[0], velocities[0]
                ephem = propagate_numerical(
                    epoch, pos0, vel0, times, gravity=gravity, drag=drag
                )
                positions = [e["position_km"] for e in ephem]
                velocities = [e["velocity_km_s"] for e in ephem]
                propagator_used = "numerical"
            else:
                positions, velocities = _sgp4_ephemeris(tle1, tle2, times)
                propagator_used = "sgp4"
        elif state:
            epoch_dt = datetime.fromisoformat(state["epoch"].replace("Z", "+00:00"))
            epoch_dt = _ensure_utc(epoch_dt)
            pos0 = state["position_km"]
            vel0 = state["velocity_km_s"]
            if propagator != "numerical":
                propagator_used = "numerical"  # force when state given
            else:
                propagator_used = "numerical"
            ephem = propagate_numerical(
                epoch_dt, pos0, vel0, times, gravity=gravity, drag=drag
            )
            positions = [e["position_km"] for e in ephem]
            velocities = [e["velocity_km_s"] for e in ephem]
        else:
            raise ValueError("Each satellite must have either (tle_line1, tle_line2) or state")

        ephemeris = transform_ephemeris_to_frames(
            times, positions, velocities, frames_out
        )
        horizon_days = (times[-1] - times[0]).total_seconds() / 86400
        if (tle1 and tle2) and horizon_days > settings.max_tle_horizon_days_warn:
            warnings.append(
                f"TLE propagated {horizon_days:.1f} days; accuracy degrades beyond ~{settings.max_tle_horizon_days_warn:.0f} days without updated TLE."
            )
        out = {
            "norad_cat_id": norad,
            "object_name": name,
            "ephemeris": ephemeris,
            "metadata": {
                "propagator_used": propagator_used,
                "frames_out": frames_out,
                "step_seconds": step_seconds,
                "frame_note": "ECI is TEME for SGP4; ECEF/LLA are WGS84.",
            },
        }
        results.append(out)
    return results, warnings


def orbit_propagate_monte_carlo(
    satellites: list[dict[str, Any]],
    start_time: datetime | None,
    end_time: datetime | None,
    duration_seconds: float | None,
    step_seconds: float,
    frames_out: list[str],
    propagator: str,
    numerical_model: dict[str, Any] | None,
    samples: int,
    seed: int | None,
    uncertainty: dict[str, Any],
    outputs: str,
    settings: Settings,
) -> tuple[list[dict], list[str]]:
    """
    Run N samples, aggregate percentiles. uncertainty: tle_perturbation or state_sigma/state_covariance.
    outputs: "summary" (default) or "samples".
    """
    times, warnings = build_time_grid(
        start_time, end_time, duration_seconds, step_seconds, settings
    )
    if len(satellites) > settings.max_sats:
        raise ValueError(f"Requested {len(satellites)} satellites exceeds MAX_SATS ({settings.max_sats}).")
    total_steps = samples * (len(times)) * len(satellites)
    if total_steps > settings.max_mc_total_steps:
        raise ValueError(
            f"Monte Carlo total steps {total_steps} exceeds MAX_MC_TOTAL_STEPS ({settings.max_mc_total_steps}). "
            "Reduce samples, duration, step_seconds, or satellites."
        )
    if samples > settings.max_mc_samples:
        raise ValueError(
            f"Requested {samples} samples exceeds MAX_MC_SAMPLES ({settings.max_mc_samples})."
        )

    rng = np.random.default_rng(seed)
    state_sigma = (uncertainty or {}).get("state_sigma")
    state_cov = (uncertainty or {}).get("state_covariance")
    if (state_sigma or state_cov) and any(s.get("tle_line1") for s in satellites):
        warnings.append(
            "TLE-based MC uses state perturbation at epoch; results are qualitative without covariance."
        )

    numerical_model = numerical_model or {}
    results = []
    for sat_in in satellites:
        norad = sat_in.get("norad_cat_id")
        name = sat_in.get("object_name") or (f"NORAD {norad}" if norad else "Satellite")
        tle1, tle2 = sat_in.get("tle_line1"), sat_in.get("tle_line2")
        state = sat_in.get("state")

        if not (tle1 and tle2) and not state:
            raise ValueError("Each satellite must have TLE or state")

        # Nominal state at first time (for TLE: from SGP4; for state: from user)
        if tle1 and tle2:
            nom_pos, nom_vel = _sgp4_ephemeris(tle1, tle2, [times[0]])
            epoch_dt = times[0]
            pos0_nom = np.array(nom_pos[0])
            vel0_nom = np.array(nom_vel[0])
        else:
            epoch_dt = _ensure_utc(datetime.fromisoformat(state["epoch"].replace("Z", "+00:00")))
            pos0_nom = np.array(state["position_km"], dtype=float)
            vel0_nom = np.array(state["velocity_km_s"], dtype=float)

        all_pos = []
        all_vel = []
        for _ in range(samples):
            pos0 = pos0_nom.copy()
            vel0 = vel0_nom.copy()
            if state_cov is not None:
                cov = np.asarray(state_cov)
                delta = rng.multivariate_normal(np.zeros(6), cov)
                pos0 = pos0 + delta[:3]
                vel0 = vel0 + delta[3:]
            elif state_sigma:
                ps = state_sigma.get("pos_km", [0, 0, 0])
                vs = state_sigma.get("vel_km_s", [0, 0, 0])
                if isinstance(ps, (int, float)):
                    ps = [ps, ps, ps]
                if isinstance(vs, (int, float)):
                    vs = [vs, vs, vs]
                pos0 = pos0 + rng.normal(0, ps, 3)
                vel0 = vel0 + rng.normal(0, vs, 3)
            ephem = propagate_numerical(
                epoch_dt, pos0, vel0, times,
                gravity=numerical_model.get("gravity", "j2"),
                drag=numerical_model.get("drag"),
            )
            pos = [e["position_km"] for e in ephem]
            vel = [e["velocity_km_s"] for e in ephem]
            all_pos.append(pos)
            all_vel.append(vel)

        # Aggregate per timestep: mean, p50, p90, p95, p99 radius (km) and RTN components
        summary_ephemeris = []
        for t_idx in range(len(times)):
            pos_at_t = np.array([all_pos[s][t_idx] for s in range(samples)])
            vel_at_t = np.array([all_vel[s][t_idx] for s in range(samples)])
            mean_pos = np.mean(pos_at_t, axis=0)
            mean_vel = np.mean(vel_at_t, axis=0)
            deltas = pos_at_t - mean_pos
            radii = np.linalg.norm(deltas, axis=1)
            p50 = float(np.percentile(radii, 50))
            p90 = float(np.percentile(radii, 90))
            p95 = float(np.percentile(radii, 95))
            p99 = float(np.percentile(radii, 99))

            # RTN frame at mean state (TEME): radial (R), along-track (T), cross-track (N)
            r_norm = np.linalg.norm(mean_pos)
            v_norm = np.linalg.norm(mean_vel)
            if r_norm <= 0 or v_norm <= 0:
                # Fall back to scalar radii only if degenerate
                p95_radial = p95_along = p95_cross = 0.0
                cov_rtn = np.zeros((3, 3))
            else:
                e_r = mean_pos / r_norm
                h_vec = np.cross(mean_pos, mean_vel)
                h_norm = np.linalg.norm(h_vec)
                if h_norm <= 0:
                    e_h = np.array([0.0, 0.0, 1.0])
                else:
                    e_h = h_vec / h_norm
                e_t = np.cross(e_h, e_r)
                # RTN components of sample offsets
                radial = deltas @ e_r
                along = deltas @ e_t
                cross = deltas @ e_h
                # Use absolute values for dispersion magnitudes
                abs_radial = np.abs(radial)
                abs_along = np.abs(along)
                abs_cross = np.abs(cross)
                p95_radial = float(np.percentile(abs_radial, 95))
                p95_along = float(np.percentile(abs_along, 95))
                p95_cross = float(np.percentile(abs_cross, 95))
                # 3x3 covariance in RTN (km^2)
                rtn_mat = np.vstack([radial, along, cross]).T
                cov_rtn = np.cov(rtn_mat.T)

            row = {
                "time": times[t_idx].isoformat().replace("+00:00", "Z"),
                "mean_position_km": [round(float(x), 6) for x in mean_pos],
                "mean_velocity_km_s": [round(float(x), 6) for x in mean_vel],
                "p50_radius_km": round(p50, 6),
                "p90_radius_km": round(p90, 6),
                "p95_radius_km": round(p95, 6),
                "p99_radius_km": round(p99, 6),
            }
            # RTN uncertainty decomposition
            row["p95_radial_km"] = round(p95_radial, 6)
            row["p95_along_track_km"] = round(p95_along, 6)
            row["p95_cross_track_km"] = round(p95_cross, 6)
            # 3x3 covariance in RTN and 1-sigma per-axis sigmas for diagnostics / visualization
            row["pos_cov_rtn_km2"] = [[round(float(v), 6) for v in row_] for row_ in cov_rtn.tolist()]
            sigma_r = float(np.sqrt(max(cov_rtn[0, 0], 0.0)))
            sigma_t = float(np.sqrt(max(cov_rtn[1, 1], 0.0)))
            sigma_n = float(np.sqrt(max(cov_rtn[2, 2], 0.0)))
            row["sigma_rtn_km"] = [round(sigma_r, 6), round(sigma_t, 6), round(sigma_n, 6)]

            if "ECEF" in frames_out or "LLA" in frames_out:
                from .frames import teme_to_ecef, ecef_to_lla
                r_ecef, _ = teme_to_ecef(times[t_idx], mean_pos, mean_vel)
                row["mean_position_km_ECEF"] = [round(float(x), 6) for x in r_ecef]
                lat, lon, alt = ecef_to_lla(r_ecef)
                row["lat_deg"], row["lon_deg"], row["alt_km"] = round(lat, 6), round(lon, 6), round(alt, 6)
            summary_ephemeris.append(row)
        # Describe MC model used at this call
        if state_cov is not None:
            mc_type = "covariance"
        elif state_sigma is not None:
            mc_type = "state_sigma"
        else:
            mc_type = "unknown"
        mc_model = {
            "type": mc_type,
            "frame": "TEME",
            "samples": samples,
            "propagation_model": "numerical (two-body+J2)",
        }
        if state_sigma:
            mc_model["pos_sigma_km"] = state_sigma.get("pos_km")
            mc_model["vel_sigma_km_s"] = state_sigma.get("vel_km_s")
        try:
            import sgp4
            mc_model["sgp4_version"] = getattr(sgp4, "__version__", "?")
        except ImportError:
            mc_model["sgp4_version"] = None

        tle_epoch_iso: str | None = None
        if tle1 and tle2:
            tle_epoch_iso = _tle_epoch_iso(tle1)

        out = {
            "norad_cat_id": norad,
            "object_name": name,
            "summary_ephemeris": summary_ephemeris,
            "samples": samples,
            "tle_epoch": tle_epoch_iso,
            "metadata": {
                "frames_out": frames_out,
                "step_seconds": step_seconds,
                "eci_frame": "TEME",
                "ecef_frame": "ITRF-like",
                "earth_rotation_model": "GMST (IAU 1982-style)",
                "lla_datum": "WGS84",
                "mc_model": mc_model,
                "tle_epoch": tle_epoch_iso,
                "propagation_frame": "TEME (ECI)",
                "perturbation_sigmas_used": {
                    "pos_km": mc_model.get("pos_sigma_km"),
                    "vel_km_s": mc_model.get("vel_sigma_km_s"),
                } if state_sigma else None,
            },
        }
        if outputs == "samples":
            out["sample_ephemerides"] = [
                [{"time": times[t].isoformat().replace("+00:00", "Z"), "position_km": all_pos[s][t], "velocity_km_s": all_vel[s][t]}
                 for t in range(len(times))]
                for s in range(min(samples, 50))  # cap stored samples
            ]
        results.append(out)
    return results, warnings


def fit_state_from_points(
    positions: list[dict[str, Any]],
    fit_model: str,
    output_epoch: datetime | None,
    estimate_covariance: bool,
) -> dict[str, Any]:
    """
    Phase 2: Fit a single state from 3+ points. Simplified: use last point as state, no orbit fit.
    """
    if not positions:
        raise ValueError("positions must have at least one point")
    last = positions[-1]
    t = last.get("time") or last.get("epoch")
    if isinstance(t, str):
        epoch = datetime.fromisoformat(t.replace("Z", "+00:00"))
    else:
        epoch = output_epoch or datetime.now(timezone.utc)
    state_estimate = {
        "epoch": epoch.isoformat().replace("+00:00", "Z"),
        "position_km": last["position_km"],
        "velocity_km_s": last["velocity_km_s"],
        "frame": last.get("frame", "ECI"),
    }
    out = {"state_estimate": state_estimate, "fit_model": fit_model}
    if estimate_covariance and len(positions) >= 3:
        import numpy as np
        pos = np.array([p["position_km"] for p in positions])
        vel = np.array([p["velocity_km_s"] for p in positions]) if all("velocity_km_s" in p for p in positions) else None
        cov_pos = np.cov(pos.T)
        if vel is not None:
            cov_vel = np.cov(vel.T)
            out["covariance_6x6"] = np.block([[cov_pos, np.zeros((3, 3))], [np.zeros((3, 3)), cov_vel]]).tolist()
        else:
            out["covariance_6x6"] = np.block([[cov_pos, np.zeros((3, 3))], [np.zeros((3, 3)), np.eye(3) * 1e-6]]).tolist()
    return out
