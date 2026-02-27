"""Numerical orbit propagation: two-body, J2, optional drag. RK4 integrator."""

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from .frames import EARTH_GM_KM3_S2, EARTH_R_EQ_KM

# J2
J2 = 1.08262668355e-3


def _two_body_accel(r_km: np.ndarray) -> np.ndarray:
    r = np.linalg.norm(r_km)
    return -EARTH_GM_KM3_S2 * r_km / (r ** 3)


def _j2_accel(r_km: np.ndarray) -> np.ndarray:
    x, y, z = r_km[0], r_km[1], r_km[2]
    r = np.linalg.norm(r_km)
    r2 = r * r
    r5 = r2 * r2 * r
    factor = 1.5 * J2 * EARTH_GM_KM3_S2 * (EARTH_R_EQ_KM ** 2) / r5
    ax = factor * (5 * z * z / r2 - 1) * x
    ay = factor * (5 * z * z / r2 - 1) * y
    az = factor * (5 * z * z / r2 - 3) * z
    return np.array([ax, ay, az])


def _drag_accel(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    cd: float,
    area_m2: float,
    mass_kg: float,
    rho_kg_km3: float,
) -> np.ndarray:
    v_norm = np.linalg.norm(v_km_s)
    if v_norm < 1e-10:
        return np.zeros(3)
    # F_drag = 0.5 * rho * Cd * A * v^2; a = F/m. rho in kg/km^3 -> 1e-9 kg/m^3 scale
    rho_si = rho_kg_km3 * 1e-9  # kg/m^3 per kg/km^3
    a_mag = 0.5 * rho_si * cd * area_m2 / mass_kg * (v_norm * 1000) ** 2 / 1000  # m/s^2 -> km/s^2
    return -a_mag * (v_km_s / v_norm)


def _exp_density_kg_km3(alt_km: float) -> float:
    """Simple exponential atmosphere; returns density in kg/km^3 (1e9 * kg/m^3)."""
    # Scale height ~70 km, ref density at 400 km ~1e-14 g/cm^3 level
    H = 70.0
    rho0 = 1e-12 * 1e9  # ~1e-3 kg/km^3 at ref alt
    ref_alt = 400.0
    return rho0 * np.exp(-(alt_km - ref_alt) / H)


def _accel(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    gravity: str,
    drag: dict[str, Any] | None,
) -> np.ndarray:
    a = _two_body_accel(r_km)
    if gravity == "j2":
        a += _j2_accel(r_km)
    if drag and drag.get("enabled"):
        alt_km = np.linalg.norm(r_km) - EARTH_R_EQ_KM
        rho = _exp_density_kg_km3(max(alt_km, 100.0))
        a += _drag_accel(
            r_km,
            v_km_s,
            drag.get("cd", 2.2),
            drag.get("area_m2", 1.0),
            drag.get("mass_kg", 100.0),
            rho,
        )
    return a


def _state_derivative(y: np.ndarray, gravity: str, drag: dict | None) -> np.ndarray:
    r, v = y[:3], y[3:6]
    a = _accel(r, v, gravity, drag)
    return np.concatenate([v, a])


def rk4_step(
    y: np.ndarray,
    dt_sec: float,
    gravity: str,
    drag: dict | None,
) -> np.ndarray:
    k1 = _state_derivative(y, gravity, drag)
    k2 = _state_derivative(y + 0.5 * dt_sec * k1, gravity, drag)
    k3 = _state_derivative(y + 0.5 * dt_sec * k2, gravity, drag)
    k4 = _state_derivative(y + dt_sec * k3, gravity, drag)
    return y + (dt_sec / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def propagate_numerical(
    epoch: datetime,
    position_km: list[float] | np.ndarray,
    velocity_km_s: list[float] | np.ndarray,
    times_out: list[datetime],
    gravity: str = "j2",
    drag: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Propagate from initial state (ECI, km, km/s) to each time in times_out.
    Returns list of {time, position_km, velocity_km_s}.
    """
    y = np.concatenate([np.asarray(position_km), np.asarray(velocity_km_s)])
    epoch_utc = epoch.replace(tzinfo=epoch.tzinfo or timezone.utc)
    results = []
    t_cur = epoch_utc
    y_cur = y.copy()
    times_sorted = sorted(times_out)
    for t_out in times_sorted:
        while t_cur < t_out:
            dt = min((t_out - t_cur).total_seconds(), 60.0)
            if dt <= 0:
                break
            y_cur = rk4_step(y_cur, dt, gravity, drag)
            t_cur = t_cur + timedelta(seconds=dt)
        r, v = y_cur[:3], y_cur[3:6]
        results.append({
            "time": t_out.isoformat().replace("+00:00", "Z"),
            "position_km": [round(float(x), 6) for x in r],
            "velocity_km_s": [round(float(x), 6) for x in v],
        })
    return results
