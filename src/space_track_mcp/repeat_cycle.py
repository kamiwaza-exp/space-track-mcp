"""
Ground track repeat cycle (PRD v2).

Uses continued fraction expansion to find integers p, q such that:
  |n - p/q| minimized
where n = mean motion (rev/day), Earth rotates 360°/day.

Output: repeat every q days after p orbits.
Constraint: q <= 200.
"""

import math
from typing import Any


def _continued_fraction_convergents(x: float, max_q: int = 200) -> list[tuple[int, int]]:
    """
    Compute continued fraction convergents for x.
    Returns list of (p, q) such that p/q approximates x, with q <= max_q.
    """
    convergents: list[tuple[int, int]] = []
    if x <= 0:
        return convergents

    # Continued fraction algorithm
    cf: list[int] = []
    r = x
    for _ in range(50):
        a = int(r)
        cf.append(a)
        r = r - a
        if r < 1e-12:
            break
        r = 1.0 / r

    # Build convergents: h_n = a_n*h_{n-1}+h_{n-2}, k_n = a_n*k_{n-1}+k_{n-2}
    # h_{-2}=0, h_{-1}=1; k_{-2}=1, k_{-1}=0
    p_prev2, p_prev1 = 0, 1
    q_prev2, q_prev1 = 1, 0
    for a in cf:
        p = a * p_prev1 + p_prev2
        q = a * q_prev1 + q_prev2
        if q > max_q:
            break
        convergents.append((p, q))
        p_prev2, p_prev1 = p_prev1, p
        q_prev2, q_prev1 = q_prev1, q
    return convergents


def solve_repeat_cycle_rational(
    mean_motion_rev_per_day: float,
    max_q: int = 200,
) -> dict[str, Any]:
    """
    Find integers p and q such that |n - p/q| minimized.
    n = mean motion (rev/day).
    Earth rotation = 1 rev/day.
    Ground track repeats when: (n - 1)*T = integer => T = q/(p-q) days for n ≈ p/q?
    Actually: repeat cycle = time for satellite to make integer orbits while Earth
    rotates integer days. Condition: n * T = p (orbits), 1 * T = q (days) => n = p/q.
    So p orbits in q days. Repeat cycle = q days.
    """
    n = mean_motion_rev_per_day
    if n <= 0:
        return {"repeat_days": None, "orbits": None, "error": "Invalid mean motion", "method": "rational"}

    # GEO: n ≈ 1
    if abs(n - 1.0) < 1e-6:
        return {
            "repeat_days": None,
            "orbits": None,
            "error_residual": 0,
            "method": "rational",
            "note": "GEO: no repeat cycle",
        }

    # For ground track repeat: we need n and 1 (Earth) to have rational relationship.
    # In q days, satellite makes n*q orbits. For repeat, we need n*q = p (integer).
    # So n = p/q. Find best rational approximation p/q to n with q <= max_q.
    convergents = _continued_fraction_convergents(n, max_q=max_q)
    if not convergents:
        return {"repeat_days": None, "orbits": None, "error": "No convergent", "method": "rational"}

    best_p, best_q = convergents[0]
    best_err = abs(n - best_p / best_q)
    for p, q in convergents[1:]:
        err = abs(n - p / q)
        if err < best_err:
            best_err = err
            best_p, best_q = p, q

    return {
        "repeat_days": best_q,
        "orbits": best_p,
        "error_residual": round(best_err, 10),
        "mean_motion": n,
        "rational_approx": f"{best_p}/{best_q}",
        "method": "rational",
    }
