# PRD v2 Implementation: Catalog-Aware Behavioral Inference

## Summary

Implements the "Catalog-Aware Behavioral Inference Upgrade" (PRD v2) to fix incorrect behavioral conclusions from naïve TLE interpretation.

## Delivered Components

### 1. orbit_dynamics_interpreter

New module between TLE feature extraction and behavioral inference:
- **Drag modeling**: Linear decay fit for mean motion n(t), B* correlation
- **Noise estimation**: Robust regression (iterative outlier downweighting), fit_error_sigma
- **Persistence analysis**: Used by maneuver detector
- **compute_tle_credibility()**: tracking_quality, interpretation_reliability, evidence, alternative_explanations

### 2. Statistical Maneuver Detection (maneuvers_v2 → maneuvers_v3)

Replaces delta-between-consecutive-TLEs with:
1. **Expected orbit evolution**: n(t) = linear_decay * t + intercept (robust fit, 14-day window)
2. **Residual analysis**: z_score = residual / sigma
3. **Candidate threshold**: |z_score| >= 6
4. **Persistence requirement**: New orbit must remain for ≥ 3 consecutive TLEs (else: catalog noise)
5. **Classification**: reboost, deboost, plane_change, phasing_maneuver, impulse_burn
6. **Drag penalty**: Confidence reduced when B* correlation high (drag-dominated)

### 3. Rational Repeat Cycle (repeat_cycle.py)

- Continued fraction expansion to find integers p, q such that |n - p/q| minimized
- Output: repeat every **q days** after **p orbits**
- Constraint: q <= 200
- Removes "0.07 day" style outputs; returns integer orbit/day relationships

### 4. Constellation Detection (constellation.py)

- **Candidate selection**: |Δinc| < 0.2°, |Δa| < 10 km, |Δe| < 0.001
- **DBSCAN clustering** on RAAN: eps=2.5°, min_samples=3
- **Confidence** from: member count, even MA spacing, similar altitude
- **constellation_detect** MCP tool

### 5. RPO False Positive Prevention

- Before reporting proximity: check `are_constellation_neighbors()`
- Skip reporting when both objects are in same constellation plane (co-orbital neighbor)

### 6. TLE Credibility

- **tle_credibility** MCP tool: tracking_quality, interpretation_reliability
- **data_quality** in satellite_analyze output includes credibility
- **Mission inference** weights confidence by interpretation_reliability

### 7. Uncertainty-Aware Reporting

- Every maneuver: evidence, alternative_explanations, confidence
- ManeuverEvent schema extended: maneuver_type, z_score, alternative_explanations

## Acceptance Criteria (PRD §12)

| Criterion | Implementation |
|-----------|----------------|
| ISS no longer shows hundreds of maneuvers | Z≥6 + persistence≥3 + expected-evolution filter |
| Typical LEO ≤5 credible maneuvers in 90 days | Stricter thresholds |
| Sun-synchronous imaging correctly detected | SSO + repeat cycle + mission scoring (unchanged) |
| Ground track repeat: integer orbit/day | solve_repeat_cycle_rational() |
| Constellation satellites identify sister objects | constellation_detect, detect_constellation |
| No RPO for same-plane constellation neighbors | are_constellation_neighbors() filter in proximity |

## New/Modified Files

- `orbit_dynamics_interpreter.py` (new)
- `maneuvers_v2.py` (legacy; PRD FR3 uses `maneuvers_v3.py` with stricter thresholds, noise model, consolidation)
- `repeat_cycle.py` (new)
- `constellation.py` (new)
- `maneuvers.py` (kept for reference; not used)
- `orbital_features.py` (add bstar to snapshots)
- `revisit.py` (use rational repeat cycle)
- `proximity.py` (constellation neighbor filter)
- `mission_scoring.py` (interpretation_reliability weighting)
- `schemas.py` (ManeuverEvent, CredibilityResultSchema)

## Dependencies Added

- scikit-learn (DBSCAN)
