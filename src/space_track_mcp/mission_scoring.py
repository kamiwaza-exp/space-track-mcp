"""Mission scoring: weighted scoring from feature predicates; evidence; primary + alternatives."""

from typing import Any

# Mission types and weights for regime/features
MISSION_WEIGHTS: dict[str, dict[str, float]] = {
    "LEO_imaging": {"LEO": 1.0, "SSO": 0.8, "altitude_600_800": 0.6},
    "LEO_constellation": {"LEO": 1.0, "inclination_53": 0.7, "altitude_500_600": 0.5},
    "MEO_navigation": {"MEO": 1.0, "inclination_55": 0.6},
    "GEO_communications": {"GEO": 1.0, "stationkeeping": 0.7},
    "GEO_weather": {"GEO": 1.0, "stationkeeping": 0.6},
    "VLEO_earth_observation": {"VLEO": 0.9, "altitude_200_400": 0.7},
    "HEO_molniya": {"HEO": 0.8, "eccentricity_high": 0.6},
}


def _predicate_scores(
    regime: str,
    mean_alt_km: float,
    mean_inc_deg: float,
    mean_ecc: float,
    is_sso: bool,
    is_geo: bool,
    stationkeeping: bool,
) -> dict[str, float]:
    """Compute predicate scores from orbital features."""
    preds: dict[str, float] = {}

    preds["LEO"] = 1.0 if regime == "LEO" else 0.0
    preds["VLEO"] = 1.0 if regime == "VLEO" else 0.0
    preds["MEO"] = 1.0 if regime == "MEO" else 0.0
    preds["GEO"] = 1.0 if regime == "GEO" else 0.0
    preds["HEO"] = 1.0 if regime == "HEO" else 0.0

    preds["SSO"] = 1.0 if is_sso else 0.0
    preds["inclination_53"] = max(0, 1 - abs(mean_inc_deg - 53) / 10) if regime == "LEO" else 0.0
    preds["inclination_55"] = max(0, 1 - abs(mean_inc_deg - 55) / 10) if regime == "MEO" else 0.0
    preds["altitude_600_800"] = 1.0 if 600 <= mean_alt_km <= 800 else max(0, 1 - abs(mean_alt_km - 700) / 300)
    preds["altitude_500_600"] = 1.0 if 500 <= mean_alt_km <= 600 else max(0, 1 - abs(mean_alt_km - 550) / 200)
    preds["altitude_200_400"] = 1.0 if 200 <= mean_alt_km <= 400 else max(0, 1 - abs(mean_alt_km - 300) / 200)
    preds["stationkeeping"] = 1.0 if (is_geo and stationkeeping) else 0.0
    preds["eccentricity_high"] = 0.8 if mean_ecc > 0.5 else 0.0

    return preds


def compute_mission_scoring(
    orbital_features: dict | None,
    sso_result: dict | None,
    geo_result: dict | None,
    interpretation_reliability: float = 1.0,
) -> dict:
    """
    Weighted mission scoring from feature predicates.
    Returns primary, alternatives, all_scores, each with score, confidence, evidence.
    """
    if not orbital_features:
        return {
            "primary": None,
            "alternatives": [],
            "all_scores": [],
        }

    regime = orbital_features.get("regime", "unknown")
    mean_alt = orbital_features.get("mean_altitude_km", 0.0)
    mean_inc = orbital_features.get("mean_inclination_deg", 0.0)
    mean_ecc = orbital_features.get("mean_eccentricity", 0.0)

    is_sso = sso_result.get("is_sso", False) if sso_result else False
    is_geo = geo_result.get("is_geo", False) if geo_result else False
    stationkeeping = bool(geo_result.get("stationkeeping_box_deg")) if geo_result else False

    preds = _predicate_scores(
        regime, mean_alt, mean_inc, mean_ecc,
        is_sso, is_geo, stationkeeping,
    )

    all_scores: list[dict] = []
    for mission_type, weights in MISSION_WEIGHTS.items():
        score = 0.0
        matched = 0
        evidence: list[str] = []
        for pred, w in weights.items():
            p_val = preds.get(pred, 0.0)
            if p_val > 0:
                score += p_val * w
                matched += 1
                evidence.append(f"{pred}={p_val:.2f}")
        if matched > 0:
            score = min(1.0, score / sum(weights.values()))
            confidence = min(1.0, 0.3 + 0.7 * (matched / len(weights))) * interpretation_reliability
            all_scores.append({
                "mission_type": mission_type,
                "score": round(score, 3),
                "confidence": round(confidence, 3),
                "evidence": evidence,
            })

    all_scores.sort(key=lambda x: (x["score"], x["confidence"]), reverse=True)
    primary = all_scores[0] if all_scores and all_scores[0]["score"] > 0.2 else None
    alternatives = [s for s in all_scores[1:5] if s["score"] > 0.15]

    return {
        "primary": primary,
        "alternatives": alternatives,
        "all_scores": all_scores[:10],
    }
