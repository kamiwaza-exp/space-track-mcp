"""Optional class-specific guardrails (gp_history, gp, satcat, etc.)."""

from .config import Settings


class GuardrailsError(Exception):
    """Soft guardrail: query pattern not allowed without explicit ack or narrower filters."""

    def __init__(self, message: str, suggestion: str = "") -> None:
        self.suggestion = suggestion
        super().__init__(message + (" " + suggestion) if suggestion else message)


def check_gp_history(
    predicates: dict,
    ack_heavy_query: bool,
    settings: Settings,
) -> None:
    """
    gp_history: require either ack_heavy_query=True or narrow filters
    (e.g. single NORAD_CAT_ID and bounded date window).
    """
    if not settings.enable_class_guardrails:
        return
    if ack_heavy_query:
        return
    norad = predicates.get("norad_cat_id") or predicates.get("NORAD_CAT_ID")
    epoch = predicates.get("epoch") or predicates.get("EPOCH")
    # Consider narrow: single NORAD and epoch constraint
    if norad is not None and epoch is not None:
        norad_list = norad if isinstance(norad, (list, tuple)) else [norad]
        if len(norad_list) <= 1:
            return
    raise GuardrailsError(
        "GP_HISTORY is intended for historical retrieval; avoid wide queries. "
        "Use a single NORAD_CAT_ID and a bounded epoch (e.g. epoch/>now-30). "
        "For large retrieval use Space-Track bundled zip-by-year. "
        "To proceed anyway, pass ack_heavy_query=true.",
        suggestion="Or set SPACE_TRACK_ENABLE_CLASS_GUARDRAILS=false.",
    )


def check_gp_frequency(last_gp_call_time: float | None, now: float) -> str | None:
    """Return warning message if gp was called more than ~hourly; else None."""
    if last_gp_call_time is None:
        return None
    if now - last_gp_call_time < 3500:  # ~1 hour
        return (
            "GP (TLE) is recommended at most ~1/hour. "
            "Consider batching NORAD IDs and avoiding top/bottom of the hour."
        )
    return None


def check_satcat_frequency(last_satcat_call_time: float | None, now: float) -> str | None:
    """Return warning if satcat called more than daily."""
    if last_satcat_call_time is None:
        return None
    if now - last_satcat_call_time < 86400 - 60:  # 1 day
        return "SATCAT is recommended ~1/day after 1700 UTC."
    return None


def check_satcat_debut_frequency(last_call_time: float | None, now: float) -> str | None:
    if last_call_time is None:
        return None
    if now - last_call_time < 86400 - 60:
        return "SATCAT_DEBUT is recommended ~1/day after 1700 UTC; use DEBUT/>now-1/ for since yesterday."
    return None
