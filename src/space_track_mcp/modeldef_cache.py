"""In-memory modeldef cache with TTL."""

import logging
import threading
import time
from typing import Any

from .client import OFFLINE_PREDICATES, _parse_modeldef_fields
from .config import Settings

logger = logging.getLogger(__name__)


class ModeldefCache:
    """Thread-safe in-memory cache for predicate (modeldef) data."""

    def __init__(self, settings: Settings) -> None:
        self._ttl = settings.cache_ttl_seconds
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], tuple[list[dict], float]] = {}

    def get(self, controller: str, class_name: str) -> tuple[list[dict[str, Any]] | None, bool]:
        """
        Return (predicates_list_or_none, cached).
        None means modeldef not available for this class (e.g. offline class).
        """
        key = (controller, class_name)
        with self._lock:
            if key in self._cache:
                data, ts = self._cache[key]
                if time.time() - ts < self._ttl:
                    return (data, True)
                del self._cache[key]

            if (class_name, controller) in OFFLINE_PREDICATES:
                known = list(OFFLINE_PREDICATES[(class_name, controller)])
                return ([{"name": k, "type": "str", "nullable": True, "default": None} for k in known], True)

            return (None, False)

    def set(self, controller: str, class_name: str, raw_data: list[dict]) -> list[dict[str, Any]]:
        """Store parsed predicate list; return it."""
        parsed = _parse_modeldef_fields(raw_data)
        with self._lock:
            self._cache[(controller, class_name)] = (parsed, time.time())
        return parsed

    def set_unavailable(self, controller: str, class_name: str) -> None:
        """Mark this class as having no modeldef (so we don't hammer the API)."""
        with self._lock:
            self._cache[(controller, class_name)] = ([], time.time())
