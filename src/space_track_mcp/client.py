"""Space-Track REST client: auth, session, URL builder, streaming GET."""

import json
import logging
import re
from collections import OrderedDict
from typing import Any
from urllib.parse import quote, urljoin

import httpx

from .config import Settings
from .rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# Controllers and request classes (from Space-Track / spacetrack client reference).
REQUEST_CONTROLLERS: OrderedDict[str, set[str]] = OrderedDict(
    [
        ("basicspacedata", {
            "announcement", "boxscore", "cdm_public", "decay", "gp", "gp_history",
            "launch_site", "omm", "satcat", "satcat_change", "satcat_debut",
            "tip", "tle", "tle_latest", "tle_publish",
        }),
        ("expandedspacedata", {"car", "cdm", "maneuver", "maneuver_history", "organization", "satellite"}),
        ("fileshare", {"delete", "download", "file", "folder", "upload"}),
        ("spephemeris", {"download", "file", "file_history"}),
        ("publicfiles", {"dirs", "download"}),
    ]
)

# Classes that do not return modeldef (offline predicates).
OFFLINE_PREDICATES: dict[tuple[str, str], set[str]] = {
    ("download", "fileshare"): {"file_id", "folder_id", "recursive"},
    ("upload", "fileshare"): {"folder_id", "file"},
    ("download", "spephemeris"): set(),
    ("dirs", "publicfiles"): set(),
    ("download", "publicfiles"): set(),
}

REST_PREDICATE_NAMES = {"predicates", "metadata", "limit", "orderby", "distinct", "format", "emptyresult", "favorites", "download"}


class SpaceTrackAuthError(Exception):
    """Login failed or session expired."""


class SpaceTrackRateLimitError(Exception):
    """Rate limit exceeded; retry after given seconds."""

    def __init__(self, message: str, retry_after_seconds: float) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


def _stringify_predicate_value(value: Any) -> str:
    """Convert predicate value for URL path; list -> comma-delimited."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ",".join(str(_stringify_predicate_value(v)) for v in value)
    return str(value)


def build_query_path(
    controller: str,
    class_name: str,
    predicates: dict[str, Any],
    *,
    format: str | None = None,
    orderby: str | None = None,
    limit: int | None = None,
    offset: int | None = None,
    distinct: bool | None = None,
    metadata: bool | None = None,
    emptyresult: str | None = None,
    download: bool | None = None,
) -> str:
    """
    Build path: /{controller}/query/class/{class}/PRED1/val1/PRED2/val2/.../format/{format}
    Predicate values are URL-encoded; operators like >now-30 are encoded once (safe='' to encode >).
    """
    path = f"{controller}/query/class/{class_name}"

    for key, value in predicates.items():
        if key in REST_PREDICATE_NAMES:
            continue
        if value is None:
            continue
        # Space-Track expects comma-delimited lists (e.g. norad_cat_id/25544,48274,25544)
        # Do not encode commas - server may not parse %2C correctly
        encoded = quote(_stringify_predicate_value(value), safe=",")
        path += f"/{key}/{encoded}"

    if format is not None:
        path += f"/format/{quote(format, safe='')}"
    if orderby is not None:
        path += f"/orderby/{quote(str(orderby), safe='')}"
    if limit is not None:
        path += f"/limit/{limit}"
    if offset is not None:
        path += f"/offset/{offset}"
    if distinct is not None:
        path += f"/distinct/{'true' if distinct else 'false'}"
    if metadata is not None:
        path += f"/metadata/{'true' if metadata else 'false'}"
    if emptyresult is not None:
        path += f"/emptyresult/{quote(emptyresult, safe='')}"
    if download is not None:
        path += f"/download/{'true' if download else 'false'}"

    return path


class SpaceTrackClient:
    """Sync Space-Track client with cookie session and rate limiting."""

    def __init__(self, settings: Settings, rate_limiter: RateLimiter) -> None:
        self._settings = settings
        self._limiter = rate_limiter
        self._client = httpx.Client(
            base_url=settings.base_url.rstrip("/") + "/",
            timeout=float(settings.timeout_seconds),
            headers={"User-Agent": settings.user_agent},
            follow_redirects=True,
        )
        self._authenticated = False

    def _login(self) -> None:
        """POST ajaxauth/login; store session cookies. Raise SpaceTrackAuthError on failure."""
        data = {"identity": self._settings.identity, "password": self._settings.password}
        resp = self._client.post("ajaxauth/login", data=data)
        if resp.status_code != 200:
            logger.warning("Space-Track login returned status %s", resp.status_code)
            raise SpaceTrackAuthError("Login request failed")
        try:
            body = resp.json()
            if isinstance(body, dict) and body.get("Login") == "Failed":
                raise SpaceTrackAuthError("Login failed (invalid credentials)")
        except json.JSONDecodeError:
            pass
        self._authenticated = True
        logger.debug("Space-Track authenticated")

    def _ensure_auth(self) -> None:
        if not self._authenticated:
            self._login()

    def _request(
        self,
        method: str,
        path: str,
        *,
        stream: bool = False,
        **kwargs: Any,
    ) -> httpx.Response:
        """Send request; re-login once on 401/403 or auth failure; enforce rate limit."""
        wait = self._limiter.acquire()
        if wait > 0:
            raise SpaceTrackRateLimitError(
                f"Rate limit exceeded. Retry after {wait:.0f} seconds.",
                retry_after_seconds=wait,
            )

        self._ensure_auth()

        url = path if path.startswith("http") else path
        req = self._client.build_request(method, url, **kwargs)
        resp = self._client.send(req, stream=stream)

        # Auto re-login on auth failure (once)
        if resp.status_code in (401, 403):
            self._authenticated = False
            self._login()
            req2 = self._client.build_request(method, url, **kwargs)
            resp = self._client.send(req2, stream=stream)

        try:
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    if isinstance(data, dict) and data.get("Login") == "Failed":
                        self._authenticated = False
                        raise SpaceTrackAuthError("Session invalid (Login failed)")
                except json.JSONDecodeError:
                    pass
        except SpaceTrackAuthError:
            raise
        return resp

    def get(
        self,
        path: str,
        *,
        stream: bool = False,
    ) -> httpx.Response:
        """GET path (relative to base_url). Path must not include query string for query API."""
        return self._request("GET", path, stream=stream)

    def query(
        self,
        controller: str,
        class_name: str,
        predicates: dict[str, Any] | None = None,
        format: str | None = None,
        orderby: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        distinct: bool | None = None,
        metadata: bool | None = None,
        emptyresult: str | None = None,
        download: bool | None = None,
        stream: bool = True,
    ) -> tuple[int, str, str, str]:
        """
        Execute Space-Track query. Returns (status_code, content_type, body_text, source_url).
        If stream=True, reads response in chunks but returns full body (for large payloads).
        """
        predicates = predicates or {}
        path = build_query_path(
            controller,
            class_name,
            predicates,
            format=format,
            orderby=orderby,
            limit=limit,
            offset=offset,
            distinct=distinct,
            metadata=metadata,
            emptyresult=emptyresult,
            download=download,
        )
        full_url = urljoin(self._settings.base_url.rstrip("/") + "/", path)
        # Redacted URL for logging/output (no secrets in path typically)
        source_url = full_url

        resp = self.get(path, stream=stream)
        content_type = resp.headers.get("content-type", "").split(";")[0].strip()
        if stream and resp.iter_bytes:
            chunks: list[bytes] = []
            for chunk in resp.iter_bytes():
                chunks.append(chunk)
            body = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
        else:
            body = (resp.text if resp.encoding else resp.content.decode("utf-8", errors="replace"))

        # Normalize line endings
        if "\r\n" in body:
            body = body.replace("\r\n", "\n")

        return resp.status_code, content_type, body, source_url

    def modeldef(self, controller: str, class_name: str) -> list[dict[str, Any]]:
        """GET modeldef for class; returns list of field dicts (Field, Type, Null, Default)."""
        path = f"{controller}/modeldef/class/{class_name}"
        resp = self.get(path, stream=False)
        if resp.status_code != 200:
            resp.read()
            raise SpaceTrackAuthError(f"modeldef failed: {resp.status_code}")
        data = resp.json()
        if isinstance(data, dict) and "data" in data:
            return data["data"]
        return []

    def close(self) -> None:
        self._client.close()


def _parse_modeldef_fields(data: list[dict]) -> list[dict]:
    """Parse modeldef 'data' into list of predicate info (name, type, nullable, default, values)."""
    type_re = re.compile(r"(\w+)")
    enum_re = re.compile(r"enum\s*\(\s*'(\w+)'")
    result = []
    for field in data:
        name = (field.get("Field") or "").lower()
        full_type = field.get("Type") or "str"
        type_match = type_re.match(full_type)
        type_name = type_match.group(1) if type_match else "str"
        nullable = (field.get("Null") or "").upper() == "YES"
        default = field.get("Default")
        pred = {
            "name": name,
            "type": type_name.lower() if type_name in ("int", "float", "str", "enum") else type_name,
            "nullable": nullable,
            "default": default,
        }
        if "enum" in full_type.lower():
            pred["values"] = list(re.findall(r"'(\w+)'", full_type))
        result.append(pred)
    return result
