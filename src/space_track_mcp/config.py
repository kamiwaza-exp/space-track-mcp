"""Configuration from environment. Never log credentials or full cookies."""

import os

from pydantic_settings import BaseSettings, SettingsConfigDict


def _redact(s: str) -> str:
    if not s or len(s) < 8:
        return "***"
    return s[:4] + "***" + s[-2:] if len(s) > 6 else "***"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SPACE_TRACK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    identity: str = ""
    password: str = ""

    def model_post_init(self, __context: object) -> None:
        """PRD §3: support SPACETRACK_USER/PASS as aliases for identity/password."""
        if not self.identity and os.environ.get("SPACETRACK_USER"):
            object.__setattr__(self, "identity", os.environ["SPACETRACK_USER"])
        if not self.password and os.environ.get("SPACETRACK_PASS"):
            object.__setattr__(self, "password", os.environ["SPACETRACK_PASS"])

    base_url: str = "https://www.space-track.org/"
    timeout_seconds: int = 60
    user_agent: str = "space-track-mcp/1.0"

    enable_class_guardrails: bool = True
    max_bytes_per_response: int = 25 * 1024 * 1024  # 25 MB
    cache_ttl_seconds: int = 6 * 3600  # 6 hours

    # Compute guardrails (propagation / Monte Carlo)
    max_sats: int = 50
    max_timesteps_per_call: int = 200_000
    max_mc_samples: int = 2000
    max_mc_total_steps: int = 10_000_000  # samples * timesteps * sats
    max_tle_horizon_days_warn: float = 7.0  # warn when projecting TLE beyond this

    def model_dump_redacted(self) -> dict:
        d = self.model_dump()
        if d.get("identity"):
            d["identity"] = _redact(d["identity"])
        if d.get("password"):
            d["password"] = "***"
        return d
