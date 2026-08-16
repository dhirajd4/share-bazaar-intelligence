"""Runtime configuration, read from the environment (and optionally a .env file).

Kept deliberately small. Anything that changes how a *replay* behaves belongs in
the replay's own definition, not here — otherwise two runs of "the same" regime
silently differ because someone exported a different env var, and every eval
number downstream becomes unreproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = Path(__file__).resolve().parent / "data" / "fixtures"

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """Process-level settings. Instantiate once via `get_settings()`."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_prefix="CONTAGION_",
        extra="ignore",
    )

    model: str = "claude-opus-5"
    effort: Effort = "medium"

    # Caps thinking + response text together on claude-opus-5, so a tight
    # value truncates the answer mid-sentence rather than saving money.
    max_tokens: int = 8000

    @property
    def api_key(self) -> str | None:
        """The Anthropic key, if one is configured.

        Read via the SDK's own resolution order rather than being required
        here — an unset ANTHROPIC_API_KEY does not mean "no credentials"
        (an `ant auth login` profile also works), so we let the SDK decide
        and only use this to pick a helpful error message.
        """
        import os

        return os.environ.get("ANTHROPIC_API_KEY") or None


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the process-wide settings, constructing them on first use."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
