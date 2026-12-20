"""Runtime configuration, loaded from environment variables (prefix ``JARVIS_``) or ``.env``."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApprovalMode(StrEnum):
    """How the permission gate treats risky tools.

    * ``ask``  - confirm-level and danger-level tools wait for a human decision (default)
    * ``auto`` - confirm-level tools run, danger-level tools still ask
    * ``deny`` - anything above safe is refused outright (good for public demos)
    """

    ASK = "ask"
    AUTO = "auto"
    DENY = "deny"


# gemini-3.5-flash-lite answers a tool-using turn in ~1-2 s; measured on 2026-12-20 the
# bigger flash models took 30-70 s per turn under load, which is far too slow for voice.
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "claude": "claude-opus-5-5"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="JARVIS_", env_file=".env", extra="ignore")

    # --- brain -----------------------------------------------------------------------------
    # Which online brain to use: "gemini" (Google, GOOGLE_API_KEY) or "claude" (Anthropic).
    provider: str = "gemini"
    google_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY")
    )
    anthropic_api_key: str | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    model: str = ""  # empty = the provider's default (see DEFAULT_MODELS)
    # Tried in order when the main Gemini model is overloaded (429 / 5xx), so a busy model
    # costs a fraction of a second instead of a long wait.
    fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-helium", "gemini-3.8-flash"]
    )
    effort: str = "medium"
    max_tokens: int = 16000
    use_fallbacks: bool = True
    force_offline: bool = False
    max_agent_steps: int = 8
    tool_timeout_s: float = 30.0

    # --- storage ---------------------------------------------------------------------------
    env_path: Path = Path(".env")  # where the HUD's API-key popup saves the key
    data_dir: Path = Path("data")
    # Everyone talking to Jarvis on this computer shares one conversation, so the app window,
    # the browser and `jarvis chat` all remember the same history.
    conversation_id: str = "me"
    backups_to_keep: int = 7  # daily copies of the database in data/backups
    workspace_dir: Path = Path("data/workspace")
    plugins_dir: Path = Path("plugins")

    # --- safety ----------------------------------------------------------------------------
    approval_mode: ApprovalMode = ApprovalMode.ASK
    approval_timeout_s: float = 120.0
    shell_allowlist: list[str] = Field(
        default_factory=lambda: [
            "ls",
            "pwd",
            "echo",
            "cat",
            "head",
            "tail",
            "wc",
            "grep",
            "find",
            "date",
            "whoami",
            "uname",
            "df",
            "du",
            "python",
            "python3",
            "pip",
            "git",
            "pytest",
        ]
    )

    # --- server ----------------------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8765
    api_token: str | None = None  # when set, every API / WS call must present it
    rate_limit_per_min: int = 60

    # --- persona ---------------------------------------------------------------------------
    user_name: str = "sir"
    city: str = "London"

    @model_validator(mode="after")
    def _fill_defaults(self) -> Settings:
        self.provider = (self.provider or "gemini").strip().lower()
        if self.provider not in DEFAULT_MODELS:
            raise ValueError(f"JARVIS_PROVIDER must be one of {sorted(DEFAULT_MODELS)}")
        if not self.model:
            self.model = DEFAULT_MODELS[self.provider]
        return self

    @property
    def api_key(self) -> str | None:
        return self.google_api_key if self.provider == "gemini" else self.anthropic_api_key

    @property
    def api_key_name(self) -> str:
        return "GOOGLE_API_KEY" if self.provider == "gemini" else "ANTHROPIC_API_KEY"

    @property
    def needs_key(self) -> bool:
        """True when the HUD should ask for an API key (none set, offline not forced)."""
        return not self.api_key and not self.force_offline

    @property
    def online(self) -> bool:
        return bool(self.api_key) and not self.force_offline

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jarvis.db"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
