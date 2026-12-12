"""Settings and shared constants for Talent Scout."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4o-mini",
}

BATCH_SIZE = 25
MIN_POSTINGS_THRESHOLD = 10
MAX_BROADEN_ATTEMPTS = 2
PAGE_SIZE = 50
MAX_PAGES = 10

CONFIDENCE_THRESHOLDS: dict[str, int] = {
    "high_postings": 30,
    "medium_postings": 10,
    "high_pay": 15,
    "medium_pay": 5,
}

# Static approximate rates to USD; for indicative comparison only, not live FX.
FX_RATES_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "INR": 0.012,
    "CAD": 0.72,
    "AUD": 0.66,
    "SGD": 0.74,
    "JPY": 0.0066,
    "AED": 0.27,
}

COUNTRY_CURRENCIES: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "sg": "SGD",
    "jp": "JPY",
    "ae": "AED",
}


def default_currency_for_country(country_code: str | None) -> str:
    return COUNTRY_CURRENCIES.get((country_code or "").strip().lower(), "USD")

_PROVIDER_ENV_KEYS: dict[str, str] = {
    "gemini": "GOOGLE_API_KEY",
    "google": "GOOGLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class Settings(BaseSettings):
    """Runtime settings loaded from environment / .env (no hardcoded secrets)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "gemini"
    llm_model: str | None = None
    fallback_provider: str | None = None
    fallback_model: str | None = None
    google_api_key: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    adzuna_app_id: str | None = None
    adzuna_app_key: str | None = None
    checkpoint_db: str = "talent_scout.db"

    def api_key_for(self, provider: str | None) -> str | None:
        """Return the configured API key for a provider, or None if unset."""
        if not provider:
            return None
        key_by_provider = {
            "gemini": self.google_api_key,
            "google": self.google_api_key,
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
        }
        return key_by_provider.get(provider.strip().lower())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
