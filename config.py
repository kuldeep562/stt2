"""
config.py — Centralised settings for the Clinical Consultation Extraction Backend.

All tuneable values live here and are read from environment variables (or a
.env file via python-dotenv).  Hard-coding values directly in app1.py is
intentionally avoided so that different deployment environments (dev / staging /
production) can be configured without touching source code.

Usage
-----
    from config import settings
    settings.ollama_model        # "gemma3:4b"
    settings.allowed_origins     # ["https://app.example.com"]
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

# ---------------------------------------------------------------------------
# Optional: load a .env file when running locally.
# python-dotenv is a soft dependency — the app still works without it.
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _csv(env_key: str, default: str) -> List[str]:
    """Read a comma-separated env var and return a list of stripped strings."""
    raw = os.environ.get(env_key, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


class Settings:
    # ── LLM / Ollama ─────────────────────────────────────────────────────────
    ollama_model: str       = os.environ.get("OLLAMA_MODEL",       "gemma3:4b")
    ollama_api_url: str     = os.environ.get("OLLAMA_URL",         "http://localhost:11434/api/generate")
    ollama_num_parallel: int = int(os.environ.get("OLLAMA_NUM_PARALLEL", "1"))

    llm_timeout_sec: int    = int(os.environ.get("LLM_TIMEOUT_SEC",  "400"))
    llm_max_retries: int    = int(os.environ.get("LLM_MAX_RETRIES",  "2"))
    llm_num_predict: int    = int(os.environ.get("LLM_NUM_PREDICT",  "2000"))
    llm_num_ctx: int        = int(os.environ.get("LLM_NUM_CTX",      "6144"))

    # ── Server ────────────────────────────────────────────────────────────────
    host: str               = os.environ.get("HOST",  "0.0.0.0")
    port: int               = int(os.environ.get("PORT", "6001"))

    # TLS — optional; if either file is missing TLS is disabled.
    # In production prefer a reverse proxy (nginx / Caddy) for TLS termination.
    # Default to None so tls_enabled correctly detects missing certs.
    ssl_certfile: str | None = os.environ.get("SSL_CERTFILE") or None
    ssl_keyfile:  str | None = os.environ.get("SSL_KEYFILE")  or None

    # ── Security ──────────────────────────────────────────────────────────────
    # Comma-separated list of allowed CORS origins.
    # Use "*" ONLY for fully internal/local deployments.
    # Example: ALLOWED_ORIGINS=https://app.example.com,https://admin.example.com
    allowed_origins: List[str] = _csv(
        "ALLOWED_ORIGINS",
        os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:6001"),
    )

    # API key for protecting all endpoints.
    # Set API_KEY to a long random string in production.
    # Leave blank to disable auth (dev / fully private networks only).
    api_key: str = os.environ.get("API_KEY", "")

    # Header name that clients must set when API_KEY is configured.
    api_key_header: str = os.environ.get("API_KEY_HEADER", "X-API-Key")

    # ── Queuing ────────────────────────────────────────────────────────────────
    max_queue_size: int     = int(os.environ.get("MAX_QUEUE_SIZE",    "200"))
    ping_interval_sec: int  = int(os.environ.get("PING_INTERVAL_SEC", "10"))

    # Maximum consultation text length accepted (chars).
    # Prevents runaway LLM calls from excessively long inputs.
    max_input_chars: int    = int(os.environ.get("MAX_INPUT_CHARS", "20000"))

    # ── Benchmarks ────────────────────────────────────────────────────────────
    benchmark_root: Path    = Path(os.environ.get("BENCHMARK_ROOT", "benchmarks"))

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str          = os.environ.get("LOG_LEVEL", "INFO").upper()
    log_format: str         = os.environ.get("LOG_FORMAT", "text")  # "text" or "json"

    # ── Paths ─────────────────────────────────────────────────────────────────
    ui_dir: str             = os.environ.get("UI_DIR", "ui")
    icd_xml_path: str       = os.environ.get("ICD_XML_PATH", "icd102019en.xml")

    # ── LLM Provider ──────────────────────────────────────────────────────────
    # LLM_PROVIDER controls which backend is used at startup.
    # Valid values: "ollama" (local) | "openai" (any OpenAI-compatible API)
    # Can be switched at runtime via POST /provider {"provider": "ollama"|"openai"}
    llm_provider: str       = os.environ.get("LLM_PROVIDER", "ollama").lower()

    # OpenAI-compatible API settings.
    # OPENAI_BASE_URL can point to OpenAI, Groq, Together AI, Mistral, etc.
    # Leave OPENAI_API_KEY blank — the app will reject OpenAI requests without it.
    openai_api_key: str     = os.environ.get("OPENAI_API_KEY",  "")
    openai_base_url: str    = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    openai_model: str       = os.environ.get("OPENAI_MODEL",    "gpt-4o-mini")

    # ── Derived helpers ───────────────────────────────────────────────────────
    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    @property
    def tls_enabled(self) -> bool:
        if not self.ssl_certfile or not self.ssl_keyfile:
            return False
        return Path(self.ssl_certfile).exists() and Path(self.ssl_keyfile).exists()

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key)


settings = Settings()
