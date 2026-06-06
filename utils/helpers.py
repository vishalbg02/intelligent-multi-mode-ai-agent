"""
Small, dependency-free helpers used across the project.
"""

import os
from dotenv import load_dotenv

# Load variables from a local .env file if present. Safe to call repeatedly.
load_dotenv()


def get_env(key: str, default: str | None = None) -> str | None:
    """Return the environment variable `key`, falling back to `default`."""
    return os.getenv(key, default)


def require_env(key: str) -> str:
    """Return the environment variable `key`, raising if it is missing."""
    value = os.getenv(key)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value
