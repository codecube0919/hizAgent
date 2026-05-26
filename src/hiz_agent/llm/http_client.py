"""HTTP client helpers with SOCKS proxy compatibility."""

from __future__ import annotations

import os

import httpx

_PROXY_ENV_KEYS = (
    "ALL_PROXY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "all_proxy",
    "http_proxy",
    "https_proxy",
)


def normalize_socks_proxy_env() -> None:
    """Convert socks:// proxy URLs to socks5:// for httpx compatibility."""
    for key in _PROXY_ENV_KEYS:
        value = os.environ.get(key)
        if value and value.lower().startswith("socks://"):
            os.environ[key] = "socks5://" + value[len("socks://") :]


def build_http_clients(trust_env: bool = True) -> tuple[httpx.Client, httpx.AsyncClient]:
    """Create httpx clients that work with common local proxy setups."""
    if trust_env:
        normalize_socks_proxy_env()
        return httpx.Client(trust_env=True), httpx.AsyncClient(trust_env=True)
    return httpx.Client(trust_env=False), httpx.AsyncClient(trust_env=False)
