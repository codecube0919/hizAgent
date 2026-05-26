"""Tests for HTTP client proxy normalization."""

import os

import httpx

from hiz_agent.llm.http_client import build_http_clients, normalize_socks_proxy_env


def test_normalize_socks_proxy_env_converts_scheme(monkeypatch) -> None:
    """socks:// should be converted to socks5:// for httpx."""
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:7897/")
    normalize_socks_proxy_env()
    assert os.environ["ALL_PROXY"] == "socks5://127.0.0.1:7897/"


def test_build_http_clients_accepts_socks_proxy(monkeypatch) -> None:
    """Client creation should not fail when socks proxy env is set."""
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:7897/")
    sync_client, async_client = build_http_clients(trust_env=True)
    try:
        assert isinstance(sync_client, httpx.Client)
        assert isinstance(async_client, httpx.AsyncClient)
    finally:
        sync_client.close()
