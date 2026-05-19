"""Runtime network-guard tests.

These prove the egress guard actually blocks at runtime — not just under
respx mocking. Complement to test_network_deny.py (which uses respx alone
and only catches code paths that hit the mock).
"""

from __future__ import annotations

import httpx
import pytest

from secreview.models import Message, ProfileConfig
from secreview.provider import OpenAICompatProvider
from secreview.provider.network_guard import (
    AllowlistTransport,
    EgressBlockedError,
    allowed_hosts_for,
    guarded_async_client,
)


# ----------------------------- allowlist computation ----------------------------- #


def test_allowed_hosts_for_simple_host() -> None:
    assert allowed_hosts_for("http://example.local/v1") == {"example.local"}


def test_allowed_hosts_for_https_and_port() -> None:
    assert allowed_hosts_for("https://api.example.com:8443/v1") == {"api.example.com"}


def test_allowed_hosts_for_loopback_includes_aliases() -> None:
    """`localhost` and `127.0.0.1` should be interchangeable — the SDK or DNS
    may normalize one to the other and we don't want surprise blocks."""
    for url in (
        "http://localhost:8080/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
    ):
        allowed = allowed_hosts_for(url)
        assert {"localhost", "127.0.0.1", "::1"} <= allowed


def test_allowed_hosts_for_invalid_url() -> None:
    with pytest.raises(ValueError, match="could not extract host"):
        allowed_hosts_for("not-a-url")


# ----------------------------- transport behavior ----------------------------- #


async def test_transport_blocks_disallowed_host() -> None:
    """The headline guarantee: request to a non-allowed host raises before
    any actual network IO happens."""
    transport = AllowlistTransport({"allowed.local"}, httpx.AsyncHTTPTransport())
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(EgressBlockedError, match="attacker.local"):
            await client.get("http://attacker.local/")


async def test_transport_allows_configured_host() -> None:
    """And the inverse: the configured host passes through (to a downstream
    stub here; in production it'd hit the actual server)."""

    class _OkInner(httpx.AsyncBaseTransport):
        async def handle_async_request(self, _req):  # type: ignore[override]
            return httpx.Response(200, json={"ok": True})

    transport = AllowlistTransport({"allowed.local"}, _OkInner())
    async with httpx.AsyncClient(transport=transport) as client:
        resp = await client.get("http://allowed.local/")
        assert resp.status_code == 200


async def test_transport_loopback_aliases_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configured `localhost` allows `127.0.0.1` and vice versa."""

    class _OkInner(httpx.AsyncBaseTransport):
        async def handle_async_request(self, _req):  # type: ignore[override]
            return httpx.Response(200)

    # Allowlist computed from localhost includes 127.0.0.1.
    transport = AllowlistTransport(
        allowed_hosts_for("http://localhost:8080/v1"), _OkInner()
    )
    async with httpx.AsyncClient(transport=transport) as client:
        assert (await client.get("http://localhost/")).status_code == 200
        assert (await client.get("http://127.0.0.1/")).status_code == 200


# ----------------------------- provider integration ----------------------------- #


async def test_provider_blocks_egress_when_strict_local_true() -> None:
    """OpenAICompatProvider with strict_local=True (default) installs the
    guard. A request to a non-allowed host raises EgressBlockedError when
    we drive its httpx client directly."""
    p = OpenAICompatProvider(
        base_url="http://allowed.local/v1", api_key="k", strict_local=True
    )
    # Pluck the inner httpx client from the openai SDK and hit a disallowed host.
    inner = p._client._client  # type: ignore[attr-defined]
    with pytest.raises(EgressBlockedError, match="attacker.local"):
        await inner.get("http://attacker.local/")


async def test_provider_no_guard_when_strict_local_false() -> None:
    """Opt-out: strict_local=False uses a vanilla client (no AllowlistTransport)."""
    p = OpenAICompatProvider(
        base_url="http://allowed.local/v1", api_key="k", strict_local=False
    )
    inner = p._client._client  # type: ignore[attr-defined]
    # No guard installed → request to other host hits the network and fails
    # with a normal connection error (NOT EgressBlockedError).
    with pytest.raises(httpx.HTTPError) as excinfo:
        await inner.get("http://this-host-does-not-exist.invalid/")
    assert not isinstance(excinfo.value, EgressBlockedError)


def test_guarded_client_returns_async_client() -> None:
    """Sanity: guarded_async_client is constructable from a base_url alone."""
    client = guarded_async_client("http://localhost:8080/v1")
    assert isinstance(client, httpx.AsyncClient)
    assert isinstance(client._transport, AllowlistTransport)  # type: ignore[attr-defined]
