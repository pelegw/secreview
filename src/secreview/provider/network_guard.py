"""Runtime network egress guard.

`AllowlistTransport` wraps an httpx transport and rejects any request to a
host that isn't on the configured allowlist. Used by `OpenAICompatProvider`
to enforce that the harness only ever talks to the `base_url` host the team
configured. Catches accidental egress from future deps that take a hard
dependency on httpx and start phoning home.

It does NOT catch egress that bypasses httpx (raw sockets, urllib, etc.).
That's a different threat model — vet your deps.
"""

from __future__ import annotations

import httpx

# Loopback aliases that should be considered equivalent. If the user
# configures `base_url=http://localhost:8080`, we also allow 127.0.0.1 and
# ::1 in case DNS or the SDK normalizes between them.
_LOOPBACK_ALIASES: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


class EgressBlockedError(httpx.HTTPError):
    """Raised by AllowlistTransport when a request targets a non-allowed host.

    Subclasses HTTPError so the openai SDK wraps it as an APIError, which
    our provider already maps to ProviderError. The team sees a clear
    explanation, not a cryptic stack trace.
    """


class AllowlistTransport(httpx.AsyncBaseTransport):
    """Wraps `inner` and refuses to forward requests outside `allowed_hosts`."""

    def __init__(
        self,
        allowed_hosts: set[str] | frozenset[str],
        inner: httpx.AsyncBaseTransport,
    ) -> None:
        self._allowed = frozenset(allowed_hosts)
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = (request.url.host or "").lower()
        if host not in self._allowed:
            raise EgressBlockedError(
                f"secreview blocked an HTTP request to {host!r}. "
                f"Only the configured inference host(s) are allowed: "
                f"{sorted(self._allowed)}. "
                "If this was intentional, change `inference.base_url` in "
                "secreview.toml; if not, a dependency may be trying to send "
                "data outside your machine. To disable this guard, set "
                "`inference.strict_local = false`."
            )
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def allowed_hosts_for(base_url: str) -> set[str]:
    """Compute the allowlist from a configured base_url. Includes loopback
    aliases when the base_url host is itself a loopback alias."""
    parsed = httpx.URL(base_url)
    host = (parsed.host or "").lower()
    if not host:
        raise ValueError(f"could not extract host from base_url={base_url!r}")
    allowed = {host}
    if host in _LOOPBACK_ALIASES:
        allowed |= _LOOPBACK_ALIASES
    return allowed


def guarded_async_client(
    base_url: str, *, inner: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    """Construct an httpx.AsyncClient whose transport blocks any host
    outside `base_url`'s allowlist. Pass the result to
    `openai.AsyncOpenAI(http_client=...)`."""
    transport = AllowlistTransport(
        allowed_hosts=allowed_hosts_for(base_url),
        inner=inner or httpx.AsyncHTTPTransport(),
    )
    return httpx.AsyncClient(transport=transport)
