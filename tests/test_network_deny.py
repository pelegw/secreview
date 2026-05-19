"""Network-egress regression gate.

A unit test that proves the OpenAI provider only talks to the configured
endpoint. Implementation: `@respx.mock` raises on any unmatched request, so
if anything in the openai SDK / our code reaches for an unexpected host,
this test fails noisily.

The test exercises the real `OpenAICompatProvider` over a real `httpx`
transport. If you add a dependency that phones home, this will catch it.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from secreview.cli import main
from secreview.models import Message, ProfileConfig
from secreview.provider import OpenAICompatProvider, ProviderError
from secreview.tools import ReadFile

_BASE = "http://only-allowed.local/v1"
_PROFILE = ProfileConfig(name="t", tool_call_style="native_json")


def _stop_response() -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "done"},
                "finish_reason": "stop",
            }
        ],
    }


@respx.mock
async def test_provider_does_not_egress_outside_configured_host(tmp_path: Path) -> None:
    """Only the configured host has a registered mock; any other host would
    raise (respx blocks unmocked requests under @respx.mock). The fact that
    this test passes means we successfully called only the allowed host."""
    respx.post(f"{_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_stop_response())
    )
    p = OpenAICompatProvider(base_url=_BASE, api_key="local")
    out = await p.complete(
        model="m",
        profile=_PROFILE,
        messages=[Message(role="user", content="x")],
        tools=[ReadFile(tmp_path)],
    )
    assert out.content == "done"


@respx.mock
def test_cli_end_to_end_does_not_egress(tmp_path: Path) -> None:
    """Drive the whole CLI through respx with a single allowed host."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "x.py").write_text("x = 1\n", encoding="utf-8")

    cfg_path = tmp_path / "s.toml"
    cfg_path.write_text(
        '[inference]\n'
        f'base_url = "{_BASE}"\n'
        'api_key = "k"\n'
        '\n'
        '[reviewer]\n'
        'model = "r"\n'
        'profile = "qwen2.5-coder"\n'
        '\n'
        '[proofreader]\n'
        'model = "p"\n'
        'profile = "deepseek-v2"\n',
        encoding="utf-8",
    )

    # Reviewer says "done" immediately (no findings → no proofreader stage).
    route = respx.post(f"{_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_stop_response())
    )
    rc = main(["--repo", str(repo), "--config", str(cfg_path), "--quiet"])
    assert rc == 0  # no findings → exit 0
    assert route.called


@respx.mock
async def test_unmocked_host_is_blocked(tmp_path: Path) -> None:
    """Directly prove the gate works: with NO routes registered, any HTTP
    call must fail. We surface this as `ProviderError` (the SDK wraps the
    underlying httpx failure)."""
    p = OpenAICompatProvider(base_url="http://other.local/v1", api_key="local")
    with pytest.raises(ProviderError):
        await p.complete(
            model="m",
            profile=_PROFILE,
            messages=[Message(role="user", content="x")],
            tools=[],
        )
