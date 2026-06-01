"""CLI tests: arg parsing, config loading, end-to-end with a mocked endpoint."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
import respx

from secreview.cli import _parse_args, _print_summary, main
from secreview.config import RunConfig, load_config


# ----------------------------- arg parsing ----------------------------- #


def test_requires_repo_and_config() -> None:
    with pytest.raises(SystemExit):
        _parse_args([])


def test_parses_minimal_args(tmp_path: Path) -> None:
    args = _parse_args(["--repo", str(tmp_path), "--config", "x.toml"])
    assert args.repo == tmp_path
    assert args.config == Path("x.toml")
    assert args.quiet is False


def test_quiet_flag(tmp_path: Path) -> None:
    args = _parse_args(["--repo", str(tmp_path), "--config", "x.toml", "--quiet"])
    assert args.quiet is True


# ----------------------------- config loading ----------------------------- #


def _write_config(path: Path, **overrides) -> None:
    base = (
        '[inference]\n'
        'base_url = "http://allowed.local/v1"\n'
        'api_key = "k"\n'
        '\n'
        '[reviewer]\n'
        'model = "rmodel"\n'
        'profile = "qwen2.5-coder"\n'
        '\n'
        '[proofreader]\n'
        'model = "pmodel"\n'
        'profile = "deepseek-v2"\n'
    )
    path.write_text(base + overrides.get("extra", ""), encoding="utf-8")


def test_load_config_happy_path(tmp_path: Path) -> None:
    cfg_path = tmp_path / "s.toml"
    _write_config(cfg_path)
    cfg = load_config(cfg_path)
    assert cfg.inference.base_url == "http://allowed.local/v1"
    assert cfg.reviewer.model == "rmodel"
    assert cfg.proofreader.profile == "deepseek-v2"


def test_load_config_rejects_unknown_keys(tmp_path: Path) -> None:
    cfg_path = tmp_path / "s.toml"
    _write_config(cfg_path, extra='\n[mystery]\nfoo = "bar"\n')
    import pydantic

    with pytest.raises(pydantic.ValidationError, match="mystery"):
        load_config(cfg_path)


def test_load_config_missing_required_section(tmp_path: Path) -> None:
    """No reviewer section → clear error."""
    cfg_path = tmp_path / "s.toml"
    cfg_path.write_text(
        '[inference]\nbase_url = "http://x/"\n', encoding="utf-8"
    )
    import pydantic

    with pytest.raises(pydantic.ValidationError, match="reviewer"):
        load_config(cfg_path)


# ----------------------------- end-to-end ----------------------------- #


def _mock_response(*, tool_call: dict | None = None, content: str | None = None) -> dict:
    msg: dict = {"role": "assistant"}
    if content is not None:
        msg["content"] = content
    if tool_call is not None:
        msg["tool_calls"] = [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": tool_call["name"],
                    "arguments": json.dumps(tool_call["arguments"]),
                },
            }
        ]
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": "stop" if tool_call is None else "tool_calls",
            }
        ],
    }


@respx.mock
def test_cli_end_to_end_writes_sarif(
    tmp_path: Path, fixture_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(fixture_repo, repo)

    cfg_path = tmp_path / "s.toml"
    sarif_path = tmp_path / "out.sarif"
    cfg_path.write_text(
        '[inference]\n'
        'base_url = "http://allowed.local/v1"\n'
        'api_key = "k"\n'
        '\n'
        '[reviewer]\n'
        'model = "rmodel"\n'
        'profile = "qwen2.5-coder"\n'
        '\n'
        '[proofreader]\n'
        'model = "pmodel"\n'
        'profile = "deepseek-v2"\n'
        '\n'
        '[output]\n'
        f'sarif = "{sarif_path}"\n',
        encoding="utf-8",
    )

    # Choreograph the 4 chat-completion calls: 2 reviewer + 2 proofreader.
    responses = iter(
        [
            httpx.Response(
                200,
                json=_mock_response(
                    tool_call={
                        "name": "record_finding",
                        "arguments": {
                            "path": "db.py",
                            "line_start": 14,
                            "line_end": 19,
                            "severity": "high",
                            "kind": "sql-injection",
                            "title": "SQLi via f-string",
                            "description": "user input concatenated.",
                        },
                    }
                ),
            ),
            httpx.Response(200, json=_mock_response(content="done")),
            httpx.Response(
                200,
                json=_mock_response(
                    tool_call={
                        "name": "submit_verdict",
                        "arguments": {"verdict": "accept", "reason": "confirmed."},
                    }
                ),
            ),
            httpx.Response(200, json=_mock_response(content="done")),
        ]
    )
    respx.post("http://allowed.local/v1/chat/completions").mock(
        side_effect=lambda *_a, **_k: next(responses)
    )

    exit_code = main(["--repo", str(repo), "--config", str(cfg_path), "--quiet"])
    # Exit 1 because findings remain (one accepted finding).
    assert exit_code == 1

    sarif_doc = json.loads(sarif_path.read_text(encoding="utf-8"))
    assert sarif_doc["version"] == "2.1.0"
    [result] = sarif_doc["runs"][0]["results"]
    # A legacy free-form kind ("sql-injection") is resolved to its CWE, which
    # becomes the SARIF ruleId; the CWE is surfaced in properties too.
    assert result["ruleId"] == "CWE-89"
    assert result["properties"]["cwe"] == "CWE-89"


def test_cli_repo_must_be_dir(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    cfg_path = tmp_path / "s.toml"
    _write_config(cfg_path)
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x", encoding="utf-8")

    rc = main(["--repo", str(not_a_dir), "--config", str(cfg_path)])
    assert rc == 2
    captured = capsys.readouterr()
    assert "not a directory" in captured.err


def test_cli_config_missing(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rc = main(["--repo", str(tmp_path), "--config", str(tmp_path / "nope.toml")])
    assert rc == 2
    captured = capsys.readouterr()
    assert "config" in captured.err.lower()


def _mini_finding(sev):
    import hashlib
    from secreview.models import Finding, Severity
    return Finding(
        path="a.py", line_start=1, line_end=1, evidence="x",
        evidence_sha256=hashlib.sha256(b"x").hexdigest(),
        severity=Severity(sev), kind="k", title="t", description="d",
    )


def test_summary_reports_hidden_informational(capsys: pytest.CaptureFixture) -> None:
    _print_summary([_mini_finding("high")], dropped=0, hidden_informational=3)
    out = capsys.readouterr().out
    assert "3 informational finding(s) hidden" in out


def test_summary_no_hidden_line_when_zero(capsys: pytest.CaptureFixture) -> None:
    _print_summary([_mini_finding("high")], dropped=0, hidden_informational=0)
    out = capsys.readouterr().out
    assert "informational finding(s) hidden" not in out
