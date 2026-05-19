"""Profile-loader tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from secreview.provider import list_profiles, load_profile


def test_lists_shipped_profiles() -> None:
    profiles = list_profiles()
    assert "qwen2.5-coder" in profiles
    assert "deepseek-v2" in profiles
    assert "llama-3.3" in profiles


def test_loads_shipped_profile() -> None:
    p = load_profile("qwen2.5-coder")
    assert p.name == "qwen2.5-coder"
    assert p.tool_call_style == "native_json"
    assert p.temperature == 0.0
    assert p.system_prompt_extra.strip().startswith("You are")


def test_loads_by_absolute_path(tmp_path: Path) -> None:
    f = tmp_path / "custom.toml"
    f.write_text(
        'name = "custom"\ntool_call_style = "hermes"\ntemperature = 0.2\n',
        encoding="utf-8",
    )
    p = load_profile(str(f.resolve()))
    assert p.name == "custom"
    assert p.tool_call_style == "hermes"
    assert p.temperature == 0.2


def test_missing_profile_raises() -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_profile("this-model-does-not-exist")


def test_unknown_tool_call_style_rejected(tmp_path: Path) -> None:
    f = tmp_path / "bad.toml"
    f.write_text('name = "x"\ntool_call_style = "telepathy"\n', encoding="utf-8")
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        load_profile(str(f.resolve()))
