"""Per-model profile loading.

A profile is a tiny TOML file under src/secreview/provider/profiles/ describing
how to talk to a specific model family. The loader resolves a profile by name
(falling back to absolute path) and validates it into a `ProfileConfig`.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from ..models import ProfileConfig

_PROFILE_DIR = Path(__file__).parent / "profiles"


def load_profile(name_or_path: str) -> ProfileConfig:
    """Resolve a profile by short name (e.g. 'qwen2.5-coder') or by absolute
    path to a TOML file. Short names look in src/secreview/provider/profiles/."""
    candidates: list[Path] = []
    p = Path(name_or_path)
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(_PROFILE_DIR / f"{name_or_path}.toml")
        candidates.append(_PROFILE_DIR / name_or_path)

    for c in candidates:
        if c.is_file():
            data = tomllib.loads(c.read_text(encoding="utf-8"))
            return ProfileConfig.model_validate(data)

    available = sorted(p.stem for p in _PROFILE_DIR.glob("*.toml"))
    raise FileNotFoundError(
        f"profile {name_or_path!r} not found. Available: {', '.join(available)}"
    )


def list_profiles() -> list[str]:
    return sorted(p.stem for p in _PROFILE_DIR.glob("*.toml"))
