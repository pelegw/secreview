"""secreview.toml schema, loaded via tomllib + pydantic."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import Severity

ProviderKind = Literal["openai_compat", "anthropic"]


class InferenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Which provider implementation to use. `openai_compat` covers Ollama,
    # vLLM, llama.cpp, LM Studio, TGI, etc. `anthropic` uses the Anthropic
    # Messages API directly via the official SDK.
    provider: ProviderKind = "openai_compat"
    base_url: str
    api_key: str = "local"
    # Env var to read the API key from when not set above. Useful for
    # Anthropic: leave api_key as default and set ANTHROPIC_API_KEY in env.
    api_key_env: str = "ANTHROPIC_API_KEY"
    # Runtime network guard: block any HTTP request to a host other than the
    # one in base_url. Default True (this is a security tool). Disable only
    # if you have a legitimate reason — proxies, dev tunnels, or pointing
    # at a cloud API via translation layer (e.g. LiteLLM in front of
    # Anthropic).
    strict_local: bool = True


class StageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    profile: str
    turn_budget: int = 30


class ScopeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include: list[str] = Field(default_factory=lambda: ["**/*"])
    exclude: list[str] = Field(default_factory=list)


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sarif: str | None = None
    min_severity: Severity = Severity.LOW


class RunConfig(BaseModel):
    """Top-level secreview.toml schema. `extra="forbid"` everywhere so typos
    produce loud failures instead of silent fallthrough."""

    model_config = ConfigDict(extra="forbid")
    inference: InferenceConfig
    reviewer: StageConfig
    proofreader: StageConfig
    scope: ScopeConfig = Field(default_factory=ScopeConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


def load_config(path: Path | str) -> RunConfig:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return RunConfig.model_validate(data)
