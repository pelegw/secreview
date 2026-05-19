# secreview

LLM-driven code security review. Replaces SAST with a two-stage agentic pipeline: a **reviewer** finds candidate vulnerabilities, then a **proofreader** re-verifies each one against the cited code before it lands in the report. Strictly local inference by default — no source or findings leave the machine. Cloud Claude is available as an opt-in for teams that want it.

**Outputs:** SARIF 2.1.0 (every IDE / CI viewer reads it) plus a human-readable summary on stdout.

**Design plan:** [`docs/DESIGN.md`](docs/DESIGN.md) — the architectural rationale and milestone-by-milestone construction notes. Read this before changing the harness shape.

---

## Quick start

### Local (default)

```bash
# 1. System deps
sudo apt install ripgrep       # or: brew install ripgrep
ollama serve                   # or vLLM, llama.cpp, LM Studio, TGI

# 2. Pull a model. Recommended starting point:
ollama pull qwen2.5-coder:32b-instruct-q4_K_M

# 3. Install secreview
uv sync                        # from a checkout
# or: uv tool install --from . secreview

# 4. Configure
cp secreview.example.toml secreview.toml
# Edit base_url and model names to match your inference server.

# 5. Run
secreview --repo /path/to/code --config secreview.toml
```

### Claude (cloud)

```bash
export ANTHROPIC_API_KEY=sk-ant-...

# In secreview.toml:
#   [inference]
#   provider = "anthropic"
#   base_url = "https://api.anthropic.com"
#   api_key = "local"        # sentinel — reads ANTHROPIC_API_KEY from env
#
#   [reviewer]
#   model = "claude-opus-4-7"
#   profile = "claude-opus-4-7"
#
#   [proofreader]
#   model = "claude-sonnet-4-6"
#   profile = "claude-sonnet-4-6"

secreview --repo /path/to/code --config secreview.toml
```

The Anthropic provider uses prompt caching by default — system prompt + tool schemas are cached so each turn after the first costs roughly 10% of base input tokens for those bytes.

---

## How it works

```
┌─────────────────────────────────────────────────────────────────────┐
│                              repo files                              │
└─────┬───────────────────────────────────────────────────────────────┘
      │ scope-filtered (gitignore-style globs)
      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Reviewer stage                                                      │
│  - read_file, read_function, grep, find_callers, find_files, list_dir │
│  - record_finding writes to a sink with sha256(cited_lines)          │
│  - agent loop runs until model emits no tool calls or budget hits    │
└─────┬───────────────────────────────────────────────────────────────┘
      │ list[Finding]
      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Hash-staleness gate                                                 │
│  - re-read cited lines, compare hash                                 │
│  - mismatch → auto-reject (file changed since record_finding)        │
└─────┬───────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Proofreader stage (once per finding)                                │
│  - same exploration tools                                            │
│  - submit_verdict (accept / reject / downgrade) is a TERMINATOR      │
│    tool — first call exits the loop                                  │
│  - silent proofreader = auto-reject (conservative default)           │
└─────┬───────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Output: SARIF 2.1.0 + human summary                                 │
│  - findings filtered by min_severity                                 │
│  - exit 1 if any findings remain, exit 0 if none                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Read-only tools, by design

The agent has **seven read-only tools** (`read_file`, `read_function`, `list_dir`, `grep`, `find_callers`, `find_files`, `record_finding`) plus `submit_verdict` for the proofreader. There is no `write_file` and no `bash`. This is the load-bearing security property — secreview is safe to point at any repo because the agent fundamentally cannot mutate state, run code, or call out to anything.

### Scaling to big repos

On a multi-GB codebase the agent will burn turns enumerating `node_modules/`, vendored deps, generated code, and lockfiles unless you scope it. The `[scope]` section in `secreview.toml` is **load-bearing, not optional** at this size — see `secreview.example.toml` for a comprehensive default exclude list covering JS/TS/Python/Go/Rust/Java/Ruby/PHP ecosystems.

Tools designed for big-repo exploration:

- **`find_files`** wraps `rg --files` — millisecond filename lookup across multi-GB repos without recursive `list_dir`. The agent uses it to answer "where is the auth module" / "show me all *.go in service/" type queries.
- **`list_dir`** shows file sizes and directory entry counts, so the model can tell a 3-file directory from a 12,000-file directory before drilling in. Pass `depth=2` or `depth=3` for a tree slice instead of a single level.
- **`read_file`** caps at 500KB / 10K lines per call. Larger files come back as **head + tail** with a truncation marker that tells the model the file's total line count and how to read the omitted middle via `line_start`/`line_end`. The hard ceiling is 50MB — past that, the tool refuses (you almost certainly don't want the model reasoning about a 200MB SQL dump).
- **`grep`** defaults to `--max-filesize 1M` so it skips minified bundles, lockfiles, and generated SQL. Override per call with the `max_filesize` arg if you actually need to scan a huge file.

### Per-stage models

The `[reviewer]` and `[proofreader]` config sections take independent `model` and `profile` settings. Use different models per stage to reduce the "proofreader rubber-stamps its own reviewer" risk — Qwen reviewer + DeepSeek proofreader, or Opus reviewer + Sonnet proofreader, etc.

---

## Configuration reference

See `secreview.example.toml` for the canonical schema. Fields summary:

| Section | Field | Default | Purpose |
|---|---|---|---|
| `[inference]` | `provider` | `"openai_compat"` | `"openai_compat"` for local servers; `"anthropic"` for Claude API. |
| | `base_url` | required | OpenAI-compatible endpoint, or `https://api.anthropic.com`. |
| | `api_key` | `"local"` | Sentinel for "read from env"; or a literal key. |
| | `api_key_env` | `"ANTHROPIC_API_KEY"` | Env var name when `api_key="local"`. |
| | `strict_local` | `true` | Runtime egress guard. Blocks any HTTP request to a host other than `base_url`. See *Network egress guard* below. |
| `[reviewer]` | `model` | required | Model ID the inference server exposes. |
| | `profile` | required | Per-model profile (TOML in `src/secreview/provider/profiles/`). |
| | `turn_budget` | `30` | Reviewer hard cap on agent turns. |
| `[proofreader]` | (same as reviewer) | | Defaults to `turn_budget=30`; consider 10-15 for cost. |
| `[scope]` | `include` | `["**/*"]` | gitignore-style globs the agent CAN read. |
| | `exclude` | `[]` | gitignore-style globs the agent CANNOT read (precedence over include). |
| `[output]` | `sarif` | unset | Path to write SARIF 2.1.0 to. |
| | `min_severity` | `"low"` | Drop findings below this level. |

### Bundled profiles

`src/secreview/provider/profiles/*.toml` — pre-tuned per-model behavior:

| Profile | Provider | Notes |
|---|---|---|
| `qwen2.5-coder` | openai_compat | Native tool calling. Reviewer-friendly. |
| `qwen3.6` | openai_compat | Qwen 3.6 MoE family. Tested at scale on the fixture repo. |
| `deepseek-v2` | openai_compat | DeepSeek-Coder-V2. Native tool calling. |
| `llama-3.3` | openai_compat | Llama 3.3 70B Instruct. |
| `claude-opus-4-7` | anthropic | Adaptive thinking, effort=`xhigh`, system+tools cached. |
| `claude-sonnet-4-6` | anthropic | Adaptive thinking, effort=`medium`. Pair with Opus as decorrelated proofreader. |

Each profile is one TOML file; copying and tweaking them is the supported way to support a new model. The schema is in `src/secreview/models.py` (`ProfileConfig`).

---

## Network egress guard

Default-on. The provider installs an `httpx.AsyncBaseTransport` subclass (`AllowlistTransport`) that blocks any HTTP request to a host other than the one in `base_url`. Loopback aliases (`localhost`, `127.0.0.1`, `::1`) are treated as equivalent. Set `strict_local = false` to disable (proxies, dev tunnels, unusual setups).

What this catches: a future dep that adds telemetry via httpx, a typo in `base_url` that ends up pointing somewhere public, an accidentally introduced phone-home in some new code.

What it doesn't catch: anything that bypasses httpx (raw sockets, urllib). Different threat model — vet your deps.

---

## Development

```bash
uv sync
uv run pytest                  # Tier 1: unit + fast integration, no LLM (~3s)
uv run pytest -m replay        # Tier 2: replay recorded model transcripts
uv run pytest -m live          # Tier 3: hits a real local model (nightly only)
```

### Test tiers

**Tier 1** is the bulk of the test suite. All providers are mocked via `respx` (HTTP layer) or `ScriptedProvider` (the harness layer). No LLM in the loop. Catches every bug in the loop, tools, parsers, SARIF emission, config parsing, and provider translation.

**Tier 2** loads recorded model transcripts from `tests/fixtures/transcripts/<model>/<scenario>.json` and replays them through the real loop + pipeline. Catches regressions in the loop / pipeline / tool implementations that would change how the recorded turns are consumed. Runs in milliseconds — no network.

To record a new transcript:

```bash
uv run python -m secreview.dev.record_transcripts \
    --base-url http://localhost:8080/v1 \
    --model <model-id> --profile <profile-name> --scenario smoke
```

**Tier 3** is an end-to-end smoke against a live local model. Slow, requires a running inference server, intentionally not run by default. See `scripts/smoke_test.py`.

```bash
uv run python scripts/smoke_test.py \
    --base-url http://localhost:8080/v1 \
    --model <model-id> \
    --profile <profile-name>
```

The smoke script outputs precision/recall against the planted-vuln fixture at `tests/fixtures/repo/` and saves a full transcript to `scripts/smoke_transcript.json`.

### Evaluation targets

`eval_targets/` (gitignored) holds intentionally-vulnerable open-source apps for real-world precision/recall measurement beyond the small fixture. See `eval_targets/README.md` for what's there and what each one tests.

---

## Limitations and trade-offs

- **`read_function` is Python-only.** Uses stdlib `ast`. For JS/TS/Go/Java, the model falls back to `read_file`, which works but burns more context. Tree-sitter integration is on the roadmap.
- **`rg` is a hard dep** for the `grep` and `find_callers` tools. If missing, those two tools degrade gracefully — they emit a clear error and the model uses other tools. Install ripgrep on every machine running secreview.
- **Streaming-style local servers vary.** Profiles cover Qwen 2.5 Coder, Qwen 3.6, DeepSeek-V2, and Llama 3.3 today. Adding a new model family means writing a profile (~10 lines) and verifying tool-call grammar against the recorded transcripts.
- **Findings are model-quality-bounded.** secreview surfaces what the model can see. If the model misses a vulnerability class, secreview misses it. Re-run with a different model or higher effort if precision/recall on a benchmark slips.

---

## Reporting a false positive

If the proofreader accepted a finding it shouldn't have:

1. Note the SARIF result's `properties.proofreadReason` — it's the model's stated justification.
2. Check the `properties.evidenceSha256` against the file. If it mismatches, the finding is stale; re-run.
3. If genuinely a false positive, file an issue with: the SARIF result block, the model + profile used, and (if possible) the recorded transcript that produced it.

---

## File layout

```
src/secreview/
  cli.py                    # argparse entry point + provider dispatch
  config.py                 # secreview.toml schema (pydantic)
  loop.py                   # agent loop
  pipeline.py               # reviewer → proofreader orchestrator
  models.py                 # Finding, Message, ProfileConfig, etc.
  scope.py                  # gitignore-style include/exclude
  findings/sarif.py         # SARIF 2.1.0 emission
  provider/
    openai_compat.py        # Ollama / vLLM / llama.cpp / LM Studio / TGI
    anthropic_native.py     # Anthropic Messages API
    network_guard.py        # AllowlistTransport — runtime egress block
    replay.py               # ReplayProvider for Tier 2 tests
    profiles/*.toml         # per-model behavior tuning
  recipes/
    reviewer.yaml           # reviewer system prompt + budget
    proofreader.yaml        # proofreader system prompt + budget
  tools/                    # the seven read-only tools + submit_verdict
  dev/
    recording.py            # RecordingProvider for capturing live runs
    record_transcripts.py   # CLI helper for Tier 2 fixture refresh
tests/
  fixtures/
    repo/                   # tiny planted-vuln fixture (5 vulns, 3 decoys)
    transcripts/<model>/    # recorded model responses for Tier 2 replay
    sarif-2.1.0-schema.json # official SARIF schema (for validation tests)
scripts/
  smoke_test.py             # Tier 3: end-to-end against a live model
eval_targets/               # (gitignored) intentionally-vulnerable apps
```
