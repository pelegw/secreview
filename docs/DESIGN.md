# Plan: Build a dedicated harness for local-LLM security review

## Context

You're building a **productized** code-security-review tool to replace SAST. Constraints:

- **Strictly local inference.** No source or findings leave the machine. Rules out Claude Code as the runtime.
- **Single model per stage, swappable.** Different local models for different repos/users.
- **Two-stage pipeline.** Reviewer model produces findings → proofreader model critiques each finding against the cited code.
- **Agentic.** Both stages must read files, grep, follow imports — not single-shot per chunk.
- **Local models you target ship with ≥256k context.** Big enough that agentic exploration is viable without aggressive summarization; the harness can afford to keep evidence in-window.
- **Distribution scope: team-level, not commercial.** Install path is `uv tool install` / `pipx`, not single-binary cross-compile. Polish budget is lower; correctness budget is unchanged.
- **Language: Python.** Decided.

This plan lays out the shape of that harness, the sequence to build it in, and the things you must not reinvent.

## Architecture

Five layers, each replaceable independently.

```
┌─────────────────────────────────────────────────────────┐
│ CLI / TUI                  (textual; streams tokens,    │
│                             tool calls, finding count)  │
├─────────────────────────────────────────────────────────┤
│ Pipeline orchestrator      (reviewer recipe → findings  │
│                             → proofreader recipe)       │
├─────────────────────────────────────────────────────────┤
│ Agent loop                 (tool-call parse, execute,   │
│                             feed back, turn budget)     │
├──────────────────┬──────────────────────────────────────┤
│ Tools (read-only)│ Provider                             │
│ - read_file      │ - openai SDK pointed at local        │
│ - read_function  │   server (Ollama, llama.cpp, vLLM,   │
│ - grep           │   LM Studio, TGI)                    │
│ - find_callers   │ - per-model profile (tool grammar,   │
│ - list_dir       │   temp, stop tokens)                 │
│ - record_finding │                                      │
└──────────────────┴──────────────────────────────────────┘
```

**Why read-only tools.** Sandbox question disappears. No `write_file`, no `bash`. The agent reads the codebase and emits findings — that's it.

**Why the OpenAI SDK as the provider.** Ollama, llama.cpp's server, vLLM, LM Studio, and TGI all expose OpenAI-compatible HTTP. The `openai` Python SDK with `base_url=...` covers 95% of local-inference setups for free. Don't roll your own HTTP+SSE parser.

## Sequence (build the risky bits first)

The point of this ordering is to surface "does the tool loop actually work on local models" before you've sunk weeks into a TUI.

### Milestone 0 — Smoke test (½ day, throwaway)

Single Python file, ~150 lines, no package structure. Goal: prove that your candidate local models will reliably produce structured tool calls and structured findings on a vulnerable codebase. Validates the entire premise before you build the harness proper.

- Pick 2–3 candidate models (e.g. Qwen2.5-Coder-32B, DeepSeek-Coder-V2, Llama-3.3-70B-Instruct)
- One prompt: "list authn bugs in this directory; call `read_file(path)` to look at code; emit findings as JSON"
- Run against [DVWA](https://github.com/digininja/DVWA) or [WebGoat](https://github.com/WebGoat/WebGoat)
- Measure: tool-call malformed rate, finding-schema malformed rate, true positives vs known vulns

**Gate:** If even one model can't hit ~95% well-formed tool calls and ~90% well-formed findings, the tool is dead in the water on that model — and you've learned this in a day, not a quarter. Adjust prompts, switch models, or add a constrained-decoding layer (vLLM with `guided_json`, llama.cpp grammar) before continuing.

**Capture artifacts.** Save the full request/response transcripts from this milestone — they become the replay fixtures for the loop tests in Milestone 1.

### Milestone 1 — Agent loop + provider + tools (no TUI yet)

A CLI (`python -m secreview run --repo <path> --model <id> --prompt-file <path>`) that runs the agentic loop to completion, dumping findings as JSON to stdout. No streaming UI yet — just `print` to stderr for progress. Use `uv` for dependency management; pin Python in `pyproject.toml`.

Components:
- `Provider` Protocol + OpenAI-SDK-backed impl (`openai.OpenAI(base_url=..., api_key="local")`). Async via `openai.AsyncOpenAI` so the loop is `async def`.
- `Tool` Protocol + the six tools above. `record_finding` appends to an in-memory `list[Finding]` (pydantic models), not the model's response stream.
- Loop: send messages → parse response → execute tool calls (await `asyncio.gather` if the model emits multiple) → append results → repeat until model emits no tool calls or hits turn budget.
- Per-model profile loaded from TOML via `tomllib` (tool-call style: native_json / prompted_json / hermes / xml; temperature; stop tokens).

**This is where most of the work lives.** Everything after is cosmetics and orchestration.

**Tests required to merge Milestone 1** (pytest + pytest-asyncio):
- Tool unit tests against a small committed fixture repo (`tests/fixtures/repo/`). Each tool has deterministic golden output for ≥3 inputs including edge cases (missing file, binary file, file outside repo, oversized read).
- Provider replay tests: record each Milestone 0 transcript as JSON under `tests/fixtures/provider/<model>/<scenario>.json`. Tests use `respx` to mock the HTTP layer and assert the provider parses out the same `(text, tool_calls)` tuple. **One golden file per per-model profile per tool-call style** — these catch grammar regressions when a profile is edited.
- Loop tests with a scripted mock provider: inject a sequence of model responses, assert the loop calls the expected tools, respects the turn budget, and terminates correctly on (a) model emits no tool calls, (b) budget hit, (c) malformed tool call (must repair-or-raise, not crash the process).
- Property tests on the tool-call parser via `hypothesis`: random byte strings → parser must never raise an uncaught exception, only return a typed error.
- A path-traversal test: every tool must reject `../` escapes and absolute paths outside the configured repo root.

### Milestone 2 — Two-stage pipeline

Recipes loaded from YAML, one per stage. Orchestrator invokes the reviewer recipe, collects its findings, then for each finding invokes the proofreader recipe with the finding embedded and instructions to re-verify against the code. Proofreader emits accept/reject/downgrade.

Two failure modes to design around up front:
- **Proofreader rubber-stamps when it shares a base model with reviewer.** Mitigation: config requires different model families per stage, or proofreader must quote ≥3 lines of cited code as evidence.
- **Findings reference stale line numbers.** Mitigation: `record_finding` captures `(path, line_start, line_end, sha256_of_lines)`; proofreader re-reads and verifies the hash.

**Tests required to merge Milestone 2:**
- Pipeline tests with mocked providers for both stages, on the fixture repo: assert that an injected fake finding with a wrong line hash is rejected by the proofreader; assert that a well-grounded finding survives; assert that accept/reject/downgrade are wired to the output correctly.
- Adversarial test: a scripted reviewer emits a finding citing real code but inventing a vulnerability that isn't there. Proofreader must reject. **This is the regression test for the rubber-stamp risk** — keep it green.
- A hash-staleness test: between reviewer and proofreader, the fixture file is mutated; proofreader must detect the hash mismatch and either re-fetch or reject.

### Milestone 3 — TUI

`textual`. Three panes: token stream (top), tool-call log (bottom-left), findings count + status (bottom-right). Interrupt on Ctrl-C. No approval prompts needed — tools are read-only.

If `textual` feels heavy for the use case, fall back to `rich.live` for a non-interactive streaming view. Decide after building Milestone 1 — if you find the `print`-to-stderr progress view is genuinely sufficient for the team, skip Milestone 3 entirely. This is a non-commercial team tool; polish is optional.

**Tests required to merge Milestone 3:**
- Snapshot tests on rendered frames using `textual`'s built-in `Pilot` + `syrupy` for each pane state: empty, mid-stream, tool-call-in-progress, completed-with-findings, error.
- A Ctrl-C test: drive the TUI with a long-running mock provider; SIGINT must cancel cleanly within 500ms and exit non-zero with no truncated SARIF on disk.

### Milestone 4 — Team-install polish

- SARIF 2.1.0 output (every IDE / CI viewer reads it; nearly free to emit; keep it even though you're not commercial).
- `secreview.toml` config: model per stage, scope globs, exclude globs, severity threshold.
- Packaging via `pyproject.toml`; install path is `uv tool install secreview` (or `pipx install .` from a checkout). Document a `docker compose` for the Ollama side so the team isn't fighting Ollama setup.
- A `README.md` runbook for the team: how to install, how to point at their Ollama, how to read the output, how to report a false positive.

**Tests required to merge Milestone 4** (pytest):
- SARIF schema-validation test: emitted output must validate against the official SARIF 2.1.0 JSON Schema via `jsonschema`. Run on every PR.
- Config round-trip tests: every example `secreview.toml` in `docs/` parses; unknown keys produce errors (not silent ignores); required fields produce actionable error messages.
- Network-egress deny-list test: monkeypatch `httpx`/`openai`'s transport so any request to a host other than the configured inference endpoint raises; run the pipeline; **any cross-host request fails the test**. Keep this gate even though you're not commercial — the team is trusting the tool with their source code.
- Install smoke test: a tox/nox session that creates a fresh venv, installs the wheel, runs `secreview --version`, then runs against the fixture repo with a mocked OpenAI-compatible server (`respx`), and asserts SARIF output validates.

## Testing strategy

Three tiers, each runs under different conditions. Don't conflate them.

### Tier 1 — Unit + fast integration (`pytest`, every PR, no model)

Everything in the milestone "tests required to merge" bullets above. No real LLM in the loop — providers are mocked via `respx` against recorded fixtures. Should complete in well under a minute. **This is the bulk of your tests and the bulk of your correctness guarantee.** Bugs in the loop, tools, parsers, SARIF emission, and config parsing all show up here.

### Tier 2 — Replay tests with recorded transcripts (`pytest -m replay`, every PR)

Real model responses captured once (during Milestone 0 smoke testing, and re-captured whenever a profile changes), replayed against the real loop. Tests both that:
- the provider correctly parses real-world outputs of that model, and
- the loop drives that model's quirks correctly end-to-end.

Each per-model profile gets a directory of recorded transcripts under `tests/fixtures/transcripts/<model>/`. When a model is updated (Ollama tag bump, vendor re-quantize), regenerate the fixtures with `python -m secreview.dev.record_transcripts`. A diff in those fixtures is a signal that the profile may need an update — review the diff like code review. Consider `pytest-recording` (VCR-style) for the record/replay glue rather than hand-rolling.

### Tier 3 — Live model eval (`pytest -m live`, nightly only)

Actually invokes a small local model (e.g. Qwen2.5-Coder-1.5B running in a CI sidecar container, or a teammate's workstation on a cron) against the fixture repo and verifies aggregate metrics — precision, recall against ground truth, tool-call success rate. Slow (minutes), flaky by nature (sampling), and **must not block PRs**. Runs nightly; regressions open an issue (or post in the team Slack — non-commercial scale). This is the layer that catches "we changed the system prompt and Qwen now misses SQLi 30% of the time" — which no other tier can catch.

The 1.5B model is intentional: it's the floor of "things we still want to work." If a change breaks Qwen-1.5B, it'll probably degrade larger models too; cheaper to detect on the smallest model.

### Test fixture: the in-repo vulnerable codebase

Commit a tiny vulnerable repo at `tests/fixtures/repo/` — ~10 files, 5 planted vulnerabilities of different kinds (SQLi, path traversal, command injection, broken authz, hardcoded secret). Document each in `tests/fixtures/repo/GROUND_TRUTH.md`. Use this everywhere: unit tests of tools, mocked pipeline tests, live nightly eval. DVWA/WebGoat are too big for tight loops; keep them for ad-hoc validation only.

### What not to test

- Don't write tests that assert model output text. They're flaky and they encode prompt-engineering noise as test fixtures. Test structure (tool was called with these args) and metrics (precision ≥ X over Y runs), not text.
- Don't snapshot full LLM JSON responses for assertion — only for replay input.
- Don't write tests that require network access to a model vendor. Tier 3 uses a local model.

## What to reuse instead of writing

| Need | Use | Don't write |
| --- | --- | --- |
| Code structure (function bodies, call sites) | `tree-sitter` + `tree-sitter-languages` for batteries-included grammars | hand-rolled regex |
| Codebase search | `ripgrep` via `subprocess.run` | your own grep |
| Findings format | **SARIF 2.1.0** | a custom JSON shape |
| HTTP/SSE + tool-call wire format to inference server | `openai` SDK with `base_url=...` | a hand-rolled `httpx` client |
| TUI | `textual` (or `rich.live` if minimal) | terminal escape codes |
| Config parsing | `tomllib` (stdlib 3.11+) + `pydantic` models | bespoke parser |
| Finding/Tool schemas | `pydantic` v2 | dicts |
| Per-model tool-call grammars | Steal from `llama.cpp`'s chat-template registry and Goose's provider implementations | rediscover them empirically |
| Package management | `uv` + `pyproject.toml`, lockfile checked in | `pip freeze` |

The harness is yours; the plumbing isn't.

## Critical files to create

- `src/secreview/provider/openai_compat.py` — the one provider adapter
- `src/secreview/provider/profiles/*.toml` — per-model tuning (`qwen2.5-coder.toml`, `deepseek-v2.toml`, `llama-3.3.toml`)
- `src/secreview/tools/{read_file,read_function,grep,find_callers,list_dir,record_finding}.py`
- `src/secreview/loop.py` — the agent loop (async)
- `src/secreview/pipeline.py` — reviewer→proofreader orchestrator
- `src/secreview/recipes/{reviewer,proofreader}.yaml`
- `src/secreview/cli.py` + `src/secreview/tui.py`
- `src/secreview/findings/sarif.py` (+ `models.py` for pydantic `Finding`)
- `src/secreview/dev/record_transcripts.py` — helper for regenerating Tier 2 fixtures when profiles change
- `pyproject.toml`, `uv.lock`, `secreview.example.toml`, `README.md`
- `tests/fixtures/repo/` — small vulnerable codebase + `GROUND_TRUTH.md`
- `tests/fixtures/transcripts/<model>/*.json` — recorded provider transcripts for replay tests
- `tests/test_sarif_schema.py`, `tests/test_network_deny.py`, `tests/test_install_smoke.py`

## Risks worth naming up front

- **Tool-call grammar varies by model and changes between minor releases.** This is the biggest ongoing maintenance cost. Mitigation: per-model profiles, golden-output tests per profile, CI that runs the smoke set on every profile change.
- **Proofreader is correlated with reviewer.** See Milestone 2.
- **Local-inference servers are not consistent on streaming/tool semantics.** Ollama and vLLM, in particular, drift. Mitigation: pin server versions in your install docs and test matrix.
- **Telemetry leak.** Audit every dependency for phone-home. Constrain the `openai`/`httpx` transport to the configured inference endpoint; covered by the Milestone 4 deny-list test.
- **Python distribution drift across teammates.** Different Python versions, system vs venv, conflicting deps. Mitigation: `uv tool install` from a checked-in lockfile, pin a Python version range in `pyproject.toml`, document one install command in the README.
- **You will be tempted to add `write_file` and `bash` "just for richer agents."** Don't. Read-only keeps the tool safe to point at any repo without a sandbox.

## Verification (end-to-end, beyond the per-milestone tests)

The per-milestone tests prove component correctness. These prove product behavior — they're slower and more qualitative.

After Milestone 1:

1. Run against DVWA / WebGoat with each candidate model.
2. Compare findings to the public ground-truth list for those apps.
3. Compute precision/recall against a baseline (Semgrep or CodeQL community rules) on the same repos.

After Milestone 2:

4. Repeat 1–3 with the proofreader stage on. Precision should rise; recall may drop slightly. If precision doesn't rise, the proofreader prompt is wrong.
5. Adversarial check (also exists as an automated Milestone 2 test): feed the proofreader a synthetic finding that cites real code but invents a vulnerability. Expect rejection. If accepted, the rubber-stamp risk is live.

After Milestone 4:

6. Fresh-VM install test: from zero, can a teammate `uv tool install secreview` (from your team package index or a git URL), `ollama pull <model>`, and produce a SARIF report on a sample repo in under 10 minutes following only the README? If not, the team-install story isn't done.

