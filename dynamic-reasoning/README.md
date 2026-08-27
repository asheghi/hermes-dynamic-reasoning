# dynamic-reasoning

Adaptive reasoning-effort control for Hermes Agent — as an **installable
plugin**. The agent escalates its own thinking for hard problems and drops
back to cheap/fast when done:

```
default: low (or none)
  → routine work stays low
  → hard problem → set_reasoning("medium" | "high")
  → very hard / repeated failures → set_reasoning("high")
  → done → restore_reasoning()   (or one-shot auto-restore)
```

## Install

```bash
mkdir -p ~/.hermes/plugins
cp -r dynamic-reasoning ~/.hermes/plugins/
# opt in (plugins are opt-in by default):
hermes config set plugins.enabled '["dynamic-reasoning"]'
hermes plugins list   # verify: dynamic-reasoning  enabled  3 tools
```

## Tools exposed

| Tool | Purpose |
|---|---|
| `set_reasoning(level, duration)` | `level`: none/minimal/low/medium/high. `duration`: `session` (until changed) or `next_call` (one request, auto-restores) |
| `get_reasoning()` | configured / session override / next-call / effective |
| `restore_reasoning()` | drop overrides, return to configured level |

## How it works (stock Hermes, no core changes)

- **Tools** register in a dedicated `reasoning` toolset via
  `ctx.register_tool`.
- **State** is keyed per session (`session_id` the dispatcher hands to
  handlers) — sessions never leak into each other.
- **`llm_execution` middleware** stamps the resolved override onto the
  outbound payload as **top-level `reasoning_effort`** — the field the
  llama.cpp server family, vLLM, and most OpenAI-compatible servers read
  directly (Hermes' usual `extra_body.reasoning` dict is silently ignored
  by llama.cpp). After the provider call, the previous wire fields are
  reinstated in a `finally` — errors, retries, and cancellations can never
  leave a session stuck at `high`.
- **Auxiliary isolation**: compression / title generation / vision /
  curator calls use different session keys and their own configured
  reasoning — they never see these overrides.

## Coexistence with the core implementation

If Hermes core ships these tools natively (detectable via
`agent.reasoning_override`), the plugin does **not** re-register the tools;
its middleware stays active as a wire-level restore guarantee. Force
plugin-owned tools with:

```yaml
plugins:
  entries:
    dynamic-reasoning:
      settings:
        force_tools: true
```

## Compatibility notes (verified live)

- llama.cpp server / llama-swap + Qwen3.8-27B: top-level
  `reasoning_effort` honored per-request; `"none"` disables thinking
  (~4 tokens vs ~51 at `high` on a trivial prompt);
  `extra_body.reasoning` is ignored by that stack.
- Providers that reject unknown top-level fields are only affected if a
  session override/one-shot is actually armed — the middleware is a no-op
  otherwise. Use `level: none` (→ `"none"`, widely supported) if a
  backend is strict.

## Recommended config

```yaml
agent:
  reasoning_effort: low
compression:
  reasoning_effort: none
title_generation:
  reasoning_effort: none
```
