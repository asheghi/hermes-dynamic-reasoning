# hermes-dynamic-reasoning

Adaptive reasoning-effort control for [Hermes Agent](https://github.com/NousResearch/hermes-agent) — as a **standalone, installable plugin**.

The agent escalates its own thinking level for hard problems and drops back to cheap/fast when done:

```
LLM call at low
→ agent realizes the task is difficult
→ calls set_reasoning("high")
→ next LLM call runs at high   (middleware stamps reasoning_effort onto the request)
→ problem solved
→ restore_reasoning()          (or one-shot auto-restores)
→ back to low
```

Works with any OpenAI-compatible backend that honors the top-level `reasoning_effort` field — llama.cpp / llama-swap, vLLM, and others. Verified live against Qwen3.8-27B served by llama.cpp (thinking toggles per request: `none` ≈ 4 tokens vs `high` ≈ 51 tokens on the same prompt).

## Install

```bash
git clone https://github.com/asheghi/hermes-dynamic-reasoning.git
cd hermes-dynamic-reasoning
./install.sh                     # installs into ~/.hermes/plugins/
hermes config set plugins.enabled '["dynamic-reasoning"]'
# restart Hermes — done
```

Using a [profile](https://hermes-agent.nousresearch.com/docs/)? Set `HERMES_HOME` first: `HERMES_HOME=~/.hermes/profiles/<name> ./install.sh`.

## Tools

| Tool | Purpose |
|---|---|
| `set_reasoning(level, duration)` | Escalate/de-escalate. `duration: "session"` sticks until changed; `"next_call"` applies once and auto-restores — including on errors and retries (restore happens in `finally` around the provider call). |
| `get_reasoning()` | Inspect: `{configured?, session_override, next_call_override, effective}` |
| `restore_reasoning()` | Clear overrides, back to baseline |

```json
// example: escalate for a hard problem
set_reasoning({"level": "high", "duration": "session"})
// → {"success": true, "reasoning_effort": "high", "duration": "session"}
```

The tool description nudges the model to use `low` for routine work, escalate only for non-trivial debugging/planning, and step back down afterward — long tasks alone are not a reason to stay at `high`.

## How it works

```
model calls set_reasoning("high")        ← tool writes session-keyed state
        │
        ▼
next LLM request ──► llm_execution middleware
                       • resolves session/next-call override
                       • stamps top-level "reasoning_effort" onto the request
                       • calls the provider
                       • restores prior wire fields (finally) ← safe on errors/retries
```

- **Session-keyed**: overrides apply to the main agent's session only. Compression, title generation, vision, curator and other auxiliary model calls use their own configured reasoning effort — they structurally never see these overrides.
- **Baseline respected**: the middleware is additive — it only stamps when an override exists, and restores whatever fields it changed. Your configured `reasoning_effort` keeps working.
- **Stock Hermes compatible**: no core changes required. Uses the public plugin API (`register_tool`, `llm_execution` middleware).
- **Coexists with patched cores**: if your Hermes already provides dynamic reasoning in core, the plugin detects it and skips duplicate tool registration (override with `plugins.entries.dynamic-reasoning.settings.force_tools: true`).

## Recommended config

```yaml
agent:
  reasoning_effort: low      # cheap default for routine work

compression:
  reasoning_effort: none     # aux subsystems keep their own settings
title_generation:
  reasoning_effort: none
```

## Compatibility notes

- The middleware emits the **top-level** `reasoning_effort` request field. Note that Hermes' built-in `extra_body.reasoning` shape is silently ignored by llama.cpp-family servers — that's why this plugin stamps the top-level field directly.
- Servers that don't know the field ignore it; the plugin never errors on their behalf.
- LM Studio users: Hermes core has its own LM Studio reasoning branch; the plugin stays out of its way.

## Development

```bash
pip install pytest
pytest tests/                 # unit tests always run
HERMES_AGENT_REPO=~/path/to/hermes-agent pytest tests/   # + integration
```

The integration test boots the real Hermes `PluginManager` against a temp `HERMES_HOME` and exercises the real tool registry and middleware chain.

## License

MIT — see [LICENSE](LICENSE).
