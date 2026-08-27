"""End-to-end integration test: real Hermes plugin discovery/loading.

Runs the actual PluginManager against a temp HERMES_HOME containing the
dynamic-reasoning plugin, then exercises the real tool registry and the
real llm_execution middleware chain. Skipped automatically if Hermes core
isn't importable (pure-plugin environments test the unit suite instead).
"""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
PLUGIN_SRC = REPO_DIR / "dynamic-reasoning"
HERMES_REPO = Path(
    os.environ.get("HERMES_AGENT_REPO", "~/.hermes/hermes-agent")
).expanduser()

pytestmark = pytest.mark.skipif(
    not HERMES_REPO.exists(),
    reason="hermes-agent repo not available (set HERMES_AGENT_REPO to test "
    "against a checkout)",
)


@pytest.fixture()
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    (home / "plugins").mkdir(parents=True)
    shutil.copytree(PLUGIN_SRC, home / "plugins" / "dynamic-reasoning")
    (home / "config.yaml").write_text(
        "plugins:\n"
        "  enabled:\n"
        "    - dynamic-reasoning\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.syspath_prepend(str(HERMES_REPO))
    yield home


def test_real_discovery_load_and_dispatch(hermes_home, monkeypatch):
    """The real loader registers the tools; the real middleware chain
    stamps/restores; the real registry dispatches the tool handlers.

    ``agent.reasoning_override`` is blocked from importing to simulate a
    STOCK Hermes install (this repo has the core patch, which would make
    the plugin skip tool registration via its coexistence check)."""
    # Fresh interpreter state for plugin machinery
    for mod in list(sys.modules):
        if mod.startswith("hermes_cli.plugins") or mod == "hermes_cli":
            del sys.modules[mod]
    # Simulate stock Hermes: core dynamic-reasoning module not importable.
    monkeypatch.setitem(sys.modules, "agent.reasoning_override", None)

    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.middleware import run_llm_execution_middleware

    manager = get_plugin_manager()
    manager.discover_and_load(force=True)

    loaded = manager._plugins.get("dynamic-reasoning")
    assert loaded is not None, "plugin was not discovered/loaded"
    assert not getattr(loaded, "error", None), f"plugin load error: {loaded.error}"

    # Middleware is registered in the manager
    assert manager.has_middleware("llm_execution")

    # ---- tool dispatch through the real registry -----------------------
    from tools.registry import registry

    entry = registry.get_entry("set_reasoning", scope=manager.scope_key)
    assert entry is not None, "set_reasoning not registered by the plugin"

    raw = registry.dispatch(
        "set_reasoning",
        {"level": "high"},
        scope=manager.scope_key,
        session_id="integration-session",
    )
    payload = json.loads(raw)
    assert payload == {
        "success": True, "reasoning_effort": "high", "duration": "session",
    }

    state = json.loads(registry.dispatch(
        "get_reasoning", {}, scope=manager.scope_key,
        session_id="integration-session",
    ))
    assert state["session_override"] == "high"
    assert state["effective"] == "high"

    # ---- middleware chain: stamp + restore around the provider call ----
    request = {"model": "Qwen3.8-27B", "reasoning_effort": "none"}
    seen = []

    def provider_call(req):
        seen.append(json.dumps(req, sort_keys=True))
        return {"choices": []}

    out = run_llm_execution_middleware(request, provider_call,
                                       session_id="integration-session")
    assert out == {"choices": []}
    # provider saw the override (high, not the baseline none):
    assert json.loads(seen[0])["reasoning_effort"] == "high"
    # wire restored after the call:
    assert request["reasoning_effort"] == "none"

    # ---- restore_reasoning through the registry ------------------------
    result = json.loads(registry.dispatch(
        "restore_reasoning", {}, scope=manager.scope_key,
        session_id="integration-session",
    ))
    assert result["success"] is True

    request2 = {"model": "m"}
    run_llm_execution_middleware(
        request2, lambda r: r, session_id="integration-session"
    )
    assert "reasoning_effort" not in request2  # no override left to apply

    # other sessions were never touched:
    request3 = {"model": "m"}
    run_llm_execution_middleware(
        request3, lambda r: r, session_id="another-session"
    )
    assert request3 == {"model": "m"}
