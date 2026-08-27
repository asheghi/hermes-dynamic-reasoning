"""Tests for the dynamic-reasoning plugin (state lib + middleware + tools).

Loads the package exactly like Hermes' plugin loader does
(``spec_from_file_location`` with a package-style name), from a tests/
subdir outside the package so pytest's collection never has to import a
hyphenated directory name.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

# tests live in a sibling directory; the plugin package is next to it
PLUGIN_DIR = Path(__file__).resolve().parents[1] / "dynamic-reasoning"


@pytest.fixture()
def plugin():
    """Load the plugin package the same way Hermes' loader does: synthetic
    namespace parent + spec_from_file_location on __init__.py (package
    style), so the hyphenated directory name never enters sys.path."""
    import types as _types
    from importlib.util import spec_from_file_location, module_from_spec

    ns_parent = "hermes_plugins"
    modname = f"{ns_parent}.dynamic_reasoning"
    for mod in list(sys.modules):
        if mod == ns_parent or mod == modname or mod.startswith(modname + "."):
            del sys.modules[mod]
    if ns_parent not in sys.modules:
        ns_pkg = _types.ModuleType(ns_parent)
        ns_pkg.__path__ = []
        ns_pkg.__package__ = ns_parent
        sys.modules[ns_parent] = ns_pkg
    spec = spec_from_file_location(
        modname,
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    module = module_from_spec(spec)
    sys.modules[modname] = module
    spec.loader.exec_module(module)
    yield module


@pytest.fixture(autouse=True)
def _fresh_state(plugin):
    rs = plugin.reasoning_state
    rs._state.clear()
    yield


# ---------------------------------------------------------------------------
# State lib
# ---------------------------------------------------------------------------


class TestState:
    def test_set_and_describe_session(self, plugin):
        rs = plugin.reasoning_state
        rs.set_session("sess1", "high")
        d = rs.describe("sess1", configured_level="low")
        assert d["session_override"] == "high"
        assert d["configured"] == "low"
        assert d["effective"] == "high"

    def test_sessions_isolated(self, plugin):
        rs = plugin.reasoning_state
        rs.set_session("sessA", "high")
        assert rs.describe("sessB")["session_override"] is None

    def test_one_shot_apply_then_restore(self, plugin):
        rs = plugin.reasoning_state
        rs.set_session("s", "low")
        rs.set_next_call("s", "high")
        req = {"model": "m", "reasoning_effort": "low"}
        assert rs.apply("s", req) is True
        assert req["reasoning_effort"] == "high"
        rs.restore("s", req)
        assert req["reasoning_effort"] == "low"
        # one-shot is gone; next apply is the session level again
        req2 = {"model": "m"}
        rs.apply("s", req2)
        assert req2["reasoning_effort"] == "low"

    def test_one_shot_restores_absent_field(self, plugin):
        rs = plugin.reasoning_state
        rs.set_next_call("s", "high")
        req = {"model": "m"}  # no reasoning fields at all
        rs.apply("s", req)
        assert req["reasoning_effort"] == "high"
        rs.restore("s", req)
        assert "reasoning_effort" not in req

    def test_apply_noop_without_overrides(self, plugin):
        rs = plugin.reasoning_state
        req = {"model": "m", "reasoning_effort": "medium"}
        assert rs.apply("s", req) is False
        assert req == {"model": "m", "reasoning_effort": "medium"}

    def test_none_level_stamps_wire_none(self, plugin):
        rs = plugin.reasoning_state
        rs.set_session("s", "none")
        req = {}
        rs.apply("s", req)
        assert req["reasoning_effort"] == "none"

    def test_normalize_key_collapses_request_scoped_ids(self, plugin):
        rs = plugin.reasoning_state
        assert (
            rs.normalize_key("sess1:api:3")
            == rs.normalize_key("sess1")
        )

    def test_clear_all(self, plugin):
        rs = plugin.reasoning_state
        rs.set_session("s", "high")
        rs.set_next_call("s", "medium")
        rs.clear_all("s")
        d = rs.describe("s")
        assert d["session_override"] is None
        assert d["next_call_override"] is None

    def test_double_set_next_call_replaces(self, plugin):
        rs = plugin.reasoning_state
        rs.set_next_call("s", "high")
        rs.set_next_call("s", "medium")
        req = {}
        rs.apply("s", req)
        assert req["reasoning_effort"] == "medium"  # displaced 'high' never applies

    def test_restore_after_error_path(self, plugin):
        """finally-style restore with a raising next_call."""
        rs = plugin.reasoning_state
        rs.set_next_call("s", "high")
        req = {"reasoning_effort": "low"}

        def provider_call(r):
            rs.restore("s", r)
            raise RuntimeError("provider down")

        rs.apply("s", req)
        with pytest.raises(RuntimeError):
            provider_call(req)
        assert req["reasoning_effort"] == "low"


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


class TestTools:
    def test_set_invalid_level(self, plugin):
        result = json.loads(plugin.set_reasoning_tool({"level": "ultra"}))
        assert result["success"] is False
        assert "ultra" in result["error"]

    def test_set_invalid_duration(self, plugin):
        result = json.loads(
            plugin.set_reasoning_tool({"level": "high", "duration": "forever"})
        )
        assert result["success"] is False

    def test_set_session_roundtrip(self, plugin):
        result = json.loads(
            plugin.set_reasoning_tool({"level": "high"}, session_id="sess9")
        )
        assert result == {
            "success": True, "reasoning_effort": "high", "duration": "session",
        }

    def test_session_key_from_kwargs(self, plugin):
        plugin.set_reasoning_tool({"level": "high"}, session_id="abc")
        rs = plugin.reasoning_state
        assert rs.describe("abc")["session_override"] == "high"
        assert rs.describe("other")["session_override"] is None

    def test_get_reasoning(self, plugin):
        plugin.set_reasoning_tool({"level": "medium"}, session_id="s")
        plugin.set_reasoning_tool(
            {"level": "high", "duration": "next_call"}, session_id="s"
        )
        state = json.loads(plugin.get_reasoning_tool({}, session_id="s"))
        assert state["session_override"] == "medium"
        assert state["next_call_override"] == "high"
        assert state["effective"] == "high"

    def test_restore(self, plugin):
        plugin.set_reasoning_tool({"level": "high"}, session_id="s")
        result = json.loads(plugin.restore_reasoning_tool({}, session_id="s"))
        assert result["success"] is True
        assert json.loads(
            plugin.get_reasoning_tool({}, session_id="s")
        )["session_override"] is None


# ---------------------------------------------------------------------------
# Middleware behavior
# ---------------------------------------------------------------------------


class TestMiddleware:
    def test_middleware_applies_and_restores(self, plugin):
        rs = plugin.reasoning_state
        rs.set_session("sessX", "high")
        request = {"model": "m", "reasoning_effort": "low"}
        seen = []

        def terminal(req):
            seen.append(dict(req))
            return "ok"

        out = plugin._llm_execution_middleware(
            request, terminal, session_id="sessX"
        )
        assert out == "ok"
        assert seen[0]["reasoning_effort"] == "high"  # provider saw override
        assert request["reasoning_effort"] == "low"   # restored after

    def test_middleware_noop_without_overrides(self, plugin):
        request = {"model": "m", "reasoning_effort": "medium"}
        plugin._llm_execution_middleware(
            request, lambda r: r, session_id="clean"
        )
        assert request["reasoning_effort"] == "medium"

    def test_middleware_restores_on_provider_error(self, plugin):
        rs = plugin.reasoning_state
        rs.set_next_call("sessY", "high")
        request = {}

        def boom(req):
            raise RuntimeError("api 500")

        with pytest.raises(RuntimeError):
            plugin._llm_execution_middleware(request, boom, session_id="sessY")
        # finally restored (absent field removed)
        assert "reasoning_effort" not in request

    def test_middleware_receives_turn_id_fallback(self, plugin):
        rs = plugin.reasoning_state
        rs.set_session("turn_7", "medium")
        request = {}
        seen = []

        def terminal(req):
            seen.append(dict(req))
            return "ok"

        plugin._llm_execution_middleware(request, terminal, turn_id="turn_7")
        # what the provider saw:
        assert seen[0]["reasoning_effort"] == "medium"
        # and the request is restored afterwards (fields absent before):
        assert "reasoning_effort" not in request
