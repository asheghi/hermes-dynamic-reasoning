"""dynamic-reasoning — adaptive reasoning effort as installable plugin tools.

The agent can raise its own thinking level for hard problems and drop back
when the hard part is done:

    LLM call at low → model realizes task is hard
    → set_reasoning(level="high")            (tool call; takes effect NEXT call)
    → subsequent main-agent requests run at high
    → restore_reasoning() when done          (or one-shot auto-restore)

How it works on stock Hermes (no core changes):

1. Tools ``set_reasoning`` / ``get_reasoning`` / ``restore_reasoning`` are
   registered through ``ctx.register_tool`` in a dedicated ``reasoning``
   toolset. Handlers key their state by the ``session_id`` kwarg the tool
   dispatcher passes (falls back to ``turn_id``/``task_id``).
2. ``ctx.register_middleware("llm_execution", ...)`` wraps every outbound
   LLM request. When a request comes in it stamps the session's resolved
   override onto the payload (top-level ``reasoning_effort`` — read
   directly by the llama.cpp server family, vLLM, and other OpenAI-compatible
   servers) and reinstates the previous wire fields in a ``finally`` after
   the provider call, so error/retry/interruption can never leave a session
   stuck at a raised level.
3. One-shot (``duration="next_call"``) applies to exactly one request.
   Session overrides persist until changed/cleared and are dropped at the
   conversation boundary via ``on_session_end``.

Auxiliary subsystems (compression, title generation, vision, curator) are
inherently isolated: they run with different session keys and their own
configured reasoning, and never see these overrides.

Coexistence: when Hermes core already provides these tools natively (the
core patch detected via ``agent.reasoning_override`` importable), the tools
are NOT re-registered — the plugin's middleware still guarantees one-shot
restore at the wire for core tool sessions. Disable this behavior by setting
``plugins.entries.dynamic-reasoning.force_tools: true``.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, Optional

from . import reasoning_state as rs

logger = logging.getLogger(__name__)

_SET_SCHEMA = {
    "name": "set_reasoning",
    "description": (
        "Change the reasoning effort used for your own subsequent model calls "
        "in this conversation (duration=\"session\", default) or for exactly "
        "the next model call (duration=\"next_call\", auto-restores after). "
        "Levels: none, minimal, low, medium, high. Use low for routine work. "
        "Use medium for non-trivial debugging, planning, multi-file changes, "
        "or problems with several interacting constraints. Use high "
        "sparingly — especially difficult problems, repeated failed "
        "attempts, architectural decisions, substantial deduction. Lower it "
        "again once the difficult part is done; do not use this tool merely "
        "because a task is long. Takes effect on the NEXT model call — it "
        "cannot change the reasoning of the generation that invokes it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "level": {
                "type": "string",
                "enum": list(rs.TOOL_LEVELS),
                "description": "none, minimal, low, medium, or high.",
            },
            "duration": {
                "type": "string",
                "enum": list(rs.TOOL_DURATIONS),
                "description": (
                    "\"session\" (until changed) or \"next_call\" (one "
                    "request, then previous level restored)."
                ),
            },
        },
        "required": ["level"],
    },
}

_GET_SCHEMA = {
    "name": "get_reasoning",
    "description": (
        "Report the current reasoning state: the configured level, the "
        "session override, any pending next_call override, and the level "
        "the next model call will use."
    ),
    "parameters": {"type": "object", "properties": {}},
}

_RESTORE_SCHEMA = {
    "name": "restore_reasoning",
    "description": (
        "Drop any reasoning override you set via set_reasoning so "
        "subsequent model calls return to the configured level. Prefer "
        "this over set_reasoning when returning to baseline."
    ),
    "parameters": {"type": "object", "properties": {}},
}


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


def _session_key(kwargs: Dict[str, Any]) -> str:
    return rs.normalize_key(
        kwargs.get("session_id") or kwargs.get("turn_id")
        or kwargs.get("task_id") or "default"
    )


def _tool_error(message: str, **extra: Any) -> str:
    payload = {"error": message}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def set_reasoning_tool(args: Dict[str, Any], **kwargs: Any) -> str:
    level, err = rs.normalize_level(args.get("level"))
    if err:
        return _tool_error(err, success=False)
    duration = str(args.get("duration") or "session").strip().lower()
    if duration not in rs.TOOL_DURATIONS:
        return _tool_error(
            f"Invalid duration: {duration!r}. Valid durations: "
            + ", ".join(rs.TOOL_DURATIONS),
            success=False,
        )
    key = _session_key(kwargs)
    result = (
        rs.set_next_call(key, level) if duration == "next_call"
        else rs.set_session(key, level)
    )
    return json.dumps(result, ensure_ascii=False)


def get_reasoning_tool(args: Dict[str, Any], **kwargs: Any) -> str:
    return json.dumps(
        {"success": True, **rs.describe(_session_key(kwargs))},
        ensure_ascii=False,
    )


def restore_reasoning_tool(args: Dict[str, Any], **kwargs: Any) -> str:
    key = _session_key(kwargs)
    result = rs.clear_all(key)
    result["reasoning_effort"] = None
    return json.dumps(result, ensure_ascii=False)


# ---------------------------------------------------------------------------
# LLM execution middleware — apply on the way out, restore in finally
# ---------------------------------------------------------------------------


def _llm_execution_middleware(request: Dict[str, Any], next_call, **context: Any):
    key = rs.normalize_key(
        context.get("session_id") or context.get("turn_id")
        or context.get("task_id")
    )
    rs.apply(key, request)
    try:
        return next_call(request)
    finally:
        rs.restore(key, request)


# ---------------------------------------------------------------------------
# Session-boundary cleanup
# ---------------------------------------------------------------------------


def _on_session_end(**kwargs: Any) -> None:
    for key in ("session_id", "session_key", "task_id", "turn_id"):
        value = kwargs.get(key)
        if value:
            rs.reset(rs.normalize_key(value))
            break


# ---------------------------------------------------------------------------
# Plugin entry point
# ---------------------------------------------------------------------------


def register(ctx) -> None:
    # Coexistence: if Hermes core provides these tools natively, skip tool
    # registration (the core toolset already covers them). The middleware
    # below stays active — it is harmless when no override is pending and
    # still guarantees wire-level restore for one-shots.
    core_provides = False
    try:
        import agent.reasoning_override as _cro  # noqa: F401
        core_provides = True
    except Exception:
        core_provides = False
    if core_provides:
        try:
            if ctx.get_config("force_tools", False):
                core_provides = False
        except Exception:
            pass
    if not core_provides:
        ctx.register_tool(
            name="set_reasoning", toolset="reasoning",
            schema=_SET_SCHEMA, handler=set_reasoning_tool, emoji="🧠",
        )
        ctx.register_tool(
            name="get_reasoning", toolset="reasoning",
            schema=_GET_SCHEMA, handler=get_reasoning_tool, emoji="🧠",
        )
        ctx.register_tool(
            name="restore_reasoning", toolset="reasoning",
            schema=_RESTORE_SCHEMA, handler=restore_reasoning_tool,
            emoji="🧠",
        )
        logger.info(
            "dynamic-reasoning: tools registered (set/get/restore_reasoning)"
        )
    else:
        logger.info(
            "dynamic-reasoning: core implementation detected — tools "
            "provided by core; middleware active for wire-level restore"
        )

    ctx.register_middleware("llm_execution", _llm_execution_middleware)
    ctx.register_hook("on_session_end", _on_session_end)
