"""Session-keyed reasoning override state for the dynamic-reasoning plugin.

Tracks two layers of override per session key:

- **session override**: sticky until replaced or cleared
  (``set_reasoning(duration="session")`` or ``/reasoning``).
- **next-call override**: consumed on the first request it applies to
  (``duration="next_call"``); the middleware restores the previous level
  in a ``finally`` so error/retry/interruption cannot strand a session at
  a raised level.

Auxiliary callers (compression, title generation, vision, curator) are
inherently isolated: they do not share the agent session key and do not run
through the main agent's LLM-execution middleware chain with these keys.

Self-contained by design: no imports from ``agent.``/``run_agent`` core
modules, so the plugin works on stock Hermes installs.
"""

from __future__ import annotations

import re
import threading
from typing import Any, Dict, Optional

#: Levels the tool accepts. Deliberately stops at ``high`` — this is an
#: adaptive-cost knob, not a second /reasoning; stronger levels remain a
#: user decision via config or /reasoning.
TOOL_LEVELS = ("none", "minimal", "low", "medium", "high")

#: Wire vocabulary accepted by the llama.cpp server family's top-level
#: ``reasoning_effort`` field (subset of Hermes' internal ladder).
WIRE_LEVELS = (
    "none", "minimal", "low", "medium", "high", "xhigh", "max",
)

TOOL_DURATIONS = ("session", "next_call")

_lock = threading.Lock()
# session_key -> state dict:
# {"session": cfg|None, "next": {"config": cfg, "restore_session": cfg|None}|None}
_state: Dict[str, Dict[str, Any]] = {}

# RLock: set/clear helpers re-enter via get() while holding the lock.
_LOCK = threading.RLock()
_SS_RE = re.compile(r"[^A-Za-z0-9_.:@-]+")


def normalize_key(session_key: Any) -> str:
    """Collapse any session_id/turn-scoped string to one stable bucket key."""
    raw = str(session_key or "").strip()
    # take everything before the first ':' segment pair used by api_request ids
    raw = raw.split(":api:")[0]
    return _SS_RE.sub("_", raw) or "default"


def get(session_key: str) -> Dict[str, Any]:
    with _LOCK:
        return _state.setdefault(normalize_key(session_key), {
            "session": None,
            "next": None,
        })


def reset(session_key: str) -> None:
    with _LOCK:
        _state.pop(normalize_key(session_key), None)


# ---------------------------------------------------------------------------
# Config shape helpers (Hermes reasoning-config dict convention)
# ---------------------------------------------------------------------------


def _cfg(level: str) -> Dict[str, Any]:
    if level == "none":
        return {"enabled": False}
    return {"enabled": True, "effort": level}


def _level(cfg: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(cfg, dict):
        return None
    if cfg.get("enabled") is False:
        return "none"
    return cfg.get("effort")


def normalize_level(value: Any):
    """Return (level, error). Accepts none/false/disabled aliases."""
    text = str(value or "").strip().lower()
    if text in ("false", "disabled"):
        text = "none"
    if text in TOOL_LEVELS:
        return text, None
    return None, (
        f"Invalid reasoning level: {value!r}. Valid levels: "
        + ", ".join(TOOL_LEVELS)
    )


def set_session(session_key: str, level: str) -> Dict[str, Any]:
    """Set the sticky session override. Returns the tool result payload."""
    with _LOCK:
        st = get(session_key)
        st["session"] = _cfg(level)
        return {
            "success": True,
            "reasoning_effort": level,
            "duration": "session",
        }


def set_next_call(session_key: str, level: str) -> Dict[str, Any]:
    """Arm a one-shot. Replaces any pending one-shot; the displaced level
    never applies and the restore target is inherited (a one-shot never
    becomes its own restore point)."""
    with _LOCK:
        st = get(session_key)
        st["next"] = {
            "config": _cfg(level),
            "restore_session": st["session"],
        }
        return {
            "success": True,
            "reasoning_effort": level,
            "duration": "next_call",
        }


def apply(session_key: str, request: Dict[str, Any]) -> bool:
    """Stamp the resolved override onto an outbound request dict.

    Consumes a pending one-shot and records the pre-override wire level in
    ``_consumed_wire`` for exact restoration. Returns True when changed.
    """
    with _LOCK:
        st = get(session_key)
        nxt = st["next"]
        if nxt is not None:
            st["next"] = None
            st["_consumed_wire"] = _current_wire(request)
            _stamp(request, nxt["config"])
            return True
        sess = st["session"]
        if sess is not None:
            st["_consumed_wire"] = _current_wire(request)
            _stamp(request, sess)
            return True
        return False


def restore(session_key: str, request: Dict[str, Any]) -> None:
    """Reinstate the recorded pre-override wire fields on the request."""
    with _LOCK:
        st = get(session_key)
        wire = st.pop("_consumed_wire", None)
    if wire is None:
        return
    for key, value in wire.items():
        if value is _ABSENT:
            request.pop(key, None)
        else:
            request[key] = value


_ABSENT = object()


def _current_wire(request: Dict[str, Any]) -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    for key in ("reasoning_effort", "reasoning", "thinking"):
        if key in request:
            snap[key] = request[key]
        else:
            snap[key] = _ABSENT
    return snap


def _stamp(request: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    """Top-level ``reasoning_effort`` — the field the llama.cpp server
    family reads directly (extra_body.reasoning is ignored there)."""
    if cfg.get("enabled") is False:
        request["reasoning_effort"] = "none"
        return
    effort = str(cfg.get("effort") or "medium").strip().lower()
    if effort in WIRE_LEVELS:
        request["reasoning_effort"] = effort


def clear_all(session_key: str) -> Dict[str, Any]:
    """Drop both overrides (the restore_reasoning path)."""
    with _LOCK:
        st = get(session_key)
        st["session"] = None
        st["next"] = None
        st.pop("_consumed_wire", None)
    return {"success": True, "restored": True}


def describe(session_key: str, configured_level: Optional[str] = None) -> Dict[str, Any]:
    """get_reasoning payload."""
    with _LOCK:
        st = get(session_key)
        return {
            "configured": configured_level,
            "session_override": _level(st["session"]),
            "next_call_override": _level(
                st["next"]["config"] if st["next"] else None
            ),
            "effective": _level(
                st["next"]["config"] if st["next"]
                else st["session"]
            ) or configured_level,
        }
