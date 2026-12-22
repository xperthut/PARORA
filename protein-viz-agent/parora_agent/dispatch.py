# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — Logging/trace, tool dispatch, S12 parallel runner.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.guards import *  # noqa: F401,F403
from parora_agent.livestatus import LiveStatus, live_status, step_text  # noqa: F401  (S21)


def _log(msg: str, level: int = logging.INFO) -> None:
    """
    Record one agent-loop event both ways: into the in-session debug panel
    (unchanged UI behavior, session-local, lost on restart) and into the
    persistent log file via the module logger (survives restarts/crashes,
    the same across every session, is what `tail -f logs/parora.log` or
    `docker logs` actually shows).
    """
    state.debug_logs.append(msg)
    log.log(level, msg)


def _trace(event: dict) -> None:
    """
    Record one tool-call decision of the current run_agent() call.

    state.agent_trace is reset at the start of every request and
    holds, in order, each call the model made: ran (with its final, gate-
    rewritten args and result), blocked by a gate, or skipped as a duplicate.
    Nothing in the UI reads it; evals/run.py scores the agent from it.
    """
    if state.get("_specialist"):          # S18: which specialist made the call
        event = {**event, "agent": state.get("_specialist")}
    state.setdefault("agent_trace", []).append(event)
    # S22: the turn record keeps every call of the turn — agent_trace is reset
    # per request, and one research turn runs several.
    _plog.note_call(event)


def _progress(status, msg: str) -> None:
    """
    Mirror one high-level agent-loop step into the live "working" dialog.

    `status` is an `st.status(...)` container passed down from the chat_input
    handler, or None when run_agent() is called without one (kept optional so
    nothing else calling run_agent has to change). Writing into it here is
    what turns an opaque multi-second freeze into a readable trace — the same
    events already going to `_log`, just the plain-language subset of them,
    surfaced while the screen is still locked instead of only afterward in
    the debug expander.
    """
    if isinstance(status, LiveStatus):       # S21: the header line, not a log line
        status.note(msg)
    elif status is not None:
        status.update(label=msg)
        status.write(msg)


# S21 — the live panel's hooks. Each is a no-op without a LiveStatus (the eval
# harness passes no status box), and none of them touches model input.

def _step_start(status, name: str, args: dict):
    """A tool call begins: its plain-words line and clock appear in the panel."""
    return status.tool_start(name, args) if isinstance(status, LiveStatus) else None


def _step_end(status, step, name: str, result, ms=None, recovery=None) -> None:
    """A tool call ended: tick or cross it, stop its clock, show its summary."""
    if isinstance(status, LiveStatus):
        status.tool_end(step, name, result, ms, recovery)


def _status_plan(status, plan) -> bool:
    """Draw the plan checklist; False when there is no live panel to draw it in."""
    if isinstance(status, LiveStatus):
        status.plan(plan)
        return True
    return False


def _status_phases(status, rec) -> None:
    if isinstance(status, LiveStatus):
        status.phases(rec)


def _dispatch_tool(name: str, args: dict) -> ToolResult:
    """Call one tool by name; an exception becomes a failed ToolResult."""
    dispatch = TOOL_DISPATCH.get(name)
    if not dispatch:
        _log(f"❓ Unknown tool requested: {name}", logging.WARNING)
    try:
        raw = dispatch(args) if dispatch else _fail(f"Unknown tool: {name}")
        if not isinstance(raw, ToolResult):
            _log(f"⚠️ '{name}' returned a bare {type(raw).__name__}, not a "
                 "ToolResult — classified by the legacy text check", logging.WARNING)
        return as_tool_result(raw)
    except Exception as e:
        # The user only ever sees the one-line "Tool error: ..." string; the
        # full traceback -- what actually broke inside the tool -- only ever
        # lands here, in the log.
        log.exception("Tool '%s' raised with args=%s", name, args)
        return _fail(f"Tool error: {e}")


def _run_parallel(calls: list) -> list:
    """
    Run independent (name, args) calls on a thread pool (S12).

    Returns [(ToolResult, ms)] in the order given. Each worker runs with this
    thread's session (rt.thread_runner: the bound session dict, and under
    Streamlit the script run context), or `state` / spinners inside a tool
    would not reach this session. A single call runs on this thread.
    """
    def run(name, args):
        t0 = time.monotonic()
        result = _dispatch_tool(name, args)
        return result, (time.monotonic() - t0) * 1000

    if len(calls) == 1:
        return [run(*calls[0])]
    # Build the shared Universe once here; racing workers would each parse it.
    if any(n in ("detect_salt_bridges", "detect_hydrogen_bonds") for n, _ in calls):
        get_universe()
    in_session = rt.thread_runner()
    with ThreadPoolExecutor(max_workers=min(len(calls), PARALLEL_MAX)) as pool:
        futures = [pool.submit(in_session, run, n, a) for n, a in calls]
        return [f.result() for f in futures]


__all__ = [n for n in list(globals()) if not n.startswith("__")]
