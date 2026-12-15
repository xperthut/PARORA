# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
Where the agent keeps per-session state, and how it talks to whatever UI is
running it (S16).

The agent core (`parora_agent.core`) used to be the top of app.py and read
`st.session_state` directly, so only a Streamlit script could run it. It now
reads `state`, a proxy that resolves, per call, to:

  1. the dict bound by `session(d)` in this context (FastAPI, tests), else
  2. `st.session_state` when Streamlit is importable (app.py, app_lite.py,
     the eval harness in bare mode), else
  3. one process-wide dict.

`state.x`, `state["x"]`, `"x" in state`, `state.get/setdefault/pop/keys/...`
all work the same on every backend, as they did on `st.session_state`.

UI hooks the core needs — a spinner around a slow tool, a toast — go through
`spinner()` / `toast()`: inside a live Streamlit script they are Streamlit's,
otherwise they call the `on_event` callback bound by `session()` (the FastAPI
server streams them as SSE) or do nothing. Progress of the agent loop itself
still goes to the `status` object `run_agent(prompt, status)` is given.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import threading

try:
    import streamlit as _st
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except Exception:                       # no Streamlit at all: plain-dict sessions only
    _st = None
    add_script_run_ctx = get_script_run_ctx = None


class SessionDict(dict):
    """A dict that also answers attribute access, like st.session_state."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name) from None


_bound: contextvars.ContextVar = contextvars.ContextVar("parora_session", default=None)
_events: contextvars.ContextVar = contextvars.ContextVar("parora_events", default=None)
_process_state = SessionDict()


def _backend():
    d = _bound.get()
    if d is not None:
        return d
    if _st is not None:
        return _st.session_state
    return _process_state


class _StateProxy:
    """Forwards every access to the session this context is bound to."""

    __slots__ = ()

    def __getattr__(self, name):
        return getattr(_backend(), name)

    def __setattr__(self, name, value):
        setattr(_backend(), name, value)

    def __delattr__(self, name):
        delattr(_backend(), name)

    def __getitem__(self, key):
        return _backend()[key]

    def __setitem__(self, key, value):
        _backend()[key] = value

    def __delitem__(self, key):
        del _backend()[key]

    def __contains__(self, key):
        return key in _backend()

    def __iter__(self):
        return iter(_backend())

    def __len__(self):
        return len(_backend())

    def __repr__(self):
        return f"<parora state {type(_backend()).__name__}>"


state = _StateProxy()


@contextlib.contextmanager
def session(d: dict, on_event=None):
    """
    Bind `d` as the session state (and `on_event(kind, data)` as the UI hook)
    for everything run inside this block, threads started by
    `run_in_context` included. `d` should be a SessionDict.
    """
    t1 = _bound.set(d)
    t2 = _events.set(on_event)
    try:
        yield d
    finally:
        _bound.reset(t1)
        _events.reset(t2)


def _script_ctx():
    if get_script_run_ctx is None:
        return None
    try:
        return get_script_run_ctx(suppress_warning=True)
    except TypeError:                   # older Streamlit: no suppress_warning
        return get_script_run_ctx()


def in_streamlit() -> bool:
    """True inside a live Streamlit script run (not bare mode, not FastAPI)."""
    if _st is None or _bound.get() is not None:
        return False
    return _script_ctx() is not None


def emit(kind: str, **data) -> None:
    """Send one UI event to the bound session's listener, if any."""
    cb = _events.get()
    if cb is not None:
        try:
            cb(kind, data)
        except Exception:
            pass


@contextlib.contextmanager
def spinner(msg: str):
    """st.spinner in a live Streamlit run; an event (or nothing) elsewhere."""
    if in_streamlit():
        with _st.spinner(msg):
            yield
    else:
        emit("spinner", text=msg)
        yield


def toast(msg: str) -> None:
    if in_streamlit():
        _st.toast(msg)
    else:
        emit("toast", text=msg)


def thread_runner():
    """
    A wrapper that runs a function on a worker thread with this thread's
    session: the bound dict (contextvars) and, under Streamlit, the script
    run context — without it st.session_state in a worker is not this
    session's (S12).
    """
    ctx = contextvars.copy_context()
    sctx = _script_ctx()

    def run(fn, *a, **kw):
        if sctx is not None:
            add_script_run_ctx(threading.current_thread(), sctx)
        return ctx.copy().run(fn, *a, **kw)

    return run


# ── Caches ────────────────────────────────────────────────────────────────────
# st.cache_data / st.cache_resource work outside a script run too (bare mode,
# a FastAPI worker), so use them whenever Streamlit is installed; without it,
# a plain memo keeps the same call-site syntax working.

def _memo(fn=None, **_kw):
    def wrap(f):
        return functools.lru_cache(maxsize=256)(f)
    return wrap(fn) if fn is not None else wrap


cache_data = _st.cache_data if _st is not None else _memo
cache_resource = _st.cache_resource if _st is not None else _memo
