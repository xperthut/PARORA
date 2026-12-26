# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-06-04
# Summary   : PARORA — FastAPI front end for the shared agent (S16).
#             The agent itself (tools, loop, planner, gates, recovery, critic)
#             is parora_agent.core, the same one app.py runs; this file only
#             renders it: a chat page whose request streams the agent's
#             progress over SSE, and a viewer iframe served from the same
#             build_ngl_html() the Streamlit app draws, reloaded whenever the
#             scene changes so the structure updates while the agent works.
#             Sessions are per browser (cookie) and in memory; the work in
#             them is saved as a project after every request (S17,
#             parora_agent/persist.py) and reopened by prompt.
# Run       : uvicorn server:app --reload          (port 8000)
# =============================================================================

import hashlib
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

_HERE = Path(__file__).resolve().parent
os.chdir(_HERE)                         # the agent writes ./structures, ./prepared, ...

from parora_agent import core            # noqa: E402
from parora_agent import runtime as rt   # noqa: E402

core.configure("server")
log = core.setup_logging("server")
log.info("PARORA server.py starting -- shared agent, model=%s ollama_host=%s",
         core.MODEL, core.OLLAMA_HOST)

_LOGO_DIR = _HERE / "logo"
if not _LOGO_DIR.exists():
    _LOGO_DIR = _HERE.parent / "logo"

app = FastAPI()
if _LOGO_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_LOGO_DIR)), name="static")
templates = Jinja2Templates(directory=str(_HERE / "templates"))

COOKIE = "parora_sid"
SESSION_IDLE_S = 6 * 3600               # forget a browser's session after 6 idle hours


class _Session:
    def __init__(self):
        self.state = rt.SessionDict()
        self.lock = threading.Lock()     # one agent request at a time per browser
        self.seen = time.time()
        with rt.session(self.state):
            core.init_session()
            # S22: the session id (not the cookie, which is a credential and is
            # never logged) tags this browser's log lines and turn records.
            log.info("New browser session %s", core.session_id())


_sessions: dict = {}
_sessions_lock = threading.Lock()


def _get_session(request: Request) -> tuple:
    sid = request.cookies.get(COOKIE)
    now = time.time()
    with _sessions_lock:
        for k in [k for k, s in _sessions.items() if now - s.seen > SESSION_IDLE_S]:
            del _sessions[k]
        if not sid or sid not in _sessions:
            sid = uuid.uuid4().hex
            _sessions[sid] = _Session()
        s = _sessions[sid]
        s.seen = now
    return sid, s


def _with_cookie(resp, sid: str):
    resp.set_cookie(COOKIE, sid, httponly=True, samesite="lax")
    return resp


def _scene_key() -> str:
    """Changes whenever what the viewer draws changes."""
    if not core.structures():
        return ""
    payload = json.dumps(core._viewer_payload(), sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


class _Status:
    """
    Stands in for the st.status box run_agent narrates into: each line and
    label becomes an SSE event, and the scene key is re-checked after each
    one so the viewer reloads as soon as a tool changes it.
    """

    def __init__(self, put):
        self._put = put
        self._scene = _scene_key()

    def _check_scene(self):
        key = _scene_key()
        if key != self._scene:
            self._scene = key
            self._put("scene", {"key": key})

    def update(self, label=None, **_):
        if label:
            self._put("status", {"text": label})

    def write(self, msg, *_, **__):
        self._put("progress", {"text": str(msg)})
        self._check_scene()

    def markdown(self, msg, *_, **__):
        self._put("plan", {"text": str(msg)})

    def live(self, snap: dict):
        """
        S21: the whole panel (livestatus.LiveStatus.snapshot) as one event —
        current step, each step's start time / duration / summary, the plan
        and research checklists, a queued job — drawn by the page with the
        same fields app.py's panel shows. The label also drives the top bar.
        """
        self._put("live", snap)
        if not snap.get("done"):
            self._put("status", {"text": snap.get("label", "")})
        self._check_scene()

    def empty(self):
        return self


def _sse(kind: str, data: dict) -> str:
    return f"data: {json.dumps({'evt': kind, **data})}\n\n"


def _request_files_payload() -> list:
    """This request's own written files, newest first (see _reply_files)."""
    return [{"name": Path(p).name, "tool": t,
             "token": hashlib.sha1(p.encode()).hexdigest()[:16]}
            for p, t in core.request_files(core.state.get("request_no"))]


def _reply_files(sess: _Session = None) -> list:
    """
    The files this session has written, as download entries for the page.

    Must be called inside rt.session. The token is what /api/file takes: a
    browser may only fetch a path this session's own tool calls produced, so
    no path from the request ever reaches the filesystem.
    """
    out = []
    for path, tool in core.request_files(None, limit=60):
        out.append({"name": Path(path).name, "tool": tool,
                    "token": hashlib.sha1(path.encode()).hexdigest()[:16]})
    return out


def _file_for_token(token: str):
    """The path this session wrote whose token is `token`, or None."""
    for path, _tool in core.request_files(None, limit=200):
        if hashlib.sha1(path.encode()).hexdigest()[:16] == token:
            return Path(path)
    return None


def _clarify_options() -> list:
    q = core.state.get("clarify")
    return [o["label"] for o in (q or {}).get("options", [])]


def _run_stream(sess: _Session, prompt: str):
    """Run one request on a worker thread; yield its events as they come."""
    events: queue.Queue = queue.Queue()
    put = lambda kind, data: events.put((kind, data))   # noqa: E731

    def work():
        with rt.session(sess.state, on_event=put):
            if not sess.lock.acquire(blocking=False):
                put("reply", {"text": "Still working on the previous request — "
                                      "wait for it to finish."})
                put("_done", {})
                return
            try:
                core.init_session()
                status = _Status(put)
                core.state.messages.append({"role": "user", "content": prompt})
                try:
                    reply = core.run_agent(prompt, status=status)
                except Exception as e:                  # noqa: BLE001
                    log.exception("run_agent failed")
                    reply = f"Agent error: {e}"
                activity = core.state.get("last_activity")
                core.state.messages.append({"role": "assistant", "content": reply,
                                            "activity": activity})
                status._check_scene()
                # S17: a reopened / new project replaced the chat — the page
                # redraws it from /api/state.
                put("reply", {"text": reply, "options": _clarify_options(),
                              "scene": _scene_key(),
                              "files": _request_files_payload(),
                              "activity": activity,
                              "reload_chat": bool(core.state.pop("_chat_replaced", False))})
            finally:
                sess.lock.release()
                put("_done", {})

    threading.Thread(target=work, daemon=True).start()
    while True:
        kind, data = events.get()
        if kind == "_done":
            break
        yield _sse(kind, data)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(str(_LOGO_DIR / "favicon.ico"), media_type="image/x-icon")


@app.get("/" + core.NGL_JS, include_in_schema=False)
async def ngl_js():
    """The vendored NGL build, so the viewer never needs the CDN.

    build_ngl_html() points the script tag at this route by relative name; if
    the file is absent it names core.NGL_CDN instead and this route is never
    requested, which is why a missing file is a startup warning, not a 404
    the user has to interpret.
    """
    return FileResponse(str(core.NGL_LOCAL), media_type="text/javascript")


if not core.NGL_LOCAL.exists():
    log.warning("Vendored %s is missing from %s: the viewer loads NGL from %s "
                "instead and needs network access. Restore the file.",
                core.NGL_JS, core.NGL_LOCAL.parent, core.NGL_CDN)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    sid, _ = _get_session(request)
    return _with_cookie(templates.TemplateResponse(request, "index.html"), sid)


@app.post("/api/chat")
async def chat(request: Request):
    sid, sess = _get_session(request)
    body = await request.json()
    prompt = (body.get("prompt") or "").strip()
    resp = StreamingResponse(
        _run_stream(sess, prompt) if prompt else iter([_sse("reply", {"text": ""})]),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
    return _with_cookie(resp, sid)


# window.paroraEmit is the bridge build_ngl_html()'s pens post through (app.py
# gets it from viewer_component/). Here an edit (label, style, active
# structure, background) goes to /api/viewer_event and the parent page reloads
# the viewer when the scene changed; a Load/Prepare/... menu pick, which opens
# a panel in app.py, asks the parent page to put a starter request in the chat.
_VIEWER_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>html,body{margin:0;padding:0;background:transparent}
#wrap{height:calc(100vh - 2px)!important}</style>
<script>
window.paroraEmit = function (o) {
  if (o.kind === "toolbar_open") {
    parent.postMessage({parora: "toolbar", top: o.top, sub: o.sub}, location.origin);
    return;
  }
  fetch("/api/viewer_event", {method: "POST",
        headers: {"Content-Type": "application/json"}, body: JSON.stringify(o)})
    .then(function (r) { return r.json(); })
    .then(function (r) {
      if (r.busy) { parent.postMessage({parora: "busy"}, location.origin); }
      else if (r.changed) { parent.postMessage({parora: "scene", key: r.scene}, location.origin); }
    });
};
</script></head><body>__BODY__</body></html>"""

_VIEWER_EMPTY = ("<div style='font-family:sans-serif;color:#64748b;padding:2rem'>"
                 "No structure loaded yet — ask for one, e.g. “Load 4HHB”.</div>")


@app.get("/viewer", response_class=HTMLResponse)
async def viewer(request: Request):
    sid, sess = _get_session(request)
    with rt.session(sess.state):
        html = core.build_ngl_html() or _VIEWER_EMPTY
    return _with_cookie(HTMLResponse(_VIEWER_PAGE.replace("__BODY__", html)), sid)


@app.post("/api/viewer_event")
async def viewer_event(request: Request):
    """One edit made inside the viewer (core.apply_viewer_event)."""
    sid, sess = _get_session(request)
    event = await request.json()
    if not sess.lock.acquire(blocking=False):     # the agent is mid-request
        return _with_cookie(JSONResponse({"changed": False, "busy": True}), sid)
    try:
        with rt.session(sess.state):
            changed = core.apply_viewer_event(event)
            if changed:
                core.project_autosave_if_changed("viewer")   # S17: saved and logged
            key = _scene_key()
    finally:
        sess.lock.release()
    return _with_cookie(JSONResponse({"changed": changed, "scene": key}), sid)


@app.post("/api/upload")
async def upload(request: Request):
    """
    A structure file from the browser. The body is the file; `name` names it.

    Raw body rather than a multipart form on purpose: the page sends the File
    object straight through, and the agent needs nothing else about it.
    """
    sid, sess = _get_session(request)
    name = request.query_params.get("name", "upload.pdb")
    data = await request.body()
    if len(data) > 64 * 1024 * 1024:
        return _with_cookie(JSONResponse(
            {"ok": False, "text": "That file is larger than 64 MB."}, 400), sid)
    if not sess.lock.acquire(blocking=False):
        return _with_cookie(JSONResponse(
            {"ok": False, "busy": True,
             "text": "Still working on the previous request."}), sid)
    try:
        with rt.session(sess.state):
            core.init_session()
            result = core.register_uploaded_structure(name, data)
            if result.ok:
                core.project_autosave_if_changed("upload")
            body = {"ok": bool(result.ok), "text": result.summary,
                    "scene": _scene_key()}
    finally:
        sess.lock.release()
    return _with_cookie(JSONResponse(body), sid)


@app.get("/api/file/{token}")
async def file(request: Request, token: str):
    """Download one file this session's own tool calls wrote."""
    sid, sess = _get_session(request)
    with rt.session(sess.state):
        path = _file_for_token(token)
    if path is None or not path.is_file():
        return _with_cookie(JSONResponse({"error": "No such file in this session."},
                                         404), sid)
    return _with_cookie(FileResponse(str(path), filename=path.name,
                                     media_type="application/octet-stream"), sid)


@app.post("/api/reset")
async def reset(request: Request):
    sid, sess = _get_session(request)
    with rt.session(sess.state):
        keep = sess.state.get("confirm_before")
        sess.state.clear()
        core.init_session()
        if keep:
            sess.state["confirm_before"] = keep
    return _with_cookie(JSONResponse({"ok": True}), sid)


@app.get("/api/state")
async def state(request: Request):
    sid, sess = _get_session(request)
    with rt.session(sess.state):
        body = {
            "model": core.MODEL,
            "structures": [x["pdb_id"] for x in core.structures()],
            "active": core.state.get("pdb_id"),
            "messages": core.state.get("messages", []),
            "project": (core.state.get("project") or {}).get("name"),
            "options": _clarify_options(),
            "files": _reply_files(),
            "scene": _scene_key(),
        }
    return _with_cookie(JSONResponse(body), sid)
