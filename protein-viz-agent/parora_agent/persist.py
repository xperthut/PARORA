# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-08
# =============================================================================
"""
PARORA agent — S17 persistent projects: save, reopen by prompt, report export.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.

Closing the browser used to lose everything. Now each investigation is a
folder under PROJECTS_DIR (PARORA_PROJECTS_DIR, default ./projects,
gitignored):

    projects/<slug>/
      project.json      name, dates, keywords it is found by, file manifest
      session.json      the session keys of PROJECT_KEYS (scene, chat, S5
                        facts, undo stack, job watch, pending question)
      provenance.jsonl  one line per request: every tool call with its final
                        args, status, result, data and files, and the reply
      files/            copies of the structures and derived files the state
                        points at (each ≤ PROJECT_FILE_MB), used on reopen
                        when the original is gone
      report/           export_project_report(): report.md (+ .html / .pdf
                        when pandoc is installed) and steps.json

run_agent creates a project after the first request that produced a result
and saves it after every request (PARORA_PROJECTS=0 turns this off). A few
short phrases are handled here without the model, like a bare "undo":
"continue my KRAS analysis" (reopen), "list my projects", "rename this
project to X", "start a new project", "export a report". Everything else
reaches the model byte-identical to before S17 — no tool schema, rule or
example was added.
"""

from parora_agent.viewer import *  # noqa: F401,F403

import subprocess


# Session keys a project keeps. Not: the MDAnalysis Universe (rebuilt from
# pdb_path), the offered tool schemas (a new process re-offers them), the
# viewer event counter and open toolbar dialog (UI state of this tab), the
# confirm setting (a preference, not part of an investigation).
PROJECT_KEYS = tuple(dict.fromkeys(SCENE_KEYS + (
    "messages", "facts", "request_no", "focus", "protein_query", "protein_hits",
    "protein_profile", "undo_stack", "job_watch", "last_workflow", "last_tools",
    "qm_region", "oniom_model", "amber_build", "render_path", "render_msg",
    "interaction_msg", "prepare_msg", "label_msg", "protein_msg", "membrane_msg",
    "foldseek_online_ok",
    # A question still waiting for its answer rides along, so the first
    # message after a reopen can answer it.
    "clarify", "plan_paused", "write_hold", "foldseek_pending",
    # S20: the research plan, its findings and where the run stopped, so a
    # plan paused for the user's answer survives a reopen like any question.
    "research", "research_pending", "research_declined")))
# Not in `defaults`: dropped on reopen when the project has none.
_TRANSIENT_KEYS = ("clarify", "plan_paused", "write_hold", "foldseek_pending",
                   "foldseek_online_ok", "research", "research_pending",
                   "research_declined")
PROJECT_FILE_MB = float(os.environ.get("PARORA_PROJECT_FILE_MB", "50") or 50)
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".svg", ".gif"}


def _projects_dir() -> Path:
    # Read per call: the eval harness sets the variable after import.
    return Path(os.environ.get("PARORA_PROJECTS_DIR", "./projects"))


def _projects_on() -> bool:
    return os.environ.get("PARORA_PROJECTS", "1").strip().lower() not in ("0", "false", "off", "no")


# ── JSON codec ───────────────────────────────────────────────────────────────
# ligand_params is keyed by (structure, code) tuples; JSON has neither tuples
# nor non-string keys. Anything else that is not plain data makes its key
# unsaveable (logged), rather than coming back as a string where an object was.

class _Unsaveable(TypeError):
    pass


def _enc(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, tuple):
        return {"__tuple__": [_enc(x) for x in v]}
    if isinstance(v, list):
        return [_enc(x) for x in v]
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v):
            return {k: _enc(x) for k, x in v.items()}
        return {"__dict__": [[_enc(k), _enc(x)] for k, x in v.items()]}
    if hasattr(v, "item") and not isinstance(v, (bytes, str)):
        try:
            return _enc(v.item())                # numpy scalar
        except Exception:
            pass
    raise _Unsaveable(type(v).__name__)


def _dec(v):
    if isinstance(v, list):
        return [_dec(x) for x in v]
    if isinstance(v, dict):
        if set(v) == {"__tuple__"}:
            return tuple(_dec(x) for x in v["__tuple__"])
        if set(v) == {"__dict__"}:
            return {_hashable(_dec(k)): _dec(x) for k, x in v["__dict__"]}
        return {k: _dec(x) for k, x in v.items()}
    return v


def _hashable(k):
    return tuple(_hashable(x) for x in k) if isinstance(k, (list, tuple)) else k


def _write_json(path: Path, obj) -> None:
    """Atomic: a crash mid-write leaves the old file, never half of one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# ── The store ────────────────────────────────────────────────────────────────

def list_projects() -> list:
    """Every saved project's project.json, most recently updated first."""
    root = _projects_dir()
    if not root.is_dir():
        return []
    out = []
    for d in root.iterdir():
        if d.name.startswith(".") or not d.is_dir():      # ._ AppleDouble sidecars
            continue
        meta = _read_json(d / "project.json")
        if isinstance(meta, dict) and meta.get("slug") == d.name:
            out.append(meta)
    return sorted(out, key=lambda m: m.get("updated", ""), reverse=True)


def _project_dir(slug: str) -> Path:
    return _projects_dir() / slug


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]
    return s or "project"


def _auto_name() -> str:
    """What the investigation is about: the focus protein, else the structures."""
    f = state.get("focus") or {}
    if f.get("gene") or f.get("protein_name"):
        return f.get("gene") or f["protein_name"]
    ids = [s["pdb_id"] for s in structures()]
    if ids:
        mols = list(dict.fromkeys(c["molecule"] for c in chain_molecules(structures()[0])
                                  if c.get("molecule")))
        label = " + ".join(ids[:3])
        return f"{mols[0][:1].upper()}{mols[0][1:40]} ({label})" if mols else label
    for m in state.get("messages") or []:
        if m.get("role") == "user":
            words = re.findall(r"[\w-]+", str(m.get("content", "")))[:5]
            if words:
                return " ".join(words)
    return "Untitled"


def _keywords() -> list:
    """Words "continue my … analysis" finds this project by."""
    kw = set()
    f = state.get("focus") or {}
    for k in ("gene", "protein_name", "accession", "query"):
        if f.get(k):
            kw.add(str(f[k]))
    for s in structures():
        kw.add(s["pdb_id"])
        # What the file says its chains are: "continue my crambin analysis"
        # after a plain "load 1CRN", which sets no focus protein.
        for c in chain_molecules(s):
            if c.get("molecule"):
                kw.add(c["molecule"])
            kw.update(c.get("uniprot") or [])
    for fact in state.get("facts") or []:
        if fact.get("structure"):
            kw.add(fact["structure"])
    for key in ("ligand_params",):
        for k in (state.get(key) or {}):
            if isinstance(k, tuple) and len(k) > 1:
                kw.add(str(k[1]))
    return sorted(kw)


def _new_project(name: str = "", auto: bool = True) -> dict:
    name = name.strip() or _auto_name()
    taken = {m.get("name", "").lower() for m in list_projects()}
    base, n = name, 2
    while name.lower() in taken:
        name, n = f"{base} ({n})", n + 1
    slug = f"{_slugify(name)}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = _project_dir(slug)
    while d.exists():
        slug += "x"
        d = _project_dir(slug)
    d.mkdir(parents=True)
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta = {"slug": slug, "name": name, "auto_named": auto, "created": now,
            "updated": now, "keywords": [], "files": {}, "rev": 0}
    _write_json(d / "project.json", meta)
    state.project = {"slug": slug, "name": name, "rev": 0}
    _log(f"📁 New project “{name}” ({d})")
    return meta


def _looks_like_file(s: str) -> bool:
    if not s or len(s) > 400 or "\n" in s or ("/" not in s and "." not in s):
        return False
    try:
        p = Path(s)
        return p.is_file() and not p.name.startswith(".")
    except (OSError, ValueError):
        return False


def _walk_strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _walk_strings(x)
    elif isinstance(v, dict):
        for k, x in v.items():
            if isinstance(k, str) and k not in ("content", "summary"):
                yield from _walk_strings(x)


def _copy_files(d: Path, snapshot: dict, manifest: dict) -> dict:
    """
    Copy every file the saved state points at into <project>/files/, so a
    reopen works after ./structures or ./prepared was cleaned. Unchanged files
    (same size and mtime) are not copied again; files over PROJECT_FILE_MB
    (trajectories) are recorded as skipped.
    """
    root = d.resolve()
    keep = {k: v for k, v in snapshot.items() if k != "messages"}
    for s in dict.fromkeys(_walk_strings(keep)):
        if not _looks_like_file(s):
            continue
        p = Path(s)
        try:
            if root in p.resolve().parents:
                continue                        # already a project copy
            st_ = p.stat()
        except OSError:
            continue
        entry = manifest.get(s)
        if entry and entry.get("size") == st_.st_size and entry.get("mtime") == st_.st_mtime:
            continue
        if st_.st_size > PROJECT_FILE_MB * 1e6:
            manifest[s] = {"copy": None, "size": st_.st_size, "mtime": st_.st_mtime,
                           "skipped": f"over {PROJECT_FILE_MB:g} MB"}
            continue
        rel = Path("files") / (p.parent.name or "root") / p.name
        used = {e.get("copy") for k, e in manifest.items() if k != s}
        n = 1
        while str(rel) in used:
            rel = rel.with_name(f"{p.stem}_{n}{p.suffix}")
            n += 1
        try:
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, d / rel)
            manifest[s] = {"copy": str(rel), "size": st_.st_size, "mtime": st_.st_mtime}
        except OSError as e:
            log.warning("Project copy of %s failed: %s", p, e)
    return manifest


def _snapshot(reply: str = None, drop_prompt: str = None) -> dict:
    """The PROJECT_KEYS of this session, encoded. `reply` is the answer the
    entry point is about to append; `drop_prompt` a trailing user message
    that belongs to the next project (the "continue my X" that left this one)."""
    snap = {}
    for k in PROJECT_KEYS:
        if k not in state:
            continue
        try:
            snap[k] = _enc(state.get(k))
        except _Unsaveable as e:
            log.warning("Project save: %s not saved (%s)", k, e)
    msgs = list(snap.get("messages") or [])
    if drop_prompt and msgs and msgs[-1].get("role") == "user" \
            and msgs[-1].get("content") == drop_prompt:
        msgs = msgs[:-1]
    if reply is not None and msgs and msgs[-1].get("role") == "user":
        msgs.append({"role": "assistant", "content": reply})
    snap["messages"] = msgs
    return snap


def save_project(reply: str = None, drop_prompt: str = None, create: bool = True) -> dict:
    """
    Write this session's project; create one first when the session has done
    something worth keeping (a result, a loaded structure). Returns the
    project.json written, or None.
    """
    proj = state.get("project")
    meta = _read_json(_project_dir(proj["slug"]) / "project.json") if proj else None
    if not meta:
        if not create or not (state.get("facts") or structures()):
            return None
        meta = _new_project()
    elif proj.get("rev") is not None and meta.get("rev", 0) != proj["rev"]:
        # Another session saved this project since this one read it: writing
        # session.json now would throw its work away (last write wins). Keep
        # both — this session's state goes to a fork with the history so far.
        meta = _fork_project(meta)
    d = _project_dir(meta["slug"])
    snap = _snapshot(reply, drop_prompt)
    meta["files"] = _copy_files(d, snap, meta.get("files") or {})
    if meta.get("auto_named"):
        name = _auto_name()
        if name != meta["name"] and name.lower() not in {
                m.get("name", "").lower() for m in list_projects() if m["slug"] != meta["slug"]}:
            meta["name"] = name
    meta.update({
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "keywords": sorted(set(meta.get("keywords") or []) | set(_keywords())),
        "structures": [s["pdb_id"] for s in structures()],
        "active": state.get("pdb_id"),
        "requests": state.get("request_no", 0),
        "facts": len(state.get("facts") or []),
        "model": MODEL,
        "rev": meta.get("rev", 0) + 1,
    })
    _write_json(d / "session.json", snap)
    _write_json(d / "project.json", meta)
    state.project = {"slug": meta["slug"], "name": meta["name"], "rev": meta["rev"]}
    state["_autosave_sig"] = _snapshot_sig(snap)
    state["_autosave_keys"] = {k: _snapshot_sig(snap.get(k)) for k in SCENE_KEYS}
    return meta


def _fork_project(old: dict) -> dict:
    """A new project carrying `old`'s provenance, for a session whose copy of
    `old` is stale (another session saved it in between)."""
    src = _project_dir(old["slug"])
    meta = _new_project(f"{old['name']} (fork)", auto=False)
    meta["keywords"] = list(old.get("keywords") or [])
    meta["forked_from"] = old["slug"]
    try:
        shutil.copy2(src / "provenance.jsonl", _project_dir(meta["slug"]) / "provenance.jsonl")
    except OSError:
        pass
    msg = (f"Project “{old['name']}” was saved by another session after this one opened "
           f"it. To keep both, this session now saves to “{meta['name']}”.")
    log.warning(msg)
    try:
        rt.toast(msg, icon="⚠️")
    except Exception:                                   # noqa: BLE001
        pass
    return meta


def _snapshot_sig(snap) -> str:
    """Hash of a snapshot (or one value of it), to tell what changed since the last save."""
    import hashlib
    return hashlib.sha1(json.dumps(snap, sort_keys=True, default=str)
                        .encode("utf-8")).hexdigest()


def project_autosave(reply: str = None) -> None:
    """Save after anything that changed the session; never raises."""
    if not _projects_on():
        return
    try:
        save_project(reply)
    except Exception as e:                              # noqa: BLE001
        log.warning("Project autosave failed: %s", e, exc_info=True)


def project_autosave_if_changed(source: str = "panel") -> None:
    """
    Save when the session differs from what was last saved, and log what
    changed. app.py calls it at the end of every script run, so a toolbar-panel
    action (which never goes through run_agent) is saved and logged too; a
    viewer pen edit passes source="viewer". A run with nothing new costs one
    hash. Never raises.
    """
    if not _projects_on():
        return
    try:
        snap = _snapshot()
        sig = _snapshot_sig(snap)
        if sig == state.get("_autosave_sig") and not state.get("_panel_calls"):
            return
        old = state.get("_autosave_keys") or {}
        changed = [k for k in SCENE_KEYS if old and k in snap
                   and _snapshot_sig(snap[k]) != old.get(k)]
        state["_autosave_sig"] = sig          # nothing worth keeping yet: do not retry each run
        if save_project():
            _flush_panel_log(changed, source)
    except Exception as e:                              # noqa: BLE001
        log.warning("Project autosave failed: %s", e, exc_info=True)


# ── Toolbar-panel and viewer actions in the provenance log ───────────────────
# Panels call tool_* functions (and some helpers) directly, never through
# run_agent, so without this they would change the scene with no record of
# how. app.py rebinds its own tool_* names to panel_tool(...) wrappers; the
# agent's calls go through the core modules' names and are not affected.

def panel_tool(name: str, fn):
    """`fn` (a tool_* function) logged as a toolbar-panel call when it runs."""
    import inspect
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None
    tool = name[5:] if name.startswith("tool_") else name

    @functools.wraps(fn)
    def run(*a, **kw):
        t0 = time.time()
        raw = fn(*a, **kw)
        try:
            try:
                args = dict(sig.bind(*a, **kw).arguments) if sig else {}
            except TypeError:
                args = {"args": list(a), **kw}
            args = json.loads(json.dumps(args, default=str))
            r = raw if isinstance(raw, ToolResult) else as_tool_result(raw)
            state.setdefault("_panel_calls", []).append({
                "tool": tool, "args": args, "status": "ran", "ok": r.ok,
                "failed": not r.ok, "result": r.summary[:4000],
                "ms": int((time.time() - t0) * 1000),
                "data": json.loads(json.dumps(r.data, default=str)),
                "files": list(r.files), "after_request": state.get("request_no", 0)})
            n = len(state.get("facts") or [])
            _remember(tool, args, r)
            facts = state.get("facts") or []
            if len(facts) > n:
                facts[-1]["prompt"] = "(toolbar panel)"
                facts[-1]["source"] = "panel"
                state["_panel_calls"][-1]["fact"] = facts[-1]["id"]
        except Exception as e:                          # noqa: BLE001
            log.warning("Panel call %s not logged: %s", tool, e)
        return raw
    return run


def _flush_panel_log(changed: list = None, source: str = "panel") -> None:
    """Write the pending panel calls (and scene keys changed without one) as one
    provenance record. Needs a saved project; drops the pending list."""
    calls = state.get("_panel_calls") or []
    state["_panel_calls"] = []
    changed = list(changed or [])
    if not calls and not changed:
        return
    proj = state.get("project")
    if not proj:
        return
    after = min([c["after_request"] for c in calls] or [state.get("request_no", 0)])
    rec = {"request": after, "source": source, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "typed": "(viewer edit)" if source == "viewer" else "(toolbar panel action)",
           "structure": state.get("pdb_id"), "model": None, "plan": None,
           "calls": calls, "scene_changed": changed if not calls else [], "reply": None}
    try:
        with open(_project_dir(proj["slug"]) / "provenance.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except OSError as e:
        log.warning("Panel provenance not written: %s", e)


def _append_provenance(user_prompt: str, reply: str) -> None:
    """One line for the request that just ran: every call, in order, with its
    final args and outputs, and the reply built from them."""
    proj = state.get("project")
    if not proj:
        return
    trace = state.get("agent_trace") or []
    calls = []
    for e in trace:
        c = {k: e.get(k) for k in ("turn", "tool", "args", "status", "ok", "failed",
                                   "result", "ms", "parallel", "data", "files",
                                   "recovery")}
        calls.append(c)
    # The fact store has the longer summary (4000 chars to the trace's 800).
    now = state.get("request_no", 0)
    full = {(f["tool"], json.dumps(f["args"], sort_keys=True, default=str)): f
            for f in state.get("facts") or [] if f.get("request") == now}
    for c in calls:
        f = full.get((c["tool"], json.dumps(c["args"], sort_keys=True, default=str)))
        if f:
            c["result"], c["fact"] = f["summary"], f["id"]
    rec = {"request": now, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "typed": user_prompt, "as_run": state.get("current_request") or user_prompt,
           "structure": state.get("pdb_id"), "model": MODEL,
           "plan": state.get("agent_plan"), "calls": calls, "reply": reply}
    # S22: which turn of which session this was — logs/turns/<date>.jsonl has
    # that turn's full record (timing, model calls, tokens, errors, log lines).
    turn = _plog.current_turn()
    if turn is not None:
        rec.update({"session": turn.session, "turn": turn.tag, "entry": ENTRY_POINT,
                    "host": OLLAMA_HOST, "ms_so_far": turn.ms()})
    try:
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with open(_project_dir(proj["slug"]) / "provenance.jsonl", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as e:
        log.warning("Provenance not written: %s", e)


# ── S22: one structured record per chat turn ─────────────────────────────────
# run_agent opens a turn (parora_logging.TurnCapture) and closes it here, in
# a finally: whatever happened — a reply, a project command, an exception —
# one JSON line lands in logs/turns/<date>.jsonl. The capture already holds
# the turn's log lines, logged tracebacks (a tool that raised), model calls
# with tokens, and every tool-call decision; this adds what state knows at
# the end. Nothing here is read back into model input.

def _turn_begin() -> "_plog.TurnCapture":
    sid = session_id()
    seq = state.get("_turn_seq", 0) + 1
    state["_turn_seq"] = seq
    turn = _plog.TurnCapture(sid, seq)
    turn.request_before = state.get("request_no", 0)
    return turn


def _plain(v, limit: int = None):
    v = json.loads(json.dumps(v, default=str))
    if limit and isinstance(v, str):
        return v[:limit]
    return v


def _turn_record(turn, user_prompt: str, reply, err) -> dict:
    """The turn as one JSON-safe dict (see _turn_begin)."""
    ended = time.time()
    tool_tb = {}
    for e in turn.errors:                    # _dispatch_tool: "Tool 'x' raised ..."
        m = re.match(r"Tool '([\w-]+)' raised", e.get("message", ""))
        if m:
            tool_tb.setdefault(m.group(1), []).append(e["traceback"])
    calls, gates, recoveries = [], [], []
    for c in turn.calls:
        row = {k: c.get(k) for k in ("turn", "tool", "args", "status", "ok", "failed", "ms",
                                     "parallel", "agent", "files")}
        row["summary"] = str(c.get("result") or "")[:800]
        if c.get("recovery"):
            row["recovery"] = c["recovery"]
            recoveries.append({"tool": c.get("tool"), "recovery": c["recovery"]})
        if c.get("failed") and tool_tb.get(c.get("tool")) and \
                str(c.get("result", "")).startswith("Tool error:"):
            row["traceback"] = tool_tb[c["tool"]].pop(0)
        if c.get("status") != "ran":
            gates.append({"tool": c.get("tool"), "status": c.get("status"),
                          "why": str(c.get("result") or "")[:400]})
        calls.append(row)
    llm = turn.llm
    llm_ms = sum(x.get("ms") or 0 for x in llm)
    tool_ms = int(sum(c.get("ms") or 0 for c in turn.calls
                      if c.get("status") == "ran" and not c.get("parallel")))
    # Parallel calls overlap: count each batch once, by its slowest call.
    batches = {}
    for c in turn.calls:
        if c.get("status") == "ran" and c.get("parallel"):
            k = (c.get("turn"), c.get("agent"))
            batches[k] = max(batches.get(k, 0), c.get("ms") or 0)
    tool_ms += int(sum(batches.values()))
    wall_ms = int((ended - turn.t0) * 1000)
    proj = state.get("project") or {}
    res = state.get("research") if isinstance(state.get("research"), dict) else None
    req_after = state.get("request_no", 0)
    # A turn that ran no request (a project command, a crash before the loop)
    # must not show the previous turn's plan, self-check or rewritten prompt.
    ran = req_after > turn.request_before
    rec = {
        "v": 1, "turn": turn.tag, "session": turn.session, "seq": turn.seq,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(turn.t0)),
        "ended": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ended)),
        "entry": ENTRY_POINT, "model": MODEL, "host": OLLAMA_HOST,
        "project": proj.get("slug"), "project_name": proj.get("name"),
        "requests": list(range(turn.request_before + 1, req_after + 1)),
        "prompt": user_prompt,
        "as_run": (state.get("current_request") if ran else None) or user_prompt,
        "structure": state.get("pdb_id"),
        "plan": _plain(state.get("agent_plan")) if ran else None,
        "research": ({k: _plain(res.get(k)) for k in ("goal", "title", "phase", "done")}
                     | {"phases": len(res.get("phases") or [])}) if res else None,
        "calls": calls, "gates": gates, "recoveries": recoveries,
        "specialists": sorted({c["agent"] for c in calls if c.get("agent")}),
        "critic": _plain(state.get("agent_critic") or []) if ran else [],
        "reply": reply,
        "timing": {"wall_ms": wall_ms, "llm_ms": llm_ms, "tool_ms": tool_ms,
                   "other_ms": max(0, wall_ms - llm_ms - tool_ms)},
        "llm": {"calls": len(llm),
                "prompt_tokens": sum(x.get("prompt_tokens") or 0 for x in llm),
                "eval_tokens": sum(x.get("eval_tokens") or 0 for x in llm),
                "each": llm},
        "errors": turn.errors,
        "error": None,
        "log": turn.events, "log_dropped": turn.dropped,
    }
    if err is not None:
        import traceback as _tb
        rec["error"] = {"type": type(err).__name__, "message": str(err)[:2000],
                        "traceback": "".join(_tb.format_exception(type(err), err,
                                                                  err.__traceback__))}
    return rec


def _turn_end(turn, user_prompt: str, reply, err) -> None:
    """Write the turn's record. Never raises — logging must not break a turn."""
    try:
        _plog.write_turn_record(_turn_record(turn, user_prompt, reply, err))
    except Exception as e:                              # noqa: BLE001
        log.warning("Turn record failed: %s", e, exc_info=False)


def _after_request(user_prompt: str, reply: str) -> None:
    """run_agent's last step: save the project, then log the request."""
    if not _projects_on():
        return
    try:
        if save_project(reply):
            _flush_panel_log()                  # panel calls made before this request
            _append_provenance(user_prompt, reply)
    except Exception as e:                              # noqa: BLE001
        log.warning("Project save failed: %s", e, exc_info=True)


# ── Reopen ───────────────────────────────────────────────────────────────────

def _remap(v, mapping: dict):
    if isinstance(v, str):
        return mapping.get(v, v)
    if isinstance(v, list):
        return [_remap(x, mapping) for x in v]
    if isinstance(v, tuple):
        return tuple(_remap(x, mapping) for x in v)
    if isinstance(v, dict):
        return {k: _remap(x, mapping) for k, x in v.items()}
    return v


def open_project(slug: str, prompt: str = "") -> ToolResult:
    """
    Make the saved project `slug` this session: the current one is saved
    first, then every PROJECT_KEYS value is replaced by the project's. Files
    the state points at that are gone come back from the project's copies.
    """
    d = _project_dir(slug)
    meta, snap = _read_json(d / "project.json"), _read_json(d / "session.json")
    if not isinstance(meta, dict) or not isinstance(snap, dict):
        return _fail(f"Project '{slug}' could not be read from {d}.")
    cur = state.get("project")
    if cur and cur.get("slug") != slug:
        if save_project(drop_prompt=prompt, create=False):
            _flush_panel_log()
    elif not cur:
        if save_project(drop_prompt=prompt):            # keep a fresh session's work too
            _flush_panel_log()
    state["_panel_calls"] = []
    loaded = _dec(snap)
    mapping, restored, missing = {}, [], []
    for orig, e in (meta.get("files") or {}).items():
        if Path(orig).exists():
            continue
        copy_ = d / e["copy"] if e.get("copy") else None
        if copy_ and copy_.is_file():
            mapping[orig] = str(copy_)
            restored.append(Path(orig).name)
    loaded = {k: _remap(v, mapping) for k, v in loaded.items()}
    for k in PROJECT_KEYS:
        if k in loaded:
            state[k] = loaded[k]
        elif k in defaults:
            state[k] = copy.deepcopy(defaults[k])
        elif k in _TRANSIENT_KEYS:
            state.pop(k, None)
    state.universe = None
    meta = _read_json(d / "project.json") or meta      # the save above may have been this one
    state.project = {"slug": slug, "name": meta["name"], "rev": meta.get("rev", 0)}
    state["_autosave_sig"] = state["_autosave_keys"] = None
    for s in structures():
        if not Path(s["path"]).is_file():
            missing.append(s["pdb_id"])
    msgs = state.messages = list(state.get("messages") or [])
    if prompt:
        msgs.append({"role": "user", "content": prompt})
    state["_chat_replaced"] = True

    when = lambda t: (t or "?").replace("T", " ")[:16]       # noqa: E731
    act = state.get("pdb_id")
    loaded_ids = [s["pdb_id"] + (" (active)" if s["pdb_id"] == act else "")
                  for s in structures()]
    lines = [f"Reopened project **{meta['name']}** — started {when(meta.get('created'))}, "
             f"last saved {when(meta.get('updated'))}."]
    lines.append("Loaded: " + (", ".join(loaded_ids) if loaded_ids else "no structure")
                 + f"; {len(state.representations)} layer(s) drawn"
                 + (f"; selections {', '.join(state.selections)}" if state.selections else "")
                 + ".")
    facts = state.get("facts") or []
    if facts:
        tools = list(dict.fromkeys(f["tool"] for f in reversed(facts)))[:6]
        lines.append(f"{len(facts)} remembered result(s) from {state.get('request_no', 0)} "
                     f"earlier request(s) — latest from {', '.join(tools)}. Ask about any of "
                     "them and I will answer from the saved result.")
    last = next((f["prompt"] for f in reversed(facts) if f.get("prompt")), "")
    if last:
        lines.append(f"Last request that produced a result: “{last[:160]}”.")
    if restored:
        lines.append("Brought back from the project's copies (originals were gone): "
                     + ", ".join(restored[:6]) + (" …" if len(restored) > 6 else "") + ".")
    if missing:
        lines.append("⚠ File missing and no copy kept: " + ", ".join(missing)
                     + " — load it again before analysing it.")
    for jid, w in (state.get("job_watch") or {}).items():
        try:
            j = jobs.status(jid)
        except Exception:                               # noqa: BLE001
            j = None
        if j:
            lines.append(f"Job {jid}: {j['status']}"
                         + ("" if w.get("notified") else " — I will analyse it when it ends")
                         + ".")
    pending = state.get("clarify")
    if pending:
        lines.append(f"Still waiting on your answer to: {pending['question']}")
    _log(f"📁 Reopened project “{meta['name']}” ({d})")
    return _ok("\n\n".join(lines), {"project": slug, "name": meta["name"],
                                    "structures": [s["pdb_id"] for s in structures()],
                                    "facts": len(facts), "restored_files": restored,
                                    "missing": missing})


def new_project(name: str = "", prompt: str = "") -> ToolResult:
    """Save the current project, then start an empty session (a named one is
    created now; an unnamed one after its first result)."""
    if state.get("project"):
        if save_project(drop_prompt=prompt, create=False):
            _flush_panel_log()
    elif state.get("facts") or structures():
        if save_project(drop_prompt=prompt):
            _flush_panel_log()
    state["_panel_calls"] = []
    state["_autosave_sig"] = state["_autosave_keys"] = None
    for k in PROJECT_KEYS:
        if k in defaults:
            state[k] = copy.deepcopy(defaults[k])
        else:
            state.pop(k, None)
    state.universe = None
    state.project = None
    if name:
        _new_project(name, auto=False)
    state.messages = [{"role": "user", "content": prompt}] if prompt else []
    state["_chat_replaced"] = True
    text = (f"Started a new project **{name}**." if name else
            "Started a new project — the scene is empty. It is saved automatically once "
            "something is loaded, named after the protein.")
    return _ok(text + " The previous work is saved; “continue my … analysis” brings it back.",
               {"project": (state.get("project") or {}).get("slug")})


def rename_project(name: str) -> ToolResult:
    name = name.strip().strip("\"'“”.")
    if not name:
        return _fail("Give the project a name, e.g. “rename this project to KRAS G12C”.")
    meta = save_project()
    if not meta:
        meta = _new_project(name, auto=False)
    meta = _read_json(_project_dir(meta["slug"]) / "project.json")
    meta.update({"name": name, "auto_named": False})
    meta["keywords"] = sorted(set(meta.get("keywords") or []) | {name})
    _write_json(_project_dir(meta["slug"]) / "project.json", meta)
    state.project = {"slug": meta["slug"], "name": name, "rev": meta.get("rev", 0)}
    return _ok(f"This project is now called **{name}** — saved under "
               f"{_project_dir(meta['slug'])}/. “Continue my {name} analysis” reopens it "
               "in a later session.", {"project": meta["slug"], "name": name})


def projects_text(limit: int = 10) -> str:
    ps = list_projects()
    if not ps:
        return "No saved projects yet — one is started automatically once a result comes in."
    cur = (state.get("project") or {}).get("slug")
    rows = []
    for m in ps[:limit]:
        what = ", ".join(m.get("structures") or []) or "nothing loaded"
        rows.append(f"- **{m['name']}**{' (open now)' if m['slug'] == cur else ''} — "
                    f"{what}; {m.get('facts', 0)} result(s); last saved "
                    f"{m.get('updated', '?').replace('T', ' ')[:16]}")
    more = f"\n\n…and {len(ps) - limit} older." if len(ps) > limit else ""
    return ("Saved projects (most recent first):\n\n" + "\n".join(rows) + more
            + "\n\nSay “continue my <name> analysis” to reopen one.")


# ── Prompt commands (no model call) ──────────────────────────────────────────

_P_END = r"(?:\s+(?:please|now|again))?"
_P_KIND = r"(?:analysis|analyses|project|investigation|work|session|study)"
_OPEN_RE = re.compile(
    r"(?:please\s+)?(?:let'?s\s+|can you\s+|could you\s+|i want to\s+)?"
    r"(?:continue|resume|reopen|re-open|pick up|get back to|go back to|back to|return to|"
    r"open|load|restore|switch to)\s+(?:with\s+|on\s+|working on\s+)?"
    r"(?:(?:my|our|the)\s+)?(?P<what>.*?)\s*\b" + _P_KIND +
    r"(?:\s+(?:from|of)\s+(?:yesterday|last time|earlier|before|last week|the other day))?"
    + _P_END)
_OPEN_NAMED_RE = re.compile(
    r"(?:please\s+)?(?:open|load|continue|resume|reopen|restore|switch to)\s+"
    r"(?:the\s+)?(?:saved\s+)?project\s+(?:called\s+|named\s+)?[\"'“]?(?P<what>[^\"'”]+?)[\"'”]?"
    + _P_END)
_LIST_RE = re.compile(
    r"(?:please\s+)?(?:(?:list|show)(?: me)?(?: all)?(?: (?:my|our|the))?(?: saved)? projects|"
    r"what projects (?:do i have|are there|are saved|have i saved)|which projects"
    r"(?: do i have| are saved| are there)?|my projects)" + _P_END)
_RENAME_RE = re.compile(
    r"(?:please\s+)?(?:(?:rename|call|name)\s+(?:this|the current|the|my)\s+"
    r"(?:project|analysis|session|investigation|work)|save\s+(?:this|the current|the|my)\s+"
    r"(?:project|analysis|session|investigation|work)\s+as)\s+(?:to\s+|as\s+)?"
    r"[\"'“]?(?P<name>[^\"'”]{1,60}?)[\"'”]?" + _P_END)
_SAVE_RE = re.compile(
    r"(?:please\s+)?save\s+(?:this|the|my|our)\s+(?:project|analysis|session|investigation|"
    r"work|progress)" + _P_END)
_NEW_RE = re.compile(
    r"(?:please\s+)?(?:let'?s\s+)?(?:start|begin|create|open|make)\s+(?:a\s+)?(?:new|fresh)\s+"
    r"(?:project|analysis|investigation|session)(?:\s+(?:called|named|for|on|about)\s+"
    r"[\"'“]?(?P<name>[^\"'”]{1,60}?)[\"'”]?)?" + _P_END)
_EXPORT_RE = re.compile(
    r"(?:please\s+)?(?:can you\s+|could you\s+)?(?:export|write|make|generate|create|produce|"
    r"build|save|give me|prepare)\s+(?:me\s+)?(?:(?:a|an|the|my|our)\s+)?"
    r"(?:(?:reproducible|full|final|project|session|research|methods|markdown|pdf|html|"
    r"analysis)\s+)*(?:report|write-?up)"
    r"(?:\s+(?:of|for|on|about)\s+(?:this|the|my|our)\s+" + _P_KIND + r")?"
    r"(?:\s+(?:as|in|to)\s+(?:a\s+)?(?:pdf|markdown|md|html)(?:\s+file)?)?" + _P_END
    + r"|(?:please\s+)?export\s+(?:this|the|my|our)\s+" + _P_KIND +
    r"(?:\s+(?:as|in|to)\s+(?:a\s+)?(?:pdf|markdown|md|html)(?:\s+(?:file|report))?)?" + _P_END
    + r"|(?:please\s+)?write\s+(?:it|this|everything)\s+up" + _P_END)
_REPLAY_RE = re.compile(
    r"(?:please\s+)?(?:can you\s+|could you\s+)?(?:replay|re-?run|reproduce|re-?check|verify)"
    r"\s+(?:this|the|my|our)\s+project(?:'s)?(?:\s+steps)?"
    r"|(?:please\s+)?replay\s+(?:the|this project's|the project's)\s+steps" + _P_END)
_STOP = {"my", "our", "the", "a", "an", "on", "with", "this", "that", "last", "previous",
         "earlier", "recent", "latest", "old", "other", "of", "for", "from", "yesterday"}
_LATEST_WORDS = re.compile(r"\b(last|previous|earlier|latest|recent|other|yesterday)\b")


def _find_projects(what: str) -> list:
    """Saved projects whose name or keywords contain every word of `what`."""
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9+-]*", what.lower()) if w not in _STOP]
    if not words:
        return []
    hits = []
    for m in list_projects():
        hay = " ".join([m.get("name", "")] + list(m.get("keywords") or [])).lower()
        toks = set(re.findall(r"[a-z0-9][a-z0-9+-]*", hay))
        if all(w in toks or (len(w) >= 3 and w in hay) for w in words):
            hits.append(m)
    return hits


def _orig_case(prompt: str, frag: str) -> str:
    """`frag` (cut from the lower-cased prompt) as the user typed it."""
    if not frag:
        return ""
    flat = re.sub(r"\s+", " ", prompt.strip())
    i = flat.lower().find(frag)
    return flat[i:i + len(frag)] if i >= 0 else frag


def _clean_prompt(p: str) -> str:
    return re.sub(r"\s+", " ", p.strip().lower()).rstrip(" .!?")


def _project_command(user_prompt: str):
    """
    A project phrase handled without the model: returns the reply text, or
    None to let run_agent run the request as usual. Only whole-message
    matches count, so "continue the analysis with chain B" in a working
    session still goes to the model.
    """
    if not _projects_on():
        return None
    p = _clean_prompt(user_prompt)
    if not p or len(p) > 160:
        return None
    result, tool, args = None, None, {}
    m = _OPEN_NAMED_RE.fullmatch(p) or _OPEN_RE.fullmatch(p)
    if m:
        what = m.group("what")
        words = [w for w in re.findall(r"[a-z0-9]+", what) if w not in _STOP]
        cur = (state.get("project") or {}).get("slug")
        busy = bool(cur or structures() or state.get("facts"))
        if words:
            hits = _find_projects(what)
            if not hits and _LATEST_WORDS.search(p):
                hits = [x for x in list_projects() if x["slug"] != cur]
            if not hits:
                if busy:
                    return None              # "continue the docking analysis": a request
                result = _ok(f"No saved project matches “{what}”.\n\n" + projects_text(),
                             {"project": None})
        else:
            hits = [x for x in list_projects() if x["slug"] != cur]
            if busy and not _LATEST_WORDS.search(what + " " + p):
                return None
            if not hits:
                result = _ok("There is no earlier project to continue yet.", {"project": None})
        if result is None:
            pick = hits[0]                               # most recently saved
            tool, args = "open_project", {"project": pick["slug"]}
            if pick["slug"] == cur:
                result = _ok(f"Project **{pick['name']}** is already open — go ahead.",
                             {"project": cur})
            else:
                result = open_project(pick["slug"], prompt=user_prompt)
                others = [x["name"] for x in hits[1:4]]
                if others and result.ok:
                    result = _ok(result.summary + "\n\nOther matching projects: "
                                 + ", ".join(others) + " — say “open project <name>” for one "
                                 "of them.", result.data)
        tool = tool or "open_project"
    elif _LIST_RE.fullmatch(p):
        tool, result = "list_projects", _ok(projects_text(), {"projects": [
            x["slug"] for x in list_projects()]})
    elif (m := _NEW_RE.fullmatch(p)):
        name = _orig_case(user_prompt, (m.group("name") or "").strip())
        tool, args, result = "new_project", {"name": name}, new_project(name, user_prompt)
    elif (m := _RENAME_RE.fullmatch(p)):
        name = _orig_case(user_prompt, m.group("name").strip())
        tool, args, result = "rename_project", {"name": name}, rename_project(name)
    elif _SAVE_RE.fullmatch(p):
        meta = save_project()
        tool = "save_project"
        result = (_ok(f"Saved project **{meta['name']}** to {_project_dir(meta['slug'])}/ — it "
                      "is also saved after every request.", {"project": meta["slug"]})
                  if meta else _ok("Nothing to save yet — load a structure or ask something "
                                   "first.", {"project": None}))
    elif _REPLAY_RE.fullmatch(p):
        tool, result = "replay_project", replay_project()
    elif _EXPORT_RE.fullmatch(p) and not rcp.match(user_prompt):
        fmt = "pdf" if "pdf" in p else "html" if "html" in p else ""
        tool, args = "export_report", {"format": fmt}
        result = export_report_result(fmt)
    if result is None:
        return None
    _log(f"📨 User: {user_prompt}")
    state.agent_trace, state.agent_plan, state.agent_critic = [], None, []
    _trace({"turn": 0, "tool": tool, "args": args, "status": "ran", "ok": result.ok,
            "failed": not result.ok, "result": result.summary[:800], "ms": 0,
            "data": json.loads(json.dumps(result.data, default=str)), "files": result.files,
            "next_hints": [], "recovery": None})
    _log(f"📁 {result.summary.splitlines()[0][:160]}")
    project_autosave(result.summary)
    return result.summary


# ── Report ───────────────────────────────────────────────────────────────────

def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:                                   # noqa: BLE001
        return ""


def _pandoc() -> str:
    for c in (os.environ.get("PANDOC"), shutil.which("pandoc"),
              str(Path.home() / "miniconda3/bin/pandoc")):
        if c and Path(c).is_file():
            return c
    return ""


def _pdf_engine() -> str:
    for name in ("xelatex", "lualatex", "pdflatex"):
        for c in (shutil.which(name), f"/Library/TeX/texbin/{name}"):
            if c and Path(c).is_file():
                return c
    return ""


def _md_args(args: dict) -> str:
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False, default=str)}"
                     for k, v in (args or {}).items())


def _fence(text: str, max_lines: int = 14) -> str:
    lines = str(text or "").rstrip().splitlines()
    more = len(lines) > max_lines
    body = "\n".join(lines[:max_lines]).replace("```", "'''")
    return "```text\n" + body + ("\n…" if more else "") + "\n```"


def export_project_report(slug: str = None, fmt: str = "") -> dict:
    """
    Write <project>/report/: report.md (the investigation request by request:
    every tool call with its args and output, every figure, the reply), the
    findings with the call that produced each number, steps.json (the
    successful calls in order, to reproduce them), and report.html /
    report.pdf when pandoc (and a LaTeX engine) is installed.
    Returns {"dir", "md", "html", "pdf", "steps", "notes", "name"}.
    """
    if slug is None:
        meta = save_project()
        if not meta:
            raise ValueError("nothing to report yet — load a structure or ask something first")
        slug = meta["slug"]
    d = _project_dir(slug)
    meta = _read_json(d / "project.json") or {}
    snap = _dec(_read_json(d / "session.json") or {})
    reqs = []
    try:
        with open(d / "provenance.jsonl", encoding="utf-8") as fh:
            reqs = [json.loads(ln) for ln in fh if ln.strip()]
    except OSError:
        pass
    out = d / "report"
    figs = out / "figures"
    if out.exists():
        shutil.rmtree(out)
    figs.mkdir(parents=True)
    manifest = meta.get("files") or {}

    def _locate(p: str):
        if p and Path(p).is_file():
            return Path(p)
        e = manifest.get(p) or {}
        c = d / e["copy"] if e.get("copy") else None
        return c if c and c.is_file() else None

    def _figure(p: str):
        src = _locate(p)
        if not src or src.suffix.lower() not in _IMAGE_EXT:
            return None
        dest = figs / src.name
        n = 1
        while dest.exists() and not filecmp.cmp(src, dest, shallow=False):
            dest = figs / f"{src.stem}_{n}{src.suffix}"
            n += 1
        shutil.copy2(src, dest)
        return f"figures/{dest.name}"

    name = meta.get("name", slug)
    focus = snap.get("focus") or {}
    structs = snap.get("structures") or []
    facts = snap.get("facts") or []
    L = [f"# {name}", "",
         f"PARORA project report — exported {time.strftime('%Y-%m-%d %H:%M')}.", "",
         f"- Project started: {meta.get('created', '?').replace('T', ' ')}; last saved: "
         f"{meta.get('updated', '?').replace('T', ' ')}",
         f"- Model: {meta.get('model') or MODEL}"
         + (f"; PARORA commit {_git_rev()}" if _git_rev() else ""),
         f"- Project folder: `{d}`"]
    if focus:
        L.append(f"- Protein: {focus.get('protein_name', '')}"
                 + (f" ({focus['gene']})" if focus.get("gene") else "")
                 + (f", UniProt {focus['accession']}" if focus.get("accession") else "")
                 + (f", {focus['organism']}" if focus.get("organism") else ""))
    if structs:
        L.append("- Structures: " + "; ".join(
            f"{s['pdb_id']} (`{s['path']}`, {s.get('source', '?')})" for s in structs))
    L += ["", "Every number in this report was produced by a tool call, not written by the "
              "model: each finding below names its call, and the session log shows the call's "
              "arguments and output. The model's replies are quoted as they were given; a reply "
              "can be checked against the tool output above it.", ""]

    if facts:
        L += ["## Findings", "",
              "| Id | Request | Call | Result |", "|---|---|---|---|"]
        for f in facts:
            gist = _fact_gist(f).replace("|", "\\|")
            call = f"`{f['tool']}({_md_args(f['args'])})`".replace("|", "\\|")
            on = f" on {f['structure']}" if f.get("structure") else ""
            L.append(f"| {f['id']} | [{f['request']}](#request-{f['request']}) | {call}{on} | "
                     f"{gist} |")
        L.append("")

    steps, figures_all, files_all = [], [], {}
    L += ["## Session log", ""]
    if not reqs:
        L += ["_No request was recorded in this project's provenance log._", ""]
    for r in reqs:
        n = r.get("request")
        at = str(r.get("at", "")).replace("T", " ")
        if r.get("source") in ("panel", "viewer"):
            what = "Viewer edit" if r["source"] == "viewer" else "Toolbar panel action"
            L += [f"### {what} after request {n}", "",
                  f"**Done in the app** ({at}), not asked of the model."]
            if r.get("scene_changed"):
                L.append("  \nChanged without a tool call: "
                         + ", ".join(f"`{k}`" for k in r["scene_changed"])
                         + " — not in steps.json; repeat it by hand to reproduce.")
            L.append("")
        else:
            L += [f"### Request {n}", "", f"**Asked** ({at}): “{r.get('typed', '')}”"]
            if r.get("as_run") and r["as_run"] != r.get("typed"):
                L.append(f"  \n**Run as:** “{r['as_run']}”")
            L.append("")
        calls = r.get("calls") or []
        if calls:
            L.append("**Steps:**")
            L.append("")
        for i, c in enumerate(calls, 1):
            status = c.get("status")
            mark = ("ok" if c.get("ok") else "failed") if status == "ran" else status
            fact = f" → {c['fact']}" if c.get("fact") else ""
            L.append(f"{i}. `{c.get('tool')}({_md_args(c.get('args'))})` — {mark}{fact}")
            if status == "ran":
                L += ["", _indent(_fence(c.get("result")), 3)]
                if c.get("recovery"):
                    rec = c["recovery"]
                    L.append(f"   _Recovered automatically: {rec.get('step')} — "
                             f"{rec.get('detail', '')}_")
                for p in c.get("files") or []:
                    files_all.setdefault(p, c.get("tool"))
                    rel = _figure(p)
                    if rel:
                        figures_all.append(rel)
                        L += ["", f"   ![{Path(p).name}]({rel})"]
                    else:
                        L.append(f"   File: `{p}`")
                if c.get("ok"):
                    steps.append({"step": len(steps) + 1, "request": n, "tool": c.get("tool"),
                                  "args": c.get("args") or {}, "structure": r.get("structure"),
                                  **({"source": r["source"]} if r.get("source") else {})})
            L.append("")
        if r.get("reply"):
            L += ["**Reply:**", "", *("> " + ln if ln.strip() else ">"
                                      for ln in str(r["reply"]).splitlines()), ""]

    if files_all:
        L += ["## Files written", "", "| File | By | SHA-256 (first 12) |", "|---|---|---|"]
        for p, tool in files_all.items():
            src = _locate(p)
            digest = ""
            if src:
                try:
                    import hashlib
                    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
                except OSError:
                    pass
            L.append(f"| `{p}` | {tool} | {digest or 'missing'} |")
        L.append("")
    L += ["## Reproduce", "",
          f"`steps.json` lists the {len(steps)} successful tool call(s) of this project in "
          "order, with their exact arguments. “Replay this project” (or the 📁 Project "
          "panel's Replay button) runs them again in a separate session and compares every "
          "number with the one recorded here; steps that write files or start jobs are "
          "listed, not re-run. Results from the network (RCSB, UniProt, Europe PMC) can "
          "change over time.", ""]

    md = out / "report.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    _write_json(out / "steps.json", steps)
    res = {"dir": str(out), "md": str(md), "html": None, "pdf": None,
           "steps": str(out / "steps.json"), "figures": len(figures_all), "notes": [],
           "name": name}
    pandoc = _pandoc()
    if not pandoc:
        res["notes"].append("pandoc is not installed, so only Markdown was written")
        return res
    title = ["--metadata", f"title={name}"]
    try:
        r = subprocess.run([pandoc, "report.md", "-s", "--embed-resources", *title,
                            "-o", "report.html"], cwd=out, capture_output=True, text=True,
                           timeout=120)
        if r.returncode == 0:
            res["html"] = str(out / "report.html")
        else:
            res["notes"].append("HTML failed: " + r.stderr.strip()[-200:])
    except Exception as e:                              # noqa: BLE001
        res["notes"].append(f"HTML failed: {e}")
    if fmt == "pdf" or os.environ.get("PARORA_REPORT_PDF", "1") != "0":
        engine = _pdf_engine()
        if not engine:
            res["notes"].append("no LaTeX engine (xelatex/lualatex/pdflatex), so no PDF")
        else:
            try:
                r = subprocess.run([pandoc, "report.md", *title, "--pdf-engine", engine,
                                    "-V", "geometry:margin=2cm", "-o", "report.pdf"],
                                   cwd=out, capture_output=True, text=True, timeout=240)
                if r.returncode == 0 and (out / "report.pdf").is_file():
                    res["pdf"] = str(out / "report.pdf")
                else:
                    res["notes"].append("PDF failed: " + r.stderr.strip()[-300:])
            except Exception as e:                      # noqa: BLE001
                res["notes"].append(f"PDF failed: {e}")
    return res


def _indent(text: str, n: int) -> str:
    pad = " " * n
    return "\n".join(pad + ln if ln else ln for ln in text.splitlines())


def export_report_result(fmt: str = "") -> ToolResult:
    try:
        res = export_project_report(None, fmt)
    except Exception as e:                              # noqa: BLE001
        log.warning("Report export failed: %s", e, exc_info=True)
        return _fail(f"Could not write the report: {e}.")
    made = [Path(res["md"]).name] + [Path(res[k]).name for k in ("html", "pdf") if res[k]]
    text = (f"Report for **{res['name']}** written to {res['dir']}/: {', '.join(made)}, plus "
            f"steps.json (every successful call in order, to reproduce the numbers)"
            + (f" and {res['figures']} figure(s)" if res["figures"] else "") + ".")
    if fmt == "pdf" and not res["pdf"]:
        text += " No PDF: " + "; ".join(n for n in res["notes"] if "PDF" in n or "pdf" in n
                                         or "pandoc" in n or "LaTeX" in n)[:300] + "."
    elif res["notes"] and not res["html"]:
        text += " (" + "; ".join(res["notes"])[:200] + ")"
    files = [res["md"], res["steps"]] + [res[k] for k in ("html", "pdf") if res[k]]
    return _ok(text, {**res}, files=files)


# ── Replay ───────────────────────────────────────────────────────────────────
# Re-run a project's successful calls in a fresh, separate session and check
# that each one gives the numbers it gave the first time. The open session is
# not touched. Calls that write files or start jobs are not re-run (they would
# overwrite the originals); undo cannot be replayed as a step.

_REPLAY_SKIP = set(WRITE_TOOLS) | set(JOB_TOOLS) | {"undo_last", "run_recipe", "save_recipe",
                                                    "download_foldseek_database", "ask_user",
                                                    "recall", "list_more_tools"}
_REPLAY_NETWORK = {"protein_function", "protein_structures", "search_literature",
                   "search_structures", "find_structural_neighbors", "describe_fold"}
_NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_NOISE_RE = re.compile(r"\S*/\S+\.\w{2,5}\b|\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds|min|minutes)\b"
                       r"|\b\d{8}-\d{6}\b")


def _replay_numbers(text: str):
    from collections import Counter
    return Counter(_NUM_RE.findall(_NOISE_RE.sub(" ", text or "")))


def _project_steps(slug: str) -> list:
    """The successful calls of a project's provenance log, in order, with the
    result each gave then."""
    steps = []
    try:
        with open(_project_dir(slug) / "provenance.jsonl", encoding="utf-8") as fh:
            reqs = [json.loads(ln) for ln in fh if ln.strip()]
    except OSError:
        return steps
    for r in reqs:
        for c in r.get("calls") or []:
            if c.get("status") == "ran" and c.get("ok") and c.get("tool"):
                steps.append({"step": len(steps) + 1, "request": r.get("request"),
                              "tool": c["tool"], "args": c.get("args") or {},
                              "result": c.get("result") or "",
                              "source": r.get("source") or "agent"})
    return steps


def replay_project(slug: str = None) -> ToolResult:
    """Run the project's steps again in a separate session; compare the numbers."""
    slug = slug or (state.get("project") or {}).get("slug")
    if not slug:
        return _fail("No project is open — open one first (“continue my … analysis”), then "
                     "say “replay this project”.")
    meta = _read_json(_project_dir(slug) / "project.json") or {}
    steps = _project_steps(slug)
    if not steps:
        return _ok(f"Project **{meta.get('name', slug)}** has no recorded tool call to replay.",
                   {"project": slug, "steps": 0})
    g = globals()
    rows, counts = [], {"same": 0, "differs": 0, "failed": 0, "skipped": 0}
    sess = rt.SessionDict()
    with rt.session(sess, lambda *a, **k: None):
        init_session()
        state["project"] = None
        for st_ in steps:
            tool, args = st_["tool"], st_["args"]
            # Agent calls carry the schema's argument names (TOOL_DISPATCH takes
            # them as one dict); panel calls carry the tool_* function's own.
            direct = g.get(f"tool_{tool}")
            if st_["source"] in ("panel", "viewer") and callable(direct):
                fn = lambda a, f=direct: f(**a)                 # noqa: E731
            else:
                fn = TOOL_DISPATCH.get(tool)
            row = {"step": st_["step"], "request": st_["request"], "tool": tool, "args": args,
                   "source": st_["source"]}
            if tool in _REPLAY_SKIP or fn is None:
                row.update(verdict="skipped", why="writes files or starts a job"
                           if tool in WRITE_TOOLS or tool in JOB_TOOLS
                           else "not a replayable tool")
            else:
                t0 = time.time()
                try:
                    raw = fn(args)
                    r = raw if isinstance(raw, ToolResult) else as_tool_result(raw)
                except Exception as e:                  # noqa: BLE001
                    r = _fail(f"{type(e).__name__}: {e}")
                row["ms"] = int((time.time() - t0) * 1000)
                if not r.ok:
                    row.update(verdict="failed", why=r.summary.splitlines()[0][:200]
                               if r.summary else "failed")
                else:
                    old = st_["result"]
                    new = r.summary[:len(old)] if len(old) >= 790 else r.summary
                    a, b = _replay_numbers(old), _replay_numbers(new)
                    if a == b:
                        row["verdict"] = "same"
                    else:
                        row.update(verdict="differs",
                                   was=sorted((a - b).elements())[:8],
                                   now=sorted((b - a).elements())[:8])
                        if tool in _REPLAY_NETWORK:
                            row["why"] = "network result — the database may have changed"
            counts[row["verdict"]] += 1
            rows.append(row)
    out = _project_dir(slug) / "replay"
    out.mkdir(exist_ok=True)
    path = out / f"replay-{time.strftime('%Y%m%d-%H%M%S')}.json"
    _write_json(path, {"project": slug, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "model": None, "counts": counts, "steps": rows})
    lines = [f"Replayed **{meta.get('name', slug)}**: {len(rows)} step(s) — "
             f"{counts['same']} gave the same numbers, {counts['differs']} differ, "
             f"{counts['failed']} failed, {counts['skipped']} not re-run. "
             "Run in a separate session; your open scene is unchanged.", ""]
    for row in rows:
        call = f"`{row['tool']}({_md_args(row['args'])})`"
        if len(call) > 90:
            call = call[:87] + "…`"
        v = {"same": "✓ same", "differs": "≠ differs", "failed": "✗ failed",
             "skipped": "– not re-run"}[row["verdict"]]
        extra = ""
        if row["verdict"] == "differs":
            extra = f" — was {', '.join(row['was']) or '—'}; now {', '.join(row['now']) or '—'}"
        if row.get("why"):
            extra += f" ({row['why']})"
        lines.append(f"{row['step']}. {call} — {v}{extra}")
    lines += ["", f"Full record: {path}"]
    return _ok("\n".join(lines), {"project": slug, "counts": counts, "replay": str(path)},
               files=[str(path)])


__all__ = [n for n in list(globals()) if not n.startswith("__")]
