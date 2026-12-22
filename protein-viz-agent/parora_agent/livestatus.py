# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-21
# =============================================================================
"""
PARORA agent — the live status panel (suggestion.txt S21).

`run_agent(prompt, status)` used to write loose lines into whatever status
box the front end handed it ("Running fetch structure…", "✓ fetch
structure"). A `LiveStatus` wraps that box and keeps the run as data
instead: every tool call in plain words with its start time, elapsed time
and the ToolResult's one-line summary; the plan (S6) as a checklist; research
phases (S20) the same way; a queued job's id (S13). After each event it
draws the whole panel again:

  * into a Streamlit `st.status` box (app.py, app_lite.py): one placeholder
    redrawn as HTML. The running step's clock ticks in CSS alone (an
    animated @property counter), because a Streamlit script cannot redraw
    an element while a tool blocks it;
  * into anything with a `live(snapshot)` method (server.py's SSE stand-in):
    the snapshot dict goes out as one event, and the page draws it with the
    same fields and its own ticking clock.

UI only. Nothing here reaches the model: the agent loop keeps building its
messages exactly as before (CLAUDE.md rule 5), and run_agent() without a
status box (the eval harness) never creates one.

Not part of core._ORDER — like runtime.py it depends on nothing in the
agent, and dispatch.py imports the names the loop needs.
"""

from __future__ import annotations

import html
import time

__all__ = ["LiveStatus", "live_status", "step_text", "render_html", "activity_title"]


# ── Tool names in plain words ────────────────────────────────────────────────

def _a(args: dict, *keys, default: str = "") -> str:
    """The first non-empty argument of `keys`, as short text."""
    for k in keys:
        v = args.get(k)
        if v not in (None, "", [], {}):
            v = ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
            return v if len(v) <= 48 else v[:45] + "…"
    return default


def _on(args: dict, *keys) -> str:
    v = _a(args, *keys)
    return f" on {v}" if v else ""


def _of(args: dict, *keys) -> str:
    v = _a(args, *keys)
    return f" of {v}" if v else ""


def _mutation(args: dict) -> str:
    res, mut = _a(args, "residue"), _a(args, "mutant")
    wt = _a(args, "wildtype")
    return f"{wt}{res}{mut}" if res and mut else (res or "the mutation")


_STEP_TEXT = {
    "add_label":            lambda a: f"Labelling {_a(a, 'target', default='a region')}",
    "add_structure":        lambda a: f"Adding {_a(a, 'pdb_id', default='a structure')} to the scene",
    "align_structures":     lambda a: f"Aligning {_a(a, 'mobile_id', default='two structures')}"
                                      + (f" onto {_a(a, 'reference_id')}" if _a(a, 'reference_id') else ""),
    "analyze_trajectory":   lambda a: f"Analysing the trajectory{_of(a, 'job_id')}",
    "ask_user":             lambda a: "Asking you a question",
    "bfactor_summary":      lambda a: "Summarising B-factors",
    "build_membrane":       lambda a: f"Building a lipid bilayer{_of(a, 'composition', 'lipids')}",
    "cancel_job":           lambda a: f"Cancelling job {_a(a, 'job_id', default='(latest)')}",
    "cancel_membrane_build": lambda a: "Cancelling the membrane build",
    "clear_labels":         lambda a: "Clearing labels",
    "clear_measurements":   lambda a: "Clearing measurement lines",
    "clear_scene":          lambda a: "Clearing the scene",
    "clear_superposition":  lambda a: "Undoing the superposition",
    "color":                lambda a: f"Colouring {_a(a, 'selection', default='the structure')}"
                                      + (f" {_a(a, 'color')}" if _a(a, 'color') else ""),
    "compute_ddg":          lambda a: f"Computing ΔΔG of {_mutation(a)}"
                                      + (f" with {_a(a, 'engine')}" if _a(a, 'engine') else ""),
    "describe_fold":        lambda a: f"Describing the fold{_of(a, 'chain')}",
    "describe_structure":   lambda a: f"Describing {_a(a, 'target', default='the structure')}",
    "detect_contacts":      lambda a: f"Finding contacts between {_a(a, 'sel1', default='two selections')}"
                                      + (f" and {_a(a, 'sel2')}" if _a(a, 'sel2') else ""),
    "detect_hydrogen_bonds": lambda a: "Finding hydrogen bonds",
    "detect_salt_bridges":  lambda a: "Finding salt bridges",
    "dock_ligand":          lambda a: f"Docking {_a(a, 'ligand', default='the ligand')} with Vina",
    "download_foldseek_database": lambda a: "Downloading the Foldseek database",
    "fetch_structure":      lambda a: f"Fetching {_a(a, 'pdb_id', default='a structure')} from the PDB",
    "find_contacts":        lambda a: f"Listing residues near {_a(a, 'target', default='the target')}",
    "find_interactions":    lambda a: f"Finding {_a(a, 'types', default='interactions')}"
                                      + (f" of {_a(a, 'target')}" if _a(a, 'target') else ""),
    "find_pockets":         lambda a: "Finding binding pockets",
    "find_protein":         lambda a: f"Looking up {_a(a, 'name', default='the protein')} in UniProt",
    "find_structural_neighbors": lambda a: "Searching for similar structures with Foldseek",
    "hide":                 lambda a: f"Hiding {_a(a, 'selection', default='a selection')}",
    "hide_all":             lambda a: "Hiding everything",
    "highlight":            lambda a: f"Highlighting {_a(a, 'target', default='a region')}",
    "inspect_preparation":  lambda a: f"Checking {_a(a, 'target', default='the structure')} for simulation problems",
    "job_status":           lambda a: f"Checking job {_a(a, 'job_id', default='status')}",
    "list_labels":          lambda a: "Listing labels",
    "list_more_tools":      lambda a: "Looking for a better tool",
    "list_residues":        lambda a: f"Listing residues{_of(a, 'chain')}",
    "list_structures":      lambda a: "Listing loaded structures",
    "load_local":           lambda a: f"Loading {_a(a, 'filepath', default='a local file')}",
    "load_protein":         lambda a: f"Finding the best structure of {_a(a, 'name', default='the protein')}",
    "measure_angle":        lambda a: "Measuring an angle",
    "measure_dihedral":     lambda a: "Measuring a dihedral",
    "measure_distance":     lambda a: f"Measuring {_a(a, 'a', default='a')}–{_a(a, 'b', default='b')} distance",
    "measure_mda_angle":    lambda a: "Measuring an angle",
    "measure_mda_dihedral": lambda a: "Measuring a dihedral",
    "measure_mda_distance": lambda a: "Measuring a distance",
    "membrane_status":      lambda a: "Checking the membrane build",
    "nearby_residues":      lambda a: f"Finding residues near {_a(a, 'selection', default='the selection')}",
    "orient_membrane":      lambda a: "Placing the protein in a membrane",
    "parameterize_ligand":  lambda a: f"Parameterising {_a(a, 'ligand', default='the ligand')} (GAFF2)",
    "predict_mutation_effect": lambda a: f"Estimating the effect of {_mutation(a)} with ESM-2",
    "predict_structure":    lambda a: f"Predicting the structure{_of(a, 'protein', 'name')} with ESMFold",
    "prepare_structure":    lambda a: f"Preparing {_a(a, 'target', default='the structure')} for simulation",
    "protein_function":     lambda a: f"Reading what {_a(a, 'name', default='the protein')} does (UniProt)",
    "protein_structures":   lambda a: f"Listing PDB structures{_of(a, 'name')}",
    "recall":               lambda a: f"Recalling earlier results{_on(a, 'topic')}",
    "remove_solvent":       lambda a: "Removing water",
    "remove_structure":     lambda a: f"Removing {_a(a, 'target', default='a structure')}",
    "render_image":         lambda a: "Ray-tracing an image with PyMOL",
    "run_recipe":           lambda a: f"Running the {_a(a, 'name', default='')} recipe".replace("the  ", "a "),
    "run_simulation":       lambda a: "Starting " + {"minimize": "an energy minimisation",
                                                     "md": "an MD run"}.get(
                                          _a(a, 'protocol'), "a simulation")
                                      + (f" of {_a(a, 'target')}" if _a(a, 'target') else "")
                                      + " (OpenMM)",
    "save_recipe":          lambda a: f"Saving recipe {_a(a, 'name')}".rstrip(),
    "save_structure":       lambda a: "Saving the structure",
    "score_conservation":   lambda a: f"Scoring conservation{_of(a, 'chain')}",
    "search_literature":    lambda a: f"Searching the literature{_on(a, 'topic', 'protein', 'ligand')}",
    "select":               lambda a: f"Selecting {_a(a, 'expression', 'name', default='residues')}",
    "select_by_bfactor":    lambda a: "Selecting by B-factor",
    "select_within":        lambda a: f"Selecting residues within {_a(a, 'radius', default='?')} Å",
    "set_active_structure": lambda a: f"Switching to {_a(a, 'target', default='another structure')}",
    "set_background":       lambda a: f"Setting the background {_a(a, 'color')}".rstrip(),
    "set_transparency":     lambda a: "Setting transparency",
    "setup_amber":          lambda a: f"Building an Amber system{_of(a, 'target')}",
    "setup_gromacs":        lambda a: "Writing GROMACS run files",
    "setup_oniom":          lambda a: f"Writing an ONIOM QM/MM input{_on(a, 'center')}",
    "setup_qm":             lambda a: f"Cutting a QM cluster{_on(a, 'center', 'target')}",
    "setup_rosetta_docking": lambda a: "Writing Rosetta docking files",
    "show":                 lambda a: f"Showing {_a(a, 'selection', default='the structure')}"
                                      + (f" as {_a(a, 'rep_type')}" if _a(a, 'rep_type') else ""),
    "show_all":             lambda a: f"Showing everything{(' as ' + _a(a, 'rep_type')) if _a(a, 'rep_type') else ''}",
    "show_structure":       lambda a: f"Toggling {_a(a, 'target', default='a structure')}",
    "summarize_chains":     lambda a: "Summarising chains",
    "superpose_structures": lambda a: f"Superposing {_a(a, 'mobile', default='structures')}"
                                      + (f" onto {_a(a, 'reference')}" if _a(a, 'reference') else ""),
    "undo_last":            lambda a: "Undoing the last request",
    "zoom":                 lambda a: f"Zooming to {_a(a, 'selection', default='the selection')}",
}


def step_text(name: str, args: dict | None = None) -> str:
    """One tool call in plain words: "Fetching 3PTB from the PDB"."""
    fn = _STEP_TEXT.get(name)
    if fn is not None:
        try:
            return fn(args or {})
        except Exception:                       # noqa: BLE001 — a label never breaks a run
            pass
    return name.replace("_", " ").capitalize()


def _gist(summary: str) -> str:
    """A ToolResult summary cut to one line for the panel."""
    line = " ".join(str(summary or "").split("\n", 1)[0].split())
    return line if len(line) <= 180 else line[:177] + "…"


def _fmt(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 60}:{s % 60:02d}"


# ── The tracker ──────────────────────────────────────────────────────────────

class LiveStatus:
    """
    One request's live panel. Wraps the front end's status box; the agent
    loop calls note / tool_start / tool_end / plan / phases, and keeps
    calling the old update / write / empty().markdown API where it still
    does (those become notes).
    """

    def __init__(self, box):
        self.box = box
        self.t0 = time.time()
        self.label = "Working on it…"
        self.label_t0 = self.t0
        self.steps: list[dict] = []
        self.notes: list[str] = []
        self.plan_items: list[dict] | None = None
        self.phase_items: list[dict] | None = None
        self.done = False
        self._renders = 0
        # Looked up on the class: a Streamlit DeltaGenerator answers any
        # attribute name on the instance with a stub that raises when called.
        self._sink = box.live if callable(getattr(type(box), "live", None)) else None
        self._slot = None
        if self._sink is None:
            try:
                self._slot = box.empty()
            except Exception:                   # noqa: BLE001
                self._slot = None

    # ── events ──────────────────────────────────────────────────────────────

    def note(self, msg: str) -> None:
        """A high-level loop step ("Planning the steps…") — becomes the header."""
        msg = str(msg).strip()
        if not msg:
            return
        if msg != self.label:
            self.label, self.label_t0 = msg, time.time()
        self._label_out(msg)
        self._render()

    def tool_start(self, name: str, args: dict | None = None) -> dict:
        step = {"n": len(self.steps) + 1, "tool": name, "text": step_text(name, args),
                "state": "running", "t0": time.time(), "ms": None, "summary": "",
                "job": None}
        self.steps.append(step)
        self.label, self.label_t0 = step["text"] + "…", step["t0"]
        self._label_out(self.label)
        self._render()
        return step

    def tool_end(self, step: dict | None, name: str, result, ms: float | None = None,
                 recovery: dict | None = None) -> None:
        if step is None:                        # a call that never got a start
            step = self.tool_start(name, {})
        ok = bool(getattr(result, "ok", True))
        data = getattr(result, "data", None) or {}
        step["state"] = "done" if ok else "failed"
        step["ms"] = round(ms if ms is not None else (time.time() - step["t0"]) * 1000)
        gist = _gist(getattr(result, "summary", result))
        # S8: what the recovery ladder did, in its own words ("'BEN' is the
        # ligand's residue name"), not its step name.
        detail = str((recovery or {}).get("detail") or "")[:100]
        if recovery and name != step["tool"]:
            gist = f"first try failed; {step_text(name, {}).lower()} answered — {gist}"
        elif recovery and recovery.get("step") not in ("ask", "report"):
            gist = f"first try failed, fixed and retried{f' ({detail})' if detail else ''} — {gist}"
        step["summary"] = gist
        if data.get("needs_user_choice"):
            step["state"] = "asked"
        job = data.get("job_id")
        if job and name in ("run_simulation", "build_membrane", "download_foldseek_database") \
                and data.get("status") in ("queued", "running"):
            step["job"] = str(job)
        self._render()

    def held(self, names: list) -> None:
        """Writes waiting for the user's Yes / No (S9)."""
        for name in names:
            self.steps.append({"n": len(self.steps) + 1, "tool": name,
                               "text": step_text(name, {}), "state": "held",
                               "t0": time.time(), "ms": 0,
                               "summary": "waiting for your Yes / No", "job": None})
        self._render()

    def plan(self, plan: dict | None) -> None:
        """The S6 plan as a checklist: the first open step is the current one."""
        if not plan or not plan.get("steps"):
            return
        cur = None if self.done else next(
            (s["n"] for s in plan["steps"] if s.get("status", "pending") == "pending"), None)
        items = [{"text": f"{s['n']}. {s['goal']}",
                  "state": "current" if s["n"] == cur else s.get("status", "pending"),
                  "note": s.get("note") or ""} for s in plan["steps"]]
        self.plan_items = items
        self._render()

    def phases(self, rec: dict | None) -> None:
        """Research mode's phases (S20) the same way: one row per phase."""
        if not rec or not rec.get("phases"):
            return
        items = []
        for i, ph in enumerate(rec["phases"]):
            marks = [s.get("status", "pending") for s in ph.get("steps", [])]
            if i < rec.get("phase", 0) or (marks and all(m != "pending" for m in marks)):
                st = "failed" if marks and all(m == "failed" for m in marks) else "done"
            elif i == rec.get("phase", 0) and not rec.get("done"):
                st = "current"
            else:
                st = "pending"
            n_done = sum(m == "done" for m in marks)
            items.append({"text": f"{i + 1}. {ph.get('name', 'phase')}", "state": st,
                          "note": f"{n_done}/{len(marks)} steps" if marks else ""})
        self.phase_items = items
        self._render()

    def finish(self) -> dict:
        """The run is over: stop every clock and return the record to keep."""
        self.done = True
        now = time.time()
        for s in self.steps:
            if s["state"] == "running":
                s["state"], s["ms"] = "done", round((now - s["t0"]) * 1000)
        if self.plan_items:
            for it in self.plan_items:
                if it["state"] == "current":
                    it["state"] = "pending"
        self.label = "Done"
        self._render()
        return self.snapshot()

    # ── the old st.status API, still used here and there ────────────────────

    def update(self, label=None, **kw):
        if label:
            self.note(label)
        if kw and self._sink is None:
            try:
                self.box.update(**kw)
            except Exception:                   # noqa: BLE001
                pass

    def write(self, msg, *_, **__):
        msg = str(msg).strip()
        if msg and msg != self.label:
            self.notes.append(msg)
            self._render()

    def markdown(self, msg, *_, **__):
        self.write(msg)

    def empty(self):
        return self

    # ── drawing ─────────────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        """Everything the panel shows, as JSON-able data (SSE, chat record)."""
        return {"label": self.label, "label_t0": self.label_t0, "t0": self.t0,
                "now": time.time(), "done": self.done,
                "steps": [dict(s) for s in self.steps],
                "plan": self.plan_items, "phases": self.phase_items,
                "notes": self.notes[-6:]}

    def _label_out(self, text: str) -> None:
        # The st.status header is left alone: on Streamlit 1.63 any
        # update(label=...) collapses the box (checked in a browser, and the
        # old per-step relabelling did the same), so the current step and its
        # clock are the panel's own first line instead. The SSE sink sends
        # the label with every snapshot.
        return

    def _render(self) -> None:
        self._renders += 1
        if self._sink is not None:
            try:
                self._sink(self.snapshot())
            except Exception:                   # noqa: BLE001
                pass
            return
        if self._slot is None:
            return
        try:
            self._slot.markdown(render_html(self.snapshot(), live=not self.done,
                                            flip=self._renders % 2),
                                unsafe_allow_html=True)
        except Exception:                       # noqa: BLE001
            pass


def live_status(status):
    """Wrap a front end's status box once; None stays None (the eval harness)."""
    if status is None or isinstance(status, LiveStatus):
        return status
    return LiveStatus(status)


# ── HTML for Streamlit (and the chat record) ─────────────────────────────────

# Elapsed time that ticks with no Python running: two integer custom
# properties animated in steps, printed by a CSS counter. A negative delay
# starts the clock at the time already spent. Two copies of the keyframes (A
# and B), swapped on every redraw, so a reused DOM node restarts its clock
# instead of jumping by the delay a second time.
_CSS = """<style>
@property --pps{syntax:'<integer>';initial-value:0;inherits:false}
@property --ppm{syntax:'<integer>';initial-value:0;inherits:false}
@keyframes ppsA{from{--pps:0}to{--pps:60}}@keyframes ppsB{from{--pps:0}to{--pps:60}}
@keyframes ppmA{from{--ppm:0}to{--ppm:600}}@keyframes ppmB{from{--ppm:0}to{--ppm:600}}
.pp{font-size:.84rem;line-height:1.45}
.pp .pp-h{font-weight:600;margin:.1rem 0 .35rem}
.pp .pp-k{font-size:.72rem;text-transform:uppercase;letter-spacing:.05em;color:#64748b;margin:.5rem 0 .15rem}
.pp ul{list-style:none;padding:0;margin:0}
.pp li{margin:.1rem 0;padding:0}
.pp .pp-row{display:flex;gap:.45rem;align-items:baseline}
.pp .pp-ic{width:1.1rem;flex:none;text-align:center}
.pp .pp-tx{flex:1}
.pp .pp-t{flex:none;font-variant-numeric:tabular-nums;color:#64748b;font-size:.78rem}
.pp .pp-sum{color:#475569;font-size:.78rem;margin-left:1.55rem}
.pp .pp-job{color:#650032;font-size:.78rem;margin-left:1.55rem}
.pp .pending{color:#94a3b8}
.pp .current .pp-tx{font-weight:600}
.pp .failed .pp-tx{color:#b91c1c}
.pp .pp-tick::after{counter-reset:m var(--ppm) s var(--pps);
  content:counter(m) ":" counter(s,decimal-leading-zero);
  animation:var(--ppan) 60s steps(60) infinite,var(--ppbn) 36000s steps(600) infinite;
  animation-delay:var(--ppd),var(--ppd)}
.pp .pp-spin{display:inline-block;width:.7rem;height:.7rem;border:2px solid #cbd5e1;
  border-top-color:#650032;border-radius:50%;animation:ppspin .8s linear infinite}
@keyframes ppspin{to{transform:rotate(360deg)}}
</style>"""

_ICON = {"done": "✓", "failed": "✗", "skipped": "–", "pending": "☐", "asked": "❔",
         "held": "⏸", "current": "▶"}


def _clock(seconds: float, live: bool, flip: int) -> str:
    if not live:
        return f"<span class='pp-t'>{_fmt(seconds)}</span>"
    ab = "AB"[flip]
    return (f"<span class='pp-t pp-tick' style='--ppd:-{seconds:.1f}s;"
            f"--ppan:pps{ab};--ppbn:ppm{ab}'></span>")


def _checklist(title: str, items: list) -> str:
    rows = []
    for it in items:
        note = f" — {html.escape(it['note'])}" if it.get("note") else ""
        rows.append(f"<li class='{it['state']}'><div class='pp-row'>"
                    f"<span class='pp-ic'>{_ICON.get(it['state'], '☐')}</span>"
                    f"<span class='pp-tx'>{html.escape(it['text'])}{note}</span></div></li>")
    return f"<div class='pp-k'>{title}</div><ul>{''.join(rows)}</ul>"


def activity_title(snap: dict | None) -> str:
    """The collapsed header of a finished run kept under its reply; '' = nothing to show."""
    if not snap or not (snap.get("steps") or snap.get("plan") or snap.get("phases")):
        return ""
    n = len(snap.get("steps") or [])
    bad = sum(s["state"] == "failed" for s in snap.get("steps") or [])
    return (f"🧭 What I did · {n} step{'s' if n != 1 else ''}"
            + (f" ({bad} failed)" if bad else "")
            + f" · {_fmt((snap.get('now') or 0) - (snap.get('t0') or 0))}")


def render_html(snap: dict, live: bool = True, flip: int = 0) -> str:
    """The panel as HTML. live=False: a finished run, every clock stopped."""
    now = snap.get("now") or time.time()
    out = [_CSS, "<div class='pp'>"]
    if live:
        out.append(f"<div class='pp-row pp-h'><span class='pp-ic'><span class='pp-spin'></span>"
                   f"</span><span class='pp-tx'>{html.escape(snap['label'])}</span>"
                   f"{_clock(now - snap['label_t0'], True, flip)}</div>")
    else:
        out.append(f"<div class='pp-row pp-h'><span class='pp-ic'>✓</span><span class='pp-tx'>"
                   f"{len(snap['steps'])} step(s)</span>"
                   f"<span class='pp-t'>total {_fmt(now - snap['t0'])}</span></div>")
    if snap.get("phases"):
        out.append(_checklist("Research phases", snap["phases"]))
    if snap.get("plan"):
        out.append(_checklist("Plan", snap["plan"]))
    if snap["steps"]:
        out.append("<div class='pp-k'>Steps</div><ul>")
        for s in snap["steps"]:
            running = s["state"] == "running"
            icon = "<span class='pp-spin'></span>" if running else _ICON.get(s["state"], "•")
            secs = (now - s["t0"]) if running else (s["ms"] or 0) / 1000
            out.append(f"<li class='{'current' if running else s['state']}'><div class='pp-row'>"
                       f"<span class='pp-ic'>{icon}</span>"
                       f"<span class='pp-tx'>{html.escape(s['text'])}</span>"
                       f"{_clock(secs, running and live, flip)}</div>")
            if s.get("summary"):
                out.append(f"<div class='pp-sum'>{html.escape(s['summary'])}</div>")
            if s.get("job"):
                out.append(f"<div class='pp-job'>⏱ Job {html.escape(s['job'])} runs in the "
                           f"background — ask “job status {html.escape(s['job'])}”.</div>")
            out.append("</li>")
        out.append("</ul>")
    out.append("</div>")
    return "".join(out)
