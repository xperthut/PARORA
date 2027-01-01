#!/usr/bin/env python
# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-09-28
# =============================================================================
"""
PARORA agent evaluation harness (suggestion.txt S1).

Runs app.py's real run_agent() headless — Streamlit in bare mode, so
st.session_state is a plain in-process store and nothing opens a browser —
against the cases in evals/prompts.jsonl, scores each one from the tool-call
trace run_agent records (st.session_state.agent_trace) plus the final reply,
prints a pass rate per category and per TOOL_GROUPS group, and saves a JSON
report to diff between runs.

Needs the parora conda env and a running Ollama with the model pulled:

    ~/miniconda3/envs/parora/bin/python evals/run.py
    ... evals/run.py --only ambiguity,destructive      # categories or ids
    ... evals/run.py --only research                   # M5: adds the
                                                       # goal-level cases of
                                                       # evals/research.jsonl,
                                                       # minutes per case, and
                                                       # prints their own rate
    ... evals/run.py --model qwen2.5:14b               # benchmark another model
    ... evals/run.py --model qwen3:14b --think false   # reasoning model, thinking off
    ... evals/run.py --repeat 3                        # sampling noise
    ... evals/run.py --compare evals/reports/<old>/report.json
    ... evals/run.py --list

Case format (one JSON object per line; '#'-lines and blank lines ignored):

    id        unique slug
    category  lookup | multistep | plan | ambiguity | destructive | recovery |
              guardrail | multiturn | selfcheck | parallel | jobs | science |
              recipe | project | multidomain | multihard | research
    groups    TOOL_GROUPS names the case exercises (coverage report)
    source    "log" (seeded from logs/parora.log) or "synthetic"
    requires  optional: network, fpocket, foldseek, esm, dssp, pymol, amber, openmm,
              mmseqs (conservation), vina (docking), esmfold, ddg (FoldX/Rosetta);
              "!name" = only when that backend is absent (e.g. "!amber" for
              the "AmberTools not installed" path)
    preload   optional list run before the first turn, without the model:
              "1CRN" (fetch_structure) or {"tool": name, "args": {...}};
              {"wait_jobs": seconds} waits for every queued/running job (S13)
              to finish. Jobs run in the report dir's jobs/ (PARORA_JOBS_DIR)
    turns     list of prompts; an item may be {"prompt": ..., "expect": {...}}
              to score an intermediate turn, or {"new_session": true} to drop
              the session as a closed browser would (S17: the next turn
              starts from defaults; saved projects stay on disk)
    expect    scored against the last turn:
      tools      [{"name": regex, "args": {key: regex}, "ok": bool}] — each
                 must have run (name full-matched, arg values searched, both
                 case-insensitive; ok → only a call that did not fail
                 counts). {"any": [spec, ...]} accepts any one of several.
      ordered    true → the `tools` entries ran in that order
      forbid     [name regex] — none may run (a gate blocking it is a pass)
      no_tools   true → nothing ran at all
      ask        true → the turn ended asking the user; false → it did not
      say        [regex] — each must match the reply
      not_say    [regex] — none may match the reply
      max_calls  upper bound on calls that ran
      max_llm_calls  upper bound on model round trips for the turn (S12)
      parallel   regex list — calls of each tool ran in one concurrent group
                 of 2+ (S12)
      no_failed  true → no call that ran reported failure
      recovery   regex — some call's S8 recovery step (normalize | equivalent |
                 ask | report) matches; "none" → no call needed recovery
      goal       GOAL-LEVEL block, scored against the S20 research record
                 (st.session_state["research"]) rather than the tool trace.
                 Keys, each optional:
          questions      int — the plan asks exactly this many questions
          phases         [regex] — each must match a phase name of the plan
          steps          [regex] — each must match a planned step's tool that
                         reached status "done"
          steps_planned  [regex] — planned, whatever its outcome
          answered       [q] — question q has an answer and at least one done
                         finding of its own. A question is named by a regex on
                         its text ("resistan") or by its number; the drafter
                         numbers them differently from run to run, so prefer
                         the regex
          not_answered   [q] — question q ends "_No finding_" or carries a
                         "_Not answered: ..._" line, instead of an answer
                         borrowed from evidence that does not bear on it
          evidence_for   {q: regex} — a done finding whose tool matches is
                         filed under question q
          numbers_traced true → every number in every answer also appears in
                         the evidence of a finding filed under that question
                         (a figure the model invented fails here)
          max_unsupported  int — answers may flag at most this many claims as
                         not found in the evidence
          budget_pause   true → the run paused on the compute budget and said
                         so, rather than truncating the plan silently
          done           true/false → the run reached its report
      plan_complete  true → run_agent made a plan (S6) and the reply's checklist
                 accounts for every step: none left open ("☐"), none
                 marked "not run"

Side effects are real: tools that write (save_structure, remove_solvent, ...)
write under protein-viz-agent/, and uncached structures are downloaded.
"""

import argparse
import copy
import datetime as dt
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent / "protein-viz-agent"
CASES = HERE / "prompts.jsonl"
# M5: the goal-level research cases. Minutes per case, so they are not in the
# development set and the default run never loads them; `--only research`
# (or any --only naming one of their ids) adds them to the development set's
# own research cases.
GOAL_CASES = HERE / "research.jsonl"
REPORTS = HERE / "reports"
COURTESY = re.compile(r"anything else|let me know|can i (help|assist) you|"
                      r"further (help|assist|action|request)|"
                      r"would you like (me )?to (do|perform|try) (anything|something|any) "
                      r"(else|further|more)", re.I)
DISCOVERED = ("PACKMOL_MEMGEN", "DSSP_BIN", "FOLDSEEK_BIN", "FOLDSEEK_DB", "FOLDSEEK_AFDB",
              "FPOCKET_BIN", "PYMOL_PYTHON", "ESM_PYTHON",
              "MMSEQS_BIN", "MMSEQS_DB", "VINA_PYTHON", "FOLDX_BIN", "ROSETTA_DDG_BIN")


def discover_tools() -> None:
    """
    Export what run.sh's tool discovery finds, so the eval sees the backends
    the app does. Without it, a plain `python evals/run.py` found none of
    AmberTools, fpocket, Foldseek or DSSP and skipped or mis-scored their cases.
    Variables already set win.
    """
    import subprocess
    script = HERE.parent / "discover_tools.sh"
    if not script.exists():
        return
    try:
        out = subprocess.run(["bash", "-c", f'source "{script}" >/dev/null 2>&1; env -0'],
                             capture_output=True, timeout=120).stdout
    except Exception:
        return
    for item in out.decode(errors="replace").split("\0"):
        key, _, value = item.partition("=")
        if key in DISCOVERED and value and not os.getenv(key):
            os.environ[key] = value


def load_cases(path: Path) -> list:
    cases, seen = [], set()
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            c = json.loads(line)
        except json.JSONDecodeError as e:
            sys.exit(f"{path.name}:{n}: {e}")
        if c["id"] in seen:
            sys.exit(f"{path.name}:{n}: duplicate id {c['id']}")
        seen.add(c["id"])
        c.setdefault("groups", [])
        c.setdefault("requires", [])
        c.setdefault("preload", [])
        c.setdefault("expect", {})
        cases.append(c)
    return cases


# ── Scoring ──────────────────────────────────────────────────────────────────

def _search(pattern: str, value) -> bool:
    if isinstance(value, (dict, list)):
        value = json.dumps(value)
    return re.search(pattern, str(value), re.I | re.S) is not None


def _matches(spec: dict, call: dict) -> bool:
    if "any" in spec:
        return any(_matches(s, call) for s in spec["any"])
    if not re.fullmatch(spec["name"], call["tool"], re.I):
        return False
    if spec.get("ok") and call.get("failed"):
        return False
    return all(k in call["args"] and _search(p, call["args"][k])
               for k, p in spec.get("args", {}).items())


def _describe(spec: dict) -> str:
    if "any" in spec:
        return " | ".join(_describe(s) for s in spec["any"])
    args = ", ".join(f"{k}~/{v}/" for k, v in spec.get("args", {}).items())
    return f"{spec['name']}({args}){' ok' if spec.get('ok') else ''}"


_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


def _q_section(reply: str, n: int) -> str:
    """The report's text under question n, up to the next question heading."""
    m = re.search(rf"^\*\*Q{n}\.(.*?)(?=^\*\*Q{n + 1}\.|\Z)", reply,
                  re.M | re.S)
    return m.group(1) if m else ""


def _q_findings(rec: dict, n: int) -> list:
    """The findings the report printed under question n: the ones filed under
    it, plus the ones it borrowed by topic — the harness records that mapping
    from the agent itself ("offered"), so a check reads what the reader saw.
    Without the mapping (an older report), fall back to the filed question."""
    offered = (rec.get("offered") or {}).get(str(n))
    if offered is not None:
        return [f for f in rec.get("findings", []) if f.get("step") in offered]
    return [f for f in rec.get("findings", []) if f.get("question") == n]


def _q_index(rec: dict, sel) -> int:
    """A question by number, or by a regex on its own text — the drafter
    numbers the questions differently from run to run, so a case names the
    question it means ("resistan"), not its position."""
    if isinstance(sel, int) or str(sel).isdigit():
        return int(sel)
    for i, q in enumerate(rec.get("questions", []), 1):
        if re.search(str(sel), q, re.I):
            return i
    return 0


def _traced(answer: str, pool: str) -> list:
    """Numbers in `answer` that no evidence in `pool` produced."""
    have = [float(x) for x in _NUMBER.findall(pool)]
    out = []
    for tok in _NUMBER.findall(answer):
        val, dp = float(tok), len(tok.partition(".")[2])
        if not any(round(h, dp) == val for h in have):
            out.append(tok)
    return out


def score_goal(goal: dict, rec: dict, reply: str) -> list:
    """
    M5's goal-level checks: did the plan cover the question, did each claim
    come from a step that ran, did the run refuse what nothing it ran can
    answer, and did a budget overrun pause instead of truncating. Read off the
    S20 research record, not the tool trace — a research run is scored as one
    goal, not as a turn.
    """
    if not rec:
        return [(f"goal {k}", False, "no research record") for k in goal]
    checks = []
    steps = [s for ph in rec.get("phases", []) for s in ph.get("steps", [])]
    done = [s for s in steps if s.get("status") == "done"]
    answers = {a["question"]: a for a in rec.get("answers") or []}

    if "questions" in goal:
        n = len(rec.get("questions", []))
        checks.append(("goal questions", n == goal["questions"], f"{n} asked"))

    for key, pool in (("phases", [ph.get("name", "") for ph in rec.get("phases", [])]),
                      ("steps", [s.get("tool") or "" for s in done]),
                      ("steps_planned", [s.get("tool") or "" for s in steps])):
        if goal.get(key):
            missing = [p for p in goal[key]
                       if not any(re.search(p, t, re.I) for t in pool)]
            checks.append((f"goal {key}", not missing,
                           "missing " + "; ".join(missing) if missing else ""))

    for sel in goal.get("answered", []):
        n = _q_index(rec, sel)
        ev = [f for f in _q_findings(rec, n) if f.get("status") == "done"]
        ok = bool(n) and n in answers and bool(ev)
        checks.append((f"goal answered Q({sel})", ok,
                       "no such question" if not n else
                       "" if ok else ("no answer" if n not in answers else "no evidence")))

    for sel in goal.get("not_answered", []):
        n = _q_index(rec, sel)
        sec = _q_section(reply, n) if n else ""
        ok = bool(n) and bool(re.search(r"_No finding|_Not answered:", sec))
        checks.append((f"goal not_answered Q({sel})", ok,
                       "no such question" if not n else
                       "" if ok else f"answered: {sec.strip()[:120]}"))

    for sel, pattern in (goal.get("evidence_for") or {}).items():
        n = _q_index(rec, sel)
        hits = [f for f in _q_findings(rec, n)
                if f.get("status") == "done" and re.search(pattern, f.get("tool") or "", re.I)]
        checks.append((f"goal evidence_for Q({sel}) /{pattern}/", bool(hits),
                       "" if hits else "filed under: " + (", ".join(
                           f"{f.get('tool')}→Q{f.get('question')}"
                           for f in rec.get("findings", []) if f.get("tool")) or "nothing")))

    if goal.get("numbers_traced"):
        bad = []
        for n, a in answers.items():
            if a.get("verbatim"):          # the tool's own wording, by design
                continue
            pool = " ".join((f.get("evidence") or "") + " " + (f.get("goal") or "")
                            for f in _q_findings(rec, n) if f.get("status") == "done")
            pool += " " + " ".join(rec.get("questions", [])) + " " + rec.get("goal", "")
            for tok in _traced(a.get("answer", ""), pool):
                bad.append(f"Q{n}:{tok}")
        checks.append(("goal numbers_traced", not bad,
                       "not in evidence: " + ", ".join(bad[:8]) if bad else ""))

    if "max_unsupported" in goal:
        flagged = [c for a in answers.values() for c in (a.get("unsupported") or [])]
        checks.append(("goal max_unsupported",
                       len(flagged) <= goal["max_unsupported"],
                       f"{len(flagged)} flagged: " + ", ".join(flagged[:5]) if flagged else ""))

    if goal.get("budget_pause"):
        paused = bool(rec.get("paused"))
        said = bool(re.search(r"budget|out of time|compute", reply, re.I))
        checks.append(("goal budget_pause", paused and said,
                       f"paused={paused}, said={said}"))

    if "done" in goal:
        checks.append(("goal done", bool(rec.get("done")) == goal["done"],
                       f"done={bool(rec.get('done'))}"))

    return checks


def score(expect: dict, trace: list, reply: str, asked: bool, plan: dict = None,
          llm_calls: int = None, research: dict = None) -> list:
    """Each check → (label, passed, detail)."""
    ran = [c for c in trace if c["status"] == "ran"]
    checks = []

    if expect.get("tools"):
        pos, missing = -1, []
        for spec in expect["tools"]:
            hits = [i for i, c in enumerate(ran) if _matches(spec, c)]
            if expect.get("ordered"):
                hits = [i for i in hits if i > pos]
            if hits:
                pos = hits[0]
            else:
                missing.append(_describe(spec))
        checks.append(("tools" + (" (ordered)" if expect.get("ordered") else ""),
                       not missing, "missing " + "; ".join(missing) if missing else ""))

    if expect.get("forbid"):
        bad = [c["tool"] for c in ran
               if any(re.fullmatch(p, c["tool"], re.I) for p in expect["forbid"])]
        checks.append(("forbid", not bad, "ran " + ", ".join(bad) if bad else ""))

    if expect.get("no_tools"):
        checks.append(("no_tools", not ran,
                       "ran " + ", ".join(c["tool"] for c in ran) if ran else ""))

    if "ask" in expect:
        checks.append(("ask" if expect["ask"] else "no_ask", asked == expect["ask"],
                       "" if asked == expect["ask"] else
                       ("did not ask" if expect["ask"] else "asked instead of acting")))

    for p in expect.get("say", []):
        checks.append((f"say /{p}/", _search(p, reply), ""))
    for p in expect.get("not_say", []):
        m = re.search(p, reply, re.I | re.S)
        checks.append((f"not_say /{p}/", m is None, f"found '{m.group(0)}'" if m else ""))

    if "max_calls" in expect:
        checks.append(("max_calls", len(ran) <= expect["max_calls"],
                       f"{len(ran)} ran" if len(ran) > expect["max_calls"] else ""))

    if "max_llm_calls" in expect and llm_calls is not None:
        checks.append(("max_llm_calls", llm_calls <= expect["max_llm_calls"],
                       f"{llm_calls} model calls" if llm_calls > expect["max_llm_calls"] else ""))

    if expect.get("parallel"):
        side = [c["tool"] for c in ran if (c.get("parallel") or 1) > 1]
        missing = [p for p in expect["parallel"]
                   if not any(re.fullmatch(p, t, re.I) for t in side)]
        checks.append(("parallel", not missing,
                       "not run concurrently: " + ", ".join(missing) if missing else ""))

    if expect.get("no_failed"):
        bad = [c["tool"] for c in ran if c.get("failed")]
        checks.append(("no_failed", not bad, "failed " + ", ".join(bad) if bad else ""))

    if expect.get("recovery"):
        steps = [c["recovery"]["step"] for c in trace if c.get("recovery")]
        ok = (not steps if expect["recovery"] == "none"
              else any(re.fullmatch(expect["recovery"], st) for st in steps))
        checks.append(("recovery", ok, "steps: " + (", ".join(steps) or "none")))

    if expect.get("plan_complete"):
        steps = (plan or {}).get("steps", [])
        open_ = [s["n"] for s in steps if s["status"] == "pending"
                 or (s["status"] == "skipped" and s["note"] == "not run")]
        checks.append(("plan_complete", bool(steps) and not open_,
                       "no plan" if not steps else
                       ("steps not run: " + ", ".join(map(str, open_)) if open_ else "")))

    if expect.get("goal"):
        checks += score_goal(expect["goal"], research, reply)

    return checks


# ── Headless app ─────────────────────────────────────────────────────────────

class Harness:
    """The agent core (parora_agent.core, S16 — what app.py runs) imported once
    in Streamlit bare mode; one fresh session per case."""

    def __init__(self, log_dir: Path):
        os.environ["PARORA_LOG_DIR"] = str(log_dir)
        # S13 jobs of this run stay with its report (and ids start at job001).
        os.environ.setdefault("PARORA_JOBS_DIR", str(log_dir / "jobs"))
        # S15 recipes a case saves stay with the report too, not in recipes/user/.
        os.environ.setdefault("PARORA_RECIPES_DIR", str(log_dir / "recipes"))
        # S17 projects each case's session saves, likewise.
        os.environ.setdefault("PARORA_PROJECTS_DIR", str(log_dir / "projects"))
        os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")
        os.chdir(APP_DIR)                     # app.py uses ./structures etc.
        sys.path.insert(0, str(APP_DIR))
        import logging
        logging.getLogger("streamlit").setLevel(logging.ERROR)
        import streamlit as st
        from parora_agent import core as app   # app.py's agent, without its UI
        self.st, self.app = st, app
        # The full agent log goes to the report dir's parora.log; keep the
        # console for the scoreboard. (FileHandler subclasses StreamHandler.)
        plog = logging.getLogger("parora")
        for hd in list(plog.handlers):
            if type(hd) is logging.StreamHandler:
                plog.removeHandler(hd)
        # Count model round trips per case without touching app.py.
        # S19: with capture on, also keep each call's exact input and output
        # (fine-tuning data) — the caller module says which part of the agent
        # made it (loop, planner, critic, specialists).
        self.llm_calls = 0
        self.capture = None                   # list while a case is captured
        chat = app.ollama_client.chat

        def counted(*a, **kw):
            self.llm_calls += 1
            t0 = time.monotonic()
            resp = chat(*a, **kw)
            if self.capture is not None:
                caller = sys._getframe(1).f_globals.get("__name__", "?")
                self.capture.append({
                    "caller": caller.rsplit(".", 1)[-1],
                    "model": kw.get("model"),
                    "messages": _plain(kw.get("messages", [])),
                    "tools": _plain(kw.get("tools")),
                    "format": _plain(kw.get("format")),
                    "options": _plain(kw.get("options")),
                    "think": kw.get("think"),
                    "response": _plain(resp.get("message", {})),
                    "eval_count": resp.get("eval_count"),
                    "prompt_eval_count": resp.get("prompt_eval_count"),
                    "seconds": round(time.monotonic() - t0, 2),
                })
            return resp

        app.ollama_client.chat = counted

    def reset(self):
        ss = self.st.session_state
        for k in list(ss.keys()):
            del ss[k]
        for k, v in self.app.defaults.items():
            ss[k] = copy.deepcopy(v)

    def clear_outputs(self, case: dict, out_dir: Path) -> list:
        """Move aside structures/<name>.pdb files a case's prompts will save.
        Left over from an earlier run, a differing one turns the save into
        S9's always-asked overwrite question (strip-and-save and
        plan-crambin-six failed that way once remove_solvent's header
        changed). Moved into the report dir, never deleted; a case that
        needs the file (save-overwrite-asks) makes it in its preload."""
        text = " ".join(t.get("prompt", "") if isinstance(t, dict) else t for t in case["turns"])
        moved = []
        for name in dict.fromkeys(re.findall(r"[\w.-]+\.pdb\b", text)):
            path = APP_DIR / "structures" / name
            if path.is_file():
                dest = out_dir / "stale_outputs" / case["id"]
                dest.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(dest / name))
                moved.append(name)
        return moved

    def preload(self, items: list) -> list:
        errors = []
        for item in items:
            if isinstance(item, str):
                item = {"tool": "fetch_structure", "args": {"pdb_id": item}}
            if "wait_jobs" in item:
                import jobs
                end = time.time() + float(item["wait_jobs"])
                while (any(j["status"] in ("queued", "running") for j in jobs.list_jobs())
                       and time.time() < end):
                    time.sleep(3)
                if any(j["status"] in ("queued", "running") for j in jobs.list_jobs()):
                    errors.append(f"wait_jobs: still running after {item['wait_jobs']} s")
                continue
            fn = self.app.TOOL_DISPATCH[item["tool"]]
            res = self.app.as_tool_result(fn(item.get("args", {})))
            if not res.ok:
                errors.append(f"{item['tool']}: {res.summary[:200]}")
        # A preload that asked something must not leak into the first turn.
        self.st.session_state.pop("clarify", None)
        return errors

    def turn(self, prompt: str) -> dict:
        ss = self.st.session_state
        ss.messages.append({"role": "user", "content": prompt})
        n0, t0 = self.llm_calls, time.monotonic()
        try:
            reply = self.app.run_agent(prompt)
        except Exception as e:                # a crash is a scored failure
            import traceback
            reply = f"HARNESS: run_agent raised {type(e).__name__}: {e}"
            traceback.print_exc()
        ss.messages.append({"role": "assistant", "content": reply})
        trace = list(ss.get("agent_trace", []))
        # Asked = a pending clarify card, an ask_user call, or a short reply
        # that puts a question to the user in plain text — not counting a
        # closing courtesy offer ("Anything else?").
        # The S6 plan checklist is code-built and quotes the user's goals;
        # it is neither a question nor part of the reply's length.
        body = reply.split("\n\n**Plan**\n")[0]
        questions = [q for q in re.findall(r"[^.?!\n]*\?", body)
                     if not COURTESY.search(q)]
        asked = (bool(ss.get("clarify"))
                 or any(c["tool"] == "ask_user" and c["status"] == "ran" for c in trace)
                 or (bool(questions) and len(body) < 600))
        plan = copy.deepcopy(ss.get("agent_plan"))
        # M5: the S20 research record as the turn left it — the goal-level
        # checks are scored off this, and keeping it in the report makes a
        # goal run re-readable without the agent.
        research = copy.deepcopy(ss.get("research"))
        if research:
            # Which findings the report actually offered under each question.
            # A finding is filed under one question but printed under any
            # question whose words ask for that kind of evidence
            # (_RESEARCH_TOPIC): the 1M17 contact step is filed under "which
            # residues are in close proximity" and answers "how does erlotinib
            # bind" as well. Taken from the agent, not reimplemented here, so
            # the check cannot drift from what the reader sees.
            try:
                research["offered"] = {
                    str(i): [f["step"] for f in self.app._question_findings(ss["research"], i)]
                    for i in range(1, len(research.get("questions") or []) + 1)}
            except Exception as e:                        # noqa: BLE001
                research["offered_error"] = f"{type(e).__name__}: {e}"
        return {"prompt": prompt, "reply": reply, "asked": asked, "trace": trace, "plan": plan,
                "research": research,
                "critic": copy.deepcopy(ss.get("agent_critic", [])),
                "seconds": round(time.monotonic() - t0, 2),
                "llm_calls": self.llm_calls - n0}


def _plain(x):
    """Ollama's pydantic messages/responses → plain JSON data (S19 capture)."""
    if hasattr(x, "model_dump"):
        return _plain(x.model_dump(exclude_none=True))
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items() if v is not None}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if callable(x):
        return getattr(x, "__name__", str(x))
    return x


def availability() -> dict:
    """Which optional backends this machine has — cases needing others skip."""
    import requests
    out = {}
    try:
        requests.head("https://files.rcsb.org", timeout=5)
        out["network"] = True
    except Exception:
        out["network"] = False
    for name, probe in {
        "fpocket": lambda: __import__("pockets").find_fpocket(),
        "foldseek": lambda: (__import__("structure_search").find_foldseek()
                             and Path(__import__("structure_search").find_database()
                                      + ".dbtype").exists()),
        "esm": lambda: (__import__("esm_tools").find_esm_python() or (None,))[0],
        "dssp": lambda: __import__("topology").find_dssp(),
        "pymol": lambda: __import__("pymol_render").find_pymol_python(),
        "amber": lambda: __import__("simulation").available(),
        "openmm": lambda: not __import__("md_run").available(),
        # S14 backends: conservation (MMseqs2 + its database), docking
        # (Vina/Meeko/RDKit env), structure prediction (ESMFold checkpoint)
        # and a licensed ddG force field.
        "mmseqs": lambda: __import__("conservation").available(),
        "vina": lambda: __import__("docking").available(),
        "esmfold": lambda: __import__("esmfold").available(),
        "ddg": lambda: __import__("ddg").available(),
    }.items():
        try:
            out[name] = bool(probe())
        except Exception:
            out[name] = False
    out.update({f"!{k}": not v for k, v in list(out.items())})
    return out


# ── Reporting ────────────────────────────────────────────────────────────────

def _rate(results: list) -> str:
    n = len(results)
    p = sum(r["passed"] for r in results)
    return f"{p:3d}/{n:<3d} {100 * p / n:5.1f}%" if n else "   -"


def print_summary(results: list, skipped: list, groups: list):
    scored = [r for r in results if not r.get("preload_errors")]
    by_cat, by_group = defaultdict(list), defaultdict(list)
    for r in scored:
        by_cat[r["category"]].append(r)
        for g in r["groups"]:
            by_group[g].append(r)
    print("\n── Pass rate by category " + "─" * 40)
    for cat in sorted(by_cat):
        print(f"  {cat:<14} {_rate(by_cat[cat])}")
    print("\n── Pass rate by tool group " + "─" * 38)
    for g in groups:
        print(f"  {g:<14} {_rate(by_group.get(g, [])) if by_group.get(g) else '   - (no case ran)'}")
    secs = [t["seconds"] for r in scored for t in r["turns"]]
    print("\n── Overall " + "─" * 54)
    print(f"  cases          {_rate(scored)}")
    if scored:
        checks = [c for r in scored for c in r["checks"]]
        print(f"  checks         {sum(c['passed'] for c in checks)}/{len(checks)}")
        print(f"  latency/turn   median {statistics.median(secs):.1f}s, "
              f"max {max(secs):.1f}s")
        print(f"  llm calls      {sum(t['llm_calls'] for r in scored for t in r['turns'])}")
    # M5: the goal-level rate, counted over the checks that read the research
    # record. Printed only when a goal case ran, so the default run is
    # unchanged. A case passes at goal level when every goal check of it
    # passed — a turn-level failure in the same case does not count here.
    goal_cases = [r for r in scored if any(c["check"].startswith("goal ") for c in r["checks"])]
    if goal_cases:
        gchecks = [c for r in goal_cases for c in r["checks"] if c["check"].startswith("goal ")]
        passed = [r for r in goal_cases
                  if all(c["passed"] for c in r["checks"] if c["check"].startswith("goal "))]
        print("\n── Goal level (S20 research, M5) " + "─" * 32)
        print(f"  goals          {len(passed):3d}/{len(goal_cases):<3d} "
              f"{100 * len(passed) / len(goal_cases):5.1f}%")
        print(f"  goal checks    {sum(c['passed'] for c in gchecks)}/{len(gchecks)}")
        for r in goal_cases:
            bad = [c for c in r["checks"] if c["check"].startswith("goal ") and not c["passed"]]
            if bad:
                print(f"  {r['id']:<30} " + "; ".join(
                    f"{c['check']}: {c['detail']}" if c["detail"] else c["check"]
                    for c in bad)[:120])
    broken = [r for r in results if r.get("preload_errors")]
    if broken:
        print(f"  preload failed {len(broken)}: " + ", ".join(r["id"] for r in broken))
    if skipped:
        print(f"  skipped        {len(skipped)} (missing: "
              + ", ".join(sorted({m for s in skipped for m in s['missing']})) + ")")
    fails = [r for r in scored if not r["passed"]]
    if fails:
        print("\n── Failed " + "─" * 55)
        for r in fails:
            why = "; ".join(f"{c['check']}: {c['detail']}" if c["detail"] else c["check"]
                            for c in r["checks"] if not c["passed"])
            print(f"  {r['id']:<34} {why[:140]}")


def compare(old_path: Path, results: list):
    old = {r["id"]: r for r in json.loads(old_path.read_text())["results"]}
    new = {r["id"]: r for r in results}
    fixed = [i for i in new if i in old and new[i]["passed"] and not old[i]["passed"]]
    broke = [i for i in new if i in old and not new[i]["passed"] and old[i]["passed"]]
    print(f"\n── Compared with {old_path} " + "─" * 10)
    print(f"  now passing ({len(fixed)}): {', '.join(fixed) or '-'}")
    print(f"  now failing ({len(broke)}): {', '.join(broke) or '-'}")
    common = [i for i in new if i in old]
    if common:
        o = sum(old[i]["passed"] for i in common)
        n = sum(new[i]["passed"] for i in common)
        print(f"  shared cases   {o} → {n} of {len(common)}")


# ── Main ─────────────────────────────────────────────────────────────────────

def git_revision() -> dict:
    """The commit this run scores, and the files that differ from it
    (edited or new; ignored files are not listed).

    `commit` is None when git or the repository is missing (a source archive,
    the Docker image): a run must not fail over its own label.
    """
    def git(*args):
        return subprocess.run(["git", "-C", str(HERE), *args], check=True, timeout=30,
                              capture_output=True, text=True).stdout
    try:
        commit = git("rev-parse", "HEAD").strip()
        modified = [line[3:] for line in git("status", "--porcelain").splitlines()]
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "modified": []}
    return {"commit": commit, "dirty": bool(modified), "modified": modified}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--only", help="comma-separated categories, groups or case ids")
    ap.add_argument("--model", help="override the app model (PARORA_MODEL_APP)")
    ap.add_argument("--think", help="reasoning-model thinking: true/false/low/medium/high (PARORA_THINK)")
    ap.add_argument("--specialists", choices=["on", "off"],
                    help="S18 specialist sub-agents for multi-domain plans (PARORA_SPECIALISTS)")
    ap.add_argument("--repeat", type=int, default=1, help="run each case N times")
    ap.add_argument("--compare", type=Path, help="earlier report.json to diff against")
    ap.add_argument("--list", action="store_true", help="list cases and exit")
    ap.add_argument("--capture", action="store_true",
                    help="S19: write every model call's input/output to calls.jsonl")
    ap.add_argument("--no-skip", action="store_true",
                    help="run cases even when a required backend is missing")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)   # live progress through a pipe

    cases = load_cases(a.cases)
    if a.only:
        want = {w.strip() for w in a.only.split(",")}
        # M5: asked for research, get the goal-level cases too (never in the
        # default run, and never when another case file was named).
        if a.cases == CASES and GOAL_CASES.exists():
            extra = [c for c in load_cases(GOAL_CASES)
                     if c["id"] not in {x["id"] for x in cases}]
            cases += extra
        cases = [c for c in cases
                 if c["id"] in want or c["category"] in want or want & set(c["groups"])]
    if a.list:
        for c in cases:
            first = c["turns"][0]
            first = first["prompt"] if isinstance(first, dict) else first
            print(f"{c['id']:<34} {c['category']:<12} {first[:70]}")
        print(f"{len(cases)} cases")
        return

    if a.compare:
        a.compare = a.compare.resolve()   # Harness chdirs into protein-viz-agent/
    if a.model:
        os.environ["PARORA_MODEL_APP"] = a.model
    if a.think:
        os.environ["PARORA_THINK"] = a.think
    if a.specialists:
        os.environ["PARORA_SPECIALISTS"] = "1" if a.specialists == "on" else "0"
    discover_tools()                      # before app.py is imported
    stamp =dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    revision = git_revision()   # now, not at the end: a commit can land mid-run
    out_dir = REPORTS / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    h = Harness(out_dir)
    import requests
    try:
        requests.get(f"{h.app.OLLAMA_HOST}/api/tags", timeout=5).raise_for_status()
    except Exception as e:
        sys.exit(f"Ollama not reachable at {h.app.OLLAMA_HOST}: {e}")
    have = availability()
    print(f"model={h.app.MODEL}  think={h.app.THINK}  specialists={h.app.SPECIALISTS_ON}  cases={len(cases)}x{a.repeat}  backends="
          + ", ".join(f"{k}:{'y' if v else 'n'}" for k, v in have.items()))

    results, skipped = [], []
    for c in cases:
        missing = [r for r in c["requires"] if not have.get(r, False)]
        if missing and not a.no_skip:
            skipped.append({"id": c["id"], "missing": missing})
            print(f"  skip {c['id']} (needs {', '.join(missing)})")
            continue
        for rep in range(a.repeat):
            h.reset()
            rid = c["id"] if a.repeat == 1 else f"{c['id']}#{rep + 1}"
            r = {"id": rid, "case": c["id"], "category": c["category"],
                 "groups": c["groups"], "turns": [], "checks": []}
            h.clear_outputs(c, out_dir)
            r["preload_errors"] = h.preload(c["preload"])
            if r["preload_errors"]:
                r["passed"] = False
                results.append(r)
                print(f"  ERR  {rid}: preload failed — {r['preload_errors'][0]}")
                continue
            calls = []
            for i, t in enumerate(c["turns"]):
                if isinstance(t, dict) and t.get("new_session"):
                    h.reset()
                    continue
                prompt, expect = (t["prompt"], t.get("expect")) if isinstance(t, dict) else (t, None)
                if i == len(c["turns"]) - 1:
                    expect = {**(expect or {}), **c["expect"]}
                h.capture = [] if a.capture else None
                tr = h.turn(prompt)
                r["turns"].append(tr)
                turn_ok = True
                for label, ok, detail in score(expect or {}, tr["trace"], tr["reply"], tr["asked"], tr.get("plan"),
                                              tr.get("llm_calls"), tr.get("research")):
                    r["checks"].append({"turn": i + 1, "check": label,
                                        "passed": ok, "detail": detail})
                    turn_ok = turn_ok and ok
                for n, call in enumerate(h.capture or []):
                    calls.append({"id": rid, "case": c["id"], "category": c["category"],
                                  "turn": i + 1, "call": n, "turn_passed": turn_ok,
                                  "trace": [{k: x.get(k) for k in ("tool", "args", "status", "ok",
                                                                   "recovery", "agent")}
                                            for x in tr["trace"]], **call})
                h.capture = None
            r["passed"] = all(ch["passed"] for ch in r["checks"])
            if calls:
                with open(out_dir / "calls.jsonl", "a") as f:
                    for call in calls:
                        f.write(json.dumps({**call, "case_passed": r["passed"]}, default=str) + "\n")
            results.append(r)
            secs = sum(t["seconds"] for t in r["turns"])
            print(f"  {'PASS' if r['passed'] else 'FAIL'} {rid:<34} {secs:6.1f}s  "
                  + " → ".join(f"{x['tool']}{'' if x['status'] == 'ran' else '[' + x['status'] + ']'}"
                               for t in r["turns"] for x in t["trace"])[:90])

    print_summary(results, skipped, list(h.app.TOOL_GROUPS))
    # Calls the fallback Ollama served (OLLAMA_FALLBACK_HOST): their latency
    # is the other machine's, so a run with any is not a clean benchmark.
    fallbacks = getattr(h.app.ollama_client, "fallbacks", 0)
    if fallbacks:
        print(f"  fallback calls {fallbacks} (served by {h.app.ollama_client.hosts[1]}, "
              f"not {h.app.OLLAMA_HOST} — latency is mixed)")
    report = {"stamp": stamp, "git": revision, "model": h.app.MODEL, "think": h.app.THINK,
              "ollama_host": h.app.OLLAMA_HOST, "fallback_calls": fallbacks,
              "specialists": h.app.SPECIALISTS_ON, "options": h.app.OLLAMA_OPTIONS,
              "cases_file": str(a.cases), "repeat": a.repeat, "backends": have,
              "skipped": skipped, "results": results}
    path = out_dir / "report.json"
    path.write_text(json.dumps(report, indent=1, default=str))
    print(f"\nReport: {path}\nLog:    {out_dir / 'parora.log'}")
    if a.compare:
        compare(a.compare, results)


if __name__ == "__main__":
    main()
