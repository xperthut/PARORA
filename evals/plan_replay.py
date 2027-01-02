#!/usr/bin/env python
# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2027-01-01
# =============================================================================
"""
Replay scripted tool calls through run_agent's plan bookkeeping (D10).

No model: the planner's JSON and every turn's tool calls are written out
below; the tools themselves are real. What is checked is which calls the
dependency and dedup gates let run, and which plan steps end up done:

    ~/miniconda3/envs/parora/bin/python evals/plan_replay.py
"""

import json
import os
import sys

os.environ["PARORA_SPECIALISTS"] = "0"      # the single-agent loop is under test
os.environ["PARORA_CRITIC"] = "0"

from run import Harness, REPORTS

COLOR_BAD = ("color", {"color": "bfactor", "selection": "predicted_ubiquitin"})
COLOR_OK = ("color", {"color": "bfactor", "selection": "chain A"})
DESCRIBE = ("describe_structure", {})
CHAINS = ("summarize_chains", {})
BRIDGES = ("detect_salt_bridges", {})
CONTACTS_BAD = ("find_contacts", {"target": "Z/48"})
CONTACTS_OK = ("find_contacts", {"target": "A/48"})
SELECT = ("select", {"name": "lys48", "expression": "A/48"})

PROMPT = "color it by bfactor, describe the structure, and find the salt bridges"
STEPS = [("color the structure by bfactor", "color", []),
         ("describe the structure", "describe_structure", [1]),
         ("find the salt bridges", "detect_salt_bridges", [2])]

# (id, prompt, plan steps, tool calls per turn, expected step statuses,
#  {tool: times it must really have run})
CASES = [
    # hard-fold-sequence-pocket-lit, runs 20270101-114454/-120342/-122417:
    # step 2 was skipped when its tool ran, then reopened by color's retry.
    ("reopened-step-reruns", PROMPT, STEPS,
     [[COLOR_BAD, DESCRIBE, BRIDGES], [COLOR_OK], [DESCRIBE, DESCRIBE, BRIDGES]],
     ["done", "done", "done"], {"describe_structure": 2, "detect_salt_bridges": 1}),
    # The same through select's own dedup (an already-selected NGL string).
    # The same with a tool that serves the step by equivalence (_PLAN_EQUIV).
    ("reopened-equivalent-reruns", PROMPT, STEPS,
     [[COLOR_BAD, CHAINS], [COLOR_OK], [CHAINS, BRIDGES]],
     ["done", "done", "done"], {"summarize_chains": 2, "detect_salt_bridges": 1}),
    # Not behind a color step: _PLAN_EQUIV lets select tick that one itself.
    ("reopened-select-reruns",
     "find the contacts of residue 48, select residue 48, and find the salt bridges",
     [("find the contacts of residue 48", "find_contacts", []),
      ("select residue 48", "select", [1]),
      ("find the salt bridges", "detect_salt_bridges", [2])],
     [[CONTACTS_BAD, SELECT], [CONTACTS_OK], [SELECT, BRIDGES]],
     ["done", "done", "done"], {"select": 2, "detect_salt_bridges": 1}),
    # The dedup itself is unchanged: a repeat of a call that served its own
    # step neither runs again nor ticks the next step of the same tool.
    ("plain-repeat-still-skipped",
     "describe the structure, describe it again, and color it by bfactor",
     [("describe the structure", "describe_structure", []),
      ("describe chain A", "describe_structure", []),
      ("color the structure by bfactor", "color", [])],
     [[DESCRIBE], [DESCRIBE], [COLOR_OK]],
     ["done", "skipped", "done"], {"describe_structure": 1}),
    # A call that failed is not run again unchanged.
    ("failed-repeat-still-blocked", PROMPT, STEPS,
     [[COLOR_BAD], [COLOR_BAD]],
     ["failed", "skipped", "skipped"], {"color": 1}),
]


def run_case(h, case) -> dict:
    cid, prompt, steps, turns, want_status, want_runs = case
    h.reset()
    errors = h.preload(["1UBQ"])
    script = list(turns)

    def chat(*a, **kw):
        if kw.get("format"):                 # the planner's call
            content = json.dumps({"steps": [
                {"goal": g, "tool": t, "depends_on": d} for g, t, d in steps]})
            return {"message": {"role": "assistant", "content": content}}
        calls = script.pop(0) if script else []
        return {"message": {"role": "assistant", "content": "" if calls else "Done.",
                            "tool_calls": [{"function": {"name": n, "arguments": dict(args)}}
                                           for n, args in calls]}}

    h.app.ollama_client.chat = chat
    h.app.run_agent(prompt)
    ss = h.st.session_state
    status = [s["status"] for s in (ss.get("agent_plan") or {}).get("steps", [])]
    ran = [t["tool"] for t in ss.get("agent_trace") or [] if t["status"] == "ran"]
    runs = {t: ran.count(t) for t in want_runs}
    return {"id": cid, "status": status, "runs": runs, "errors": errors,
            "want": (want_status, want_runs),
            "passed": not errors and status == want_status and runs == want_runs}


def main() -> int:
    h = Harness(REPORTS / "_replay")
    results = [run_case(h, c) for c in CASES]
    for r in results:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']:<28} {r['status']} {r['runs']}")
        if not r["passed"]:
            print(f"      wanted: {r['want'][0]} {r['want'][1]}\n      errors: {r['errors']}")
    n = sum(r["passed"] for r in results)
    print(f"\n{n}/{len(results)} plan replays pass")
    return 0 if n == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
