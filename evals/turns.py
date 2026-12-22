#!/usr/bin/env python
# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-21
# =============================================================================
"""
S22 — read the structured turn records (logs/turns/<date>.jsonl).

Every chat turn in any of the three front ends writes one JSON line: prompt,
plan, every tool call with timing, model calls with tokens, gates, recovery,
errors with tracebacks, the reply (parora_agent/persist.py, _turn_record).
This prints them; it imports nothing from the agent.

    python evals/turns.py                       # today's turns, one line each
    python evals/turns.py --days 7              # the last 7 days
    python evals/turns.py --since 2027-02-10 --until 2027-02-10
    python evals/turns.py --session 3fa9c1d2    # one session, every turn in full
    python evals/turns.py --turn 3fa9c1d2#4     # one turn in full
    python evals/turns.py --errors --days 30    # turns that raised or logged a traceback
    python evals/turns.py --grep KRAS --full    # prompt / reply text search
    python evals/turns.py --turn 3fa9c1d2#4 --json   # the raw record

The session id is in every parora.log line ("[3fa9c1d2#4]") and in app.py's
"Agent Debug Logs" expander. --dir reads another log dir (an eval report's
dir, a copy from the booth machine); default protein-viz-agent/logs, or
PARORA_LOG_DIR when set.
"""

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

DEFAULT_DIR = Path(os.environ.get(
    "PARORA_LOG_DIR", Path(__file__).resolve().parent.parent / "protein-viz-agent" / "logs"))


def _s(ms) -> str:
    return "—" if ms is None else f"{ms / 1000:.1f} s"


def _one_line(text, n=90) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[: n - 1] + "…"


def load(log_dir: Path, since: str, until: str):
    tdir = log_dir / "turns" if (log_dir / "turns").is_dir() else log_dir
    if not tdir.is_dir():
        sys.exit(f"No turn logs in {tdir}")
    for p in sorted(tdir.glob("*.jsonl")):
        if p.name.startswith(".") or not (since <= p.stem <= until):   # ._ sidecars
            continue
        with open(p, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    print(f"(skipped unreadable line {p.name}:{n})", file=sys.stderr)


def has_error(r) -> bool:
    return bool(r.get("error") or r.get("errors")
                or any(c.get("traceback") for c in r.get("calls") or []))


def summary_line(r) -> str:
    t = r.get("timing") or {}
    calls = [c for c in r.get("calls") or [] if c.get("status") == "ran"]
    bad = sum(1 for c in calls if c.get("failed"))
    flag = " ERROR" if has_error(r) else ""
    return (f"{r.get('at', '')[5:16].replace('T', ' ')}  {r.get('turn', '?'):<12} "
            f"{r.get('entry', '?'):<8} {_s(t.get('wall_ms')):>8}  "
            f"{len(calls):>2} calls{f' ({bad} failed)' if bad else '':<11}{flag:<6} "
            f"{_one_line(r.get('prompt'), 70)}")


def full(r) -> str:
    L = []
    t = r.get("timing") or {}
    llm = r.get("llm") or {}
    L.append("=" * 78)
    L.append(f"Turn {r.get('turn')}   {r.get('at')} → {r.get('ended')}   "
             f"[{r.get('entry')}]  model {r.get('model')} @ {r.get('host')}")
    if r.get("project"):
        L.append(f"Project: {r.get('project_name')} ({r.get('project')})   "
                 f"requests {r.get('requests')}")
    L.append(f"Prompt:  {r.get('prompt')}")
    if r.get("as_run") and r.get("as_run") != r.get("prompt"):
        L.append(f"As run:  {r.get('as_run')}")
    L.append(f"Time:    {_s(t.get('wall_ms'))} total = model {_s(t.get('llm_ms'))} "
             f"+ tools {_s(t.get('tool_ms'))} + other {_s(t.get('other_ms'))}")
    L.append(f"Model:   {llm.get('calls', 0)} calls, {llm.get('prompt_tokens', 0)} prompt "
             f"+ {llm.get('eval_tokens', 0)} generated tokens")
    for x in llm.get("each") or []:
        extra = f"  load {_s(x['load_ms'])}" if (x.get("load_ms") or 0) > 500 else ""
        err = f"  ✗ {x['error']}" if x.get("error") else ""
        L.append(f"   {_s(x.get('at_ms')):>8}  {x.get('caller', '?'):<12} {_s(x.get('ms')):>7}  "
                 f"{x.get('prompt_tokens') or 0:>6} in / {x.get('eval_tokens') or 0:>4} out  "
                 f"{x.get('tools_offered', 0)} tools  {x.get('done_reason') or ''}"
                 f"{' retried' if (x.get('tries') or 1) > 1 else ''}{extra}{err}")
    if r.get("research"):
        rs = r["research"]
        L.append(f"Research: {rs.get('title') or rs.get('goal')} — phase {rs.get('phase')} "
                 f"of {rs.get('phases')}{' (done)' if rs.get('done') else ''}")
    plan = r.get("plan")
    if plan and plan.get("steps"):
        L.append("Plan:")
        for s in plan["steps"]:
            L.append(f"   {s.get('n', '?')}. [{s.get('status', '')}] {s.get('tool', '')}  "
                     f"{_one_line(s.get('goal'), 60)}{' — ' + s['note'] if s.get('note') else ''}")
    if r.get("calls"):
        L.append("Calls:")
        for c in r["calls"]:
            mark = ("✗" if c.get("failed") else "✓") if c.get("status") == "ran" else "·"
            who = f" [{c['agent']}]" if c.get("agent") else ""
            par = f" ∥{c['parallel']}" if (c.get("parallel") or 1) > 1 else ""
            L.append(f"   {mark} {c.get('tool')}{who}({_one_line(json.dumps(c.get('args'), default=str), 70)})"
                     f"  {c.get('status')} {_s(c.get('ms'))}{par}")
            L.append(f"       → {_one_line(c.get('summary'), 110)}")
            if c.get("recovery"):
                L.append(f"       ↻ recovery: {_one_line(json.dumps(c['recovery'], default=str), 100)}")
            if c.get("traceback"):
                L += ["       " + ln for ln in c["traceback"].rstrip().splitlines()]
    if r.get("gates"):
        L.append("Gates / skips:")
        for g in r["gates"]:
            L.append(f"   {g.get('status'):<8} {g.get('tool')}: {_one_line(g.get('why'), 90)}")
    if r.get("specialists"):
        L.append(f"Specialists: {', '.join(r['specialists'])}")
    if r.get("critic"):
        L.append(f"Self-check: {_one_line(json.dumps(r['critic'], default=str), 150)}")
    for e in r.get("errors") or []:
        L.append(f"Logged exception at {_s(e.get('at_ms'))} [{e.get('logger')}]: {e.get('message')}")
        L += ["   " + ln for ln in (e.get("traceback") or "").rstrip().splitlines()]
    if r.get("error"):
        e = r["error"]
        L.append(f"TURN RAISED {e.get('type')}: {e.get('message')}")
        L += ["   " + ln for ln in (e.get("traceback") or "").rstrip().splitlines()]
    L.append("Reply:")
    L += ["   " + ln for ln in str(r.get("reply") or "(none)").splitlines()]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                    help="log dir holding turns/ (default %(default)s)")
    ap.add_argument("--session", help="one session id: its turns in full")
    ap.add_argument("--turn", help="one turn id, e.g. 3fa9c1d2#4: in full")
    ap.add_argument("--since", help="first date, YYYY-MM-DD")
    ap.add_argument("--until", help="last date, YYYY-MM-DD")
    ap.add_argument("--days", type=int, help="the last N days (1 = today)")
    ap.add_argument("--errors", action="store_true", help="only turns with an error or traceback")
    ap.add_argument("--grep", help="only turns whose prompt or reply contains this (any case)")
    ap.add_argument("--full", action="store_true", help="print every matching turn in full")
    ap.add_argument("--log", action="store_true", help="with a full turn: also its log lines")
    ap.add_argument("--json", action="store_true", help="print the raw records")
    a = ap.parse_args()

    today = dt.date.today()
    if a.days:
        since = (today - dt.timedelta(days=a.days - 1)).isoformat()
    elif a.since or a.session or a.turn:
        since = a.since or "0000"
    else:
        since = today.isoformat()
    until = a.until or "9999"

    rows = []
    for r in load(a.dir, since, until):
        if a.session and r.get("session") != a.session:
            continue
        if a.turn and r.get("turn") != a.turn:
            continue
        if a.errors and not has_error(r):
            continue
        if a.grep and a.grep.lower() not in (str(r.get("prompt")) + str(r.get("reply"))).lower():
            continue
        rows.append(r)
    rows.sort(key=lambda r: (r.get("at", ""), r.get("seq", 0)))

    if not rows:
        print("No turns match.")
        return
    if a.json:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, indent=1))
        return
    if a.full or a.session or a.turn:
        for r in rows:
            print(full(r))
            if a.log:
                print("Log:")
                for e in r.get("log") or []:
                    print(f"   {_s(e.get('at_ms')):>8} {e.get('level', ''):<7} {e.get('msg')}")
                if r.get("log_dropped"):
                    print(f"   … {r['log_dropped']} more lines not kept (see parora.log)")
        print("=" * 78)
    else:
        for r in rows:
            print(summary_line(r))

    wall = sum((r.get("timing") or {}).get("wall_ms") or 0 for r in rows)
    llm = sum((r.get("timing") or {}).get("llm_ms") or 0 for r in rows)
    tool = sum((r.get("timing") or {}).get("tool_ms") or 0 for r in rows)
    slow = {}
    for r in rows:
        for c in r.get("calls") or []:
            if c.get("status") == "ran":
                slow[c.get("tool")] = slow.get(c.get("tool"), 0) + (c.get("ms") or 0)
    top = sorted(slow.items(), key=lambda kv: -kv[1])[:5]
    print(f"\n{len(rows)} turn(s), {sum(has_error(r) for r in rows)} with errors. "
          f"Time: {_s(wall)} total, model {_s(llm)}, tools {_s(tool)}.")
    if top:
        print("Slowest tools: " + ", ".join(f"{k} {_s(v)}" for k, v in top))


if __name__ == "__main__":
    main()
