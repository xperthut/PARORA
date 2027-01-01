#!/usr/bin/env python3
"""M1 — the external baseline comparison (todo.txt C1, the submission gate).

Every number in the benchmark compares PARORA with itself. This runs the arms
that compare it with something else, on the 48-case subset frozen before any
arm ran (Report/evaluation/baseline_subset.json).

    python baselines.py --arm control          # PARORA, unmodified
    python baselines.py --arm notools          # the same model, no tools offered
    python baselines.py --arm control,notools  # both, same session, same order
    python baselines.py --arm notools --cases evals/prompts.jsonl --only lookup

Two arms run here; the third does not and must not pretend to.

  control  PARORA exactly as shipped. Run it in the same sitting as the other
           arms on the same host, because a control taken from an older report
           silently compares two machines.

  notools  The same local model, same prompts, same scoring, with an empty
           tool list at every model call. Implemented by replacing the agent's
           tool-offering function for the duration of the run; nothing in
           parora_agent/ is modified.

           READ THIS BEFORE QUOTING ITS NUMBER. The arm bounds MODEL-INITIATED
           tool calling, not the tool layer. Two things it does not remove,
           both measured on run 20261227-024330:
             1. The planner and the recipe layer advance a plan by calling
                tools IN CODE, with no model tool call. 7 of the 48 frozen
                cases ran tools this way and all 7 passed. The analysis script
                counts them separately; do not average them in.
             2. The harness preloads the structure, and the working memory and
                the anti-hallucination gates stay active, so a gate's refusal
                text reaches the model. This is not a bare language model and
                must never be described as one. Building that arm would mean
                removing the preload, which changes what the cases test.

  external PyMOL/ChimeraX driven by a cloud-model agent, and a human writing
           the script by hand. NOT RUN HERE. It needs software this machine
           does not install and an operator making judgement calls, so it is a
           worksheet, not a script: Report/evaluation/external-arm.md. A number
           produced by quietly simulating that arm would be fabricated, and the
           comparison clause in the journal's scope is exactly what a reviewer
           will check hardest.

The report.json written here has run.py's shape plus an "arm" field, so
Report/analysis/analyze.py and run.py --compare both read it unchanged.
"""
import argparse, copy, datetime as dt, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R                      # the harness, reused rather than copied

SUBSET = HERE.parent / "Report" / "evaluation" / "baseline_subset.json"
ARMS = ("control", "notools")


def load_subset(cases, path):
    """Keep only the frozen subset.

    baseline_subset.json stores {"cases": {category: [case id, ...]}} together
    with the seed and the per-category counts it was drawn with. The ids are
    taken in the cases file's own order, so an arm's order never depends on
    how the JSON happens to be keyed.
    """
    want = json.loads(Path(path).read_text())
    blocks = want["cases"] if isinstance(want, dict) else want
    ids = ([i for v in blocks.values() for i in v] if isinstance(blocks, dict)
           else list(blocks))
    by_id = {c["id"]: c for c in cases}
    missing = [i for i in ids if i not in by_id]
    if missing:
        sys.exit(f"{len(missing)} frozen case ids are not in the cases file: {missing[:5]}")
    print(f"frozen subset {Path(path).name}: {len(ids)} cases, "
          f"seed {want.get('seed')} of {want.get('eligible')} eligible")
    keep = set(ids)
    return [c for c in cases if c["id"] in keep]


def strip_tools(arm):
    """For the notools arm, offer the model no tools at all.

    parora_agent/loop.py holds its own binding of _offer_tools (the modules
    star-import their predecessor), so the replacement goes there. Restored on
    the way out, and nothing on disk is touched.
    """
    if arm != "notools":
        return lambda: None
    loop = sys.modules.get("parora_agent.loop")
    if loop is None or not hasattr(loop, "_offer_tools"):
        sys.exit("cannot find parora_agent.loop._offer_tools — the arm would "
                 "silently run WITH tools, so refusing to run it")
    original = loop._offer_tools
    loop._offer_tools = lambda names: []
    print("  notools: tool list forced empty for every model call")
    return lambda: setattr(loop, "_offer_tools", original)


def say_checks(result):
    """Checks a reply could satisfy with no tool: the say/not_say ones.

    The headline pass rate of the notools arm is near zero by construction --
    a case expecting a tool call cannot pass without tools -- and that number
    on its own is not informative. This is the secondary measure: of the
    content assertions the rubric makes about the text of the reply, how many
    does the model satisfy from its own memory.
    """
    sel = [c for c in result["checks"] if c["check"].startswith(("say", "not_say"))]
    return sum(c["passed"] for c in sel), len(sel)


def run_arm(arm, cases, a, have, out_dir):
    h = a.harness
    restore = strip_tools(arm)
    results, skipped = [], []
    t0 = time.monotonic()
    try:
        for c in cases:
            missing = [r for r in c["requires"] if not have.get(r, False)]
            if missing and not a.no_skip:
                skipped.append({"id": c["id"], "missing": missing})
                print(f"  skip {c['id']} (needs {', '.join(missing)})")
                continue
            h.reset()
            r = {"id": c["id"], "case": c["id"], "category": c["category"],
                 "groups": c["groups"], "arm": arm, "turns": [], "checks": []}
            h.clear_outputs(c, out_dir)
            r["preload_errors"] = h.preload(c["preload"])
            if r["preload_errors"]:
                r["passed"] = False
                results.append(r)
                print(f"  ERR  {c['id']}: preload failed — {r['preload_errors'][0]}")
                continue
            for i, t in enumerate(c["turns"]):
                if isinstance(t, dict) and t.get("new_session"):
                    h.reset()
                    continue
                prompt, expect = ((t["prompt"], t.get("expect")) if isinstance(t, dict)
                                  else (t, None))
                if i == len(c["turns"]) - 1:
                    expect = {**(expect or {}), **c["expect"]}
                tr = h.turn(prompt)
                r["turns"].append(tr)
                for label, ok, detail in R.score(expect or {}, tr["trace"], tr["reply"],
                                                 tr["asked"], tr.get("plan"),
                                                 tr.get("llm_calls")):
                    r["checks"].append({"turn": i + 1, "check": label,
                                        "passed": ok, "detail": detail})
            r["passed"] = all(ch["passed"] for ch in r["checks"])
            results.append(r)
            secs = sum(t["seconds"] for t in r["turns"])
            sp, st_ = say_checks(r)
            print(f"  {'PASS' if r['passed'] else 'FAIL'} {c['id']:<34} {secs:6.1f}s"
                  + (f"  say {sp}/{st_}" if st_ else ""))
    finally:
        restore()
    return results, skipped, time.monotonic() - t0


def summarise(arm, results, wall):
    n = len(results)
    passed = sum(r["passed"] for r in results)
    turns = [t for r in results for t in r["turns"]]
    secs = [t["seconds"] for t in turns if t.get("seconds") is not None]
    calls = sum(len(t["trace"]) for t in turns)
    sp = sum(say_checks(r)[0] for r in results)
    stot = sum(say_checks(r)[1] for r in results)
    med = sorted(secs)[len(secs) // 2] if secs else 0.0
    print(f"\n  arm {arm}: {passed}/{n} cases, {calls} tool calls, "
          f"median {med:.1f} s/turn, {wall / 60:.1f} min total")
    if stot:
        print(f"    content assertions satisfied from the reply text: {sp}/{stot} "
              f"({100 * sp / stot:.0f}%)")
    return {"arm": arm, "cases": n, "passed": passed, "tool_calls": calls,
            "median_seconds": med, "say_passed": sp, "say_total": stot,
            "wall_seconds": round(wall, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="control,notools",
                    help="comma-separated: " + ", ".join(ARMS))
    ap.add_argument("--cases", type=Path, default=R.CASES)
    ap.add_argument("--subset", type=Path, default=SUBSET,
                    help="frozen id list; 'none' to run every case given")
    ap.add_argument("--only", help="comma-separated categories, groups or case ids")
    ap.add_argument("--model", help="override the app model")
    ap.add_argument("--no-skip", action="store_true")
    a = ap.parse_args()

    arms = [x.strip() for x in a.arm.split(",") if x.strip()]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        sys.exit(f"unknown arm(s) {bad}; this script runs {ARMS}. "
                 "The external arm is Report/evaluation/external-arm.md and is "
                 "carried out by hand.")

    cases = R.load_cases(a.cases)
    if str(a.subset).lower() != "none":
        cases = load_subset(cases, a.subset)
    if a.only:
        want = {w.strip() for w in a.only.split(",")}
        cases = [c for c in cases
                 if c["id"] in want or c["category"] in want or want & set(c["groups"])]
    if not cases:
        sys.exit("no cases selected")

    if a.model:
        os.environ["PARORA_MODEL_APP"] = a.model
    R.discover_tools()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    revision = R.git_revision()
    out_dir = R.REPORTS / f"{stamp}-m1"
    out_dir.mkdir(parents=True, exist_ok=True)

    a.harness = R.Harness(out_dir)
    import requests
    try:
        requests.get(f"{a.harness.app.OLLAMA_HOST}/api/tags", timeout=5).raise_for_status()
    except Exception as e:
        sys.exit(f"Ollama not reachable at {a.harness.app.OLLAMA_HOST}: {e}")
    have = R.availability()
    print(f"M1 baselines: model={a.harness.app.MODEL} host={a.harness.app.OLLAMA_HOST} "
          f"cases={len(cases)} arms={arms}")

    all_results, summary, skipped = [], [], []
    for arm in arms:
        print(f"\n--- arm: {arm} ---")
        res, skip, wall = run_arm(arm, cases, a, have, out_dir)
        all_results += res
        skipped = skip                      # identical across arms by construction
        summary.append(summarise(arm, res, wall))

    report = {"stamp": stamp, "git": revision, "arms": arms, "summary": summary,
              "model": a.harness.app.MODEL, "think": a.harness.app.THINK,
              "ollama_host": a.harness.app.OLLAMA_HOST,
              "fallback_calls": getattr(a.harness.app.ollama_client, "fallbacks", 0),
              "specialists": a.harness.app.SPECIALISTS_ON,
              "options": a.harness.app.OLLAMA_OPTIONS,
              "cases_file": str(a.cases), "subset": str(a.subset), "repeat": 1,
              "backends": have, "skipped": skipped, "results": all_results}
    path = out_dir / "report.json"
    path.write_text(json.dumps(report, indent=1, default=str))
    print(f"\nReport: {path}")
    print("The external arm is NOT in this report. Fill "
          "Report/evaluation/external-arm.md by hand before quoting a "
          "three-arm comparison.")


if __name__ == "__main__":
    main()
