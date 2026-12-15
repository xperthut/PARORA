#!/usr/bin/env python
# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-09
# =============================================================================
"""
S19: build a LoRA fine-tuning set from captured model calls.

Input: calls.jsonl files written by `evals/run.py --capture` (one line per
ollama chat call: the exact messages, offered tool schemas, options and the
model's reply, plus the eval turn's score and tool trace). Output:
train.jsonl / valid.jsonl, one {"prompt_text", "completion_text", "meta"}
per kept call, rendered by ollama_render exactly as Ollama will prompt the
served model; train.py learns only the completion.

What is kept — only calls whose output the run itself shows was right:

  loop (agent / specialist) call with tool calls — every call it made ran
      and returned ok (or was held by the S9 write confirm, which is the
      policy working), none was recovered (S8 fixed a wrong argument),
      blocked by a gate, or skipped as a duplicate; and the turn passed.
  loop call with a text reply — the last agent call of its turn (a guard
      nudge after it means the reply was rejected) and the turn passed.
  planner / critic / coordinator call — the turn passed.

Run 2 options (all off by default = run 1's selection; its text differs only
in the narrated-call rows ollama_render.training_pair now renders right). The
filter above keeps far more "answer after the first result" rows than "call
another tool after a result" rows, and run 1 learned to stop after one call:

  --oversample-followup N  repeat each training row that calls a tool after
      seeing tool results N times.
  --oversample-multi N     repeat each first-turn row with 2+ calls N times.
  --partial                a turn where only some calls were bad keeps its
      good ones, if at least 2 remain (1 would teach the one-call habit).

Held-out split: evals/finetune/split.json lists eval case ids that never go
into training (stratified by category, ~30%); `--make-split` writes it once.
Score the tuned model on those (`evals/run.py --only <heldout ids>`), never
only on the training cases.

    ~/miniconda3/envs/parora/bin/python evals/finetune/build_dataset.py --make-split
    ~/miniconda3/envs/parora/bin/python evals/finetune/build_dataset.py \
        evals/reports/*/calls.jsonl --out evals/finetune/work/data
"""
import argparse
import collections
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ollama_render as R  # noqa: E402

SPLIT = HERE / "split.json"
OK_STATUS = {"ran", "held"}


def make_split(frac: float, seed: int) -> None:
    sys.path.insert(0, str(HERE.parent))
    import run
    cases = run.load_cases(run.CASES)
    by_cat = collections.defaultdict(list)
    for c in cases:
        by_cat[c["category"]].append(c["id"])
    rng = random.Random(seed)
    held = []
    for cat, ids in sorted(by_cat.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        held += ids[:max(1, round(len(ids) * frac))]
    SPLIT.write_text(json.dumps({"seed": seed, "fraction": frac,
                                 "heldout": sorted(held)}, indent=1) + "\n")
    print(f"{len(held)} of {len(cases)} cases held out → {SPLIT}")


def shape(c: dict) -> str:
    """followup/first + text/single/multi for a loop call, else the caller.

    followup = the newest message carries tool results (a nudge after them
    counts as neither: the model is told there what to do)."""
    if c["caller"] != "loop":
        return c["caller"]
    n = len(c["response"].get("tool_calls") or [])
    kind = "text" if n == 0 else "single" if n == 1 else "multi"
    last = c["messages"][-1]
    if last["role"] == "tool" or (last.get("content") or "").startswith("Tool results:"):
        return "followup " + kind
    seen_assistant = any(m["role"] == "assistant" for m in c["messages"])
    return ("nudged " if seen_assistant else "first ") + kind


def judge_turn(calls: list, partial: bool = False) -> list:
    """(call, keep, reason) for one eval turn's calls, in order. With
    `partial`, a call record may come back as a copy holding only its good
    tool calls."""
    turn_ok = calls[0]["turn_passed"]
    trace = calls[0]["trace"]
    loop_idx = [i for i, c in enumerate(calls) if c["caller"] == "loop"]
    last_agent = max((i for i, c in enumerate(calls) if c["caller"] in ("loop", "specialists")),
                     default=-1)
    # Walk the trace in step with the loop calls that proposed tools.
    pos, mapped, aligned = 0, {}, True
    for i in loop_idx:
        tcs = calls[i]["response"].get("tool_calls") or []
        if not tcs:
            continue
        got = trace[pos:pos + len(tcs)]
        names = [tc["function"]["name"] for tc in tcs]
        if [g["tool"] for g in got] != names:
            aligned = False
            break
        mapped[i] = got
        pos += len(tcs)
    out = []
    for i, c in enumerate(calls):
        resp = c["response"]
        if not turn_ok:
            out.append((c, False, "turn failed"))
        elif c["caller"] == "loop" and resp.get("tool_calls"):
            if not aligned:
                out.append((c, False, "trace misaligned"))
                continue
            bad = [g for g in mapped[i]
                   if g["status"] not in OK_STATUS or g.get("recovery")
                   or (g["status"] == "ran" and g.get("ok") is False)]
            good = [tc for tc, g in zip(resp["tool_calls"], mapped[i])
                    if not any(g is b for b in bad)]
            if bad and partial and len(good) >= 2:
                c = {**c, "response": {**resp, "tool_calls": good}}
                out.append((c, True, "ok (bad calls cut)"))
                continue
            out.append((c, not bad, "bad tool call" if bad else "ok"))
        elif c["caller"] == "loop":
            last = i == last_agent
            out.append((c, last and bool((resp.get("content") or "").strip()),
                        "ok" if last else "reply rejected (nudged)"))
        elif c["caller"] in ("planner", "critic", "specialists"):
            out.append((c, bool((resp.get("content") or "").strip()), "ok"))
        else:
            out.append((c, False, f"caller {c['caller']}"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("calls", nargs="*", help="calls.jsonl files (globs ok)")
    ap.add_argument("--out", type=Path, default=HERE / "work" / "data")
    ap.add_argument("--valid", type=float, default=0.08, help="share of train cases for valid.jsonl")
    ap.add_argument("--make-split", action="store_true")
    ap.add_argument("--fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--callers", default="loop,planner,critic,specialists")
    ap.add_argument("--oversample-followup", type=int, default=1, metavar="N")
    ap.add_argument("--oversample-multi", type=int, default=1, metavar="N")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.make_split:
        make_split(a.fraction, a.seed)
        return
    heldout = set(json.loads(SPLIT.read_text())["heldout"])
    callers = set(a.callers.split(","))
    paths = sorted({p for g in a.calls for p in glob.glob(g)})
    if not paths:
        sys.exit("no calls.jsonl given")

    turns = collections.defaultdict(list)
    for p in paths:
        for line in open(p):
            c = json.loads(line)
            turns[(p, c["id"], c["turn"])].append(c)

    stats, seen, rows = collections.Counter(), set(), []
    for (p, rid, turn), calls in turns.items():
        calls.sort(key=lambda c: c["call"])
        if calls[0]["case"] in heldout:
            stats["held-out case"] += len(calls)
            continue
        for c, keep, why in judge_turn(calls, a.partial):
            if keep and c["caller"] not in callers:
                keep, why = False, "caller not wanted"
            stats[why] += 1
            if not keep:
                continue
            # Rendered exactly as Ollama's template would (ollama_render), so
            # training text = served text; train.py masks the prompt part.
            prompt, completion = R.training_pair(c["messages"], c.get("tools"), c["response"])
            row = {"prompt_text": prompt, "completion_text": completion,
                   "meta": {"case": c["case"], "caller": c["caller"], "model": c["model"]}}
            key = hashlib.sha1((prompt + "\0" + completion).encode()).hexdigest()
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            rows.append((c["case"], c["caller"], c["model"], shape(c), row))

    # Valid set = whole cases, so near-duplicate calls do not leak across.
    cases = sorted({r[0] for r in rows})
    random.Random(a.seed).shuffle(cases)
    valid_cases = set(cases[:max(1, round(len(cases) * a.valid))] if a.valid > 0 else [])
    a.out.mkdir(parents=True, exist_ok=True)
    n, shapes = collections.Counter(), collections.Counter()
    times = {"followup single": a.oversample_followup, "followup multi": a.oversample_followup,
             "first multi": a.oversample_multi}
    with open(a.out / "train.jsonl", "w") as tr, open(a.out / "valid.jsonl", "w") as va:
        for case, caller, model, shp, row in rows:
            split = "valid" if case in valid_cases else "train"
            k = times.get(shp, 1) if split == "train" else 1
            (va if split == "valid" else tr).write((json.dumps(row) + "\n") * k)
            shapes[(split, shp)] += k
            n[(split, caller)] += 1
            n[(split, model)] += 1

    print(f"{len(paths)} capture file(s), {sum(len(v) for v in turns.values())} calls")
    for k, v in stats.most_common():
        print(f"  {k:<26} {v}")
    print("kept:")
    for k, v in sorted(n.items()):
        print(f"  {k[0]:<6} {k[1]:<26} {v}")
    print("shapes (rows written, oversampling included):")
    for k, v in sorted(shapes.items()):
        print(f"  {k[0]:<6} {k[1]:<26} {v}")
    print(f"→ {a.out}/train.jsonl, valid.jsonl")


if __name__ == "__main__":
    main()
