#!/usr/bin/env python
# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-09
# =============================================================================
"""
S19: check ollama_render.render() against Ollama's own prompt.

For each captured call, the token count of our rendering (Qwen tokenizer)
must equal the prompt_eval_count Ollama reported for that call. A mismatch
means the training text is not what the served model reads — fix
ollama_render.py before training. Re-run after any Ollama upgrade (its
template / tool printing has changed between versions).

    ~/miniconda3/envs/parora-ft/bin/python evals/finetune/check_render.py \
        evals/reports/<stamp>/calls.jsonl [more ...]
"""
import collections
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ollama_render as R  # noqa: E402


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(HERE / "work/base/Qwen2.5-7B-Instruct"))
    paths = sorted({p for g in sys.argv[1:] for p in glob.glob(g)})
    n, bad = 0, collections.Counter()
    for p in paths:
        for line in open(p):
            c = json.loads(line)
            if not c.get("prompt_eval_count"):
                continue
            n += 1
            d = len(tok.encode(R.render(c["messages"], c.get("tools")))) - c["prompt_eval_count"]
            if d:
                bad[(c["caller"], d)] += 1
                if sum(bad.values()) <= 5:
                    print(f"  off by {d:+d}: {c['id']} turn {c['turn']} call {c['call']} ({c['caller']})")
    print(f"{n} calls, {n - sum(bad.values())} exact")
    for (caller, d), k in bad.most_common():
        print(f"  {caller:<12} {d:+d} tokens × {k}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
