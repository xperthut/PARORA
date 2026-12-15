# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-11
# =============================================================================
"""S19: compare eval reports on the held-out cases only.

    python3 evals/finetune/compare_heldout.py <report.json> [<report.json> ...]

Per report: cases passed (every repeat counted), cases passed in every repeat,
median / mean seconds per turn and LLM calls per turn. Then one row per held-out
case that is not passed by every report, with each report's pass count.
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HELDOUT = set(json.loads((Path(__file__).parent / "split.json").read_text())["heldout"])


def load(path):
    r = json.loads(Path(path).read_text())
    by_case = defaultdict(list)
    for x in r["results"]:
        if x["case"] in HELDOUT and not x.get("preload_errors"):
            by_case[x["case"]].append(x)
    return r, by_case


def main(paths):
    reports = [(p, *load(p)) for p in paths]
    common = set.intersection(*(set(bc) for _, _, bc in reports))
    print(f"held-out cases scored by every report: {len(common)} of {len(HELDOUT)}\n")
    print(f"{'report':<34} {'model':<20} {'rep':>3} {'runs':>9} {'all-rep':>8} "
          f"{'med s':>6} {'mean s':>6} {'calls':>5}")
    for p, r, bc in reports:
        runs = [x for c in common for x in bc[c]]
        secs = [t["seconds"] for x in runs for t in x["turns"]]
        calls = [t["llm_calls"] for x in runs for t in x["turns"]]
        passed = sum(x["passed"] for x in runs)
        every = sum(all(x["passed"] for x in bc[c]) for c in common)
        print(f"{Path(p).parent.name:<34} {r['model']:<20} {r['repeat']:>3} "
              f"{passed:>4}/{len(runs):<4} {every:>3}/{len(common):<4} "
              f"{statistics.median(secs):>6.1f} {statistics.mean(secs):>6.1f} "
              f"{statistics.mean(calls):>5.1f}")
    print("\nnot passed everywhere (passes/runs per report):")
    for c in sorted(common):
        cells = [f"{sum(x['passed'] for x in bc[c])}/{len(bc[c])}" for _, _, bc in reports]
        if any(not x["passed"] for _, _, bc in reports for x in bc[c]):
            cat = reports[0][2][c][0]["category"]
            print(f"  {c:<40} {cat:<13} " + "  ".join(f"{s:>5}" for s in cells))


if __name__ == "__main__":
    main(sys.argv[1:])
