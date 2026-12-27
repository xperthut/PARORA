#!/usr/bin/env python
# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-27
# =============================================================================
"""
Extract the five benchmark research goals from a report into markdown (M3).

`evals/run.py --only research` scores the goal cases; this writes what a human
reviewer reads — each goal's prompt, its report, and its goal-level checks —
to evals/reports/s20_benchmark_review/, keeping any file already there as
<name>-<its own run date>.md so the two can be diffed.

    ~/miniconda3/envs/parora/bin/python evals/goal_markdown.py \
        evals/reports/<stamp>/report.json

Only the cases named in NAMES are extracted; another id is ignored, so a
report of the whole research set does not litter the review folder.
"""

import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = HERE / "reports" / "s20_benchmark_review"

# case id → the review folder's name for it (the 2026-12-16 names, kept so
# the fresh file and its predecessor sit side by side).
NAMES = {
    "goal-erlotinib-1M17": "goal1-erlotinib-1M17",
    "goal-stability-2LZM": "goal2-stability-2LZM",
    "goal-fold-1UBQ": "goal3-fold-1UBQ",
    "goal-md-job-1CRN": "goal4-md-job-1CRN",
    "goal-no-pdb-esmfold": "goal5-no-pdb-esmfold",
}


def _old_stamp(path: Path) -> str:
    """The run a markdown file already in the folder came from, for its
    archive name: its own header, else the date in its name."""
    head = path.read_text(errors="replace")[:400]
    m = re.search(r"\(run (\d{8})-\d{6}\)", head)
    return m.group(1) if m else "previous"


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    report = json.loads(Path(sys.argv[1]).read_text())
    REVIEW.mkdir(parents=True, exist_ok=True)
    stamp = report["stamp"]
    written = []
    for r in report["results"]:
        name = NAMES.get(r.get("case") or r["id"])
        if not name:
            continue
        dest = REVIEW / f"{name}.md"
        if dest.exists():
            keep = REVIEW / f"{name}-{_old_stamp(dest)}.md"
            if not keep.exists():
                shutil.copy2(dest, keep)
        checks = r["checks"]
        goal_checks = [c for c in checks if c["check"].startswith("goal ")]
        lines = [f"# {name}  (run {stamp})",
                 f"model: {report['model']}  host: {report['ollama_host']}",
                 f"checks: {sum(c['passed'] for c in checks)}/{len(checks)}  "
                 f"passed={r['passed']}", ""]
        if goal_checks:
            lines += ["## goal-level checks", ""]
            lines += [f"- {'PASS' if c['passed'] else 'FAIL'} {c['check']}"
                      + (f" — {c['detail']}" if c["detail"] else "")
                      for c in goal_checks] + [""]
        for i, t in enumerate(r["turns"], 1):
            lines += [f"## turn {i} — prompt", "", t["prompt"], "",
                      f"## turn {i} — reply", "", t["reply"], "",
                      f"_{t['seconds']} s, {t['llm_calls']} model calls_", ""]
        rec = (r["turns"][-1] or {}).get("research") if r["turns"] else None
        if rec:
            lines += ["## plan as the run left it", "",
                      f"- questions: {len(rec.get('questions', []))}",
                      f"- steps done: "
                      f"{sum(1 for f in rec.get('findings', []) if f['status'] == 'done')}"
                      f"/{len(rec.get('findings', []))}",
                      f"- compute: {round(rec.get('spent_s', 0))} s spent, "
                      f"{rec.get('estimate_s', 0)} s estimated", ""]
        dest.write_text("\n".join(lines))
        written.append(dest.name)
    print(f"wrote {len(written)}: " + ", ".join(written) if written
          else "no benchmark goal case in this report")


if __name__ == "__main__":
    main()
