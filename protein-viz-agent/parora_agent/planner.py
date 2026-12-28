# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — S6 plan-then-act.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.dispatch import *  # noqa: F401,F403


# ── Plan-then-act (S6) ───────────────────────────────────────────────────────
# A long request ("load X, strip water, find the pocket, list H-bonds, render a
# figure, set up Amber") used to lose steps: the loop picks one tool per turn
# and every follow-up says "if the request is satisfied, stop", so the model
# stopped after two or three. Now a request with several actions gets a plan
# first — one JSON call — and the loop works through it: code ticks steps off
# from the calls that ran, the follow-up names the next open step instead of
# inviting a stop, and the reply ends with every step's outcome. Requests with
# one or two actions skip all of this and cost nothing extra.

PLAN_MIN_ACTIONS = 3
PLAN_MAX_STEPS = 10
PLAN_TURN_CAP = 40
_PLAN_SPLIT = re.compile(r"[,;]|\band then\b|\bthen\b|\band also\b|\balso\b|\band\b|\bafter that\b")
_PLAN_VERB = re.compile(
    r"\b(load|fetch|open|download|strip|remove|delete|find|list|detect|identify|show|"
    r"display|colou?r|paint|highlight|select|label|annotate|mark|zoom|focus|render|"
    r"ray ?trace|measure|compute|calculate|save|export|write|superpose|superimpose|"
    r"align|overlay|compare|prepare|clean|protonate|set up|setup|build|parameteri[sz]e|"
    r"predict|tell me|describe|summari[sz]e|hide|embed|orient|dock|search|look up|"
    r"make (a|an) (figure|image|picture))\b")
# Tools that do the same job for a plan step: the planner may say `select`
# where the model then uses `highlight`, or `find_interactions` where it runs
# `detect_salt_bridges`. A step is ticked by its own tool first, else by one
# of these. parameterize_ligand is deliberately not with setup_amber — it is
# a prerequisite, not the build.
_PLAN_EQUIV = [
    {"fetch_structure", "add_structure", "replace_scene", "load_protein", "load_local"},
    {"show", "show_all", "highlight", "select", "color"},
    {"find_interactions", "detect_salt_bridges", "detect_hydrogen_bonds"},
    {"find_contacts", "nearby_residues", "select_within", "detect_contacts"},
    {"measure_distance", "measure_mda_distance"},
    {"measure_angle", "measure_mda_angle"},
    {"measure_dihedral", "measure_mda_dihedral"},
    {"describe_structure", "summarize_chains", "list_structures", "list_residues"},
    {"superpose_structures", "align_structures"},
]
_PLAN_MARK = {"pending": "☐", "done": "✓", "failed": "✗", "skipped": "–"}

# The planner sees only each tool's first sentence, so the "Not for disulfide
# bonds" line of detect_salt_bridges/detect_hydrogen_bonds never reaches it:
# qwen2.5:14b planned "find the disulfide bonds" as detect_salt_bridges in
# every S18 eval run, and _PLAN_EQUIV then ticked the step done on a salt-
# bridge result. Same for "prepare it for Amber": a prepare step is
# prepare_structure unless the user also asked to set up/build/run a system.
_DISULFIDE_WORD = re.compile(r"disul(?:ph|f)ide|\bs-s\b|\bss bonds?\b|cystine", re.I)
_PREP_WORD = re.compile(r"\bprepar|\bclean\b", re.I)
_SIM_SETUP_WORD = re.compile(
    r"\bset ?up\b|\bbuild\b|\bsystem\b|\bsimulat|\bmd\b|\bdynamics\b|\brun\b|\binputs?\b", re.I)


_VIEW_STEP_TOOLS = {"show", "show_all", "hide", "color", "highlight", "add_label", "zoom",
                    "set_transparency", "set_background"}   # not render_image: a figure waits for the scene


def _fix_step_tool(goal: str, tool: str, user_prompt: str) -> str:
    """Correct a planned tool the planner is known to mis-pick (see above)."""
    if tool in ("detect_salt_bridges", "detect_hydrogen_bonds") and _DISULFIDE_WORD.search(goal):
        return "find_interactions"
    if (tool in ("setup_amber", "setup_gromacs") and _PREP_WORD.search(goal)
            and not _SIM_SETUP_WORD.search(user_prompt)):
        return "prepare_structure"
    return tool


def _plan_wanted(prompt: str) -> bool:
    """True when the request reads as PLAN_MIN_ACTIONS or more separate actions."""
    if prompt.startswith("[job finished]"):     # S13 follow-up: one analysis call
        return False
    clauses = _PLAN_SPLIT.split(prompt.lower())
    return sum(1 for c in clauses if _PLAN_VERB.search(c)) >= PLAN_MIN_ACTIONS


def _tool_catalog(recipes: bool = False, burial: bool = False) -> str:
    """
    One line per tool — name and the first sentence of its description. The
    recipe tools only when the request names a recipe (S15): two more lines in
    every planning prompt changed qwen2.5:14b's plans for plain requests.
    find_buried_residues (T1/D1) is held back the same way and for the same
    reason — only the research drafter, which plans "the core", is given it, so
    every S6 plan prompt stays byte-identical to before it existed (rule 5).
    """
    lines = []
    for t in TOOLS:
        f = t["function"]
        if f["name"] == "list_more_tools":      # a menu, not a step
            continue
        if f["name"] in ("run_recipe", "save_recipe") and not recipes:
            continue
        if f["name"] == "find_buried_residues" and not burial:
            continue
        first = re.split(r"(?<=\.)\s", f.get("description", "").strip(), maxsplit=1)[0]
        lines.append(f"- {f['name']}: {first[:140]}")
    return "\n".join(lines)


_PLAN_SCHEMA = {
    "type": "object",
    "properties": {"steps": {"type": "array", "items": {
        "type": "object",
        "properties": {"goal": {"type": "string"}, "tool": {"type": "string"},
                       "depends_on": {"type": "array", "items": {"type": "integer"}}},
        "required": ["goal", "tool"]}}},
    "required": ["steps"],
}


def _plan_request(user_prompt: str) -> dict | None:
    """
    Ask the model for an ordered plan of the request's steps (one JSON call).

    Returns {"request", "steps": [{n, goal, tool, deps, status, note}]} or None
    when planning failed or found fewer than two steps — the loop then runs
    exactly as it does without a plan.
    """
    system = (
        "You plan the steps of a protein-structure request before any tool runs. "
        "Return JSON: {\"steps\": [{\"goal\", \"tool\", \"depends_on\"}]}. Rules: "
        "one step per action the user asked for, in the user's order unless one "
        "step needs another's result first; never add a step the user did not ask "
        "for (no extra describe, hide, save or render); `goal` restates that action "
        "in the user's words with their numbers, names and chains, nothing invented; "
        "`tool` is the one tool from the list that does it, or \"\" if it is answered "
        "in words; `depends_on` lists only the step numbers (from 1) whose OUTPUT this "
        "step uses — a structure it loads or prepares, a selection, file or list it "
        "creates. Steps that merely come later do not depend on each other; showing, "
        "colouring, highlighting, labelling, zooming and rendering never depend on "
        "one another. A step that needs a value "
        "the user did not give (a ligand charge, a residue) is still listed; its tool "
        "will ask. Structures already in the Scene need no load step.")
    # S15: recipes only when the request names one — every other request's
    # planning prompt stays byte-identical to S6's (a changed prompt flipped
    # plan cases on qwen2.5:14b at temperature 0).
    recipes_text = rcp.catalog() if rcp.match(user_prompt) else ""
    if recipes_text:
        system += (
            " When the request asks for one of the workflow Recipes below by name or as "
            "a whole ('do a binding site report'), that workflow is ONE step with tool "
            "run_recipe (goal: 'run the <name> recipe'), not its parts; when the user "
            "spells out the steps themselves, plan those steps and no recipe.")
    user = (f"{_state_block()}\n\nTools:\n{_tool_catalog(bool(recipes_text))}\n\n"
            + (f"Recipes:\n{recipes_text}\n\n" if recipes_text else "")
            + f"Request: {user_prompt}")
    try:
        response = ollama_client.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            format=_PLAN_SCHEMA,
            options={**OLLAMA_OPTIONS, "temperature": 0},
            keep_alive=KEEP_ALIVE,
            think=THINK,
        )
        raw = json.loads(response.get("message", {}).get("content", "") or "{}")
    except Exception as e:
        _log(f"⚠️ Planning failed ({e}) — running without a plan", logging.WARNING)
        return None
    # Plan text rides in the user messages, which the number gate counts as
    # evidence — so a residue number the planner made up would pass as the
    # user's. Numbers in a goal must come from the request or the scene.
    known = set(re.findall(r"\d+", f"{user_prompt}\n{_state_block()}"))
    steps = []
    for s in (raw.get("steps") or [])[:PLAN_MAX_STEPS]:
        if not isinstance(s, dict) or not str(s.get("goal", "")).strip():
            continue
        tool = _fix_step_tool(str(s["goal"]), str(s.get("tool") or "").strip(), user_prompt)
        n = len(steps) + 1
        goal = re.sub(r"\d+", lambda m: m.group() if m.group() in known else "?",
                      str(s["goal"]).strip())
        steps.append({
            "n": n,
            "goal": goal[:160],
            "tool": tool if tool in TOOL_DISPATCH else "",
            "deps": sorted({int(d) for d in (s.get("depends_on") or [])
                            if isinstance(d, (int, float)) and 0 < int(d) < n}),
            "status": "pending",
            "note": "",
        })
    # A whole-structure analysis reads the loaded file, never another
    # analysis' output. qwen2.5:14b chained "chains, salt bridges, H-bonds,
    # pockets, fold" 1←2←3←4←5, which ran each alone (S12).
    for s in steps:
        if s["tool"] in WHOLE_STRUCTURE_TOOLS:
            s["deps"] = [d for d in s["deps"]
                         if steps[d - 1]["tool"] not in WHOLE_STRUCTURE_TOOLS]
    # Same for view steps (the planning rule says so, the model ignored it):
    # "highlight the conserved residues, and label the heme" made add_label
    # depend on highlight, so a failed highlight skipped the label (S18 eval).
    for s in steps:
        if s["tool"] in _VIEW_STEP_TOOLS:
            s["deps"] = [d for d in s["deps"]
                         if steps[d - 1]["tool"] not in _VIEW_STEP_TOOLS]
    if len(steps) < 2:
        return None
    return {"request": user_prompt, "steps": steps}


def _render_plan(plan: dict) -> str:
    """The plan as a markdown checklist: ✓ done, ✗ failed, – skipped, ☐ open."""
    lines = []
    for s in plan["steps"]:
        line = f"{_PLAN_MARK[s['status']]} {s['n']}. {s['goal']}"
        if s["note"]:
            line += f" — {s['note']}"
        lines.append(line)
    return "\n".join(lines)


def _plan_step_for(plan: dict, name: str) -> dict | None:
    """
    The plan step a call of `name` serves: the earliest open (or failed, so a
    retry counts) step for that exact tool, else for an equivalent one. None
    means a helper call that serves no step.
    """
    open_steps = [s for s in plan["steps"] if s["status"] in ("pending", "failed")]
    step = next((s for s in open_steps if s["tool"] == name), None)
    if step is None:
        family = set().union(*(g for g in _PLAN_EQUIV if name in g)) or {name}
        step = next((s for s in open_steps if s["tool"] in family
                     # a salt-bridge/H-bond scan never answers a disulfide step
                     and not (name in ("detect_salt_bridges", "detect_hydrogen_bonds")
                              and _DISULFIDE_WORD.search(s["goal"]))), None)
    return step


def _advance_plan(plan: dict, name: str, result: ToolResult) -> None:
    """
    Tick the step the call that ran serves (see _plan_step_for). A failed
    step skips the steps that depend on it; when a retry succeeds they open
    again.
    """
    step = _plan_step_for(plan, name)
    if step is None:
        # A helper that worked may have fixed what a failed step lacked
        # (parameterize_ligand before setup_amber): one more retry each.
        if result.ok:
            for s in plan["steps"]:
                if s["status"] == "failed":
                    s["tries"] = min(s.get("tries", 0), 1)
        return
    step["tries"] = step.get("tries", 0) + 1
    blocked_note = f"needs step {step['n']}, which failed"
    if result.ok:
        step["status"], step["note"] = "done", result.summary.strip().splitlines()[0][:120] \
            if result.summary.strip() else ""
        for s in plan["steps"]:
            if s["status"] == "skipped" and s["note"] == blocked_note:
                s["status"], s["note"] = "pending", ""
    elif step.get("optional"):
        # S15: a recipe's optional step (a missing backend: no FoldX, no
        # fpocket) is not retried and does not fail the workflow.
        step["status"] = "skipped"
        step["note"] = "optional, not available: " + result.summary.splitlines()[0][:110]
        for s in plan["steps"]:
            if s["status"] == "pending" and step["n"] in s["deps"]:
                s["status"], s["note"] = "skipped", blocked_note
    else:
        step["status"], step["note"] = "failed", result.summary.splitlines()[0][:140]
        # A tool the error itself names as the fix ("Call parameterize_ligand
        # for each") — offered once even when the retries are spent.
        step["fix"] = next((t for t in re.findall(r"\b[a-z]+(?:_[a-z]+)+\b", result.summary)
                            if t in TOOL_DISPATCH and t != step["tool"]), "")
        for s in plan["steps"]:
            if s["status"] == "pending" and step["n"] in s["deps"]:
                s["status"], s["note"] = "skipped", blocked_note


def _plan_follow_up(plan: dict) -> str:
    """What the model is told after a tool batch while a plan is running."""
    open_steps = [s for s in plan["steps"] if s["status"] == "pending"]
    head = f"Plan progress:\n{_render_plan(plan)}\n\n"
    fixable = [s for s in plan["steps"] if s["status"] == "failed" and s.get("fix")
               and not s.get("fix_offered")]
    if fixable:
        f = fixable[0]
        f["fix_offered"], f["tries"] = True, min(f.get("tries", 0), 1)
        return head + (
            f"Step {f['n']} failed: {f['note']}. The error names `{f['fix']}` as the fix. "
            f"Call `{f['fix']}` now, then retry step {f['n']}. Pass only values the user's "
            "request (including any clarification) gives; if it needs one the user has not "
            "given, call it without that value — the tool asks the user itself. Never "
            "invent the value.")
    retry = [s for s in plan["steps"] if s["status"] == "failed" and s.get("tries", 0) < 2]
    if retry:
        r = retry[0]
        return head + (
            f"Step {r['n']} failed: {r['note']}. Retry it once now with arguments corrected "
            "from that error and from the results above (use names and selections a tool "
            "actually returned — never a guessed name). If the error shows it cannot work, "
            "do not retry; go on with the other steps and say why in the final reply.")
    if not open_steps:
        return head + (
            "Every plan step has run, failed or been skipped. Do not call more tools. "
            "Reply with a plain-text summary that covers EVERY step in order: what it "
            "found or produced (with the tool's numbers), or why it failed or was skipped.")
    nxt = open_steps[0]
    # S12: every open step whose dependencies are done can go in this turn;
    # naming only the next one got one call per turn, a model round trip each.
    done = {s["n"] for s in plan["steps"] if s["status"] == "done"}
    ready = [s for s in open_steps if s is nxt or (s["tool"] and set(s["deps"]) <= done)]
    if len(ready) > 1:
        return head + (
            "Ready now — independent steps; call ALL of these tools together in this "
            "one turn:\n"
            + "\n".join(f"  step {s['n']} — {s['goal']}{_step_hint(s)}" for s in ready)
            + "\nIf a result changes what a later step needs, adapt that step. If a step "
            "cannot be done, say so and why in the final reply — never claim it was done. "
            "Reply in plain text only when every step is done, failed or skipped, "
            "covering each one.")
    return head + (
        f"Next: step {nxt['n']} — {nxt['goal']}"
        f"{_step_hint(nxt, ' (expected tool: `{}`)')}"
        + ". Call the tool for it now; later steps that do not need its result may "
        "run in the same turn. If a result changes what a later step needs, adapt "
        "that step. If a step cannot be done, say so and why in the final reply — "
        "never claim it was done. Reply in plain text only when every step is done, "
        "failed or skipped, covering each one.")


__all__ = [n for n in list(globals()) if not n.startswith("__")]
