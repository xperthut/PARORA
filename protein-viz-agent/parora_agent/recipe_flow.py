# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — S15 recipes in the agent: recipe plans, run_recipe, save_recipe.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.planner import *  # noqa: F401,F403


# ── Workflow recipes (S15) ───────────────────────────────────────────────────
# A binding-site report, MD prep or mutation assessment is the same chain of
# tools every time, and a 7-14B planner gets such a chain wrong more often than
# it follows a written one. recipes.py loads recipes/*.yaml (and the user's
# saved ones); a request that names one gets that recipe as its plan with no
# planning call, its parameters (ligand, mutation, chains) read from the
# request. A request that also asks for other things goes to the planner,
# which may make the recipe one `run_recipe` step — run_recipe then splices
# the recipe's steps into the plan in its place (_splice_recipe).

_PDB_TOKEN = re.compile(r"(?<![\w/])([1-9][A-Za-z0-9]{3})(?![\w/])")
_NOT_PDB = re.compile(r"\d+(ns|ps|fs|nm|mm|kb|mb|gb|th|st|nd|rd|aa|mer)", re.I)


def _recipe_pdb_ids(prompt: str) -> list:
    """PDB ids written in a prompt ('1crn', '4HHB'), not '20ns' or '3rd'."""
    return [t.upper() for t in _PDB_TOKEN.findall(prompt)
            if re.search(r"[A-Za-z]", t) and not _NOT_PDB.fullmatch(t)]


def _recipe_values(recipe: dict, prompt: str, ligand: str = "", mutation: str = "",
                   chains: str = "") -> dict:
    """
    The recipe's parameter values from the tool's arguments, else the user's
    words, else the loaded file. Only values the recipe declares are filled;
    a missing one keeps its default text and its arg hints are dropped.
    """
    params, values = recipe.get("params", {}), {}
    if "mutation" in params:
        muts = _stability_mutations(mutation) or _stability_mutations(prompt)
        if muts:
            pos, mt, wt, ch = muts[0]
            # "B/H92A": the chain is before a residue NAME, which
            # _stability_mutations' "A/45" pattern does not read.
            cm = re.search(r"\b([A-Za-z])\s*[/:]\s*[A-Za-z]{1,3}" + re.escape(pos) + r"[A-Za-z]{0,3}\b",
                           f"{mutation} {prompt}")
            ch = (ch or (cm.group(1) if cm else "")).upper()
            values.update(pos=pos, mut=mt, wt=wt, chain=ch,
                          site=f"{ch}/{pos}" if ch else pos,
                          mutation=f"{ch + '/' if ch else ''}{wt}{pos}{mt}")
    if "ligand" in params:
        comps = (structure_summary() or {}).get("components") or []
        codes = {c["code"].upper() for c in comps if c.get("code")}
        said = ligand.strip().upper() or next(
            (w.upper() for w in re.findall(r"\b[A-Za-z0-9]{2,3}\b", prompt)
             if w.upper() in codes), "")
        # None named: a binding-site workflow is about the ligand, not the
        # Ca2+ beside it (3PTB: BEN + CA asked "which one?"). One component
        # classed ligand (else one cofactor) is it; more → the tool asks.
        for kind in ("ligand", "cofactor"):
            if said:
                break
            of_kind = [c["code"].upper() for c in comps if c.get("category") == kind]
            said = of_kind[0] if len(of_kind) == 1 else ""
        if said:
            values["ligand"] = said
    if "chain1" in params:
        found = re.findall(r"\b([A-Za-z0-9])\b", chains) if chains else []
        if len(found) < 2:
            m = re.search(r"\bchains?\s+([A-Za-z0-9])\b\s*(?:and|&|,|/|-|vs\.?|versus|with|to)"
                          r"\s*(?:chain\s+)?([A-Za-z0-9])\b", prompt, re.I)
            found = [m.group(1), m.group(2)] if m else []
        if len(found) < 2:
            every = [c["chain"] for c in chain_molecules(active_structure())]
            found = every if len(every) == 2 else []
        if len(found) >= 2:
            a, b = found[0].upper(), found[1].upper()
            values.update(chain1=a, chain2=b, chains=f"chain {a} and chain {b}")
    return values


def _recipe_steps(recipe: dict, values: dict) -> list:
    """rcp.expand, with a tool this app does not have kept as a worded step."""
    steps = rcp.expand(recipe, values)
    for s in steps:
        s["recipe"] = recipe["name"]
        if s["tool"] not in TOOL_DISPATCH:
            _log(f"⚠️ Recipe {recipe['name']}: no tool '{s['tool']}' — kept as a "
                 "worded step", logging.WARNING)
            s["tool"], s["args"] = "", {}
    return steps


def _recipe_for_request(prompt: str) -> tuple | None:
    """
    (recipe, values, pdb_to_load) when the request is a named recipe and
    nothing else — a load of one PDB id aside — else None. A request that
    also asks for other actions ("... then measure 3 to 40") goes to the
    planner with the recipe named (see _plan_request's hint).
    """
    if prompt.startswith("[job finished]") or rcp.is_save_request(prompt):
        return None
    hit = rcp.match(prompt)
    if not hit:
        return None
    recipe, (a, b) = hit
    rest = prompt[:a] + " " + prompt[b:]
    active = (active_structure() or {}).get("pdb_id", "").upper()
    ids = _recipe_pdb_ids(prompt)
    load = next((i for i in ids if i != active), "") if len(set(ids)) == 1 else ""
    for i in ids:
        rest = re.sub(rf"\b(?:load|fetch|open|download)?\s*(?:pdb\s*)?{i}\b", " ", rest,
                      flags=re.I)
    if len(set(ids)) > 1 or _PLAN_VERB.search(rest.lower()):
        return None
    return recipe, _recipe_values(recipe, prompt), load


def _recipe_plan(recipe: dict, values: dict, request: str, load: str = "") -> dict:
    """A recipe as an S6 plan; a PDB id to load first becomes step 1."""
    steps = _recipe_steps(recipe, values)
    if load:
        for s in steps:
            s["n"] += 1
            s["deps"] = sorted({1} | {d + 1 for d in s["deps"]})
        steps.insert(0, {"n": 1, "goal": f"load {load}", "tool": "fetch_structure",
                         "deps": [], "args": {"pdb_id": load}, "optional": False,
                         "status": "pending", "note": ""})
    return {"request": request, "steps": steps, "recipes": [recipe["name"]]}


def _refresh_recipe_steps(plan: dict) -> None:
    """
    After a structure loads mid-plan, fill the open recipe steps' parameters
    from the new file — 'binding site report on 3PTB' could not know BEN
    before 3PTB was loaded. Only pending steps change.
    """
    request = plan.get("request", "")
    for name in plan.get("recipes", []):
        recipe = rcp.load_recipes().get(name)
        if not recipe:
            continue
        fresh = dict(enumerate(_recipe_steps(recipe, _recipe_values(recipe, request))))
        mine = [s for s in plan["steps"] if s.get("recipe") == name]
        for i, s in enumerate(mine):
            if s["status"] == "pending" and i in fresh and fresh[i]["tool"] == s["tool"]:
                s["goal"], s["args"] = fresh[i]["goal"], fresh[i]["args"]


def _splice_recipe(plan: dict | None, request: str, name: str, steps: list) -> dict:
    """
    Put a recipe's steps into the running plan right after the run_recipe
    step that asked for them (or at the end), renumbered; a later step that
    keeps its own dependencies, renumbered. No plan yet → the
    recipe becomes it. A recipe already in the plan is not added twice.
    """
    if plan is None:
        return {"request": request, "steps": [dict(s) for s in steps], "recipes": [name]}
    if name in plan.get("recipes", []):
        return plan
    old = plan["steps"]
    at = max((i for i, s in enumerate(old) if s["tool"] == "run_recipe"
              and s["status"] == "done"), default=len(old) - 1)
    anchor = old[at]["n"] if old else 0
    head, tail = old[:at + 1], old[at + 1:]
    shift = len(steps)
    new = []
    for s in steps:
        s = dict(s)
        s["n"] = anchor + s["n"]
        s["deps"] = sorted({anchor + d for d in s["deps"]}
                           | ({anchor} if anchor and old[at]["tool"] == "run_recipe" else set()))
        new.append(s)
    # A later step keeps its dependency on the (done) run_recipe step only:
    # tying it to every recipe step deferred it forever once an optional one
    # was skipped (no fpocket, no PyMOL).
    for s in tail:
        s["n"] += shift
        s["deps"] = sorted({d + shift if d > anchor else d for d in s["deps"]})
    plan["steps"] = head + new + tail
    plan.setdefault("recipes", []).append(name)
    return plan


def _step_hint(s: dict, plain: str = " (`{}`)") -> str:
    """
    The tool part of a plan line. A planner step keeps its S6 wording
    (`plain`, the exact text the eval was tuned on — changing it flipped
    plan-crambin-six); a recipe step adds its argument hints.
    """
    if not s["tool"]:
        return ""
    if not s.get("recipe"):
        return plain.format(s["tool"])
    args = s.get("args") or {}
    return (f" (`{s['tool']}`" + (f" with {json.dumps(args)}" if args else "")
            + (", optional — skip if unavailable" if s.get("optional") else "") + ")")


def tool_run_recipe(name: str = "", ligand: str = "", mutation: str = "",
                    chains: str = "") -> ToolResult:
    """
    Expand a workflow recipe into steps (S15). The agent loop splices
    data['steps'] into the plan, so the steps are then called and ticked like
    any planned step. No name, or one that is not a recipe → the list.
    """
    recipes = rcp.load_recipes()
    if not recipes:
        return _fail("No workflow recipes are installed (protein-viz-agent/recipes/).")
    key = rcp.slug(name)
    recipe = recipes.get(key)
    if recipe is None and name.strip():
        hit = rcp.match(name)
        recipe = hit[0] if hit else None
    if recipe is None:
        head = (f"No recipe called '{name}'. " if name.strip() else "") + "Workflow recipes:"
        return _ok(f"{head}\n{rcp.catalog()}",
                   {"recipes": sorted(recipes), "listed": True},
                   hints=["run_recipe"])
    request = state.get("current_request", "")
    values = _recipe_values(recipe, request, ligand, mutation, chains)
    steps = _recipe_steps(recipe, values)
    lines = [f"Recipe {recipe['name']} — {recipe['title']}: {len(steps)} steps. Call each "
             "step's tool now, in order (independent ones together):"]
    lines += [f"  {s['n']}. {s['goal']}{_step_hint(s)}" for s in steps]
    missing = [k for k in recipe.get("params", {}) if k not in values
               and k in ("ligand", "mutation", "chain1")]
    if missing:
        lines.append(f"Not given: {', '.join(missing)} — a step that needs it asks or "
                     "uses its default; never invent one.")
    return _ok("\n".join(lines),
               {"recipe": recipe["name"], "steps": steps, "values": values,
                "user_recipe": recipe["user"]},
               hints=sorted({s["tool"] for s in steps if s["tool"]}))


# Tools a saved recipe leaves out: asking, recalling, menus and undo are about
# that one conversation, not the workflow.
_RECIPE_SKIP = {"ask_user", "recall", "list_more_tools", "undo_last", "run_recipe",
                "save_recipe", "job_status", "list_structures"}


def _generalise_args(args: dict, pdb_id: str) -> dict:
    """
    A saved step's argument hints, minus what belonged to that one structure:
    a string with a residue number or the PDB id is dropped (the number gate
    would otherwise count an old residue number as the user's), numbers and
    plain words (profile, quality, force field) are kept.
    """
    out = {}
    for k, v in (args or {}).items():
        if k in ("pdb_id", "filename", "filepath", "target", "mobile", "reference"):
            continue
        if isinstance(v, str) and (re.search(r"\d", v) and k not in ("force_field", "water_model")
                                   or (pdb_id and pdb_id.lower() in v.lower())):
            continue
        out[k] = v
    return out


def tool_save_recipe(name: str, phrase: str = "", description: str = "") -> ToolResult:
    """
    Save the previous request's workflow as a user recipe (S15): the calls
    that succeeded, in order, without the structure-specific arguments, each
    under its plan step's goal when it had a plan.
    """
    last = state.get("last_workflow")
    if not last or not (last.get("plan") or last.get("calls")):
        return _fail("There is no earlier workflow in this session to save — run the steps "
                     "first, then ask to save them as a recipe.")
    if not rcp.slug(name):
        return _fail("A recipe needs a short name, e.g. 'standard_prep'.")
    pdb_id = last.get("pdb_id", "")
    # Every PDB id that request touched, so 'load 1CRN' leaves no trace in a goal.
    ids = {pdb_id.upper()} | {str(a.get("pdb_id", "")).upper() for _, a in last["calls"]}
    ids.discard("")
    # What actually ran, in order — not the plan's tool names. A plan step
    # ticked by an equivalent call hid the call that did the work: "find the
    # disulfide bonds" was ticked by detect_salt_bridges, and the saved recipe
    # lost the find_interactions that found them. A plan step lends its goal
    # (the user's words) to the first call of its tool or tool family.
    plan_steps = [p for p in ((last.get("plan") or {}).get("steps") or [])
                  if p.get("status") == "done" and p.get("tool")]

    def _clean_goal(goal: str) -> str:
        # A residue number belongs to that request: kept, it would pass the
        # number gate as the user's on another structure. Units stay.
        goal = re.sub(r"\b\d+\b(?!\s*(?:Å|ns|ps|K\b|%|mM\b))", "?", goal)
        for i in ids:
            goal = re.sub(rf"\b{re.escape(i)}\b", "the structure", goal, flags=re.I)
        return goal

    optional = {p["tool"] for p in plan_steps if p.get("optional")}
    calls, seen = [], set()
    for tool, args in last["calls"]:
        if tool in _RECIPE_SKIP or tool in ("fetch_structure", "add_structure",
                                             "replace_scene", "load_protein", "load_local"):
            continue
        hints = _generalise_args(args, pdb_id)
        key = f"{tool}:{json.dumps(hints, sort_keys=True, default=str)}"
        if key not in seen:
            seen.add(key)
            calls.append([tool, hints, ""])
    # Exact tool matches first, then a tool family — else detect_salt_bridges
    # took "find the disulfide bonds" from the find_interactions that ran after.
    for exact in (True, False):
        for c in calls:
            if c[2]:
                continue
            family = {c[0]} if exact else (
                set().union(*(g for g in _PLAN_EQUIV if c[0] in g)) or {c[0]})
            hit = next((p for p in plan_steps if p["tool"] in family), None)
            if hit:
                plan_steps.remove(hit)
                c[2] = _clean_goal(hit["goal"])
    steps = []
    for tool, hints, goal in calls:
        if not goal:
            first = re.split(r"(?<=\.)\s|—", _tool_description(tool), maxsplit=1)[0]
            goal = first.strip()[:120] or tool.replace("_", " ")
        steps.append({"tool": tool, "goal": goal, "args": hints, "deps": [],
                      "optional": tool in optional})
    # A load is the structure, not the workflow: the recipe runs on whatever
    # is loaded (or on the PDB id named with it).
    steps = [s for s in steps if s["tool"] not in ("fetch_structure", "add_structure",
                                                   "replace_scene", "load_protein",
                                                   "load_local")]
    if not steps:
        return _fail("The previous request ran no steps worth saving (only loading, "
                     "viewing or asking).")
    # The description is shown to the model (planner, recipe list): no
    # residue numbers or ids from that request, just what the steps do.
    path = rcp.save(name, steps, description or "Saved workflow: " + ", ".join(
                        dict.fromkeys(s["tool"].replace("_", " ") for s in steps)),
                    phrase or name.replace("_", " "), last.get("request", ""))
    said = phrase or name.replace("_", " ")
    return _ok(f"Saved recipe '{rcp.slug(name)}' ({len(steps)} steps) to {path.name}. "
               f"Say “{said}” (or run_recipe '{rcp.slug(name)}') to run it again:\n"
               + "\n".join(f"  {i}. {s['goal']}" for i, s in enumerate(steps, 1)),
               {"recipe": rcp.slug(name), "steps": [s["tool"] for s in steps],
                "path": str(path)},
               files=[str(path)])


def _recipe_writes(plan: dict | None) -> set:
    """Write tools of a recipe's steps that asking for the recipe confirms."""
    if not plan or not plan.get("recipes") or state.get(
            "confirm_before", "auto") != "auto":
        return set()
    return {s["tool"] for s in plan["steps"] if s.get("recipe") and s["tool"] in WRITE_TOOLS
            and s["tool"] not in JOB_TOOLS and s["tool"] != "save_structure"}


__all__ = [n for n in list(globals()) if not n.startswith("__")]
