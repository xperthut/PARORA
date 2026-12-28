# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-09
# =============================================================================
"""
PARORA agent — S18 specialist sub-agents.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.

One model with ~78 tools and ~35 rules is a lot for a 14B model to hold. A
plan (S6 planner or S15 recipe) whose steps span two or more domains is
handed out instead: the coordinator cuts the plan into runs of consecutive
steps of one domain and gives each run to a specialist — the same tool loop
(loop._agent_turns, so every gate, recovery, dedup, confirm and plan tick
still applies) with a short role prompt (only its rules of the system
prompt), a narrow tool list and, optionally, its own model. Each specialist
sees what the earlier ones found (handoff block; their results stay number-
gate evidence). A specialist whose steps all finished returns a code-built
report (step, tool, first summary line) with no wrap-up model call — that
call only restated the results and made the team 25% slower than the single
agent; without it the team is 20% faster. One still working (a failed step,
a retry) reports back in plain text. The coordinator then writes the one
reply from the reports and the tool results, fact-checks it, runs the S7
critic over the merged reply (one rewrite, no re-dispatch) and adds the
usual footers.

Requests with no plan, or a plan of one domain, never get here: their model
input is byte-identical to before S18. PARORA_SPECIALISTS=0/1 (or
config.yaml `specialists.enabled`) switches the coordinator off/on;
PARORA_MODEL_SPECIALIST_<ROLE> or `specialists.models.<role>` gives a role
its own local model (default: the entry point's model).
"""

from parora_agent.recovery import *  # noqa: F401,F403

import parora_config as _pcfg


_SPEC_CFG = (_pcfg._RAW.get("specialists") or {}) if isinstance(_pcfg._RAW, dict) else {}


def _flag(raw) -> bool:
    return str(raw).strip().lower() not in ("0", "false", "off", "no", "none", "")


SPECIALISTS_ON = _flag(os.getenv("PARORA_SPECIALISTS", _SPEC_CFG.get("enabled", False)))

# Tools every specialist has: asking, memory, and loading what its step needs.
SPECIALIST_SHARED = ["ask_user", "recall", "list_structures", "fetch_structure",
                     "add_structure", "load_local", "load_protein"]

# Each role: who it is, the tools it owns (a plan step is that role's when its
# tool is owned here; every tool has at most one owner) and the rules of the
# system prompt it gets (labels as written there).
SPECIALISTS = {
    "viz": {
        "label": "visualization",
        "brief": "You change what the 3D viewer shows: representations, colours, "
                 "selections, highlights, labels, camera, figures.",
        "tools": {"select", "select_within", "select_by_bfactor", "show", "hide", "hide_all",
                  "show_all", "color", "set_transparency", "highlight", "zoom",
                  "set_background", "render_image", "add_label", "clear_labels", "list_labels",
                  "clear_scene", "remove_structure", "undo_last", "show_structure",
                  "set_active_structure", "clear_measurements"},
        # Every scene tool a plan can name must be owned by some role:
        # _specialist_segments returns None for a plan whose step calls a tool
        # absent from TOOL_ROLE, so one unowned tool ("load 1CRN, show it, then
        # measure ...") drops the whole plan back to the single agent. Owning
        # these three raises the analysis+viz specialist from 11 to 12 schemas;
        # measured neutral (210/212 with them, 22/23 without, the same single
        # failure both ways).
        "rules": ["A", "B", "0", "1", "1a", "2", "3", "4", "4a", "5", "5a", "6", "6a", "7",
                  "8a"],
    },
    "analysis": {
        "label": "structure analysis",
        "brief": "You analyse the loaded structures: composition, chains, contacts, "
                 "interactions, distances and angles, pockets, folds, structural "
                 "neighbours and superposition.",
        "tools": {"describe_structure", "summarize_chains", "list_residues", "bfactor_summary",
                  "find_buried_residues",
                  "find_contacts", "find_interactions", "detect_salt_bridges",
                  "detect_hydrogen_bonds", "detect_contacts", "nearby_residues",
                  "measure_distance", "measure_angle", "measure_dihedral",
                  "measure_mda_distance", "measure_mda_angle", "measure_mda_dihedral",
                  "find_pockets", "describe_fold", "find_structural_neighbors",
                  "download_foldseek_database", "superpose_structures", "align_structures",
                  "clear_superposition"},
        "rules": ["A", "B", "0", "0a2", "0a4", "0a5", "0a5c", "0a6", "0a7", "0a8", "0b", "0c",
                  "0d", "1", "2", "9"],
    },
    "simulation": {
        "label": "preparation and simulation",
        "brief": "You prepare structures and set up, run and analyse simulations, "
                 "membranes and docking.",
        "tools": {"inspect_preparation", "prepare_structure", "save_structure",
                  "remove_solvent", "parameterize_ligand", "setup_amber", "setup_gromacs",
                  "setup_rosetta_docking", "setup_qm", "setup_oniom", "run_simulation",
                  "job_status", "cancel_job", "analyze_trajectory", "orient_membrane",
                  "build_membrane", "membrane_status", "cancel_membrane_build",
                  "dock_ligand"},
        "rules": ["A", "B", "0a7", "0a8", "0d2", "0e", "0e2", "0e3", "1", "2"],
    },
    "sequence": {
        "label": "sequence and evolution",
        "brief": "You answer protein-level and sequence questions: UniProt lookups and "
                 "function, the protein's other PDB entries, mutation effects, "
                 "conservation, ΔΔG and structure prediction from sequence.",
        "tools": {"find_protein", "protein_structures", "protein_function",
                  "predict_mutation_effect", "score_conservation", "compute_ddg",
                  "predict_structure"},
        "rules": ["A", "B", "0a", "0a1", "0a2", "0a3", "0a5b", "0a6", "0a7", "0a8", "2"],
    },
    "literature": {
        "label": "literature",
        "brief": "You search the published literature (Europe PMC) and report titles, "
                 "authors, years, PMIDs/DOIs and the abstract sentences found, verbatim.",
        "tools": {"search_literature"},
        "rules": ["A", "B", "0a1", "0a7", "2"],
    },
}

TOOL_ROLE = {t: role for role, spec in SPECIALISTS.items() for t in spec["tools"]}
_LOAD_STEP_TOOLS = {"fetch_structure", "add_structure", "load_local", "load_protein",
                    "list_structures", "recall", "ask_user"}

_RULE_LABEL = re.compile(
    r"(?:(?<=follow exactly: )|(?<=[.\"'] ))((?:[AB])|(?:\d+[a-z]?\d?[a-z]?))\. (?=[A-Z'`(])")


@functools.lru_cache(maxsize=1)
def _system_rules() -> dict:
    """The system prompt's rules by label ('0a5c' → its text), in order."""
    text = _system_prompt()
    marks = list(_RULE_LABEL.finditer(text))
    rules = {}
    for m, nxt in zip(marks, marks[1:] + [None]):
        body = text[m.start():nxt.start() if nxt else len(text)]
        rules[m.group(1)] = re.sub(r"\s{2,}", " ", body).strip()
    return rules


@functools.lru_cache(maxsize=None)
def _specialist_system(role: str) -> str:
    """A specialist's system prompt: its role, then only its rules, verbatim."""
    specs = [SPECIALISTS[r] for r in _roles(role)]
    rules = _system_rules()
    labels = list(dict.fromkeys(k for sp in specs for k in sp["rules"]))
    order = list(rules)
    picked = [rules[k] for k in sorted(labels, key=order.index) if k in rules]
    return (
        f"You are the {_role_label(role)} specialist of a protein-structure agent team. "
        f"{' '.join(sp['brief'] for sp in specs)} A coordinator split the user's request into steps; do ONLY "
        "the steps under 'Your task', with your tools, in order — other specialists do "
        "the rest, and their results so far are given to you. Use names, selections "
        "and numbers from those results; never guess one. When your steps are done, "
        "reply with a short plain-text report for the coordinator: for each step, what "
        "it found or produced (the tools' numbers, names, files) or why it failed. "
        "Rules — follow exactly: " + " ".join(picked))


def _role_label(role: str) -> str:
    return " and ".join(SPECIALISTS[r]["label"] for r in _roles(role))


def _specialist_model(role: str) -> str:
    """
    The local model a role runs on: env > config.yaml > the entry point's
    model. A merged role ('literature+viz') keeps a smaller per-role model
    only when every part has it: qwen2.5:7b on viz steps fell to 15/24.
    """
    models = {os.getenv(f"PARORA_MODEL_SPECIALIST_{r.upper()}")
              or (_SPEC_CFG.get("models") or {}).get(r) or MODEL for r in _roles(role)}
    return models.pop() if len(models) == 1 else MODEL


SPECIALIST_TOP_K = int(os.getenv("PARORA_SPECIALIST_K", "4"))


def _specialist_tools(role: str, plan: dict | None, task: str = "") -> list:
    """
    A role's tool names in registry order: the shared ones, its steps' tools
    (and the fix an error named), and its own tools that rank best for the
    task (S10 ranker, top SPECIALIST_TOP_K). The whole domain was too much:
    with all 23 analysis tools the specialist answered "find the disulfide
    bonds" with detect_salt_bridges, where the single agent, sent fewer, ran
    find_interactions.
    """
    owned = set().union(*(SPECIALISTS[r]["tools"] for r in _roles(role)))
    want = set(SPECIALIST_SHARED)
    named = set()
    for s in (plan or {}).get("steps", []):
        named |= {t for t in (s.get("tool"), s.get("fix")) if t}
    want |= named
    if SPECIALIST_TOP_K <= 0:
        want |= owned
    else:
        words = _tool_ranker().scores(task)
        low = task.lower()
        for pattern, names in TOOL_GROUPS.values():
            if re.search(pattern, low):
                for n in names & owned:
                    words[n] = words.get(n, 0.0) + TOOL_GROUP_BONUS
        ranked = [n for n, sc in sorted(words.items(), key=lambda kv: -kv[1])
                  if sc > 0 and n in owned]
        want |= set(ranked[:SPECIALIST_TOP_K])
    # The unranked tools (the recipe pair, find_buried_residues) are kept out of
    # the ranker, not out of a plan: a step that names one must still be offered
    # it, or the step cannot run at all (T1/D1).
    want -= (_UNRANKED - named)
    return [n for n in _SCHEMA_BY_NAME if n in want]


def _specialist_segments(plan: dict) -> list | None:
    """
    The plan as [(role, [steps])]: runs of consecutive steps of one role, in
    plan order. A load (or a step with no tool) goes with the step after it.
    None — single agent as before — when specialists are off, a step's tool
    has no role (run_recipe), or every step is one role's.
    """
    if not SPECIALISTS_ON or not plan or not plan.get("steps"):
        return None
    roles = []
    for s in plan["steps"]:
        tool = s.get("tool") or ""
        if tool and tool not in TOOL_ROLE and tool not in _LOAD_STEP_TOOLS:
            return None
        roles.append(TOOL_ROLE.get(tool))
    if len({r for r in roles if r}) < 2:
        return None
    # A load or a words-only step joins the next role (else the previous one).
    filled, nxt = [None] * len(roles), None
    for i in range(len(roles) - 1, -1, -1):
        nxt = roles[i] or nxt
        filled[i] = nxt
    prev = None
    for i, r in enumerate(filled):
        filled[i] = prev = r or prev
    segments = []
    for s, role in zip(plan["steps"], filled):
        if segments and segments[-1][0] == role:
            segments[-1][1].append(s)
        else:
            segments.append((role, [s]))
    # A view step that acts on the previous run's result ("highlight them",
    # "zoom to it") stays with the specialist that produced it: handed over,
    # the viewer specialist highlighted residues 21 and 23 of a 12-residue
    # contact list that named neither (multi-ubq-patch-lit, S18 eval).
    merged = []
    for role, steps in segments:
        if merged and role == "viz" and _uses_previous(steps, merged[-1][1]):
            prev_role, prev_steps = merged[-1]
            if "viz" not in prev_role.split("+"):
                prev_role += "+viz"
            merged[-1] = (prev_role, prev_steps + steps)
        else:
            merged.append((role, steps))
    if len({r for r, _ in merged}) < 2:
        return None
    return merged


_REFERS_BACK = re.compile(r"\b(them|it|its|those|these|they|their|that|the result|"
                          r"the residues|the hits|the pockets?)\b", re.I)


def _uses_previous(steps: list, previous: list) -> bool:
    """True when `steps` depend on, or point back at, a step of `previous`."""
    prev_n = {s["n"] for s in previous}
    return any(set(s["deps"]) & prev_n or _REFERS_BACK.search(s["goal"]) for s in steps)


def _roles(role: str) -> list:
    """'analysis+viz' → ['analysis', 'viz']: a specialist that kept a view step."""
    return role.split("+")


SPECIALIST_HANDOFF_CHARS = 12000    # earlier specialists' results shown to the next


def _handoff_block(reports: list) -> str:
    """What earlier specialists did, for the next one: their tool results, trimmed."""
    if not reports:
        return ""
    lines, used = [], 0
    for rep in reports:
        lines.append(f"Done by the {_role_label(rep['role'])} specialist "
                     f"(steps {', '.join(map(str, rep['steps']))}):")
        for name, r in rep["results"]:
            text = _for_model(r)          # capped at MODEL_RESULT_CHARS, as the agent reads it
            if used + len(text) > SPECIALIST_HANDOFF_CHARS:
                lines.append(f"  [{name}] (result omitted for length — call `recall`)")
                continue
            used += len(text)
            lines.append(f"  [{name}] {'ok' if r.ok else 'FAILED'}: {text}")
    return "Results of earlier steps:\n" + "\n".join(lines) + "\n\n"


SPECIALIST_MERGE_CHARS = 12000      # tool results the coordinator writes the reply from


def _coordinator_messages(user_prompt: str, plan: dict, reports: list, ran: list,
                          note: str = "") -> list:
    """The coordinator's one no-tool call: write the reply from the reports."""
    system = (
        "You are the coordinator of a protein-structure agent team. Specialists carried "
        "out the user's request step by step; their reports and the tool results are "
        "below. Write the reply to the user: cover every step of the plan in order — what "
        "it found or produced, with the tools' numbers, names and files — or say plainly "
        "that it failed or was skipped, and why. Every fact must come from a tool result "
        "or the Scene block; never add a number, residue, chain or name they do not "
        "contain, and never call a failed or skipped step done. Plain text, written for "
        "the user: do not name tools, specialists, steps' numbers or these instructions, "
        "and do not repeat the plan checklist — code appends it.")
    evidence, used = [], 0
    for name, r in ran:
        text = _for_model(r)
        text = text[:CRITIC_RESULT_CHARS] + (" …" if len(text) > CRITIC_RESULT_CHARS else "")
        line = f"[{name}] {'ok' if r.ok else 'FAILED — changed nothing'}: {text}"
        if used + len(line) > SPECIALIST_MERGE_CHARS:
            evidence.append(f"[{name}] (result omitted for length)")
            continue
        evidence.append(line)
        used += len(line)
    reps = "\n\n".join(f"{_role_label(r['role'])} (steps "
                       f"{', '.join(map(str, r['steps']))}): {r['text']}" for r in reports)
    user = (f"{_state_block()}\n\nRequest: {user_prompt}\n\n"
            f"Plan (code-tracked):\n{_render_plan(plan)}\n\n"
            f"Specialist reports:\n{reps}\n\nTool results:\n" + "\n\n".join(evidence)
            + (f"\n\n{note}" if note else ""))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _coordinator_chat(messages: list) -> str | None:
    try:
        response = ollama_client.chat(model=MODEL, messages=messages, options=OLLAMA_OPTIONS,
                                      keep_alive=KEEP_ALIVE, think=THINK)
    except Exception as e:
        _log(f"❌ Coordinator call failed: {e}", logging.ERROR)
        return None
    return (response.get("message", {}).get("content") or "").strip()


def _run_specialist(role: str, steps: list, user_prompt: str, status, plan: dict,
                    ctx: dict, ran: list, reports: list, plan_slot, task: str = "") -> str:
    """One specialist's turn on `steps`; its report is appended to `reports`."""
    # No steps: a critic follow-up (an unanswered part) — a plain task, no plan.
    sub = {**{k: v for k, v in plan.items() if k != "steps"}, "steps": steps} if steps else None
    # The planner's tool rides on each step: told only the goal, the analysis
    # specialist answered "find disulfide bonds" with detect_salt_bridges.
    task = task or "; ".join(f"step {s['n']}: {s['goal']}"
                             + (f" — call `{s['tool']}`" if s["tool"] else "") for s in steps)
    label = _role_label(role)
    _progress(status, f"Handing {task[:80]} to the {label} specialist…")
    _log(f"👥 → {label} specialist: {task}")
    n0 = len(ran)
    state._specialist = role
    try:
        text = _agent_turns(user_prompt, status, sub, ctx["pending"], ctx["clarified"],
                            ctx["clarify_note"], ctx["write_hold"], role=role, task=task,
                            ran=ran, handoff=_handoff_block(reports), plan_slot=plan_slot,
                            shown_plan=plan)
    finally:
        state.pop("_specialist", None)
    reports.append({"role": role, "steps": [s["n"] for s in steps], "text": text,
                    "results": ran[n0:]})
    return text


def _coordinate(user_prompt: str, status, plan: dict, segments: list, *, pending,
                clarified: bool, clarify_note: str, write_hold) -> str:
    """
    Run a multi-domain plan through the specialists (S18), then write, check
    and finish the one reply. A question from any specialist ends the request
    with the whole plan parked, exactly as the single agent parks it.
    """
    ctx = {"pending": pending, "clarified": clarified, "clarify_note": clarify_note,
           "write_hold": write_hold}
    ran: list = []
    reports: list = []
    plan_slot = status.empty() if status is not None else None

    def _show_plan() -> None:
        if _status_plan(status, plan):                    # S21 live checklist
            return
        if plan_slot is not None:
            plan_slot.markdown("**Plan**\n\n" + _render_plan(plan).replace("\n", "  \n"))

    def _plan_footer() -> str:
        for s in plan["steps"]:
            if s["status"] == "pending":
                s["status"] = "done" if not s["tool"] else "skipped"
                s["note"] = "answered above" if not s["tool"] else "not run"
        _show_plan()
        return f"\n\n**Plan**\n{_render_plan(plan)}"

    def _asked() -> str | None:
        if not state.get("clarify"):
            return None
        state.pop("plan_paused", None)
        if any(s["status"] == "done" for s in plan["steps"]):
            state.plan_paused = plan
            return f"{clarification_text()}\n\nSo far:\n{_render_plan(plan)}"
        return clarification_text()

    _log("👥 Coordinating: " + " → ".join(
        f"{_role_label(r)} [{', '.join(str(s['n']) for s in st)}]"
        for r, st in segments))
    _show_plan()
    by_n = {s["n"]: s for s in plan["steps"]}
    for role, steps in segments:
        # A step whose dependency failed in an earlier specialist's run is
        # skipped here, as _advance_plan skips it within one run.
        for s in steps:
            bad = [d for d in s["deps"] if by_n.get(d, {}).get("status") in ("failed", "skipped")]
            if s["status"] == "pending" and bad:
                s["status"] = "skipped"
                s["note"] = f"needs step {bad[0]}, which {by_n[bad[0]]['status']}"
        todo = [s for s in steps if s["status"] == "pending" and s["tool"]]
        if not todo:
            continue
        _run_specialist(role, todo, user_prompt, status, plan, ctx, ran, reports, plan_slot)
        _show_plan()
        asked = _asked()
        if asked is not None:
            return asked
        # A specialist that asked in words with its steps open: the answer
        # resumes the whole plan (S6 asked_in_text).
        if "?" in reports[-1]["text"] and any(s["status"] == "pending" for s in todo):
            state.plan_paused = {**plan, "asked_in_text": True}
            return reports[-1]["text"] + "\n\nSo far:\n" + _render_plan(plan)

    if not reports:          # everything was done before (a resumed plan)
        return "Every step of this plan has already run." + _plan_footer()

    _progress(status, "Putting the specialists' results together…")
    final_text = _coordinator_chat(_coordinator_messages(user_prompt, plan, reports, ran))
    if final_text is None:
        return "Done: " + "; ".join(r["text"] for r in reports) + _plan_footer()

    def _evidence() -> str:
        return "\n".join([user_prompt, _state_block(), _history_block()]
                         + [_for_model(r) for _, r in ran]
                         + [json.dumps(r.data, default=str) for _, r in ran if r.data])

    def _fact_fix(text: str) -> tuple[str, list]:
        bad = _unsupported_facts(text, _evidence())
        if not bad:
            return text, []
        _log(f"🔎 Merged reply states unsupported facts {bad} — asking for a correction")
        fixed = _coordinator_chat(_coordinator_messages(
            user_prompt, plan, reports, ran,
            f"Your previous draft:\n{text}\n\nCheck failed: it states {', '.join(bad)}, which "
            "appear in no tool result or Scene block. Rewrite it using only facts from "
            "those; if a fact is not there, say you cannot tell. Do not mention this check."))
        if fixed:
            text = fixed
        return text, _unsupported_facts(text, _evidence())

    final_text, unsupported = _fact_fix(final_text)

    # S7 over the merged reply: one rewrite with the findings. (Sending an
    # unanswered part back to a specialist re-ran prepare_structure and
    # setup_gromacs for a GROMACS step that had worked — cost, no gain.)
    critic_note = ""
    if _critic_wanted(ran, user_prompt):
        _progress(status, "Self-checking the answer…")
        found = _critic_check(user_prompt, final_text, ran, plan)
        state.agent_critic.append({"round": 1, **found})
        if any(found.values()):
            first = (final_text, found, unsupported)
            _log("↻ Self-check found problems — one repair round")
            repaired = _coordinator_chat(_coordinator_messages(
                user_prompt, plan, reports, ran,
                f"Your previous draft:\n{final_text}\n\n" + _critic_repair_note(found)))
            if repaired:
                final_text, unsupported = _fact_fix(repaired)
                found = _critic_check(user_prompt, final_text, ran, plan)
                state.agent_critic.append({"round": 2, **found})
                if first[0].strip() and (sum(map(len, found.values()))
                                         >= sum(map(len, first[1].values()))):
                    _log("↩ Repair did not reduce the problems — keeping the first draft")
                    final_text, found, unsupported = first
            critic_note = _critic_note(found)
            if critic_note:
                _log(f"⚠️ Self-check problems left in reply: {found}", logging.WARNING)

    _log(f"💬 Coordinator: {final_text}")
    _progress(status, "Composing reply…")
    reply = _clean_reply(final_text) or ("Done: " + "; ".join(r["text"] for r in reports))
    if unsupported:
        _log(f"⚠️ Unverified facts left in reply: {unsupported}", logging.WARNING)
        reply += ("\n\n_Not verified against any tool result: "
                  + ", ".join(unsupported) + " — treat with caution._")
    reply += critic_note
    return _finish_reply(reply, final_text, ran, plan, _plan_footer)


__all__ = [n for n in list(globals()) if not n.startswith("__")]
