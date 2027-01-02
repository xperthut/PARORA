# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-07
# =============================================================================
"""
PARORA agent — run_agent and the multi-turn agent loop.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.
"""

from parora_agent.specialists import *  # noqa: F401,F403


_UNDO_ONLY = re.compile(
    r"\s*(please\s+)?(undo|revert)(\s+(that|it|this|last|the last (change|step|request|"
    r"action|thing)))?(\s+please)?\s*[.!]?\s*", re.I)


def run_agent(user_prompt: str, status=None) -> str:
    """
    One chat request: a project phrase ("continue my KRAS analysis", "export
    a report") is handled without the model; a research goal, or an answer to
    a research plan, runs the S20 mode (research.py); anything else runs
    undoably and the project is saved after it (S17, persist.py).

    S21: a front end's status box is wrapped in a LiveStatus (livestatus.py)
    for the request, and the finished panel's record is left in
    state.last_activity for the front end to keep with the reply. No status
    box (the eval harness) means no panel and nothing recorded.

    S22: the whole call is one turn: its log lines carry "<session>#<turn>",
    and one structured record of it (prompt, plan, every call with timing,
    model calls and tokens, gates, recovery, errors with tracebacks, reply)
    goes to logs/turns/<date>.jsonl — an exception included, then re-raised.
    """
    live = live_status(status)
    state.pop("last_activity", None)
    turn = _turn_begin()
    reply, err = None, None
    try:
        with _plog.turn_scope(turn):
            reply = _run_agent_request(user_prompt, live)
        return reply
    except BaseException as e:
        err = e
        raise
    finally:
        if isinstance(live, LiveStatus) and live is not status:
            state.last_activity = live.finish()
        _turn_end(turn, user_prompt, reply, err)


def _run_agent_request(user_prompt: str, status=None) -> str:
    reply = _project_command(user_prompt)
    if reply is not None:
        return reply
    reply = _research_command(user_prompt, status)
    if reply is not None:
        _after_request(user_prompt, reply)
        return reply
    reply = _run_agent_undoable(user_prompt, status)
    _after_request(user_prompt, reply)
    # S20: that request may have answered the question a research phase was
    # waiting on — the rest of the plan then goes on from here.
    more = _research_resume(status)
    if more is not None:
        # The answering request's own reply is context while the run is still
        # going; once the report is written it says the same thing worse —
        # the MD goal delivered the phase's plan checklist, a self-check note
        # about a job that had since finished, and then the report.
        done = (state.get("research") or {}).get("done")
        reply = more if done else f"{reply}\n\n{more}"
        _after_request(user_prompt, reply)
    return reply


def _run_agent_undoable(user_prompt: str, status=None) -> str:
    """
    One chat request, made undoable (S9).

    Runs _run_agent_loop and, when the request changed the scene or wrote
    files, pushes the scene from before it onto the undo stack. A bare "undo"
    needs no model call. The reply names any file written, since undo moves
    those to UNDO_TRASH.
    """
    state.pop("_undo_base", None)
    state.request_files = []
    if _UNDO_ONLY.fullmatch(user_prompt) and not state.get("clarify"):
        _log(f"📨 User: {user_prompt}")
        state.agent_trace, state.agent_plan = [], None
        state.agent_critic = []
        result = tool_undo_last()
        _trace({"turn": 0, "tool": "undo_last", "args": {}, "status": "ran", "ok": result.ok,
                "failed": False, "result": result.summary, "ms": 0, "data": result.data,
                "files": [], "next_hints": [], "recovery": None})
        state.pop("_undo_base", None)
        _log(f"↶ {result.summary}")
        return result.summary
    t0 = time.time()
    before = _scene_snapshot()
    reply = _run_agent_loop(user_prompt, status)
    _keep_workflow(user_prompt)
    # S10: the next request is offered these again ("now do the same for B").
    state.last_tools = sorted({e["tool"] for e in state.get(
        "agent_trace", []) if e.get("status") == "ran"} - {"list_more_tools"})
    base = state.pop("_undo_base", None) or before
    files = [f for f in dict.fromkeys(state.pop("request_files", []))
             if _written_since(f, t0)]
    if files or _scene_fingerprint(_scene_snapshot()) != _scene_fingerprint(base):
        _push_undo(user_prompt, base, files)
        if files:
            names = [Path(f).name for f in files]
            shown = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
            reply = f"{reply}\n\n_Wrote {shown} — say “undo” (or press ↶ Undo) to discard._"
    return reply


def _keep_workflow(user_prompt: str) -> None:
    """
    Keep this request's plan and successful calls for save_recipe (S15) —
    "remember this as my standard prep" saves the request before it. The
    save request itself, and one that ran nothing, leave the last one alone.
    """
    trace = state.get("agent_trace", [])
    if any(e.get("tool") in ("save_recipe", "undo_last") for e in trace):
        return
    calls = [(e["tool"], dict(e.get("args") or {})) for e in trace
             if e.get("status") == "ran" and e.get("ok")]
    plan = state.get("agent_plan")
    if not calls:
        return
    state.last_workflow = {
        "request": user_prompt, "calls": calls,
        "plan": json.loads(json.dumps(plan, default=str)) if plan else None,
        "pdb_id": (active_structure() or {}).get("pdb_id", "")}


def _run_agent_loop(user_prompt: str, status=None) -> str:
    """
    Execute a gated, deduplicated multi-turn tool-calling loop for one user command.

    The loop runs up to MAX_TURNS iterations. On each turn it:
      1. Sends the message history to Ollama, with the tool schemas picked for
         this message (_pick_tools, S10) and the system message held byte-stable so
         the prefix stays cached; the live scene rides in the newest user
         message instead (_state_block).
      2. Inspects any tool calls returned and applies the following gates:
         - select gate  : blocked when a representation show is active/pending
         - confirm (S9) : a write the request did not name is held for a Yes /
                          No card (_confirm_reason); scene changes are not
                          gated — run_agent makes them undoable
      3. Deduplicates exact repeat calls and redundant ball+stick highlights.
      4. After a non-ball+stick show fires, cuts the loop short and asks for
         a one-sentence confirmation instead of more tool calls.

    Args:
        user_prompt: Natural-language command from the chat input.
        status: optional `st.status(...)` container to narrate progress into
            while this runs — see `_progress`. None runs silently, same as
            before this parameter existed.

    Returns:
        Final agent text summary or a concatenation of tool result strings.
    """
    _log(f"📨 User: {user_prompt}")
    _progress(status, "Reading your request…")
    state.agent_trace = []
    state.agent_plan = None
    state.agent_critic = []
    state.request_no = state.get("request_no", 0) + 1

    # A reply to the question asked last turn: turn "2" back into the original
    # request with the chosen meaning spelled out, so every gate and the model
    # see what the user actually wants.
    pending = state.pop("clarify", None)
    paused_plan = state.pop("plan_paused", None)
    write_hold = state.pop("write_hold", None)      # S9 Yes / No card
    clarify_note, clarified = "", False
    if pending:
        choice = resolve_clarification(pending, user_prompt)
        if (not choice and write_hold and write_hold["request"] == pending["request"]
                and len(user_prompt.split()) <= 6):
            reply_word = user_prompt.strip().lower()
            if re.match(r"(ok(ay)?|sure|go ahead|do it|yep|yeah|y\b|confirm|proceed|please)",
                        reply_word):
                choice = pending["options"][0]
            elif re.match(r"(nope|cancel|don.?t|stop|skip|n\b)", reply_word):
                choice = pending["options"][1]
        if not choice and not pending["options"] and len(user_prompt.split()) <= 8:
            # A short answer to an open question ("2W72") is that answer.
            choice = {"meaning": user_prompt.strip()}
        # Same mid-plan (S6), even with options: "net charge 0" answers "What
        # is the net charge of AQ4? 1. Provide the net charge 2. Skip".
        if (not choice and paused_plan and paused_plan["request"] == pending["request"]
                and len(user_prompt.split()) <= 8
                and not _PLAN_VERB.search(user_prompt.lower())):
            choice = {"meaning": user_prompt.strip()}
        if choice:
            clarified = True
            user_prompt = f"{pending['request']} — clarification: {choice['meaning']}"
            _log(f"🧭 Clarified request: {user_prompt}")
        else:
            clarify_note = (
                f"Last turn you asked the user: \"{pending['question']}\" with the options "
                + "; ".join(f"({i}) {o['meaning']}" for i, o in enumerate(pending["options"], 1))
                + f", about their request \"{pending['request']}\". If the newest message "
                "answers that, carry out the original request with the meaning they chose; "
                "if it is a new request, handle that instead.\n\n")
    # S6: the model asked in plain words ("what net charge for AQ4?") with a
    # plan unfinished — a short reply answers it, same as an open question.
    if (not pending and paused_plan and paused_plan.get("asked_in_text")
            and len(user_prompt.split()) <= 8 and not _PLAN_VERB.search(user_prompt.lower())):
        pending = {"request": paused_plan["request"]}
        user_prompt = f"{paused_plan['request']} — clarification: {user_prompt.strip()}"
        clarified = True
        _log(f"🧭 Answer to the plan's question: {user_prompt}")
    state.current_request = user_prompt

    prompt_lower = user_prompt.lower()

    if not clarified:
        question = _ambiguity_question(user_prompt)
        if question:
            _log(f"❔ Ambiguous request — asking: {question}")
            _progress(status, "Your request can mean more than one thing — asking.")
            return question

    # Narrow deterministic workflow pre-router.
    # Unmatched prompts continue through the original PARORA agent.
    deterministic_result = handle_deterministic_workflow(user_prompt)
    if deterministic_result is not None:
        _progress(status, "Handled by a fast-path workflow, no model call needed.")
        return deterministic_result


    # ------------------------------------------------------------
    # Stage 1A lightweight intent validation
    # ------------------------------------------------------------
    # The angle atom-count check, the sel1=/sel2= MDAnalysis-distance
    # shortcut, and the salt-bridge shortcut used to live here as hard-coded
    # regex (P4 in todo.txt). They're retired in favor of retrieved few-shot
    # grounding (rag_grounding.py) showing the model the same cases —
    # verified against the real qwen2.5:7b + full tool schemas before removal:
    # given an ambiguous 2-residue "angle between X and Y" prompt, the model
    # consistently asks for the missing vertex instead of inventing one.
    #
    # The dihedral atom-count check stays, unlike its angle counterpart:
    # the same test showed qwen2.5:7b reliably invents the two missing
    # residues for an underspecified "dihedral between X and Y" prompt
    # (e.g. treating "between 5 and 8" as the range 5,6,7,8) and reports a
    # confident-sounding but fabricated angle, even with an exact-match
    # grounding example present. Revisit only with evidence this stops
    # happening — a hallucinated number is worse than a blocked call.
    if "dihedral" in prompt_lower:
        residue_numbers = re.findall(r"\b\d+\b", user_prompt)

        if len(residue_numbers) < 4:
            return (
                "I need four atoms or residues to measure a dihedral angle. "
                "Please specify the four atoms or residues."
            )

    # Kept, with evidence (P4 in todo.txt): tested removing this in favor of
    # the system prompt + RAG grounding (rag_grounding.py has two stability
    # examples) alone. Most phrasings degraded gracefully, but "what's the
    # folding stability of this protein" made qwen2.5:7b tally salt
    # bridges/H-bonds/disulfides via find_interactions and conclude "1CRN
    # appears structurally robust" — exactly the overconfident static-
    # structure stability verdict this message exists to prevent, its own
    # hedge about needing MD simulations notwithstanding. A single bad
    # phrasing producing a false claim of assessed stability is worse than
    # every phrasing correctly triggering a hard-coded refusal, so this
    # stays a keyword gate rather than a prompt-only rule.
    # P8 fix (todo.txt): the bare word "folding" wrongly caught classification
    # questions like "describe the folding topology of this domain" (confirmed
    # by direct test) — a describe_fold question, not a dynamics question.
    # Narrowed to require a dynamics-flavored word nearby, so it no longer
    # collides with the refusal this gate exists for; "stable"/"stability"/
    # "thermostable" stay unconditional triggers exactly as P4 proved they
    # need to be — only "folding" was ever the false-positive-prone one.
    folding_is_dynamics = "folding" in prompt_lower and any(
        w in prompt_lower for w in
        ("correctly", "properly", "will", "process", "pathway")
    )
    # "fold" as a verb is the same dynamics question ("will this protein fold
    # correctly" skipped the gate and was only declined thanks to a RAG
    # example); "fold" as a noun ("what fold is this", "does this have a
    # known fold") must not match.
    folding_is_dynamics = folding_is_dynamics or bool(re.search(
        r"\bmisfold|\bfolds?\s+(correctly|properly|incorrectly|at all|in (water|"
        r"solution|vivo|vitro|the cell))\b|\b(will|does|do|would|can|could|should)\s+"
        r"(?:\w+\s+){1,2}fold\b(?!\s*(class|type|famil|topolog))", prompt_lower))
    # P11 split (todo.txt): a stability question that names a mutation
    # ("would mutating residue 45 to alanine destabilize this", "is H92A
    # destabilizing") has something to compute against, so it gets P10's
    # ESM-2 score framed as a stability proxy — answered here, without the
    # model, since qwen2.5:7b already turned that score into "a significant
    # decrease in stability" once. Nothing named → the refusal, unchanged.
    # "(de)stabilize" joins only the mutation route: it contains no "stable",
    # and refusing on it would catch "which salt bridges stabilize the dimer".
    stability_asked = folding_is_dynamics or any(x in prompt_lower for x in (
        "stable",
        "stability",
        "thermostable",
    ))
    # …unless the plan being worked through is computing exactly that: an S20
    # research phase for "how stable is the fold of 1CRN in a short MD run"
    # had prepared the system and queued the job, and the refusal below came
    # back in the middle of it, telling the user MD would be needed. The ESM-2
    # proxy is skipped for the same reason when a ΔΔG step is in the plan.
    planned_tools = {s.get("tool") for s in ((paused_plan or {}).get("steps") or ())}
    _rec = state.get("research") or {}
    if _rec and not _rec.get("done"):
        planned_tools |= {s.get("tool") for ph in (_rec.get("phases") or ())
                          for s in (ph.get("steps") or ())}
    computing_stability = bool(
        planned_tools & {"run_simulation", "analyze_trajectory", "compute_ddg"})
    if not computing_stability and (stability_asked or re.search(r"stabili[sz]", prompt_lower)):
        mutations = _stability_mutations(user_prompt)
        if mutations:
            _log(f"🧪 Stability question names mutation(s) {mutations} — ESM-2 proxy estimate")
            _progress(status, "Estimating the mutation's effect with ESM-2…")
            return _stability_estimate(mutations)
    if stability_asked and not computing_stability:
        return (
            "Protein stability cannot be determined from a single static "
            "PDB structure alone. Determining stability generally requires "
            "molecular dynamics simulations, free-energy calculations, "
            "or experimental measurements. "
            "I can instead analyze structural contacts, salt bridges, "
            "hydrogen bonds, B-factors, or prepare the structure for "
            "simulation. For a specific mutation (e.g. \"would mutating "
            "residue 45 to alanine destabilize it\") I can "
            + ("compute a ΔΔG with the force field installed here."
               if ddg.available() else
               "give a sequence-based ESM-2 estimate — a proxy, not a ΔΔG.")
        )

    # The system message is built once and never touched again — see
    # _state_block() for why that matters to the prefill cost. Retrieved
    # few-shot grounding (rag_grounding.py) rides in the volatile user
    # message alongside the scene state, same reasoning as _state_block().
    # S6: a request with several actions gets a plan before any tool runs. A
    # plan paused by a question last turn resumes where it stopped: its done
    # steps stay done, so the load or analysis before the question is not redone.
    plan = None
    if clarified and paused_plan and pending and paused_plan["request"] == pending["request"]:
        plan = {k: v for k, v in paused_plan.items() if k != "asked_in_text"}
        plan["request"] = user_prompt
        for s in plan["steps"]:
            if s["status"] != "done":
                s["status"], s["note"], s["tries"] = "pending", "", 0
                # The answer may be what the fix needed ("net charge 0" for
                # parameterize_ligand): offer it again if the step fails again
                # (PC run 3 of plan-resume-after-question gave up without it).
                s.pop("fix", None)
                s.pop("fix_offered", None)
        _log(f"🗺️ Resuming plan after the answer:\n{_render_plan(plan)}")
    elif (recipe_hit := _recipe_for_request(user_prompt)):
        # S15: a named recipe is the plan — written steps, no planning call.
        recipe, values, load = recipe_hit
        plan = _recipe_plan(recipe, values, user_prompt, load)
        _log(f"📜 Recipe {recipe['name']} {values or ''}:\n{_render_plan(plan)}")
    elif _plan_wanted(user_prompt) or (not prompt_lower.startswith("[job finished]")
                                       and not rcp.is_save_request(user_prompt)
                                       and rcp.match(user_prompt)):
        _progress(status, "Planning the steps…")
        plan = _plan_request(user_prompt)
        if plan:
            _log(f"🗺️ Plan:\n{_render_plan(plan)}")
    state.agent_plan = plan
    # S18: a plan whose steps span two or more specialist domains is handed
    # out to the specialists (specialists.py); anything else runs exactly as
    # before, through the single agent below.
    team = _specialist_segments(plan) if plan else None
    if team:
        return _coordinate(user_prompt, status, plan, team, pending=pending,
                           clarified=clarified, clarify_note=clarify_note,
                           write_hold=write_hold)
    return _agent_turns(user_prompt, status, plan, pending, clarified, clarify_note, write_hold)


def _agent_turns(user_prompt: str, status, plan: dict | None, pending: dict | None,
                 clarified: bool, clarify_note: str, write_hold: dict | None,
                 role: str | None = None, task: str = "", ran: list | None = None,
                 handoff: str = "", plan_slot=None, shown_plan: dict | None = None) -> str:
    """
    The tool-calling turns of one request (everything after planning).

    With `role` (S18) this is one specialist's share of a coordinated plan:
    `plan` holds only its steps, `task` names them, `handoff` carries what
    earlier specialists found, and `ran` is the request's shared result list
    (earlier specialists' results stay evidence for the gates). The
    specialist gets its own short system prompt, its narrow tool set and its
    own model, and returns its draft after the fact check — the coordinator
    writes the reply, self-checks it and adds the footers.
    """
    prompt_lower = user_prompt.lower()
    # The nudges below act on what this agent was asked to do: a specialist
    # for the figure must not be sent to find disulfides the request named.
    nudge_lower = task.lower() if role else prompt_lower
    if role is None:
        plan_slot = status.empty() if (plan and status is not None) else None

    def _show_plan() -> None:
        if _status_plan(status, shown_plan or plan):      # S21 live checklist
            return
        if plan_slot is not None:
            plan_slot.markdown("**Plan**\n\n" + _render_plan(shown_plan or plan)
                               .replace("\n", "  \n"))

    _show_plan()
    plan_block = ""
    if plan:
        done = [s for s in plan["steps"] if s["status"] == "done"]
        plan_block = (
            ("This plan IS the " + ", ".join(plan["recipes"]) + " recipe, already expanded "
             "— do not call run_recipe; call the steps' tools.\n" if plan.get("recipes") else "")
            + "Plan for this request — work through every step in order; steps that do "
            "not need an earlier result may run in the same turn:\n"
            + "\n".join(f"{s['n']}. {s['goal']}{_step_hint(s, ' [`{}`]')}"
                        + (" — ALREADY DONE, do not repeat" if s["status"] == "done" else "")
                        for s in plan["steps"])
            + ("\n\n" if not done else
               "\nSteps marked done ran before the user's answer; their results are in "
               "the Scene and Remembered results.\n\n"))

    grounding = format_grounding(task if role else user_prompt)
    grounding_block = f"{grounding}\n\n" if grounding else ""
    history = _history_block()
    history_block = f"{history}\n\n" if history else ""
    if role:
        messages = [
            {"role": "system", "content": _specialist_system(role)},
            {"role": "user", "content": (
                f"{_state_block()}\n\n{grounding_block}{history_block}{clarify_note}"
                f"{handoff}{plan_block}"
                f"The user's whole request, for context only (other specialists do the "
                f"other parts): {user_prompt}\n\nYour task: {task}")}]
    else:
        messages = [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": (f"{_state_block()}\n\n{grounding_block}{history_block}"
                                         f"{clarify_note}{plan_block}Newest request: {user_prompt}")}
        ]

    # Every tool call that ran this request, in order: (name, ToolResult).
    # The guards below read these results' ok/data, not the message text (S4).
    # A specialist (S18) appends to the request's shared list.
    ran: list[tuple[str, ToolResult]] = ran if ran is not None else []

    def _ran(name: str) -> list:
        return [r for n, r in ran if n == name]

    def _request_evidence() -> str:
        # What this request actually saw: the user's words, scene, history and
        # tool results — minus the retrieved few-shot examples. Their numbers
        # belong to other prompts: "what happens if I mutate it to alanine"
        # ran predict_mutation_effect(residue='45') off the "mutating residue
        # 45" example, and the number gate counted 45 as user-supplied (S2a).
        # Plus each result's data: values a summary trimmed ("…and 12 more")
        # are still evidence the tool produced.
        text = "\n".join(str(m.get("content", "")) for m in messages
                         if m.get("role") == "user")
        text = text.replace(grounding, "") if grounding else text
        return "\n".join([text] + [json.dumps(r.data, default=str) for _, r in ran if r.data])

    def _plan_footer() -> str:
        # Every plan step's outcome, from code, not the model: a step the reply
        # skipped over still shows as done, failed or not run (S6).
        if not plan:
            return ""
        for s in plan["steps"]:
            if s["status"] == "pending":
                s["status"] = "done" if not s["tool"] else "skipped"
                s["note"] = "answered above" if not s["tool"] else "not run"
        _show_plan()
        return f"\n\n**Plan**\n{_render_plan(plan)}"

    # S10: a ranked subset of the schemas, not all of them. Tools named in the
    # opening message (plan steps, few-shot examples, remembered results, a
    # pending question) come along, and so does whatever a later nudge, hint
    # or list_more_tools result names (_offer_named before each call).
    # Earlier requests' tools stay offered (_offer_tools: cache-friendly order).
    # S18: a specialist gets its own fixed, narrow list (stable per role, so
    # its prefix stays cached) and its own model; a tool named later (a
    # nudge, an error's fix) is added for this request only.
    if role:
        role_tools = _specialist_tools(role, plan, task)
        active_tools = [_SCHEMA_BY_NAME[n] for n in role_tools]
        model = _specialist_model(role)
        _log(f"👥 {role} specialist ({model}): {len(active_tools)} tool schemas")
    else:
        picked = _pick_tools(user_prompt, extra_text=messages[1]["content"],
                             prior=set(state.get("last_tools", [])))
        active_tools = _offer_tools(picked)
        model = MODEL
        _log(f"🧰 {len(active_tools)}/{len(TOOLS)} tool schemas sent "
             f"({len(picked)} picked for this request)")

    def _offer_named() -> None:
        nonlocal active_tools
        new = _tools_named("\n".join(str(m.get("content", "")) for m in messages[2:]))
        if role:
            new -= {t["function"]["name"] for t in active_tools} | _UNRANKED
            if new:
                active_tools = active_tools + [_SCHEMA_BY_NAME[n] for n in sorted(new)
                                               if n in _SCHEMA_BY_NAME]
                _log(f"👥 +{', '.join(sorted(new))} for the {role} specialist")
            return
        new -= set(state.offered_tools)
        if new:
            active_tools = _offer_tools(new)
            _log(f"🧰 +{', '.join(sorted(new))} — {len(active_tools)}/{len(TOOLS)} schemas")

    # The keyword gates on hide/hide_all and on writes are gone (S9): a scene
    # change is undoable (run_agent pushes the scene before each request), and
    # a write the request did not name is held for a Yes / No (_confirm_reason).
    # The answer to that card arrives as the next request: Yes lets the held
    # tools run, No keeps them from running at all.
    holds: list = []                       # (name, args, reason) waiting for the user
    # An answer that did not resolve to an option ("the one in chain B") still
    # continues the request that asked: its words name the write too.
    confirm_text = prompt_lower + (f" — clarification: {pending['request'].lower()}"
                                   if pending and not clarified else "")
    confirmed_tools: set = set()
    declined_tools: set = set()
    if write_hold and pending and write_hold["request"] == pending["request"]:
        said = user_prompt.split(" — clarification:")[-1].strip().lower()
        if said.startswith("yes"):
            confirmed_tools = set(write_hold["tools"])
        elif said.startswith("no"):
            declined_tools = set(write_hold["tools"])
        _log(f"🧭 Held write(s) {write_hold['tools']}: "
             + ("confirmed" if confirmed_tools else "declined" if declined_tools
                else "no answer — new request"))
    # S20: a "no" inside a research run has to outlast the request it answered.
    # The phase is re-entered when the run resumes, and without this it asked
    # the same job card again — the user could never say no to it.
    if state.get("research"):
        if declined_tools:
            state["research_declined"] = sorted(
                set(state.get("research_declined") or ()) | declined_tools)
        declined_tools |= set(state.get("research_declined") or ())
        # And a "yes" has to outlast it too: the resumed phase is a new
        # request, with its own task text and no write_hold, so the job card
        # came back a second time (worded from the Amber build the first pass
        # had made) and the same job could never be started.
        if confirmed_tools:
            state["research_allowed"] = sorted(
                set(state.get("research_allowed") or ()) | confirmed_tools)
    # S15: asking for a recipe by name asks for the files its steps write
    # (the binding-site report's figure, md_prep's topology) — not held for a
    # Yes / No. Jobs and overwrites are still asked; "always" still asks.
    confirmed_tools |= _recipe_writes(plan) - declined_tools
    # S20: the one approval of a research plan confirms its phases' writes the
    # same way (research.py sets this per phase; jobs and overwrites still ask).
    confirmed_tools |= set(state.get("research_confirmed") or ()) - declined_tools

    # Gate: Foldseek's two costly options are the user's call, never the
    # model's — uploading their coordinates to a third-party server, and a
    # multi-GB download. Both need the user's own words in this message.
    foldseek_online_requested = bool(re.search(
        r"\bonline\b|\bweb\b|upload|foldseek\.com|\bremote\b|\bserver\b|"
        r"option (1|one)|first option|\(1\)", prompt_lower))
    foldseek_download_requested = bool(re.search(
        r"download|install|local (db|database)|option (2|two)|second option|\(2\)",
        prompt_lower))

    # Each turn is a full round trip to the model: one to pick tools, one more
    # to read their results and either summarize or call more. A single-tool
    # request now costs two turns and a load-then-style request four.
    # A plan gets a budget per step instead (S6): 3 turns each, with a hard cap.
    MAX_TURNS = min(PLAN_TURN_CAP, max(16, 3 * len(plan["steps"]) + 4)) if plan else 16
    plan_nudges = 0                        # Retries for plan steps left unrun at the reply
    summary_parts = []
    called_sigs: set[str] = set()          # Tracks (name, args) pairs to avoid exact repeats
    failed_sigs: dict[str, str] = {}       # sig -> result, for calls that failed
    early_sigs: set[str] = set()           # Calls that ran while their plan step was skipped (D10)
    fail_count: dict[str, int] = {}        # tool -> failures left standing (S8)
    selected_ngl_strs: set[str] = set()    # Tracks NGL strings that already have a highlight
    show_rep_fired = False                 # True once any non-ball+stick show has executed
    protein_nudged = False                 # One retry for a tool-less protein-level answer
    fact_checked = False                   # One correction pass for unsupported facts
    disulfide_nudged = False               # One retry for a disulfide answer with no finder run
    zoom_nudged = False                    # One retry for a zoom request with no zoom call
    critic_state = "todo"                  # S7 self-check: todo → repairing → done
    critic_first = ("", {})                # The draft and findings that led to a repair
    forced_calls: list = []                # Tool calls the next turn runs without asking the model
    user_chains = {c.upper() for c in re.findall(r"\bchain\s+([A-Za-z0-9])\b", user_prompt, re.I)}

    # A recipe spliced in by run_recipe raises MAX_TURNS mid-request (S15).
    for turn in range(PLAN_TURN_CAP):
        if turn >= MAX_TURNS:
            break
        _progress(
            status,
            "Thinking…" if turn == 0 else f"Thinking about next step (turn {turn + 1})…",
        )
        _offer_named()
        forced, forced_calls = forced_calls, []
        try:
            response = {"message": {"role": "assistant", "content": "",
                                    "tool_calls": forced}} if forced else ollama_client.chat(
                model=model,
                messages=messages,
                tools=active_tools,
                options=OLLAMA_OPTIONS,
                keep_alive=KEEP_ALIVE,
                think=THINK,
            )
        except ConnectionError:
            err = f"Cannot reach Ollama at {OLLAMA_HOST}. Start Ollama with `ollama serve`."
            _log(f"❌ {err}", logging.ERROR)
            return err
        except httpx.TimeoutException:
            err = (f"The model ({model}) gave no answer within "
                   f"{REQUEST_TIMEOUT:g} s, so this request was stopped. "
                   "Try again, or ask in smaller steps.")
            _log(f"❌ {err}", logging.ERROR)
            return err
        except Exception as e:
            err = f"Ollama error: {e}"
            _log(f"❌ {err}", logging.ERROR)
            log.exception("Unhandled error calling Ollama")
            return err

        msg = response.get("message", {})
        tool_calls = msg.get("tool_calls", [])
        if not tool_calls:
            tool_calls = _calls_from_text(msg.get("content", ""))
            if tool_calls:
                _log("🩹 Tool call written as text — running it: "
                     + ", ".join(tc["function"]["name"] for tc in tool_calls))
                msg = {"role": "assistant", "content": "", "tool_calls": tool_calls}
        if response.get("done_reason") == "length":
            _log(f"⚠ Reply hit the num_predict cap ({OLLAMA_OPTIONS.get('num_predict')} tokens)",
                 logging.WARNING)

        # No tool calls → agent is done; return its text reply. (S10 dropped the
        # retry with every schema after a tool-less first turn: in 11 eval cases
        # it cost ~35 s each and never reached a tool that was not offered —
        # list_more_tools is the way out of a short menu.)
        if not tool_calls:
            final_text = msg.get("content", "").strip()
            # A question about the protein beyond the loaded file, answered
            # with no lookup at all: qwen2.5:7b does this about half the time
            # for "I mean the protein, not the scene", reciting the loaded
            # file's chains as if they were the protein's other structures.
            # One nudge towards the tool that actually answers it.
            if (not summary_parts and not protein_nudged and state.focus
                    and PROTEIN_LEVEL_RE.search(nudge_lower)
                    and not re.search(r"\b(colou?r|show|hide|select|highlight|label|zoom|"
                                      r"superpose|align|measure|remove)\b", nudge_lower)):
                protein_nudged = True
                _log("↻ Protein-level question answered with no tool — nudging to protein_structures")
                messages.append({"role": "assistant", "content": msg.get("content", "")})
                messages.append({"role": "user", "content": (
                    "That answer used no tool. The question is about the protein's structures "
                    "in the PDB beyond the loaded file. Call `protein_structures` (no filters) "
                    "and answer from its result, grouped by region.")})
                continue
            # Disulfides come from find_interactions only. For "find the
            # disulfide bonds" on 1CRN, qwen2.5:14b ran the salt-bridge and
            # H-bond screens, read the SG–SG line of the H-bond table and
            # reported 2 of the 3 bonds; the fact check passed it, since
            # CYS3/CYS40 were in that table (S2a).
            # A reply that only repeats a tool's own disulfide count (setup_amber,
            # prepare_structure) is not a disulfide answer: nudging it replaced
            # "built ... 6 disulfide(s)" with a wrong "no disulfides" (S3 eval).
            disulfide_re = r"disulf|disulph|\bs-s\b|\bss[ -]bond|cystine"
            tool_said_disulfide = any(k.startswith("disulfide") for _, r in ran for k in r.data)
            if (not disulfide_nudged and state.pdb_id
                    and (re.search(disulfide_re, nudge_lower)
                         or (not role and re.search(disulfide_re, final_text.lower())
                             and not tool_said_disulfide))
                    and not _ran("find_interactions")):
                disulfide_nudged = True
                _log("↻ Disulfide answer with no find_interactions run — nudging")
                messages.append({"role": "assistant", "content": final_text})
                messages.append({"role": "user", "content": (
                    "Disulfide bonds are identified only by `find_interactions` "
                    "(types='disulfide'); the hydrogen-bond and salt-bridge screens do not "
                    "detect them. Call find_interactions(types='disulfide') and answer from "
                    "its result only. Do not mention this note.")})
                continue
            # Zoom happens only through the zoom tool. For "fetch 1UBQ, show
            # lysine 48 as sticks and zoom to it" qwen2.5:14b ran fetch and
            # select, then replied "highlighted ... and zoomed to" (S3 eval).
            zoom_re = r"\bzoom(?:ed|ing|s)?\b"
            zoomed = (any(r.ok for r in _ran("zoom"))
                      or any(r.ok and r.data.get("zoomed") for r in _ran("highlight")))
            if (not zoom_nudged and state.pdb_id
                    and (re.search(zoom_re, nudge_lower)
                         or (not role and re.search(zoom_re, final_text.lower())))
                    and not zoomed):
                zoom_nudged = True
                _log("↻ Zoom requested or claimed with no zoom call — nudging")
                messages.append({"role": "assistant", "content": final_text})
                messages.append({"role": "user", "content": (
                    "The camera moves only through the `zoom` tool, and it was not called. "
                    "Call zoom(selection=...) on what the user asked to zoom to, then "
                    "answer from the tool results. Do not mention this note.")})
                continue
            # Fact check: every PDB id, accession and decimal number in the
            # reply has to appear in something this request actually saw — the
            # scene, the working context, the user's words or a tool result.
            # One chance to correct it; after that, flag what is unverified
            # rather than pass it off as fact.
            # S6: a plan step that never ran is not silently dropped. Twice at
            # most, the model is sent back to it; whatever is still open after
            # that is reported as not done in the checklist below.
            unrun = ([s for s in plan["steps"] if s["status"] == "pending" and s["tool"]]
                     if plan else [])
            if unrun and plan_nudges < 2 and turn < MAX_TURNS - 2:
                plan_nudges += 1
                _log(f"↻ Plan steps {[s['n'] for s in unrun]} never ran — nudging")
                messages.append({"role": "assistant", "content": final_text})
                messages.append({"role": "user", "content": (
                    "These plan steps have not run: "
                    + "; ".join(f"{s['n']}. {s['goal']}"
                                + (f" (`{s['tool']}`)" if s["tool"] else "") for s in unrun)
                    + ". Call the tools for them now"
                    # "5. zoom to them" alone lost what "them" was: the model
                    # answered "no specific residues mentioned" (S7 eval).
                    + (" — 'it'/'them' in a step means an earlier step's result; "
                       "selections made so far: "
                       + ", ".join(f"'{k}'" for k in state.selections)
                       if state.selections else "")
                    + ". If one cannot be done, or is "
                    "answered in words, reply covering every step and say plainly which "
                    "ones were not done and why. Do not mention this note.")})
                continue
            unsupported = _unsupported_facts(final_text, _request_evidence())
            if unsupported and not fact_checked:
                fact_checked = True
                _log(f"🔎 Reply states unsupported facts {unsupported} — asking for a correction")
                _progress(status, "Double-checking the answer against the data…")
                messages.append({"role": "assistant", "content": final_text})
                messages.append({"role": "user", "content": (
                    f"Check failed: your reply states {', '.join(unsupported)}, which appear in "
                    "no tool result, Scene block or working context of this request. Rewrite "
                    "the reply using only facts from those. If you need data you do not have, "
                    "call the tool that provides it; if no tool can, say you cannot tell. Do "
                    "not mention this check.")})
                continue
            if role:
                # S18: a specialist's draft goes back to the coordinator, which
                # merges, self-checks and adds the footers once for the request.
                _log(f"👥 {role} specialist: {final_text}")
                return _clean_reply(final_text) or ("Done: " + "; ".join(summary_parts))
            # S7: self-check the draft — once, and once more after a repair.
            critic_note = ""
            if critic_state in ("todo", "repairing") and _critic_wanted(ran, user_prompt):
                _progress(status, "Self-checking the answer…")
                found = _critic_check(user_prompt, final_text, ran, plan)
                state.agent_critic.append(
                    {"round": 1 if critic_state == "todo" else 2, **found})
                if any(found.values()) and critic_state == "todo" and turn < MAX_TURNS - 2:
                    critic_state = "repairing"
                    critic_first = (final_text, found)
                    _log("↻ Self-check found problems — one repair round")
                    messages.append({"role": "assistant", "content": final_text})
                    messages.append({"role": "user", "content": _critic_repair_note(found)})
                    # "Load X and what does it do?": the profile load_protein
                    # just set answers it, so run protein_function here rather
                    # than hope the repair calls it — qwen2.5:14b wrote the
                    # same structure-only reply again with the tool offered.
                    if (any(u.get("tool") == "protein_function" for u in found["unanswered"])
                            and any(n == "load_protein" and r.ok for n, r in ran)
                            and not any(n == "protein_function" for n, _ in ran)):
                        forced_calls = [{"function": {"name": "protein_function",
                                                      "arguments": {}}}]
                        _log("🧐 Self-check: running protein_function for the loaded protein")
                    continue
                # A repair that fixed nothing can still break things — one cut
                # 11 ligand contacts to 4. Then the first draft stands, noted.
                # An empty first draft (the model went silent after a nudge) is
                # no draft to fall back to: keeping it replied "Done: <dump>".
                if critic_state == "repairing" and critic_first[0].strip() and (
                        sum(map(len, found.values())) >= sum(map(len, critic_first[1].values()))):
                    _log("↩ Repair did not reduce the problems — keeping the first draft")
                    final_text, found = critic_first
                    unsupported = _unsupported_facts(final_text, _request_evidence())
                critic_state = "done"
                critic_note = _critic_note(found)
                if critic_note:
                    _log(f"⚠️ Self-check problems left in reply: {found}", logging.WARNING)
            _log(f"💬 Agent: {final_text}")
            _progress(status, "Composing reply…")
            reply = _clean_reply(final_text) or ("Done: " + "; ".join(summary_parts))
            if unsupported:
                _log(f"⚠️ Unverified facts left in reply: {unsupported}", logging.WARNING)
                reply += ("\n\n_Not verified against any tool result: "
                          + ", ".join(unsupported) + " — treat with caution._")
            reply += critic_note
            return _finish_reply(reply, final_text, ran, plan, _plan_footer)

        tool_results = []
        # S12: gated PARALLEL_TOOLS calls wait here, each with the tool_results
        # slot it fills, and run together at the next sequential call or at
        # the end of the batch. Bookkeeping after a call stays in call order.
        pending: list[tuple] = []

        def _finish_call(slot, name, args, sig, result, tool_ms, step=None):
            """Recover, record and remember one dispatched call (in call order)."""
            nonlocal show_rep_fired, plan, plan_slot, MAX_TURNS
            t0 = time.monotonic()
            # S8: a failure goes down the recovery ladder before the model sees
            # it. What stands afterwards — fixed args, another tool, a question
            # or the failure with facts added — is what gets recorded below.
            recovery, asked_tool = None, name
            if not result.ok:
                _progress(status, f"{name.replace('_', ' ')} failed — trying to recover…")
                fixed = _recover(name, args, result, user_prompt)
                if fixed:
                    name, args, result, recovery = fixed
                    if recovery["step"] in ("normalize", "equivalent"):
                        called_sigs.add(f"{name}:{json.dumps(args, sort_keys=True)}")
            if not result.ok:
                fail_count[asked_tool] = fail_count.get(asked_tool, 0) + 1
            elapsed_ms = tool_ms + (time.monotonic() - t0) * 1000
            if elapsed_ms > 2000:
                log.warning("Tool '%s' took %.0f ms", name, elapsed_ms)

            # Track NGL strings that now have a ball+stick highlight
            if name == "select" and result.ok:
                ngl_str = state.selections.get(args.get("name", ""), "")
                if ngl_str:
                    selected_ngl_strs.add(ngl_str)

            # Mark that a representation-type show has fired this run
            if name == "show" and args.get("rep_type", "cartoon") != "ball+stick":
                show_rep_fired = True

            level = logging.INFO if result.ok else logging.ERROR
            if isinstance(status, LiveStatus):           # S21
                _step_end(status, step, name, result, elapsed_ms, recovery)
            elif status is not None:
                status.write(f"{'✓' if result.ok else '✗'} {name.replace('_', ' ')}")
            _log(f"🔧 {name}({args}) → {result}", level)
            if result.ok and name in WRITE_TOOLS:      # undone with the request (S9)
                state.setdefault("request_files", []).extend(result.files)
            summary_parts.append(f"{name}: {result}")
            ran.append((name, result))
            _remember(name, args, result)
            if plan and not result.data.get("needs_user_choice"):
                # A step is ticked by the tool it asked for, even when an
                # equivalent tool answered it (S8).
                # D10: a call whose own step is skipped (its dependency failed)
                # runs as a helper and ticks nothing. Kept, so that it can run
                # again if the dependency's retry reopens the step.
                if (result.ok and _plan_step_for(plan, asked_tool) is None
                        and _plan_step_for({"steps": [
                            {**s, "status": "pending"} for s in plan["steps"]
                            if s["status"] == "skipped"]}, asked_tool)):
                    early_sigs.add(sig)
                _advance_plan(plan, asked_tool, result)
                _show_plan()
            if (plan and plan.get("recipes") and result.ok and name in (
                    "fetch_structure", "add_structure", "replace_scene", "load_protein",
                    "load_local")):
                _refresh_recipe_steps(plan)       # S15: params from the new file
            if name == "run_recipe" and result.ok and result.data.get("steps"):
                # S15: the recipe's steps become (part of) the plan, so they
                # are named, ticked, retried and reported like planned ones.
                plan = _splice_recipe(plan, user_prompt, result.data["recipe"],
                                      result.data["steps"])
                state.agent_plan = plan
                MAX_TURNS = max(MAX_TURNS, min(PLAN_TURN_CAP,
                                               turn + 3 * len(plan["steps"]) + 4))
                confirmed_tools.update(_recipe_writes(plan) - declined_tools)
                if plan_slot is None and status is not None:
                    plan_slot = status.empty()
                _log(f"📜 Recipe {result.data['recipe']} spliced in:\n{_render_plan(plan)}")
                _show_plan()
            entry = {"tool": name, "result": result, "args": dict(args),
                     "ms": round(elapsed_ms), "recovery": recovery}
            if slot is None:
                tool_results.append(entry)
            else:
                tool_results[slot] = entry
            # A call that succeeds may have fixed what an earlier one lacked
            # (parameterize_ligand, then setup_amber again), so failed calls
            # become retryable; one that fails stays blocked until then.
            if not result.ok:
                failed_sigs[sig] = result.summary
            else:
                called_sigs.difference_update(failed_sigs)
                failed_sigs.clear()

        def _flush_parallel():
            """Run the waiting PARALLEL_TOOLS calls together, then finish each in order."""
            if not pending:
                return
            batch = pending[:]
            pending.clear()
            names = [p[1].replace("_", " ") for p in batch]
            steps = [_step_start(status, p[1], p[2]) for p in batch]
            if len(batch) > 1 or not isinstance(status, LiveStatus):
                _progress(status, f"Running {', '.join(names)}"
                                  + (" in parallel…" if len(batch) > 1 else "…"))
            if len(batch) > 1:
                _log(f"⚡ Running {len(batch)} independent calls in parallel: "
                     f"{', '.join(p[1] for p in batch)}")
            outs = _run_parallel([(p[1], p[2]) for p in batch])
            for (slot, name, args, sig), (result, ms), step in zip(batch, outs, steps):
                _finish_call(slot, name, args, sig, result, ms, step)
                tool_results[slot]["parallel"] = len(batch)

        # Asking and acting in the same breath means the model is unsure what
        # to act on — ask only.
        asks = [tc for tc in tool_calls if tc.get("function", {}).get("name") == "ask_user"]
        if asks:
            tool_calls = asks[:1]

        # Check if this batch contains a non-ball+stick show (affects select gate below)
        batch_has_rep_show = any(
            tc.get("function", {}).get("name") == "show"
            and _tc_args(tc).get("rep_type", "") != "ball+stick"
            for tc in tool_calls
        )

        for tc in tool_calls:
            func = tc.get("function", {})
            name = func.get("name", "")
            args = _tc_args(tc)

            # A PDB id is not a protein name. On Ollama server 0.40.22
            # qwen2.5:14b sent "load 1CRN, ..." to load_protein(name="1CRN"),
            # whose UniProt search asks "which protein?" and stalls every
            # later plan step (0.30.5 picked fetch_structure; 5 eval cases).
            # Only an id the user typed, with a letter in it ("1433" is a
            # gene family, not an id).
            pid = str(args.get("name") or "").strip()
            if (name == "load_protein" and re.fullmatch(r"[1-9][A-Za-z0-9]{3}", pid)
                    and re.search(r"[A-Za-z]", pid)
                    and re.search(rf"(?<![\w/]){re.escape(pid)}(?![\w/])", user_prompt, re.I)):
                name, args = "fetch_structure", {"pdb_id": pid.upper()}
                _log(f"🧭 load_protein('{pid}') is a PDB id — fetch_structure instead")

            # S12: a call that cannot join the waiting group runs after it, so
            # its gates see those results. A second call of one tool waits too
            # (find_pockets keeps its last run in session state) unless it is
            # the same call, which the dedup below skips: qwen2.5:14b repeated
            # summarize_chains and detect_hydrogen_bonds in one batch, and
            # flushing for them left every tool to run alone.
            if pending and (name not in PARALLEL_TOOLS or any(
                    p[1] == name and p[3] != f"{name}:{json.dumps(args, sort_keys=True)}"
                    for p in pending)):
                _flush_parallel()

            # Deterministic fallback for explicitly requested chain scopes.
            # Local models may select the correct tool but omit the chain
            # argument even when the user clearly specifies one.
            if (name == "detect_salt_bridges" and not str(args.get("chain", "")).strip()
                    and len(user_chains) < 2):
                chain_match = re.search(
                    r"\bchain\s+([A-Za-z0-9]+)\b",
                    user_prompt,
                    flags=re.IGNORECASE,
                )
                if chain_match:
                    args["chain"] = chain_match.group(1).upper()
                    _log(
                        f"🧭 Injected explicit salt-bridge chain scope: "
                        f"{args['chain']}"
                    )

            # Structure-list filters only when the user asked for them. With
            # chat history in context, qwen2.5:7b carried "7MN5 is Cryo-EM"
            # into a follow-up as method='Cryo-EM', max_resolution=3.5 and
            # silently hid 49 of HER2's 63 structures.
            if name == "protein_structures":
                unasked = []
                if args.get("method") and not re.search(
                        r"x-?ray|crystal|nmr|cryo|electron|\bem\b|method|techni", prompt_lower):
                    unasked.append("method")
                if args.get("max_resolution") and not re.search(
                        r"resolution|å|\bangstrom|\d\s*a\b|high[- ]res|sharp", prompt_lower):
                    unasked.append("max_resolution")
                if args.get("ligands_only") and not re.search(
                        r"ligand|bound|inhibitor|drug|compound|cofactor", prompt_lower):
                    unasked.append("ligands_only")
                for k in unasked:
                    args.pop(k, None)
                if unasked:
                    _log(f"🧭 Dropped unrequested protein_structures filters: {unasked}")

            # predict_mutation_effect: qwen2.5:7b dropped the substitution from
            # "mutating residue 44 to alanine" and "is H92A damaging" (sent
            # residue='44' / 'H92', no mutant), which silently turns a single-
            # mutation question into an all-19 scan; and it filled in chain
            # letters nobody said. Take both from the user's own words.
            # find_pockets: qwen2.5:7b sent chain='A' for "find the hidden
            # binding pocket" on single- and multi-chain structures alike,
            # which would silently drop every pocket not lined by chain A.
            # detect_salt_bridges: same habit, live — after a turn about chain B
            # it scoped "which salt bridges stabilize this protein" to chain B
            # and reported 9 pairs of 4HHB's 34.
            if name in ("find_pockets", "detect_salt_bridges"):
                ch = str(args.get("chain") or "").strip().upper()
                if ch and ch not in user_chains:
                    args.pop("chain")
                    _log(f"🧭 Dropped chain '{ch}' the user never named")
                # chain= keeps pairs with BOTH residues in that chain, so "salt
                # bridges between chain A and chain B" sent as chain='A' could
                # never find one (S7 self-check eval).
                elif ch and name == "detect_salt_bridges" and len(user_chains) > 1:
                    args.pop("chain")
                    _log(f"🧭 Dropped chain '{ch}' — the user named {sorted(user_chains)}")
            if name == "predict_mutation_effect":
                if not str(args.get("mutant") or "").strip():
                    mut = _mutation_from_prompt(user_prompt, str(args.get("residue", "")))
                    if mut:
                        args["mutant"] = mut
                        _log(f"🧭 Injected mutant '{mut}' from the prompt")
                # The wild type the user wrote wins: for "is K48R tolerated"
                # qwen2.5:14b sent wildtype='L' (lysine → L), and the tool
                # rightly refused a claim the structure contradicts (S6 eval).
                num = re.search(r"\d+", str(args.get("residue", "")))
                said = [esm.parse_amino_acid(wt) for wt, n, mt in re.findall(
                            r"\b([A-Za-z]{1,3})(\d+)([A-Za-z]{1,3})\b", user_prompt)
                        if num and n == num.group()
                        and esm.parse_amino_acid(wt) and esm.parse_amino_acid(mt)]
                claimed = esm.parse_amino_acid(str(args.get("wildtype") or "")) or ""
                if said and claimed and claimed != said[0]:
                    args["wildtype"] = said[0]
                    _log(f"🧭 Wild type '{claimed}' replaced by the user's '{said[0]}'")
                ch = str(args.get("chain") or "").strip().upper()
                if ch and ch not in user_chains and not re.search(
                        rf"\b{re.escape(ch)}\s*[/:]\s*\d|\d\s*[/:]\s*{re.escape(ch)}\b",
                        user_prompt, re.I):
                    args.pop("chain")
                    _log(f"🧭 Dropped chain '{ch}' the user never named")

            # `show` replaces a layer of the same type and selection, colour
            # included. For a plain "load 1CRN" qwen2.5:14b added show(cartoon,
            # protein) with the default colour 'element', which swapped the
            # loaded rainbow cartoon for an element-coloured one nobody asked
            # for. Keep the drawn layer's colour unless the user named one.
            if name == "show" and not args.get("exclusive"):
                drawn = next((r for r in state.representations
                              if r["type"] == str(args.get("rep_type", "")).lower()
                              and r["selection"] == resolve_selection(args.get("selection", ""))),
                             None)
                want = str(args.get("color") or "element").lower()
                if (drawn and drawn.get("color") and drawn["color"] != want
                        and want not in prompt_lower
                        and not re.search(r"colou?r|paint|rainbow|spectrum", prompt_lower)):
                    args["color"] = drawn["color"]
                    _log(f"🧭 Kept the drawn {drawn['type']} colour '{drawn['color']}' "
                         f"(user named no colour)")

            # The user named one chain; a residue selection that dropped it
            # would act on that residue in every chain ("select residue 58 of
            # chain A" arrived as expression='resi 58').
            if len(user_chains) == 1:
                ch = next(iter(user_chains))
                if name == "select":
                    expr = str(args.get("expression", ""))
                    if re.search(r"\d", expr) and not re.search(
                            r"chain|segid|:[A-Za-z0-9]|/|@", expr, re.I):
                        args["expression"] = f"{expr} chain {ch}"
                        _log(f"🧭 Injected chain {ch} into select expression")
                elif name == "highlight":
                    tgt = str(args.get("target", ""))
                    if re.search(r"\d", tgt) and not re.search(r"chain|/|:", tgt, re.I):
                        args["target"] = ", ".join(f"{ch}/{p.strip()}"
                                                   for p in tgt.split(",") if p.strip())
                        _log(f"🧭 Injected chain {ch} into highlight target")

            # ── Gate: invented residue numbers ──────────────────────────────
            # "highlight the domain" came back as highlight(target='18-96'):
            # numbers nobody said and no tool returned. Any number in a
            # selection-like argument must come from the user's words, the
            # scene, or a tool result in this request; otherwise block and
            # have the model ask.
            # The user named residue numbers and nothing has run yet, so no
            # tool result can have offered others: a selection carrying none of
            # them is a substitute. "highlight residue 900 in chain A" on 4HHB
            # (chain A ends at 141) came back as highlight('A/141'), and the
            # gate below let it through — 141 is in the Scene's residue range.
            said_res = set(re.findall(r"\bres(?:idue)?s?\s*(?:number\s*)?(\d+)", prompt_lower))
            if name not in NUMBER_GATE_EXEMPT and said_res and not ran:
                arg_nums = {n for k, v in args.items()
                            if isinstance(v, str) and k not in NUMBER_GATE_FREE_ARGS
                            for n in re.findall(r"\d+", v)}
                if arg_nums and not (arg_nums & said_res):
                    _log(f"🚫 Blocked '{name}' — residue {sorted(arg_nums)} for the user's "
                         f"{sorted(said_res)}")
                    tool_results.append({"tool": name, "result": _blocked(
                        f"Blocked — the user asked for residue {', '.join(sorted(said_res))}, "
                        f"not {', '.join(sorted(arg_nums))}. Call it with the number the user "
                        "gave; if that residue is not in the structure, the tool says so — then "
                        "tell the user it does not exist and what range does.")})
                    continue
            if name not in NUMBER_GATE_EXEMPT:
                seen = set(re.findall(r"\d+", _request_evidence()))
                invented = sorted({n for k, v in args.items()
                                   if isinstance(v, str) and k not in NUMBER_GATE_FREE_ARGS
                                   for n in re.findall(r"\d+", v)} - seen, key=int)
                if invented:
                    _log(f"🚫 Blocked '{name}' — numbers {invented} not from user or any tool")
                    # S18: a specialist was handed the earlier steps' results —
                    # the numbers it needs are there; asking the user instead
                    # ended multi-ubq-patch-lit on a question.
                    tool_results.append({"tool": name, "result": _blocked(
                        f"Blocked — {', '.join(invented)} did not come from the user or any "
                        "tool result. "
                        + ("Re-read 'Results of earlier steps' above and call it again with "
                           "exactly the residues listed there (copy each chain and number). "
                           "Only if they list none, call `ask_user`."
                           if role and handoff else
                           "Do not guess residue numbers: call `ask_user` to ask "
                           "which residues/region they mean (offer concrete options if a tool "
                           "result lists them), or use a named selection without numbers."))})
                    continue

            # ── Gate: select ────────────────────────────────────────────────
            # Block select when: a show already fired this run, or a
            # rep-type show is in the same batch. The former third
            # condition — a keyword-based "show-only intent" guess — was
            # retired (P5 in todo.txt): the system prompt now states the
            # same rule directly and qwen2.5:7b follows it without a
            # hard block, verified across pure-"show" prompts, mixed
            # show+highlight prompts, and a "show the ligand" case.
            # With a plan, a select that serves its own open highlight step is
            # the user's request, not a stray add-on to a show (S6).
            plan_wants_select = bool(plan) and any(
                s["status"] == "pending" and s["tool"] in ("select", "highlight")
                for s in plan["steps"])
            if (name == "select" and (show_rep_fired or batch_has_rep_show)
                    and not plan_wants_select):
                _log(
                    f"🚫 Blocked 'select' — representation command; no highlight needed"
                )
                tool_results.append({"tool": name, "result": _blocked(
                    "Blocked — use 'show' for representations, 'select' for highlights.")})
                continue

            # ── No "prepare first?" question the user never raised ──────────
            # On the PC's CUDA build qwen2.5:14b answered "write Amber input
            # files for a 50 ns run" (1CRN loaded) with ask_user("current
            # structure or prepare first?") and stopped (eval
            # jobs-setup-is-not-run). The setup tools run on an unprepared
            # copy and say so in their result; rule 0e2 prepares first only
            # when the user asked for it.
            if (name == "ask_user" and not ran
                    and re.search(r"\bprepar", json.dumps(args), re.I)
                    and re.search(r"\b(amber|gromacs|md|molecular dynamics|simulation|topology)\b",
                                  prompt_lower)
                    and not re.search(r"\bprepar|\bclean|\bfix\b|\bprotonat", prompt_lower)):
                _log("🚫 Blocked 'ask_user' — asked about preparing; the user only asked for setup")
                tool_results.append({"tool": name, "result": _blocked(
                    "Blocked — the user did not ask to prepare the structure and did not raise "
                    "it. Do not ask: call the setup tool on the loaded structure now. Its "
                    "result notes when a prepared copy would be better; mention that in the "
                    "reply.")})
                continue

            # ── No analysis of a job that is only held (S13) ────────────────
            # qwen called analyze_trajectory in the same turn as the held
            # run_simulation (eval jobs-md-asks-first): there is no trajectory
            # until the user says yes and the job ends; the [job finished]
            # request analyzes it then.
            if name == "analyze_trajectory" and any(h[0] in JOB_TOOLS for h in holds):
                _log("🚫 Blocked 'analyze_trajectory' — its job is waiting for the user's Yes / No")
                tool_results.append({"tool": name, "result": _blocked(
                    "Blocked — the simulation has not run: it is waiting for the user's "
                    "confirmation, so there is no trajectory yet. It will be analyzed when "
                    "the job finishes; do not call analyze_trajectory now.")})
                continue

            # ── Confirm before writing (S9) ─────────────────────────────────
            if name in declined_tools:
                _log(f"🚫 Blocked '{name}' — the user said no")
                tool_results.append({"tool": name, "result": _blocked(
                    f"Blocked — the user declined {name}; nothing was written. Do not call "
                    "it again: answer the rest of the request without it.")})
                continue
            reason = "" if name in confirmed_tools else _confirm_reason(name, args, confirm_text)
            if reason:
                _log(f"⏸ Held '{name}' for the user's Yes / No — {reason}")
                holds.append((name, dict(args), reason))
                tool_results.append({"tool": name, "result": ToolResult(
                    "Held — waiting for the user's confirmation; nothing was written yet.",
                    True, {"status": "held", "reason": reason})})
                continue

            # The load/search gate (LOAD_TOOLS + a regex classifier for
            # "does this ambiguous verb mean load or analyze") was retired
            # (P5 in todo.txt): the system prompt's rule 0a1 (STAY ON THE
            # WORKING CONTEXT) already states this directly, and
            # qwen2.5:7b followed it without the regex backing it up —
            # verified across "find residues 1-500", "get the contacts",
            # "show me the binding site", "look up the salt bridges",
            # "search for hydrogen bonds" (none re-fetched the loaded
            # structure) and "load PDB 4HHB" (still loaded correctly).

            # ── Gate: Foldseek online upload / database download ───────────
            if name == "find_structural_neighbors":
                entry_now = active_structure()
                if foldseek_online_requested and entry_now:
                    state.setdefault("foldseek_online_ok", set()).add(entry_now["path"])
                    args["where"] = "online"
                elif (args.get("where") == "online" and entry_now and entry_now["path"]
                      not in state.get("foldseek_online_ok", set())):
                    _log("🚫 Blocked online Foldseek — user did not agree to upload")
                    tool_results.append({"tool": name, "result": _blocked(
                        "Blocked — the user has not agreed to upload this structure. "
                        "Ask them: search online, or download the local database?")})
                    continue
            if name == "download_foldseek_database" and not foldseek_download_requested:
                _log("🚫 Blocked Foldseek database download — not requested")
                tool_results.append({"tool": name, "result": _blocked(
                    "Blocked — the user did not ask to download the database. Ask them first.")})
                continue

            # ── S15: run_recipe for a recipe that is already the plan ───────
            # qwen2.5:14b called it anyway, a model round trip for nothing.
            if name == "run_recipe" and plan and plan.get("recipes"):
                asked = str(args.get("name") or "")
                hit = rcp.match(asked) if asked else None
                if not asked or rcp.slug(asked) in plan["recipes"] or (
                        hit and hit[0]["name"] in plan["recipes"]):
                    _log(f"⏭ Skipped run_recipe — {plan['recipes']} is already the plan")
                    tool_results.append({"tool": name, "result": _skipped(
                        "Skipped — that recipe is already this request's plan. Call the "
                        "next open step's tool now.")})
                    continue

            # ── Plan: dependencies (S6) ─────────────────────────────────────
            # A step that needs an earlier step's result waits until that step
            # is done: in one batch the model highlighted 'heme_neighbors'
            # right after the select_within that failed to make it. Deferring
            # also when the dependency finished in the same batch serialised
            # every step (the planner chains them) and doubled latency, so a
            # blind guess there (setup_amber on '_PREP1CRN') is left to fail
            # and get its retry instead.
            step = _plan_step_for(plan, name) if plan else None
            # S20: the draft pins a UniProt lookup to the file's DBREF only if
            # the file was loaded at draft time. From a fresh session the load
            # is step 1 of the same phase, so 1UBQ's protein_function('ubiquitin')
            # asked which human protein was meant. Pinned here, once loaded.
            if (step and plan.get("research") and name in _UNIPROT_STEP_TOOLS
                    and not step.get("args_force")):
                acc = _research_accession()
                if acc:
                    step["recipe"], step["args"], step["args_force"] = "research", {"name": acc}, True
            # S20 T2/D2: "which mutations destabilize it" is a scan over the
            # positions the step it depends on produced, not the one position
            # the drafter happened to name. Pinned here because those positions
            # exist only once that step has run, inside this same phase.
            if (step and plan.get("research") and name == "compute_ddg"
                    and not step.get("args_force")):
                scan = _research_scan_args(step, args)
                if scan:
                    step["recipe"], step["args"], step["args_force"] = "research", scan, True
            if step and step.get("recipe") and step.get("args"):
                # S15: a recipe step's arg hints come from the user's words and
                # the file; one the model left out is filled in (qwen2.5:14b
                # dropped chain 'B' from "B/H92A" and scored chain A).
                # A generic "the ligand" is replaced too: sent in the same turn
                # as the load, it was the old hint, before the file named BEN.
                # S20: a research step's hint is pinned from the scene, not
                # from words, so it wins over the model's own argument.
                filled = {k: v for k, v in step["args"].items()
                          if step.get("args_force") or k not in args or args[k] in ("", None)
                          or (_GENERIC_LIGAND.fullmatch(str(args[k]).strip())
                              and not _GENERIC_LIGAND.fullmatch(str(v).strip()))}
                filled = {k: v for k, v in filled.items() if args.get(k) != v}
                # ...but never over a value the user wrote: after "which of the
                # entries P62988 was split into?" the answer P0CG47 must stand.
                # Accession-shaped only: the goal itself says "ubiquitin", and a
                # name like that is exactly what the pin is there to replace.
                if step.get("args_force"):
                    filled = {k: v for k, v in filled.items()
                              if not (_UNIPROT_ACC.fullmatch(str(args.get(k) or "").strip())
                                      and str(args[k]).strip().upper() in user_prompt.upper())}
                if filled:
                    args.update(filled)
                    _log(f"📜 Filled {name} args from recipe step {step['n']}: {filled}")
            if step:
                late = [d for d in plan["steps"] if d["n"] in step["deps"] and d["tool"]
                        and d["status"] != "done"]
                if late and pending:
                    # The dependency may be waiting in the parallel group (S12).
                    _flush_parallel()
                    late = [d for d in late if d["status"] != "done"]
                if late:
                    d = late[0]
                    _log(f"⏸ Deferred '{name}' — plan step {step['n']} needs step {d['n']}, "
                         f"which is {d['status']}")
                    tool_results.append({"tool": name, "result": _skipped(
                        f"Deferred — step {step['n']} needs step {d['n']}'s result, and step "
                        f"{d['n']} is {d['status']}. Do step {d['n']} first, then call this "
                        "again with arguments taken from its result.", ok=False)})
                    continue

            # ── Dedup: exact same call ──────────────────────────────────────
            sig = f"{name}:{json.dumps(args, sort_keys=True)}"
            # D10: this call ran before the step it serves could count it — the
            # step was skipped, its dependency having failed — and the
            # dependency is done now. Skipped as a duplicate, the step stayed
            # open for good and the steps behind it were deferred for good. Run
            # again, not ticked from the earlier result: that one was made
            # without the dependency's.
            rerun = bool(step and sig in early_sigs)
            if rerun:
                early_sigs.discard(sig)
                _log(f"↻ Running {name} again — plan step {step['n']} was skipped "
                     "when it first ran and is open now")
            if sig in called_sigs and not rerun:
                _log(f"⏭ Skipped duplicate: {name}")
                # Worded as a failure when the first one failed: a bare
                # "Already called" let qwen2.5:14b report an ONIOM setup that
                # never ran as "completed successfully" (S3 eval).
                prior = failed_sigs.get(sig)
                tool_results.append({"tool": name, "result": (
                    _skipped(f"Skipped — this exact call already failed and nothing has "
                             f"changed since: {prior[:150]}", ok=False)
                    if prior else _skipped("Already called — skipped."))})
                continue

            # ── Dedup: ball+stick show for an already-selected NGL string ───
            if name == "show" and args.get("rep_type", "") == "ball+stick" and not rerun:
                ngl_candidate = resolve_selection(args.get("selection", ""))
                if ngl_candidate in selected_ngl_strs:
                    _log(f"⏭ Skipped 'show ball+stick' — already highlighted")
                    tool_results.append({"tool": name, "result": _skipped(
                        "Already highlighted by select — skipped.")})
                    continue

            # ── Dedup: select for an already-selected NGL string ────────────
            if name == "select" and not rerun:
                ngl_candidate = resolve_selection(args.get("expression", ""))
                if ngl_candidate in selected_ngl_strs:
                    _log(f"⏭ Skipped duplicate select — '{ngl_candidate}' already selected")
                    tool_results.append({"tool": name, "result": _skipped(
                        "Already selected — skipped.")})
                    continue

            called_sigs.add(sig)

            if name in PARALLEL_TOOLS and PARALLEL_MAX > 1:
                tool_results.append(None)            # filled by _flush_parallel
                pending.append((len(tool_results) - 1, name, dict(args), sig))
                continue
            if not isinstance(status, LiveStatus):        # S21: the step names itself
                _progress(status, f"Running {name.replace('_', ' ')}…")
            step = _step_start(status, name, args)
            t0 = time.monotonic()
            result = _dispatch_tool(name, args)
            _finish_call(None, name, args, sig, result, (time.monotonic() - t0) * 1000, step)
        _flush_parallel()

        # Every call above filled exactly one result, in call order.
        for tc, r in zip(tool_calls, tool_results):
            res = r["result"]
            _trace({"turn": turn, "tool": r["tool"],
                    "args": r.get("args", _tc_args(tc)),
                    "status": "ran" if "ms" in r else res.data.get("status", "skipped"),
                    "ok": res.ok,
                    "failed": "ms" in r and not res.ok,
                    "result": res.summary[:800], "ms": r.get("ms"),
                    "parallel": r.get("parallel", 1) if "ms" in r else None,
                    "data": json.loads(json.dumps(res.data, default=str)) if "ms" in r else {},
                    "files": res.files, "next_hints": res.next_hints,
                    "recovery": (json.loads(json.dumps(r["recovery"], default=str))
                                 if r.get("recovery") else None)})

        # S9: held writes become one Yes / No card for the whole batch.
        if holds and not state.get("clarify"):
            question, options = _confirm_question(holds)
            ask_clarification(question, options)
            state.write_hold = {"tools": sorted({h[0] for h in holds}),
                                           "request": state.current_request}
            if isinstance(status, LiveStatus):           # S21
                status.held([h[0] for h in holds])
            elif status is not None:
                status.write("⏸ " + ", ".join(h[0].replace("_", " ") for h in holds)
                             + " — waiting for your Yes / No")

        # A question for the user (ask_user, or a tool that found the request
        # ambiguous) ends the request here: the answer decides what runs next,
        # so letting the model continue would only mean a guess.
        if state.get("clarify"):
            _log(f"❔ Asking the user: {clarification_text()}")
            _progress(status, "Need a choice from you before going on.")
            # S6: the answer resumes this plan, and what already ran is reported
            # now — a question at step 6 used to drop steps 1-5's results.
            if plan and any(s["status"] == "done" for s in plan["steps"]):
                state.plan_paused = plan
                return (f"{clarification_text()}\n\nSo far:\n{_render_plan(plan)}")
            return clarification_text()

        # S18: a specialist whose steps all finished returns now. The model's
        # own wrap-up only restated the results, which the coordinator reads
        # anyway — one model call per specialist for nothing. Code reports
        # each step's tool and first summary line instead.
        if (role and plan and plan["steps"]
                and all(s["status"] in ("done", "skipped") for s in plan["steps"])):
            lines = []
            for s in plan["steps"]:
                got = [r for n, r in ran if n == s["tool"]] or [None]
                gist = got[-1].summary.splitlines()[0][:200] if got[-1] is not None else ""
                lines.append(f"step {s['n']} {s['status']}"
                             + (f" ({s['tool']}): {gist}" if gist else ""))
            _log(f"👥 {role} specialist done, no wrap-up call: " + " | ".join(lines))
            return "\n".join(lines)

        results_text = "\n".join(f"[{r['tool']}]: {_for_model(r['result'])}"
                                  for r in tool_results)

        # Append tool results to the conversation. The system message is left
        # alone; the refreshed scene rides along with the results instead.
        messages.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": tool_calls})

        # After tool execution, strongly prefer summarization over additional tool calls.
        follow_up = (
            "Representation updated. Reply with one sentence confirming what changed. "
            "Do not call any more tools."
            if show_rep_fired else
            "Tool execution is complete. "
            "If the user's request has been satisfied, reply only with a short plain-text summary. "
            "Do not call additional tools. "
            "Only call another tool if the previous result explicitly reports missing information "
            "that prevents completion."
        )
        # Say which calls failed, in so many words. Left implicit, the model
        # read "could not make sense of '30'" and told the user the residues
        # were highlighted.
        if plan:
            follow_up = _plan_follow_up(plan)
        failed = [r for r in tool_results if not r["result"].ok]
        if failed:
            follow_up = (
                "These calls FAILED and changed nothing: "
                + "; ".join(f"{r['tool']} ({r['result'].summary[:120]})" for r in failed)
                + ". Never say they worked — and a failed call found nothing either way, "
                "so never report its absence of results as a finding ('no salt bridges "
                "were found'). Retry once with corrected arguments if the "
                "error shows how, otherwise tell the user plainly what failed and why. "
                # S8: the P13 pattern — two failed guesses, then an invented
                # answer. A second standing failure ends the guessing.
                + "".join(f"{t} has now failed {n} times in this request — do not call it "
                          "again with another guess; tell the user what failed and what "
                          "the error says is present instead. "
                          for t, n in fail_count.items() if n >= 2
                          and any(r["tool"] == t for r in failed))
                + ("" if show_rep_fired and not plan else follow_up))
        messages.append({
            "role": "user",
            "content": f"Tool results:\n{results_text}\n\n{_state_block()}\n\n{follow_up}"
        })

    _log("⚠️ Max turns reached", logging.WARNING)
    _progress(status, "Stopping — reached the step limit for this request.")
    if role:
        return "Done: " + "; ".join(summary_parts)
    return "Done: " + "; ".join(summary_parts) + _plan_footer()


def _finish_reply(reply: str, final_text: str, ran: list, plan: dict | None,
                  plan_footer) -> str:
    """
    The tool-owned footers every final reply carries (P9-P13, S13-S14): the
    ESM / inferred-function / AlphaFold-DB caveats, fpocket's report, the
    salt-bridge count, the redock verdict and the tleap line, then the plan
    checklist (`plan_footer()`). Shared by the single agent and the S18
    coordinator, so a reply reads the same whichever wrote it.
    """
    def _ran(name: str) -> list:
        return [r for n, r in ran if n == name]

    # P10: the 7B model paraphrases the ESM result without its caveats
    # and has called it "a significant decrease in stability" — so the
    # standard caveat rides on every reply that used the prediction.
    if any(r.ok and r.data.get("model_prediction")
           for r in _ran("predict_mutation_effect")):
        reply += ("\n\n_ESM-2 model prediction from sequence statistics "
                  "(zero-shot masked-marginal score) — not an experimental "
                  "measurement and not a stability (ΔΔG) estimate._")
    # P13: same paraphrase risk for a function inferred from family
    # and domain matches — it must never read as the known function.
    pf = [r.data for r in _ran("protein_function") if r.ok]
    if any(d.get("inferred") for d in pf):
        basis = "sequence-family, domain and electronic GO matches"
        if any(d.get("structural_neighbours") for d in pf):
            basis += ", or from structurally similar proteins (Foldseek)"
        reply += ("\n\n_UniProt has no curated function for this protein. Any role "
                  f"above marked as inferred comes from {basis} — a low-confidence "
                  "computational guess, not an established function._")
    elif any(d.get("automatic") for d in pf):
        reply += ("\n\n_This function text is UniProt's automatic (rule-based) "
                  "annotation for an unreviewed entry, not curator-reviewed._")
    # P9 follow-up: qwen2.5:7b called AlphaFold DB hits "known
    # structures" and dropped that no PDB entry matched — so the
    # provenance rides on every reply that used them.
    afdb = [r.data for n in ("find_structural_neighbors", "describe_fold")
            for r in _ran(n) if "afdb_neighbours" in r.data]
    if afdb:
        no_pdb = any(d.get("no_pdb_match") for d in afdb)
        reply += ("\n\n_" + ("No experimental (PDB) structure matched confidently. "
                             if no_pdb else "")
                  + "The AlphaFold DB neighbours are predicted models of reviewed "
                  "UniProt entries, not experimental structures, and have no "
                  "CATH/SCOP fold classification._")
    question = state.pop("foldseek_question", None)
    if question and any(r.data.get("needs_user_choice") for _, r in ran):
        reply = f"{reply}\n\n{question}"
    # P12: qwen2.5:7b paraphrased find_pockets' report into wrong
    # counts ("four druggable", listing three), wrong chains and
    # "occupied by hemoglobin subunits" for heme. A pocket-only
    # request gets the report itself; anything more keeps the
    # model's reply with the report's SUMMARY line attached verbatim.
    pocket_reports = [r for r in _ran("find_pockets") if r.ok]
    if pocket_reports:
        # A failed call that led to find_pockets (find_contacts on
        # 'pocket 30') still leaves a pocket-only answer.
        if all(n == "find_pockets" for n, r in ran if r.ok):
            return pocket_reports[-1].summary + plan_footer()
        if pocket_reports[-1].data.get("summary"):
            reply += f"\n\n_fpocket: {pocket_reports[-1].data['summary']}_"
    # Same for salt bridges: the model miscounted pairs and called
    # same-chain pairs inter-chain, so the tool's own count rides along.
    sb = [r.data for r in _ran("detect_salt_bridges") if r.ok and r.data.get("summary")]
    if sb:
        reply += f"\n\n_Salt-bridge detector: {sb[-1]['summary']}_"
        # Short pair lists ride along too — asked to "list the salt
        # bridges between chains", the model repeated the count only.
        for label, key in (("Within one chain", "within"), ("Between chains", "between")):
            if 0 < len(sb[-1][key]) <= 12:
                reply += f"\n_{label}: {', '.join(sb[-1][key])}._"
    # S14: the one number a redock exists to produce. Asked whether
    # docking reproduced the crystal pose of 3PTB's benzamidine, the
    # model reported the Vina score and dropped the 0.27 Å RMSD
    # entirely (the critic caught it as unanswered). The tool's own
    # verdict rides along verbatim, as fpocket's does.
    docked = [r.data for r in _ran("dock_ligand")
              if r.ok and r.data.get("redock_verdict")]
    if docked and docked[-1]["redock_verdict"] not in reply:
        reply += f"\n\n_Vina: {docked[-1]['redock_verdict']}_"
    # S14: an ESMFold model's confidence. In a 5-step multihard plan the
    # coordinator said "colored by B-factor to represent confidence" and
    # dropped the mean pLDDT and pTM the tool returned (eval
    # hard-fold-sequence-pocket-lit, two runs) — so they ride along.
    folded = [r.data for r in _ran("predict_structure")
              if r.ok and r.data.get("summary")]
    if folded:
        d = folded[-1]
        low = d.get("low_confidence_ranges") or []
        line = f"ESMFold prediction, not an experimental structure: {d['summary']}"
        if low:
            shown = ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in low[:10])
            line += (f"; below pLDDT 70: residues {shown}"
                     + (f" and {len(low) - 10} more range(s)" if len(low) > 10 else ""))
        else:
            line += "; every residue at or above pLDDT 70"
        reply += f"\n\n_{line}._"
    # Same for an Amber build: force field, charge and disulfide count.
    amber = [r.data for r in _ran("setup_amber") if r.ok and r.data.get("summary")]
    if amber and amber[-1]["summary"] not in reply:
        reply += f"\n\n_tleap: {amber[-1]['summary']}_"
    if (plan and "?" in final_text
            and any(s["status"] != "done" and s["tool"] for s in plan["steps"])):
        state.plan_paused = {**plan, "asked_in_text": True}
    return reply + plan_footer()


__all__ = [n for n in list(globals()) if not n.startswith("__")]
