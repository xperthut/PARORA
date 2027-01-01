# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-14
# =============================================================================
"""
PARORA agent — S20 goal-level research mode.

Part of the shared agent core (S16). Every module of parora_agent shares one
namespace: it star-imports the module before it (so module-level code sees
what was defined earlier, as in the single file this came from), and
parora_agent.core links all names into every module once all are imported,
so functions may call anything defined later. Import the agent through
parora_agent.core, never a single module.

S6 plans a request's steps; S20 plans an *investigation*. The user gives a
goal ("characterise how erlotinib binds 1M17 and which mutations could cause
resistance"), not steps. One drafting call turns that goal into a research
plan — the questions it answers, phases of steps, the files it will produce,
and a time budget from the real cost of each step (md_run.estimate for a job,
measured seconds for FoldX, fpocket, Foldseek) — which the user approves ONCE.
The run then works through the phases on the S18 specialists (so every gate,
recovery, confirm, plan tick and S7 critic still applies), pausing only at
real decision points: a question a tool asks, a failed phase, or the budget
overrun. The reply is a report with a finding per question, the evidence (the
tool call and its numbers) under each, and the limits of that evidence.

Nothing here adds a tool schema, a system-prompt rule or a RAG example, so a
non-research request's model input stays byte-identical to pre-S20 — the S17
precedent: whole-message phrases are matched by regex, without the model.
PARORA_RESEARCH=0 turns the mode off; PARORA_RESEARCH_BUDGET sets the default
budget in minutes.
"""

from parora_agent.persist import *  # noqa: F401,F403


RESEARCH_ON = os.getenv("PARORA_RESEARCH", "1").strip().lower() not in (
    "0", "false", "off", "no")
RESEARCH_MAX_STEPS = int(os.getenv("PARORA_RESEARCH_STEPS", "14"))
RESEARCH_MAX_QUESTIONS = 5
# Minutes of this machine the plan may spend before it comes back to ask.
RESEARCH_BUDGET_MIN = float(os.getenv("PARORA_RESEARCH_BUDGET", "45") or 45)
# What a step costs when nothing better is known (seconds), by tool.
_STEP_SECONDS = {
    "find_pockets": 60, "find_structural_neighbors": 90, "describe_fold": 60,
    "score_conservation": 60, "predict_mutation_effect": 45, "compute_ddg": 180,
    "predict_structure": 300, "dock_ligand": 240, "search_literature": 20,
    "prepare_structure": 20, "setup_amber": 60, "setup_gromacs": 30,
    "parameterize_ligand": 60, "render_image": 30, "run_simulation": 1800,
    "analyze_trajectory": 60, "build_membrane": 900, "orient_membrane": 120,
}
_STEP_SECONDS_DEFAULT = 10

# Steps whose only argument is a protein the drafter names in words. With a
# structure open, the file's own accession is the right value — a name is what
# made UniProt ask (see _research_accession).
_UNIPROT_STEP_TOOLS = {"protein_function", "protein_structures", "find_protein"}
# UniProt's accession format (uniprot.org/help/accession_numbers).
_UNIPROT_ACC = re.compile(r"[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}",
                          re.I)


def _research_accession() -> str:
    """
    The UniProt accession of the open structure, from its DBREF records.

    Only when the scene agrees on one: several structures, or several
    accessions in the file, and a lookup by name is the honest step (the
    specialist, or resolve_protein, asks).
    """
    return open_structure_accession()   # the same helper the lookup tools use


# ── Is this a research goal? ─────────────────────────────────────────────────
# Deliberately narrow (checked against evals/prompts.jsonl and
# rag_examples.json): an explicit "research mode" / "research plan", or a
# goal verb opening a request that asks for several things and spells out no
# tool steps. A request that names a recipe stays a recipe, and a plain
# multi-clause instruction ("load X, strip water, ...") stays an S6 plan.

_RESEARCH_EXPLICIT = re.compile(
    r"^\s*(?:please\s+)?(?:do\s+|run\s+|start\s+|make\s+)?(?:a\s+)?research\s+"
    r"(?:mode|plan|project|study)\b", re.I)
_RESEARCH_VERB = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+|i(?:'d| would) like you to\s+)?"
    r"(?:characteri[sz]e|investigate|work out|study|assess|evaluate|"
    r"research)\b", re.I)
# A goal asks about mechanism or consequence; it does not name the operations.
_RESEARCH_GOALY = re.compile(
    r"\b(how|why|which|whether|what)\b|\bmechanism\b|\bresistance\b|\bdrugg|"
    r"\bbinds?\b|\bbinding\b|\bselectivit|\bfunction\b|\bstabilit|\btolerat", re.I)
# What a clause BEYOND the recipe's own phrase asks (see _recipe_is_the_request).
# Narrower than _RESEARCH_GOALY, which matches the domain words a recipe's own
# clause is full of ("binding", "function"): a question word, or one of the
# three comparisons _RESEARCH_CANNOT refuses.
_RESEARCH_BEYOND_RECIPE = re.compile(
    r"\b(how|why|which|whether|what)\b|\bresistan|\bselectiv|\baffinit|"
    r"\boff-?target", re.I)


def _recipe_is_the_request(prompt: str) -> bool:
    """
    True when a named recipe (S15) IS the request, so the research mode must
    leave it alone.

    A recipe named in the prompt keeps the request a recipe — but a goal may
    OPEN with a recipe-shaped clause. "Characterize the binding site of 1M17
    AND how selective this site is against other kinases" matched
    binding_site_report on its first 29 characters, and the veto on any
    recipe match took the whole goal out of the research mode: the ordinary
    loop then answered the selectivity half from that one structure's
    pockets, with no plan, no record and no refusal (D6). The recipe is the
    request only when no clause outside the phrase that named it asks
    something of its own.
    """
    if rcp.is_save_request(prompt):
        return True
    hit = rcp.match(prompt)
    if not hit:
        return False
    start, end = hit[1]
    rest = prompt[:start] + " " + prompt[end:]
    for clause in _PLAN_SPLIT.split(rest.lower()):
        # A worded step is the recipe's own request continuing ("run the
        # binding site report, then measure ..."), not a second question.
        if (clause.strip() and _RESEARCH_BEYOND_RECIPE.search(clause)
                and not _PLAN_VERB.search(clause)):
            return False
    return True


def _research_wanted(prompt: str) -> bool:
    """True when the message is a goal for the research mode, not a request."""
    if not RESEARCH_ON or not prompt.strip() or prompt.startswith("[job finished]"):
        return False
    if state.get("clarify") or state.get("plan_paused"):
        return False
    if _RESEARCH_EXPLICIT.search(prompt):
        return True
    if _recipe_is_the_request(prompt):
        return False
    if not _RESEARCH_VERB.search(prompt):
        return False
    # A goal, not a worded step list: at least two things asked and no
    # explicit operation sequence ("... then colour it blue").
    if not _RESEARCH_GOALY.search(prompt):
        return False
    clauses = [c for c in _PLAN_SPLIT.split(prompt.lower()) if c.strip()]
    worded_steps = sum(1 for c in clauses if _PLAN_VERB.search(c))
    return len(prompt.split()) >= 8 and worded_steps <= 1


# ── Drafting the plan ────────────────────────────────────────────────────────

_RESEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "questions": {"type": "array", "items": {"type": "string"}},
        "phases": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "steps": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"goal": {"type": "string"}, "tool": {"type": "string"},
                                   "question": {"type": "integer"},
                                   "optional": {"type": "boolean"},
                                   "depends_on": {"type": "array",
                                                  "items": {"type": "integer"}}},
                    "required": ["goal", "tool"]}},
            },
            "required": ["name", "steps"]}},
    },
    "required": ["questions", "phases"],
}


def _research_rows() -> list:
    """(backend label, the tools it powers, is it here) for this machine."""
    return [
        ("fpocket", {"find_pockets"}, bool(pkt.fpocket_available())),
        ("Foldseek", {"find_structural_neighbors", "describe_fold"},
         bool(fsk.find_foldseek())),
        ("ESM-2", {"predict_mutation_effect"}, bool(esm.esm_available())),
        ("MMseqs2 + Swiss-Prot", {"score_conservation"}, bool(cons.available())),
        ("AutoDock Vina", {"dock_ligand"}, bool(dk.available())),
        ("ESMFold", {"predict_structure"}, bool(ef.available())),
        ("FoldX/Rosetta ΔΔG", {"compute_ddg"}, bool(ddg.available())),
        ("AmberTools", {"prepare_structure", "setup_amber", "setup_qm", "setup_oniom",
                        "parameterize_ligand", "build_membrane"}, bool(sim.available())),
        ("OpenMM", {"run_simulation", "analyze_trajectory"}, not md_run.available()),
        ("PyMOL", {"render_image"}, bool(PYMOL_AVAILABLE)),
        ("Europe PMC", {"search_literature"}, True),
    ]


def _research_backends() -> str:
    """Which optional backends this machine has, for the drafter."""
    rows = [(f"{label} ({', '.join(sorted(tools))})", ok) for label, tools, ok in _research_rows()]
    have = [n for n, ok in rows if ok]
    missing = [n for n, ok in rows if not ok]
    return ("Available here: " + (", ".join(have) or "none")
            + ".\nNOT installed here — never plan a step that needs one: "
            + (", ".join(missing) or "none") + ".")


def _research_unavailable() -> set:
    """
    Tools no backend here can run. The drafter is told not to plan them and
    still does — it planned find_pockets and dock_ligand on a machine with
    neither, and the two failures took the whole erlotinib plan down with
    them. Dropped in code instead (_research_drop).
    """
    return {t for _, tools, ok in _research_rows() if not ok for t in tools}


def _research_drop(phases: list, drop) -> list:
    """
    Take the given steps out of the plan and renumber what is left.

    A dropped step must leave no trace: a dependent that still named it was
    reported as "needs step 3, which skipped" and never ran, so one missing
    backend silenced every later phase. Returns the new flat step list.
    """
    gone = {s["n"] for ph in phases for s in ph["steps"] if drop(s)}
    if not gone:
        return [s for ph in phases for s in ph["steps"]]
    for ph in phases:
        ph["steps"] = [s for s in ph["steps"] if s["n"] not in gone]
    phases[:] = [ph for ph in phases if ph["steps"]]
    flat = [s for ph in phases for s in ph["steps"]]
    renum = {s["n"]: i for i, s in enumerate(flat, 1)}
    for s in flat:
        s["deps"] = sorted({renum[d] for d in s["deps"] if d in renum})
    for s in flat:
        s["n"] = renum[s["n"]]
    return flat


# Tools that need a position or a named mutation, and the tools that can name
# one from the structure. Asked which core mutations destabilize 2LZM, the
# drafter planned predict_mutation_effect first and as its own phase; with no
# position in the goal the step ran as residue='core', failed, and took the
# phase (and the run) down with it. Nothing here identifies "the core" on its
# own — conservation grades, contacts and pockets are what name positions —
# so such a step is moved after one of those and made to depend on it.
#
# T1/D1: find_buried_residues now identifies the core by burial, and leads the
# source list — it is the only one of these that answers "which positions are
# in the core", and a core goal that plans nothing of the kind has a burial
# step inserted in code (_research_core_step).
_POSITION_TOOLS = {"predict_mutation_effect", "compute_ddg"}
_POSITION_SOURCES = ("find_buried_residues", "score_conservation", "find_contacts",
                     "find_interactions", "nearby_residues", "find_pockets",
                     "bfactor_summary", "list_residues", "describe_structure")

# A goal (or a step) that says "the core" and means buried positions. "core"
# also names a protein domain in words the goal may use ("the core domain"),
# which is a region, not a burial question — excluded.
_CORE_WORD = re.compile(r"\bcore\b(?!\s+(?:domain|promoter|particle|complex|histone))|"
                        r"\bburied\b|\bburial\b|\binterior\b|\bdeeply packed\b", re.I)


def _research_burial(phases: list, goal: str) -> list:
    """
    Make a "core" goal measure burial (T1/D1).

    Two edits, both in code because the drafter gets it wrong every run: a
    step whose own goal says "the core" but whose tool reads contacts or lists
    residues is retooled to find_buried_residues (2LZM ran
    find_contacts(target='core'), which failed and asked the user which
    residues the core is), and a core goal with a position-needing step but no
    burial step at all has one inserted before it. Returns the flat step list.
    """
    flat = [s for ph in phases for s in ph["steps"]]
    if not _CORE_WORD.search(goal) and not any(_CORE_WORD.search(s["goal"]) for s in flat):
        return flat
    for s in flat:
        if (s["tool"] in _BURIAL_MISTAKES and _CORE_WORD.search(s["goal"])
                and not re.search(r"\d", re.sub(r"\b\d[A-Za-z0-9]{3}\b", " ", s["goal"]))):
            _log(f"🔬 Step {s['n']} names the core: {s['tool']} → find_buried_residues")
            s["tool"] = "find_buried_residues"
            s.pop("args", None)
            s.pop("args_force", None)
    if any(s["tool"] == "find_buried_residues" for s in flat):
        return flat
    need = next((s for s in flat if s["tool"] in _POSITION_TOOLS), None)
    if need is None:
        return flat
    step = {"n": max(s["n"] for s in flat) + 1,
            "goal": "Identify the buried (core) positions by solvent accessibility",
            "tool": "find_buried_residues", "deps": [], "question": need["question"],
            "optional": False, "status": "pending", "note": ""}
    for ph in phases:
        if need in ph["steps"]:
            ph["steps"].insert(ph["steps"].index(need), step)
            break
    _log("🔬 Added a burial step — the goal asks about the core and nothing measured it")
    return [s for ph in phases for s in ph["steps"]]


# ── D4: the confidence of a prediction is the prediction's own number ────────
# Goal 5's third step, "assess the confidence of the fold prediction", was
# planned as `search_literature` and printed five unrelated papers (whole-slide
# imaging, brain charts) as the evidence under the confidence question, while
# mean pLDDT 61.0 and pTM 0.412 sat in step 1's own output. No tool here
# assesses a prediction's confidence: the predictor reports it, and T3 already
# prints that wording verbatim as the answer.
_CONFIDENCE_GOAL = re.compile(
    r"\bconfiden(?:ce|t)\b|\bplddt\b|\bptm\b|\breliab(?:le|ility)\b|\bmodel qualit|"
    r"\bhow (?:good|accurate|trustworthy)\b|\btrustworth", re.I)
_CONFIDENCE_SOURCE = {"predict_structure"}


def _research_confidence(phases: list, flat: list) -> list:
    """
    Neutralise a step that asks how confident a prediction is (D4).

    Only when the plan actually predicts a structure: then the answer is that
    step's own pLDDT and pTM, so this step runs no tool at all rather than
    searching Europe PMC for the words of the question. It keeps its question
    tag, so the question is still answered — from the prediction's evidence
    (_RESEARCH_TOPIC) in the predictor's own words (_VERBATIM_TOPIC).
    """
    if not any(s["tool"] in _CONFIDENCE_SOURCE for s in flat):
        return flat
    for s in flat:
        if (s["tool"] and s["tool"] not in _CONFIDENCE_SOURCE
                and _CONFIDENCE_GOAL.search(s["goal"])
                and not _RESEARCH_NUMBERS_OWN.search(s["goal"])):
            _log(f"🔬 Step {s['n']} asks the prediction's own confidence: dropped "
                 f"`{s['tool']}` — ESMFold reports pLDDT and pTM itself")
            s["tool"], s["status"] = "", "done"
            s["note"] = "answered by the prediction's own pLDDT and pTM"
            for key in ("args", "args_force", "recipe"):
                s.pop(key, None)
    return flat


# A confidence step that is really a different measurement ("check the
# confidence of the docking pose by redocking"): it names its own method, so it
# is not the prediction's self-reported number and stays as planned.
_RESEARCH_NUMBERS_OWN = re.compile(
    r"\bredock|\brmsd\b|\bexperimental\b|\bcompare with\b|\bvalidate against\b", re.I)


# Tools the drafter reaches for when it means "the core": each of them needs a
# position or a selection, so each of them fails on the word itself.
_BURIAL_MISTAKES = {"find_contacts", "nearby_residues", "detect_contacts", "select_within",
                    "find_interactions", "list_residues", "select", "find_pockets",
                    "bfactor_summary"}


def _research_order(phases: list) -> list:
    """Move a position-needing step after the step that names its positions."""
    flat = [s for ph in phases for s in ph["steps"]]
    for s in list(flat):
        # A PDB id is not a position: "… in the core of 2LZM" read as a goal
        # that names its own residue and the step stayed where it was.
        named = re.sub(r"\b\d[A-Za-z0-9]{3}\b", " ", s["goal"])
        if s["tool"] not in _POSITION_TOOLS or re.search(r"\d", named) or s["deps"]:
            continue
        src = next((o for src_tool in _POSITION_SOURCES for o in flat
                    if o["tool"] == src_tool), None)
        if src is None or src is s:
            continue
        for ph in phases:
            if s in ph["steps"]:
                ph["steps"].remove(s)
        for ph in phases:
            if src in ph["steps"]:
                ph["steps"].insert(ph["steps"].index(src) + 1, s)
                break
        s["_after"] = src
    phases[:] = [ph for ph in phases if ph["steps"]]
    flat = [s for ph in phases for s in ph["steps"]]
    renum = {s["n"]: i for i, s in enumerate(flat, 1)}
    for s in flat:
        deps = {renum[d] for d in s["deps"] if d in renum}
        after = s.pop("_after", None)
        if after is not None:
            deps.add(renum[after["n"]])
        s["deps"] = sorted(deps)
    for s in flat:
        s["n"] = renum[s["n"]]
    for s in flat:                       # a dependency can only point backwards
        s["deps"] = [d for d in s["deps"] if d < s["n"]]
    return flat


# ── T2/D2: a "which mutations" goal scans positions, not one ─────────────────
# Goal 2 evaluated exactly one mutation, E45A, because that is the position the
# plan drafter happened to name. A question about WHICH mutations destabilize a
# protein is a scan over the positions its dependency produced, capped by what
# is left of the run's budget — compute_ddg costs about three minutes a call.

_SCAN_GOAL = re.compile(
    r"\bwhich\s+(?:\w+\s+){0,3}(?:mutations?|substitutions?|residues?|positions?)\b|"
    r"\bwhat\s+(?:\w+\s+){0,3}mutations?\b|\bmutations?\s+(?:would|could|might|will)\b|"
    r"\bscan\b|\bmost destabili", re.I)


def _positions_of(fact: dict) -> list:
    """
    The positions a finished step named, as compute_ddg arguments.

    The burial step knows each position's wild-type residue, so its positions
    come out as whole mutations (L99A) — which compute_ddg then checks against
    the file, so a mis-read position fails instead of being computed for the
    wrong residue. Alanine, the convention for a stability scan; an alanine is
    scanned to glycine, because A→A is not a substitution.
    """
    data = fact.get("data") if isinstance(fact.get("data"), dict) else {}
    if fact.get("tool") == "find_buried_residues":
        return [f"{r['one']}{r['resseq']}{r.get('icode') or ''}"
                f"{'G' if r['one'] == 'A' else 'A'}"
                for r in (data.get("residues") or []) if r.get("core")]
    if fact.get("tool") == "score_conservation":
        out = []
        for r in (data.get("most_conserved") or []):
            m = re.search(r"\d+", str(r.get("residue") or ""))
            if m:
                out.append(m.group())
        return out
    # Contacts, pockets and residue lists: numbers are all they carry.
    text = " ".join(str(data.get(k) or "") for k in ("summary", "positions", "residues"))
    return list(dict.fromkeys(re.findall(r"(?<![\w.])(\d{1,4})(?![\w.])", text)))


def _research_scan_args(step: dict, args: dict) -> dict:
    """
    compute_ddg's arguments for a scan, or {} — read by loop.py at call time.

    At call time, not at draft time: the positions come from the step this one
    depends on, which has run by then — in this phase or an earlier one of the
    same plan ("name the core" is usually a survey phase). The cap is what the
    budget can still pay for, so a truncated scan is bounded by the run the
    user approved rather than by luck.
    """
    rec = state.get("research")
    if not rec or step.get("tool") != "compute_ddg":
        return {}
    if not (_SCAN_GOAL.search(rec.get("goal") or "")
            or any(_SCAN_GOAL.search(q) for q in rec.get("questions") or [])):
        return {}
    # Every phase of this run, not only this one: _research_phase gives each
    # phase its own request number, and the step that names the positions
    # ("which residues are the core") is normally a phase ahead of the ΔΔG
    # step that scans them. Facts from before the plan started are excluded.
    since = rec.get("request_no", 0)
    sources = [f for f in state.get("facts") or []
               if f.get("request", 0) >= since and f.get("tool") in _POSITION_SOURCES]
    eligible: list = []
    # How many positions were eligible, which is not how many the source listed:
    # find_buried_residues reports its most buried rows and counts the rest, and
    # "8 of 15" would hide the other 29 buried positions of 2LZM.
    total = 0
    for f in sources:
        eligible += [p for p in _positions_of(f) if p not in eligible]
        data = f.get("data") if isinstance(f.get("data"), dict) else {}
        total += int(data.get("buried") or 0)
    if len(eligible) < 2:
        return {}
    total = max(total, len(eligible))
    left = max(0.0, rec["budget_s"] - rec["spent_s"])
    affordable = int(left // _STEP_SECONDS["compute_ddg"])
    cap = max(1, min(DDG_SCAN_MAX, affordable or 1))
    use = eligible[:cap]
    step["scan"] = {"scanned": len(use), "eligible": total, "cap": cap,
                    "source": ", ".join(dict.fromkeys(f["tool"] for f in sources))}
    _log(f"🔬 ΔΔG scan: {len(use)} of {total} eligible position(s) "
         f"(cap {cap}) from {step['scan']['source']}")
    return {"residue": ", ".join(use),
            "mutant": "" if any(re.search(r"[A-Za-z]\d+[A-Za-z]", p) for p in use)
                      else (args.get("mutant") or "A")}


# A literature topic out of a step's goal: what to search, not how the plan
# reached it. "search literature about the function of 1UBQ based on its
# structural neighbors" is three Europe PMC queries' worth of plan talk and
# matched nothing in TITLE_ABS.
_LIT_TAIL = re.compile(r"\b(?:based on|according to|using|from|via|with respect to|"
                       r"to (?:confirm|verify|support))\b.*$", re.I)
_LIT_HEAD = re.compile(r"^\s*(?:search(?:\s+the)?|look\s+up|find|review|check|query)?\s*"
                       r"(?:the\s+)?(?:literature|papers?|publications?|references?|"
                       r"europe\s*pmc)?\s*(?:search|for|about|on|regarding)?\s*", re.I)
_LIT_NOISE = re.compile(r"\b(?:structural neighbou?rs?|the loaded structure|this structure|"
                        r"\d[A-Za-z0-9]{3})\b", re.I)


def _research_lit_topic(goal: str) -> str:
    """What a literature step should actually search, from its goal."""
    text = _LIT_NOISE.sub(" ", _LIT_HEAD.sub("", _LIT_TAIL.sub("", goal)))
    text = re.sub(r"\b(?:of|for|in|about|on|and|the|its|their)\b\s*$", "", text.strip(), flags=re.I)
    text = re.sub(r"^\s*(?:the|its|their|a|an)\b\s*", "", text.strip(), flags=re.I)
    return " ".join(text.split())[:80]


_Q_DISTANCE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:Å|A\b|angstroms?|ångströms?)", re.I)
_Q_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


def _scrub_question(text: str, known: set) -> str:
    """
    A question's invented numbers, worded away instead of left as "?". The
    step scrub (number gate) keeps "?" — a step's goal feeds the tool loop —
    but a question is read by the user: qwen2.5:14b asked "what are the
    residues within ? Å of erlotinib?" on a 4 Å cutoff it had invented.
    """
    text = _Q_DISTANCE.sub(
        lambda m: m.group() if m.group(1) in known else "the cutoff distance", text)
    text = _Q_NUMBER.sub(lambda m: m.group() if m.group() in known else "", text)
    return re.sub(r"\s{2,}", " ", text).strip()


# D5: a clause of the goal that the drafter did not turn into a question.
# "investigate how the ligand of 1M17 sits in its site AND WHAT ITS BINDING
# AFFINITY IS" was drafted as ONE question ("how does the ligand sit"), the
# affinity clause vanished, and the Vina score was printed under that one
# question — the exact misreading _RESEARCH_CANNOT exists to refuse, never
# reached because no question asked about affinity. The clauses are split as
# the S6 plan card already splits a request (_plan_wanted), and a clause the
# questions do not cover is added as a question of its own.
#
# Only a clause _RESEARCH_CANNOT names (affinity, resistance, selectivity) is
# added. A clause the tools here CAN answer is answered anyway by the steps
# the drafter did plan — it is the clause nothing that ran can answer that is
# silently passed off as answered, and only a question of its own carries the
# refusal. (A dropped answerable clause stays dropped: the question no step
# serves can only be reported as "no finding", which is the drop above.)
_CLAUSE_SPLIT = re.compile(r"[,;]|\band also\b|\bas well as\b|\band\b", re.I)
_CLAUSE_ASK = re.compile(r"\b(what|how|which|why|whether)\b", re.I)
# "what its binding affinity is" → "what is its binding affinity".
_CLAUSE_COPULA = re.compile(r"^(what|how|which|why)\s+(.+?)\s+(is|are|was|were)$", re.I)
# Words too common here to tell one question from another: a clause is a
# question the others are not by its OWN terms (affinity, selectivity), never
# by "residues" or "structure".
_CLAUSE_GENERIC = {
    "the", "a", "an", "its", "it", "their", "this", "that", "those", "these", "of", "in",
    "on", "for", "to", "with", "at", "by", "from", "and", "or", "is", "are", "was", "were",
    "be", "doe", "do", "did", "ha", "have", "can", "could", "would", "will", "much",
    "many", "more", "most", "any", "all", "some", "there", "here", "about", "over",
    "protein", "structure", "residue", "position", "site", "chain", "atom", "ligand",
    "molecule", "fold", "region", "model", "value", "run", "work", "one", "two", "short",
    "bind", "bound", "there",
}


def _clause_stems(text: str) -> set:
    """A clause's own terms, crudely stemmed — the drafter rewords a question
    it keeps ("how does the ligand sit" for "how the ligand sits"), and a
    plural or a tense is not a clause it dropped."""
    out = set()
    for w in re.findall(r"[A-Za-z0-9]+", text.lower()):
        w = re.sub(r"(?<=[a-z]{3})(?:ing|ed|es|s)$", "", w)
        if w not in _CLAUSE_GENERIC and len(w) > 2:
            out.add(w)
    return out


def _research_clause_questions(goal: str, questions: list) -> list:
    """Questions for the goal's unanswerable clauses that `questions` leaves
    unasked (D5)."""
    out: list = []
    asked = [_clause_stems(q) for q in questions]
    for clause in _CLAUSE_SPLIT.split(goal):
        clause = " ".join((clause or "").split()).strip(" .?!")
        ask = _CLAUSE_ASK.search(clause or "")
        if not ask or len(clause) < 8:
            continue
        tail = clause[ask.start():].strip()
        # Only what no tool here can answer, and only when no question already
        # asks it — the refusal is keyed on the question's own words.
        if not any(pattern.search(tail) for pattern, _, _ in _RESEARCH_CANNOT):
            continue
        stems = _clause_stems(tail)
        if not stems or any(stems <= q for q in asked):
            continue
        if any(pattern.search(q) for q in questions
               for pattern, _, _ in _RESEARCH_CANNOT if pattern.search(tail)):
            continue
        text = _CLAUSE_COPULA.sub(r"\1 \3 \2", tail)
        out.append(text[0].upper() + text[1:] + "?")
        asked.append(stems)
    return out


def _research_draft(goal: str, note: str = "") -> dict | None:
    """
    One JSON call: the goal as questions and phases of steps. The files it
    will produce are named by code (_research_outputs), never by the model —
    asked for `outputs`, qwen2.5:14b invented 1CRN_description.txt and
    1CRN_fold.txt, which no tool here writes.
    Returns the plan record, or None when the call failed or found no steps.
    """
    # D1: is this goal about the core? It decides whether the burial tool and
    # its rule are in this drafting prompt at all.
    core_goal = bool(_CORE_WORD.search(goal))
    system = (
        "You plan a protein-structure investigation before any tool runs. The user gives a "
        "GOAL, not steps. Return JSON {\"title\", \"questions\": [...], \"phases\": "
        "[{\"name\", \"steps\": [{\"goal\", \"tool\", \"question\", \"depends_on\", "
        "\"optional\"}]}]}. Rules: "
        f"at most {RESEARCH_MAX_QUESTIONS} questions, each one specific thing the goal needs "
        "answered, in the user's own words and numbers — invent no residue, chain, ligand or "
        "PDB id the goal and the Scene do not contain; "
        f"at most {RESEARCH_MAX_STEPS} steps in total, each the one tool from the list that "
        "answers part of a question, with `question` the 1-based index of the question it "
        "serves; group steps into phases that each end somewhere the user would want to see "
        "the result (load and survey, then analysis, then the expensive work); "
        "`depends_on` lists only the step numbers (1-based over the WHOLE plan, counting "
        "across phases) whose output this step uses; mark a step `optional` when the goal "
        "would still be answered without it; a step that needs a value the user has not "
        "given (a ligand charge) is still listed — its tool asks; "
        "each `goal` is the ACTION that step performs, in the user's words, never a restatement "
        "of the question (\"detect the interactions that hold the fold together\", not \"how is "
        "the fold held together?\"), and no two steps share a goal; "
        "a step whose tool needs a position or a named mutation (predict_mutation_effect, "
        "compute_ddg) must come AFTER, and depend on, a step that names those positions "
        "from the structure (score_conservation, find_contacts, find_pockets) unless the "
        "goal itself names them"
        # The burial tool and its rule reach the drafter only for a goal that
        # asks about the core (D1). Offered to every goal, qwen2.5:14b invented
        # a question of its own — "which residues are buried in 1CRN?" — on a
        # goal about what 1CRN is and how its fold is held together, and spent
        # a step of the plan answering it (research-goal-approve,
        # research-done-go-on). Every other goal's drafting prompt is therefore
        # byte-identical to before D1, as rule 5 asks.
        + (" — for \"the core\", \"buried\" or \"interior\" positions that step is "
           "`find_buried_residues`, which measures each residue's solvent accessibility; "
           "contacts, pockets and residue lists cannot read the word \"core\" and fail on it"
           if core_goal else
           # Byte-identical to the pre-D1 wording for every other goal.
           " — \"the core\" is not a position any tool here can read") + "; "
        "for how much a mutation changes fold stability use `compute_ddg` when it is "
        "available below, and `predict_mutation_effect` only as a sequence proxy; "
        # Not a rule about the confidence question: told to plan no step for it,
        # qwen2.5:14b dropped the QUESTION as well ("how confident is the model"
        # vanished from the card), and a question the user asked must still be
        # answered. The step is neutralised in code instead
        # (_research_confidence), which keeps the question and answers it from
        # the prediction's own pLDDT and pTM.
        "a question about drug resistance, selectivity or affinity is not answered by "
        "geometry or by a stability score — plan `search_literature` (and "
        "`score_conservation` where a position's tolerance matters) for it, or the run "
        "reports it unanswered; "
        "Plan only what the tools below can actually do here; never plan an experiment, a "
        "literature claim as fact, or a step whose backend is missing. A structure already "
        "in the Scene needs NO load step; when a load is needed, give the PDB id to "
        "`fetch_structure`, never a protein name to `load_protein`.")
    user = (f"{_state_block()}\n\nTools:\n{_tool_catalog(burial=core_goal)}\n\nBackends:\n"
            f"{_research_backends()}\n\nGoal: {goal}"
            + (f"\n\nThe user asked to change the previous draft: {note}" if note else ""))
    try:
        response = ollama_client.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            format=_RESEARCH_SCHEMA,
            options={**OLLAMA_OPTIONS, "temperature": 0},
            keep_alive=KEEP_ALIVE,
            think=THINK,
        )
        raw = json.loads(response.get("message", {}).get("content", "") or "{}")
    except Exception as e:                                  # noqa: BLE001
        _log(f"⚠️ Research planning failed ({e}) — handling as a normal request",
             logging.WARNING)
        return None
    questions = [str(q).strip()[:200] for q in (raw.get("questions") or []) if str(q).strip()]
    questions = questions[:RESEARCH_MAX_QUESTIONS]
    # Same guard as the S6 planner: a number the drafter invented must not
    # ride into the request as if the user had given it (number gate).
    known = set(re.findall(r"\d+", f"{goal}\n{_state_block()}"))
    # "3D" is a word, not a number the drafter invented: the scrub wrote
    # "Predict the ?D structure of the given sequence" onto the approval card.
    scrub = lambda s: re.sub(r"(?<![A-Za-z])([123])(?=D\b)|\d+",
                             lambda m: m.group() if m.group(1) or m.group() in known else "?", s)
    # A question is user-facing prose, not a tool argument: the bare "?" the
    # step scrub leaves read as a typo ("the residues within ? Å of erlotinib"),
    # so an invented number is worded away there instead.
    questions = [_scrub_question(q, known) for q in questions]
    phases, n = [], 0
    for ph in (raw.get("phases") or []):
        if not isinstance(ph, dict):
            continue
        steps = []
        for s in (ph.get("steps") or []):
            if n >= RESEARCH_MAX_STEPS:
                break
            if not isinstance(s, dict) or not str(s.get("goal", "")).strip():
                continue
            tool = _fix_step_tool(str(s["goal"]), str(s.get("tool") or "").strip(), goal)
            n += 1
            q = s.get("question")
            steps.append({
                "n": n,
                "goal": scrub(str(s["goal"]).strip())[:160],
                "tool": tool if tool in TOOL_DISPATCH else "",
                "deps": sorted({int(d) for d in (s.get("depends_on") or [])
                                if isinstance(d, (int, float)) and 0 < int(d) < n}),
                "question": int(q) if isinstance(q, (int, float))
                            and 1 <= int(q) <= len(questions) else 0,
                "optional": bool(s.get("optional")),
                "status": "pending",
                "note": "",
            })
        if steps:
            phases.append({"name": str(ph.get("name") or f"Phase {len(phases) + 1}")[:80],
                           "steps": steps})
    if not phases or n < 2:
        return None
    # A step no backend here can run, and asking the user as a planned step
    # (the drafter wrote `ask_user` as step 6 and its dependents waited on an
    # answer nobody was asked for): out of the plan, not failed inside it.
    missing = _research_unavailable()
    flat = _research_drop(phases, lambda s: s["tool"] in missing or s["tool"] == "ask_user")
    if not phases:
        return None
    # A load step for a structure that is already open is waste, and the
    # drafter writes it as the protein's NAME: load_protein('crambin') asked
    # "which UniProt protein?" and paused the whole run on a file already
    # loaded. Kept as a worded step (its dependents stay valid), not dropped.
    loaded = {str(x.get("pdb_id") or "").upper() for x in structures()} - {""}
    loaders = {"fetch_structure", "add_structure", "replace_scene", "load_protein", "load_local"}
    for s in flat:
        if loaded and s["tool"] in loaders:
            ids = {t.upper() for t in _recipe_pdb_ids(s["goal"])}
            if not ids or ids <= loaded:
                # Done, not pending: nothing will ever tick a tool-less step,
                # and the report's checklist showed it open ("☐ 1. Load the
                # structure 1M17 — already loaded"), so a finished plan read
                # as incomplete. "done" also keeps its dependents alive, which
                # "skipped" would cascade over (_research_run).
                s["tool"], s["note"], s["status"] = "", "already loaded", "done"
                s["question"] = 0
    # Same trap one step later: a UniProt lookup written as the protein's name.
    # protein_function('crambin') found no exact human match and asked, with
    # the file's own DBREF accession sitting in the Scene. Pinned here, and
    # forced over the model's argument (`args_force`, read in loop.py).
    acc = _research_accession()
    if acc:
        for s in flat:
            if s["tool"] in _UNIPROT_STEP_TOOLS:
                s["recipe"], s["args"], s["args_force"] = "research", {"name": acc}, True
    # Nothing loaded and the goal names a PDB id: that id is the subject, so a
    # load step fetches it by id, and a UniProt lookup on it is no step at all
    # — find_protein('4HHB') asked which hemoglobin chain was meant and the
    # run stopped on its first step.
    goal_ids = [t.upper() for t in _recipe_pdb_ids(goal)]
    if goal_ids and not loaded:
        seen_load = False
        for s in flat:
            if s["tool"] in loaders:
                s["tool"] = "" if seen_load else "fetch_structure"
                if seen_load:
                    s["note"], s["status"], s["question"] = (
                        "loaded by an earlier step", "done", 0)
                if not seen_load:
                    s["recipe"] = "research"
                    s["args"], s["args_force"] = {"pdb_id": goal_ids[0]}, True
                seen_load = True
        flat = _research_drop(
            phases, lambda s: s["tool"] in _UNIPROT_STEP_TOOLS and not acc
            and set(t.upper() for t in _recipe_pdb_ids(s["goal"])) & set(goal_ids))
        if not phases:
            return None
    # A view step answers nothing: tagged → Q3, a `highlight` was offered as
    # the evidence for "what is the overall fold". Untagged here, so the
    # question it claimed to serve is dropped below unless a real step serves
    # it too.
    for s in flat:
        if s["tool"] in _VIEW_STEP_TOOLS:
            s["question"] = 0
    # A question no step serves can only be reported as "no finding" — the
    # drafter asked "how many PDB structures are there for 1CRN?" and planned
    # nothing for it. Dropped here, with the step tags remapped.
    served = {s["question"] for s in flat if s["question"]}
    if served and len(served) < len(questions):
        keep = [i for i in range(1, len(questions) + 1) if i in served]
        remap = {old: new for new, old in enumerate(keep, 1)}
        questions = [questions[i - 1] for i in keep]
        for s in flat:
            s["question"] = remap.get(s["question"], 0)
    # A clause of the goal the drafter never asked (D5) — added after the drop
    # above, since no step serves it and the drop would take it straight back
    # out. Unanswerable is the point: the question is what reaches the refusal.
    if len(questions) < RESEARCH_MAX_QUESTIONS:
        questions += _research_clause_questions(goal, questions)[
            :RESEARCH_MAX_QUESTIONS - len(questions)]
    # Whole-structure analyses read the file, not each other (S6/S12), and
    # view steps never depend on view steps. Nor does anything depend ON a
    # view step: find_interactions was made to wait for a `highlight`, which
    # never ran, and the whole interaction phase was reported as skipped —
    # a drawing is not evidence any later step needs.
    by_n = {s["n"]: s for s in flat}
    for s in flat:
        s["deps"] = [d for d in s["deps"] if by_n.get(d, {}).get("tool") not in _VIEW_STEP_TOOLS]
        if s["tool"] in WHOLE_STRUCTURE_TOOLS:
            s["deps"] = [d for d in s["deps"]
                         if by_n.get(d, {}).get("tool") not in WHOLE_STRUCTURE_TOOLS]
    # "The core" is burial, measured, not the contacts of residue 1 (T1/D1).
    flat = _research_burial(phases, goal)
    # A prediction's confidence is the prediction's own number, not a search (D4).
    flat = _research_confidence(phases, flat)
    # A step that needs a position goes after the step that names one.
    flat = _research_order(phases)
    # A literature step searches a topic, not the plan's reasoning: the
    # drafter's goal "search literature about the function of 1UBQ based on
    # its structural neighbors" went to Europe PMC verbatim and matched
    # nothing. The topic is pinned from the goal's own subject instead.
    for s in flat:
        if s["tool"] == "search_literature":
            topic = _research_lit_topic(s["goal"])
            if topic:
                s["recipe"], s["args"], s["args_force"] = "research", {"topic": topic}, True
    return {
        "goal": goal, "title": str(raw.get("title") or "").strip()[:120] or goal[:120],
        "questions": questions, "phases": phases,
        "outputs": _research_outputs(flat),
        "budget_s": round(RESEARCH_BUDGET_MIN * 60),
        "estimate_s": sum(_step_seconds(s) for s in flat),
        "spent_s": 0.0, "phase": 0, "findings": [], "replies": [],
        "started": None, "request_no": state.get("request_no", 0),
    }


# What each write step leaves on disk, as a thing rather than an action:
# _WRITE_WHAT is the confirm card's "I will …" wording, and read as the plan's
# output it said "Produces: run a docking job and write the poses".
_RESEARCH_OUTPUT = {
    "save_structure":        "a PDB copy of the structure",
    "remove_solvent":        "a solvent-free PDB copy",
    "prepare_structure":     "a prepared (cleaned-up) PDB copy",
    "parameterize_ligand":   "ligand parameter files (mol2/frcmod)",
    "setup_amber":           "Amber input files (prmtop/inpcrd) and a zip",
    "setup_gromacs":         "GROMACS input files and a zip",
    "setup_rosetta_docking": "Rosetta docking input files and a zip",
    "setup_qm":              "a QM input file",
    "setup_oniom":           "a Gaussian QM/MM (ONIOM) input file",
    "orient_membrane":       "a membrane-oriented PDB copy",
    "build_membrane":        "a packed membrane system",
    "render_image":          "a rendered image (PNG)",
    "dock_ligand":           "docking poses (poses.sdf) and a complex PDB",
    "predict_structure":     "a predicted model PDB (pLDDT in the B-factor column)",
    "run_simulation":        "a trajectory (traj.dcd) and the job's logs",
}


def _research_outputs(steps: list) -> list:
    """What the plan writes, from its write steps, never from the model."""
    return list(dict.fromkeys(
        _RESEARCH_OUTPUT.get(s["tool"])
        or _WRITE_WHAT.get(s["tool"], s["tool"].replace("_", " "))
        for s in steps if s["tool"] in WRITE_TOOLS))


def _step_seconds(step: dict) -> int:
    """What a step is expected to cost, in seconds (the MD job: measured)."""
    tool = step.get("tool") or ""
    if tool == "run_simulation":
        build = state.get("amber_build") or {}
        atoms = int(build.get("atoms") or 30000)
        return int(md_run.estimate(atoms, "md", md_run.DEFAULT_PS, not build).get(
            "seconds", _STEP_SECONDS["run_simulation"]))
    return _STEP_SECONDS.get(tool, _STEP_SECONDS_DEFAULT)


# ── The approval card ────────────────────────────────────────────────────────

def _research_card(rec: dict) -> str:
    """The draft plan as the one approval the user gives."""
    lines = [f"**Research plan — {rec['title']}**", "", "Questions it answers:"]
    lines += [f"{i}. {q}" for i, q in enumerate(rec["questions"], 1)] or ["(none stated)"]
    for ph in rec["phases"]:
        lines += ["", f"_{ph['name']}_"]
        for s in ph["steps"]:
            mark = f"`{s['tool']}`" if s["tool"] else "in words"
            q = f" → Q{s['question']}" if s["question"] else ""
            opt = " (optional)" if s["optional"] else ""
            lines.append(f"  {s['n']}. {s['goal']} ({mark}){q}{opt}")
    if rec["outputs"]:
        lines += ["", "Produces: " + ", ".join(rec["outputs"])]
    lines += ["", f"Estimated {md_run.human_time(rec['estimate_s'])} of compute on this "
                  f"machine; it comes back to ask if it passes "
                  f"{md_run.human_time(rec['budget_s'])}, at a question, or if a phase fails."]
    return "\n".join(lines)


_RESEARCH_YES = re.compile(r"^\s*(yes|y|ok(ay)?|sure|go|go ahead|run it|do it|proceed|"
                           r"approved?|looks good|run the plan|start)\b", re.I)
_RESEARCH_NO = re.compile(r"^\s*(no|n|nope|cancel|stop|abort|never mind|don'?t)\b", re.I)


# T4: a bare continuation after the report is delivered. With the report in
# the chat history the model reads a weak finding as unfinished work and
# re-opens a phase the run already closed — goal 2's third turn asked which
# residue to probe after the run was done. Matched whole, without the model,
# like every other S20 phrase, so no other request's model input changes.
_RESEARCH_GO_ON = re.compile(
    r"\s*(?:and\s+|so\s+|ok(?:ay)?[,\s]+|right[,\s]+)?(?:please\s+)?"
    r"(?:go on|carry on|keep going|continue|proceed|go ahead|next|"
    r"what(?:'s| is) next|and then)"
    r"(?:\s+(?:with|from|on)\s+(?:it|that|this|the (?:plan|research|run|analysis)))?"
    r"\s*[.!?]*\s*", re.I)


def _research_closing(rec: dict) -> str:
    """
    The answer to a continuation of a finished run: what the report already
    settled, and what it did not — stated, never asked. A done run is not
    resumed and no closed phase is re-opened; a new goal starts a new run,
    with its own plan and its own approval.
    """
    _log("🔬 Continuation after a finished run — answering from the report")
    answers = {a["question"]: a for a in (rec.get("answers") or [])}
    lines = [f"That research run is finished — **{rec['title']}** — and its report above "
             f"is the whole of it. What it settled:", ""]
    open_qs = []
    for i, q in enumerate(rec["questions"], 1):
        a = answers.get(i)
        if a and a.get("answer"):
            lines.append(f"**Q{i}. {q}**")
            lines.append(a["answer"])
            if a.get("unsupported"):
                lines.append("  _Not found in the evidence: "
                             + ", ".join(a["unsupported"]) + " — treat with caution._")
            lines.append("")
        else:
            open_qs.append(f"Q{i}. {q}")
    short = [f"{f['goal']} ({f['status']}"
             + (f" — {f['note']}" if f["note"] else "") + ")"
             for ph in rec["phases"] for f in ph["steps"]
             if f["status"] in ("failed", "skipped")]
    if open_qs:
        lines += ["**Left unanswered by that plan**"] + [f"- {t}" for t in open_qs] + [""]
    if short:
        lines += ["**Steps that did not produce evidence**"] + [f"- {t}" for t in short] + [""]
    lines.append("Nothing of that plan is still running. A further question is a new run: "
                 "state it as a goal and a fresh plan comes back for approval.")
    return "\n".join(lines).strip()


def _research_question(rec: dict, text: str, options: list) -> str:
    """Park the record and ask; the next message is read by _research_command."""
    state.research_pending = rec
    ask_clarification(text, options, request=rec["goal"])
    return clarification_text()


def _research_command(user_prompt: str, status=None):
    """
    run_agent's S20 hook: the reply when this message is a research goal, the
    answer to a research plan's approval, or the answer to a paused run; None
    when the message is an ordinary request (every other request is untouched).
    """
    if not RESEARCH_ON:
        return None
    pending = state.get("research_pending")
    if pending is not None:
        return _research_answer(pending, user_prompt, status)
    # T4: a finished run does not re-open. "go on" after the report is
    # answered from the report, by code; the model never sees the turn.
    rec = state.get("research")
    if (rec and rec.get("done") and rec.get("questions")
            and not state.get("clarify") and not state.get("plan_paused")
            and _RESEARCH_GO_ON.fullmatch(user_prompt or "")):
        state.agent_trace, state.agent_plan, state.agent_critic = [], None, []
        return _research_closing(rec)
    if not _research_wanted(user_prompt):
        return None
    _log(f"🔬 Research goal: {user_prompt}")
    _progress(status, "Drafting a research plan…")
    state.agent_trace, state.agent_plan, state.agent_critic = [], None, []
    state.request_no = state.get("request_no", 0) + 1
    state.current_request = user_prompt
    rec = _research_draft(user_prompt)
    if rec is None:
        return None                     # fall through to the normal agent
    _log("🔬 Draft plan:\n" + _research_card(rec))
    return _research_question(rec, _research_card(rec) + "\n\nRun this plan?",
                              [{"label": "Run it", "meaning": "run the research plan"},
                               {"label": "Cancel", "meaning": "do not run it"}])


def _research_answer(rec: dict, user_prompt: str, status=None):
    """The user's answer to a draft plan, or to a paused run."""
    said = user_prompt.strip()
    if _RESEARCH_NO.match(said):
        state.pop("research_pending", None)
        state.pop("clarify", None)
        if rec.get("started"):
            # "Stop here" after a pause: report what the phases did produce,
            # rather than dropping work the user already paid for.
            _log("🔬 Research stopped by the user — reporting what is done")
            for ph in rec["phases"]:
                for s in ph["steps"]:
                    if s["status"] == "pending":
                        s["status"], s["note"] = "skipped", "stopped by the user"
            return _research_report(rec, status)
        _log("🔬 Research plan declined")
        return ("Dropped the research plan. Nothing was run — ask me anything else, or "
                "give the goal again with changes.")
    if _RESEARCH_YES.match(said) or (state.get("clarify") and resolve_clarification(
            state["clarify"], said) == (state["clarify"]["options"] or [None])[0]):
        state.pop("research_pending", None)
        state.pop("clarify", None)
        return _research_run(rec, status)
    # Anything else is a revision of the draft (not a paused run), as long as
    # it reads as one: re-draft once with what they said.
    if not rec.get("started"):
        state.pop("clarify", None)
        _progress(status, "Revising the research plan…")
        fresh = _research_draft(rec["goal"], note=said)
        if fresh is None:
            state.pop("research_pending", None)
            return None
        _log("🔬 Revised plan:\n" + _research_card(fresh))
        return _research_question(fresh, _research_card(fresh) + "\n\nRun this plan?",
                                  [{"label": "Run it", "meaning": "run the research plan"},
                                   {"label": "Cancel", "meaning": "do not run it"}])
    state.pop("research_pending", None)
    state.pop("clarify", None)
    return None                          # a paused run, answered with a new request


# ── Running the plan ─────────────────────────────────────────────────────────

def _research_resume(status=None):
    """
    run_agent's second S20 hook: a research run that paused because a tool
    asked the user hands that question to the normal loop (the answer resumes
    the phase's plan through S6's plan_paused). Once that request is done and
    nothing is pending, the remaining phases go on from here.
    """
    rec = state.get("research")
    if not RESEARCH_ON or not rec or not rec.get("paused") or rec.get("done"):
        return None
    if state.get("clarify") or state.get("plan_paused") or state.get("research_pending"):
        return None                       # still waiting on the user
    rec["paused"] = False
    _log("🔬 Resuming the research plan after the answer")
    return _research_run(rec, status)


# ── D3: a plan with a background job waits for it ────────────────────────────
# Goal 4 wrote its report while the 10 ps MD job was still at "equil 62%", so
# both questions the goal exists to answer ended "the trajectory analysis has
# not been completed". The refusal was right; what was missing is the waiting.
# How long a research run may sit on a queued job before it reports without it.
RESEARCH_JOB_WAIT_S = float(os.getenv("PARORA_RESEARCH_JOB_WAIT", "2700") or 2700)
_JOB_POLL_S = 5.0
# Steps that have nothing to read until a job is finished.
_JOB_RESULT_TOOLS = {"analyze_trajectory"}


def _research_jobs(rec: dict) -> list:
    """This run's jobs that are still queued or running."""
    ids = list(dict.fromkeys(j for f in rec["findings"] for j in (f.get("jobs") or [])))
    live = []
    for jid in ids:
        job = jobs.status(jid)
        if job and job.get("status") in ("queued", "running"):
            live.append(job)
    return live


def _research_wait_jobs(rec: dict, status=None) -> list:
    """
    Block until this run's jobs finish, or the wait cap runs out.

    Returns the jobs still unfinished when it gives up — named in the report,
    once, as what the report was written without.
    """
    live = _research_jobs(rec)
    if not live:
        return []
    waited = 0.0
    _log(f"🔬 Waiting for {len(live)} job(s) before going on: "
         + ", ".join(j["id"] for j in live))
    while live and waited < RESEARCH_JOB_WAIT_S:
        j = live[0]
        eta = (j.get("progress") or {}).get("eta_s")
        _progress(status, f"Waiting for {j['id']} ({(j.get('progress') or {}).get('stage') or j['status']}"
                          + (f", ~{md_run.human_time(eta)} left" if eta else "") + ")…")
        time.sleep(_JOB_POLL_S)
        waited += _JOB_POLL_S
        live = _research_jobs(rec)
    if live:
        _log(f"🔬 Gave up waiting after {md_run.human_time(waited)}: "
             + ", ".join(f"{j['id']} ({j['status']})" for j in live), logging.WARNING)
    else:
        _log(f"🔬 Jobs finished after {md_run.human_time(waited)}")
    rec["job_wait_s"] = rec.get("job_wait_s", 0.0) + waited
    return live


def _research_phase_plan(rec: dict, ph: dict) -> dict:
    """One phase as an S6 plan: its steps, with the done ones of earlier phases."""
    # "request" is the phase's task, the text a tool's question records as its
    # request: the loop resumes a paused plan only when the two match. With
    # the bare goal here they never did — the answer ran outside the plan, the
    # step stayed pending and the phase re-ran (and re-asked) on resume.
    return {"request": state.get("current_request") or rec["goal"],
            "steps": ph["steps"], "research": rec["title"]}


# D8: the binding site of a structure that HAS a ligand bound is where that
# ligand is, and fpocket cannot read it — find_pockets strips the hetero
# groups before it searches. On the 1M17 run the drafter planned find_pockets
# for "What is the binding site of 1M17?" and the answer came back "none of
# the 27 pocket(s) reaches fpocket's druggability threshold (0.5)" for a
# structure with erlotinib sitting in the site. The evidence was never
# gathered, so no rule on the report could repair it; the step is pointed at
# the ligand's contacts instead. fpocket is right for the apo case and for
# druggability, so a question that asks for a POCKET, a cavity, a cryptic or
# allosteric site or a druggability score is left exactly as drafted.
_SITE_WORD = re.compile(
    r"\b(?:binding|active|ligand[- ]binding|substrate[- ]binding)\s+sites?\b", re.I)
_POCKET_WORD = re.compile(r"\bpocket|\bdrugg|\bcrypti|\ballosteric\b|\bapo\b|\bcavit", re.I)


def _bound_ligand(entry=None) -> str:
    """
    The hetero code of the one molecule bound in a structure, or ''.

    Ions and crystallization additives are not what a binding-site question
    means (srep.classify_component), and two candidate ligands are not one
    site — there the step is left as drafted rather than pinned to a guess.
    """
    entry = entry or active_structure()
    if not entry or not Path(entry["path"]).exists():
        return ""
    try:
        atoms = _atoms_of(entry)
    except Exception:                                       # noqa: BLE001
        return ""
    counts: dict = {}
    for rn, kind in zip(atoms["resname"], atoms["kind"]):
        code = rn.strip().upper()
        if kind == "hetero" and srep.classify_component(code) in ("ligand", "cofactor"):
            counts[code] = counts.get(code, 0) + 1
    if not counts:
        return ""
    # The largest hetero group is the molecule in the site; a tie is ambiguous.
    top = [c for c, n in counts.items() if n == max(counts.values())]
    return top[0] if len(top) == 1 else ""


def _site_contact_goal(lig: str) -> str:
    """What a contacts step on the bound ligand does, in the step's own words."""
    return f"List the residues contacting {lig}, the ligand bound in the site"


def _site_contact_step(lig: str, question: int, n: int) -> dict:
    """A find_contacts step on the bound ligand, pinned to it (D8)."""
    return {"n": n, "goal": _site_contact_goal(lig),
            "tool": "find_contacts", "deps": [], "question": question,
            "optional": False, "status": "pending", "note": "",
            "recipe": "research", "args": {"target": lig}, "args_force": True}


def _research_site_contacts(rec: dict, ph: dict) -> bool:
    """
    Answer a binding-site question from the bound ligand, not from fpocket (D8).

    A step still pending is re-pointed in place. One that has already run
    (the load is often step 1 of the very phase the pockets step sits in, so
    nothing could be read from the file until that phase had run) gets a
    contacts step added beside it, and the caller takes the phase again —
    the same once-per-phase retry the job steps use. Returns True when a step
    was added.
    """
    lig = _bound_ligand()
    if not lig:
        return False
    # Read the USER's goal, not only the drafter's wording: asked to
    # "characterize what the binding site of 1M17 is", qwen2.5:14b drafted
    # every question about "the binding POCKET", and a veto keyed on the
    # question's own words then vetoed the one run this exists for — the same
    # rewording hole D6 found in the refusals. Only the user asking for a
    # pocket, a cavity or a druggability score leaves fpocket in the plan.
    goal_site = bool(_SITE_WORD.search(rec["goal"])
                     and not _POCKET_WORD.search(rec["goal"]))
    every = [s for p in rec["phases"] for s in p["steps"]]
    added = False
    for s in every:
        if s["tool"] != "find_pockets" or s["status"] == "skipped":
            continue
        q = rec["questions"][s["question"] - 1] if s["question"] else ""
        text = f"{q} {s['goal']}"
        if not goal_site and (not _SITE_WORD.search(text) or _POCKET_WORD.search(text)):
            continue
        # Measured geometry for this question already planned or in hand: the
        # question is answered from it (_question_findings ranks it first) and
        # a second contacts step would only repeat the call.
        if any(x["tool"] in _GEOMETRY_EVIDENCE and x["question"] == s["question"]
               and x["status"] in ("pending", "done") for x in every):
            continue
        if s["status"] == "pending" and s in ph["steps"]:
            s["tool"], s["goal"] = "find_contacts", _site_contact_goal(lig)
            s["recipe"], s["args"], s["args_force"] = "research", {"target": lig}, True
            s["note"] = (f"fpocket removes {lig} before it searches, so it cannot say "
                         f"where {lig} binds")
            _log(f"🔬 Step {s['n']}: the binding site of a structure with {lig} bound is "
                 "its contacts, not fpocket's pockets (D8)")
        elif s["status"] in ("done", "failed") and not ph.get("site_added"):
            ph["steps"].append(_site_contact_step(
                lig, s["question"], max(x["n"] for x in every) + 1))
            ph["site_added"], added = True, True
            s["note"] = (s["note"] + "; " if s["note"] else "") + (
                f"fpocket removed {lig} before searching, so the site itself is read "
                f"from {lig}'s contacts")
            _log(f"🔬 {lig} is bound in the site — adding a contacts step for it (D8)")
    return added


def _research_run(rec: dict, status=None) -> str:
    """
    Work through the approved plan, phase by phase, on the existing machinery
    (S18 specialists when a phase spans roles, else the single agent), and
    deliver the report. Pauses — with everything found so far — at a question,
    a failed phase or the budget.
    """
    if not rec.get("started"):
        state["research_declined"] = []          # a fresh plan, fresh refusals
        # Not setdefault: the record is created with "started": None, which
        # setdefault leaves alone — every resume then looked like a first run.
        rec["started"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    rec.pop("paused", None)
    state.research = rec
    base = _scene_snapshot()
    files_before = list(state.get("request_files") or [])
    t_all = time.monotonic()
    while rec["phase"] < len(rec["phases"]):
        ph = rec["phases"][rec["phase"]]
        todo = [s for s in ph["steps"] if s["status"] == "pending" and s["tool"]]
        # A write the user said no to stays said-no: re-entering the phase
        # asked the same MD job card again, with no way to refuse it.
        refused = set(state.get("research_declined") or ())
        for s in todo:
            if s["tool"] in refused:
                s["status"], s["note"] = "skipped", "the user declined it"
        todo = [s for s in todo if s["status"] == "pending"]
        # A step whose dependency failed anywhere earlier is skipped, as
        # _advance_plan skips it inside one run.
        done_or_bad = {s["n"]: s["status"] for p in rec["phases"] for s in p["steps"]}
        for s in todo:
            bad = [d for d in s["deps"] if done_or_bad.get(d) in ("failed", "skipped")]
            if bad:
                s["status"], s["note"] = "skipped", f"needs step {bad[0]}, which did not run"
        todo = [s for s in todo if s["status"] == "pending"]
        if not todo:
            # Finished by the request that answered a pause (its facts carry
            # that request's number, still current here): keep its findings.
            _research_keep_findings(rec, ph)
            rec["phase"] += 1
            continue
        # D8: a binding-site step on a structure that is already open is
        # re-pointed at the ligand bound in that site before the phase runs.
        # Nothing is added here — the pockets step is still pending.
        _research_site_contacts(rec, ph)
        spent = rec["spent_s"] + (time.monotonic() - t_all)
        if rec["phase"] and spent > rec["budget_s"]:
            rec["spent_s"] = spent
            _log(f"🔬 Budget passed after {md_run.human_time(spent)} — asking")
            return _research_question(
                rec,
                f"{_research_progress(rec)}\n\nThis has used "
                f"{md_run.human_time(spent)}, past the "
                f"{md_run.human_time(rec['budget_s'])} budget, with "
                f"{len(rec['phases']) - rec['phase']} phase(s) left. Keep going?",
                [{"label": "Keep going", "meaning": "continue the research plan"},
                 {"label": "Stop here", "meaning": "stop and report what is done"}])
        # D3: a step that reads a job's results waits for that job. The budget
        # clock stops while it waits — the wait is the machine's, not the
        # plan's, and charging it would ask the user to approve an overrun the
        # plan did not cause.
        if any(s["tool"] in _JOB_RESULT_TOOLS for s in todo) and _research_jobs(rec):
            t_wait = time.monotonic()
            rec["jobs_unfinished"] = [j["id"] for j in _research_wait_jobs(rec, status)]
            t_all += time.monotonic() - t_wait
        _progress(status, f"Phase {rec['phase'] + 1} of {len(rec['phases'])}: {ph['name']}…")
        _status_phases(status, rec)                       # S21
        _log(f"🔬 Phase {rec['phase'] + 1}/{len(rec['phases'])}: {ph['name']}")
        reply = _research_phase(rec, ph, todo, status)
        rec["replies"].append({"phase": ph["name"], "reply": reply,
                               "request": state.get("request_no", 0)})
        _research_keep_findings(rec, ph)
        if state.get("clarify"):
            # A tool asked the user: the research run resumes with the answer,
            # which the normal loop handles (plan_paused), so hand the question
            # over and keep the record for the next message.
            rec["spent_s"] += time.monotonic() - t_all
            rec["paused"] = True
            state.research = rec
            _log("🔬 Paused — a tool asked the user")
            return f"{clarification_text()}\n\n{_research_progress(rec)}"
        # D3: a step that reads a job's results and did not get them because
        # the job was still queued — the model calls analyze_trajectory in the
        # same batch as run_simulation, so the step fails on a job seconds old.
        # Wait for the job, then take that step again. Once per phase, and the
        # stale finding goes with it or the retry's result is never filed.
        waiting = [s for s in ph["steps"] if s["tool"] in _JOB_RESULT_TOOLS
                   and s["status"] != "done"]
        if waiting and not ph.get("job_retried") and _research_jobs(rec):
            ph["job_retried"] = True
            t_wait = time.monotonic()
            rec["jobs_unfinished"] = [j["id"] for j in _research_wait_jobs(rec, status)]
            t_all += time.monotonic() - t_wait
            if not rec["jobs_unfinished"]:
                for s in waiting:
                    s["status"], s["note"] = "pending", ""
                    rec["findings"] = [f for f in rec["findings"] if f["step"] != s["n"]]
                _log(f"🔬 Jobs are done — taking {len(waiting)} step(s) of "
                     f"“{ph['name']}” again")
                continue
        # D8: the load and the pockets step are often one phase, so the file
        # could not be read until now. Take the phase again, once, for the
        # bound ligand's contacts — the evidence the site question needs.
        if _research_site_contacts(rec, ph):
            continue
        if all(s["status"] == "failed" for s in todo):
            rec["spent_s"] += time.monotonic() - t_all
            _log(f"🔬 Phase {ph['name']} failed entirely — asking", logging.WARNING)
            return _research_question(
                rec,
                f"{_research_progress(rec)}\n\nEvery step of “{ph['name']}” failed. "
                "Go on with the rest of the plan?",
                [{"label": "Go on", "meaning": "continue the research plan"},
                 {"label": "Stop here", "meaning": "stop and report what is done"}])
        # A step the model simply never called leaves the phase as "pending":
        # no fact, no finding, so its question read "no finding" and the run
        # was presented as complete with "☐ 4. List residues within ? Å of
        # erlotinib" still open (goal 1, run 4). Re-enter the phase once for
        # what is left — the nudges get another go at it — then mark it not
        # run, as the S6 checklist does, so the report cannot read as finished.
        left = [s for s in ph["steps"] if s["status"] == "pending" and s["tool"]]
        if left and not ph.get("retried"):
            ph["retried"] = True
            _log(f"🔬 {len(left)} step(s) of “{ph['name']}” were never called — "
                 "re-entering the phase once", logging.WARNING)
            continue
        for s in left:
            s["status"], s["note"] = "skipped", "not run — the agent never called it"
        if left:
            _log(f"🔬 {len(left)} step(s) of “{ph['name']}” marked not run",
                 logging.WARNING)
            _research_keep_findings(rec, ph)
        rec["phase"] += 1
    rec["spent_s"] += time.monotonic() - t_all
    state.research = rec
    files = [f for f in dict.fromkeys(state.get("request_files") or [])
             if f not in files_before]
    if files or _scene_fingerprint(_scene_snapshot()) != _scene_fingerprint(base):
        _push_undo(rec["goal"], base, files)
    return _research_report(rec, status)


def _research_phase(rec: dict, ph: dict, todo: list, status) -> str:
    """One phase through the ordinary loop; its own request number and provenance."""
    state.agent_trace, state.agent_critic = [], []
    state.request_no = state.get("request_no", 0) + 1
    task = (f"{rec['goal']} — research phase “{ph['name']}”: "
            + "; ".join(s["goal"] for s in todo))
    state.current_request = task
    plan = _research_phase_plan(rec, {"steps": todo})
    state.agent_plan = plan
    team = _specialist_segments(plan)
    ctx = dict(pending=None, clarified=False, clarify_note="", write_hold=None)
    # The user approved the plan: its write steps are confirmed, as asking for
    # a recipe confirms its writes (S15). Jobs and overwrites still ask.
    holds_ok = {s["tool"] for s in todo if s["tool"] in WRITE_TOOLS
                and s["tool"] not in JOB_TOOLS and s["tool"] != "save_structure"}
    # A job or an overwrite the user said yes to while the run was paused: the
    # answer belonged to the request that asked, which this resumed phase is
    # not, so the card came back and the job never started (loop.py records it
    # as research_allowed). Good for the step that asked, and no longer.
    allowed = set(state.get("research_allowed") or ())
    state.research_confirmed = sorted(holds_ok | allowed)
    try:
        if team:
            reply = _coordinate(task, status, plan, team, **ctx)
        else:
            reply = _agent_turns(task, status, plan, None, False, "", None)
    finally:
        state.pop("research_confirmed", None)
        ran_or_tried = {s["tool"] for s in todo if s["status"] != "pending"}
        if allowed & ran_or_tried:
            state["research_allowed"] = sorted(allowed - ran_or_tried)
    _keep_workflow(task)
    if _projects_on():
        try:
            if save_project(reply):
                _append_provenance(task, reply)
        except Exception as e:                              # noqa: BLE001
            log.warning("Research phase not saved: %s", e)
    return reply


# Where a tool's own result stops being evidence and starts being its method
# or its viewer bookkeeping.
_GIST_TAIL = re.compile(r"\n\s*(?:Criteria used|Drawn in the viewer|Method|"
                        r"How to read this|Next)\b", re.I)
RESEARCH_GIST_CHARS = 700


def _interpretation(f: dict) -> list:
    """
    The tool's own words for what its number means (T3), from
    data["interpretation"]: the pLDDT band and the pTM definition, a ΔΔG's
    sign convention and error, a conservation grade's relativity and caveats,
    a Vina score's redock verdict. Carried verbatim and never paraphrased —
    goal 5's report glossed pTM 0.412 as "similarity to known structures",
    which is not what pTM is.
    """
    out = f.get("data", {}).get("interpretation") if isinstance(f.get("data"), dict) else None
    return [" ".join(str(t).split()) for t in out if str(t).strip()] if isinstance(out, list) else []


def _research_gist(f: dict) -> str:
    """
    What a call found, for the report — more than a memory line.

    _fact_gist keeps 3 lines and 220 characters, which is right for the Scene
    block and wrong here: find_interactions' gist came out as "Interactions in
    1M17 — AQ4 999 (chain A) hydrogen bond: 4" and the report answered "how
    does erlotinib bind?" with a count, while the four bonds and their
    distances (MET 769 N — AQ4 N2, 2.70 Å) sat two lines below the cut.
    """
    text = f["data"].get("summary") if isinstance(f["data"].get("summary"), str) else ""
    text = text or f["summary"]
    text = _GIST_TAIL.split(text, 1)[0]
    text = " ".join(text.split())
    if f["files"]:
        text += " Files: " + ", ".join(Path(p).name for p in f["files"][:3])
    if len(text) > RESEARCH_GIST_CHARS:
        text = text[:RESEARCH_GIST_CHARS] + " …"
    # After the cut, never inside it: predict_structure's one-line data summary
    # ("mean pLDDT 61.0, pTM 0.412") is all the evidence block held, so the
    # findings call had the numbers and none of the tool's words for them.
    extra = [t for t in _interpretation(f) if t not in text]
    return " ".join([text] + extra) if extra else text


def _research_keep_findings(rec: dict, ph: dict) -> None:
    """
    Each step's answer, from the facts it left (S5) — the evidence under a
    finding is the call and its own numbers, never the model's paraphrase.
    """
    now = state.get("request_no", 0)
    facts = [f for f in state.get("facts") or [] if f.get("request") == now]
    for s in ph["steps"]:
        if s["status"] not in ("done", "failed", "skipped"):
            continue
        # A step neutralised at draft time (the structure was already loaded)
        # ran no tool and left no fact: it belongs in the checklist, not in
        # the evidence.
        if not s["tool"] and s["status"] == "done":
            continue
        if any(f["step"] == s["n"] for f in rec["findings"]):
            continue
        mine = [f for f in facts if f["tool"] == s["tool"]]
        # Every call of the step, not the last: 2LZM's ΔΔG step ran L99A,
        # L133A and F153A and the report quoted F153A alone.
        gists = list(dict.fromkeys(_research_gist(f) for f in mine))
        # T2/D2: a scan that was cut short must never read as a complete one,
        # in the evidence the findings call sees or in the report's own lines.
        scan = s.get("scan")
        scan_line = ""
        if scan and mine:
            scan_line = (
                f"Scanned {scan['scanned']} of {scan['eligible']} eligible position(s) "
                f"(from {scan['source']}), capped at {scan['cap']} by the run's remaining "
                "budget — the positions not scanned are unmeasured, not unaffected.")
            gists.append(scan_line)
        # Two steps of one plan can be the same call — the 1CRN MD goal planned
        # analyze_trajectory twice, once per question, and the loop skipped the
        # second as a duplicate. Its question was then reported with no answered
        # evidence under it although the numbers were in hand, so a step skipped
        # with that call's own facts is filed as done, saying whose call it is.
        status, note = s["status"], s["note"]
        if status == "skipped" and mine:
            twin = next((f["step"] for f in rec["findings"]
                         if f["tool"] == s["tool"] and f["status"] == "done"), None)
            status = "done"
            note = (f"the same call as step {twin}" if twin
                    else "the same call another step of this plan made")
            # The plan checklist says the same thing the report's evidence does.
            s["status"], s["note"] = status, note
        rec["findings"].append({
            "step": s["n"], "phase": ph["name"], "question": s["question"],
            "goal": s["goal"], "tool": s["tool"], "status": status,
            "note": note,
            "fact": ", ".join(f["id"] for f in mine),
            "evidence": " | ".join(gists) if mine else s["note"],
            # T2/D2: the report clips a finding's evidence to 600 characters,
            # and the scan sentence is the last gist of a scan step — so it is
            # kept as its own field and printed on its own line, never clipped.
            "scan": scan_line,
            "files": list(dict.fromkeys(p for f in mine for p in f["files"])),
            # D3: the jobs this run queued, so the report can wait for them
            # rather than being written over a trajectory that does not exist.
            "jobs": [str(f["data"].get("job_id")) for f in mine
                     if isinstance(f.get("data"), dict) and f["data"].get("job_id")],
            # The tool's own wording for what its number means (T3), kept per
            # finding so the report can print it verbatim.
            "interpretation": list(dict.fromkeys(t for f in mine for t in _interpretation(f))),
            # Which caveats this result really earns: describe_fold on a
            # classified chain returned no AlphaFold hit, so the report must
            # not carry the AlphaFold limit (seen on 1CRN).
            "afdb": bool(mine and mine[-1]["data"].get("afdb_neighbours")),
        })


def _research_progress(rec: dict) -> str:
    """What the plan has done so far, for a pause or a stop."""
    lines = ["**So far:**"]
    for i, ph in enumerate(rec["phases"]):
        marks = " ".join(_PLAN_MARK[s["status"]] for s in ph["steps"])
        where = "◀ here" if i == rec["phase"] else ""
        lines.append(f"- {ph['name']}: {marks} {where}".rstrip())
    for f in rec["findings"]:
        if f["status"] == "done" and f["evidence"]:
            lines.append(f"- {f['goal']}: {f['evidence'][:200]}")
    return "\n".join(lines)


# ── The report ───────────────────────────────────────────────────────────────

# What the evidence of each tool cannot show — the S7 critic's own list, reused
# so the report's "Limits" section says the same thing the critic enforces.
def _research_limits(rec: dict) -> list:
    tools = {f["tool"] for f in rec["findings"] if f["tool"] and f["status"] == "done"}
    afdb = any(f.get("afdb") for f in rec["findings"])
    out = []
    for names, txt in _CRITIC_LIMITS:
        if not names & tools:
            continue
        if names == {"find_structural_neighbors", "describe_fold"} and not afdb:
            continue            # no AlphaFold DB hit was used — no such caveat
        out.append(txt)
    return out


# Measured geometry beats a scoring function when both serve one question:
# asked "how does erlotinib bind 1M17?", qwen2.5:14b answered with the Vina
# score and left the hinge hydrogen bond the contacts step had measured
# (Met769 N2→N, 2.70 Å) out of the report entirely. Ordered here — the first
# evidence lines are what a 14b model writes from — and stated as a rule below.
_GEOMETRY_EVIDENCE = {"find_contacts", "nearby_residues", "detect_contacts",
                      "find_interactions", "detect_hydrogen_bonds",
                      "detect_salt_bridges", "select_within", "measure_distance",
                      "measure_angle", "measure_dihedral", "describe_structure",
                      "summarize_chains",
                      # Burial is measured on the coordinates, like a contact
                      # or a distance, and leads a score for the same reason.
                      "find_buried_residues"}
_SCORE_EVIDENCE = {"dock_ligand", "predict_mutation_effect", "compute_ddg",
                   "find_pockets"}


def _evidence_rank(f: dict) -> tuple:
    tool = f["tool"]
    return (0 if tool in _GEOMETRY_EVIDENCE else 2 if tool in _SCORE_EVIDENCE else 1,
            f["step"])


# What a question asks that no evidence on this machine can answer, unless one
# of the named tools actually ran. "Which mutations could cause resistance"
# was answered from the residues that merely contact the ligand, with no
# resistance rationale and T790M — the real answer — nowhere: a ΔΔG is fold
# stability and a contact list is geometry. Said in code, because the findings
# call is the one reply that never passes the S7 critic.
# D7: every entry is keyed on the STEM a drafter's wording shares, never on
# one inflection of it — \bselectivit never matched "how selective" (D6) and
# \bpotenc never matched "how potent", the same hole one entry further down.
# Each stem below is cut before the first ending that varies (resistan-,
# affinit-, potenc-/potent, selectiv-, promiscu-), and "potent" carries a
# \b-anchored ending list because \bpotent also begins "potential", which is
# not an affinity word.
_RESEARCH_CANNOT = [
    (re.compile(r"\bresistan|\bescape mutation", re.I),
     # Literature only. Conservation was in this set and let the line go
     # unsaid on the 1M17 run: a conservation grade is how tolerant a
     # position is of any change, which is not a resistance mutation either.
     {"search_literature"},
     "nothing in this evidence identifies a drug-resistance mutation: a ΔΔG and an "
     "ESM-2 score are fold stability, and a contact list is geometry. Known resistance "
     "positions come from the literature or from clinical data, neither of which was "
     "searched here"),
    (re.compile(r"\baffinit|\bpotenc|\bpotent(?:ly)?\b|\b(?:IC|EC)[\s_-]?50\b|"
                r"\bK[di]\b|\bdissociation constant|\bbinding (?:free )?energ", re.I),
     set(),
     "no step here measures affinity or binding free energy — a docking score is an "
     "empirical estimate, not a measurement"),
    # "selectiv", not "selectivit": the drafter writes the question in the
    # user's own words, and this goal asked "how SELECTIVE is this binding
    # site against other kinases" — the refusal was keyed on a noun the
    # question never used and never matched at all, whatever had run (D6).
    (re.compile(r"\bselectiv|\boff-?target|\bcross-?reactiv|\bpromiscu", re.I),
     {"search_literature", "find_structural_neighbors"},
     "selectivity is a comparison with the other proteins a molecule could bind, and no "
     "step compared this protein with any of them"),
]


# Which questions a kind of evidence bears on, by the question's own words.
# The drafter tags each step with ONE question and tags them wrongly: on the
# 1M17 run the contact step went to "which residues are critical" and not to
# "how does erlotinib bind" (answered from the Vina score alone), and the
# conservation step went to the resistance question while "how conserved are
# the binding residues?" was reported as unscored with the grades in hand.
# A step's evidence is offered to another question only when that question
# literally asks for that kind of evidence — which is not the borrowing bug
# this replaced (a ΔΔG answering a question that never mentions stability).
_RESEARCH_TOPIC = [
    (_GEOMETRY_EVIDENCE,
     re.compile(r"\bbinds?\b|\bbinding\b|\bcontact|\binteract|\bgeometr|\bdistanc|"
                r"\bresidues?\b|\bpose\b|\bh-?bond|\bhydrogen bond", re.I)),
    ({"score_conservation"}, re.compile(r"\bconserv|\bvariab|\btolerat", re.I)),
    ({"compute_ddg"}, re.compile(r"ΔΔG|\bddg\b|\bstabilit|\bdestabili", re.I)),
    # T1/D1: which positions the core is, for a question that asks about it.
    ({"find_buried_residues"},
     re.compile(r"\bcore\b|\bburied\b|\bburial\b|\binterior\b|\bpacked\b|"
                r"solvent accessib|\bexposed\b", re.I)),
    ({"predict_mutation_effect"}, re.compile(r"\bmutation|\bsubstitut|\btolerat", re.I)),
    ({"dock_ligand"}, re.compile(r"\bdock|\bpose\b|\bbinds?\b|\bbinding\b", re.I)),
    ({"find_pockets"}, re.compile(r"\bpocket|\bbinding site|\bdrugg", re.I)),
    # "How confident is the model in the predicted fold?" was reported as "no
    # finding" with the mean pLDDT and pTM in the prediction step's own result,
    # tagged to the fold question beside it.
    ({"predict_structure"},
     re.compile(r"\bconfiden|\bplddt\b|\bptm\b|\breliab|\bpredict|\bmodel qualit", re.I)),
    ({"describe_fold", "find_structural_neighbors"},
     re.compile(r"\bfold\b|\btopolog|\bresembl|\bsimilar|\bneighbou?r|\bclassif", re.I)),
    ({"search_literature"}, re.compile(r"\breported|\bknown\b|\bliteratur|\bresistan", re.I)),
]


def _serves(tool: str, question: str) -> bool:
    """Does this kind of evidence bear on what the question asks, in its words?"""
    return any(tool in tools and pattern.search(question)
               for tools, pattern in _RESEARCH_TOPIC)


def _question_findings(rec: dict, i: int) -> list:
    """
    The findings question `i` is answered from: the steps tagged to it, then
    any other step whose evidence its own words ask for (_RESEARCH_TOPIC).
    Geometry first, scores last (_evidence_rank).
    """
    q = rec["questions"][i - 1]
    own = [f for f in rec["findings"] if f["question"] == i]
    # Only measured or searched evidence is borrowed, never another score: the
    # Vina step served every question whose words contain "binding", which was
    # all four of the erlotinib run's, and padded each answer with a score
    # that describes none of them.
    other = [f for f in rec["findings"]
             if f["question"] != i and f["status"] == "done" and f["tool"]
             and f["tool"] not in _SCORE_EVIDENCE and _serves(f["tool"], q)]
    # Geometry before scores across both: own-first put the measured hydrogen
    # bonds last in Q1's block and qwen2.5:14b answered "how does erlotinib
    # bind?" from the Vina score that led it.
    return sorted(own + other,
                  key=lambda f: (_evidence_rank(f)[0], 0 if f["question"] == i else 1,
                                 f["step"]))


# A question that asks what a tool's own number MEANS is answered in that
# tool's words, verbatim (T3). Goal 5 asked how confident the model was in its
# predicted fold: the report called mean pLDDT 61.0 "moderate confidence" and
# described pTM 0.412 as similarity to known structures, which pTM is not —
# it is the model's estimate of its own global fold accuracy, as
# predict_structure's own result says. The tool defines its bands correctly
# and the findings call paraphrased it, so for these questions the answer is
# not written by the model at all. One entry per tool whose result carries a
# data["interpretation"]; a question about the FINDING (which residues, what
# fold) is untouched and still answered from the evidence.
_VERBATIM_TOPIC = [
    ({"predict_structure"},
     re.compile(r"\bconfiden(?:ce|t)\b|\bplddt\b|\bptm\b|\breliab|\bmodel qualit|"
                r"\bhow (?:good|accurate|trustworthy)\b|\btrust", re.I)),
]


def _verbatim_answer(rec: dict, i: int) -> str:
    """The tool's own wording as question `i`'s answer, or '' (T3)."""
    q = rec["questions"][i - 1]
    for tools, pattern in _VERBATIM_TOPIC:
        if not pattern.search(q):
            continue
        said = [t for f in _question_findings(rec, i)
                if f["tool"] in tools and f["status"] == "done"
                for t in (f.get("interpretation") or [])]
        if said:
            return " ".join(dict.fromkeys(said))
    return ""


# A literature search is the escape _RESEARCH_CANNOT offers for resistance and
# selectivity, and on its own it is the weakest one: Europe PMC's finding
# echoes the query it was given ("5 paper(s) on 'selectivity of the binding
# site against other kinases': Design, Synthesis ... Anticancer Evaluation"),
# so a search that came back with nothing on the point still reads, to any
# check on the evidence text, as though the question had been answerable. On
# the 1M17 selectivity goal it lifted the refusal on the strength of the query
# alone and the report said "the evidence does not provide specific
# information", a non-answer in the model's words where "selectivity is a
# comparison with the other proteins a molecule could bind" belonged (D6).
# A search answers such a question only in the form the findings call is told
# to write it: the paper, attributed, with the PMID or DOI printed beside it.
_LITERATURE_ANSWERING = {"search_literature"}
_PMID_CITED = re.compile(r"\bPMID\b|\bPMC\d|\bdoi\b|10\.\d{4,}/", re.I)


def _research_cannot(rec: dict, i: int, answer: str | None = None) -> str:
    """
    Why question `i` cannot be answered from what ran, or ''.

    `answer` is the answer written for this question, when there is one; None
    means it has not been written yet (the findings call, which is told the
    refusal before it writes — there a literature step still counts, so the
    call stays free to answer from a paper it can cite).
    """
    # The evidence THIS question was offered (_question_findings: what the
    # report prints under it and the findings call was handed), not every tool
    # the run happened to use. A literature step tagged to another question
    # lifted the refusal here without one line of its evidence ever reaching
    # this answer.
    done = {f["tool"] for f in _question_findings(rec, i)
            if f["status"] == "done" and f["tool"]}
    q = rec["questions"][i - 1]
    for pattern, answering, why in _RESEARCH_CANNOT:
        if not pattern.search(q):
            continue
        answers_it = answering & done
        if (answers_it and answers_it <= _LITERATURE_ANSWERING
                and answer is not None and not _PMID_CITED.search(answer)):
            answers_it = set()          # a search, and no paper cited from it
        if not answers_it:
            return why
    return ""


_FINDING_SCHEMA = {
    "type": "object",
    "properties": {"answers": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": {"type": "integer"}, "answer": {"type": "string"}},
        "required": ["question", "answer"]}}},
    "required": ["answers"],
}


def _research_answers(rec: dict) -> list:
    """One answer per question, written from the findings (one JSON call)."""
    if not rec["questions"]:
        return []
    # Evidence per question, not one pool: with every line in one block
    # qwen2.5:14b answered "what is the ΔΔG of those mutations?" from the
    # conservation step tagged to it and quoted the ΔΔG step's number, so the
    # report's answer contradicted the evidence printed under it.
    line = (lambda f: f"[step {f['step']} {f['tool'] or 'words'} — {f['status']}] "
                      f"{f['goal']}: {f['evidence'][:1200]}")
    by_q: dict = {}
    for f in sorted(rec["findings"], key=_evidence_rank):
        # A score tagged to no question is left out of the context block
        # altogether (D5): _question_findings refuses to lend a score to any
        # question, and printing it here as context handed the findings call
        # the very numbers that rule withholds — "how does the ligand of 1M17
        # sit in its site" was answered with the Vina score of an untagged
        # dock step, under a question whose own evidence never produced it.
        # A score the drafter DID tag is still that question's own evidence.
        if not f["question"] and f["tool"] in _SCORE_EVIDENCE:
            continue
        if not f["question"]:
            by_q.setdefault(0, []).append(line(f))
    ev = []
    for i in range(1, len(rec["questions"]) + 1):
        ev.append(f"EVIDENCE FOR Q{i}:")
        # The steps tagged to this question and the steps whose evidence its
        # own words ask for (_question_findings): the drafter tags one step to
        # one question and tags them wrongly. Measured geometry leads the
        # block; a borrowed line says which question it was tagged to.
        block = [line(f) + ("" if f["question"] == i else
                            f" [tagged to Q{f['question']}]" if f["question"]
                            else " [tagged to no question]")
                 for f in _question_findings(rec, i)]
        ev += block or ["(no step of the plan produced evidence for this question)"]
        by_q[i] = block
        # Named per question, not left to the system rule: with both kinds in
        # Q1's block, and the geometry first, qwen2.5:14b still answered "how
        # does erlotinib bind?" with the Vina score alone three runs running.
        kinds = {f["tool"] for f in _question_findings(rec, i) if f["status"] == "done"}
        if kinds & _GEOMETRY_EVIDENCE and kinds & _SCORE_EVIDENCE:
            ev.append(f"ANSWER Q{i} FROM THE MEASURED GEOMETRY ABOVE — name the residues "
                      "and their distances. A score (docking, ΔΔG, ESM-2) belongs in this "
                      "answer only as what it is: a pose check or a prediction, after the "
                      "geometry, never instead of it.")
        cannot = _research_cannot(rec, i)
        if cannot:
            ev.append(f"NOT ANSWERABLE FROM THIS EVIDENCE — {cannot}. Say so plainly as "
                      "the answer to this question, and name what would answer it; "
                      "report the evidence above only as what it is.")
    if by_q.get(0):
        ev.append("OTHER STEPS (context — evidence for no question):")
        ev += by_q[0]
    system = (
        "You write the findings of a protein-structure investigation. Return JSON "
        "{\"answers\": [{\"question\", \"answer\"}]} with one entry per numbered QUESTION. "
        "`answer`: two or three sentences answering it from the EVIDENCE only — every "
        "number, residue, chain, file and name must appear in the evidence, and a count must "
        "be copied with the words the evidence puts it in ('salt bridge: 3 atom contacts, 2 "
        "residue pairs', never '1 salt bridge'); name what the "
        "evidence is (the measurement or prediction) rather than the tool; if the evidence "
        "does not answer the question, say plainly that it does not and what is missing. "
        "Never state a prediction as a measurement and never add a claim no evidence line "
        "supports. Answer each question from the evidence listed under THAT question only; "
        "another question's evidence is not an answer to this one. When a question's "
        "evidence holds both measured geometry (contacts, distances, interactions) and a "
        "score (docking, ΔΔG, ESM-2), answer it with the geometry — name the residues and "
        "their distances; a score describes neither how a molecule binds nor what a "
        "mutation does to binding. Anything taken from a paper is attributed in the "
        "answer with the PMID or DOI the evidence prints beside it, and no paper the "
        "evidence does not list is cited.")
    limits = _research_limits(rec)
    user = (f"GOAL: {rec['goal']}\n\nQUESTIONS:\n"
            + "\n".join(f"{i}. {q}" for i, q in enumerate(rec["questions"], 1))
            + "\n\nEVIDENCE:\n" + "\n".join(ev)[:12000]
            # The same limits the report prints and the S7 critic enforces: the
            # answers are written by this call and never pass the critic, so
            # "M769A is predicted to cause resistance" came out of a +2.45
            # kcal/mol ΔΔG, which says nothing about drug binding.
            + ("\n\nLIMITS of this evidence — write no claim these rule out:\n"
               + "\n".join(f"- {t}" for t in limits) if limits else "")
            # The structures and chains, not S5's remembered results (D5): a
            # step's result is remembered the moment it runs, so the Vina
            # score of a step tagged to no question sat in this block and
            # "how does the ligand of 1M17 sit in its site" was answered from
            # it — a number under a question whose evidence never produced it.
            # The fact check below already reads the Scene without memory for
            # the same reason; the two now see the same thing.
            + "\n\nSCENE:\n"
            + _state_block().split("Remembered results of earlier requests")[0][:2000])
    try:
        response = ollama_client.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            format=_FINDING_SCHEMA,
            options={**OLLAMA_OPTIONS, "temperature": 0},
            keep_alive=KEEP_ALIVE, think=THINK)
        raw = json.loads(response.get("message", {}).get("content", "") or "{}")
    except Exception as e:                                  # noqa: BLE001
        _log(f"⚠️ Research findings call failed ({e})", logging.WARNING)
        return []
    # The Scene given to the fact check must carry the structures and chains,
    # not the memory block: every earlier phase's result is a remembered fact,
    # so a number borrowed from another question's step still counted as
    # supported (the ΔΔG of Q3 answered Q4 unflagged).
    scene = _state_block().split("Remembered results of earlier requests")[0]
    out = []
    for a in (raw.get("answers") or []):
        if not isinstance(a, dict):
            continue
        i = a.get("question")
        text = str(a.get("answer") or "").strip()
        if not text or not isinstance(i, (int, float)) or not 1 <= int(i) <= len(rec["questions"]):
            continue
        # Checked against this question's own evidence: against the whole pool
        # a number borrowed from another question's step passed as supported.
        bad = _unsupported_facts(text, "\n".join(by_q.get(int(i)) or []) + "\n" + scene)
        out.append({"question": int(i), "answer": text[:1200], "unsupported": bad})
    return out


def _research_report(rec: dict, status=None) -> str:
    """
    The delivered report: a finding per question with its evidence and the
    limits of that evidence, the plan's outcome, and the project's own report
    files (S17 export) when a project is open.
    """
    _progress(status, "Writing up the findings…")
    _status_phases(status, rec)                           # S21
    answers = _research_answers(rec)
    rec["answers"] = answers
    lines = [f"**{rec['title']}**", ""]
    by_q = {a["question"]: a for a in answers}
    for i, q in enumerate(rec["questions"], 1):
        lines += [f"**Q{i}. {q}**"]
        a = by_q.get(i)
        # The same evidence the answer was written from, borrowed steps and
        # all: printed under another question, the reader saw an answer whose
        # numbers appeared nowhere beneath it.
        ev = _question_findings(rec, i)
        # No evidence, no answer: asked a question its plan never served
        # ("how many PDB structures are there for 1CRN?"), qwen2.5:14b
        # answered it from nothing ("There is one").
        if not any(f["status"] == "done" for f in ev):
            a = None
            # Out of the record too (D5), not only out of the page: the
            # discarded text stayed in rec["answers"], so the provenance, the
            # turn log and the goal-level checks all read an answer the user
            # was never shown — and its papers and scores belong to no
            # question's evidence.
            answers = [x for x in answers if x["question"] != i]
            by_q.pop(i, None)
            rec["answers"] = answers
        # What a number means is the tool's to say, not the model's (T3): the
        # band text and the pTM definition go in as the tool wrote them.
        verbatim = _verbatim_answer(rec, i)
        if verbatim:
            a = {"question": i, "answer": verbatim, "unsupported": [], "verbatim": True}
            by_q[i] = a
            answers = [x for x in answers if x["question"] != i] + [a]
            rec["answers"] = sorted(answers, key=lambda x: x["question"])
        lines.append(a["answer"] if a else
                     "_No finding: no step of the plan produced evidence for this._")
        # Said by code, not trusted to the findings call: a resistance,
        # affinity or selectivity question none of the tools that ran can
        # answer. The answer above reads as if the contact list settled it.
        # The answer goes in because a literature step only answers such a
        # question with a paper it attributes (D6): without the text, a search
        # that returned five papers on something else lifted the refusal.
        cannot = _research_cannot(rec, i, a["answer"] if a else "")
        if cannot:
            lines.append(f"  _Not answered: {cannot}._")
        for f in ev:
            mark = {"done": "•", "failed": "✗", "skipped": "–"}.get(f["status"], "•")
            also = ("" if f["question"] == i else
                    f" (step {f['step']}, also evidence for Q{f['question']})"
                    if f["question"] else f" (step {f['step']})")
            lines.append(f"  {mark} {f['goal']}{also} — {f['evidence'][:600] or f['status']}")
            if f.get("scan"):
                lines.append(f"  _{f['scan']}_")
        if a and a["unsupported"]:
            lines.append("  _Not found in the evidence: " + ", ".join(a["unsupported"])
                         + " — treat with caution._")
        lines.append("")
    loose = [f for f in rec["findings"] if not f["question"]]
    if loose:
        lines += ["**Other steps**"]
        lines += [f"  {_PLAN_MARK[f['status']]} {f['goal']} — "
                  f"{f['evidence'][:200] or f['status']}" for f in loose] + [""]
    files = sorted({p for f in rec["findings"] for p in f["files"]})
    if files:
        lines += ["**Files written:** " + ", ".join(Path(p).name for p in files[:12]), ""]
    # D3: a job still running when the report is written is said once, plainly,
    # with what to do about it — the alternative is two answers that both end
    # "the trajectory analysis has not been completed" and no reason given.
    running = _research_jobs(rec)
    if running:
        lines += ["**Still running:** " + ", ".join(
            f"{j['id']} ({(j.get('progress') or {}).get('stage') or j['status']})"
            for j in running)
            + " — this report is written without it. Ask for the trajectory analysis "
              "again once that job finishes, and the answers above can be completed.", ""]
    limits = _research_limits(rec)
    if limits:
        lines += ["**Limits of this evidence**"] + [f"- {t}" for t in limits] + [""]
    lines += ["**Plan**"]
    for i, ph in enumerate(rec["phases"], 1):
        lines.append(f"{i}. {ph['name']}")
        lines += [f"   {_PLAN_MARK[s['status']]} {s['n']}. {s['goal']}"
                  + (f" — {s['note']}" if s["note"] else "") for s in ph["steps"]]
    lines += ["", f"_Used {md_run.human_time(round(rec['spent_s']))} of compute "
                  f"(estimated {md_run.human_time(rec['estimate_s'])})._"]
    # S17's own export carries every call with its arguments and output.
    if _projects_on() and state.get("project"):
        try:
            res = export_project_report()
            where = ", ".join(Path(res[k]).name for k in ("md", "html", "pdf") if res.get(k))
            lines.append(f"_Full provenance: {Path(res['dir']).name}/{where} "
                         f"({res['figures']} figure(s))._")
        except Exception as e:                              # noqa: BLE001
            log.warning("Research report export failed: %s", e)
    rec["done"] = True
    rec.pop("paused", None)
    state.research = rec
    state.pop("research_pending", None)
    _log(f"🔬 Research done: {len(answers)}/{len(rec['questions'])} questions answered, "
         f"{sum(1 for f in rec['findings'] if f['status'] == 'done')}/"
         f"{len(rec['findings'])} steps")
    return "\n".join(lines).strip()


__all__ = [n for n in list(globals()) if not n.startswith("__")]
